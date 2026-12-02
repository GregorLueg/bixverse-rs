//! Byte ranges and decoding for the chunks of a v5 cell store whose bytes live
//! elsewhere, such as object storage.
//!
//! [`CellChunkIndex`] is built from the header and the tail alone (see
//! [`crate::store::v5::v5_tail_start`]). The caller fetches chunk byte ranges
//! however it likes and hands them to [`CellChunkIndex::decode_cells`]. Nothing
//! here does I/O.

use num_traits::FromPrimitive;
use std::ops::Range;

use crate::prelude::*;
use crate::store::chunk::le_u64;
use crate::store::reader::{StoreDims, read_fused, wanted_layers};
use crate::store::v4::V4Ctx;
use crate::store::v5::{
    NormKind, SectionKind, V5_HEADER_LEN, expect_len, find_section, parse_header_and_tail,
};

/// Where the chunks of a v5 cell store sit, and what decoding them needs.
///
/// Restricted to cell-based stores written in index order (no original index
/// lookup), so chunk `c` holds cell `c`.
#[derive(Clone, Debug)]
pub struct CellChunkIndex {
    /// Dimensions of the store.
    dims: StoreDims,
    /// Raw layers per chunk.
    n_layers: usize,
    /// How the normalised layer derives.
    norm_kind: NormKind,
    /// Log-CPM target from the header, `0.0` when unknown.
    target_size: f32,
    /// TF-IDF scale from the header, `0.0` unless TF-IDF.
    tf_idf_scale: f32,
    /// Per-feature IDF of a TF-IDF store.
    idf: Option<Vec<f32>>,
    /// `n_cells + 1` absolute file offsets: chunk `c` (length prefix
    /// included) spans `offsets[c]..offsets[c + 1]`.
    offsets: Vec<u64>,
    /// xxh3-64 per chunk over its stored bytes, when the file carries them.
    checksums: Option<Vec<u64>>,
}

impl CellChunkIndex {
    /// Build the index from the header and the tail of a v5 cell store.
    ///
    /// ### Params
    ///
    /// * `head` - The first [`V5_HEADER_LEN`] bytes of the file
    /// * `tail` - The file from `tail_start` to its end
    /// * `tail_start` - Byte offset of `tail` in the file, see
    ///   [`crate::store::v5::v5_tail_start`]
    ///
    /// ### Returns
    ///
    /// The index, or [`ScDataErrors::V5HeaderInvalid`] for a malformed file, a
    /// gene-based store or one with an original index lookup.
    pub fn from_header_tail(
        head: &[u8],
        tail: &[u8],
        tail_start: u64,
    ) -> Result<Self, ScDataErrors> {
        let bad = |why: &str| ScDataErrors::V5HeaderInvalid(why.to_string());
        let tail_start = tail_start as usize;
        let (h, sections) = parse_header_and_tail(head, tail, tail_start)?;
        if !h.cell_based {
            return Err(bad("not a cell-based store"));
        }
        if h.n_chunks != h.n_cells {
            return Err(bad("chunk count differs from cell count"));
        }
        if find_section(&sections, SectionKind::OriginalIndex).is_some() {
            return Err(bad("chunks not in cell order"));
        }
        let section = |kind: SectionKind| {
            find_section(&sections, kind).map(|s| {
                let at = s.offset - tail_start;
                (s, &tail[at..at + s.len])
            })
        };

        let (s, bytes) =
            section(SectionKind::ChunkOffsets).ok_or_else(|| bad("no chunk offset section"))?;
        expect_len(&s, h.n_chunks + 1, 8)?;
        let chunks_len = (tail_start - V5_HEADER_LEN) as u64;
        let mut offsets = Vec::with_capacity(h.n_chunks + 1);
        for c in 0..=h.n_chunks {
            let off = le_u64(bytes, 8 * c);
            // every chunk holds at least its 8-byte length prefix
            let min = offsets
                .last()
                .map_or(0, |&p: &u64| p - V5_HEADER_LEN as u64 + 8);
            if off < min || off > chunks_len {
                return Err(bad(&format!(
                    "chunk offset {c} out of order or outside the chunks"
                )));
            }
            offsets.push(off + V5_HEADER_LEN as u64);
        }

        let checksums = match section(SectionKind::ChunkChecksums) {
            Some((s, bytes)) => {
                expect_len(&s, h.n_chunks, 8)?;
                Some((0..h.n_chunks).map(|c| le_u64(bytes, 8 * c)).collect())
            }
            None => None,
        };
        let idf = match section(SectionKind::Idf) {
            Some((s, bytes)) => {
                expect_len(&s, h.n_features, 4)?;
                Some(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect(),
                )
            }
            None => None,
        };

        Ok(Self {
            dims: StoreDims {
                total_cells: h.n_cells,
                total_genes: h.n_features,
                cell_based: true,
            },
            n_layers: h.n_layers,
            norm_kind: h.norm_kind,
            target_size: h.target_size,
            tf_idf_scale: h.tf_idf_scale,
            idf,
            offsets,
            checksums,
        })
    }

    /// Dimensions of the store.
    ///
    /// ### Returns
    ///
    /// The [`StoreDims`].
    pub fn dims(&self) -> StoreDims {
        self.dims
    }

    /// Log-CPM target size of the store.
    ///
    /// ### Returns
    ///
    /// The target, `0.0` when unknown.
    pub fn target_size(&self) -> f32 {
        self.target_size
    }

    /// Byte range of a cell's chunk in the file, length prefix included.
    ///
    /// Chunks of consecutive cells are adjacent, so a run of cells is one
    /// range from the first start to the last end.
    ///
    /// ### Params
    ///
    /// * `cell` - Cell index
    ///
    /// ### Returns
    ///
    /// The absolute byte range, or [`ScDataErrors::ChunkIndexNotFound`].
    pub fn chunk_range(&self, cell: usize) -> Result<Range<u64>, ScDataErrors> {
        if cell >= self.dims.total_cells {
            return Err(ScDataErrors::ChunkIndexNotFound(cell));
        }
        Ok(self.offsets[cell]..self.offsets[cell + 1])
    }

    /// Decode fetched chunks straight into one CSR matrix.
    ///
    /// Same output as [`SingleCellReading::read_cells_sparse`] on the file
    /// itself. Each chunk is checked against its length prefix and, when the
    /// file carries them, its checksum before it is decoded.
    ///
    /// ### Params
    ///
    /// * `cells` - Cell indices, in output row order
    /// * `chunks` - The bytes of [`Self::chunk_range`] for each entry of
    ///   `cells`
    /// * `data_layer` - Which layer(s) to materialise
    ///
    /// ### Returns
    ///
    /// CSR of shape `(cells.len(), total_genes)`, raw counts in `data` (empty
    /// when not requested) and normalised counts in `data_2`, or
    /// [`ScDataErrors::V4ChunkCorrupt`] for a chunk that fails a check.
    pub fn decode_cells<T>(
        &self,
        cells: &[usize],
        chunks: &[&[u8]],
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<T, f32>, ScDataErrors>
    where
        T: BixverseNumeric + FromPrimitive,
    {
        if cells.len() != chunks.len() {
            return Err(ScDataErrors::InvalidArgument(format!(
                "{} cells but {} chunks",
                cells.len(),
                chunks.len()
            )));
        }
        if wanted_layers(data_layer).1 && !self.ctx().norm_available() {
            return Err(ScDataErrors::InvalidArgument(
                "the store has no normalised layer".into(),
            ));
        }
        let ctx = self.ctx();
        let runs: Vec<usize> = (0..cells.len()).collect();
        read_fused(
            &runs,
            data_layer,
            CompressedSparseFormat::Csr,
            (cells.len(), self.dims.total_genes),
            |i, scratch, fragment| {
                let stored = self.check_chunk(cells[i], chunks[i])?;
                fragment.push_v4(stored, &ctx, scratch, None)
            },
        )
    }

    /// Check a fetched chunk and strip its length prefix.
    ///
    /// ### Params
    ///
    /// * `cell` - Cell index
    /// * `chunk` - The bytes of [`Self::chunk_range`]
    ///
    /// ### Returns
    ///
    /// The stored chunk after the prefix, or [`ScDataErrors::V4ChunkCorrupt`].
    fn check_chunk<'a>(&self, cell: usize, chunk: &'a [u8]) -> Result<&'a [u8], ScDataErrors> {
        let corrupt = |why: &str| ScDataErrors::V4ChunkCorrupt(format!("cell {cell}: {why}"));
        let range = self.chunk_range(cell)?;
        if chunk.len() as u64 != range.end - range.start {
            return Err(corrupt("fetched bytes differ from the chunk length"));
        }
        let stored = &chunk[8..];
        // the gap to the next offset may hold alignment padding
        if le_u64(chunk, 0) > stored.len() as u64 {
            return Err(corrupt("length prefix past the chunk end"));
        }
        let stored = &stored[..le_u64(chunk, 0) as usize];
        if let Some(sums) = &self.checksums
            && xxhash_rust::xxh3::xxh3_64(stored) != sums[cell]
        {
            return Err(corrupt("checksum mismatch"));
        }
        Ok(stored)
    }

    /// Decode context, as [`ParallelSparseReader`] builds it for a v5 cell
    /// store reading layer 0.
    ///
    /// ### Returns
    ///
    /// The context.
    fn ctx(&self) -> V4Ctx<'_> {
        V4Ctx {
            target_size: match self.norm_kind {
                NormKind::TfIdf => self.tf_idf_scale,
                _ => self.target_size,
            },
            cell_lib: None,
            cell_norm: None,
            is_cell: true,
            n_layers: self.n_layers,
            layer: 0,
            norm_f32: true,
            norm_kind: self.norm_kind,
            weights: match self.norm_kind {
                NormKind::TfIdf => self.idf.as_deref(),
                _ => None,
            },
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::v4::tests::{N_CELLS, N_GENES, TARGET, scratch, synthetic_cells};
    use crate::store::v5::v5_tail_start;
    use crate::store::writer::CellGeneSparseWriter;

    /// Write the synthetic cells to a v5 cell store.
    ///
    /// ### Returns
    ///
    /// The temp dir guard and the path.
    fn write_store() -> (tempfile::TempDir, String) {
        let (dir, paths) = scratch(1);
        let mut w = CellGeneSparseWriter::new(&paths[0], true, N_CELLS, N_GENES, TARGET).unwrap();
        for c in synthetic_cells() {
            w.write_cell_chunk(c).unwrap();
        }
        w.finalise().unwrap();
        (dir, paths[0].clone())
    }

    /// Build the index the way a remote reader would: header and tail only.
    ///
    /// ### Params
    ///
    /// * `file` - The whole file
    /// * `path` - Its path
    ///
    /// ### Returns
    ///
    /// The index.
    fn index_of(file: &[u8], path: &str) -> CellChunkIndex {
        let tail_start = v5_tail_start(path).unwrap();
        CellChunkIndex::from_header_tail(
            &file[..V5_HEADER_LEN],
            &file[tail_start as usize..],
            tail_start,
        )
        .unwrap()
    }

    #[test]
    fn test_chunk_index_decode_matches_reader() {
        let (_dir, path) = write_store();
        let file = std::fs::read(&path).unwrap();
        let index = index_of(&file, &path);
        let reader = ParallelSparseReader::new(&path).unwrap();
        assert_eq!(index.dims(), reader.dims());

        let cells: Vec<usize> = (0..N_CELLS).rev().collect();
        let chunks: Vec<&[u8]> = cells
            .iter()
            .map(|&c| {
                let r = index.chunk_range(c).unwrap();
                &file[r.start as usize..r.end as usize]
            })
            .collect();
        for layer in [DataLayerReturn::Raw, DataLayerReturn::BothLayers] {
            let got = index.decode_cells::<u32>(&cells, &chunks, &layer).unwrap();
            let want = reader.read_cells_sparse::<u32>(&cells, &layer).unwrap();
            assert_eq!(got.indptr, want.indptr);
            assert_eq!(got.indices, want.indices);
            assert_eq!(got.data, want.data);
            assert_eq!(got.data_2, want.data_2);
        }
    }

    #[test]
    fn test_chunk_index_rejects_corrupt_chunk() {
        let (_dir, path) = write_store();
        let mut file = std::fs::read(&path).unwrap();
        let index = index_of(&file, &path);
        let r = index.chunk_range(0).unwrap();
        file[r.end as usize - 1] ^= 0xff;
        let chunk = &file[r.start as usize..r.end as usize];
        let err = index.decode_cells::<u32>(&[0], &[chunk], &DataLayerReturn::Raw);
        assert!(matches!(err, Err(ScDataErrors::V4ChunkCorrupt(_))));
        let short = &chunk[..chunk.len() - 1];
        let err = index.decode_cells::<u32>(&[0], &[short], &DataLayerReturn::Raw);
        assert!(matches!(err, Err(ScDataErrors::V4ChunkCorrupt(_))));
    }

    #[test]
    fn test_chunk_index_rejects_corrupt_directory() {
        let (_dir, path) = write_store();
        let mut file = std::fs::read(&path).unwrap();
        let tail_start = v5_tail_start(&path).unwrap() as usize;
        // the directory is the last thing in the file
        let last = file.len() - 1;
        file[last] ^= 0xff;
        let err = CellChunkIndex::from_header_tail(
            &file[..V5_HEADER_LEN],
            &file[tail_start..],
            tail_start as u64,
        );
        assert!(matches!(err, Err(ScDataErrors::V5HeaderInvalid(_))));
    }
}
