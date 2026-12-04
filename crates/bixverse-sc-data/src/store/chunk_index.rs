//! Byte ranges and decoding for the chunks of a v5 store whose bytes live
//! elsewhere, such as object storage.
//!
//! [`CellChunkIndex`] is built from the header and the tail alone (see
//! [`crate::store::v5::v5_tail_start`]). The caller fetches chunk byte ranges
//! however it likes and hands them to [`CellChunkIndex::decode_cells`] (cell
//! store) or [`CellChunkIndex::decode_genes`] (gene store). Nothing here does
//! I/O.

use indexmap::IndexSet;
use num_traits::FromPrimitive;
use rayon::prelude::*;
use std::ops::Range;

use crate::prelude::*;
use crate::store::chunk::le_u64;
use crate::store::reader::{StoreDims, cell_row_map, read_fused, wanted_layers};
use crate::store::v4::{V4Ctx, V4Decoded, gene_norm_table, v4_gene_chunk};
use crate::store::v5::{
    NormKind, SectionKind, V5_HEADER_LEN, expect_len, find_section, parse_header_and_tail,
};

/// Where the chunks of a v5 store sit, and what decoding them needs.
///
/// Covers cell-based and gene-based stores written in index order (no
/// original index lookup), so chunk `c` holds cell (or gene) `c`. The name
/// predates gene stores.
#[derive(Clone, Debug)]
pub struct CellChunkIndex {
    /// Dimensions and orientation of the store.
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
    /// `n_chunks + 1` absolute file offsets: chunk `c` (length prefix
    /// included) spans `offsets[c]..offsets[c + 1]`.
    offsets: Vec<u64>,
    /// xxh3-64 per chunk over its stored bytes, when the file carries them.
    checksums: Option<Vec<u64>>,
    /// Library size per cell, on gene stores that carry the table. Gene
    /// chunks recompute their norm from it.
    cell_lib: Option<Vec<f32>>,
    /// Normalised value of small counts per cell, see [`gene_norm_table`].
    cell_norm: Option<Vec<f32>>,
}

impl CellChunkIndex {
    /// Build the index from the header and the tail of a v5 cell or gene
    /// store.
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
    /// The index, or [`ScDataErrors::V5HeaderInvalid`] for a malformed file or
    /// one with an original index lookup.
    pub fn from_header_tail(
        head: &[u8],
        tail: &[u8],
        tail_start: u64,
    ) -> Result<Self, ScDataErrors> {
        let bad = |why: &str| ScDataErrors::V5HeaderInvalid(why.to_string());
        let tail_start = tail_start as usize;
        let (h, sections) = parse_header_and_tail(head, tail, tail_start)?;
        let n_major = if h.cell_based {
            h.n_cells
        } else {
            h.n_features
        };
        if h.n_chunks != n_major {
            return Err(bad("chunk count differs from cell (or gene) count"));
        }
        if find_section(&sections, SectionKind::OriginalIndex).is_some() {
            return Err(bad("chunks not in index order"));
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
        // as `ParallelSparseReader` reads it: gene stores only
        let cell_lib: Option<Vec<f32>> = match section(SectionKind::CellLibraryTable) {
            Some((s, bytes)) if !h.cell_based => {
                if s.len % 8 != 0 {
                    return Err(bad("cell library table not a whole number of u64"));
                }
                Some(
                    (0..s.len / 8)
                        .map(|i| le_u64(bytes, 8 * i) as f32)
                        .collect(),
                )
            }
            _ => None,
        };
        let cell_norm = cell_lib
            .as_ref()
            .filter(|_| h.target_size != 0.0 && h.norm_kind == NormKind::LogCpm)
            .map(|lib| gene_norm_table(lib, h.target_size));

        Ok(Self {
            dims: StoreDims {
                total_cells: h.n_cells,
                total_genes: h.n_features,
                cell_based: h.cell_based,
            },
            n_layers: h.n_layers,
            norm_kind: h.norm_kind,
            target_size: h.target_size,
            tf_idf_scale: h.tf_idf_scale,
            idf,
            offsets,
            checksums,
            cell_lib,
            cell_norm,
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

    /// Byte range of a chunk in the file, length prefix included.
    ///
    /// Chunks of consecutive cells (or genes) are adjacent, so a run of them
    /// is one range from the first start to the last end.
    ///
    /// ### Params
    ///
    /// * `chunk` - Cell index of a cell store, gene index of a gene store
    ///
    /// ### Returns
    ///
    /// The absolute byte range, or [`ScDataErrors::ChunkIndexNotFound`].
    pub fn chunk_range(&self, chunk: usize) -> Result<Range<u64>, ScDataErrors> {
        if chunk >= self.offsets.len().saturating_sub(1) {
            return Err(ScDataErrors::ChunkIndexNotFound(chunk));
        }
        Ok(self.offsets[chunk]..self.offsets[chunk + 1])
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
    /// when not requested) and normalised counts in `data_2`,
    /// [`ScDataErrors::ReaderModeMismatch`] on a gene store, or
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
        if !self.dims.cell_based {
            return Err(ScDataErrors::ReaderModeMismatch {
                actual: "gene-based",
                requested: "cell-based",
            });
        }
        self.decode(
            cells,
            chunks,
            data_layer,
            CompressedSparseFormat::Csr,
            (cells.len(), self.dims.total_genes),
            None,
        )
    }

    /// Decode fetched gene chunks straight into one CSC matrix, optionally
    /// keeping only a cell subset.
    ///
    /// Same output as [`SingleCellReading::read_genes_sparse`] on the file
    /// itself, with the same checks as [`Self::decode_cells`]. Kept cells are
    /// renumbered to their position in `cells_to_keep`.
    ///
    /// ### Params
    ///
    /// * `genes` - Gene indices, in output column order
    /// * `chunks` - The bytes of [`Self::chunk_range`] for each entry of
    ///   `genes`
    /// * `cells_to_keep` - Cells to keep, in output row order, or `None` for
    ///   all cells
    /// * `data_layer` - Which layer(s) to materialise
    ///
    /// ### Returns
    ///
    /// CSC of shape `(cells, genes.len())`,
    /// [`ScDataErrors::ReaderModeMismatch`] on a cell store, or
    /// [`ScDataErrors::V4ChunkCorrupt`] for a chunk that fails a check.
    pub fn decode_genes<T>(
        &self,
        genes: &[usize],
        chunks: &[&[u8]],
        cells_to_keep: Option<&IndexSet<u32>>,
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<T, f32>, ScDataErrors>
    where
        T: BixverseNumeric + FromPrimitive,
    {
        if self.dims.cell_based {
            return Err(ScDataErrors::ReaderModeMismatch {
                actual: "cell-based",
                requested: "gene-based",
            });
        }
        let (row_map, n_rows) = cell_row_map(cells_to_keep, self.dims.total_cells);
        self.decode(
            genes,
            chunks,
            data_layer,
            CompressedSparseFormat::Csc,
            (n_rows, genes.len()),
            row_map.as_deref(),
        )
    }

    /// Decode fetched gene chunks into one [`CscGeneChunk`] each.
    ///
    /// Same output as [`SingleCellReading::read_gene_parallel`] on the file
    /// itself, with the same checks as [`Self::decode_cells`]. Skips the
    /// intermediate CSC of [`Self::decode_genes`], so peak memory stays at
    /// the decoded genes.
    ///
    /// ### Params
    ///
    /// * `genes` - Gene indices, in output order
    /// * `chunks` - The bytes of [`Self::chunk_range`] for each entry of
    ///   `genes`
    ///
    /// ### Returns
    ///
    /// One chunk per gene with raw counts and the norm (empty on a store
    /// without one), [`ScDataErrors::ReaderModeMismatch`] on a cell store, or
    /// [`ScDataErrors::V4ChunkCorrupt`] for a chunk that fails a check.
    pub fn decode_gene_chunks(
        &self,
        genes: &[usize],
        chunks: &[&[u8]],
    ) -> Result<Vec<CscGeneChunk>, ScDataErrors> {
        if self.dims.cell_based {
            return Err(ScDataErrors::ReaderModeMismatch {
                actual: "cell-based",
                requested: "gene-based",
            });
        }
        if genes.len() != chunks.len() {
            return Err(ScDataErrors::InvalidArgument(format!(
                "{} indices but {} chunks",
                genes.len(),
                chunks.len()
            )));
        }
        let ctx = self.ctx();
        genes
            .par_iter()
            .zip(chunks)
            .map_init(V4Decoded::default, |s, (&g, c)| {
                v4_gene_chunk(self.check_chunk(g, c)?, &ctx, s)
            })
            .collect()
    }

    /// Check and decode fetched chunks into one compressed sparse matrix.
    ///
    /// ### Params
    ///
    /// * `major` - Chunk indices, in output order
    /// * `chunks` - The bytes of [`Self::chunk_range`] for each entry of
    ///   `major`
    /// * `data_layer` - Which layer(s) to materialise
    /// * `cs_type` - CSR for a cell store, CSC for a gene store
    /// * `shape` - Output shape
    /// * `row_map` - Cell subset map of a gene read, see [`cell_row_map`]
    ///
    /// ### Returns
    ///
    /// The matrix, or an error for a failed check.
    fn decode<T>(
        &self,
        major: &[usize],
        chunks: &[&[u8]],
        data_layer: &DataLayerReturn,
        cs_type: CompressedSparseFormat,
        shape: (usize, usize),
        row_map: Option<&[u32]>,
    ) -> Result<CompressedSparseData2<T, f32>, ScDataErrors>
    where
        T: BixverseNumeric + FromPrimitive,
    {
        if major.len() != chunks.len() {
            return Err(ScDataErrors::InvalidArgument(format!(
                "{} indices but {} chunks",
                major.len(),
                chunks.len()
            )));
        }
        let ctx = self.ctx();
        if wanted_layers(data_layer).1 && !ctx.norm_available() {
            return Err(ScDataErrors::InvalidArgument(
                "the store has no normalised layer".into(),
            ));
        }
        let runs: Vec<usize> = (0..major.len()).collect();
        read_fused(&runs, data_layer, cs_type, shape, |i, scratch, fragment| {
            let stored = self.check_chunk(major[i], chunks[i])?;
            fragment.push_v4(stored, &ctx, scratch, row_map)
        })
    }

    /// Check a fetched chunk and strip its length prefix.
    ///
    /// ### Params
    ///
    /// * `c` - Chunk index
    /// * `chunk` - The bytes of [`Self::chunk_range`]
    ///
    /// ### Returns
    ///
    /// The stored chunk after the prefix, or [`ScDataErrors::V4ChunkCorrupt`].
    fn check_chunk<'a>(&self, c: usize, chunk: &'a [u8]) -> Result<&'a [u8], ScDataErrors> {
        let what = if self.dims.cell_based { "cell" } else { "gene" };
        let corrupt = |why: &str| ScDataErrors::V4ChunkCorrupt(format!("{what} {c}: {why}"));
        let range = self.chunk_range(c)?;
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
            && xxhash_rust::xxh3::xxh3_64(stored) != sums[c]
        {
            return Err(corrupt("checksum mismatch"));
        }
        Ok(stored)
    }

    /// Decode context, as [`ParallelSparseReader`] builds it for a v5 store
    /// reading layer 0.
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
            cell_lib: self.cell_lib.as_deref(),
            cell_norm: self.cell_norm.as_deref(),
            is_cell: self.dims.cell_based,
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
    use crate::store::v4::tests::{
        N_CELLS, N_GENES, TARGET, assert_genes_equal, scratch, synthetic_cells,
    };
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

    /// The gene store of [`write_store`], next to it.
    ///
    /// ### Params
    ///
    /// * `cell_path` - The cell store
    ///
    /// ### Returns
    ///
    /// The gene store path.
    fn write_gene_store(cell_path: &str) -> String {
        let gene_path = format!("{cell_path}.genes");
        crate::store::gene_file::write_gene_file(cell_path, &gene_path, None, false).unwrap();
        gene_path
    }

    /// The chunks of some genes, cut out of the whole file.
    ///
    /// ### Params
    ///
    /// * `index` - The index
    /// * `file` - The whole file
    /// * `genes` - Gene indices
    ///
    /// ### Returns
    ///
    /// One slice per gene.
    fn gene_chunks<'a>(index: &CellChunkIndex, file: &'a [u8], genes: &[usize]) -> Vec<&'a [u8]> {
        genes
            .iter()
            .map(|&g| {
                let r = index.chunk_range(g).unwrap();
                &file[r.start as usize..r.end as usize]
            })
            .collect()
    }

    #[test]
    fn test_chunk_index_decode_genes_matches_reader() {
        let (_dir, path) = write_store();
        let gene_path = write_gene_store(&path);
        let file = std::fs::read(&gene_path).unwrap();
        let index = index_of(&file, &gene_path);
        let reader = ParallelSparseReader::new(&gene_path).unwrap();
        assert_eq!(index.dims(), reader.dims());
        assert!(!index.dims().cell_based);

        let genes: Vec<usize> = (0..N_GENES).rev().collect();
        let chunks = gene_chunks(&index, &file, &genes);
        let subset: IndexSet<u32> = [7u32, 0, 3, (N_CELLS - 1) as u32].into_iter().collect();
        for keep in [None, Some(&subset)] {
            for layer in [DataLayerReturn::Raw, DataLayerReturn::BothLayers] {
                let got = index
                    .decode_genes::<u32>(&genes, &chunks, keep, &layer)
                    .unwrap();
                let want = reader
                    .read_genes_sparse::<u32>(&genes, keep, &layer)
                    .unwrap();
                assert_eq!(got.shape, want.shape);
                assert_eq!(got.indptr, want.indptr);
                assert_eq!(got.indices, want.indices);
                assert_eq!(got.data, want.data);
                assert_eq!(got.data_2, want.data_2);
            }
        }
    }

    #[test]
    fn test_chunk_index_decode_gene_chunks_matches_reader() {
        let (_dir, path) = write_store();
        let gene_path = write_gene_store(&path);
        let file = std::fs::read(&gene_path).unwrap();
        let index = index_of(&file, &gene_path);
        let reader = ParallelSparseReader::new(&gene_path).unwrap();

        let genes: Vec<usize> = (0..N_GENES).rev().collect();
        let chunks = gene_chunks(&index, &file, &genes);
        let got = index.decode_gene_chunks(&genes, &chunks).unwrap();
        let want = reader.read_gene_parallel(&genes).unwrap();
        assert_eq!(got.len(), want.len());
        for ((a, b), &g) in got.iter().zip(&want).zip(&genes) {
            assert_eq!(a.original_index, g);
            assert_genes_equal(a, b, true);
        }

        let err = index.decode_gene_chunks(&genes, &chunks[1..]);
        assert!(matches!(err, Err(ScDataErrors::InvalidArgument(_))));
        let cell_file = std::fs::read(&path).unwrap();
        let err = index_of(&cell_file, &path).decode_gene_chunks(&[], &[]);
        assert!(matches!(err, Err(ScDataErrors::ReaderModeMismatch { .. })));
    }

    #[test]
    fn test_chunk_index_mode_mismatch_and_corrupt_gene_chunk() {
        let (_dir, path) = write_store();
        let cell_file = std::fs::read(&path).unwrap();
        let cell_index = index_of(&cell_file, &path);
        let err = cell_index.decode_genes::<u32>(&[], &[], None, &DataLayerReturn::Raw);
        assert!(matches!(err, Err(ScDataErrors::ReaderModeMismatch { .. })));

        let gene_path = write_gene_store(&path);
        let mut file = std::fs::read(&gene_path).unwrap();
        let index = index_of(&file, &gene_path);
        let err = index.decode_cells::<u32>(&[], &[], &DataLayerReturn::Raw);
        assert!(matches!(err, Err(ScDataErrors::ReaderModeMismatch { .. })));

        // flip a byte in the middle of the stored payload: the tail of the
        // range may be alignment padding the checksum does not cover
        let r = index.chunk_range(0).unwrap();
        let stored = u64::from_le_bytes(file[r.start as usize..][..8].try_into().unwrap());
        file[r.start as usize + 8 + stored as usize / 2] ^= 0xff;
        let chunk = &file[r.start as usize..r.end as usize];
        let err = index.decode_genes::<u32>(&[0], &[chunk], None, &DataLayerReturn::Raw);
        assert!(matches!(err, Err(ScDataErrors::V4ChunkCorrupt(_))));
        for bad in [N_GENES, usize::MAX] {
            assert!(matches!(
                index.chunk_range(bad),
                Err(ScDataErrors::ChunkIndexNotFound(_))
            ));
        }
    }

    /// Decode every gene of a gene store through the index and compare with
    /// the reader, for each layer request; a request the store cannot serve
    /// must fail on both.
    ///
    /// ### Params
    ///
    /// * `gene_path` - The gene store
    fn assert_gene_decode_matches_reader(gene_path: &str) {
        let file = std::fs::read(gene_path).unwrap();
        let index = index_of(&file, gene_path);
        let reader = ParallelSparseReader::new(gene_path).unwrap();
        let genes: Vec<usize> = (0..N_GENES).rev().collect();
        let chunks = gene_chunks(&index, &file, &genes);
        for layer in [DataLayerReturn::Raw, DataLayerReturn::BothLayers] {
            let got = index.decode_genes::<u32>(&genes, &chunks, None, &layer);
            let want = reader.read_genes_sparse::<u32>(&genes, None, &layer);
            match (got, want) {
                (Ok(got), Ok(want)) => {
                    assert_eq!(got.indptr, want.indptr);
                    assert_eq!(got.indices, want.indices);
                    assert_eq!(got.data, want.data);
                    assert_eq!(got.data_2, want.data_2);
                }
                (Err(_), Err(_)) => {}
                (got, want) => panic!(
                    "index and reader disagree on {layer:?}: {:?} vs {:?}",
                    got.err(),
                    want.err()
                ),
            }
        }
    }

    /// A cell store whose norm is always derived (no verbatim chunk), so its
    /// norm kind can be anything, with its gene store next to it.
    ///
    /// ### Params
    ///
    /// * `norm` - Norm kind of the store
    ///
    /// ### Returns
    ///
    /// The temp dir guard, the cell store and the gene store paths.
    fn write_derived_store(norm: NormKind) -> (tempfile::TempDir, String, String) {
        let (dir, paths) = scratch(1);
        let target = if norm == NormKind::None { 0.0 } else { TARGET };
        let kind = if norm == NormKind::None {
            crate::store::v5::FeatureKind::Snp
        } else {
            crate::store::v5::FeatureKind::Gene
        };
        let mut w = CellGeneSparseWriter::new(&paths[0], true, N_CELLS, N_GENES, target)
            .unwrap()
            .with_kinds(kind, norm)
            .unwrap();
        for c in 0..N_CELLS {
            let (a, b) = ((c % N_GENES) as u32, ((c + 3) % N_GENES) as u32);
            let (genes, counts) = if a < b {
                ([a, b], [1u32, c as u32 + 1])
            } else {
                ([b, a], [c as u32 + 1, 1])
            };
            w.write_cell_layers(c, &genes, &[&counts], true).unwrap();
        }
        w.finalise().unwrap();
        let gene_path = write_gene_store(&paths[0]);
        (dir, paths[0].clone(), gene_path)
    }

    #[test]
    fn test_chunk_index_decode_tf_idf_gene_store() {
        let (_dir, path, gene_path) = write_derived_store(NormKind::LogCpm);
        let idf =
            crate::store::v5::tf_idf_weights(&ParallelSparseReader::new(&gene_path).unwrap(), None)
                .unwrap();
        crate::store::v5::set_tf_idf(&[&path, &gene_path], &idf, 1e4).unwrap();
        assert_eq!(
            ParallelSparseReader::new(&gene_path).unwrap().norm_kind(),
            NormKind::TfIdf
        );
        assert_gene_decode_matches_reader(&gene_path);
    }

    #[test]
    fn test_chunk_index_decode_gene_store_without_norm() {
        let (_dir, _path, gene_path) = write_derived_store(NormKind::None);
        let file = std::fs::read(&gene_path).unwrap();
        let index = index_of(&file, &gene_path);
        let genes: Vec<usize> = (0..N_GENES).collect();
        let chunks = gene_chunks(&index, &file, &genes);
        assert!(
            index
                .decode_genes::<u32>(&genes, &chunks, None, &DataLayerReturn::BothLayers)
                .is_err(),
            "a store without a norm cannot serve one"
        );
        assert_gene_decode_matches_reader(&gene_path);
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
