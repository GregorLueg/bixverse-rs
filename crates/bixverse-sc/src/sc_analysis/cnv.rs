//! Expression-only copy number inference over the store.
//!
//! `cnv-sc-rs` (a port of numbat's expression path) reads its counts through
//! the [`CellBlocks`] trait: a fixed number of passes over the cells, block by
//! block, never more than one block resident. [`StoreBlocks`] implements it
//! on the cell-major file, so the counts never have to be in memory as a
//! whole. Each block is read raw and restricted to the genes with a locus, in
//! the caller's gene order, which is the order `chrom`, `start` and `end` are
//! given in.

use cnv_sc_rs::cnv::{CnvParams, CnvResult, run_cnv};
use cnv_sc_rs::errors::CnvErrors;
use cnv_sc_rs::genome::{CellBlocks, CsrCounts, EXCLUDE_HG19, EXCLUDE_HG38};
use cnv_sc_rs::reference::Reference;
use serde::Deserialize;

/// The underlying crate, for its result and reference types.
pub use cnv_sc_rs;

use crate::prelude::*;
use bixverse_sc_data::store::chunk::{INDEX_DROPPED, gene_subset_map};

////////////
// Params //
////////////

/// The keys a [`CnvParams`] is built from. Every key is optional: a missing
/// one keeps the `cnv-sc-rs` default (numbat's), an unknown one is an error.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CnvScParamsSpec {
    /// Excluded regions: `"hg38"` (default), `"hg19"` or `"none"`.
    pub exclude: Option<String>,
    /// Running-mean window in kept genes.
    pub window: Option<usize>,
    /// Symmetric cap on the log-ratio.
    pub cap: Option<f64>,
    /// Kept genes per bin.
    pub bin_size: Option<usize>,
    /// Leaf clusters of the k-cut.
    pub init_k: Option<usize>,
    /// Groups need more than this many cells.
    pub min_cells: Option<usize>,
    /// HMM transition probability between copy number states.
    pub t: Option<f64>,
    /// `log2` fold change of a single-copy event.
    pub logphi_min: Option<f64>,
    /// Segments up to this many genes are smoothed away.
    pub min_genes: Option<usize>,
    /// Consensus: segments with a lower LLR count as neutral.
    pub min_llr: Option<f64>,
    /// Consensus: overlap fraction that links two segments.
    pub min_overlap: Option<f64>,
    /// Segments with a higher mean `p_cnv` entropy are not confident.
    pub max_entropy: Option<f64>,
    /// Probability threshold of the multi-state test.
    pub p_multi: Option<f64>,
    /// Cells per block read from the store.
    pub block_cells: Option<usize>,
}

impl TryFrom<CnvScParamsSpec> for CnvParams {
    type Error = String;

    /// Apply the given keys onto the `cnv-sc-rs` defaults.
    ///
    /// ### Params
    ///
    /// * `s` - The keys
    ///
    /// ### Returns
    ///
    /// The [`CnvParams`], or an error naming an unknown `exclude`. Ranges are
    /// checked by `cnv-sc-rs` on use.
    fn try_from(s: CnvScParamsSpec) -> Result<Self, String> {
        let mut p = CnvParams::default();
        if let Some(v) = s.exclude.as_deref() {
            p.exclude = match v.to_lowercase().as_str() {
                "hg38" => EXCLUDE_HG38.to_vec(),
                "hg19" => EXCLUDE_HG19.to_vec(),
                "none" => Vec::new(),
                _ => return Err(format!("Invalid CNV exclude: {v}")),
            };
        }
        let set = |dst: &mut usize, v: Option<usize>| v.into_iter().for_each(|v| *dst = v);
        let setf = |dst: &mut f64, v: Option<f64>| v.into_iter().for_each(|v| *dst = v);
        set(&mut p.smooth.window, s.window);
        setf(&mut p.smooth.cap, s.cap);
        set(&mut p.smooth.bin_size, s.bin_size);
        set(&mut p.init_k, s.init_k);
        set(&mut p.min_cells, s.min_cells);
        setf(&mut p.hmm.t, s.t);
        setf(&mut p.hmm.logphi_min, s.logphi_min);
        set(&mut p.min_genes, s.min_genes);
        setf(&mut p.consensus.min_llr, s.min_llr);
        setf(&mut p.consensus.min_overlap, s.min_overlap);
        setf(&mut p.max_entropy, s.max_entropy);
        setf(&mut p.p_multi, s.p_multi);
        set(&mut p.block_cells, s.block_cells);
        Ok(p)
    }
}

/////////////////
// StoreBlocks //
/////////////////

/// The cell-major file as a [`CellBlocks`] source over a cell and gene subset.
///
/// Row `i` is store cell `cells[i]`; column `j` is store gene `genes[j]`.
/// Each block is decoded raw, then filtered to the selected genes into
/// buffers owned by the call, so only one block of counts is ever resident.
pub struct StoreBlocks<'a, R: SingleCellReading> {
    /// Reader over the cell-major file
    reader: &'a R,
    /// Store cell per row
    cells: &'a [usize],
    /// Output column per store gene, [`INDEX_DROPPED`] if not selected
    col: Vec<u32>,
    /// Number of selected genes
    n_genes: usize,
}

impl<'a, R: SingleCellReading> StoreBlocks<'a, R> {
    /// Wrap a reader.
    ///
    /// ### Params
    ///
    /// * `reader` - Reader over the cell-major file
    /// * `cells` - Store cells, 0-indexed, in row order
    /// * `genes` - Store genes, 0-indexed, in column order; unique
    ///
    /// ### Returns
    ///
    /// The source, or an `InvalidArgument` error for a gene-major reader, a
    /// cell out of range, or a gene out of range or repeated. Checking here
    /// keeps these errors typed: inside a block they could only surface as
    /// `cnv-sc-rs`'s string-carrying `CountSource`.
    pub fn new(reader: &'a R, cells: &'a [usize], genes: &[usize]) -> Result<Self, ScErrors> {
        if !reader.is_cell_based() {
            return Err(CoreErrors::InvalidArgument(
                "CNV inference reads the cell-major file; got a gene-major reader".into(),
            )
            .into());
        }
        let total_cells = reader.dims().total_cells;
        if let Some(&bad) = cells.iter().find(|&&c| c >= total_cells) {
            return Err(CoreErrors::InvalidArgument(format!(
                "CNV cell {bad} is out of range for a store of {total_cells} cells"
            ))
            .into());
        }
        let col = gene_subset_map(genes, reader.dims().total_genes)?;
        Ok(Self {
            reader,
            cells,
            col,
            n_genes: genes.len(),
        })
    }
}

impl<R: SingleCellReading> CellBlocks for StoreBlocks<'_, R> {
    /// Number of rows.
    ///
    /// ### Returns
    ///
    /// The number of selected cells.
    fn n_cells(&self) -> usize {
        self.cells.len()
    }

    /// Number of columns.
    ///
    /// ### Returns
    ///
    /// The number of selected genes.
    fn n_genes(&self) -> usize {
        self.n_genes
    }

    /// Decode rows `lo..hi`, restricted to the selected genes, and hand them
    /// to `f`.
    ///
    /// ### Params
    ///
    /// * `lo` - First row of the block
    /// * `hi` - One past the last row
    /// * `f` - Consumer of the block's raw counts
    ///
    /// ### Returns
    ///
    /// What `f` returns, `InvalidParameter` for a range outside the rows, or
    /// `CountSource` when the store read fails or the block holds more than
    /// `u32::MAX` entries.
    fn with_block<T>(
        &self,
        lo: usize,
        hi: usize,
        f: impl FnOnce(&CsrCounts<'_>) -> Result<T, CnvErrors>,
    ) -> Result<T, CnvErrors> {
        if lo > hi || hi > self.cells.len() {
            return Err(CnvErrors::InvalidParameter {
                name: "block",
                value: format!("{lo}..{hi}"),
                expected: "a range within 0..n_cells",
            });
        }
        let csr: CompressedSparseData2<u32, f32> = self
            .reader
            .read_cells_sparse(&self.cells[lo..hi], &DataLayerReturn::Raw)
            .map_err(|e| CnvErrors::CountSource(e.to_string()))?;

        let mut indptr = Vec::with_capacity(hi - lo + 1);
        let mut indices = Vec::with_capacity(csr.indices.len());
        let mut data = Vec::with_capacity(csr.data.len());
        indptr.push(0u32);
        for w in csr.indptr.windows(2) {
            for k in w[0] as usize..w[1] as usize {
                let j = self.col[csr.indices[k] as usize];
                if j != INDEX_DROPPED {
                    indices.push(j);
                    data.push(csr.data[k]);
                }
            }
            indptr.push(u32::try_from(indices.len()).map_err(|_| {
                CnvErrors::CountSource(format!(
                    "block {lo}..{hi} has more than u32::MAX entries; lower block_cells"
                ))
            })?);
        }
        f(&CsrCounts::new(&indptr, &indices, &data, self.n_genes)?)
    }
}

//////////////
// Pipeline //
//////////////

/// Expression-only CNV inference over the counts on disk (numbat tier 0).
///
/// Streams the cell-major file through `cnv_sc_rs::cnv::run_cnv`. Reference
/// cells are given as rows, i.e. positions in `cell_indices`.
///
/// ### Params
///
/// * `cell_reader` - Reader over the cell-major file
/// * `cell_indices` - Store cells to run, 0-indexed; row order of the result
/// * `gene_indices` - Store genes with a locus, 0-indexed; the order of
///   `chrom`, `start` and `end`
/// * `chrom` - Chromosome id per gene (1 to 22)
/// * `start` - Gene start in bp
/// * `end` - Gene end in bp
/// * `reference` - Reference profiles, or reference rows (pooled or grouped)
/// * `params` - `None` for numbat's defaults
/// * `verbosity` - Stage timing lines at `Normal`
///
/// ### Returns
///
/// The `cnv-sc-rs` result. Cell indices refer to positions in
/// `cell_indices`. Gene indices in `bins` (`kept`, bin bounds) are in genomic
/// order; `order.perm` maps a genomic index to its position in
/// `gene_indices`.
#[allow(clippy::too_many_arguments)]
pub fn run_cnv_sc<R: SingleCellReading>(
    cell_reader: &R,
    cell_indices: &[usize],
    gene_indices: &[usize],
    chrom: &[u32],
    start: &[u64],
    end: &[u64],
    reference: &Reference<'_, f32>,
    params: Option<CnvParams>,
    verbosity: Verbosity,
) -> Result<CnvResult<f32>, ScErrors> {
    let counts = StoreBlocks::new(cell_reader, cell_indices, gene_indices)?;
    Ok(run_cnv(
        &counts, chrom, start, end, reference, params, verbosity,
    )?)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use bixverse_sc_data::store::writer::CellGeneSparseWriter;
    use tempfile::{NamedTempFile, TempPath};

    const N_CELLS: usize = 640;
    const N_GENES: usize = 440;
    /// Genes on chromosomes 1 to 4, 100 each; the last 40 have no locus.
    const N_LOCUS: usize = 400;
    const SIZE_FACTOR: f32 = 1e4;

    /// Deterministic value in `[0, 1)`.
    fn hash01(a: usize, b: usize) -> f64 {
        let mut h = (a as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((b as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F));
        h ^= h >> 29;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 32;
        (h >> 40) as f64 / (1u64 << 24) as f64
    }

    /// `dense[cell][gene]`: the second half of the cells gains chromosome 2
    /// and loses the first half of chromosome 3.
    fn synthetic_counts() -> Vec<Vec<u32>> {
        (0..N_CELLS)
            .map(|cell| {
                (0..N_GENES)
                    .map(|gene| {
                        let mut mu = 0.5 + 6.0 * hash01(gene, 1);
                        if cell >= N_CELLS / 2 {
                            if (100..200).contains(&gene) {
                                mu *= 1.5;
                            } else if (200..250).contains(&gene) {
                                mu *= 0.5;
                            }
                        }
                        (mu * 2.0 * hash01(cell, gene + 3)) as u32
                    })
                    .collect()
            })
            .collect()
    }

    /// Write the cell-major store.
    fn write_cells(dense: &[Vec<u32>]) -> TempPath {
        let path = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        let mut w =
            CellGeneSparseWriter::new(path.to_str().unwrap(), true, N_CELLS, N_GENES, SIZE_FACTOR)
                .unwrap();
        for (cell, row) in dense.iter().enumerate() {
            let (mut raw, mut idx) = (Vec::new(), Vec::new());
            for (gene, &v) in row.iter().enumerate() {
                if v > 0 {
                    raw.push(v);
                    idx.push(gene as u32);
                }
            }
            w.write_cell_chunk(CsrCellChunk::from_data(&raw, &idx, cell, SIZE_FACTOR, true))
                .unwrap();
        }
        w.finalise().unwrap();
        path
    }

    /// Loci of the selected genes, in selection order.
    fn loci(genes: &[usize]) -> (Vec<u32>, Vec<u64>, Vec<u64>) {
        let chrom = genes.iter().map(|&g| (g / 100 + 1) as u32).collect();
        let start: Vec<u64> = genes.iter().map(|&g| (g % 100) as u64 * 10_000).collect();
        let end = start.iter().map(|s| s + 5_000).collect();
        (chrom, start, end)
    }

    #[test]
    fn test_cnv_store_matches_in_memory() {
        let dense = synthetic_counts();
        let path = write_cells(&dense);
        let reader = ParallelSparseReader::new(path.to_str().unwrap()).unwrap();

        // every third cell skipped, genes given in reverse to exercise the remap
        let cells: Vec<usize> = (0..N_CELLS).filter(|c| c % 3 != 1).collect();
        let genes: Vec<usize> = (0..N_LOCUS).rev().collect();
        let (chrom, start, end) = loci(&genes);
        let ref_rows: Vec<u32> = (0..cells.len() as u32)
            .filter(|&r| cells[r as usize] < N_CELLS / 2)
            .collect();
        let reference = Reference::Cells(&ref_rows);

        // in-memory CSR over the same subset
        let (mut indptr, mut indices, mut data) = (vec![0u32], Vec::new(), Vec::new());
        for &c in &cells {
            for (j, &g) in genes.iter().enumerate() {
                if dense[c][g] > 0 {
                    indices.push(j as u32);
                    data.push(dense[c][g]);
                }
            }
            indptr.push(indices.len() as u32);
        }
        let mem_counts = CsrCounts::new(&indptr, &indices, &data, genes.len()).unwrap();
        let mem = run_cnv::<f32>(
            &mem_counts,
            &chrom,
            &start,
            &end,
            &reference,
            None,
            Verbosity::Quiet,
        )
        .unwrap();

        // several blocks, so block boundaries are exercised
        let params = CnvParams::try_from(CnvScParamsSpec {
            block_cells: Some(97),
            ..Default::default()
        })
        .unwrap();
        let disk = run_cnv_sc(
            &reader,
            &cells,
            &genes,
            &chrom,
            &start,
            &end,
            &reference,
            Some(params),
            Verbosity::Quiet,
        )
        .unwrap();

        assert_eq!(disk.cells, mem.cells);
        assert_eq!(disk.refs, mem.refs);
        assert_eq!(disk.bins.data, mem.bins.data);
        assert_eq!(disk.consensus.len(), mem.consensus.len());
        for (a, b) in disk.consensus.iter().zip(&mem.consensus) {
            assert_eq!((a.chrom, a.start, a.end), (b.chrom, b.start, b.end));
            assert_eq!(format!("{:?}", a.state), format!("{:?}", b.state));
        }
        let (dc, mc) = (disk.clones.unwrap(), mem.clones.unwrap());
        assert_eq!(dc.p_tumour, mc.p_tumour);
    }

    #[test]
    fn test_cnv_params_spec_rejects_unknown() {
        let bad = CnvScParamsSpec {
            exclude: Some("hg37".into()),
            ..Default::default()
        };
        assert!(CnvParams::try_from(bad).is_err());
        let none = CnvParams::try_from(CnvScParamsSpec {
            exclude: Some("none".into()),
            window: Some(51),
            ..Default::default()
        })
        .unwrap();
        assert!(none.exclude.is_empty());
        assert_eq!(none.smooth.window, 51);
    }

    #[test]
    fn test_store_blocks_rejects_repeated_gene() {
        let path = write_cells(&synthetic_counts());
        let reader = ParallelSparseReader::new(path.to_str().unwrap()).unwrap();
        let cells = [0usize, 1];
        let message = |genes: &[usize]| match StoreBlocks::new(&reader, &cells, genes) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{genes:?} was accepted"),
        };
        assert!(message(&[3, 3]).contains("repeated"));
        assert!(message(&[N_GENES]).contains("out of range"));
    }

    /// A cell outside the store and a gene-major reader are refused up front
    /// as typed errors, not as a `CountSource` string from inside a block.
    #[test]
    fn test_store_blocks_rejects_bad_cells_and_gene_reader() {
        let path = write_cells(&synthetic_counts());
        let reader = ParallelSparseReader::new(path.to_str().unwrap()).unwrap();
        let genes = [0usize, 1];
        assert!(matches!(
            StoreBlocks::new(&reader, &[0, N_CELLS], &genes),
            Err(ScErrors::Core(CoreErrors::InvalidArgument(m))) if m.contains("out of range")
        ));

        let gene_path = NamedTempFile::with_suffix(".bin").unwrap().into_temp_path();
        bixverse_sc_data::store::gene_file::write_gene_file(
            path.to_str().unwrap(),
            gene_path.to_str().unwrap(),
            None,
            false,
        )
        .unwrap();
        let gene_reader = ParallelSparseReader::new(gene_path.to_str().unwrap()).unwrap();
        assert!(matches!(
            StoreBlocks::new(&gene_reader, &[0, 1], &genes),
            Err(ScErrors::Core(CoreErrors::InvalidArgument(m))) if m.contains("gene-major")
        ));
    }

    /// A block range outside the rows is the one error left to `with_block`.
    #[test]
    fn test_store_blocks_rejects_bad_block_range() {
        let path = write_cells(&synthetic_counts());
        let reader = ParallelSparseReader::new(path.to_str().unwrap()).unwrap();
        let cells = [0usize, 1, 2];
        let blocks = StoreBlocks::new(&reader, &cells, &[0, 1]).unwrap();
        assert!(matches!(
            blocks.with_block(2, 1, |_| Ok(())),
            Err(CnvErrors::InvalidParameter { name: "block", .. })
        ));
        assert!(matches!(
            blocks.with_block(0, 4, |_| Ok(())),
            Err(CnvErrors::InvalidParameter { name: "block", .. })
        ));
        assert!(blocks.with_block(0, 3, |_| Ok(())).is_ok());
    }
}
