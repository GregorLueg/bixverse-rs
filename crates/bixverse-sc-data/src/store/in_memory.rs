//! An in-memory [`SingleCellReading`] store over borrowed sparse buffers.
//!
//! The readers were built around the binary format on disk, but plenty of
//! counts already sit in memory: a scipy CSR from AnnData, an R `dgRMatrix`,
//! metacells, a cell subset read off the store. [`InMemoryCounts`] presents
//! such a matrix through the same trait without copying it.
//!
//! The matrix stays in whichever layout it arrived in. Reads along its
//! compressed axis slice it directly. Reads along the other axis transpose only
//! the requested block: each run is binary searched to the span of the
//! requested indices, so a contiguous batch of genes touches only its own
//! entries, and no full transpose is ever held. One index at a time along the
//! other axis (a `read_cell` loop over a gene-major matrix) pays that binary
//! search per run on every call, so hand such callers the layout they read
//! along.
//!
//! [`InMemoryCounts::cells`] and [`InMemoryCounts::genes`] hand out the two
//! views. Both are the same type and serve both kinds of read; they differ only
//! in the orientation they report, which is what the drivers check.

use indexmap::IndexSet;
use num_traits::{FromPrimitive, ToPrimitive};
use rayon::prelude::*;

use crate::prelude::*;
use crate::store::{
    chunk::{
        CscGeneChunk, CsrCellChunk, DataLayerReturn, INDEX_DROPPED, RawCounts, RunSource,
        extend_raw_checked, norm_value,
    },
    reader::{ParallelSparseReader, SingleCellReading, StoreDims, cell_row_map, read_fused},
};

////////////////////
// InMemoryCounts //
////////////////////

/// Where the normalised layer of an [`InMemoryCounts`] comes from.
#[derive(Clone, Copy, Debug)]
pub enum NormLayer<'a> {
    /// One value per stored entry, in storage order.
    Stored(&'a [f32]),
    /// Derived on read as `ln1p(count / library_size * target_size)`, bit for
    /// bit what the store derives.
    Derived {
        /// Library size the counts are scaled to.
        target_size: f32,
    },
}

/// A compressed sparse count matrix over `(cells, genes)`, borrowed.
///
/// Holds the caller's buffers plus the per-cell library sizes, summed once.
/// Read it through [`Self::cells`] or [`Self::genes`].
pub struct InMemoryCounts<'a, T = u32, I = u32> {
    /// Stored counts. Non-negative integers that fit `u32`, checked in
    /// [`Self::new`].
    values: &'a [T],
    /// Minor-axis index of each stored count, strictly increasing per run.
    indices: &'a [I],
    /// Run offsets along the compressed axis.
    indptr: Vec<usize>,
    /// `true` for CSR (one run per cell), `false` for CSC (one run per gene).
    cell_major: bool,
    /// `(cells, genes)`.
    shape: (usize, usize),
    /// The normalised layer.
    norm: NormLayer<'a>,
    /// Library size the normalised layer is scaled to, when known.
    target_size: Option<f32>,
    /// Total raw counts per cell.
    library_sizes: Vec<usize>,
    /// Per-cell f32 totals, summed sequentially in gene order as the store
    /// does. Only filled for [`NormLayer::Derived`].
    norm_totals: Vec<f32>,
}

impl<'a, T, I> InMemoryCounts<'a, T, I>
where
    T: Copy + ToPrimitive + Send + Sync,
    I: Copy + ToPrimitive + Send + Sync,
{
    /// Wrap borrowed compressed sparse buffers.
    ///
    /// ### Params
    ///
    /// * `values` - Stored counts, non-negative integers that fit `u32`
    /// * `indices` - Minor-axis index of each count, strictly increasing within
    ///   each run
    /// * `indptr` - Run offsets, one more than the compressed axis
    /// * `cell_major` - `true` when the runs are cells (CSR), `false` when they
    ///   are genes (CSC)
    /// * `shape` - `(cells, genes)`
    /// * `norm` - Where the normalised layer comes from
    /// * `target_size` - Library size a stored layer was scaled to, if known.
    ///   Ignored for [`NormLayer::Derived`], which carries its own
    ///
    /// ### Returns
    ///
    /// The counts, or [`ScDataErrors::InvalidArgument`] for buffers that
    /// disagree, an index out of range or out of order, a count that is not a
    /// non-negative integer within `u32`, or more than `u32::MAX` entries.
    pub fn new(
        values: &'a [T],
        indices: &'a [I],
        indptr: Vec<usize>,
        cell_major: bool,
        shape: (usize, usize),
        norm: NormLayer<'a>,
        target_size: Option<f32>,
    ) -> Result<Self, ScDataErrors> {
        let invalid = |msg: &str| Err(ScDataErrors::InvalidArgument(msg.to_string()));
        let (n_major, n_minor) = if cell_major {
            shape
        } else {
            (shape.1, shape.0)
        };
        let nnz = values.len();

        if indices.len() != nnz
            || indptr.len() != n_major + 1
            || indptr[0] != 0
            || indptr[n_major] != nnz
            || !indptr.is_sorted()
        {
            return invalid("sparse buffers disagree with each other or with the shape");
        }
        if nnz > u32::MAX as usize || shape.0 > u32::MAX as usize || shape.1 > u32::MAX as usize {
            return invalid("more than u32::MAX entries, cells or genes");
        }
        if matches!(norm, NormLayer::Stored(layer) if layer.len() != nnz) {
            return invalid("the stored norm layer must have one value per stored count");
        }

        let valid = (0..n_major).into_par_iter().all(|r| {
            let mut previous: Option<u32> = None;
            (indptr[r]..indptr[r + 1]).all(|p| {
                let index_ok = match indices[p].to_u32() {
                    Some(j) if (j as usize) < n_minor && previous.is_none_or(|q| q < j) => {
                        previous = Some(j);
                        true
                    }
                    _ => false,
                };
                index_ok
                    && values[p]
                        .to_f64()
                        .is_some_and(|v| v >= 0.0 && v.fract() == 0.0 && v <= u32::MAX as f64)
            })
        });
        if !valid {
            return invalid(
                "indices must be in range and strictly increasing within each run, and counts \
                 non-negative integers that fit u32",
            );
        }

        let mut counts = Self {
            values,
            indices,
            indptr,
            cell_major,
            shape,
            norm,
            target_size: match norm {
                NormLayer::Derived { target_size } => Some(target_size),
                NormLayer::Stored(_) => target_size,
            },
            library_sizes: Vec::new(),
            norm_totals: Vec::new(),
        };
        counts.library_sizes = counts.cell_library_sizes();
        if matches!(norm, NormLayer::Derived { .. }) {
            counts.norm_totals = counts.cell_norm_totals();
        }
        Ok(counts)
    }

    /// Cell-major view, for drivers that want the cell orientation.
    ///
    /// ### Returns
    ///
    /// The reader, reporting `is_cell_based() == true`.
    pub fn cells(&self) -> InMemorySparseReader<'_, T, I> {
        InMemorySparseReader {
            counts: self,
            cell_based: true,
        }
    }

    /// Gene-major view, for drivers that want the gene orientation.
    ///
    /// ### Returns
    ///
    /// The reader, reporting `is_cell_based() == false`.
    pub fn genes(&self) -> InMemorySparseReader<'_, T, I> {
        InMemorySparseReader {
            counts: self,
            cell_based: false,
        }
    }

    /// Runs along the compressed axis.
    fn n_major(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Length of the other axis.
    fn n_minor(&self) -> usize {
        if self.cell_major {
            self.shape.1
        } else {
            self.shape.0
        }
    }

    /// Raw count at storage position `p`. Checked in [`Self::new`].
    #[inline(always)]
    fn raw(&self, p: usize) -> u32 {
        self.values[p].to_u32().unwrap_or(0)
    }

    /// Minor-axis index at storage position `p`. Checked in [`Self::new`].
    #[inline(always)]
    fn idx(&self, p: usize) -> u32 {
        self.indices[p].to_u32().unwrap_or(0)
    }

    /// Normalised value at storage position `p`, which belongs to `cell`.
    #[inline(always)]
    fn norm_at(&self, p: usize, cell: usize) -> f32 {
        match self.norm {
            NormLayer::Stored(layer) => layer[p],
            NormLayer::Derived { target_size } => {
                norm_value(self.raw(p) as f32, self.norm_totals[cell], target_size)
            }
        }
    }

    /// Total raw counts per cell, accumulated in `u64`.
    ///
    /// ### Returns
    ///
    /// One library size per cell.
    fn cell_library_sizes(&self) -> Vec<usize> {
        if self.cell_major {
            return (0..self.n_major())
                .into_par_iter()
                .map(|c| {
                    (self.indptr[c]..self.indptr[c + 1])
                        .map(|p| self.raw(p) as u64)
                        .sum::<u64>() as usize
                })
                .collect();
        }

        // gene-major: scatter-add, one accumulator per contiguous gene block
        let n_cells = self.shape.0;
        thread_chunks(self.n_major())
            .par_iter()
            .map(|&(gene_start, gene_end)| {
                let mut acc = vec![0u64; n_cells];
                for p in self.indptr[gene_start]..self.indptr[gene_end] {
                    acc[self.idx(p) as usize] += self.raw(p) as u64;
                }
                acc
            })
            .reduce(
                || vec![0u64; n_cells],
                |mut a, b| {
                    for (total, add) in a.iter_mut().zip(&b) {
                        *total += add;
                    }
                    a
                },
            )
            .into_iter()
            .map(|x| x as usize)
            .collect()
    }

    /// Per-cell f32 totals for the derived norm layer.
    ///
    /// One sequential f32 accumulator per cell in ascending gene order, which
    /// is the store's rounding: the total feeds the normalisation, so its bits
    /// are part of the derived values.
    ///
    /// ### Returns
    ///
    /// One total per cell.
    fn cell_norm_totals(&self) -> Vec<f32> {
        if self.cell_major {
            return (0..self.n_major())
                .into_par_iter()
                .map(|c| {
                    (self.indptr[c]..self.indptr[c + 1])
                        .map(|p| self.raw(p) as f32)
                        .sum()
                })
                .collect();
        }
        // walking genes in order visits each cell's entries in gene order
        let mut totals = vec![0.0_f32; self.shape.0];
        for p in 0..self.values.len() {
            totals[self.idx(p) as usize] += self.raw(p) as f32;
        }
        totals
    }

    /// One compressed run, borrowed.
    ///
    /// ### Params
    ///
    /// * `run` - Run index along the compressed axis
    ///
    /// ### Returns
    ///
    /// The run, or [`ScDataErrors::ChunkIndexNotFound`] past the axis.
    fn major_run(&self, run: usize) -> Result<MajorRun<'_, 'a, T, I>, ScDataErrors> {
        if run >= self.n_major() {
            return Err(ScDataErrors::ChunkIndexNotFound(run));
        }
        Ok(MajorRun {
            counts: self,
            run,
            lo: self.indptr[run],
            hi: self.indptr[run + 1],
        })
    }

    /// Transpose the requested minor-axis runs out of the matrix.
    ///
    /// The sorted request is cut into contiguous groups, transposed in
    /// parallel. Per group, each compressed run is binary searched to the span
    /// between the group's smallest and largest index, then a count pass and a
    /// fill pass scatter the entries into the group's own slice of the output.
    /// Walking the compressed axis in order keeps every output run's indices
    /// ascending. Stored zeros are kept, as in the matrix.
    ///
    /// ### Params
    ///
    /// * `wanted` - Minor-axis indices, any order, duplicates allowed
    /// * `with_norm` - Fill the normalised layer as well
    ///
    /// ### Returns
    ///
    /// The block, or [`ScDataErrors::ChunkIndexNotFound`] for an index past the
    /// minor axis.
    fn minor_block(&self, wanted: &[usize], with_norm: bool) -> Result<MinorBlock, ScDataErrors> {
        let mut ids = wanted.to_vec();
        ids.sort_unstable();
        ids.dedup();
        if let Some(&past) = ids.last().filter(|&&m| m >= self.n_minor()) {
            return Err(ScDataErrors::ChunkIndexNotFound(past));
        }
        let k = ids.len();
        if k == 0 {
            return Ok(MinorBlock {
                ids,
                indptr: vec![0],
                indices: Vec::new(),
                raw: Vec::new(),
                norm: Vec::new(),
            });
        }

        let n_groups = (rayon::current_num_threads() * MINOR_GROUPS_PER_THREAD).min(k);
        let groups: Vec<&[usize]> = ids.chunks(k.div_ceil(n_groups)).collect();
        let counted: Vec<GroupCount> = groups.par_iter().map(|g| self.count_group(g)).collect();

        let mut indptr = Vec::with_capacity(k + 1);
        indptr.push(0usize);
        for &n in counted.iter().flat_map(|c| &c.counts) {
            indptr.push(indptr[indptr.len() - 1] + n);
        }
        let nnz = indptr[k];
        let group_nnz: Vec<usize> = counted.iter().map(|c| c.counts.iter().sum()).collect();
        let norm_nnz: Vec<usize> = if with_norm {
            group_nnz.clone()
        } else {
            vec![0; group_nnz.len()]
        };

        let mut indices = vec![0u32; nnz];
        let mut raw = vec![0u32; nnz];
        let mut norm = vec![0.0_f32; if with_norm { nnz } else { 0 }];
        counted
            .par_iter()
            .zip(split_parts(&mut indices, &group_nnz))
            .zip(split_parts(&mut raw, &group_nnz))
            .zip(split_parts(&mut norm, &norm_nnz))
            .for_each(|(((group, indices), raw), norm)| {
                self.fill_group(group, indices, raw, norm);
            });

        Ok(MinorBlock {
            ids,
            indptr,
            indices,
            raw,
            norm,
        })
    }

    /// Spans and entry counts of one contiguous group of minor indices.
    ///
    /// ### Params
    ///
    /// * `group` - Sorted, deduplicated minor indices
    ///
    /// ### Returns
    ///
    /// The [`GroupCount`].
    fn count_group(&self, group: &[usize]) -> GroupCount {
        let (first, last) = (group[0], group[group.len() - 1]);
        let mut slot = vec![INDEX_DROPPED; last - first + 1];
        for (s, &m) in group.iter().enumerate() {
            slot[m - first] = s as u32;
        }

        let spans: Vec<(usize, usize)> = (0..self.n_major())
            .map(|r| {
                let (lo, hi) = (self.indptr[r], self.indptr[r + 1]);
                let run = &self.indices[lo..hi];
                let a = run.partition_point(|x| (x.to_u32().unwrap_or(0) as usize) < first);
                let b =
                    a + run[a..].partition_point(|x| (x.to_u32().unwrap_or(0) as usize) <= last);
                (lo + a, lo + b)
            })
            .collect();

        let mut counts = vec![0usize; group.len()];
        for &(a, b) in &spans {
            for p in a..b {
                let s = slot[self.idx(p) as usize - first];
                if s != INDEX_DROPPED {
                    counts[s as usize] += 1;
                }
            }
        }

        GroupCount {
            first,
            slot,
            spans,
            counts,
        }
    }

    /// Scatter one group's entries into its slice of the output.
    ///
    /// ### Params
    ///
    /// * `group` - The group, from [`Self::count_group`]
    /// * `indices` - The group's slice of the output indices
    /// * `raw` - The group's slice of the raw counts
    /// * `norm` - The group's slice of the normalised values, empty to skip
    fn fill_group(
        &self,
        group: &GroupCount,
        indices: &mut [u32],
        raw: &mut [u32],
        norm: &mut [f32],
    ) {
        let mut next: Vec<usize> = group
            .counts
            .iter()
            .scan(0, |acc, &n| {
                let start = *acc;
                *acc += n;
                Some(start)
            })
            .collect();
        let with_norm = !norm.is_empty();
        for (r, &(a, b)) in group.spans.iter().enumerate() {
            for p in a..b {
                let m = self.idx(p) as usize;
                let s = group.slot[m - group.first];
                if s == INDEX_DROPPED {
                    continue;
                }
                let at = next[s as usize];
                next[s as usize] += 1;
                indices[at] = r as u32;
                raw[at] = self.raw(p);
                if with_norm {
                    norm[at] = self.norm_at(p, if self.cell_major { r } else { m });
                }
            }
        }
    }
}

impl<'a> InMemoryCounts<'a, u32, u32> {
    /// Wrap a [`CompressedSparseData2`] of either layout.
    ///
    /// ### Params
    ///
    /// * `matrix` - Shape `(cells, genes)`, raw counts in `data`, normalised
    ///   counts in `data_2`
    /// * `target_size` - Library size `data_2` was normalised against, if
    ///   known
    ///
    /// ### Returns
    ///
    /// The counts, [`SparseErrors::Data2NotAvailable`] when the normalised
    /// layer is missing, or whatever [`Self::new`] refuses.
    pub fn from_sparse(
        matrix: &'a CompressedSparseData2<u32, f32>,
        target_size: Option<f32>,
    ) -> Result<Self, ScDataErrors> {
        let norm = matrix
            .data_2
            .as_deref()
            .ok_or(SparseErrors::Data2NotAvailable)?;
        Self::new(
            &matrix.data,
            &matrix.indices,
            matrix.indptr.iter().map(|&p| p as usize).collect(),
            matches!(matrix.cs_type, CompressedSparseFormat::Csr),
            matrix.shape,
            NormLayer::Stored(norm),
            target_size,
        )
    }
}

/// One run along the compressed axis, read through the counts.
struct MajorRun<'c, 'a, T, I> {
    /// The matrix.
    counts: &'c InMemoryCounts<'a, T, I>,
    /// Run index along the compressed axis.
    run: usize,
    /// First storage position.
    lo: usize,
    /// One past the last storage position.
    hi: usize,
}

impl<T, I> MajorRun<'_, '_, T, I>
where
    T: Copy + ToPrimitive + Send + Sync,
    I: Copy + ToPrimitive + Send + Sync,
{
    /// The cell an entry belongs to.
    #[inline(always)]
    fn cell_of(&self, i: usize) -> usize {
        if self.counts.cell_major {
            self.run
        } else {
            self.counts.idx(self.lo + i) as usize
        }
    }

    /// Indices, raw counts and, if asked for, normalised values.
    fn parts(&self, with_norm: bool) -> RunParts {
        let c = self.counts;
        RunParts {
            indices: (self.lo..self.hi).map(|p| c.idx(p)).collect(),
            raw: raw_counts((self.lo..self.hi).map(|p| c.raw(p))),
            norm: if with_norm {
                (0..self.nnz()).map(|i| self.norm_at(i)).collect()
            } else {
                Vec::new()
            },
        }
    }
}

impl<T, I> RunSource for MajorRun<'_, '_, T, I>
where
    T: Copy + ToPrimitive + Send + Sync,
    I: Copy + ToPrimitive + Send + Sync,
{
    #[inline]
    fn nnz(&self) -> usize {
        self.hi - self.lo
    }

    #[inline(always)]
    fn index_at(&self, i: usize) -> u32 {
        self.counts.idx(self.lo + i)
    }

    #[inline(always)]
    fn raw_at(&self, i: usize) -> u32 {
        self.counts.raw(self.lo + i)
    }

    #[inline(always)]
    fn norm_at(&self, i: usize) -> f32 {
        self.counts.norm_at(self.lo + i, self.cell_of(i))
    }

    fn extend_indices(&self, out: &mut Vec<u32>) {
        out.extend((self.lo..self.hi).map(|p| self.counts.idx(p)));
    }

    fn extend_raw<V: FromPrimitive>(&self, out: &mut Vec<V>) -> Result<(), ScDataErrors> {
        extend_raw_checked(out, (self.lo..self.hi).map(|p| self.counts.raw(p)))
    }

    fn extend_norm(&self, out: &mut Vec<f32>) {
        out.extend((0..self.nnz()).map(|i| self.norm_at(i)));
    }
}

/// Groups per thread when transposing a minor block. More than one, so a
/// group of highly expressed genes does not hold up the rest. Not tuned.
const MINOR_GROUPS_PER_THREAD: usize = 4;

/// One contiguous group of a minor block after its count pass.
struct GroupCount {
    /// Smallest index in the group.
    first: usize,
    /// `index - first -> position in the group`, [`INDEX_DROPPED`] for gaps.
    slot: Vec<u32>,
    /// Per compressed run, the storage span inside the group's index range.
    spans: Vec<(usize, usize)>,
    /// Entries per group position.
    counts: Vec<usize>,
}

/// Cut a buffer into consecutive mutable parts of the given sizes.
///
/// ### Params
///
/// * `buf` - The buffer, at least `sizes.iter().sum()` long
/// * `sizes` - Length of each part
///
/// ### Returns
///
/// The parts, in order.
fn split_parts<'b, X>(mut buf: &'b mut [X], sizes: &[usize]) -> Vec<&'b mut [X]> {
    let mut parts = Vec::with_capacity(sizes.len());
    for &n in sizes {
        let (head, tail) = std::mem::take(&mut buf).split_at_mut(n);
        parts.push(head);
        buf = tail;
    }
    parts
}

/// Minor-axis runs transposed out of an [`InMemoryCounts`].
struct MinorBlock {
    /// The runs held, sorted and deduplicated minor-axis indices.
    ids: Vec<usize>,
    /// Offsets of each run in `ids` order.
    indptr: Vec<usize>,
    /// Compressed-axis index of each entry, ascending per run.
    indices: Vec<u32>,
    /// Raw counts.
    raw: Vec<u32>,
    /// Normalised values, empty when not asked for.
    norm: Vec<f32>,
}

impl MinorBlock {
    /// One held run.
    ///
    /// ### Params
    ///
    /// * `m` - A minor-axis index passed to [`InMemoryCounts::minor_block`]
    ///
    /// ### Returns
    ///
    /// The run, its norm slice empty when the layer was not built.
    fn run(&self, m: usize) -> SliceRun<'_> {
        let s = self
            .ids
            .binary_search(&m)
            .expect("requested when the block was built");
        let (lo, hi) = (self.indptr[s], self.indptr[s + 1]);
        SliceRun {
            indices: &self.indices[lo..hi],
            raw: &self.raw[lo..hi],
            norm: self.norm.get(lo..hi).unwrap_or_default(),
        }
    }
}

/// One run of a [`MinorBlock`].
struct SliceRun<'a> {
    /// Stored indices of the run.
    indices: &'a [u32],
    /// Raw counts of the run.
    raw: &'a [u32],
    /// Normalised values of the run, empty when not built.
    norm: &'a [f32],
}

impl SliceRun<'_> {
    /// Owned copies of the run's layers.
    fn parts(&self) -> RunParts {
        RunParts {
            indices: self.indices.to_vec(),
            raw: RawCounts::from_u32_auto(self.raw),
            norm: self.norm.to_vec(),
        }
    }
}

impl RunSource for SliceRun<'_> {
    #[inline]
    fn nnz(&self) -> usize {
        self.indices.len()
    }

    #[inline(always)]
    fn index_at(&self, i: usize) -> u32 {
        self.indices[i]
    }

    #[inline(always)]
    fn raw_at(&self, i: usize) -> u32 {
        self.raw[i]
    }

    #[inline(always)]
    fn norm_at(&self, i: usize) -> f32 {
        self.norm[i]
    }

    fn extend_indices(&self, out: &mut Vec<u32>) {
        out.extend_from_slice(self.indices);
    }

    fn extend_raw<T: FromPrimitive>(&self, out: &mut Vec<T>) -> Result<(), ScDataErrors> {
        extend_raw_checked(out, self.raw.iter().copied())
    }

    fn extend_norm(&self, out: &mut Vec<f32>) {
        out.extend_from_slice(self.norm);
    }
}

/// The layers of one run, owned, before they become a chunk.
struct RunParts {
    /// Stored indices.
    indices: Vec<u32>,
    /// Raw counts at their narrowest width.
    raw: RawCounts,
    /// Normalised values, empty when not asked for.
    norm: Vec<f32>,
}

/// Raw counts at their narrowest width, as [`RawCounts::from_u32_auto`].
fn raw_counts(vals: impl Iterator<Item = u32> + Clone) -> RawCounts {
    if vals.clone().all(|v| v <= u16::MAX as u32) {
        RawCounts::U16(vals.map(|v| v as u16).collect())
    } else {
        RawCounts::U32(vals.collect())
    }
}

//////////////////////////
// InMemorySparseReader //
//////////////////////////

/// A view of an [`InMemoryCounts`] behind the [`SingleCellReading`] interface.
///
/// Serves cell and gene reads alike; `cell_based` only sets the orientation it
/// reports. Get one from [`InMemoryCounts::cells`] or
/// [`InMemoryCounts::genes`].
pub struct InMemorySparseReader<'c, T = u32, I = u32> {
    /// The matrix.
    counts: &'c InMemoryCounts<'c, T, I>,
    /// Orientation reported to the drivers.
    cell_based: bool,
}

impl<T, I> InMemorySparseReader<'_, T, I>
where
    T: Copy + ToPrimitive + Send + Sync,
    I: Copy + ToPrimitive + Send + Sync,
{
    /// The layers of several runs along one axis, in request order.
    ///
    /// ### Params
    ///
    /// * `wanted` - Cell or gene indices
    /// * `cells` - `true` for cell runs, `false` for gene runs
    /// * `with_norm` - Fill the normalised layer
    ///
    /// ### Returns
    ///
    /// One [`RunParts`] per entry of `wanted`, or
    /// [`ScDataErrors::ChunkIndexNotFound`] past the axis.
    fn runs(
        &self,
        wanted: &[usize],
        cells: bool,
        with_norm: bool,
    ) -> Result<Vec<RunParts>, ScDataErrors> {
        let counts = self.counts;
        if cells == counts.cell_major {
            return wanted
                .par_iter()
                .map(|&r| Ok(counts.major_run(r)?.parts(with_norm)))
                .collect();
        }
        let block = counts.minor_block(wanted, with_norm)?;
        Ok(wanted.par_iter().map(|&m| block.run(m).parts()).collect())
    }

    /// A cell chunk from its layers.
    fn cell_chunk(&self, cell: usize, parts: RunParts) -> CsrCellChunk {
        CsrCellChunk {
            data_raw: parts.raw,
            data_norm: parts.norm,
            library_size: self.counts.library_sizes[cell],
            indices: parts.indices,
            original_index: cell,
            to_keep: true,
        }
    }

    /// A gene chunk from its layers.
    fn gene_chunk(gene: usize, parts: RunParts) -> CscGeneChunk {
        CscGeneChunk {
            nnz: parts.indices.len(),
            data_raw: parts.raw,
            data_norm: parts.norm,
            indices: parts.indices,
            original_index: gene,
            to_keep: true,
        }
    }

    /// Several runs along one axis straight into one sparse matrix.
    ///
    /// ### Params
    ///
    /// * `wanted` - Cell or gene indices, in output order
    /// * `cells` - `true` for cell runs, `false` for gene runs
    /// * `row_map` - Optional dense `index -> output row` map
    /// * `data_layer` - Which layer(s) to materialise
    /// * `cs_type` - Layout of the output
    /// * `shape` - `(cells, genes)` of the output
    ///
    /// ### Returns
    ///
    /// The batch, or [`ScDataErrors::ChunkIndexNotFound`] past the axis.
    fn sparse<V>(
        &self,
        wanted: &[usize],
        cells: bool,
        row_map: Option<&[u32]>,
        data_layer: &DataLayerReturn,
        cs_type: CompressedSparseFormat,
        shape: (usize, usize),
    ) -> Result<CompressedSparseData2<V, f32>, ScDataErrors>
    where
        V: BixverseNumeric + FromPrimitive,
    {
        let counts = self.counts;
        if cells == counts.cell_major {
            return read_fused(wanted, data_layer, cs_type, shape, |r, _, fragment| {
                fragment.push_run(&counts.major_run(r)?, row_map)
            });
        }
        let with_norm = matches!(
            data_layer,
            DataLayerReturn::Norm | DataLayerReturn::BothLayers
        );
        let block = counts.minor_block(wanted, with_norm)?;
        read_fused(wanted, data_layer, cs_type, shape, |m, _, fragment| {
            fragment.push_run(&block.run(m), row_map)
        })
    }
}

impl<T, I> SingleCellReading for InMemorySparseReader<'_, T, I>
where
    T: Copy + ToPrimitive + Send + Sync,
    I: Copy + ToPrimitive + Send + Sync,
{
    /// Read cells by index in a multi-threaded manner
    ///
    /// ### Params
    ///
    /// * `indices` - Index positions of the cells to retrieve
    ///
    /// ### Returns
    ///
    /// The [CsrCellChunk]s in the order given by `indices`, or
    /// [`ScDataErrors::ChunkIndexNotFound`] past the cell axis.
    fn read_cells_parallel(&self, indices: &[usize]) -> Result<Vec<CsrCellChunk>, ScDataErrors> {
        Ok(self
            .runs(indices, true, true)?
            .into_iter()
            .zip(indices)
            .map(|(parts, &cell)| self.cell_chunk(cell, parts))
            .collect())
    }

    /// Read a single cell by index
    ///
    /// Direct on a cell-major matrix, so a caller already inside a rayon loop
    /// over cells does not pay a nested parallel read.
    ///
    /// ### Params
    ///
    /// * `index` - Cell index
    ///
    /// ### Returns
    ///
    /// The [CsrCellChunk], or [`ScDataErrors::ChunkIndexNotFound`] past the
    /// cell axis.
    fn read_cell(&self, index: usize) -> Result<CsrCellChunk, ScDataErrors> {
        let parts = if self.counts.cell_major {
            self.counts.major_run(index)?.parts(true)
        } else {
            self.counts.minor_block(&[index], true)?.run(index).parts()
        };
        Ok(self.cell_chunk(index, parts))
    }

    /// Read a single cell with raw counts and indices only
    ///
    /// ### Params
    ///
    /// * `index` - Cell index
    ///
    /// ### Returns
    ///
    /// The [CsrCellChunk] with an empty `data_norm`, or
    /// [`ScDataErrors::ChunkIndexNotFound`] past the cell axis.
    fn read_cell_raw(&self, index: usize) -> Result<CsrCellChunk, ScDataErrors> {
        let parts = if self.counts.cell_major {
            self.counts.major_run(index)?.parts(false)
        } else {
            self.counts.minor_block(&[index], false)?.run(index).parts()
        };
        Ok(self.cell_chunk(index, parts))
    }

    /// Read a batch of cells straight into CSR
    ///
    /// ### Params
    ///
    /// * `indices` - Cell indices, in output row order
    /// * `data_layer` - Which layer(s) to materialise
    ///
    /// ### Returns
    ///
    /// The batch as CSR, or [`ScDataErrors::ChunkIndexNotFound`] past the
    /// cell axis.
    fn read_cells_sparse<V>(
        &self,
        indices: &[usize],
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<V, f32>, ScDataErrors>
    where
        V: BixverseNumeric + FromPrimitive,
    {
        self.sparse(
            indices,
            true,
            None,
            data_layer,
            CompressedSparseFormat::Csr,
            (indices.len(), self.counts.shape.1),
        )
    }

    /// Read a batch of genes straight into CSC, optionally filtering cells
    ///
    /// ### Params
    ///
    /// * `indices` - Gene indices, in output column order
    /// * `cells_to_keep` - Cells to keep, in output row order, or `None`
    /// * `data_layer` - Which layer(s) to materialise
    ///
    /// ### Returns
    ///
    /// The batch as CSC, or [`ScDataErrors::ChunkIndexNotFound`] past the
    /// gene axis.
    fn read_genes_sparse<V>(
        &self,
        indices: &[usize],
        cells_to_keep: Option<&IndexSet<u32>>,
        data_layer: &DataLayerReturn,
    ) -> Result<CompressedSparseData2<V, f32>, ScDataErrors>
    where
        V: BixverseNumeric + FromPrimitive,
    {
        let (row_map, n_rows) = cell_row_map(cells_to_keep, self.counts.shape.0);
        self.sparse(
            indices,
            false,
            row_map.as_deref(),
            data_layer,
            CompressedSparseFormat::Csc,
            (n_rows, indices.len()),
        )
    }

    /// Read genes by index in a multi-threaded manner
    ///
    /// ### Params
    ///
    /// * `indices` - Index positions of the genes to retrieve
    ///
    /// ### Returns
    ///
    /// The [CscGeneChunk]s in the order given by `indices`, or
    /// [`ScDataErrors::ChunkIndexNotFound`] past the gene axis.
    fn read_gene_parallel(&self, indices: &[usize]) -> Result<Vec<CscGeneChunk>, ScDataErrors> {
        Ok(self
            .runs(indices, false, true)?
            .into_iter()
            .zip(indices)
            .map(|(parts, &gene)| Self::gene_chunk(gene, parts))
            .collect())
    }

    /// Read genes with raw counts and indices only
    ///
    /// ### Params
    ///
    /// * `indices` - Index positions of the genes to retrieve
    ///
    /// ### Returns
    ///
    /// The [CscGeneChunk]s with an empty `data_norm`, in the order given by
    /// `indices`.
    fn read_gene_parallel_raw(&self, indices: &[usize]) -> Result<Vec<CscGeneChunk>, ScDataErrors> {
        Ok(self
            .runs(indices, false, false)?
            .into_iter()
            .zip(indices)
            .map(|(parts, &gene)| Self::gene_chunk(gene, parts))
            .collect())
    }

    /// Dimensions and orientation of the view.
    ///
    /// ### Returns
    ///
    /// The matrix shape and the orientation this view reports.
    fn dims(&self) -> StoreDims {
        StoreDims {
            total_cells: self.counts.shape.0,
            total_genes: self.counts.shape.1,
            cell_based: self.cell_based,
        }
    }

    /// Is this the cell-major view?
    ///
    /// ### Returns
    ///
    /// `true` for a view from [`InMemoryCounts::cells`].
    fn is_cell_based(&self) -> bool {
        self.cell_based
    }

    /// Library size the normalised layer was scaled to.
    ///
    /// ### Returns
    ///
    /// The derived layer's target, or what the caller passed for a stored one.
    fn target_size(&self) -> Option<f32> {
        self.counts.target_size
    }

    /// Total raw counts per cell
    ///
    /// Served from the sums taken in [`InMemoryCounts::new`].
    ///
    /// ### Params
    ///
    /// * `indices` - Cell indices
    ///
    /// ### Returns
    ///
    /// The library sizes in the order given by `indices`, or
    /// [`ScDataErrors::ChunkIndexNotFound`] past the cell axis.
    fn read_cell_library_sizes(&self, indices: &[usize]) -> Result<Vec<usize>, ScDataErrors> {
        indices
            .iter()
            .map(|&cell| {
                self.counts
                    .library_sizes
                    .get(cell)
                    .copied()
                    .ok_or(ScDataErrors::ChunkIndexNotFound(cell))
            })
            .collect()
    }
}

/////////////////
// Cell subset //
/////////////////

/// Largest share of the store's cells for which reading the subset from the
/// cell-major store beats the gene-major sweep.
///
/// VST HVG breaks even a little above 10 % of cells and the scTransform fit
/// further out, so 10 % sits inside both. The figures are indicative, not a
/// tuned optimum. A cold cache only pushes the crossover out, since the
/// gene-major path reads the whole file whatever the subset.
pub const CELL_SUBSET_MAX_FRACTION: f64 = 0.10;

/// Largest subset ever materialised in memory, whatever the fraction.
///
/// At ~1.2k non-zeros per cell, 100k cells is ~1.4 GB of CSR.
pub const CELL_SUBSET_MAX_CELLS: usize = 100_000;

/// Should a subset go through [`read_cell_subset`] rather than the gene-major
/// store?
///
/// ### Params
///
/// * `n_selected` - Cells in the subset
/// * `n_total` - Cells in the store
///
/// ### Returns
///
/// `true` when the subset is within both [`CELL_SUBSET_MAX_FRACTION`] of the
/// store and [`CELL_SUBSET_MAX_CELLS`].
pub fn prefer_cell_subset(n_selected: usize, n_total: usize) -> bool {
    n_selected <= CELL_SUBSET_MAX_CELLS
        && (n_selected as f64) <= CELL_SUBSET_MAX_FRACTION * n_total as f64
}

/// Read a cell subset from the cell-major store into memory.
///
/// The gene-major drivers (HVG, scTransform) decompress every gene chunk in
/// full and drop the unwanted cells afterwards, so their cost follows the
/// store's non-zeros, not the subset's. For a small subset it is cheaper to
/// read just its cells and run the same drivers over an [`InMemoryCounts`]
/// built on the result.
///
/// Every gene is kept, so gene indices stay store indices. Cells are
/// renumbered `0..cell_indices.len()` in the given order. The normalised layer
/// is the f32 the cell reader returns, unchanged.
///
/// ### Params
///
/// * `cell_reader` - Reader over the cell-major store
/// * `cell_indices` - Cells to read, in the order they should appear
///
/// ### Returns
///
/// The subset as CSR with shape `(cell_indices.len(), total_genes)`, raw
/// counts in `data` and normalised counts in `data_2`.
pub fn read_cell_subset(
    cell_reader: &ParallelSparseReader,
    cell_indices: &[usize],
) -> Result<CompressedSparseData2<u32, f32>, ScDataErrors> {
    let batch = cell_reader.read_cells_csr(cell_indices, None, &DataLayerReturn::BothLayers)?;

    // Raw counts come back as f32, exact for anything below 2^24.
    let data: Vec<u32> = batch
        .data_raw
        .expect("requested both layers")
        .par_iter()
        .map(|&v| v as u32)
        .collect();

    Ok(CompressedSparseData2::from_parts(
        data,
        batch.indices,
        batch.indptr,
        batch.data_norm,
        CompressedSparseFormat::Csr,
        batch.shape,
    ))
}

/// A cell selection read into memory, for the drivers to run on.
///
/// What [`prefer_cell_subset`] and [`read_cell_subset`] add up to: the
/// selection renumbered `0..n` behind an [`InMemoryCounts`], so a driver
/// handed [`CellSubset::local`] sees the same cells, in the same order, as one
/// handed the store indices over the on-disk stores.
pub struct CellSubset {
    /// The selected cells, CSR with shape `(cells, genes)`. Raw counts in
    /// `data`, normalised counts in `data_2`.
    pub matrix: CompressedSparseData2<u32, f32>,
    /// Library size the normalised layer of the store was scaled to.
    pub target_size: Option<f32>,
    /// `0..n`, the selection's indices into `matrix`.
    pub local: Vec<usize>,
}

impl CellSubset {
    /// Read the selection into memory if the gate says the cell path wins.
    ///
    /// ### Params
    ///
    /// * `f_path_cell` - Path to the `counts_cells.bin` file
    /// * `cell_set` - The selected cells, 0-based store positions
    /// * `n_total` - Number of cells in the store
    /// * `verbose` - Controls verbosity
    ///
    /// ### Returns
    ///
    /// `Some` with the in-memory subset, or `None` when the gene-major sweep
    /// should be used.
    pub fn load(
        f_path_cell: &str,
        cell_set: &[usize],
        n_total: usize,
        verbose: bool,
    ) -> Result<Option<Self>, ScDataErrors> {
        if !prefer_cell_subset(cell_set.len(), n_total) {
            return Ok(None);
        }
        if verbose {
            println!(
                "Reading the {} selected cells from the cell-major store.",
                cell_set.len()
            );
        }

        let cell_reader = ParallelSparseReader::new(f_path_cell)?;
        let matrix = read_cell_subset(&cell_reader, cell_set)?;

        Ok(Some(Self {
            matrix,
            target_size: cell_reader.target_size(),
            local: (0..cell_set.len()).collect(),
        }))
    }

    /// The subset as [`InMemoryCounts`], for its two views.
    ///
    /// ### Returns
    ///
    /// The counts, borrowing the subset.
    pub fn counts(&self) -> Result<InMemoryCounts<'_>, ScDataErrors> {
        InMemoryCounts::from_sparse(&self.matrix, self.target_size)
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use bixverse_sparse::sparse::transpose_sparse;

    /// Four cells, three genes. Gene 1 is expressed everywhere, gene 2 in a
    /// single cell.
    ///
    /// ### Returns
    ///
    /// Gene-major counts with a norm layer.
    fn toy_csc() -> CompressedSparseData2<u32, f32> {
        let data: Vec<u32> = vec![
            3, 5, // gene 0, cells 0 and 2
            1, 2, 4, 1, // gene 1, all four cells
            7, // gene 2, cell 3
        ];
        let data_2: Vec<f32> = data.iter().map(|&v| (v as f32).ln_1p()).collect();
        let indices: Vec<u32> = vec![0, 2, 0, 1, 2, 3, 3];
        let indptr: Vec<u32> = vec![0, 2, 6, 7];

        CompressedSparseData2::new_csc(&data, &indices, &indptr, Some(&data_2), (4, 3))
    }

    /// Both layouts of the toy matrix.
    fn both_layouts() -> [CompressedSparseData2<u32, f32>; 2] {
        let csc = toy_csc();
        let csr = transpose_sparse(&csc);
        [csc, csr]
    }

    /// Library sizes are the cell totals whichever way the matrix is stored.
    #[test]
    fn test_library_sizes_are_the_cell_totals() {
        for matrix in both_layouts() {
            let counts = InMemoryCounts::from_sparse(&matrix, None).unwrap();
            let sizes = counts
                .genes()
                .read_cell_library_sizes(&[0, 1, 2, 3])
                .unwrap();
            assert_eq!(sizes, vec![4, 2, 9, 8]);
        }
    }

    /// Gene chunks come back in request order with the column untouched, from
    /// either layout.
    #[test]
    fn test_gene_chunks_carry_the_column_verbatim() {
        for matrix in both_layouts() {
            let counts = InMemoryCounts::from_sparse(&matrix, None).unwrap();
            let chunks = counts.genes().read_gene_parallel(&[2, 0]).unwrap();

            assert_eq!(chunks[0].original_index, 2);
            assert_eq!(chunks[0].indices, vec![3]);
            assert_eq!(chunks[0].data_raw.iter().collect::<Vec<u32>>(), vec![7]);
            assert_eq!(chunks[0].data_norm, vec![7.0_f32.ln_1p()]);
            assert_eq!(chunks[0].nnz, 1);

            assert_eq!(chunks[1].original_index, 0);
            assert_eq!(chunks[1].indices, vec![0, 2]);
            assert_eq!(chunks[1].data_raw.iter().collect::<Vec<u32>>(), vec![3, 5]);
        }
    }

    /// Cell chunks carry the row, in request order, from either layout.
    #[test]
    fn test_cell_chunks_carry_the_row_verbatim() {
        for matrix in both_layouts() {
            let counts = InMemoryCounts::from_sparse(&matrix, None).unwrap();
            let reader = counts.cells();
            let chunks = reader.read_cells_parallel(&[3, 0]).unwrap();

            assert_eq!(chunks[0].original_index, 3);
            assert_eq!(chunks[0].indices, vec![1, 2]);
            assert_eq!(chunks[0].data_raw.iter().collect::<Vec<u32>>(), vec![1, 7]);
            assert_eq!(chunks[0].library_size, 8);

            assert_eq!(chunks[1].original_index, 0);
            assert_eq!(chunks[1].indices, vec![0, 1]);
            assert_eq!(chunks[1].data_raw.iter().collect::<Vec<u32>>(), vec![3, 1]);
            assert_eq!(chunks[1].library_size, 4);

            let single = reader.read_cell(3).unwrap();
            assert_eq!(single.indices, chunks[0].indices);
            assert_eq!(single.data_norm, chunks[0].data_norm);
        }
    }

    /// The views report their orientation and the shape, and serve both axes.
    #[test]
    fn test_views_report_orientation() {
        let matrix = toy_csc();
        let counts = InMemoryCounts::from_sparse(&matrix, Some(1e4)).unwrap();
        let (cells, genes) = (counts.cells(), counts.genes());

        assert!(cells.is_cell_based() && cells.dims().cell_based);
        assert!(genes.is_gene_based() && !genes.dims().cell_based);
        assert_eq!(genes.dims().total_cells, 4);
        assert_eq!(genes.dims().total_genes, 3);
        assert_eq!(genes.target_size(), Some(1e4));
        assert!(genes.read_cells_parallel(&[0]).is_ok());
        assert!(cells.read_gene_parallel(&[0]).is_ok());
    }

    /// Out-of-range indices error rather than reading past the buffers.
    #[test]
    fn test_out_of_range_indices_error() {
        for matrix in both_layouts() {
            let counts = InMemoryCounts::from_sparse(&matrix, None).unwrap();
            let reader = counts.genes();
            assert!(reader.read_gene_parallel(&[3]).is_err());
            assert!(reader.read_cells_parallel(&[4]).is_err());
            assert!(reader.read_cell(4).is_err());
            assert!(reader.read_cell_library_sizes(&[4]).is_err());
            let layer = DataLayerReturn::Raw;
            assert!(reader.read_genes_sparse::<u32>(&[3], None, &layer).is_err());
            assert!(reader.read_cells_sparse::<u32>(&[4], &layer).is_err());
        }
    }

    /// Reading every gene, or every cell, in order hands back the matrix in
    /// that layout, from either storage layout.
    #[test]
    fn test_full_reads_are_the_matrix() {
        let csc = toy_csc();
        let csr = transpose_sparse(&csc);
        let layer = DataLayerReturn::BothLayers;
        for matrix in [&csc, &csr] {
            let counts = InMemoryCounts::from_sparse(matrix, None).unwrap();
            let genes = counts
                .genes()
                .read_genes_sparse::<u32>(&[0, 1, 2], None, &layer)
                .unwrap();
            assert_eq!(genes.indptr, csc.indptr);
            assert_eq!(genes.indices, csc.indices);
            assert_eq!(genes.data, csc.data);
            assert_eq!(genes.data_2, csc.data_2);

            let cells = counts
                .cells()
                .read_cells_sparse::<u32>(&[0, 1, 2, 3], &layer)
                .unwrap();
            assert_eq!(cells.indptr, csr.indptr);
            assert_eq!(cells.indices, csr.indices);
            assert_eq!(cells.data, csr.data);
            assert_eq!(cells.data_2, csr.data_2);
        }
    }

    /// A filtered sparse read agrees with the chunk path, from either layout.
    #[test]
    fn test_read_genes_sparse_filtered_matches_chunk_path() {
        let genes = [2usize, 1, 0];
        let keep: IndexSet<u32> = [3_u32, 0, 2].into_iter().collect();
        for matrix in both_layouts() {
            let counts = InMemoryCounts::from_sparse(&matrix, None).unwrap();
            let reader = counts.genes();
            let want = from_gene_chunks::<u32>(
                reader.read_gene_parallel_filtered(&genes, &keep).unwrap(),
                &DataLayerReturn::BothLayers,
                keep.len(),
            )
            .unwrap();
            let got = reader
                .read_genes_sparse::<u32>(&genes, Some(&keep), &DataLayerReturn::BothLayers)
                .unwrap();

            assert_eq!(got.shape, want.shape);
            assert_eq!(got.indptr, want.indptr);
            assert_eq!(got.indices, want.indices);
            assert_eq!(got.data, want.data);
            assert_eq!(got.data_2, want.data_2);
        }
    }

    /// The derived layer matches what a store cell chunk computes, and raw
    /// reads leave it empty.
    #[test]
    fn test_derived_norm_matches_the_store() {
        let csr = transpose_sparse(&toy_csc());
        let values: Vec<f64> = csr.data.iter().map(|&v| v as f64).collect();
        let indices: Vec<i64> = csr.indices.iter().map(|&i| i as i64).collect();
        let counts = InMemoryCounts::new(
            &values,
            &indices,
            csr.indptr.iter().map(|&p| p as usize).collect(),
            true,
            csr.shape,
            NormLayer::Derived { target_size: 1e4 },
            None,
        )
        .unwrap();

        let got = counts.cells().read_cell(2).unwrap();
        let want = CsrCellChunk::from_data(&[5_u32, 4], &[0_u32, 1], 2, 1e4, true);
        assert_eq!(got.data_norm, want.data_norm);
        assert_eq!(got.library_size, want.library_size);

        let raw = counts.genes().read_gene_parallel_raw(&[1]).unwrap();
        assert!(raw[0].data_norm.is_empty());
        assert_eq!(
            raw[0].data_raw.iter().collect::<Vec<u32>>(),
            vec![1, 2, 4, 1]
        );
    }

    /// Non-integer or negative counts, unsorted indices and mismatched buffers
    /// are refused up front.
    #[test]
    fn test_invalid_input_is_rejected() {
        let norm = NormLayer::Derived { target_size: 1e4 };
        let build = |values: &[f32], indices: &[i32]| {
            InMemoryCounts::new(values, indices, vec![0, 2], true, (1, 3), norm, None).is_ok()
        };
        assert!(build(&[1.0, 2.0], &[0, 2]));
        assert!(!build(&[1.5, 2.0], &[0, 2]));
        assert!(!build(&[-1.0, 2.0], &[0, 2]));
        assert!(!build(&[1.0, 2.0], &[2, 0]));
        assert!(!build(&[1.0, 2.0], &[0, 3]));
        assert!(!build(&[1.0, 2.0], &[-1, 2]));
        assert!(
            InMemoryCounts::new(&[1.0_f32], &[0_i32], vec![0, 2], true, (1, 3), norm, None)
                .is_err()
        );
    }
}
