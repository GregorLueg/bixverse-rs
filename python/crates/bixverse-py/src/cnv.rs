//! Copy number inference: the store-backed entry into `cnv-sc-rs`.
//!
//! The pipeline lives in `bixverse_sc::sc_analysis::cnv`; this only moves
//! buffers. Rows of every per-cell output are positions in `cell_indices`.
//! No gene index crosses back: bins and segments carry their genomic
//! coordinates, read through the result's genomic order.

use bixverse_sc::prelude::{ParallelSparseReader, parse_verbosity_level};
use bixverse_sc::sc_analysis::cnv::cnv_sc_rs::cnv::{CnvParams, CnvResult};
use bixverse_sc::sc_analysis::cnv::cnv_sc_rs::posterior::{N_LOG_ODDS, effective_state};
use bixverse_sc::sc_analysis::cnv::cnv_sc_rs::reference::Reference;
use bixverse_sc::sc_analysis::cnv::cnv_sc_rs::segments::{Retest, Segment};
use bixverse_sc::sc_analysis::cnv::{CnvScParamsSpec, run_cnv_sc};
use numpy::{IntoPyArray, PyArrayMethods, PyReadonlyArray1};
use py_common::convert::{CSlice, from_py, index_vec};
use py_common::error::BvErr;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/////////////
// Helpers //
/////////////

/// Lower-case `Debug` name of a state enum, e.g. `Amp1` -> `"amp1"`.
///
/// ### Params
///
/// * `s` - The state
///
/// ### Returns
///
/// The name as numbat spells it.
fn state_name(s: impl std::fmt::Debug) -> String {
    format!("{s:?}").to_lowercase()
}

/// Flatten a [`CnvResult`] into a dictionary of NumPy arrays and lists.
///
/// ### Params
///
/// * `py` - The interpreter
/// * `r` - The result
///
/// ### Returns
///
/// Keys: `refs` (`int32`, `-1` dropped), `bins` (`(n_cells, n_bins)`),
/// `bin_chrom`, `bin_start`, `bin_end`, `bin_n_genes`, `cells` (rows used),
/// `leaf` (`int32`, `-1` none), the `seg_*` columns of the consensus, and,
/// when a segment is non-neutral, `post_segs`, `entropy`, `confident`,
/// `log_odds` (`(n_used, n_post, N_LOG_ODDS)`), `mu`, `sigma`,
/// `clone_prob` (`(n_used, n_geno)`), `clone`, `p_tumour` and `genotypes`.
fn pack<'py>(py: Python<'py>, r: CnvResult<f32>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let n_cells = r.bins.n_cells;
    let refs: Vec<i32> = r.refs.iter().map(|x| x.map_or(-1, |v| v as i32)).collect();
    d.set_item("refs", refs.into_pyarray(py))?;

    // bins
    let o = &r.order;
    let bins = &r.bins.bins;
    let gene = |k: u32| r.bins.kept[k as usize] as usize;
    let bin_chrom: Vec<u32> = bins.iter().map(|b| b.chrom).collect();
    let bin_start: Vec<u64> = bins.iter().map(|b| o.start[gene(b.lo)]).collect();
    let bin_end: Vec<u64> = bins.iter().map(|b| o.end[gene(b.hi - 1)]).collect();
    let bin_n_genes: Vec<u32> = bins.iter().map(|b| b.hi - b.lo).collect();
    d.set_item("bin_chrom", bin_chrom.into_pyarray(py))?;
    d.set_item("bin_start", bin_start.into_pyarray(py))?;
    d.set_item("bin_end", bin_end.into_pyarray(py))?;
    d.set_item("bin_n_genes", bin_n_genes.into_pyarray(py))?;
    let n_bins = bins.len();
    d.set_item(
        "bins",
        r.bins.data.into_pyarray(py).reshape([n_cells, n_bins])?,
    )?;

    // cells and leaf clusters
    d.set_item("cells", r.cells.into_pyarray(py))?;
    let mut leaf = vec![-1i32; n_cells];
    for g in &r.groups {
        if let Some(id) = g.leaf {
            for &c in &g.cells {
                leaf[c as usize] = id as i32;
            }
        }
    }
    d.set_item("leaf", leaf.into_pyarray(py))?;

    // consensus segments
    let segs = &r.consensus;
    let col_u32 = |f: fn(&Segment) -> u32| segs.iter().map(f).collect::<Vec<_>>();
    let col_u64 = |f: fn(&Segment) -> u64| segs.iter().map(f).collect::<Vec<_>>();
    let retest = |f: fn(&Retest) -> f64| {
        segs.iter()
            .map(|s| s.retest.as_ref().map_or(f64::NAN, f))
            .collect::<Vec<_>>()
    };
    d.set_item("seg_chrom", col_u32(|s| s.chrom).into_pyarray(py))?;
    d.set_item("seg_seg", col_u32(|s| s.seg).into_pyarray(py))?;
    d.set_item("seg_n_genes", col_u32(|s| s.n_genes).into_pyarray(py))?;
    d.set_item("seg_start", col_u64(|s| s.start).into_pyarray(py))?;
    d.set_item("seg_end", col_u64(|s| s.end).into_pyarray(py))?;
    let seg_bulk: Vec<i32> = segs
        .iter()
        .map(|s| s.bulk.map_or(-1, |b| b as i32))
        .collect();
    d.set_item("seg_bulk", seg_bulk.into_pyarray(py))?;
    d.set_item(
        "seg_state",
        segs.iter().map(|s| state_name(s.state)).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "seg_state_post",
        segs.iter()
            .map(|s| state_name(effective_state(s)))
            .collect::<Vec<_>>(),
    )?;
    d.set_item("seg_phi_hat", retest(|t| t.phi_hat).into_pyarray(py))?;
    d.set_item("seg_s_phi", retest(|t| t.s_phi).into_pyarray(py))?;
    d.set_item("seg_llr", retest(|t| t.llr).into_pyarray(py))?;
    d.set_item("seg_p_neu", retest(|t| t.p_neu).into_pyarray(py))?;
    d.set_item("seg_p_amp", retest(|t| t.p_amp).into_pyarray(py))?;
    d.set_item("seg_p_del", retest(|t| t.p_del).into_pyarray(py))?;
    d.set_item("seg_p_loh", retest(|t| t.p_loh).into_pyarray(py))?;
    let multi = PyList::empty(py);
    for m in &r.multi_state {
        match m {
            Some(states) => {
                multi.append(states.iter().map(|&s| state_name(s)).collect::<Vec<_>>())?
            }
            None => multi.append(py.None())?,
        }
    }
    d.set_item("seg_multi_state", multi)?;

    // per-cell posteriors and clones; absent when nothing is non-neutral
    if let Some(p) = r.posteriors {
        let (n_used, n_post) = (p.cells.len(), p.segs.len());
        let post_segs: Vec<u32> = p.segs.iter().map(|&i| i as u32).collect();
        d.set_item("post_segs", post_segs.into_pyarray(py))?;
        d.set_item("entropy", r.entropy.into_pyarray(py))?;
        d.set_item("confident", r.confident.into_pyarray(py))?;
        d.set_item(
            "log_odds",
            p.log_odds
                .into_pyarray(py)
                .reshape([n_used, n_post, N_LOG_ODDS])?,
        )?;
        d.set_item("mu", p.mu.into_pyarray(py))?;
        d.set_item("sigma", p.sigma.into_pyarray(py))?;
    }
    if let Some(c) = r.clones {
        let (n_used, n_geno) = (c.clone.len(), c.genotypes.len());
        d.set_item(
            "clone_prob",
            c.prob.into_pyarray(py).reshape([n_used, n_geno])?,
        )?;
        d.set_item("clone", c.clone.into_pyarray(py))?;
        d.set_item("p_tumour", c.p_tumour.into_pyarray(py))?;
        let genos = PyList::empty(py);
        for g in &c.genotypes {
            let events: Vec<(usize, Option<String>)> =
                g.iter().map(|e| (e.col, e.state.map(state_name))).collect();
            genos.append(events)?;
        }
        d.set_item("genotypes", genos)?;
    }
    Ok(d)
}

/////////////////
// Entry point //
/////////////////

/// Expression-only copy number inference over the counts on disk
///
/// numbat's tier 0 through `cnv-sc-rs`, streaming the cell-major file in
/// blocks, with the GIL released.
///
/// ### Params
///
/// * `f_path_cell` - The cell-major store
/// * `cell_indices` - 0-based store cells, the row order
/// * `gene_indices` - 0-based store genes with a locus
/// * `chrom` - `uint32` chromosome (1 to 22) per entry of `gene_indices`
/// * `start` - `uint64` gene start
/// * `end` - `uint64` gene end
/// * `params` - `to_rust(CnvParams)`
/// * `ref_rows` - `uint32` rows (positions in `cell_indices`) of the normal
///   reference cells
/// * `ref_group` - `uint32` profile per entry of `ref_rows`, `0..n_ref`;
///   `None` pools them into one profile
/// * `verbose` - Controls verbosity
///
/// ### Returns
///
/// See `pack`.
#[pyfunction]
#[pyo3(signature = (f_path_cell, cell_indices, gene_indices, chrom, start, end, params, ref_rows, ref_group = None, verbose = 1))]
#[allow(clippy::too_many_arguments)]
pub fn sc_infer_cnv<'py>(
    py: Python<'py>,
    f_path_cell: &str,
    cell_indices: PyReadonlyArray1<'py, u32>,
    gene_indices: PyReadonlyArray1<'py, u32>,
    chrom: PyReadonlyArray1<'py, u32>,
    start: PyReadonlyArray1<'py, u64>,
    end: PyReadonlyArray1<'py, u64>,
    params: &Bound<'py, PyAny>,
    ref_rows: PyReadonlyArray1<'py, u32>,
    ref_group: Option<PyReadonlyArray1<'py, u32>>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let spec: CnvScParamsSpec = from_py(params, "CNV params")?;
    let params = CnvParams::try_from(spec).map_err(PyValueError::new_err)?;
    let cells = index_vec(&cell_indices)?;
    let genes = index_vec(&gene_indices)?;
    let (chrom, start, end) = (chrom.c_slice()?, start.c_slice()?, end.c_slice()?);
    let ref_cells = ref_rows.c_slice()?;
    let reference = match &ref_group {
        None => Reference::Cells(ref_cells),
        Some(g) => {
            let group = g.c_slice()?;
            Reference::Groups {
                cells: ref_cells,
                group,
                n_ref: group.iter().max().map_or(0, |&m| m as usize + 1),
            }
        }
    };
    let res = py
        .detach(|| {
            let cell_reader = ParallelSparseReader::new(f_path_cell)?;
            run_cnv_sc(
                &cell_reader,
                &cells,
                &genes,
                chrom,
                start,
                end,
                &reference,
                Some(params),
                parse_verbosity_level(verbose),
            )
        })
        .map_err(BvErr::from)?;
    pack(py, res)
}
