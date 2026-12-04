//! Single cell ATAC: the bindings of `bixverse-atac`.
//!
//! Stores are written by path, regions travel as parallel `chrom`, `start`,
//! `end` lists (0-based, half-open), cells and features as 0-based `uint32`
//! store indices.

use std::path::PathBuf;

use bixverse_atac::errors::AtacErrors;
use bixverse_atac::integration::rlsi::{RlsiParams, rlsi_on_store};
use bixverse_atac::io::annotation::{
    GeneActivityParams, GeneRecord, closest_genes, gene_activity_regions, read_gtf_genes, tss_sites,
};
use bixverse_atac::io::fragments::{Coverage, barcode_fragment_counts};
use bixverse_atac::io::merge::{FragmentInput, merge_fragment_files};
use bixverse_atac::io::tenx_peaks::tenx_peaks_to_store;
use bixverse_atac::peaks::calling::{
    KeepDup, NarrowPeak, PeakCallParams, call_peaks, parse_tag_source,
};
use bixverse_atac::peaks::regions::{genome_tiles, overlaps_any, read_bed, reduce_regions, region};
use bixverse_atac::processing::amulet::{AmuletParams, amulet};
use bixverse_atac::processing::counting::{count_fragments, parse_count_mode, write_counts_store};
use bixverse_atac::processing::features::{
    TopFeatureCutoff, feature_total_stats, parse_top_feature_cutoff, select_top_features,
};
use bixverse_atac::processing::links::{LinkParams, PeakGeneLink, peak_to_gene_links};
use bixverse_atac::processing::lsi::{
    LsiParams, lsi_on_store, project_lsi, read_tf_idf, set_tf_idf_on_store,
};
use bixverse_atac::processing::profiles::fragment_profiles;
use bixverse_atac::processing::qc::{FragmentQcParams, fragment_qc};
use bixverse_sc::sc_processing::knn::KnnParams;
use bixverse_sc::sc_processing::pca::{PcaSolver, parse_pca_solver};
use bixverse_sc_data::store::interval_index::FeatureInterval;
use bixverse_sc_data::store::reader::ParallelSparseReader;
use bixverse_sc_data::store::v5::parse_feature_kind;
use faer::Mat;
use numpy::{IntoPyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use py_common::convert::{
    CSlice, f64_array, flat_array, from_py, index_vec, mat_array, mat_view, max_nnz, path_str,
    u32_array,
};
use py_common::error::BvErr;
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/////////////
// Helpers //
/////////////

/// An `AtacErrors` as a Python exception.
///
/// ### Params
///
/// * `e` - The error
///
/// ### Returns
///
/// The store errors as their usual exceptions, I/O as `OSError`, the rest as
/// `ValueError`.
fn atac_err(e: AtacErrors) -> PyErr {
    match e {
        AtacErrors::Sc(e) => BvErr(e).into(),
        AtacErrors::ScData(e) => BvErr::from(e).into(),
        AtacErrors::Io(e) => PyIOError::new_err(e.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// The SVD solver of the LSIs by name.
///
/// ### Params
///
/// * `solver` - `"auto"`, `"exact"`, `"randomised"` or `"covariance"`
///
/// ### Returns
///
/// The [PcaSolver], or `ValueError` for an unknown name.
fn lsi_solver(solver: &str) -> PyResult<PcaSolver> {
    parse_pca_solver(solver).ok_or_else(|| {
        PyValueError::new_err(format!(
            "solver must be 'auto', 'exact', 'randomised' or 'covariance', got '{solver}'"
        ))
    })
}

/// Regions from parallel lists.
///
/// ### Params
///
/// * `chrom` - Chromosomes
/// * `start` - 0-based starts
/// * `end` - Exclusive ends
///
/// ### Returns
///
/// The regions, or `ValueError` for lists of different lengths or an empty
/// region.
fn regions_from(chrom: &[String], start: &[u32], end: &[u32]) -> PyResult<Vec<FeatureInterval>> {
    if chrom.len() != start.len() || chrom.len() != end.len() {
        return Err(PyValueError::new_err(
            "chrom, start and end must have the same length",
        ));
    }
    chrom
        .iter()
        .zip(start)
        .zip(end)
        .map(|((c, &s), &e)| {
            if e <= s {
                Err(PyValueError::new_err(format!("empty region {c}:{s}-{e}")))
            } else {
                Ok(region(c, s, e))
            }
        })
        .collect()
}

/// Regions as a dict of `chrom`, `start`, `end`.
///
/// ### Params
///
/// * `py` - GIL token
/// * `regions` - The regions
///
/// ### Returns
///
/// The dict.
fn regions_dict<'py>(py: Python<'py>, regions: &[FeatureInterval]) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "chrom",
        regions.iter().map(|r| r.chrom.clone()).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "start",
        regions
            .iter()
            .map(|r| r.start)
            .collect::<Vec<u32>>()
            .into_pyarray(py),
    )?;
    out.set_item(
        "end",
        regions
            .iter()
            .map(|r| r.end)
            .collect::<Vec<u32>>()
            .into_pyarray(py),
    )?;
    Ok(out)
}

/////////////
// Regions //
/////////////

/// Read a BED file (first three columns).
///
/// ### Params
///
/// * `path` - The BED file, plain or gzip
///
/// ### Returns
///
/// Dict of `chrom`, `start`, `end`.
#[pyfunction]
pub fn atac_read_bed<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let regions = py.detach(|| read_bed(&path)).map_err(atac_err)?;
    regions_dict(py, &regions)
}

/// Fixed-width tiles over chromosomes.
///
/// ### Params
///
/// * `chroms` - Chromosome names
/// * `sizes` - Their lengths
/// * `width` - Tile width
///
/// ### Returns
///
/// Dict of `chrom`, `start`, `end`.
#[pyfunction]
pub fn atac_genome_tiles<'py>(
    py: Python<'py>,
    chroms: Vec<String>,
    sizes: Vec<u32>,
    width: u32,
) -> PyResult<Bound<'py, PyDict>> {
    if chroms.len() != sizes.len() {
        return Err(PyValueError::new_err("chroms and sizes differ in length"));
    }
    let cs: Vec<(String, u32)> = chroms.into_iter().zip(sizes).collect();
    regions_dict(py, &genome_tiles(&cs, width))
}

/// Merge overlapping and abutting regions.
///
/// ### Params
///
/// * `chrom` - Chromosomes
/// * `start` - Starts
/// * `end` - Ends
///
/// ### Returns
///
/// Dict of `chrom`, `start`, `end` of the merged regions and `members`, the
/// input indices each absorbed.
#[pyfunction]
pub fn atac_reduce_regions<'py>(
    py: Python<'py>,
    chrom: Vec<String>,
    start: Vec<u32>,
    end: Vec<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    let regions = regions_from(&chrom, &start, &end)?;
    let (merged, members) = reduce_regions(&regions);
    let out = regions_dict(py, &merged)?;
    out.set_item("members", members)?;
    Ok(out)
}

////////////////
// Annotation //
////////////////

/// Gene loci from a GTF.
///
/// ### Params
///
/// * `path` - The GTF
///
/// ### Returns
///
/// Dict of `gene_id`, `gene_name`, `biotype`, `chrom`, `start` (0-based)
/// and `end` (exclusive), one entry per gene.
#[pyfunction]
pub fn gtf_gene_loci<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let genes = py.detach(|| read_gtf_genes(&path)).map_err(atac_err)?;
    let out = PyDict::new(py);
    let strings =
        |f: fn(&GeneRecord) -> &String| genes.iter().map(|g| f(g).clone()).collect::<Vec<_>>();
    out.set_item("gene_id", strings(|g| &g.gene_id))?;
    out.set_item("gene_name", strings(|g| &g.gene_name))?;
    out.set_item("biotype", strings(|g| &g.biotype))?;
    out.set_item("chrom", strings(|g| &g.chrom))?;
    let start: Vec<u32> = genes.iter().map(|g| g.start).collect();
    let end: Vec<u32> = genes.iter().map(|g| g.end).collect();
    out.set_item("start", start.into_pyarray(py))?;
    out.set_item("end", end.into_pyarray(py))?;
    Ok(out)
}

/// TSS positions from a GTF.
///
/// ### Params
///
/// * `path` - The GTF
/// * `biotypes` - Biotypes to keep, empty for all
///
/// ### Returns
///
/// Dict of `chrom`, `pos` (0-based), `strand` (`int8`, `-1` minus),
/// `gene_id` and `gene_name`, one entry per kept gene.
#[pyfunction]
pub fn atac_tss_positions<'py>(
    py: Python<'py>,
    path: PathBuf,
    biotypes: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let genes = py.detach(|| read_gtf_genes(&path)).map_err(atac_err)?;
    let tss = tss_sites(&genes, &biotypes).map_err(atac_err)?;
    let kept: Vec<&GeneRecord> = genes
        .iter()
        .filter(|g| biotypes.is_empty() || biotypes.contains(&g.biotype))
        .collect();
    let out = PyDict::new(py);
    out.set_item("chrom", tss.iter().map(|t| t.0.clone()).collect::<Vec<_>>())?;
    out.set_item(
        "pos",
        tss.iter()
            .map(|t| t.1)
            .collect::<Vec<u32>>()
            .into_pyarray(py),
    )?;
    out.set_item(
        "strand",
        tss.iter()
            .map(|t| t.2)
            .collect::<Vec<i8>>()
            .into_pyarray(py),
    )?;
    out.set_item(
        "gene_id",
        kept.iter().map(|g| g.gene_id.clone()).collect::<Vec<_>>(),
    )?;
    out.set_item(
        "gene_name",
        kept.iter().map(|g| g.gene_name.clone()).collect::<Vec<_>>(),
    )?;
    Ok(out)
}

/// Gene body plus promoter regions from a GTF (Signac `GeneActivity`).
///
/// ### Params
///
/// * `path` - The GTF
/// * `upstream` - Bases added upstream
/// * `downstream` - Bases added downstream
/// * `max_width` - Genes this long or longer are dropped
/// * `biotypes` - Biotypes to keep, empty for all
///
/// ### Returns
///
/// Dict of `name` (unique), `gene_id` (as in the GTF), `chrom`, `start`, `end`.
#[pyfunction]
pub fn atac_gene_activity_regions<'py>(
    py: Python<'py>,
    path: PathBuf,
    upstream: u32,
    downstream: u32,
    max_width: u32,
    biotypes: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let genes = py.detach(|| read_gtf_genes(&path)).map_err(atac_err)?;
    let params = GeneActivityParams {
        upstream,
        downstream,
        max_width,
        biotypes,
    };
    let (regions, names, ids) = gene_activity_regions(&genes, &params).map_err(atac_err)?;
    let out = regions_dict(py, &regions)?;
    out.set_item("name", names)?;
    out.set_item("gene_id", ids)?;
    Ok(out)
}

////////////
// Ingest //
////////////

/// The `Peaks` modality of a 10x multiome h5 into a peak store.
///
/// ### Params
///
/// * `h5_path` - The Cell Ranger ARC h5
/// * `f_path_cells` - Cell-based file to write
/// * `f_path_genes` - Gene-based file to write
/// * `barcodes` - Cells in store order
/// * `max_mem_gb` - Budget of the gene file conversion
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// Dict of `name`, `chrom`, `start`, `end` per peak and `lib_size`, `nnz`
/// per cell.
#[pyfunction]
#[pyo3(signature = (h5_path, f_path_cells, f_path_genes, barcodes, max_mem_gb = None, verbose = 1))]
pub fn atac_tenx_peaks_to_store<'py>(
    py: Python<'py>,
    h5_path: PathBuf,
    f_path_cells: PathBuf,
    f_path_genes: PathBuf,
    barcodes: Vec<String>,
    max_mem_gb: Option<f64>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let (cells, genes) = (path_str(&f_path_cells)?, path_str(&f_path_genes)?);
    let res = py
        .detach(|| {
            tenx_peaks_to_store(
                &h5_path,
                cells,
                genes,
                &barcodes,
                max_nnz(max_mem_gb),
                verbose,
            )
        })
        .map_err(atac_err)?;
    let out = regions_dict(py, &res.intervals)?;
    out.set_item("name", res.peak_names)?;
    out.set_item("lib_size", u32_array(py, &res.lib_size))?;
    out.set_item("nnz", u32_array(py, &res.nnz))?;
    Ok(out)
}

/// Count fragments into features and write the store.
///
/// ### Params
///
/// * `fragments` - The fragment file
/// * `f_path_cells` - Cell-based file to write
/// * `f_path_genes` - Gene-based file to write
/// * `barcodes` - Cells in store order
/// * `chrom` - Feature chromosomes
/// * `start` - Feature starts
/// * `end` - Feature ends
/// * `mode` - `"insertion"`, `"paired-insertion"` or `"fragment"`
/// * `kind` - `"peak"`, `"tile"` or `"gene_activity"`
/// * `target_size` - Target size of the initial log-CPM norm
/// * `max_mem_gb` - Budget of the gene file conversion
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// Dict of `lib_size` and `nnz` per cell, plus `cells_missing`,
/// `off_target_fraction` and `off_target_chroms` of the pass.
#[pyfunction]
#[pyo3(signature = (
    fragments, f_path_cells, f_path_genes, barcodes, chrom, start, end, mode, kind,
    target_size, max_mem_gb = None, verbose = 1
))]
#[allow(clippy::too_many_arguments)]
pub fn atac_fragments_to_store<'py>(
    py: Python<'py>,
    fragments: PathBuf,
    f_path_cells: PathBuf,
    f_path_genes: PathBuf,
    barcodes: Vec<String>,
    chrom: Vec<String>,
    start: Vec<u32>,
    end: Vec<u32>,
    mode: &str,
    kind: &str,
    target_size: f32,
    max_mem_gb: Option<f64>,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_count_mode(mode).ok_or_else(|| {
        PyValueError::new_err(format!(
            "mode must be 'insertion', 'paired-insertion' or 'fragment', got '{mode}'"
        ))
    })?;
    let kind = parse_feature_kind(kind)
        .ok_or_else(|| PyValueError::new_err(format!("unknown feature kind '{kind}'")))?;
    let features = regions_from(&chrom, &start, &end)?;
    let (cells, genes) = (path_str(&f_path_cells)?, path_str(&f_path_genes)?);
    let (lib, nnz, coverage) = py
        .detach(|| {
            let counts = count_fragments(&fragments, &barcodes, &features, mode)?;
            let nnz: Vec<usize> = counts.indices.iter().map(|v| v.len()).collect();
            let lib = write_counts_store(
                &counts,
                &features,
                &barcodes,
                kind,
                target_size,
                cells,
                genes,
                max_nnz(max_mem_gb),
                verbose,
            )?;
            Ok::<_, AtacErrors>((lib, nnz, counts.coverage))
        })
        .map_err(atac_err)?;
    let out = PyDict::new(py);
    out.set_item("lib_size", lib.into_pyarray(py))?;
    out.set_item("nnz", u32_array(py, &nnz))?;
    let targets: Vec<&str> = chrom.iter().map(String::as_str).collect();
    coverage_items(&out, &coverage, &targets)?;
    Ok(out)
}

////////
// QC //
////////

/// Per-cell QC from a fragment file.
///
/// ### Params
///
/// * `fragments` - The fragment file
/// * `barcodes` - Cells, output order
/// * `tss_chrom` - TSS chromosomes
/// * `tss_pos` - TSS positions (0-based)
/// * `mito_chroms` - Names of the mitochondrial genome
///
/// ### Returns
///
/// Dict of per-cell `n_fragments` (`uint64`) and `nucleosome_signal`,
/// `tss_enrichment`, `mito_fraction` (`float64`), plus the coverage keys
/// (off target: on a chromosome without a TSS).
#[pyfunction]
pub fn atac_fragment_qc<'py>(
    py: Python<'py>,
    fragments: PathBuf,
    barcodes: Vec<String>,
    tss_chrom: Vec<String>,
    tss_pos: Vec<u32>,
    mito_chroms: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    if tss_chrom.len() != tss_pos.len() {
        return Err(PyValueError::new_err(
            "tss_chrom and tss_pos differ in length",
        ));
    }
    let tss: Vec<(String, u32)> = tss_chrom.into_iter().zip(tss_pos).collect();
    let params = FragmentQcParams {
        mito_chroms,
        ..Default::default()
    };
    let qc = py
        .detach(|| fragment_qc(&fragments, &barcodes, &tss, &params))
        .map_err(atac_err)?;
    let out = PyDict::new(py);
    out.set_item("nucleosome_signal", qc.nucleosome_signal().into_pyarray(py))?;
    out.set_item("tss_enrichment", qc.tss_enrichment().into_pyarray(py))?;
    out.set_item("mito_fraction", qc.mito_fraction().into_pyarray(py))?;
    let targets: Vec<&str> = tss.iter().map(|t| t.0.as_str()).collect();
    coverage_items(&out, &qc.coverage, &targets)?;
    out.set_item("n_fragments", qc.n_fragments.into_pyarray(py))?;
    Ok(out)
}

/// Coverage of a fragment pass into a result dict.
///
/// ### Params
///
/// * `out` - The dict
/// * `cov` - What the pass saw
///
/// ### Returns
///
/// `Ok(())`. Adds `cells_missing`, `off_target_fraction` and
/// `off_target_chroms` (the three largest chromosomes without targets).
fn coverage_items(out: &Bound<'_, PyDict>, cov: &Coverage, targets: &[&str]) -> PyResult<()> {
    out.set_item("cells_missing", cov.cells_missing)?;
    out.set_item("off_target_fraction", cov.off_target_fraction())?;
    let mut off: Vec<(&String, &u64)> = cov
        .per_chrom
        .iter()
        .filter(|(c, _)| !targets.is_empty() && !targets.contains(&c.as_str()))
        .collect();
    off.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    out.set_item(
        "off_target_chroms",
        off.iter()
            .take(3)
            .map(|(c, _)| (*c).clone())
            .collect::<Vec<_>>(),
    )?;
    Ok(())
}

/// TSS profiles and fragment length histograms per group of cells
/// (SnapATAC2's `TSS_profile` and `frag_size_distr`).
///
/// ### Params
///
/// * `fragments` - The fragment file
/// * `barcodes` - Cells
/// * `groups` - Group of each cell, `0..n_groups`
/// * `tss_chrom` - TSS chromosomes
/// * `tss_pos` - TSS positions (0-based)
/// * `tss_strand` - TSS strands, `-1` minus, else plus
/// * `half_width` - Profile half width
/// * `max_len` - Longest fragment with its own bin
///
/// ### Returns
///
/// Dict of `tss` (`uint64`, groups x `2 * half_width + 1`), `lengths`
/// (`uint64`, groups x `max_len + 1`, bin 0 the longer fragments) and the
/// coverage keys.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn atac_fragment_profiles<'py>(
    py: Python<'py>,
    fragments: PathBuf,
    barcodes: Vec<String>,
    groups: Vec<u32>,
    tss_chrom: Vec<String>,
    tss_pos: Vec<u32>,
    tss_strand: Vec<i8>,
    half_width: u32,
    max_len: u32,
) -> PyResult<Bound<'py, PyDict>> {
    if tss_chrom.len() != tss_pos.len() || tss_chrom.len() != tss_strand.len() {
        return Err(PyValueError::new_err(
            "tss_chrom, tss_pos and tss_strand differ in length",
        ));
    }
    let tss: Vec<(String, u32, i8)> = tss_chrom
        .into_iter()
        .zip(tss_pos)
        .zip(tss_strand)
        .map(|((c, p), s)| (c, p, s))
        .collect();
    let res = py
        .detach(|| fragment_profiles(&fragments, &barcodes, &groups, &tss, half_width, max_len))
        .map_err(atac_err)?;
    let n = res.tss.len();
    let width = 2 * half_width as usize + 1;
    let bins = max_len as usize + 1;
    let out = PyDict::new(py);
    out.set_item("tss", flat_array(py, res.tss.concat(), n, width)?)?;
    out.set_item("lengths", flat_array(py, res.lengths.concat(), n, bins)?)?;
    let targets: Vec<&str> = tss.iter().map(|t| t.0.as_str()).collect();
    coverage_items(&out, &res.coverage, &targets)?;
    Ok(out)
}

/// Fragments per barcode, every barcode in the file.
///
/// ### Params
///
/// * `fragments` - The fragment file
/// * `exclude_chroms` - Chromosomes not counted
///
/// ### Returns
///
/// Dict of `barcode` (sorted) and `n_fragments` (`uint64`).
#[pyfunction]
pub fn atac_barcode_fragment_counts<'py>(
    py: Python<'py>,
    fragments: PathBuf,
    exclude_chroms: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let counts = py
        .detach(|| barcode_fragment_counts(&fragments, &exclude_chroms))
        .map_err(atac_err)?;
    let (bc, n): (Vec<String>, Vec<u64>) = counts.into_iter().unzip();
    let out = PyDict::new(py);
    out.set_item("barcode", bc)?;
    out.set_item("n_fragments", n.into_pyarray(py))?;
    Ok(out)
}

/// Merge fragment files into one indexed file, barcodes renamed per input.
///
/// ### Params
///
/// * `paths` - The inputs
/// * `prefixes` - Barcode prefix per input
/// * `suffixes` - Barcode suffix per input
/// * `out` - Output path; the index goes to `<out>.tbi`
///
/// ### Returns
///
/// Dict of `n_fragments` per input (`uint64`) and `chroms` of the output.
#[pyfunction]
pub fn atac_merge_fragments<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    prefixes: Vec<String>,
    suffixes: Vec<String>,
    out: PathBuf,
) -> PyResult<Bound<'py, PyDict>> {
    if paths.len() != prefixes.len() || paths.len() != suffixes.len() {
        return Err(PyValueError::new_err(
            "paths, prefixes and suffixes differ in length",
        ));
    }
    let inputs: Vec<FragmentInput> = paths
        .into_iter()
        .zip(prefixes)
        .zip(suffixes)
        .map(|((path, prefix), suffix)| FragmentInput {
            path,
            prefix,
            suffix,
        })
        .collect();
    let res = py
        .detach(|| merge_fragment_files(&inputs, &out))
        .map_err(atac_err)?;
    let d = PyDict::new(py);
    d.set_item("n_fragments", res.n_fragments.into_pyarray(py))?;
    d.set_item("chroms", res.chroms)?;
    Ok(d)
}

/// The closest gene body to every region, from a GTF.
///
/// ### Params
///
/// * `gtf` - The GTF
/// * `biotypes` - Biotypes to keep, empty for all
/// * `chrom` - Region chromosomes
/// * `start` - Region starts
/// * `end` - Region ends
///
/// ### Returns
///
/// Dict of `gene_name` and `gene_id` (`None` on a chromosome without genes),
/// `distance` (`uint32`, 0 when overlapping) and `tss_distance` (`int64`,
/// region centre to TSS, positive downstream).
#[pyfunction]
pub fn atac_closest_genes<'py>(
    py: Python<'py>,
    gtf: PathBuf,
    biotypes: Vec<String>,
    chrom: Vec<String>,
    start: Vec<u32>,
    end: Vec<u32>,
) -> PyResult<Bound<'py, PyDict>> {
    let regions = regions_from(&chrom, &start, &end)?;
    let (genes, hits) = py
        .detach(|| {
            let genes: Vec<GeneRecord> = read_gtf_genes(&gtf)?
                .into_iter()
                .filter(|g| biotypes.is_empty() || biotypes.contains(&g.biotype))
                .collect();
            if genes.is_empty() {
                return Err(AtacErrors::InvalidArgument(format!(
                    "no gene of the GTF has a biotype in {biotypes:?}"
                )));
            }
            let hits = closest_genes(&regions, &genes);
            Ok((genes, hits))
        })
        .map_err(atac_err)?;
    let pick = |f: fn(&GeneRecord) -> &String| -> Vec<Option<String>> {
        hits.iter()
            .map(|h| h.gene.map(|i| f(&genes[i]).clone()))
            .collect()
    };
    let out = PyDict::new(py);
    out.set_item("gene_name", pick(|g| &g.gene_name))?;
    out.set_item("gene_id", pick(|g| &g.gene_id))?;
    out.set_item(
        "distance",
        hits.iter()
            .map(|h| h.distance)
            .collect::<Vec<u32>>()
            .into_pyarray(py),
    )?;
    out.set_item(
        "tss_distance",
        hits.iter()
            .map(|h| h.tss_distance)
            .collect::<Vec<i64>>()
            .into_pyarray(py),
    )?;
    Ok(out)
}

/// Whether each region overlaps any of another set.
///
/// ### Params
///
/// * `chrom` - Region chromosomes
/// * `start` - Region starts
/// * `end` - Region ends
/// * `other_chrom` - Chromosomes of the set to test against
/// * `other_start` - Its starts
/// * `other_end` - Its ends
///
/// ### Returns
///
/// One flag per region (`bool`).
#[pyfunction]
pub fn atac_overlaps_any<'py>(
    py: Python<'py>,
    chrom: Vec<String>,
    start: Vec<u32>,
    end: Vec<u32>,
    other_chrom: Vec<String>,
    other_start: Vec<u32>,
    other_end: Vec<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let regions = regions_from(&chrom, &start, &end)?;
    let other = regions_from(&other_chrom, &other_start, &other_end)?;
    Ok(overlaps_any(&regions, &other).into_pyarray(py).into_any())
}

/// Peak to gene links over groups of cells (ArchR `addPeak2GeneLinks`).
///
/// ### Params
///
/// * `peak_counts` - Groups x peaks, summed counts, C order
/// * `gene_counts` - Groups x genes, summed counts, C order
/// * `chrom` - Peak chromosomes
/// * `start` - Peak starts
/// * `end` - Peak ends
/// * `tss_chrom` - TSS chromosome per gene column
/// * `tss_pos` - TSS position per gene column
/// * `max_distance` - Largest peak to TSS distance
/// * `scale` - Normalisation scale
///
/// ### Returns
///
/// Dict of `peak`, `gene` (`uint32` column indices), `distance` (`int64`),
/// `r`, `p`, `fdr` (`float64`), one row per tested pair.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn atac_peak_to_gene<'py>(
    py: Python<'py>,
    peak_counts: PyReadonlyArray2<'py, f64>,
    gene_counts: PyReadonlyArray2<'py, f64>,
    chrom: Vec<String>,
    start: Vec<u32>,
    end: Vec<u32>,
    tss_chrom: Vec<String>,
    tss_pos: Vec<u32>,
    max_distance: u32,
    scale: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let peaks = regions_from(&chrom, &start, &end)?;
    if tss_chrom.len() != tss_pos.len() {
        return Err(PyValueError::new_err(
            "tss_chrom and tss_pos differ in length",
        ));
    }
    let tss: Vec<(String, u32)> = tss_chrom.into_iter().zip(tss_pos).collect();
    let as_mat = |a: &PyReadonlyArray2<'py, f64>| -> PyResult<Mat<f64>> {
        let (r, c) = (a.shape()[0], a.shape()[1]);
        let v = a.c_slice()?;
        Ok(Mat::from_fn(r, c, |i, j| v[i * c + j]))
    };
    let (pc, gc) = (as_mat(&peak_counts)?, as_mat(&gene_counts)?);
    let params = LinkParams {
        max_distance,
        scale,
    };
    let links = py
        .detach(|| peak_to_gene_links(pc.as_ref(), gc.as_ref(), &peaks, &tss, &params))
        .map_err(atac_err)?;
    let out = PyDict::new(py);
    let col = |f: fn(&PeakGeneLink) -> u32| links.iter().map(f).collect::<Vec<u32>>();
    out.set_item("peak", col(|l| l.peak).into_pyarray(py))?;
    out.set_item("gene", col(|l| l.gene).into_pyarray(py))?;
    out.set_item(
        "distance",
        links
            .iter()
            .map(|l| l.distance)
            .collect::<Vec<i64>>()
            .into_pyarray(py),
    )?;
    let fcol = |f: fn(&PeakGeneLink) -> f64| links.iter().map(f).collect::<Vec<f64>>();
    out.set_item("r", fcol(|l| l.r).into_pyarray(py))?;
    out.set_item("p", fcol(|l| l.p).into_pyarray(py))?;
    out.set_item("fdr", fcol(|l| l.fdr).into_pyarray(py))?;
    Ok(out)
}

//////////////////
// Peak calling //
//////////////////

/// Call peaks per group of cells (MACS3 `callpeak`, no control).
///
/// ### Params
///
/// * `fragments` - The fragment file
/// * `barcodes` - Cells
/// * `groups` - Group of each cell, `0..n_groups`
/// * `tag_source` - `"insertion"` or `"fragment_start"`
/// * `keep_dup` - Tags kept per position, `None` for all
/// * `shift` - Tag shift before extension
/// * `extsize` - Tag extension
/// * `genome_size` - Effective genome size
/// * `llocal` - Local lambda window
/// * `q_value` - q-value cutoff
/// * `min_length` - Minimum peak length, `None` for `extsize`
/// * `max_gap` - Largest merged gap, `None` for MACS's tag size
/// * `max_mem_gb` - Tag budget of the first pass, `None` for one chromosome
///   at a time
/// * `tmp_dir` - Directory of the tag scratch file, `None` for the system one
///
/// ### Returns
///
/// Dict of `group` (`uint32`), `chrom`, `start`, `end`, `summit` (`uint32`,
/// 0-based) and `pileup`, `pscore`, `fold`, `qscore` (`float32`), groups in
/// order, peaks by chromosome name and position.
#[pyfunction]
#[pyo3(signature = (
    fragments, barcodes, groups, tag_source, keep_dup, shift, extsize,
    genome_size, llocal, q_value, min_length, max_gap, max_mem_gb, tmp_dir
))]
#[allow(clippy::too_many_arguments)]
pub fn atac_call_peaks<'py>(
    py: Python<'py>,
    fragments: PathBuf,
    barcodes: Vec<String>,
    groups: Vec<u32>,
    tag_source: &str,
    keep_dup: Option<u32>,
    shift: i32,
    extsize: u32,
    genome_size: f64,
    llocal: u32,
    q_value: f64,
    min_length: Option<u32>,
    max_gap: Option<u32>,
    max_mem_gb: Option<f64>,
    tmp_dir: Option<PathBuf>,
) -> PyResult<Bound<'py, PyDict>> {
    let tag_source = parse_tag_source(tag_source)
        .ok_or_else(|| PyValueError::new_err(format!("unknown tag_source '{tag_source}'")))?;
    let params = PeakCallParams {
        tag_source,
        keep_dup: keep_dup.map_or(KeepDup::All, KeepDup::AtMost),
        shift,
        extsize,
        genome_size,
        llocal,
        q_value,
        min_length,
        max_gap,
        max_mem_gb,
        tmp_dir,
    };
    let peaks = py
        .detach(|| call_peaks(&fragments, &barcodes, &groups, Some(params)))
        .map_err(atac_err)?;

    let flat: Vec<(u32, &NarrowPeak)> = peaks
        .iter()
        .enumerate()
        .flat_map(|(g, ps)| ps.iter().map(move |p| (g as u32, p)))
        .collect();
    let u32s = |f: fn(&NarrowPeak) -> u32| flat.iter().map(|(_, p)| f(p)).collect::<Vec<u32>>();
    let f32s = |f: fn(&NarrowPeak) -> f32| flat.iter().map(|(_, p)| f(p)).collect::<Vec<f32>>();
    let out = PyDict::new(py);
    out.set_item(
        "group",
        flat.iter()
            .map(|&(g, _)| g)
            .collect::<Vec<u32>>()
            .into_pyarray(py),
    )?;
    out.set_item(
        "chrom",
        flat.iter()
            .map(|(_, p)| p.chrom.clone())
            .collect::<Vec<_>>(),
    )?;
    out.set_item("start", u32s(|p| p.start).into_pyarray(py))?;
    out.set_item("end", u32s(|p| p.end).into_pyarray(py))?;
    out.set_item("summit", u32s(|p| p.summit).into_pyarray(py))?;
    out.set_item("pileup", f32s(|p| p.pileup).into_pyarray(py))?;
    out.set_item("pscore", f32s(|p| p.pscore).into_pyarray(py))?;
    out.set_item("fold", f32s(|p| p.fold).into_pyarray(py))?;
    out.set_item("qscore", f32s(|p| p.qscore).into_pyarray(py))?;
    Ok(out)
}

////////////////
// Multiplets //
////////////////

/// AMULET multiplet detection from fragment overlaps.
///
/// ### Params
///
/// * `fragments` - The fragment file
/// * `barcodes` - Cells to test
/// * `restrict_beds` - BED files of regions to drop (repeats, blacklists)
/// * `max_overlap` - Overlapping fragments a diploid cell can explain
/// * `max_fragment_len` - Longest valid fragment
/// * `repeat_q` - q-value under which a site is a repeat
/// * `multiplet_q` - q-value under which a cell is a multiplet
/// * `chroms` - Chromosomes to use, `None` for the autosomes
/// * `max_mem_gb` - Read budget, `None` for one chromosome at a time
/// * `count_trailing_loci` - Count loci no later fragment passes
///
/// ### Returns
///
/// Dict of per-cell `n_overlaps`, `n_sites` (`uint32`), `p_value`, `q_value`
/// (`float64`) and `multiplet` (`bool`).
#[pyfunction]
#[pyo3(signature = (
    fragments, barcodes, restrict_beds, max_overlap, max_fragment_len, repeat_q,
    multiplet_q, chroms, max_mem_gb, count_trailing_loci
))]
#[allow(clippy::too_many_arguments)]
pub fn atac_amulet<'py>(
    py: Python<'py>,
    fragments: PathBuf,
    barcodes: Vec<String>,
    restrict_beds: Vec<PathBuf>,
    max_overlap: u32,
    max_fragment_len: u32,
    repeat_q: f64,
    multiplet_q: f64,
    chroms: Option<Vec<String>>,
    max_mem_gb: Option<f64>,
    count_trailing_loci: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let params = AmuletParams {
        max_overlap,
        max_fragment_len,
        repeat_q,
        multiplet_q,
        chroms,
        max_mem_gb,
        count_trailing_loci,
    };
    let res = py
        .detach(|| {
            let mut restrict = Vec::new();
            for bed in &restrict_beds {
                restrict.extend(read_bed(bed)?);
            }
            amulet(&fragments, &barcodes, &restrict, Some(params))
        })
        .map_err(atac_err)?;
    let out = PyDict::new(py);
    out.set_item("n_overlaps", res.n_overlaps.into_pyarray(py))?;
    out.set_item("n_sites", res.n_sites.into_pyarray(py))?;
    out.set_item("p_value", res.p_value.into_pyarray(py))?;
    out.set_item("q_value", res.q_value.into_pyarray(py))?;
    out.set_item("multiplet", res.multiplet.into_pyarray(py))?;
    Ok(out)
}

/////////////////////
// TF-IDF and LSI  //
/////////////////////

/// Switch a store to TF-IDF over a set of cells.
///
/// ### Params
///
/// * `f_path_cells` - Cell-based file
/// * `f_path_genes` - Gene-based file
/// * `cells` - Cells for the IDF, `None` for all
/// * `scale` - Scale factor
///
/// ### Returns
///
/// The IDF as `float64`.
#[pyfunction]
#[pyo3(signature = (f_path_cells, f_path_genes, cells, scale))]
pub fn atac_set_tf_idf<'py>(
    py: Python<'py>,
    f_path_cells: PathBuf,
    f_path_genes: PathBuf,
    cells: Option<PyReadonlyArray1<'py, u32>>,
    scale: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let cells = cells.map(|c| index_vec(&c)).transpose()?;
    let (cf, gf) = (path_str(&f_path_cells)?, path_str(&f_path_genes)?);
    let idf = py
        .detach(|| set_tf_idf_on_store(cf, gf, cells.as_deref(), scale))
        .map_err(atac_err)?;
    Ok(f64_array(py, &idf))
}

/// Total raw counts per feature, their empirical percentiles and the top
/// features (Signac `FindTopFeatures`).
///
/// ### Params
///
/// * `f_path_genes` - Gene-based file
/// * `cells` - Cells to sum over, `None` for all
/// * `min_cutoff` - `"q<N>"` keeps features above the N-th percentile, a
///   number those with more counts, `None` or `"all"` every feature
///
/// ### Returns
///
/// Dict of `count` and `percentile` (`float64`) and `top_feature` (`bool`).
#[pyfunction]
#[pyo3(signature = (f_path_genes, cells, min_cutoff = None))]
pub fn atac_feature_totals<'py>(
    py: Python<'py>,
    f_path_genes: PathBuf,
    cells: Option<PyReadonlyArray1<'py, u32>>,
    min_cutoff: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let cutoff = match min_cutoff {
        None => TopFeatureCutoff::All,
        Some(s) => parse_top_feature_cutoff(s).ok_or_else(|| {
            PyValueError::new_err(format!(
                "min_cutoff must be 'qN' with N in [0, 100], a number or 'all', got '{s}'"
            ))
        })?,
    };
    let cells = cells.map(|c| index_vec(&c)).transpose()?;
    let gf = path_str(&f_path_genes)?;
    let totals = py
        .detach(|| {
            let reader = ParallelSparseReader::new(gf)?;
            feature_total_stats(&reader, cells.as_deref())
        })
        .map_err(atac_err)?;
    let mut top = vec![false; totals.count.len()];
    for i in select_top_features(&totals, cutoff) {
        top[i] = true;
    }
    let out = PyDict::new(py);
    out.set_item("count", totals.count.into_pyarray(py))?;
    out.set_item("percentile", totals.percentile.into_pyarray(py))?;
    out.set_item("top_feature", top.into_pyarray(py))?;
    Ok(out)
}

/// LSI of a TF-IDF store.
///
/// ### Params
///
/// * `f_path_cells` - Cell-based file
/// * `f_path_genes` - Gene-based file
/// * `cells` - Cells, output row order
/// * `features` - Features to use
/// * `n_comp` - Components
/// * `solver` - `"auto"`, `"exact"`, `"randomised"` or `"covariance"`
/// * `scale_embeddings` - Z-score each component
/// * `scale_max` - Optional clip of the z-scores
/// * `seed` - Seed
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// Dict of `embedding` (`(cells, n_comp)` `float32`), `loadings`
/// (`(features, n_comp)` `float32`), `singular_values` and `depth_cor`
/// (`float64`).
#[pyfunction]
#[pyo3(signature = (
    f_path_cells, f_path_genes, cells, features, n_comp, solver = "auto",
    scale_embeddings = true, scale_max = None, seed = 42, verbose = 0
))]
#[allow(clippy::too_many_arguments)]
pub fn atac_lsi<'py>(
    py: Python<'py>,
    f_path_cells: PathBuf,
    f_path_genes: PathBuf,
    cells: PyReadonlyArray1<'py, u32>,
    features: PyReadonlyArray1<'py, u32>,
    n_comp: usize,
    solver: &str,
    scale_embeddings: bool,
    scale_max: Option<f32>,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let solver = lsi_solver(solver)?;
    let cells = index_vec(&cells)?;
    let features = index_vec(&features)?;
    let (cf, gf) = (path_str(&f_path_cells)?, path_str(&f_path_genes)?);
    let params = LsiParams::new(n_comp, solver, scale_embeddings, scale_max);
    let res = py
        .detach(|| lsi_on_store(cf, gf, &cells, &features, &params, seed, verbose))
        .map_err(atac_err)?;
    let out = PyDict::new(py);
    out.set_item("embedding", mat_array(py, &res.embedding)?)?;
    out.set_item("loadings", mat_array(py, &res.loadings)?)?;
    out.set_item("singular_values", f64_array(py, &res.singular_values))?;
    out.set_item("depth_cor", f64_array(py, &res.depth_cor))?;
    Ok(out)
}

/// Project cells of a TF-IDF store onto a fitted LSI (Seurat
/// `ProjectSVD(mode = "lsi")`, no centring or scaling).
///
/// ### Params
///
/// * `f_path_cells` - Cell-based file of the query store
/// * `f_path_genes` - Gene-based file of the query store (TF-IDF norm)
/// * `cells` - Query cells, output row order
/// * `features` - Query features, in the row order of `loadings`
/// * `loadings` - `(features, n_comp)` loadings of the fit
/// * `singular_values` - Singular values of the fit
///
/// ### Returns
///
/// `(cells, n_comp)` `float32`.
#[pyfunction]
pub fn atac_project_lsi<'py>(
    py: Python<'py>,
    f_path_cells: PathBuf,
    f_path_genes: PathBuf,
    cells: PyReadonlyArray1<'py, u32>,
    features: PyReadonlyArray1<'py, u32>,
    loadings: PyReadonlyArray2<'py, f32>,
    singular_values: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyAny>> {
    let cells = index_vec(&cells)?;
    let features = index_vec(&features)?;
    let loadings = mat_view(&loadings)?;
    let sv = singular_values.c_slice()?;
    let (cf, gf) = (path_str(&f_path_cells)?, path_str(&f_path_genes)?);
    let res = py
        .detach(|| {
            let tf_idf = read_tf_idf(cf, gf, &cells, &features, None)?;
            project_lsi(&tf_idf, loadings, sv)
        })
        .map_err(atac_err)?;
    mat_array(py, &res)
}

/// rLSI integration of an embedding over a peak or tile store.
///
/// ### Params
///
/// * `f_path_cells` - Cell-based file of the store
/// * `f_path_genes` - Gene-based file of the store
/// * `cells` - Cells, rows of `embedding`
/// * `features` - Features of the per-batch LSIs
/// * `batch` - 0-based batch per cell
/// * `embedding` - `(cells, d)` embedding to integrate
/// * `dims` - 0-based LSI components the anchors use
/// * `n_comp` - Components of the per-batch LSIs
/// * `solver` - SVD solver
/// * `k_anchor` - Neighbours for the anchors
/// * `k_score` - Neighbours for the anchor scores
/// * `k_weight` - Anchors per cell in the correction weights
/// * `sd` - Bandwidth divisor of the weights
/// * `l2_norm` - Scale and L2 normalise the anchor spaces
/// * `knn_params` - `to_rust(KnnParams)`
/// * `seed` - Seed
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// The integrated `(cells, d)` `float32` embedding.
#[pyfunction]
#[pyo3(signature = (
    f_path_cells, f_path_genes, cells, features, batch, embedding, dims, n_comp, solver,
    k_anchor, k_score, k_weight, sd, l2_norm, knn_params, seed = 42, verbose = 0
))]
#[allow(clippy::too_many_arguments)]
pub fn atac_rlsi<'py>(
    py: Python<'py>,
    f_path_cells: PathBuf,
    f_path_genes: PathBuf,
    cells: PyReadonlyArray1<'py, u32>,
    features: PyReadonlyArray1<'py, u32>,
    batch: PyReadonlyArray1<'py, u32>,
    embedding: PyReadonlyArray2<'py, f32>,
    dims: PyReadonlyArray1<'py, u32>,
    n_comp: usize,
    solver: &str,
    k_anchor: usize,
    k_score: usize,
    k_weight: usize,
    sd: f32,
    l2_norm: bool,
    knn_params: &Bound<'py, PyAny>,
    seed: usize,
    verbose: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let solver = lsi_solver(solver)?;
    let params = RlsiParams {
        dims: index_vec(&dims)?,
        k_anchor,
        k_score,
        k_weight,
        sd,
        l2_norm,
        lsi: LsiParams::new(n_comp, solver, true, None),
        knn_params: from_py::<KnnParams>(knn_params, "knn params")?,
    };
    let cells = index_vec(&cells)?;
    let features = index_vec(&features)?;
    let batch = index_vec(&batch)?;
    let embedding = mat_view(&embedding)?.to_owned();
    let (cf, gf) = (path_str(&f_path_cells)?, path_str(&f_path_genes)?);
    let res = py
        .detach(|| {
            rlsi_on_store(
                cf, gf, &cells, &features, &batch, &embedding, &params, seed, verbose,
            )
        })
        .map_err(atac_err)?;
    mat_array(py, &res)
}
