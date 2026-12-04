"""Copy number inference from expression, out of core.

numbat's expression path (tier 0) through `cnv-sc-rs`: smoothed log-ratios
against normal reference cells, a cell hierarchy, Poisson-lognormal HMMs on
pseudobulks, consensus segments, per-cell segment posteriors and a
tumour/normal call. The counts stream off the cell-major store in blocks, so
memory holds the bins and the per-gene sums, never the count matrix.

    >>> res = infer_cnv(sc, reference_key="cell_type",
    ...                 reference_groups=["T cell", "B cell", "fibroblast"],
    ...                 gtf="gencode.v44.annotation.gtf.gz")
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from beartype import beartype

from bixverse import _bixverse
from bixverse._core.repr import compact_repr
from bixverse._core.single_cells import SingleCells, check_rna_counts
from bixverse._validate import Verbose
from bixverse.params import CnvParams, to_rust

###########
# Globals #
###########

logger = logging.getLogger(__name__)

#: Last axis of `CnvResult.log_odds`: pooled log Bayes factor, LOH, deletion,
#: gain, each against neutral.
LOG_ODDS_COLUMNS = ("pooled", "loh", "del", "amp")

_AUTOSOME = r"(?i)^(?:chr)?([1-9]|1[0-9]|2[0-2])$"
# the version suffix of an Ensembl gene id (ENSG..., ENSMUSG..., ...); clone
# names such as AC012345.1 also end in .N but are distinct genes
_VERSION = re.compile(r"^(ENS[A-Z]*G\d+)\.\d+$")


###########
# Records #
###########


@beartype
@dataclass(frozen=True, repr=False)
class CnvResult:
    """Output of `infer_cnv`.

    Per-cell arrays have one row per entry of `cell_idx`. Cells the pipeline
    dropped (zero counts, or no usable reference) have `used == False`, `NaN`
    in float arrays and `-1` in integer ones. Posterior and clone arrays have
    zero columns when no consensus segment is non-neutral.

    Attributes:
        cell_idx: 0-based store cells, the row order.
        used: Cells that went through the pipeline.
        bins: Smoothed log-ratio signal, `(n_cells, n_bins)` float32.
        bin_table: One row per bin: `chrom`, `start`, `end` (bp), `n_genes`.
        leaf: Leaf cluster of the cell hierarchy, `-1` for none.
        segments: One row per consensus segment. `state` is the HMM call,
            `state_post` the retest call (`neu`, `amp`, `del`, `loh`), `p_*`
            the retest posteriors, `post_col` the column in `p_cnv` (null for
            neutral segments), `confident` whether it passed the entropy and
            LLR filters.
        p_cnv: Posterior probability of each non-neutral segment,
            `(n_cells, n_post)`.
        log_odds: Log-odds against neutral, `(n_cells, n_post, 4)`, last
            axis as `LOG_ODDS_COLUMNS`.
        mu: Baseline `mu` of the Poisson-lognormal fit per cell.
        sigma: Baseline `sigma` per cell.
        p_tumour: `1 - p(normal genotype)` per cell.
        clone: Most probable genotype per cell, `0` the normal one.
        clone_prob: Genotype posterior, `(n_cells, n_genotypes)`.
        genotypes: Per genotype its events as `(segment row, state)`; `state`
            is `None` unless the segment is multi-state.
        reference: Reference profile each cell correlates best with, an index
            into `reference_names`, `-1` for dropped cells.
        reference_names: Name per reference profile.
        genes_used: Ids of the genes with a locus on chromosomes 1 to 22.
        params: The parameters of the run.
    """

    cell_idx: np.ndarray
    used: np.ndarray
    bins: np.ndarray
    bin_table: pl.DataFrame
    leaf: np.ndarray
    segments: pl.DataFrame
    p_cnv: np.ndarray
    log_odds: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    p_tumour: np.ndarray
    clone: np.ndarray
    clone_prob: np.ndarray
    genotypes: list[list[tuple[int, str | None]]]
    reference: np.ndarray
    reference_names: tuple[str, ...]
    genes_used: tuple[str, ...]
    params: CnvParams

    def __repr__(self) -> str:
        """Summary of the run."""
        tumour = self.p_tumour[self.used]
        return compact_repr(
            "CnvResult",
            n_cells=len(self.cell_idx),
            n_used=int(self.used.sum()),
            n_genes=len(self.genes_used),
            n_bins=self.bin_table.height,
            n_segments=self.segments.height,
            n_cnv=int((self.segments["state_post"] != "neu").sum()),
            n_tumour=int((tumour > 0.5).sum()) if tumour.size else 0,
        )


###########
# Helpers #
###########


@beartype
def _strip_version(ids: Sequence[str] | np.ndarray) -> list[str]:
    """Ensembl ids without their `.N` version suffix; other ids unchanged."""
    return [_VERSION.sub(r"\1", str(g)) for g in ids]


@beartype
def _gene_loci(
    gene_ids: np.ndarray,
    genes: pl.DataFrame | None,
    gtf: Path | str | None,
    match_on: Literal["gene_id", "gene_name"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Store genes with a locus on chromosomes 1 to 22.

    Returns:
        The 0-based store genes, ascending, and their chromosome id
        (`uint32`), start and end (`uint64`).

    Raises:
        ValueError: Without exactly one of `genes` and `gtf`, on missing
            columns, or if no gene has a locus on an autosome.
    """
    if genes is None and gtf is not None:
        loci = pl.DataFrame(_bixverse.gtf_gene_loci(Path(gtf)))
        key = match_on
    elif genes is not None and gtf is None:
        missing = {"gene_id", "chrom", "start", "end"} - set(genes.columns)
        if missing:
            raise ValueError(f"genes lacks the columns {sorted(missing)}")
        loci, key = genes, "gene_id"
    else:
        raise ValueError("Pass exactly one of genes and gtf.")
    strip = key == "gene_id"
    keys = _strip_version(loci[key].to_list()) if strip else loci[key].to_list()
    loci = loci.select(
        pl.Series("key", keys, dtype=pl.String),
        pl.col("chrom").cast(pl.String),
        pl.col("start").cast(pl.Int64),
        pl.col("end").cast(pl.Int64),
    ).unique("key", keep="first", maintain_order=True)
    store = _strip_version(gene_ids) if strip else [str(g) for g in gene_ids]
    joined = (
        pl.DataFrame(
            {
                "gene": np.arange(len(store), dtype=np.uint32),
                "key": pl.Series(store, dtype=pl.String),
            }
        )
        .join(loci, on="key", how="inner")
        .with_columns(
            pl.col("chrom")
            .str.extract(_AUTOSOME, 1)
            .cast(pl.UInt32, strict=False)
            .alias("chrom_id")
        )
        .filter(
            pl.col("chrom_id").is_not_null()
            & pl.col("start").is_not_null()
            & pl.col("end").is_not_null()
            & (pl.col("start") >= 0)
        )
        .sort("gene")
    )
    if joined.height == 0:
        raise ValueError(
            "No gene has a locus on chromosomes 1 to 22; check the gene ids, "
            "match_on and the chromosome labels."
        )
    dropped = len(store) - joined.height
    if dropped:
        logger.info(
            "Dropping %i genes without a locus on chromosomes 1 to 22.", dropped
        )
    return (
        joined["gene"].to_numpy(),
        joined["chrom_id"].to_numpy(),
        joined["start"].cast(pl.UInt64).to_numpy(),
        joined["end"].cast(pl.UInt64).to_numpy(),
    )


@beartype
def _reference(
    sc: SingleCells,
    cell_idx: np.ndarray,
    reference_key: str,
    reference_groups: Sequence[str],
    pool: bool,
) -> tuple[np.ndarray, np.ndarray | None, tuple[str, ...]]:
    """Reference rows (positions in `cell_idx`) and, unless pooled, the
    profile per row.

    Raises:
        ValueError: On an unknown column, or a label with no cell.
    """
    if reference_key not in sc.obs_columns():
        raise ValueError(f"obs has no column {reference_key!r}")
    labels = (
        pl.DataFrame({"cell_idx": cell_idx})
        .join(
            sc.obs(cols=["cell_idx", reference_key]),
            on="cell_idx",
            how="left",
            maintain_order="left",
        )[reference_key]
        .cast(pl.String)
        .to_numpy()
    )
    groups = list(dict.fromkeys(reference_groups))
    empty = [g for g in groups if not (labels == g).any()]
    if empty:
        raise ValueError(f"No kept cell has {reference_key} in {empty}")
    rows = np.flatnonzero(np.isin(labels, groups)).astype(np.uint32)
    if pool:
        return rows, None, ("reference",)
    lookup = {g: i for i, g in enumerate(groups)}
    group = np.array([lookup[labels[r]] for r in rows], dtype=np.uint32)
    return rows, group, tuple(groups)


@beartype
def _scatter(
    rows: np.ndarray, x: np.ndarray, n_cells: int, fill: float | int
) -> np.ndarray:
    """Per-used-cell rows into a full-length array filled with `fill`."""
    out = np.full((n_cells, *x.shape[1:]), fill, dtype=x.dtype)
    out[rows] = x
    return out


@beartype
def _segments(raw: dict) -> pl.DataFrame:
    """The consensus segment table."""
    n_seg = len(raw["seg_chrom"])
    post_col = np.full(n_seg, -1, dtype=np.int64)
    entropy = np.full(n_seg, np.nan)
    confident = np.zeros(n_seg, dtype=bool)
    if "post_segs" in raw:
        cols = raw["post_segs"].astype(np.int64)
        post_col[cols] = np.arange(len(cols))
        entropy[cols] = raw["entropy"]
        confident[cols] = raw["confident"]
    return pl.DataFrame(
        {
            "chrom": raw["seg_chrom"],
            "seg": raw["seg_seg"],
            "start": raw["seg_start"],
            "end": raw["seg_end"],
            "n_genes": raw["seg_n_genes"],
            "bulk": raw["seg_bulk"],
            "state": pl.Series(raw["seg_state"], dtype=pl.String),
            "state_post": pl.Series(raw["seg_state_post"], dtype=pl.String),
            "phi_hat": raw["seg_phi_hat"],
            "s_phi": raw["seg_s_phi"],
            "llr": raw["seg_llr"],
            "p_neu": raw["seg_p_neu"],
            "p_amp": raw["seg_p_amp"],
            "p_del": raw["seg_p_del"],
            "p_loh": raw["seg_p_loh"],
            "multi_state": pl.Series(raw["seg_multi_state"], dtype=pl.List(pl.String)),
            "post_col": post_col,
            "entropy": entropy,
            "confident": confident,
        }
    ).with_columns(
        pl.col("bulk").replace(-1, None),
        pl.col("post_col").replace(-1, None),
    )


###############
# Entry point #
###############


@beartype
def infer_cnv(
    sc: SingleCells,
    *,
    reference_key: str,
    reference_groups: Sequence[str],
    genes: pl.DataFrame | None = None,
    gtf: Path | str | None = None,
    match_on: Literal["gene_id", "gene_name"] = "gene_id",
    pool_reference: bool = False,
    cnv_params: CnvParams | None = None,
    verbose: Verbose = True,
) -> CnvResult:
    """Copy number inference from expression against normal reference cells.

    The expression path of numbat: smoothed log-ratios against the reference,
    a cell hierarchy, Poisson-lognormal HMMs on pseudobulks, consensus
    segments, per-cell segment posteriors and a tumour/normal call. The raw
    counts stream off the cell-major store in blocks; memory holds the bins
    and per-gene sums, never the count matrix.

    Each reference label becomes its own profile and every cell is compared
    against the one it correlates best with, so a lineage-specific gene in
    one normal cell type does not read as a copy number change. Add a normal
    cell type close to the tumour's lineage when the data has one.

    Writes `cnv_reference` (the chosen profile's label), `cnv_leaf`,
    `cnv_p_tumour` and `cnv_clone` to obs, null for cells the pipeline
    dropped. Everything else is on the returned `CnvResult`.

    Args:
        sc: The experiment; runs over its kept cells.
        reference_key: obs column with the cell labels.
        reference_groups: Labels in `reference_key` taken as normal.
        genes: Gene loci: `gene_id` (matching `sc.gene_ids()`), `chrom`,
            `start`, `end` in bp, 0-based start and exclusive end as the GTF
            reader returns them. Exclusive with `gtf`.
        gtf: Gene annotation (GENCODE or Ensembl) to take the loci from.
        match_on: GTF attribute matched to `sc.gene_ids()`. Ensembl version
            suffixes (`ENSG00000141510.18`) are ignored on `gene_id`; other
            ids are matched as they are.
        pool_reference: Pool all reference cells into one profile.
        cnv_params: The parameters. `None` uses numbat's defaults.
        verbose: `0` (`False`) silent, `1` (`True`) stage timings.

    Returns:
        The `CnvResult`, rows in `sc.cells_to_keep` order.

    Raises:
        ValueError: On missing loci or reference labels, or a bare string as
            `reference_groups`.
        BixverseError: When the pipeline fails, e.g. too few cells per
            pseudobulk.

    References:
        Gao, et al., Nat. Biotechnol., 2023; Patel, et al., Science, 2014.

    Examples:
        >>> res = bv.cnv.infer_cnv(
        ...     sc, reference_key="cell_type",
        ...     reference_groups=["T cell", "myeloid", "fibroblast"],
        ...     gtf="gencode.v44.annotation.gtf.gz",
        ... )
        >>> res.segments.filter(pl.col("state_post") != "neu")
    """
    if isinstance(reference_groups, str):
        raise ValueError(
            "reference_groups takes a list of labels; wrap a single one: "
            f"[{reference_groups!r}]."
        )
    check_rna_counts(sc, "infer_cnv", refuse=True)
    params = cnv_params or CnvParams()
    cell_idx = sc.cells_to_keep.copy()
    n_cells = len(cell_idx)
    gene_ids = sc.gene_ids()
    gene_idx, chrom, start, end = _gene_loci(gene_ids, genes, gtf, match_on)
    ref_rows, ref_group, ref_names = _reference(
        sc, cell_idx, reference_key, reference_groups, pool_reference
    )
    if verbose:
        logger.info(
            "Inferring copy numbers over %i cells and %i genes, %i reference cells.",
            n_cells,
            len(gene_idx),
            len(ref_rows),
        )

    raw = _bixverse.sc_infer_cnv(
        str(sc.cells_path),
        cell_idx,
        gene_idx,
        chrom,
        start,
        end,
        to_rust(params),
        ref_rows,
        ref_group,
        int(verbose),
    )

    rows = raw["cells"].astype(np.int64)
    used = np.zeros(n_cells, dtype=bool)
    used[rows] = True
    if "log_odds" in raw:
        log_odds = _scatter(rows, raw["log_odds"], n_cells, np.nan)
        mu = _scatter(rows, raw["mu"], n_cells, np.nan)
        sigma = _scatter(rows, raw["sigma"], n_cells, np.nan)
    else:
        logger.warning("No non-neutral consensus segment; no per-cell posteriors.")
        log_odds = np.full((n_cells, 0, len(LOG_ODDS_COLUMNS)), np.nan, np.float32)
        mu = np.full(n_cells, np.nan, np.float32)
        sigma = np.full(n_cells, np.nan, np.float32)
    if "clone" in raw:
        p_tumour = _scatter(rows, raw["p_tumour"], n_cells, np.nan)
        clone = _scatter(rows, raw["clone"].astype(np.int32), n_cells, -1)
        clone_prob = _scatter(rows, raw["clone_prob"], n_cells, np.nan)
        post_segs = raw["post_segs"]
        genotypes = [
            [(int(post_segs[col]), state) for col, state in g] for g in raw["genotypes"]
        ]
    else:
        p_tumour = np.full(n_cells, np.nan, np.float32)
        clone = np.full(n_cells, -1, np.int32)
        clone_prob = np.full((n_cells, 0), np.nan, np.float32)
        genotypes = []
    with np.errstate(over="ignore"):
        p_cnv = 1.0 / (1.0 + np.exp(-log_odds[..., 0]))

    reference = raw["refs"]
    leaf = raw["leaf"]
    sc.add_obs(
        pl.DataFrame(
            {
                "cell_idx": cell_idx,
                "cnv_reference": pl.Series(
                    [ref_names[r] if r >= 0 else None for r in reference],
                    dtype=pl.String,
                ),
                "cnv_leaf": pl.Series(leaf, dtype=pl.Int32).replace(-1, None),
                "cnv_p_tumour": pl.Series(p_tumour, dtype=pl.Float32).fill_nan(None),
                "cnv_clone": pl.Series(clone, dtype=pl.Int32).replace(-1, None),
            }
        )
    )

    return CnvResult(
        cell_idx=cell_idx,
        used=used,
        bins=raw["bins"],
        bin_table=pl.DataFrame(
            {
                "chrom": raw["bin_chrom"],
                "start": raw["bin_start"],
                "end": raw["bin_end"],
                "n_genes": raw["bin_n_genes"],
            }
        ),
        leaf=leaf,
        segments=_segments(raw),
        p_cnv=p_cnv,
        log_odds=log_odds,
        mu=mu,
        sigma=sigma,
        p_tumour=p_tumour,
        clone=clone,
        clone_prob=clone_prob,
        genotypes=genotypes,
        reference=reference,
        reference_names=ref_names,
        genes_used=tuple(str(g) for g in gene_ids[gene_idx]),
        params=params,
    )
