"""scSLIDE: one vector per sample from landmark densities, then a diffusion map
over the samples.

`run_scslide` sketches every sample, fits a PLS against a sample-level
phenotype, picks landmark cells by leverage score and counts each cell against
its nearest landmarks (WNN over the PCA and the PLS). `scslide_landmark_counts`
does the counting alone over two embeddings you supply. `sample_diffusion_map`
turns the landmark x sample counts into sample coordinates.

    >>> res = run_scslide(sc, "donor", "disease", cell_type_col="cell_type")
    >>> dm = sample_diffusion_map(res)
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from beartype import beartype

from bixverse import _bixverse
from bixverse._core.graph import _embedding, _first_dims
from bixverse._core.integrate import _hard_state
from bixverse._core.pp import _factor_codes, _obs_aligned
from bixverse._core.repr import compact_repr
from bixverse._core.subset import ScOrScSubset
from bixverse._validate import Verbose
from bixverse.params import SampleDmParams, ScSlideParams, to_rust

logger = logging.getLogger(__name__)


###########
# Records #
###########


@beartype
@dataclass(frozen=True, repr=False)
class ScSlideRes:
    """Landmark densities of scSLIDE.

    Attributes:
        counts: `(n_landmarks, n_samples)` cells per landmark and sample.
            Landmark cells are not counted.
        samples: Sample names, the columns of `counts`.
        sample_meta: One row per sample: `sample` and the phenotype columns.
        landmark_ids: Cell id of each landmark, the rows of `counts`.
        landmark_labels: Cell type of each landmark, or `None` without
            `cell_type_col`.
        cell_ids: The kept cells, in `cells_to_keep` order.
        cell_landmarks: `(n_cells, k_count)` landmarks each cell was counted
            against, 0-based rows of `counts`, best first.
        pls_embedding: `(n_cells, n_comp)` PLS scores; with `n_folds > 1` each
            cell's from the model that did not see its sample.
        sample_folds: Fold per sample, in `samples` order.
        training_cell_ids: The training sketch.
        pls_genes: Gene ids the PLS of each fold was fitted on.
        params: The parameters, plus `used_emb` and `phenotype`.
    """

    counts: np.ndarray
    samples: tuple[str, ...]
    sample_meta: pl.DataFrame
    landmark_ids: np.ndarray
    landmark_labels: np.ndarray | None
    cell_ids: np.ndarray
    cell_landmarks: np.ndarray
    pls_embedding: np.ndarray
    sample_folds: np.ndarray
    training_cell_ids: np.ndarray
    pls_genes: tuple[np.ndarray, ...]
    params: dict[str, object]

    def __repr__(self) -> str:
        return compact_repr(
            "ScSlideRes",
            n_landmarks=self.counts.shape[0],
            n_samples=len(self.samples),
            n_cells=len(self.cell_ids),
            n_folds=len(self.pls_genes),
        )


@beartype
@dataclass(frozen=True, repr=False)
class ScSlideCountsRes:
    """Landmark densities from embeddings you supplied.

    Attributes:
        counts: `(n_landmarks, n_samples)` cells per landmark and sample.
            Landmark cells are not counted.
        samples: Sample names, the columns of `counts`.
        sample_meta: One row per sample, the `sample` column only.
        landmark_ids: Cell id of each landmark, the rows of `counts`.
        cell_ids: The kept cells, in `cells_to_keep` order.
        cell_landmarks: `(n_cells, k_count)` landmarks each cell was counted
            against, 0-based rows of `counts`, best first.
        params: The parameters, plus `embd_one` and `embd_two`.
    """

    counts: np.ndarray
    samples: tuple[str, ...]
    sample_meta: pl.DataFrame
    landmark_ids: np.ndarray
    cell_ids: np.ndarray
    cell_landmarks: np.ndarray
    params: dict[str, object]

    def __repr__(self) -> str:
        return compact_repr(
            "ScSlideCountsRes",
            n_landmarks=self.counts.shape[0],
            n_samples=len(self.samples),
            n_cells=len(self.cell_ids),
        )


@beartype
@dataclass(frozen=True, repr=False)
class SampleDiffusionRes:
    """Sample coordinates from scSLIDE's landmark densities.

    Attributes:
        dcs: `sample`, the phenotype columns and `DC_1` ... `DC_n`.
        residuals: `(n_landmarks, n_samples)` chi-squared residuals of the
            counts, before scaling.
        params: The parameters.
    """

    dcs: pl.DataFrame
    residuals: np.ndarray
    params: dict[str, object]

    def __repr__(self) -> str:
        n_dcs = sum(c.startswith("DC_") for c in self.dcs.columns)
        return compact_repr(
            "SampleDiffusionRes", n_samples=self.dcs.height, n_dcs=n_dcs
        )


#############
# Functions #
#############


@beartype
def _phenotype_matrix(
    obs: pl.DataFrame, sample_col: str, phenotype: Sequence[str], samples: list[str]
) -> tuple[np.ndarray, pl.DataFrame]:
    """The phenotype per sample: numeric columns as they are, the rest one-hot
    over all levels.

    Raises:
        ValueError: On a missing value or a phenotype that varies within a
            sample.
    """
    meta = obs.select(
        pl.col(sample_col).cast(pl.String).alias("sample"), *phenotype
    ).unique(maintain_order=True)
    if meta.height != meta["sample"].n_unique():
        bad = meta.filter(pl.col("sample").is_duplicated())["sample"].unique().to_list()
        raise ValueError(
            f"The phenotype must be constant within a sample; it varies in {bad[:5]}."
        )
    meta = pl.DataFrame({"sample": samples}).join(meta, on="sample", how="left")
    blocks = []
    for col in phenotype:
        values = meta[col]
        if values.null_count():
            raise ValueError(f"Phenotype column '{col}' holds missing values.")
        if values.dtype.is_numeric():
            blocks.append(values.cast(pl.Float64).to_numpy()[:, None])
        else:
            codes, levels = _factor_codes(values, col)
            blocks.append(np.eye(len(levels))[codes])
    return np.ascontiguousarray(np.hstack(blocks), dtype=np.float64), meta


@beartype
def run_scslide(
    sc: ScOrScSubset,
    sample_col: str,
    phenotype: str | Sequence[str],
    *,
    cell_type_col: str | None = None,
    embd_to_use: str = "pca",
    no_embd_to_use: int | None = None,
    scslide_params: ScSlideParams | None = None,
    seed: int = 42,
    verbose: Verbose = True,
) -> ScSlideRes:
    """Landmark x sample densities, scSLIDE's first half.

    Sketches `n_cells_per_donor` cells per sample, fits a PLS of the scaled
    HVGs (plus the phenotype-correlated genes per cell type) against the
    phenotype, projects every cell, draws landmarks from the sketch by leverage
    score and counts each non-landmark cell against its `k_count` nearest
    landmarks under a fixed-weight WNN over the embedding and the PLS.

    The phenotype is a sample label, so an in-sample PLS separates the samples
    by it partly by construction. Set `n_folds` above 1 to cross-fit: each fold
    of samples is embedded by a model that never saw it.

    Args:
        sc: The experiment, with HVGs and the embedding.
        sample_col: obs column with the sample (donor) per cell.
        phenotype: obs column(s) holding a sample-level phenotype, constant
            within a sample. Numeric columns enter as they are, others one-hot.
        cell_type_col: obs column with cell types, for the correlated genes and
            the landmark labels. `None` treats all cells as one group.
        embd_to_use: The cell-state embedding of the first WNN modality.
        no_embd_to_use: Leading embedding dimensions to use. `None` for all.
        scslide_params: The parameters. `None` uses the defaults.
        seed: Seed.
        verbose: Print progress.

    Returns:
        The `ScSlideRes`.

    Raises:
        ValueError: If the HVGs or the embedding are missing or stale, a kept
            cell lacks a sample, or the phenotype varies within a sample.

    References:
        Jiang, et al., Cell, 2026.

    Examples:
        >>> res = bv.traj.run_scslide(sc, "donor", "disease", cell_type_col="celltype")
        >>> res.counts.shape
    """
    params = scslide_params or ScSlideParams()
    phenotype = [phenotype] if isinstance(phenotype, str) else list(phenotype)
    _hard_state(sc, [embd_to_use])
    hvg = sc.map.hvg
    if hvg is None:
        raise ValueError("No HVGs found. Run bv.pp.find_hvg() first.")
    embd = _embedding(sc, embd_to_use)
    if embd is None:
        raise ValueError(f"No embedding '{embd_to_use}' found.")
    embd = _first_dims(embd, no_embd_to_use)

    cols = [sample_col, *phenotype, *([cell_type_col] if cell_type_col else [])]
    obs = _obs_aligned(sc, cols)
    missing = [c for c in cols if c not in obs.columns]
    if missing:
        raise ValueError(f"Columns {missing} not found in the obs table.")
    donors, samples = _factor_codes(obs[sample_col].cast(pl.String), sample_col)
    y, meta = _phenotype_matrix(obs, sample_col, phenotype, samples)
    types, type_levels = (
        _factor_codes(obs[cell_type_col].cast(pl.String), cell_type_col)
        if cell_type_col
        else (None, None)
    )

    res = _bixverse.scslide(
        str(sc.cells_path),
        sc.cells_to_keep,
        donors,
        y,
        types,
        np.ascontiguousarray(hvg, dtype=np.uint32),
        embd,
        to_rust(params),
        seed,
        int(verbose),
    )

    cell_ids = sc.cell_ids(sc.cells_to_keep)
    landmarks = res["landmarks"]
    landmark_labels = (
        None
        if types is None or type_levels is None
        else np.asarray(type_levels, dtype=object)[types[landmarks]]
    )
    return ScSlideRes(
        counts=res["counts"],
        samples=tuple(samples),
        sample_meta=meta,
        landmark_ids=cell_ids[landmarks],
        landmark_labels=landmark_labels,
        cell_ids=cell_ids,
        cell_landmarks=res["cell_landmarks"],
        pls_embedding=res["pls_embedding"],
        sample_folds=res["donor_folds"],
        training_cell_ids=cell_ids[res["training_cells"]],
        pls_genes=tuple(sc.gene_ids(g) for g in res["pls_genes"]),
        params={**to_rust(params), "used_emb": embd_to_use, "phenotype": phenotype},
    )


@beartype
def _modality(
    sc: ScOrScSubset, embd: str | np.ndarray, no_dims: int | None, arg: str
) -> tuple[np.ndarray, str]:
    """One WNN modality: a cached embedding by name, or an array over the kept
    cells, with its label for the params.

    Raises:
        ValueError: If the embedding is missing or stale, or the array does
            not have one row per kept cell.
    """
    if isinstance(embd, str):
        _hard_state(sc, [embd])
        cached = _embedding(sc, embd)
        if cached is None:
            raise ValueError(f"`{arg}`: no embedding '{embd}' found.")
        return _first_dims(cached, no_dims), embd
    if embd.ndim != 2 or embd.shape[0] != sc.n_cells:
        raise ValueError(
            f"`{arg}` needs one row per kept cell ({sc.n_cells}), got shape "
            f"{embd.shape}."
        )
    return _first_dims(embd, no_dims), "array"


@beartype
def scslide_landmark_counts(
    sc: ScOrScSubset,
    sample_col: str,
    landmarks: Sequence[str] | np.ndarray,
    *,
    embd_two: str | np.ndarray,
    embd_one: str | np.ndarray = "pca",
    no_embd_one: int | None = None,
    no_embd_two: int | None = None,
    scslide_params: ScSlideParams | None = None,
    seed: int = 42,
) -> ScSlideCountsRes:
    """Landmark x sample densities from two embeddings you already have.

    The counting step of `run_scslide` on its own: a fixed-weight WNN from
    every kept cell to the landmarks over the two embeddings, then each
    non-landmark cell counted against its `k_count` nearest landmarks. No
    sketch, PLS or landmark sampling, so it takes a reference-mapped space, an
    integrated space or a PLS fitted elsewhere (Seurat's `FindmmNN` plus
    `GenerateSampleObject`). Feed the result to `sample_diffusion_map`.

    Args:
        sc: The experiment.
        sample_col: obs column with the sample (donor) per cell.
        landmarks: Cell ids of the landmarks, kept cells, no duplicates;
            `run_scslide(...).landmark_ids` for instance.
        embd_two: Second modality: a cached embedding by name or a
            `(n_cells, d)` array over the kept cells, in `cells_to_keep`
            order.
        embd_one: First modality, as `embd_two`.
        no_embd_one: Leading dimensions of `embd_one` to use. `None` for all.
        no_embd_two: Leading dimensions of `embd_two` to use. `None` for all.
        scslide_params: The parameters; only `wnn_k`, `knn_range`, `sigma_k`,
            `modality_weights`, `k_count` and `knn_method` are read. `None`
            uses the defaults.
        seed: Seed.

    Returns:
        The `ScSlideCountsRes`.

    Raises:
        ValueError: If an embedding is missing, stale or of the wrong length,
            a landmark is not a kept cell or repeats, or a kept cell lacks a
            sample.
        BixverseError: If there are fewer landmarks than `k_count`.

    References:
        Jiang, et al., Cell, 2026.

    Examples:
        >>> res = bv.traj.run_scslide(sc, "donor", "disease")
        >>> refit = bv.traj.scslide_landmark_counts(
        ...     sc, "donor", res.landmark_ids, embd_one="harmony",
        ...     embd_two=res.pls_embedding,
        ... )
        >>> dm = bv.traj.sample_diffusion_map(refit)
    """
    params = scslide_params or ScSlideParams()
    one, label_one = _modality(sc, embd_one, no_embd_one, "embd_one")
    two, label_two = _modality(sc, embd_two, no_embd_two, "embd_two")

    cell_ids = sc.cell_ids(sc.cells_to_keep)
    landmark_ids = [str(c) for c in landmarks]
    pos = {c: i for i, c in enumerate(cell_ids.tolist())}
    missing = [c for c in landmark_ids if c not in pos]
    if missing:
        raise ValueError(
            f"`landmarks`: {len(missing)} cell(s) are not kept cells, e.g. "
            f"'{missing[0]}'."
        )
    if len(set(landmark_ids)) != len(landmark_ids):
        raise ValueError("`landmarks` repeats a cell.")

    obs = _obs_aligned(sc, [sample_col])
    if sample_col not in obs.columns:
        raise ValueError(f"Column '{sample_col}' not found in the obs table.")
    donors, samples = _factor_codes(obs[sample_col].cast(pl.String), sample_col)

    rows = np.asarray([pos[c] for c in landmark_ids], dtype=np.uint32)
    out = _bixverse.scslide_landmark_counts(
        one,
        two,
        rows,
        np.ascontiguousarray(donors, dtype=np.uint32),
        len(samples),
        to_rust(params),
        seed,
    )
    return ScSlideCountsRes(
        counts=out["counts"],
        samples=tuple(samples),
        sample_meta=pl.DataFrame({"sample": samples}),
        landmark_ids=cell_ids[rows],
        cell_ids=cell_ids,
        cell_landmarks=out["cell_landmarks"],
        params={**to_rust(params), "embd_one": label_one, "embd_two": label_two},
    )


@beartype
def sample_diffusion_map(
    res: ScSlideRes | ScSlideCountsRes,
    *,
    dm_params: SampleDmParams | None = None,
    seed: int = 42,
) -> SampleDiffusionRes:
    """Sample coordinates from the landmark densities, scSLIDE's second half.

    Chi-squared residuals of the landmark x sample counts (correspondence
    analysis without the SVD), scaled per landmark as Seurat's `ScaleData`
    does (centred, unit variance, clipped at `scale_max`, constant landmarks
    dropped), then a diffusion map over the samples with cosine distance.
    Seurat runs destiny on `1 - Pearson` instead, so components agree with it
    up to sign and scale, not exactly.

    Args:
        res: The `run_scslide` or `scslide_landmark_counts` result.
        dm_params: The parameters. `None` uses the defaults; `k` is lowered to
            the number of samples minus one and `n_dcs` to the number of
            samples minus two when they do not fit, with a warning.
        seed: Seed of the eigensolver.

    Returns:
        The `SampleDiffusionRes`.

    Raises:
        ValueError: With fewer than three samples.

    References:
        Coifman & Lafon, Appl Comput Harmon Anal, 2006; Jiang, et al., Cell,
        2026.

    Examples:
        >>> params = bv.traj.SampleDmParams(k=8)
        >>> dm = bv.traj.sample_diffusion_map(res, dm_params=params)
        >>> dm.dcs.select("sample", "DC_1", "DC_2")
    """
    params = dm_params or SampleDmParams()
    n_samples = len(res.samples)
    if n_samples < 3:
        raise ValueError(
            f"A diffusion map needs three or more samples, got {n_samples}."
        )
    # Rust needs k < n_samples and n_dcs + 1 < n_samples
    k, n_dcs = min(params.k, n_samples - 1), min(params.n_dcs, n_samples - 2)
    if (k, n_dcs) != (params.k, params.n_dcs):
        logger.warning(
            "k = %i and n_dcs = %i do not fit %i samples; using %i and %i.",
            params.k,
            params.n_dcs,
            n_samples,
            k,
            n_dcs,
        )
        params = dataclasses.replace(params, k=k, n_dcs=n_dcs)
    out = _bixverse.scslide_diffusion_map(
        np.ascontiguousarray(res.counts, dtype=np.float64), to_rust(params), seed
    )
    dcs = pl.DataFrame(
        {f"DC_{i + 1}": out["dcs"][:, i] for i in range(out["dcs"].shape[1])}
    )
    return SampleDiffusionRes(
        dcs=pl.concat([res.sample_meta, dcs], how="horizontal"),
        residuals=out["residuals"],
        params=to_rust(params),
    )
