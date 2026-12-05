"""scSLIDE: shapes, count bookkeeping, cross-fitting, phenotype guards and the
custom-embedding entry point on synthetic multi-sample data.
"""

import numpy as np
import polars as pl
import pytest

import bixverse as bv
from bixverse import pp, traj
from bixverse._core.scslide import _phenotype_matrix
from bixverse.params import MinQualityParams, SyntheticDataParams, to_rust

QC = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)
N_SAMPLES = 12
PARAMS = traj.ScSlideParams(
    n_cells_per_donor=60,
    n_landmarks=120,
    n_comp=4,
    cor_min_cells=20,
    knn_range=40,
    leverage_n_sketch=300,
)


@pytest.fixture(scope="module")
def sc(tmp_path_factory):
    """Twelve samples, half of them cases, with a numeric covariate."""
    data = bv.io.generate_single_cell_test_data(
        SyntheticDataParams(
            n_cells=1800, n_genes=120, n_samples=N_SAMPLES, sample_bias="even"
        ),
        seed=5,
    )
    sample_no = data.obs["sample_id"].str.extract(r"(\d+)").cast(pl.Int64)
    obs = data.obs.with_columns(
        pl.when(sample_no % 2 == 0)
        .then(pl.lit("case"))
        .otherwise(pl.lit("control"))
        .alias("condition"),
        (sample_no * 1.5).alias("age"),
    )
    sc = bv.io.load_csr(
        tmp_path_factory.mktemp("scslide") / "sc", data.counts, obs, data.var, qc=QC
    )
    pp.find_hvg(sc, hvg_no=60, verbose=False)
    pp.calculate_pca(sc, no_pcs=8, verbose=False)
    return sc


@pytest.fixture(scope="module")
def res(sc):
    return traj.run_scslide(
        sc,
        "sample_id",
        "condition",
        cell_type_col="cell_grp",
        scslide_params=PARAMS,
        verbose=False,
    )


def test_scslide_shapes_and_bookkeeping(sc, res):
    assert res.counts.shape == (PARAMS.n_landmarks, N_SAMPLES)
    assert res.cell_landmarks.shape == (sc.n_cells, PARAMS.k_count)
    assert res.pls_embedding.shape == (sc.n_cells, PARAMS.n_comp)
    # every non-landmark cell counts k_count times
    assert res.counts.sum() == (sc.n_cells - PARAMS.n_landmarks) * PARAMS.k_count
    assert len(set(res.landmark_ids)) == PARAMS.n_landmarks
    assert set(res.landmark_ids) <= set(res.training_cell_ids)
    assert res.landmark_labels is not None
    assert len(res.landmark_labels) == PARAMS.n_landmarks
    assert res.sample_meta.columns == ["sample", "condition"]
    assert tuple(res.sample_meta["sample"]) == res.samples


def test_scslide_cross_fitting(sc):
    params = traj.ScSlideParams(**{**to_rust(PARAMS), "n_folds": 3})
    res = traj.run_scslide(
        sc, "sample_id", "condition", scslide_params=params, verbose=False
    )
    assert len(res.pls_genes) == 3
    assert sorted(set(res.sample_folds.tolist())) == [0, 1, 2]
    assert res.counts.sum() == (sc.n_cells - PARAMS.n_landmarks) * PARAMS.k_count


def test_phenotype_matrix_numeric_and_factor_columns():
    """A numeric column enters as one column of its values, a string column
    one-hot over its sorted levels, both in sample order."""
    obs = pl.DataFrame(
        {
            "donor": ["b", "b", "a", "c", "a"],
            "age": [40, 40, 25, 61, 25],
            "status": ["sick", "sick", "well", "sick", "well"],
        }
    )
    y, meta = _phenotype_matrix(obs, "donor", ["age", "status"], ["a", "b", "c"])
    assert y.shape == (3, 3)
    assert meta["sample"].to_list() == ["a", "b", "c"]
    np.testing.assert_array_equal(y[:, 0], [25.0, 40.0, 61.0])
    # levels sort as "sick" < "well"
    np.testing.assert_array_equal(y[:, 1:], [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])


def test_scslide_numeric_phenotype(sc):
    res = traj.run_scslide(sc, "sample_id", "age", scslide_params=PARAMS, verbose=False)
    assert res.sample_meta["age"].dtype == pl.Float64


def test_scslide_refuses_phenotype_varying_within_sample(sc):
    with pytest.raises(ValueError, match="constant within a sample"):
        traj.run_scslide(
            sc, "sample_id", "cell_grp", scslide_params=PARAMS, verbose=False
        )


def test_landmark_counts_reproduces_run(sc, res):
    """The run's own embeddings and landmarks give the run's counts back."""
    out = traj.scslide_landmark_counts(
        sc,
        "sample_id",
        res.landmark_ids,
        embd_two=res.pls_embedding,
        scslide_params=PARAMS,
    )
    np.testing.assert_array_equal(out.counts, res.counts)
    np.testing.assert_array_equal(out.cell_landmarks, res.cell_landmarks)
    np.testing.assert_array_equal(out.landmark_ids, res.landmark_ids)
    assert out.samples == res.samples
    assert out.params["embd_one"] == "pca" and out.params["embd_two"] == "array"
    dm = traj.sample_diffusion_map(out, dm_params=traj.SampleDmParams(n_dcs=3, k=4))
    assert dm.dcs.columns == ["sample", "DC_1", "DC_2", "DC_3"]


def test_landmark_counts_guards(sc, res):
    kw = {"embd_two": res.pls_embedding, "scslide_params": PARAMS}
    ids = list(res.landmark_ids)
    with pytest.raises(ValueError, match="not kept cells"):
        traj.scslide_landmark_counts(sc, "sample_id", [*ids[:-1], "nope"], **kw)
    with pytest.raises(ValueError, match="repeats"):
        traj.scslide_landmark_counts(sc, "sample_id", [*ids[:-1], ids[0]], **kw)
    with pytest.raises(ValueError, match="one row per kept cell"):
        traj.scslide_landmark_counts(
            sc, "sample_id", ids, embd_two=res.pls_embedding[:-1], scslide_params=PARAMS
        )
    with pytest.raises(ValueError, match="no embedding"):
        traj.scslide_landmark_counts(sc, "sample_id", ids, embd_one="harmony", **kw)


def test_sample_diffusion_map(res):
    dm = traj.sample_diffusion_map(res, dm_params=traj.SampleDmParams(n_dcs=3, k=4))
    assert dm.dcs.height == N_SAMPLES
    assert dm.dcs.columns == ["sample", "condition", "DC_1", "DC_2", "DC_3"]
    assert np.isfinite(dm.dcs.select("DC_1", "DC_2", "DC_3").to_numpy()).all()
    # Pearson residuals of the counts: (c - e) / sqrt(e), e from the margins
    c = res.counts.astype(np.float64)
    e = np.outer(c.sum(axis=1), c.sum(axis=0)) / c.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        want = np.where(e > 0, (c - e) / np.sqrt(e), 0.0)
    np.testing.assert_allclose(dm.residuals, want, rtol=1e-10, atol=1e-12)


def test_sample_diffusion_map_lowers_k_and_n_dcs(res, caplog):
    with caplog.at_level("WARNING", logger="bixverse._core.scslide"):
        dm = traj.sample_diffusion_map(
            res, dm_params=traj.SampleDmParams(n_dcs=20, k=50)
        )
    assert dm.params["k"] == N_SAMPLES - 1
    assert dm.params["n_dcs"] == N_SAMPLES - 2
    assert "do not fit" in caplog.text


def test_sample_diffusion_map_keeps_k_at_the_boundary(res, caplog):
    """`k = n_samples - 1` fits and is used as given."""
    with caplog.at_level("WARNING", logger="bixverse._core.scslide"):
        dm = traj.sample_diffusion_map(
            res, dm_params=traj.SampleDmParams(n_dcs=3, k=N_SAMPLES - 1)
        )
    assert dm.params["k"] == N_SAMPLES - 1
    assert "do not fit" not in caplog.text


def test_scslide_params_cross_field_checks():
    with pytest.raises(ValueError, match="wnn_k"):
        traj.ScSlideParams(wnn_k=50, knn_range=40)
    with pytest.raises(ValueError, match="k_count"):
        traj.ScSlideParams(k_count=6, wnn_k=5)
    # pipnn is a valid kNN method here as everywhere else
    assert traj.ScSlideParams(knn_method="pipnn").knn_method == "pipnn"
