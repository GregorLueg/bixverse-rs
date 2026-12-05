"""Copy number inference over the store: a planted gain and loss, the obs
plumbing, loci from a GTF, and the guards."""

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

import bixverse as bv
from bixverse.params import CnvParams, MinQualityParams

QC = MinQualityParams(min_unique_genes=1, min_lib_size=1, min_cells=1)
N_NORMAL = 300
N_TUMOUR = 300
GENES_PER_CHROM = 100
N_CHROM = 4
# genes with no locus on an autosome, dropped before the run
N_OFF = 20


def _loci() -> pl.DataFrame:
    """Versioned gene ids, four autosomes of 100 genes in every label style,
    then chrX."""
    n = GENES_PER_CHROM * N_CHROM
    prefix = ["", "chr", "Chr", "CHR"]
    chrom = [
        f"{prefix[g // GENES_PER_CHROM]}{g // GENES_PER_CHROM + 1}" for g in range(n)
    ] + ["chrX"] * N_OFF
    start = [(g % GENES_PER_CHROM) * 20_000 + 1 for g in range(n + N_OFF)]
    return pl.DataFrame(
        {
            "gene_id": [f"ENSG{g:08d}.3" for g in range(n + N_OFF)],
            "chrom": chrom,
            "start": start,
            "end": [s + 10_000 for s in start],
        }
    )


def _write_gtf(path, loci: pl.DataFrame, gene_ids: list[str], gene_names: list[str]):
    """One gene line per locus; GTF is 1-based and closed."""
    lines = [
        f"{c}\ttest\tgene\t{s + 1}\t{e}\t.\t+\t.\t"
        f'gene_id "{gid}"; gene_name "{name}"; gene_type "protein_coding";'
        for (c, s, e), gid, name in zip(
            loci.select("chrom", "start", "end").iter_rows(),
            gene_ids,
            gene_names,
            strict=True,
        )
    ]
    path.write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def sc(tmp_path_factory):
    """Normal T and B cells, then tumour cells gaining chr2 and losing the
    first half of chr3."""
    rng = np.random.default_rng(7)
    n_genes = GENES_PER_CHROM * N_CHROM + N_OFF
    base = rng.gamma(2.0, 1.0, n_genes)
    labels = ["T"] * (N_NORMAL // 2) + ["B"] * (N_NORMAL // 2) + ["epi"] * N_TUMOUR
    mu = np.tile(base, (len(labels), 1))
    mu[N_NORMAL // 2 : N_NORMAL, :20] *= 3.0
    tumour = slice(N_NORMAL, N_NORMAL + N_TUMOUR)
    mu[tumour, 100:200] *= 1.5
    mu[tumour, 200:250] *= 0.5
    counts = sp.csr_matrix(rng.poisson(mu).astype(np.float32))
    obs = pl.DataFrame(
        {"cell_id": [f"c{i}" for i in range(len(labels))], "cell_type": labels}
    )
    var = _loci().select("gene_id")
    return bv.io.load_csr(
        tmp_path_factory.mktemp("cnv") / "sc", counts, obs, var, qc=QC, verbose=False
    )


@pytest.fixture(scope="module")
def res(sc):
    return bv.cnv.infer_cnv(
        sc,
        reference_key="cell_type",
        reference_groups=["T", "B"],
        genes=_loci(),
        cnv_params=CnvParams(block_cells=128),
        verbose=False,
    )


def test_infer_cnv_finds_the_planted_events(sc, res):
    assert len(res.genes_used) == GENES_PER_CHROM * N_CHROM
    np.testing.assert_array_equal(res.cell_idx, sc.cells_to_keep)
    assert res.bins.shape == (sc.n_cells, res.bin_table.height)
    calls = res.segments.filter(pl.col("state_post") != "neu")
    assert set(calls["chrom"].to_list()) == {2, 3}
    assert set(calls["state_post"].to_list()) == {"amp", "del"}
    p = res.p_tumour
    assert np.nanmean(p[N_NORMAL:]) > 0.9
    assert np.nanmean(p[:N_NORMAL]) < 0.1
    assert res.reference_names == ("T", "B")
    assert "CnvResult" in repr(res)


def test_infer_cnv_writes_obs(sc, res):
    obs = sc.obs(
        cols=["cnv_reference", "cnv_leaf", "cnv_p_tumour", "cnv_clone"], filtered=True
    )
    assert obs.height == sc.n_cells
    np.testing.assert_allclose(
        obs["cnv_p_tumour"].to_numpy(), res.p_tumour, equal_nan=True
    )
    assert set(obs["cnv_reference"].drop_nulls().to_list()) <= {"T", "B"}


def test_infer_cnv_gtf_matches_frame(sc, res, tmp_path):
    loci = _loci()
    gtf = tmp_path / "genes.gtf"
    _write_gtf(
        gtf, loci, loci["gene_id"].to_list(), [f"G{i}" for i in range(loci.height)]
    )
    via_gtf = bv.cnv.infer_cnv(
        sc,
        reference_key="cell_type",
        reference_groups=["T", "B"],
        gtf=gtf,
        cnv_params=CnvParams(block_cells=128),
        verbose=False,
    )
    assert via_gtf.genes_used == res.genes_used
    assert via_gtf.segments.select("chrom", "start", "end", "state_post").equals(
        res.segments.select("chrom", "start", "end", "state_post")
    )
    np.testing.assert_allclose(via_gtf.p_tumour, res.p_tumour, equal_nan=True)


def test_infer_cnv_gtf_matches_on_gene_name(sc, res, tmp_path):
    """`match_on="gene_name"` matches the store ids verbatim, version
    included, against the gene_name attribute."""
    loci = _loci()
    gtf = tmp_path / "names.gtf"
    _write_gtf(
        gtf, loci, [f"X{i}" for i in range(loci.height)], loci["gene_id"].to_list()
    )
    via_name = bv.cnv.infer_cnv(
        sc,
        reference_key="cell_type",
        reference_groups=["T", "B"],
        gtf=gtf,
        match_on="gene_name",
        cnv_params=CnvParams(block_cells=128),
        verbose=False,
    )
    assert via_name.genes_used == res.genes_used
    np.testing.assert_allclose(via_name.p_tumour, res.p_tumour, equal_nan=True)


def test_infer_cnv_pooled_reference(sc):
    """Pooled, the B-cell lineage genes on chr1 read as a copy number change;
    one profile per label keeps them neutral."""
    pooled = bv.cnv.infer_cnv(
        sc,
        reference_key="cell_type",
        reference_groups=["T", "B"],
        genes=_loci(),
        pool_reference=True,
        cnv_params=CnvParams(block_cells=128),
        verbose=False,
    )
    assert pooled.reference_names == ("reference",)
    refs = sc.obs(cols=["cnv_reference"], filtered=True)["cnv_reference"]
    assert set(refs.drop_nulls().to_list()) == {"reference"}
    calls = pooled.segments.filter(pl.col("state_post") != "neu")
    assert set(calls["chrom"].to_list()) == {1, 2, 3}


def test_infer_cnv_without_events(tmp_path):
    """Every cell normal: no consensus segment, so no posteriors and no
    tumour call, with a warning rather than an error."""
    rng = np.random.default_rng(11)
    n_genes = GENES_PER_CHROM * N_CHROM + N_OFF
    base = rng.gamma(2.0, 1.0, n_genes)
    labels = ["T"] * 200 + ["epi"] * 200
    counts = sp.csr_matrix(
        rng.poisson(np.tile(base, (len(labels), 1))).astype(np.float32)
    )
    obs = pl.DataFrame(
        {"cell_id": [f"c{i}" for i in range(len(labels))], "cell_type": labels}
    )
    flat = bv.io.load_csr(
        tmp_path / "flat", counts, obs, _loci().select("gene_id"), qc=QC, verbose=False
    )
    out = bv.cnv.infer_cnv(
        flat,
        reference_key="cell_type",
        reference_groups=["T"],
        genes=_loci(),
        cnv_params=CnvParams(block_cells=128),
        verbose=False,
    )
    assert out.segments.filter(pl.col("state_post") != "neu").height == 0
    assert out.log_odds.shape[1] == 0
    assert np.isnan(out.p_tumour).all()


def test_strip_version_only_touches_ensembl_ids():
    from bixverse._core.cnv import _strip_version

    got = _strip_version(
        ["ENSG00000141510.18", "ENSMUSG00000059552.4", "AC012345.1", "TP53", "ENSG1"]
    )
    assert got == [
        "ENSG00000141510",
        "ENSMUSG00000059552",
        "AC012345.1",
        "TP53",
        "ENSG1",
    ]


def test_infer_cnv_guards(sc):
    kw = {"reference_key": "cell_type", "verbose": False}
    with pytest.raises(ValueError, match="exactly one"):
        bv.cnv.infer_cnv(sc, reference_groups=["T"], **kw)
    with pytest.raises(ValueError, match="No kept cell"):
        bv.cnv.infer_cnv(sc, reference_groups=["NK"], genes=_loci(), **kw)
    with pytest.raises(ValueError, match="wrap a single one"):
        bv.cnv.infer_cnv(sc, reference_groups="T", genes=_loci(), **kw)
    with pytest.raises(ValueError, match="no column"):
        bv.cnv.infer_cnv(
            sc,
            reference_key="nope",
            reference_groups=["T"],
            genes=_loci(),
            verbose=False,
        )
