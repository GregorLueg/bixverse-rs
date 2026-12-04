"""Copy number inference from expression.

numbat's expression path through `cnv-sc-rs`: smoothed log-ratios against
normal reference cells, a cell hierarchy, HMMs on pseudobulks, consensus
segments, per-cell segment posteriors and a tumour/normal call. The counts
stream off the store in blocks, so data sets that do not fit in memory run
the same as small ones.

**What lands where.** `infer_cnv` writes `cnv_reference`, `cnv_leaf`,
`cnv_p_tumour` and `cnv_clone` to obs (null for dropped cells) and returns a
`CnvResult` with the bins, the segment table and the per-cell posteriors.

```python
res = bv.cnv.infer_cnv(
    sc,
    reference_key="cell_type",
    reference_groups=["T cell", "myeloid", "fibroblast"],
    gtf="gencode.v44.annotation.gtf.gz",
)
res.segments.filter(pl.col("state_post") != "neu")
```

**Gotchas.** Pick several normal cell types as the reference and leave
`pool_reference` off: each cell is compared against the profile it correlates
best with. Genes off chromosomes 1 to 22 are dropped. Gene loci come from a
GTF (matched on `gene_id`, Ensembl versions ignored, or on `gene_name`) or
from a frame with `gene_id`, `chrom`, `start` and `end`, 0-based half-open.
"""

from bixverse._core.cnv import LOG_ODDS_COLUMNS, CnvResult, infer_cnv

__all__ = ["LOG_ODDS_COLUMNS", "CnvResult", "infer_cnv"]
