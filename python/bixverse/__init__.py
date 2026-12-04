"""Single-cell streaming for Python, in Rust.

Opens a bixverse binary sparse store and yields minibatches fast enough to keep
a GPU training loop fed. The decode never leaves Rust: a feeder thread
decompresses and materialises batches ahead of the consumer, releasing the GIL
while it works.

    >>> import bixverse as bv
    >>> reader = bv.CellReader("counts.bin")
    >>> loader = bv.CellLoader(reader, batch_size=256, layer="norm")
    >>> for batch in loader:
    ...     x = batch.scipy_csr()

Batches are sparse CSR by default. Pass ``sparse=False`` for a dense
``(batch_size, n_genes)`` array, and expect it to cost a zero-fill and a
scatter over every gene whether or not it holds a count.
"""

from . import (
    _bixverse,
    annotate,
    atac,
    cnv,
    de,
    dialogue,
    doublets,
    graph,
    integrate,
    io,
    lr,
    metacells,
    mm,
    nmf,
    pathways,
    pipeline,
    pl,
    pp,
    qc,
    traj,
    trees,
)
from ._bixverse import (
    BixverseError,
    CellReader,
    SparseFileError,
    __core_version__,
    __version__,
)
from ._core.agent_skill import install_agent_skill, warn_stale_agent_skills
from ._core.atac_exp import SingleCellsAtac
from ._core.db import TableNotFoundError
from ._core.metacells import MetaCells
from ._core.multimodal import SingleCellsMultiModal
from ._core.single_cells import Counts, SingleCells, get_counts
from ._core.state import CsrMatrix, KnnGraph, MagicLayer, ScCache, ScMap, Stamp
from ._core.subset import SingleCellsSubset, merge_subset_obs
from ._log import attach
from .loader import Batch, CellLoader

attach("bixverse")
warn_stale_agent_skills()

__all__ = [
    "Batch",
    "BixverseError",
    "CellLoader",
    "CellReader",
    "Counts",
    "CsrMatrix",
    "KnnGraph",
    "MagicLayer",
    "MetaCells",
    "ScCache",
    "ScMap",
    "SingleCells",
    "SingleCellsAtac",
    "SingleCellsMultiModal",
    "SingleCellsSubset",
    "SparseFileError",
    "Stamp",
    "TableNotFoundError",
    "__core_version__",
    "__version__",
    "_bixverse",
    "annotate",
    "atac",
    "cnv",
    "de",
    "dialogue",
    "doublets",
    "get_counts",
    "graph",
    "install_agent_skill",
    "integrate",
    "io",
    "lr",
    "merge_subset_obs",
    "metacells",
    "mm",
    "nmf",
    "pathways",
    "pipeline",
    "pl",
    "pp",
    "qc",
    "traj",
    "trees",
]
