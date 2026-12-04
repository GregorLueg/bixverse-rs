"""GPU kNN, neighbour graphs and clustering.

The functions write what their `bixverse.graph` twins write: the kNN and the
neighbour graph to the cache, stamped, the cluster labels to obs. The kNN runs
on the GPU; the graph built from it is the CPU one.

    >>> find_neighbours(sc)
    >>> find_clusters(sc, res=1.0)
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence

import numpy as np
from beartype import beartype

from bixverse import _bixverse
from bixverse._core.graph import (
    ClusterAlgorithm,
    FastClusters,
    LocalMoving,
    NodeOrder,
    _embedding,
    _fast_cluster,
    _find_clusters,
    _first_dims,
)
from bixverse._core.multimodal import (
    CacheModality,
    Modality,
    modality_cache,
    require_fresh,
    stamp,
)
from bixverse._core.single_cells import SingleCells
from bixverse._core.state import CsrMatrix, KnnGraph
from bixverse._core.subset import ScOrMc, ScOrScSubset
from bixverse._validate import Verbose
from bixverse.params import KnnGraphDefaults, to_rust
from bixverse_gpu import _bixverse_gpu
from bixverse_gpu._backend import Backend, pick
from bixverse_gpu.params import FastClusterGpuParams, KnnGpuDefaults

__all__ = [
    "fast_cluster",
    "find_clusters",
    "find_neighbours",
    "generate_knn",
]

logger = logging.getLogger(__name__)


###########
# Helpers #
###########


@beartype
def _knn(
    embd: np.ndarray,
    params: KnnGpuDefaults,
    seed: int,
    verbose: Verbose,
    backend: Backend,
) -> KnnGraph:
    """`knn_with_dist` on the GPU over an embedding."""
    indices, distances = pick("knn_with_dist", backend)(
        embd, to_rust(params), seed, verbose
    )
    return KnnGraph(indices=indices, distances=distances, dist_metric=params.ann_dist)


#######
# kNN #
#######


@beartype
def generate_knn(
    sc: SingleCells,
    *,
    embd_to_use: str = "pca",
    cells_to_use: Sequence[str] | None = None,
    no_embd_to_use: int | None = None,
    knn_params: KnnGpuDefaults | None = None,
    seed: int = 42,
    verbose: Verbose = True,
    backend: Backend = "wgpu",
) -> KnnGraph | None:
    """A GPU kNN over an embedding, without touching the experiment.

    Methods: `"nndescent"` (the default: the descent graph, handed back without a
    search), `"exhaustive"` (exact), `"ivf"`, `"cagra"` (the graph, beam
    searched) and `"pipnn"` (a low-memory graph built on the CPU, beam searched
    on the device). Euclidean distances are true L2.

    Args:
        sc: The experiment.
        embd_to_use: The embedding, `"pca"` or a name in `sc.cache.embeddings`.
        cells_to_use: Cell ids to restrict the kNN to; they keep the
            embedding's row order. `None` for all kept cells.
        no_embd_to_use: Number of leading dimensions to use. `None` for all.
        knn_params: The GPU kNN parameters, `k` included. `None` runs
            `"nndescent"` with the defaults.
        seed: Seed for the index build.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.
        backend: `"wgpu"` (any GPU), or `"mlx"` (Apple Silicon, needs a
            source build with the `mlx` feature; see `mlx_available()`).

    Returns:
        The kNN, indices into the rows used; `None` (with a warning) if the
        embedding is absent.

    Raises:
        BixverseError: Without a GPU adapter, or with `backend="mlx"` on a
            build without the MLX twins.
    """
    params = knn_params or KnnGpuDefaults(knn_method="nndescent")
    embd = _embedding(sc, embd_to_use)
    if embd is None:
        warnings.warn(
            "The desired embedding was not found. Returning None.", stacklevel=2
        )
        return None
    if cells_to_use is not None:
        embd = embd[np.isin(sc.cell_ids(filtered=True), list(cells_to_use))]
    return _knn(_first_dims(embd, no_embd_to_use), params, seed, verbose, backend)


@beartype
def find_neighbours(
    sc: ScOrMc,
    *,
    embd_to_use: str = "pca",
    no_embd_to_use: int | None = None,
    modality: CacheModality = "rna",
    knn_params: KnnGpuDefaults | None = None,
    graph_params: KnnGraphDefaults | None = None,
    seed: int = 42,
    verbose: Verbose = True,
    backend: Backend = "wgpu",
) -> None:
    """The GPU kNN and its neighbour graph over an embedding.

    The kNN goes to the modality's cache, stamped as derived from the
    embedding, and its symmetrisation (`knn_sym`) to its `connectivities`,
    stamped as derived from `"knn"`, as `bixverse.graph.find_neighbours`.

    Args:
        sc: The experiment.
        embd_to_use: The embedding, `"pca"` or a name in the cache's
            `embeddings`.
        no_embd_to_use: Number of leading dimensions to use. `None` for all.
        modality: `"rna"`, or `"adt"` / `"atac"` on a `SingleCellsMultiModal`.
        knn_params: The GPU kNN parameters. `None` runs `"nndescent"` with the
            defaults.
        graph_params: How the kNN becomes a graph. `None` uses the defaults.
        seed: Seed for the index build.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.
        backend: `"wgpu"` (any GPU), or `"mlx"` (Apple Silicon, needs a
            source build with the `mlx` feature; see `mlx_available()`).

    Raises:
        ValueError: If the embedding is stale.
        BixverseError: Without a GPU adapter, or with `backend="mlx"` on a
            build without the MLX twins.
    """
    params = knn_params or KnnGpuDefaults(knn_method="nndescent")
    graph = graph_params or KnnGraphDefaults()
    cache = modality_cache(sc, modality)
    embd = _embedding(sc, embd_to_use, modality)
    if embd is None:
        warnings.warn(
            "The desired embedding was not found. Returning class as is.",
            stacklevel=2,
        )
        return
    require_fresh(sc, [embd_to_use], modality)

    if verbose:
        logger.info(
            "Generating GPU kNN data with %s method (%s).", params.knn_method, backend
        )
    knn = _knn(_first_dims(embd, no_embd_to_use), params, seed, verbose, backend)
    cache.knn = knn
    stamp(sc, "knn", parents=(embd_to_use,), modality=modality)

    if verbose:
        logger.info("Generating the %s graph.", graph.knn_sym)
    data, indices, indptr = _bixverse.knn_graph(
        knn.indices,
        knn.distances if graph.knn_sym == "umap" else None,
        to_rust(graph),
        verbose,
    )
    n = knn.indices.shape[0]
    cache.connectivities = CsrMatrix(data, indices, indptr, (n, n))
    stamp(sc, "connectivities", parents=("knn",), modality=modality)


##############
# Clustering #
##############


@beartype
def find_clusters(
    sc: ScOrMc,
    *,
    cluster_algorithm: ClusterAlgorithm = "leiden",
    res: float = 1.0,
    name: str = "leiden_clustering",
    modality: Modality = "rna",
    seed: int = 42,
    beta: float = 0.01,
    n_iterations: int | None = None,
    min_gain: float = 0.0,
    local_moving: LocalMoving | None = None,
    node_order: NodeOrder | None = None,
) -> None:
    """Leiden or Louvain on the neighbour graph, level-0 local moving on the
    GPU.

    Writes what `bixverse.graph.find_clusters` writes. Graphs below 50,000
    nodes, or with a node of very high degree, run fully on the CPU with
    coloured local moving, so the labels can differ from the CPU twin's
    queue-based ones. On one device the result depends on the seed only.

    Args:
        sc: The experiment, with a neighbour graph over the kept cells.
        cluster_algorithm: `"leiden"` or `"louvain"`.
        res: Modularity resolution; higher gives more communities.
        name: The obs column to write.
        modality: The graph: `"rna"`, or `"adt"` / `"atac"` / `"wnn"` on a
            `SingleCellsMultiModal`.
        seed: Seed.
        beta: Randomness of the Leiden refinement. Ignored by Louvain.
        n_iterations: Full iterations; negative iterates until stable.
            `None` is 2.
        min_gain: With a negative `n_iterations`, also stop once an
            iteration gains no more than this.
        local_moving: Local moving on the coarser levels, `"queue"` or
            `"coloured"`. `None` is `"queue"` for Leiden and `"coloured"` for
            Louvain.
        node_order: Visit order of the queue, `"bfs"` or `"shuffle"`.
            `None` is `"bfs"` for Leiden and `"shuffle"` for Louvain.

    Raises:
        ValueError: If the graph is stale or does not cover the kept cells.
        BixverseError: Without a GPU adapter that runs plane operations.

    References:
        Traag, Waltman & van Eck, Sci Rep, 2019.
    """
    _find_clusters(
        sc,
        cluster_algorithm=cluster_algorithm,
        res=res,
        name=name,
        modality=modality,
        seed=seed,
        beta=beta,
        n_iterations=n_iterations,
        min_gain=min_gain,
        local_moving=local_moving,
        node_order=node_order,
        run=_bixverse_gpu.leiden,
    )


@beartype
def fast_cluster(
    sc: ScOrScSubset,
    *,
    embd_to_use: str = "pca",
    no_embd_to_use: int | None = None,
    resolutions: Sequence[float] = (2.0, 1.0, 0.5),
    fc_params: FastClusterGpuParams | None = None,
    n_seeds: int = 1,
    return_kmeans: bool = False,
    seed: int = 42,
    verbose: Verbose = True,
    backend: Backend = "wgpu",
) -> FastClusters:
    """k-means coarsening on the GPU, a centroid graph and Louvain / Leiden
    on it.

    Returns what `bixverse.graph.fast_cluster` returns. Only the k-means (and
    the cell-mediated top-m search) run on the GPU; it is full-batch Lloyd's,
    so there are no mini-batch knobs. MLX runs every iteration and holds the
    data at f32, so it ignores `fixed` and `quantise`.

    Args:
        sc: The experiment.
        embd_to_use: The embedding, `"pca"` or a name in `sc.cache.embeddings`.
        no_embd_to_use: Number of leading dimensions to use. `None` for all.
        resolutions: Modularity resolutions.
        fc_params: The parameters. `None` uses the defaults; a `None`
            `n_centroids` becomes `floor(4 * sqrt(n_cells))`.
        n_seeds: Seeds per resolution; 1 skips the stability statistics.
        return_kmeans: Return the k-means assignments and centroids.
        seed: Seed.
        verbose: `0` (`False`) silent, `1` (`True`) progress, `2` extra detail where the
            method has it.
        backend: `"wgpu"` (any GPU), or `"mlx"` (Apple Silicon, needs a
            source build with the `mlx` feature; see `mlx_available()`).

    Raises:
        ValueError: If the embedding is absent, or on an empty resolution
            list or `n_seeds < 1`.
        BixverseError: Without a GPU adapter, or with `backend="mlx"` on a
            build without the MLX twins.

    References:
        Wei, et al., PLoS Comput Biol, 2022.
    """
    return _fast_cluster(
        sc,
        embd_to_use=embd_to_use,
        no_embd_to_use=no_embd_to_use,
        resolutions=resolutions,
        params=to_rust(fc_params or FastClusterGpuParams()),
        n_seeds=n_seeds,
        return_kmeans=return_kmeans,
        seed=seed,
        verbose=verbose,
        run=pick("fast_cluster", backend),
    )
