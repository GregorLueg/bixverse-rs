"""Parameter bundles for the GPU twins, one frozen dataclass each."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from beartype import BeartypeConf, beartype

from bixverse.params._checks import check_len, check_range
from bixverse_gpu.params import _extras

# `float` fields accept ints.
_CONF = BeartypeConf(is_pep484_tower=True)


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class KnnGpuDefaults:
    """Default parameters for the GPU nearest neighbour backends

    GPU sibling of `KnnDefaults`. The GPU indices take a different knob set: there
    is no Annoy and no HNSW on the device, so what survives is exhaustive, IVF,
    NN-descent (and its CAGRA search) and PiPNN.

    Attributes:
        k: Number of neighbours. `0` hands the choice to Rust, which uses
            `sqrt(n_cells) * 0.5` and then adjusts for the simulated doublets.
        knn_method: The GPU index to use.
        ann_dist: Manhattan is not supported by the GPU kernels.
        n_list: IVF only. Number of clusters. `None` gives `sqrt(n)`.
        n_probe: IVF only. Clusters to probe. `None` gives `sqrt(n_list)`.
        graph_k: CAGRA only. Node degree of the graph after pruning. `None` gives
            30.
        k_build: NN-descent and CAGRA. Working degree of the descent. `None` gives
            `max(k, floor(1.5 * k))`.
        n_tree: NN-descent and CAGRA. Trees seeding the descent.
        delta: NN-descent and CAGRA. Termination criterium for the descent.
        rho: NN-descent and CAGRA. Sampling rate for the descent.
        refine_knn: NN-descent and CAGRA. 2-hop refinement sweeps after the descent.
            Buys graph quality at a linear cost. `None` gives 0.
        pipnn_r: PiPNN only. Maximum out-degree of the graph, built on the CPU.
            `None` gives 32.
        beam_width: CAGRA and PiPNN, CAGRA including NN-descent on a cross-query.
            Beam width when querying.
        max_beam_iters: CAGRA and PiPNN, CAGRA including NN-descent on a
            cross-query. Beam search iterations.
        n_entry_points: CAGRA and PiPNN, CAGRA including NN-descent on a
            cross-query. Entry points when querying.
    """

    k: int = 15
    knn_method: Literal["exhaustive", "ivf", "nndescent", "cagra", "pipnn"] = (
        "exhaustive"
    )
    ann_dist: Literal["euclidean", "cosine"] = "euclidean"
    n_list: int | None = None
    n_probe: int | None = None
    graph_k: int | None = None
    k_build: int | None = None
    n_tree: int | None = None
    delta: float = 0.001
    rho: float | None = None
    refine_knn: int | None = None
    pipnn_r: int | None = None
    beam_width: int | None = None
    max_beam_iters: int | None = None
    n_entry_points: int | None = None

    def __post_init__(self) -> None:
        check_range("k", self.k, 0, None, False, True)
        check_range("n_list", self.n_list, 1, None, False, True)
        check_range("n_probe", self.n_probe, 1, None, False, True)
        check_range("graph_k", self.graph_k, 1, None, False, True)
        check_range("k_build", self.k_build, 1, None, False, True)
        check_range("n_tree", self.n_tree, 1, None, False, True)
        check_range("refine_knn", self.refine_knn, 0, None, False, True)
        check_range("pipnn_r", self.pipnn_r, 1, None, False, True)
        check_range("beam_width", self.beam_width, 1, None, False, True)
        check_range("max_beam_iters", self.max_beam_iters, 1, None, False, True)
        check_range("n_entry_points", self.n_entry_points, 1, None, False, True)
        _extras.run(self)


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class NebulaGpuParams:
    """Wrapper function for parameters for GPU NEBULA

    GPU counterpart to `NebulaParams`. Same knobs and defaults, minus `reml`: the
    device fit does not implement it. Stage two of NEBULA, the per-gene penalised
    fits, runs in `f32` on the device and is finished on the host in `f64`, so the
    estimates sit close to the CPU ones rather than on them.

    Attributes:
        nebula_method: Which variant to run. NEBULA downgrades `"ln"` to `"hl"`
            below 30 cells per subject.
        min_sigma: Lower bound on the subject-level overdispersion.
        min_phi: Lower bound on the cell-level overdispersion.
        max_sigma: Upper bound on the subject-level overdispersion.
        max_phi: Upper bound on the cell-level overdispersion.
        cutoff_cell: Refit both overdispersions when the product of the cells per
            subject and the estimated `phi` falls below this.
        kappa: Threshold on NEBULA's `kappa_obs` above which the subject-level
            overdispersion from stage one is trusted as is.
        cpc: Drop a gene whose mean count per cell is at most this.
        mincp: Drop a gene expressed in fewer than this many cells.
        min_subjects: Drop a gene that fewer than this many subjects express, a
            subject expressing it when its own mean count per cell is above `cpc`.
            `cpc` and `mincp` pool every cell, so one subject can carry a gene
            through on its own. `0` switches the check off, as in the `nebula`
            package.
        eps: Absolute stopping tolerance for the optimiser.
        gene_batch_size: Genes read and fitted per batch. Bounds how much of the
            store is resident at once and changes nothing about the answer, since
            NEBULA is gene-independent.
        shrink_dispersion: Shrink the cell-level overdispersions towards an
            empirical Bayes prior once the sweep is done.
    """

    nebula_method: Literal["ln", "hl"] = "ln"
    min_sigma: float = 0.0001
    min_phi: float = 0.0001
    max_sigma: float = 10.0
    max_phi: float = 1000.0
    cutoff_cell: float = 20.0
    kappa: float = 800.0
    cpc: float = 0.005
    mincp: int = 5
    min_subjects: int = 0
    eps: float = 1e-06
    gene_batch_size: int = 1000
    shrink_dispersion: bool = True

    def __post_init__(self) -> None:
        check_range("min_sigma", self.min_sigma, 0, None, True, True)
        check_range("min_phi", self.min_phi, 0, None, True, True)
        check_range("max_sigma", self.max_sigma, 0, None, True, True)
        check_range("max_phi", self.max_phi, 0, None, True, True)
        check_range("cutoff_cell", self.cutoff_cell, 0, None, False, True)
        check_range("kappa", self.kappa, 0, None, False, True)
        check_range("cpc", self.cpc, 0, None, False, True)
        check_range("mincp", self.mincp, 0, None, False, True)
        check_range("min_subjects", self.min_subjects, 0, None, False, True)
        check_range("eps", self.eps, 0, None, True, True)
        check_range("gene_batch_size", self.gene_batch_size, 1, None, False, True)
        _extras.run(self)


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class BbknnGpuParams:
    """Wrapper function for the GPU BBKNN parameters

    GPU counterpart to `BbknnParams`. Same BBKNN knobs, but the kNN block is the GPU
    one, see `KnnGpuDefaults`.

    Attributes:
        neighbours_within_batch: Number of neighbours to consider per batch.
        set_op_mix_ratio: Mixing ratio between union (1.0) and intersection (0.0).
        local_connectivity: UMAP connectivity computation parameter, how many
            nearest neighbours of each cell are assumed to be fully connected.
        trim: Trim the neighbours of each cell to these many top connectivities. May
            help with population independence and improve the tidiness of
            clustering. If `None`, it defaults to `10 * neighbours_within_batch *
            n_batches`, as in the reference implementation.
        knn_method: The GPU index to use.
        ann_dist: Manhattan is not supported by the GPU kernels.
        n_list: IVF only. Number of clusters. `None` gives `sqrt(n)`.
        n_probe: IVF only. Clusters to probe. `None` gives `sqrt(n_list)`.
        graph_k: CAGRA only. Node degree of the graph after pruning. `None` gives
            30.
        k_build: NN-descent and CAGRA. Working degree of the descent. `None` gives
            `max(k, floor(1.5 * k))`.
        n_tree: NN-descent and CAGRA. Trees seeding the descent.
        delta: NN-descent and CAGRA. Termination criterium for the descent.
        rho: NN-descent and CAGRA. Sampling rate for the descent.
        refine_knn: NN-descent and CAGRA. 2-hop refinement sweeps after the descent.
            Buys graph quality at a linear cost. `None` gives 0.
        pipnn_r: PiPNN only. Maximum out-degree of the graph, built on the CPU.
            `None` gives 32.
        beam_width: CAGRA and PiPNN, CAGRA including NN-descent on a cross-query.
            Beam width when querying.
        max_beam_iters: CAGRA and PiPNN, CAGRA including NN-descent on a
            cross-query. Beam search iterations.
        n_entry_points: CAGRA and PiPNN, CAGRA including NN-descent on a
            cross-query. Entry points when querying.
    """

    neighbours_within_batch: int = 3
    set_op_mix_ratio: float = 1.0
    local_connectivity: float = 1.0
    trim: int | None = None
    knn_method: Literal["exhaustive", "ivf", "nndescent", "cagra", "pipnn"] = (
        "exhaustive"
    )
    ann_dist: Literal["euclidean", "cosine"] = "euclidean"
    n_list: int | None = None
    n_probe: int | None = None
    graph_k: int | None = None
    k_build: int | None = None
    n_tree: int | None = None
    delta: float = 0.001
    rho: float | None = None
    refine_knn: int | None = None
    pipnn_r: int | None = None
    beam_width: int | None = None
    max_beam_iters: int | None = None
    n_entry_points: int | None = None

    def __post_init__(self) -> None:
        check_range(
            "neighbours_within_batch",
            self.neighbours_within_batch,
            1,
            None,
            False,
            True,
        )
        check_range("set_op_mix_ratio", self.set_op_mix_ratio, 0, 1, False, False)
        check_range("trim", self.trim, 1, None, False, True)
        check_range("n_list", self.n_list, 1, None, False, True)
        check_range("n_probe", self.n_probe, 1, None, False, True)
        check_range("graph_k", self.graph_k, 1, None, False, True)
        check_range("k_build", self.k_build, 1, None, False, True)
        check_range("n_tree", self.n_tree, 1, None, False, True)
        check_range("refine_knn", self.refine_knn, 0, None, False, True)
        check_range("pipnn_r", self.pipnn_r, 1, None, False, True)
        check_range("beam_width", self.beam_width, 1, None, False, True)
        check_range("max_beam_iters", self.max_beam_iters, 1, None, False, True)
        check_range("n_entry_points", self.n_entry_points, 1, None, False, True)
        _extras.run(self)


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class FastClusterGpuParams:
    """Default parameters for GPU fast clustering

    GPU counterpart to `FastClusterParams`. Fast clustering coarsens the cells with
    k-means, builds a graph over the centroids and runs Louvain or Leiden on it. The
    community of each centroid is handed back to its cells. Only the k-means (and
    the cell-mediated top-m search) run on the GPU. The mini-batch k-means knobs are
    gone: the GPU runs e-means or full-batch Lloyd's.

    Attributes:
        n_centroids: Number of k-means centroids. If `None`, defaults to `floor(4 *
            sqrt(n_cells))`.
        k_means_algorithm: `"emeans"` or `"lloyd"`.
        e_means_epochs: e-means only. Passes over the data; `None` for the
            default.
        k_means_iter: Lloyd's only. Maximum number of k-means iterations.
        k_means_init: Lloyd's only. Initialisation method. One of `"random"`,
            `"parallel"` or `"plusplus"`. If `None`, picked on the Rust side based
            on the number of centroids.
        fixed: Shall k-means run for a fixed number of iterations, without checking
            for convergence. wgpu only; MLX always runs every iteration.
        quantise: Shall the data buffer be held at fp16 on the GPU. Halves the
            buffer and helps when the assignment kernels are memory bound. wgpu
            only.
        dist: Distance for the k-means and the centroid graph.
        cell_mediated: Shall the cell-mediated centroid graph from Secuer be built
            instead of the kNN graph on the centroids. Centroids are then linked by
            the cells that sit near both, so two centroids that are close in space
            but have no cells between them stay apart. If `True`, `centroid_k` and
            `centroid_graph` are ignored.
        n_anchors: Number of nearest centroids each cell links to in the cell-
            mediated graph. Only used if `cell_mediated = True`.
        centroid_k: Neighbours per centroid in the exact centroid kNN. Only used if
            `cell_mediated = False`.
        knn_sym: How to symmetrise the kNN into a graph. Clustering resolutions do
            not carry over between the methods: the `"umap"` and `"knn"` graphs only
            hold kNN pairs, the sNN graph also links cells that share neighbours and
            prunes weak edges. The same resolution can give more or fewer
            communities depending on the data, so retune it when switching.
        snn_similarity: `"snn"` only. `"jaccard"` weighs an edge by the Jaccard
            index of the two (self-inclusive) neighbour sets. `"rank"` takes the
            shared neighbour with the lowest combined rank, so closer shared
            neighbours give heavier edges. Both are scaled to `[0, 1]`.
        pruning: `"snn"` only. Edges below this weight are dropped. For the Jaccard
            weight a threshold `p` keeps pairs that share at least a fraction `2p /
            (1 + p)` of their (self-inclusive) neighbourhoods, rounded up to whole
            cells, so the same value means the same thing at any `k`. The default
            asks for about 12%, i.e. 2 of 16 shared cells at `k = 15`, in line with
            Seurat's `1/15`. Avoid a threshold that equals one of the discrete
            weights exactly, or float rounding decides whether the edge survives.
        rescue: `"snn"` only. Reconnect the small components that pruning cuts off
            via their strongest sNN edge, so they do not turn up as tiny clusters.
        local_connectivity: `"umap"` only. Number of nearest neighbours assumed to
            be fully connected, as in umap-learn.
        mix_ratio: `"umap"` only. `1` is the fuzzy union of the directed kNN
            memberships, `0` the fuzzy intersection (umap-learn's
            `set_op_mix_ratio`).
        binary: `"knn"` only. If `True`, every edge weighs 1. Otherwise mutual
            neighbours weigh 2 and one-sided ones 1.
        algorithm: Community detection on the centroid graph.
        n_iterations: Number of iterations of the community detection. A negative
            value iterates until stable. If `None`, the bixverse default for the
            chosen `algorithm`.
        beta: Leiden only. Randomness of the refinement step.
        min_gain: With a negative `n_iterations`, also stop once an iteration gains
            no more than this in modularity.
        local_moving: `"queue"` is Traag's sequential queue. `"coloured"` moves the
            nodes of one colour class in parallel, which only kicks in on larger
            levels of the graph. `None` is `"queue"` for Leiden and `"coloured"`
            for Louvain.
        node_order: Visit order of the queue, `"bfs"` (sweep in BFS order from a
            random start) or `"shuffle"` (as igraph). `None` is `"bfs"` for Leiden
            and `"shuffle"` for Louvain.
        multi_level: Shall the communities be aggregated and refined in levels.
        max_evals: Cap on the node evaluations per local moving phase, in units of
            the number of nodes.
    """

    n_centroids: int | None = None
    k_means_algorithm: Literal["emeans", "lloyd"] = "emeans"
    e_means_epochs: float | None = None
    k_means_iter: int = 50
    k_means_init: str | None = None
    fixed: bool = True
    quantise: bool = False
    dist: Literal["euclidean", "cosine"] = "euclidean"
    cell_mediated: bool = False
    n_anchors: int = 5
    centroid_k: int = 15
    knn_sym: Literal["snn", "umap", "knn"] = "snn"
    snn_similarity: Literal["jaccard", "rank"] = "jaccard"
    pruning: float = 0.0625
    rescue: bool = True
    local_connectivity: float = 1.0
    mix_ratio: float = 1.0
    binary: bool = False
    algorithm: Literal["louvain", "leiden"] = "louvain"
    n_iterations: int | None = None
    beta: float = 0.01
    min_gain: float = 0.0
    local_moving: Literal["queue", "coloured"] | None = None
    node_order: Literal["bfs", "shuffle"] | None = None
    multi_level: bool = True
    max_evals: int = 10

    def __post_init__(self) -> None:
        check_range("n_centroids", self.n_centroids, 2, None, False, True)
        check_range("e_means_epochs", self.e_means_epochs, 0, None, True, True)
        check_range("k_means_iter", self.k_means_iter, 1, None, False, True)
        check_range("n_anchors", self.n_anchors, 1, None, False, True)
        check_range("centroid_k", self.centroid_k, 1, None, False, True)
        check_range("pruning", self.pruning, 0, 1, False, False)
        check_range("local_connectivity", self.local_connectivity, 0, None, False, True)
        check_range("mix_ratio", self.mix_ratio, 0, 1, False, False)
        check_range("beta", self.beta, 0, None, True, True)
        check_range("min_gain", self.min_gain, 0, None, False, True)
        check_range("max_evals", self.max_evals, 1, None, False, True)
        _extras.run(self)


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class FastmnnGpuParams:
    """Wrapper function for the GPU fastMNN parameters

    GPU counterpart to `FastmnnParams`. Same fastMNN knobs minus the PCA ones, since
    the GPU path corrects the PCA already stored in the object. The kNN block is the
    GPU one, see `KnnGpuDefaults`, with `k` and `ann_dist` defaulting to the CPU
    values.

    Attributes:
        ndist: Number of median distances for the tricube kernel bandwidth.
        cos_norm: Apply cosine normalisation before computing distances.
        k: Number of neighbours. `0` hands the choice to Rust, which uses
            `sqrt(n_cells) * 0.5` and then adjusts for the simulated doublets.
        knn_method: The GPU index to use.
        ann_dist: Manhattan is not supported by the GPU kernels.
        n_list: IVF only. Number of clusters. `None` gives `sqrt(n)`.
        n_probe: IVF only. Clusters to probe. `None` gives `sqrt(n_list)`.
        graph_k: CAGRA only. Node degree of the graph after pruning. `None` gives
            30.
        k_build: NN-descent and CAGRA. Working degree of the descent. `None` gives
            `max(k, floor(1.5 * k))`.
        n_tree: NN-descent and CAGRA. Trees seeding the descent.
        delta: NN-descent and CAGRA. Termination criterium for the descent.
        rho: NN-descent and CAGRA. Sampling rate for the descent.
        refine_knn: NN-descent and CAGRA. 2-hop refinement sweeps after the descent.
            Buys graph quality at a linear cost. `None` gives 0.
        pipnn_r: PiPNN only. Maximum out-degree of the graph, built on the CPU.
            `None` gives 32.
        beam_width: CAGRA and PiPNN, CAGRA including NN-descent on a cross-query.
            Beam width when querying.
        max_beam_iters: CAGRA and PiPNN, CAGRA including NN-descent on a
            cross-query. Beam search iterations.
        n_entry_points: CAGRA and PiPNN, CAGRA including NN-descent on a
            cross-query. Entry points when querying.
    """

    ndist: float = 3.0
    cos_norm: bool = True
    k: int = 20
    knn_method: Literal["exhaustive", "ivf", "nndescent", "cagra", "pipnn"] = (
        "exhaustive"
    )
    ann_dist: Literal["euclidean", "cosine"] = "cosine"
    n_list: int | None = None
    n_probe: int | None = None
    graph_k: int | None = None
    k_build: int | None = None
    n_tree: int | None = None
    delta: float = 0.001
    rho: float | None = None
    refine_knn: int | None = None
    pipnn_r: int | None = None
    beam_width: int | None = None
    max_beam_iters: int | None = None
    n_entry_points: int | None = None

    def __post_init__(self) -> None:
        check_range("ndist", self.ndist, 0, None, True, True)
        check_range("k", self.k, 0, None, False, True)
        check_range("n_list", self.n_list, 1, None, False, True)
        check_range("n_probe", self.n_probe, 1, None, False, True)
        check_range("graph_k", self.graph_k, 1, None, False, True)
        check_range("k_build", self.k_build, 1, None, False, True)
        check_range("n_tree", self.n_tree, 1, None, False, True)
        check_range("refine_knn", self.refine_knn, 0, None, False, True)
        check_range("pipnn_r", self.pipnn_r, 1, None, False, True)
        check_range("beam_width", self.beam_width, 1, None, False, True)
        check_range("max_beam_iters", self.max_beam_iters, 1, None, False, True)
        check_range("n_entry_points", self.n_entry_points, 1, None, False, True)
        _extras.run(self)


@beartype(conf=_CONF)
@dataclass(frozen=True, kw_only=True, slots=True)
class HarmonyV2GpuParams:
    """Default parameters for Harmony v2 GPU batch correction

    Attributes:
        k: Number of clusters for k-means clustering. If not provided, it will be
            automatically determined as `min(round(N / 30), 100)`.
        sigma: Per-cluster diversity weights. Either a single value (broadcast to
            all clusters) or a vector of length k.
        theta: Per-variable diversity penalty. Must be a single value; only one
            batch covariate is supported on the GPU path.
        lambda_: Ridge regression penalty for the linear model. Typically a single
            value. Ignored when `use_dynamic_lambda = True`.
        max_iter_kmeans: Maximum number of k-means Jacobi sweeps per Harmony round.
        max_iter_harmony: Maximum number of Harmony outer iterations.
        epsilon_kmeans: Convergence threshold for k-means clustering.
        epsilon_harmony: Convergence threshold for Harmony.
        window_size: Number of previous iterations to consider when checking
            convergence.
        alpha: Scaling factor for dynamic lambda estimation. Must be in (0, 1). Only
            relevant when `use_dynamic_lambda = True`.
        tau: Scaling factor for theta based on batch size. A value of 0 disables
            batch-size scaling of theta.
        batch_proportion_cutoff: Cutoff for pruning batches with small proportions
            during ridge regression.
        use_dynamic_lambda: If `True`, lambda is estimated dynamically per cluster
            instead of using the fixed `lambda` value.
        k_means_algorithm: `"emeans"` or `"lloyd"`, for the initial centroids.
        e_means_epochs: e-means only. Passes over the data; `None` for the
            default.
        k_means_iter: Lloyd's only. Maximum number of k-means iterations for the
            initial centroid computation.
        k_means_init: Lloyd's only. Initialisation strategy for k-means.
        fixed: Lloyd's only. If `True`, run all `k_means_iter` iterations without a
            convergence check, as harmony2's initial k-means does.
        quantise: If `True`, quantises intermediate values to f16 during k-means.
    """

    k: int | None = None
    sigma: tuple[float, ...] = (0.1,)
    theta: tuple[float, ...] = (2.0,)
    lambda_: tuple[float, ...] = (1.0,)
    max_iter_kmeans: int = 4
    max_iter_harmony: int = 10
    epsilon_kmeans: float = 0.001
    epsilon_harmony: float = 0.01
    window_size: int = 3
    alpha: float = 0.2
    tau: float = 0.0
    batch_proportion_cutoff: float = 1e-05
    use_dynamic_lambda: bool = True
    k_means_algorithm: Literal["emeans", "lloyd"] = "emeans"
    e_means_epochs: float | None = None
    k_means_iter: int = 10
    k_means_init: str | None = None
    fixed: bool = True
    quantise: bool = False

    def __post_init__(self) -> None:
        check_range("k", self.k, 1, None, False, True)
        check_len("sigma", self.sigma)
        check_range("sigma", self.sigma, 0, None, False, True)
        check_len("theta", self.theta)
        check_range("theta", self.theta, 0, None, False, True)
        check_len("lambda_", self.lambda_)
        check_range("lambda_", self.lambda_, 0, None, False, True)
        check_range("max_iter_kmeans", self.max_iter_kmeans, 1, None, False, True)
        check_range("max_iter_harmony", self.max_iter_harmony, 1, None, False, True)
        check_range("epsilon_kmeans", self.epsilon_kmeans, 0, None, True, True)
        check_range("epsilon_harmony", self.epsilon_harmony, 0, None, True, True)
        check_range("window_size", self.window_size, 1, None, False, True)
        check_range("alpha", self.alpha, 0, 1, True, True)
        check_range("tau", self.tau, 0, None, False, True)
        check_range(
            "batch_proportion_cutoff", self.batch_proportion_cutoff, 0, None, True, True
        )
        check_range("e_means_epochs", self.e_means_epochs, 0, None, True, True)
        check_range("k_means_iter", self.k_means_iter, 1, None, False, True)
        _extras.run(self)


#: Python attribute to Rust key, where the key is a Python keyword.
RUST_NAMES: dict[str, dict[str, str]] = {"HarmonyV2GpuParams": {"lambda_": "lambda"}}

__all__ = [
    "BbknnGpuParams",
    "FastClusterGpuParams",
    "FastmnnGpuParams",
    "HarmonyV2GpuParams",
    "KnnGpuDefaults",
    "NebulaGpuParams",
]
