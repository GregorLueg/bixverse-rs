# News

## 0.14.0

scSLIDE sample trajectories, the PiPNN kNN index and copy number inference
over the store (cnv-sc-rs 0.2.0). ann-search-rs 0.14.0, manifolds-rs 0.11.0
and bonsai-rs 0.5.0. Results can differ at the same seed for NN-Descent
cross-queries (BBKNN, Symphony, fastMNN, Seurat anchors), `"cagra"` on wgpu
and MLX, and the Bonsai start tree above 4,096 cells. Everything else is
unchanged, including the `"nndescent"` self-kNN.

### Breaking

- `ScErrors` gains `ManifoldsRsError` (feature `multi-modal`) and
  `CnvRsError` (feature `cnv`).
- `CompressedSparseData2::indptr`, `CsrBatch::indptr` and the GPU sparse
  constructors are `u64`, so matrices past `u32::MAX` values no longer
  overflow. Old serialised blobs still decode. Needs edge-rs 0.5.0.
- GPU paths error with `IndptrExceedsU32` (new on `SparseErrors` and
  `CoreErrors`) past `u32::MAX` values; MLX refuses past `i32::MAX`.
- `CompressedSparseData2::validate` refuses an `indptr` that does not start
  at 0.
- `KnnParams::ef_budget` is now `epsilon: Option<f32>`, the NN-Descent query's
  search bound relaxation (R list key `epsilon`).
- `KnnParams` gains `pipnn_r` and `pipnn_ef_search`, `KnnParamsGpu` gains
  `pipnn_r`, and `KnnSearch` / `KnnSearchGpu` gain a PiPNN variant.
- `CellChunkIndex` is now `StoreChunkIndex`, since it indexes gene stores too.
- `generate_knn_nndescent` is gone. `generate_knn_nndescent_graph` covers the
  self-kNN; for the index plus self-query call `ann-search-rs`'s
  `build_nndescent_index` and `query_nndescent_self` directly.

### Features

- `core::math::pls`: kernel PLS regression (`kernel_pls`, `PlsFit`).
- `sc_processing::sketch`: Seurat's leverage score sketch (`leverage_scores`,
  `LeverageParams`).
- `multi_modal::wnn::compute_wnn_query`: WNN of query cells against a
  reference at fixed modality weights.
- `sc_analysis::scslide` (feature `multi-modal`): `run_scslide`,
  `landmark_counts` and `sample_diffusion_map`, with optional cross-fitted PLS
  over donor folds.
- `"pipnn"` kNN method on the CPU, wgpu and MLX, self-kNN and cross-query
  (`pipnn_r`, `pipnn_ef_search`).
- `sc_analysis::cnv` (feature `cnv`): numbat's expression-only copy number
  inference through cnv-sc-rs, streamed off the cell-major file.
- `store::chunk_index`: `StoreChunkIndex` also decodes v5 gene stores
  (`decode_genes()`, `decode_gene_chunks()`).

## 0.13.0

SEACells reports its errors instead of panicking. Results are unchanged at the
same seed unless the initialisation used to come back short of `n_sea_cells`.

### Breaking

- `SeacellsFitResult` is a struct (`assignments`, `groups`, `archetypes`,
  `rss`, `converged`) instead of a tuple; `SeaCellsRes` gains `converged`.
- `SEACells::construct_kernel_mat()` returns a `Result` and rejects malformed
  kNN graphs, zero or non-finite bandwidths and `n_sea_cells` outside
  `1..=n_cells`.

### Features

- `store::chunk_index`: `CellChunkIndex` and `v5_tail_start()` decode the
  cells of a v5 store whose chunk bytes are fetched by range, e.g. from object
  storage.
- `SEACells::has_converged()` and `SEACells::fit_result()`.

### Fixes

- SEACells greedy initialisation no longer panics when `n_sea_cells` is close
  to the number of cells; it stops once the kernel is exhausted and the rest
  is padded with random cells.
- A non-finite SEACells RSS is an error.

## 0.12.0

One in-memory reader for CSR and CSC input. Results are unchanged at the same
seed.

### Breaking

- `store::in_memory`: `InMemoryCounts` borrows CSR or CSC buffers (any value
  and index type) with a stored or derived norm layer (`NormLayer`), and
  `.cells()` / `.genes()` hand out `InMemorySparseReader` views. It replaces
  `InMemorySparseReader::new()` and `new_cell_major()`; build from a
  `CompressedSparseData2` with `InMemoryCounts::from_sparse()`.
- `read_cell_subset_csc()` is `read_cell_subset()` and returns CSR;
  `CellSubset::reader()` and `cell_reader()` are replaced by `counts()`.
- `SingleCellReading` gains `read_cell_raw()`, defaulting to `read_cell()`.

### Fixes

- `CsrCellChunk::filter_cells_by()` no longer panics on raw-only chunks.
- scDblFinder reads raw counts only where it needs no norm layer.

## 0.11.0

Major release that enables a v5 format for other modalities in the single cell
space and a first wave of methods for single cell ATACseq.

### Features

- New crate `bixverse-atac` (facade feature `atac`): fragment files and 10x
  multiome peaks into peak or tile stores, GTF annotation, fragment QC,
  AMULET multiplets, a port of MACS3 `callpeak`, gene activity, TF-IDF, top
  features, LSI, LSI projection and rLSI integration; per-group TSS profiles
  and fragment length histograms, fragments per barcode, fragment file
  merging, closest-gene annotation, region overlap masks and peak to gene
  links. Every fragment pass errors when no requested barcode is in the file
  or the fragments share no chromosome name with the features.
- New crate `bixverse-sc-export` (facade features `export`, `export-zarr`):
  a store to h5ad or AnnData Zarr through `scx-core`.
- Features `zarr` and `zarr-blosc`: the h5ad ingest paths, scans and obs /
  var frames also read anndata Zarr stores, v2 and v3.
- Store format v5: raw layers (`write_cell_layers()`,
  `ParallelSparseReader::with_layer()`), feature and norm kinds
  (`FeatureKind::Peak`, `Tile`, `GeneActivity`), a TF-IDF norm, a cell-ID hash
  and a genome interval index (with genome build). `incompat`, `ro_compat`
  and `compat` header bits and preserved unknown sections let the format grow
  without a v6. Header and chunk checksums (`verify_store()`), provenance,
  caller metadata (`set_store_metadata()`), a header-only `peek_store_info()`
  and a cell / gene file check (`check_store_pair_paths()`).
- Logistic regression test for markers and differential accessibility, a
  port of Seurat's `LRDETest`, in `sc_analysis::dge_lr`.
- Seurat label transfer (`find_transfer_anchors()`, `transfer_labels()`) in
  `sc_annotation::seurat_transfer`, for RNA or gene activity queries.
- `node_order` (`"bfs"` or `"shuffle"`) on `LeidenParams`;
  `LeidenParams::for_algorithm()` and `louvain()` give the per-algorithm
  defaults.
- `KMeansSpec` takes `k_means_algorithm` (`"emeans"` or `"lloyd"`) and
  `e_means_epochs`; `parse_kmeans_algorithm()` parses the first.
- `run_scrublet_on_store()`, `run_boost_on_store()`,
  `run_scdblfinder_on_store()` and `run_scrublet_gpu_on_store()` take the
  store paths and read a small cell selection from the cell-based store
  instead of sweeping the gene-based one (#134). Same results at the same seed.

### Breaking

- `bixverse-sc-data` is split into `store`, `h5` and `mtx` modules; the
  facade's `single_cell::sc_data` paths follow. Old to new:
  - `data_io` -> `store::{chunk, quality, reader, writer}`, `v4_io` ->
    `store::{v4, convert}`, `gene_file_io`, `in_memory_io`, `bin_merge_io`,
    `archive_io` -> `store::{gene_file, in_memory, merge, archive}`
  - `h5ad_io`, `h5ad_frame_io`, `h5ad_multifile_io`, `h5_scan`,
    `h5_chunked`, `h5_filters` -> `h5::{h5ad, h5ad_frame, h5ad_multifile,
    scan, chunked, filters}`; `h5_10x_io`, `h5_10x_adt_io`,
    `h5_10x_multifile_io` -> `h5::{tenx, tenx_adt, tenx_multifile}`
  - `mtx_io` -> `mtx`, `mtx_multifile_io` -> `mtx::multifile`, `obs_var_io`
    -> `obs_var`, `r_obj_io` -> `r_obj`, `sc_synthetic_data` -> `synthetic`
  - `CELL_BATCH_SIZE` and the `SC_FILE_VERSION*` constants -> `store`
- Writers emit store format v5, which 0.10.x cannot read. v4 stores still
  open; v3 stores no longer do (`V3NeedsConversion`).
  `store::convert::upgrade_store_to_v5` converts either in place,
  `convert_*_to_v5` elsewhere. The v4 converters are gone.
- `ann-search-rs` 0.13.1. Fast clustering picks its k-means through
  `km_type` alone (`"emeans"`, `"standard"`, `"minibatch"`) and refuses
  `k_means_algorithm`.
- `HarmonyKMeansSpec` is replaced by `bixverse_core`'s `KMeansSpec`, shared by
  the Harmony, fast clustering and GPU k-means specs.
  `LeidenParamsSpec::local_moving` is optional and joined by `node_order`.
- `ScDataErrors::UnsupportH5ADFormat` is now `UnsupportedH5adFormat`.
- `stream_h5_counts()` and `write_h5_csc_to_csr_streaming()` take a
  `max_nnz_in_memory` budget (see Fixes).
- GPU kNN method names no longer take an `_mlx` suffix.
- `ChunkFormat::encode_cell_counts()` returns a `Result`. `tss_positions()`
  and `gene_activity_regions()` return a `Result` and error when the biotype
  filter keeps no gene. `FeatureKind::from_u8()` no longer fails.
- `SingleCellReading::target_size()` is `None` on a store whose norm is not
  log-CPM; the TF-IDF scale has its own header field
  (`ParallelSparseReader::tf_idf_scale()`).
- `merge_sc_bin_files()` refuses inputs that differ in feature kind or carry
  more than one raw layer, and passes the norm through for log-CPM inputs
  only.

### Changed results

- e-means is the k-means default everywhere: `KMeansParamsWrappers::default()`,
  fast clustering (`km_type = "emeans"`, also inside Boost and scDblFinder,
  which used mini-batch), Harmony v1 and v2 on every backend, SCENIC, DSB and
  NMF consensus. Results differ at the same seed;
  `km_type = "standard"` or `k_means_algorithm = "lloyd"` gives Lloyd's back.
- Leiden runs 2 iterations by default (was 5), as igraph. Louvain defaults to
  coloured local moving in shuffled order. Results differ at the same seed.
- Harmony v1 and v2 draw their random block order once per run, and MLX
  Harmony runs its initial k-means on MLX. Results differ at the same seed.
- GPU Harmony v2 under Lloyd's runs a fixed iteration count, as harmony2.
- Seurat rPCA and CCA search within-batch neighbours at `k + 1` and cap each
  cell at `k_weight` anchor pairs, as Seurat does. Results differ at the same
  seed.
- The normalised layer is recomputed in `f32`, also for v4 stores, which read it
  at f16 before, through `libm` in f64 so every OS derives the same bits.
  Values differ slightly.
- `edge-rs` was updated to `0.4.0`. Results move slightly at the same seed.

### Fixes

- Corrupt chunk lengths and legacy chunk offsets error instead of panicking;
  the gene file build refuses cells with unsorted indices instead of
  scattering them wrongly.

### Removed

- `kmeans_iters` on `DsbParams` and on the NMF `ConsensusParams` and
  `ConsensusParamsSpec`.
- `CscGeneChunk::avg_exp` and `to_sparse_axis()`,
  `scan_h5_csc_library_sizes()`, `RAW_SLOT_N_SAMPLE`, `RAW_SLOT_THRESHOLD`,
  `rank_csr_chunk_vec()`, `pca_on_sc_stats()`, `pca_on_sc_residuals_stats()`
  and `ScDblFinderDiagnostics`.
- No longer public: `to_compressed_bytes()`, `H5ChunkedReader::is_direct()`
  and the dense h5ad row helpers in `h5::h5ad_multifile`.
- `bixverse-r`: `kmeans_params_from_r_list_with_iters()`, `r_local_moving()`
  and `r_leiden_iterations()`. The R conversions fill `KMeansSpec` and
  `LeidenParamsSpec` (`kmeans_spec_from_r_map()`).

### Dependencies

- `ann-search-rs` 0.13.1, `bonsai-rs` 0.3.3; new `zarrs` 0.23 (optional) and
  `scx-core` 0.6.2.

## 0.10.3

### Fix

- Take forward the fix from `edge-rs` for the LN stage.

## 0.10.2

### Features

- New `h5ad_frame_io` module (feature `h5`): decodes h5ad dataframes into
  memory (`read_h5ad_frame`), reads single datasets or encoded columns
  (`read_h5_column`), attributes (`read_h5_attrs`), 2-D numeric datasets
  (`read_h5_matrix`) and group listings (`list_h5_group`), and writes minimal
  h5ad files with CSR, CSC or dense `X` (`write_h5ad_plain`). This lets the R
  package drop rhdf5 entirely.
- `obs_var_io` now builds on the shared decoder; its Parquet output is
  unchanged.

## 0.10.1

### Fixes

- BBKNN `trim = None` now defaults to `10 * neighbours_within_batch * n_batches`,
  as the reference does (was `10 * neighbours_within_batch`). It resolves in
  `bbknn_graph_from_knn`; `BbknnParams`, `BbknnParamsGpu` and their R list
  conversions keep `None`. Connectivities on the default trim change, more so with
  many batches.
- `bbknn_nearest_neighbours(distances, k)` is now
  `bbknn_balanced_neighbours(distances, batch_labels, k)`: it keeps the nearest
  `ceil(k / n_batches)` per batch and fills short batches from the others, so the
  stored kNN no longer drops cross-batch neighbours first. The stored kNN changes;
  the connectivities do not.

## 0.10.0

### Breaking

- `ann-search-rs` 0.12. Its `Verbosity` is now the one verbosity enum: the
  preludes re-export `ann_search_rs::Verbosity` and `parse_verbosity_level`
  maps to `parse_annsearch_verbosity`. `bixverse_sparse::verbosity` is gone.
  `verbosity_from_flag()` maps a `verbose: bool` onto it.
- `extract_knn` is gone from `KnnParams` and `KnnParamsGpu`, and
  `generate_knn_nndescent()` lost the argument. `knn_method = "nndescent"` is
  graph-only on every backend now (see Features), and the beam search on the GPU
  and MLX is opt-in through `"cagra"`. `warn_unsupported_extract()` is gone with it.
- `bbknn_first_neighbours()` is now `bbknn_nearest_neighbours()`: each
  batch-balanced row is sorted by distance (ties by index) before taking k, so
  the stored kNN holds the k nearest rather than the k lowest-index entries. The
  connectivity graph is unchanged; kBET and LISI computed after BBKNN change.
- Every single cell PCA solver on the counts now fixes its signs with `flip_signs`
  (largest-magnitude loading positive): Lanczos, randomised and covariance on the CPU,
  sparse and dense, exact on the CPU, and Lanczos and randomised in `bixverse-gpu` and
  `bixverse-mlx`. Stored PCA factors can change sign against 0.9.4. The rule is the same
  everywhere, but an approximate solver can still pick the other sign from an exact one
  where a component is weakly resolved, because its largest entry differs.
  `randomised_svd()` itself is unchanged for its other callers (ICA, NMF, rPCA).
- Symphony: `knn_majority_vote()` gives ties to the lowest label, as documented
  (was the highest). `build_symphony_reference()`, `symphony_map_query()` and
  `symphony_map_query_parts()` return errors on mismatched batch or gene map
  lengths instead of panicking.
- Plot extractors z-score by the sample SD on the store path too
  (`extract_norm_counts()`, `extract_norm_counts_multi()`), as the in-memory paths
  do. Scaled values shift by `sqrt(n/(n-1)) - 1`. Fewer than two values stay
  unscaled.
- `bixverse-r`: scDblFinder reads `gbm_n_trees` for the GBM rounds, not the Annoy
  `n_trees`, so the effective default goes from 50 rounds to the spec's 200.
  `parse_sigma_method()` accepts `snn_farthest` / `sigma_idx` and an unknown value
  errors; `sigma_idx` used to fall back silently to the SNN bandwidth, so WNN
  weights change for anyone who set it. DIALOGUE reads an integer `seed`; every run
  used 1234 before, so any non-default seed changes results.
- `parse_leiden_iterations()`, `parse_community_algorithm()`, `parse_magic_layer()`,
  the Bonsai parsers and the MetaCells2 similarity parsers moved out of `bixverse-r`
  into the crates that own the params.

### Features

- `"nndescent"` on the CPU, the GPU and MLX is the NN-Descent kNN graph built
  graph-only through `build_knn_graph_nndescent()` /
  `build_knn_graph_nndescent_gpu()`, with no index kept and no search run.
  The GPU one goes through the clustered build, so datasets past the
  per-binding limit work. Self-kNN only; the cross-queries (BBKNN, Symphony,
  fastMNN, `batch_knn_search()`) run it as NN-Descent / CAGRA.
  `generate_knn_nndescent_graph()` and `knn_graph_to_rows()` are the CPU
  entry points.
- `"cagra"` kNN method on the GPU and MLX, the graph with a beam search over it.
- MLX kNN dispatch: `dispatch_knn_mlx()`, `knn_with_dist_mlx()`, `knn_query_mlx()`.
- `SingleCellReading::read_genes_sparse_csr()`: genes from a gene-major store
  straight into CSR, without holding the CSC next to its transpose. Default
  method, so every reader has it.
- Logic lifted out of the R shell so every front end calls the same function:
  `hvg_on_store()`, `pca_on_store()`, `fit_residuals_on_store()` and the residual
  twins, the meta cell generators, `build_symphony_reference_on_store()`,
  `make_milor_nhoods()`, `fast_mnn_on_store()`, `seurat_cca_on_store()`,
  `seurat_rpca_on_store()`, `compare_knn()`, `pad_knn_rows()`, `run_wnn()`,
  `adt_clr()`, `cellphonedb_run()`, `vision_with_autocorrelation()`,
  `max_symmetrise_to_sparse_graph()`, `seacells_on_store_with()`,
  `knn_with_dist_gpu()`. `bixverse_sc_data::h5_scan` reads h5ad dimensions and
  detects the raw count slot, `h5_10x_io::write_tenx_h5()` writes 10x h5.
- serde `Deserialize` on the single cell params structs, with renames matching the
  R keys, so a front end needs one key map. This is what the Python wheels use.

### Fixes

- `meld` checked labels with `l > n_groups`, so a label equal to `n_groups`
  panicked. Now `>=`.
- `extract_grouped_gene_stats()` returns `InvalidArgument` on a length mismatch or
  an out-of-range group id instead of panicking.
- CPU Scrublet returns `InvalidArgument` when `no_pcs` is 0 or exceeds
  `min(genes, cells)` instead of a faer assertion.
- Hotspot's `Default` model is `"danb"`, matching the R spec.
- Single cell PCA asked for more components than the data's rank (e.g. 30 PCs
  on 25 cells, or as many PCs as cells under Lanczos) panicked on the output
  slice. It returns `ScErrors::PcaTooFewComponents` now, on every solver,
  sparse and dense.
- SuperCells on a disconnected kNN graph panicked when walktrap ended with more
  communities than `ceil(n / graining_factor)`. It returns one meta cell per
  community now, so possibly more than requested.
- Harmony v1, v2 and the GPU v2 asserted on a `theta` or `sigma` of the wrong
  length. They return `ScErrors::HarmonyParamLength` now
  (`broadcast_param()`).
- The h5ad and 10x h5 quality passes counted a chunk whose HDF5 read failed as
  empty, so its cells could silently fail the library size and gene filters.
  The read error propagates now.
- Verbose loaders printed the library size range cut to one character; the
  in-memory CSR loader no longer says "R sparse matrix".

- IVF in `dispatch_knn()` and `batch_knn_search()` passed `n_list` as
  `n_probe`, so it probed every list. It uses `n_probe` now.
- `CompressedSparseData2::transform()` panicked on a matrix without its first
  layer, i.e. anything read with `DataLayerReturn::Norm`. The empty layer now
  stays empty.

### Dependencies

- `ann-search-rs` 0.12, `bonsai-rs` 0.3.1, `edge-rs` 0.3.2.

### Performance

- `sparse_svd_lanczos()` holds one f32 copy of the matrix instead of a CSR, a
  CSC and two f64 casts: lower peak memory. Results differ from 0.9.4 at
  round-off.
- `compute_largest_eigenpairs_lanczos()` no longer clones its input or holds an
  f64 copy: lower peak memory.
- `sparse_covariance_svd()` builds one shared `m x m` accumulator instead of
  one per thread, drops the input CSC after the transpose and writes U
  directly: lower peak memory and faster. Results differ from 0.9.4 at
  round-off.
- The sparse PCA (`pca_on_sc_sparse()` and the `_stats` twin) reads the HVGs
  straight into CSR through `read_genes_sparse_csr()` when there are at least
  as many cells as genes, so none of its solvers transposes any more. Lower
  peak memory on large data, on macOS and Linux. Column statistics may differ
  from 0.9.4 at round-off.
- `read_genes_sparse()` and `read_cells_sparse()` free each per-thread
  fragment as it is copied into the output instead of holding them all to the
  end: lower peak memory on every sparse read, including the input of the
  GPU and MLX sparse PCA.
- The MLX sparse SVDs (`sparse_svd_lanczos_mlx()`,
  `randomised_sparse_svd_mlx()`) consume the value layer instead of copying
  it: lower peak memory.

## 0.9.4

### Breaking

- `GENE_FILE_BYTES_PER_NNZ` is 8 (was 10); budgets derived from it hold 25%
  more non-zeros per phase.
- `MtxReader::parse_mtx_quality()` returns `Result`; the streaming write
  rejects a non-ascending `cells_to_keep`; bucket files go to the system temp
  directory (`MtxReader::with_temp_dir()` to change it).
- Non-count MTX values error with `MtxNotACount`, `complex`, `array` and
  non-`general` files with `MtxUnsupported`.
- The h5ad and 10x quality passes error when a dataset fails to open.

### Feature

- `parquet` feature: h5ad obs / var and 10x barcodes / features to Parquet
  (`h5ad_frame_to_parquet()`, `tenx_frame_to_parquet()`), no arrow.
- `to_bytes()` / `from_bytes()` on `CompressedSparseData2` and `SparseGraph`;
  `SparseGraph::to_edge_pairs()` and `get_edge_number()`.
- Gzipped MTX input; `real` and `pattern` fields.
- `SingleCellReading::read_gene_parallel_raw()` for raw counts only.

### Performance

- h5ad and 10x h5 reads 5x faster; CSR to CSC, HVG and MTX loading 2x.

### Fix

- `real` MTX values were truncated and `pattern` files loaded empty.
- Fixed-length HDF5 strings over 63 bytes were truncated or failed.
- Multi-MTX scans allocated a cell-sized vector per chunk.

## 0.9.3

### Breaking

- `mad_outlier()` takes an `r_standard` flag; `true` scales the MAD like R's
  `mad()`, `false` keeps the raw MAD.

## 0.9.2

### Breaking

- MetaCells2 parameters follow metacells 0.9.5 (`SimilarityMethod`,
  `DeviantsParams`, no `MetacellsParams::random_seed`).
- `select_features()`, `choose_seeds()`, `compute_candidate_metacells()` and
  `find_deviant_cells()` return `Result`; `dissolve_metacells()` takes a mass
  vector.

### Feature

- MetaCells2 divide and conquer with rare gene modules
  (`compute_dac_metacells()`).
- Hierarchical clustering matching SciPy's `linkage`.
- decoupler ULM and MLM activity scores, matching decoupler 2.2.1.
- `bixverse-r`: `FromRList` for the new params.

### Fix

- The MetaCells2 pipeline matches metacells 0.9.5 stage by stage; deviants no
  longer build dense matrices.

## 0.9.1

### Feature

- New crate `bixverse-sparse` with the compressed sparse structures, re-exported
  by `bixverse-core`. `bixverse-sc-data` depends on it instead of core; with
  its `analysis` feature off the tree drops from 145 to 59 crates.

### Breaking

- `from_dense_matrix()` is now the `SparseFromDense` trait method (in the
  prelude). Sparse functions return `SparseErrors`, which the upper error
  enums convert. Plotting and synthetic data in `bixverse-sc-data` need its
  `analysis` feature.

## 0.9.0

### Breaking

- Single cell files are version 4 (`SC_FILE_VERSION`). Readers open version 3
  too; 0.8.x cannot read version 4. `new_v3()` writes the old layout.
- `compress_cell_row()` takes a `ChunkFormat`; version 4 payloads come from
  `ChunkFormat::encode_cell()` / `encode_gene()`.
- `faer` without default features (drops `npy` and `stacker`); `ann-search-rs`
  0.11.2, `edge-rs` 0.3.1.

### Feature

- Version 4 format: delta bit-packed indices and counts, the normalised layer
  recomputed on read, a choice of lz4 or zstd per writer.
- `upgrade_store_to_v4()` and `convert_*_to_v4()` for existing stores,
  `peek_file_version()` to check one.
- Reads prefetch into the page cache (unix).

## 0.8.1

### Feature

- `PcaSolver::Auto`, and exact sparse PCA on the GPU and MLX via a block
  Lanczos (`block_lanczos_thick_restart()`). GPU and MLX PCA honour
  `svd_solver`, so they are exact by default.

### Fix

- `sparse_svd_lanczos()` is thick-restarted, so trailing components converge.

## 0.8.0

### Breaking

- The crate is a workspace (`bixverse-core`, `-methods`, `-sc-data`, `-sc`,
  `-gpu`, `-sc-gpu`, `-mlx`, `-r`); `bixverse-rs` re-exports them under the old
  paths.
- One error enum per crate replaces `BixverseErrors`.
- R conversions moved to `bixverse-r` (`FromRList`, `FromRMap`, `ToRList`);
  the `r` feature is gone.
- `single-cell` no longer pulls in HDF5 (new `h5` feature); `gpu` is bulk only,
  single cell GPU needs `sc-gpu`.
- sNN builders replaced by `graph::knn_graph::build_knn_graph()`; the sNN prune
  default is 1/16.
- Fast clustering rewritten as `fast_clusters()`; `LeidenParams::n_iterations`
  is optional and defaults to 5.
- petgraph is gone; build PageRank graphs with `PageRankGraph::from_strings()`
  or `from_indices()`.

### Feature

- Each layer works on its own, e.g. the data layer without HDF5 or analysis code.
- `build_knn_graph()` with sNN, UMAP fuzzy simplicial set or plain union.
- `fast_clusters()` with CPU, GPU or MLX k-means coarsening and Louvain or
  Leiden on the centroid graph.

## 0.7.0

### Breaking

- `cubecl` 0.11, `cubek` 0.3, `faer` 0.24; the GPU API takes a
  `cubecl::Device` and is no longer generic over the runtime.
- `louvain_sparse_graph()` runs on the Leiden engine, so partitions may differ.
- `SingleCellReading` gains `read_cells_sparse()` and `read_genes_sparse()`.

### Feature

- Leiden community detection.
- Fused sparse batch readers on the cell store.
- Python bindings for the streaming engine, first used by scVI.
- Experimental MLX backend for Apple Silicon.
- Small cell subsets skip the gene-major sweep.

### Performance

- Faster SEACells GPU B update, sparse addition, transposes, filtered reads and
  exact covariance PCA on few cells.

## 0.6.4

### Breaking

- `write_compressed_cell_chunks()` takes `&[CellPayload]`.

### Feature

- Cell files carry a library-size index.

## 0.6.3

### Fix

- Personalised PageRank converges properly (L1 change, tolerance 1e-12) and
  handles dangling nodes consistently. `tied_diffusion_parallel()` takes the
  damping, iterations and tolerance.

## 0.6.2

- `edge-rs` 0.2.1; fixed a panic on small h5ad.

## 0.6.1

- `edge-rs` 0.2.0, with minimum sample filtering for NEBULA.

## 0.6.0

- GPU mNN, faster GPU randomised SVD, store archiving, CellPhoneDB.
- sNN pruning without isolated communities.
- Performance sweep across the crate; some numbers shift slightly.

## 0.5.10

- `ann-search-rs` bump for faster Annoy and NNDescent.

## 0.5.9

- Fix: reverse edges for the miloR kNN graph.

## 0.5.8

- Faster one-vs-many Wilcox and AUROC DGE.

## 0.5.7

- Bonsai trees (`bonsai` feature), CPU and GPU.
- Apple Accelerate GEMM on macOS (`accelerate`, default).
- Fix: `hdf5-metno` 0.15 for `ndarray` 0.17.

## 0.5.6

- Faster mtx, h5 and h5ad readers.

## 0.5.5

- Faster single cell PCA solvers; Bayesian and probabilistic PCA.
- No singletons in sNN graphs.
- Fix: drift in the GPU SVD.

## 0.5.4

- Fix: GPU NEBULA with any number of lanes.

## 0.5.3

- Fix: no snappy in h5ad Blosc, to avoid C++ linkage with R.

## 0.5.2

- scTransform v2, CellSweep, GPU NEBULA.
- More informative h5ad compression errors.

## 0.5.1

- Cosine distance, limma-voom, batch metrics (PCR, cell-type ASW, graph
  connectivity), faster constrained PageRank.

## 0.5.0

### Breaking

- `single-cell` no longer builds HDF5 from source (`hdf5-static`).
- kNN graphs return Euclidean, not squared Euclidean, distances.
- `ann-search-rs` 0.8.1 trait bounds.

### Feature

- NEBULA, bulk DGE, exhaustive search for miloR, CAGRA.

## 0.4.7

- DIALOGUE, better Hotspot membership, LDA.

## 0.4.6

- Vision scores for metacells.

## 0.4.5

- Consensus NMF; GPU NMF solvers.

## 0.4.4

- GPU Scrublet.
- Breaking: GPU k-means moved to `ann-search-rs` 0.5.2.

## 0.4.3

- Faster metacell HVG, Hotspot for metacells, better SCENIC binariser.
- Test suite refactor and small fixes.

## 0.4.2

- Fix: GPU k-means edge case.

## 0.4.1

- Faster HVG, GPU fast clusters, Palantir, PAGA.

## 0.4.0

### Breaking

- `CellGeneSparseWriter::new()` takes a `target_size`, stored in the header.
- Writer functions return `Result`.

### Fix

- Chunk parsers validate lengths; raw counts no longer saturate at `u16::MAX`;
  little-endian throughout; CLR checks the stored size factor.

## 0.3.12

- GPU SEACells, faster CPU SEACells, runtime-dispatched AVX2 / AVX-512.

## 0.3.11

- Streaming engine refactor.

## 0.3.10

- ScType with kNN smoothing.

## 0.3.9

- Faster GPU SCENIC, k-means, randomised SVD and correlations; AUCell variants.

## 0.3.8

- Bulk synthetic data, GPU SCENIC attempt, Seurat rPCA and CCA integration.

## 0.3.7

- Fix: IVF always returns k neighbours (`ann-search-rs` 0.4.4).

## 0.3.6

- Faster fgsea multi-level, plus a panic fix.

## 0.3.5

- singscore.

## 0.3.4

- E-distance for perturbation experiments.

## 0.3.3

- Fix: oversampling guard in the GPU sparse SVD.

## 0.3.2

- Dense h5ad reading.

## 0.3.1

- NMF, faster Harmony, multi-file 10x h5, PFlogPF, NicheNet.
- GPU sparse SVD, Harmony v2 and correlations.
- Fix: f64 overflow in mitch.

## 0.3.0

- Multi-file MTX, MELD, store merging, `multi-modal` (WNN, DSB), ScType,
  faster Harmony and Hotspot, memory-efficient SEACells and SuperCells.
- First GPU method: k-means (`gpu`).

## 0.2.0

- scDblFinder, Harmony v2, metacell methods, Walktrap, SuperCell 2.0, faster
  SEACells, mini-batch k-means, proper error handling.

## 0.1.7

- `ann-search-rs` bump.

## 0.1.6

- Single cell plotting helpers, sparse SVD in doublet detection, pure fastMNN,
  Harmony and SVD fixes.

## 0.1.5

- Faster Hotspot and SEACells, IVF index, files beyond `u16::MAX` genes and
  counts (v2 to v3 migration).

## 0.1.4

- Sparse SVDs, Harmony, SCENIC-like GRNs, multi-file and normalised-only h5ad.

## 0.1.3

- Fix: Scrublet auto detection.

## 0.1.2

- Label propagation with max hops, weights and directed graphs.

## 0.1.1

- `ann-search-rs` bump.

## 0.1.0

- Ported from [bixverse](https://github.com/GregorLueg/bixverse) as an
  independent crate, generic over the float type.
