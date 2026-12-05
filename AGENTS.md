# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## Crate overview

`bixverse-rs` is a Rust library for computational biology, statistics, and single-cell analysis. It was extracted from the `bixverse` R package's `src/Rust/` directory. Since 0.8.0 it is a cargo workspace of crates under `crates/`, all on one version (`[workspace.package]`), published together to crates.io:

| Crate | Contents | Depends on |
|---|---|---|
| `bixverse-sparse` | the compressed sparse structures (`CompressedSparseData2`) and their byte serialisation (`serialise`) | nothing in the workspace |
| `bixverse-core` | `core`, `utils`, `ml` (linear algebra, stats, SIMD, k-means, GPs); re-exports `bixverse-sparse` | sparse |
| `bixverse-methods` | `enrichment`, `graph`, `methods`, `ontology` | core, sparse |
| `bixverse-sc-data` | the single cell data layer: `store` (the binary format: `chunk`, `chunk_index`, `quality`, `reader`, `writer`, `v4`, `v5`, `gene_file`, `interval_index`, `in_memory`, `archive`, `merge`, `convert`), `h5` (`h5ad`, `tenx`, `chunked`, `ann_store`, ...), `mtx`, `obs_var`, `sc_traits`, ... | sparse (core with `analysis`) |
| `bixverse-sc` | the rest of `single_cell`, flattened (`sc_processing`, `sc_analysis`, ...) | methods (with `dge`), sc-data |
| `bixverse-gpu` | `linalg`, `methods_gpu` | methods |
| `bixverse-sc-gpu` | the old `gpu::sc_gpu`, flattened | sc, gpu |
| `bixverse-sc-export` | store to h5ad / AnnData Zarr through `scx-core` (`save_store`, `write_csr`) | sc-data |
| `bixverse-mlx` | `linalg`, `methods`, `sc` | sc (always) |
| `bixverse-atac` | single cell ATAC: `io` (fragments, GTF, 10x peaks), `peaks` (regions, MACS3 port), `processing` (QC, AMULET, counting, features, TF-IDF / LSI), `integration` (rLSI) | sc |
| `bixverse-rs` | facade: re-exports everything under the pre-0.8 module paths | all, optional |
| `bixverse-r` | every `extendr-api` type in the workspace; re-exports `bixverse-rs` | the facade |

The rule that keeps the graph sane: a crate never depends on a sibling through an optional feature, except the two leaves (`bixverse-rs`, `bixverse-r`). Optional features only gate external dependencies (hdf5, edge-rs, bonsai-rs).

`python/` is its own cargo workspace root (excluded from this one), a port of the R single cell suite. The release chain is Rust, then Python, then R, so Python carries no R parity tests; `python/tests/test_r_interop.py` only checks that a store written by one side opens in the other. Three crates: `py-common`, `bixverse-py` (the `bixverse` wheel) and `bixverse-gpu-py` (the `bixverse-gpu` wheel), built against `bixverse-core`, `bixverse-methods`, `bixverse-sc`, `bixverse-sc-data`, `bixverse-sc-export`, `bixverse-atac` and, for the GPU wheel, `bixverse-gpu` and `bixverse-sc-gpu`. Vignettes are jupytext sources in `python/docs/vignettes/` with executed `.ipynb` next to them (`python/dev/vignettes.py execute|check`). Its version is independent (`python/Cargo.toml`, `python/CHANGELOG.md`) and its changelog names the workspace version it builds against, so bump and note it whenever a crate changes in a way the wheels see.

Bindings read NumPy buffers through `py_common::convert::CSlice::c_slice()`, never `as_slice()`: rust-numpy's `as_slice()` also accepts a Fortran-ordered array and hands back its column-major buffer, which a row-major reader takes silently transposed. Numeric claims want an independent reference: `python/dev/gen_anndata_fixture.py` (h5ad written by anndata) and `python/dev/gen_aucell_fixture.py` (pySCENIC AUCell) write `python/tests/fixtures/`; scipy and numpy references are computed in the tests.

## Sister crates: ann-search-rs, cubecl-utils-rs, edge-rs, manifolds-rs and cnv-sc-rs

The user also maintains five upstream crates, all with local checkouts:

- [`ann-search-rs`](https://crates.io/crates/ann-search-rs) (`~/repos/shared/ann-search-rs`), a vector-search crate for the same computational-biology use cases. `bixverse-rs` reuses its SIMD primitives, distance metrics (`ann_search_rs::utils::dist::Dist`), kNN search, CPU k-means (`build_csr_layout`, etc.) and, since 0.5.2, the whole GPU k-means (`ann_search_rs::gpu::k_means_gpu`: `k_means_clusters_gpu`, `build_csr_gpu_privatised`, `segmented_update`, `KMeansGpuParams`). There is no local GPU k-means any more. Since 0.12 it also owns the one `Verbosity` enum (the preludes re-export it; `verbosity_from_flag` maps a `verbose: bool`) and the graph-only NN-Descent builders (`build_knn_graph_nndescent`, `build_knn_graph_nndescent_gpu`, flat `KnnGraph<T>`), which back the `"nndescent"` kNN method, graph-only on every backend. Its k-means assignments and stored ids are `u32`; cast at the boundary. Since 0.13 its k-means takes `KMeansAlgorithm::{Lloyd, EMeans(EMeansParams)}` through `.with_algorithm(...)`, and e-means ignores `iters`, `init`, `path` and `balanced`. Upstream only `Default` / `None` pick e-means; `KMeansTrainingParams::new` and `KMeansGpuParams::new` stay Lloyd. So every k-means built here chains the algorithm explicitly, and every default in the workspace is e-means: `KMeansParamsWrappers::default()`, Harmony (all backends), fast_cluster, SCENIC, DSB and NMF consensus. Lloyd's is opt-in only. One parser per rule: the k-means keys (`k_means_algorithm`, `e_means_epochs`, `k_means_iter`, `k_means_init`, `gemm`, `hamerly`) go through `bixverse_core::ml::clustering::k_means::KMeansSpec` and its `TryFrom`, `#[serde(flatten)]`ed into the Harmony, fast-cluster and GPU specs; the Leiden keys through `LeidenParamsSpec`. The R side fills those spec structs and calls `TryFrom`; it never re-encodes a rule or a default. Fast clustering picks the algorithm with `km_type` alone (`"emeans"`, the default, `"standard"` for Lloyd's, `"minibatch"`) and refuses `k_means_algorithm`; Harmony and the GPU / MLX coarseners take `k_means_algorithm` (default `"emeans"`). Since 0.14 it has PiPNN (`build_pipnn_index` and its `_gpu` / `_mlx` twins, which build on the CPU and beam search on the device), behind the `"pipnn"` kNN method on every backend; `knn::pipnn_params` turns `pipnn_r` into `PipnnParams`, and the device beam comes from the same `knn_device::cagra_beam` as CAGRA, scaled by `pipnn_r`. The NN-Descent query takes `epsilon` (search bound relaxation), not a beam budget.
- [`edge-rs`](https://crates.io/crates/edge-rs) (`~/repos/shared/edge-rs`), the negative binomial differential expression layer: the edgeR numerical stack (`filter_by_expr`, `calc_norm_factors`, `estimate_disp`, `glm_fit`, `glm_ql_fit`, `glm_lrt`, `glm_ql_ftest`, `top_tags`), the limma linear model stack (`squeeze_var`, `voom_lmfit`, `lm_fit`, `MArrayLm`, `contrasts_fit`, `make_contrasts`, `ebayes`, `top_table`, `top_table_f`, lowess and locfit), and NEBULA (`nebula`, `nebula_sparse`, `glm_sc_test`, `shrink_sc_dispersion`). Since 0.0.3 the linear model chain is complete through `topTable`, which is what `methods::dge_bulk::run_limma_dge` wires up. Still missing: `treat` and `topTreat`, limma's `decideTests`, and `block` / `correlation` on `voom_lmfit`.
- [`cubecl-utils-rs`](https://crates.io/crates/cubecl-utils-rs) (`~/repos/shared/cubecl-utils-rs`), the GPU primitives layer: `GpuTensor`, `GpuLimits`, `grid_2d`, `checked_cube_count`, `fits_binding`, `fits_shared_memory`, `plane_uniform` / `plane_partitions`, `resolve_workgroup_size`, `LINE_SIZE`, `pad_vectors`, `CubeclFloat`. Import it as `use cubecl_utils_rs::prelude::*;`.
- [`manifolds-rs`](https://crates.io/crates/manifolds-rs) (`~/repos/shared/manifolds-rs`), the embedding crate (UMAP, tSNE, PHATE, diffusion maps, ...). Only `bixverse-sc` depends on it, for the sample-level diffusion map of scSLIDE (`sample_diffusion_map`: cosine distance, exhaustive kNN, `PhateTime::Fixed`). It pins the same `ann-search-rs` minor as this workspace, and so do `bonsai-rs` and `cnv-sc-rs`; bump the four together.
- [`cnv-sc-rs`](https://crates.io/crates/cnv-sc-rs) (`~/repos/shared/cnv-sc-rs`), copy number inference from expression (numbat's expression path, tier 0). Only `bixverse-sc` depends on it, behind `cnv`. It reads counts through its `CellBlocks` trait (fixed passes over the cells, one block resident); `sc_analysis::cnv::StoreBlocks` implements it on the cell-major file, raw counts restricted to the genes with a locus, and turns a store read error into `CnvErrors::CountSource`. Its `run_cnv` takes `ann_search_rs::Verbosity`, so a second `ann-search-rs` copy breaks the build.

`ann-search-rs` depends on `cubecl-utils-rs` too, so both sides of the diamond must resolve to one copy of `GpuTensor` or nothing typechecks across the boundary.

Everything in `cubecl-utils-rs` except `GpuLimits::from_client` and the `GpuTensor` constructors is a pure function of `&GpuLimits`, so derive limits once per dispatcher (`let limits = GpuLimits::from_client(client);`) and pass them down. Do not cache them on long-lived structs.

When a task looks like it wants a new SIMD kernel, distance metric, kNN structure or k-means variant, check `ann-search-rs` first; for a new tensor, grid, device-limit or workgroup-sizing helper, check `cubecl-utils-rs`; for anything negative binomial, dispersion-shaped or design-matrix-shaped, check `edge-rs`. The code may already exist and just need exposing. Bug fixes to those primitives belong upstream, not here, and so do ergonomics that would otherwise mean re-encoding upstream internals here (`QlFit::as_glm_fit` and `QlFit::ql_summary` went up for exactly that reason).

## Feature flags

Features live on the crate that owns the dependency; the facade and `bixverse-r` forward them under the old names.

- `bixverse-core`: `accelerate` (Apple Accelerate GEMM via `ann-search-rs/accelerate`)
- `bixverse-methods`: `dge` (pulls in `edge-rs`; `methods::dge_bulk`)
- `bixverse-sc-data`: `h5` (the h5ad and 10x h5 readers; pulls in `hdf5`, `hdf5-sys`, `ndarray`), `hdf5-static`, `hdf5-filters`, `parquet` (implies `h5`; `obs_var` writes the h5ad obs / var and 10x barcodes / features to Parquet; pulls in `parquet` without arrow). `flate2` on the pure Rust `zlib-rs` backend is always on: gzipped MTX and the parallel h5 chunk inflate
- `bixverse-sc`: `multi-modal`, `bonsai` (pulls in `bonsai-rs` with `sanity`; Sanity is only ever named through `bonsai_rs::sanity_sc_rs`), `cnv` (pulls in `cnv-sc-rs`; `sc_analysis::cnv` re-exports it as `cnv_sc_rs`, so the bindings need no direct dependency)
- `bixverse-sc-gpu`: `bonsai` (the GPU Sanity to Bonsai path)
- `bixverse-sc-data`: `zarr` (implies `h5`; the h5ad ingest paths, scans and obs / var frames also open an anndata Zarr store through `h5::ann_store::AnnFile`), `zarr-blosc` (zarr v2's default codec; builds C++ snappy, so the R build leaves it off)
- `bixverse-sc-export`: `zarr` (Zarr export; scx-core switches on zarrs' blosc with it, so the R build leaves it off), `hdf5-static`. Takes `scx-core` from crates.io with default features off; never its `bixverse` feature, which pins an old `bixverse-sc-data`
- `bixverse-mlx`: none. Apple Silicon only. `ann-search-rs/mlx` owns `links = "mlxc"` and exports `DEP_MLXC_AVAILABLE`; this crate's `build.rs` turns that into `cfg(mlx_available)`, exposed as `MLX_AVAILABLE`. Without `libmlxc` the crate compiles to nothing but that constant. The FFI bindings stay local because `ann_search_rs::mlx::ffi` is private
- `bixverse-atac`: `h5` (the 10x multiome `Peaks` reader), `hdf5-static`. Peaks and tiles are ordinary v5 stores (`FeatureKind::Peak` / `Tile`, TF-IDF norm, interval index, count mode as store metadata). `Insertion` counts the raw start and end of a fragment line (Cell Ranger's convention, which reproduces its `Peaks` matrix); `PairedInsertion` puts the right cut at `end - 1` (SnapATAC2); the TSS enrichment replicates Signac's fast mode, including its shifted cut-site window. Every fragment pass errors when no requested barcode is in the file or the fragments and the features share no chromosome name (`fold_fragments_checked`, `Coverage`). Parity fixtures (Signac 1.17.1, Seurat 6.0.0, Cell Ranger ARC, SnapATAC2 2.10, MACS3 3.1.0, the AMULET reference as a black box) live in `crates/bixverse-atac/tests/fixtures/pbmc3k_chr22/`, with `amulet_trailing/` (AMULET on several chromosomes) and `peak2gene/` (scipy) next to it; generators in `dev/atac/`. Not in yet: motifs and chromVAR, Signac's `LinkPeaks` (GC background), footprinting, coverage tracks
- Facade `bixverse-rs`: `accelerate` (default), `atac` (implies `single-cell`; with `h5` the 10x peak reader too), `dge`, `single-cell` (implies `dge`; no HDF5), `h5` (implies `single-cell`, turns on `bixverse-sc-data/h5`), `hdf5-static`, `hdf5-filters` and `parquet` (imply `h5`), `zarr`, `zarr-blosc`, `export` (h5ad export, implies `h5`), `export-zarr` (adds Zarr export and blosc), `multi-modal`, `bonsai`, `cnv` (implies `single-cell`), `gpu` (bulk GPU only), `sc-gpu` (gpu + single-cell + `bixverse-sc-gpu`), `mlx`. A consumer that never reads h5ad or 10x h5 (bixverse.gpu) leaves `h5` off and has no HDF5 in its tree
- `bixverse-r`: the facade's features plus nothing else. The h5 parameter impls (`H5adFileTask`, `TenxFileTask`) sit behind its `h5`
- `large-test` and `large_scale_diagnostics` exist on every crate that has gated tests (methods, sc, gpu, sc-gpu, mlx, facade; atac has `large-test` only); the facade forwards them. `large-test` is for slow tests that assert; `large_scale_diagnostics` for unasserted sweeps that print tables. No CI job enables either

## Common commands

```bash
# What CI runs (rust-workspace-test.yml in bixverse/actions)
cargo test -p bixverse-core
cargo test -p bixverse-methods --features dge
cargo test -p bixverse-sc-data --features hdf5-static
cargo test -p bixverse-sc-export --features zarr,hdf5-static
cargo test -p bixverse-sc --features multi-modal,cnv
cargo test -p bixverse-rs --features single-cell,multi-modal               # no HDF5
cargo test -p bixverse-rs --features single-cell,multi-modal,hdf5-static
cargo test -p bixverse-atac --features hdf5-static
cargo test -p bixverse-rs --features atac,hdf5-static
cargo test -p bixverse-r                                                    # needs R
cargo test -p bixverse-r --features single-cell,multi-modal
cargo test -p bixverse-r --features single-cell,multi-modal,hdf5-static
cargo test -p bixverse-gpu
cargo test -p bixverse-sc-gpu
cargo test -p bixverse-rs --features sc-gpu,hdf5-static

# Every member on its own: catches features that workspace unification hides.
# bixverse-r is left out because extendr's build script needs R.
cargo check -p <member> --no-default-features --all-targets

# The slow asserting gates. Release, or the CPU reference solves dominate.
# Not routine: only when asked (see "Expensive tests").
cargo test --release -p bixverse-rs --features sc-gpu,multi-modal,large-test

# MLX backend (Apple Silicon, needs mlx-c installed)
cargo test -p bixverse-mlx
cargo bench -p bixverse-mlx --bench mlx_corr_bench

# Single test by name (substring match)
cargo test -p bixverse-sc -- test_name_substring

# Format / lint. Gated tests do not compile under the CI sets, so lint with all of them.
cargo fmt --all
cargo clippy --workspace --exclude bixverse-r --all-targets --features bixverse-rs/sc-gpu,bixverse-rs/multi-modal,bixverse-rs/bonsai,bixverse-rs/cnv,bixverse-rs/hdf5-static,bixverse-rs/parquet,bixverse-rs/mlx,bixverse-rs/large-test,bixverse-rs/large_scale_diagnostics,bixverse-rs/zarr-blosc,bixverse-rs/export-zarr
cargo clippy -p bixverse-r --features single-cell,multi-modal,bonsai,cnv,sc-gpu --all-targets

# Benches: the facade's live in crates/bixverse-rs/benches, the MLX ones in crates/bixverse-mlx/benches
cargo bench -p bixverse-rs --features gpu --bench gpu_corr_bench

# Loader stage splits. Settings are env vars documented at the top of each file.
# GENE_FILE_BENCH_H5AD=<file> builds the store from a real h5ad; MTX_BENCH_MTX=<file> runs a real (gz) mtx
cargo bench -p bixverse-rs --features hdf5-static --bench gene_file_bench   # h5ad passes, CSR to CSC, HVG reads
cargo bench -p bixverse-rs --features single-cell --bench mtx_bench
```

`bixverse-r` needs `R_HOME` / R shared libraries on the linker path because `extendr-api` links against libR. No other crate does. On macOS with R installed this generally works out of the box.

## Architecture

Each crate is organised by domain, not by algorithmic layer. Module trees were kept as they were inside `src/`; `single_cell`, `single_cell::sc_data`, `gpu::sc_gpu` and `mlx` became crate roots, so `crate::single_cell::sc_processing` inside `bixverse-sc` is now `crate::sc_processing`. Cross-crate paths are written out (`bixverse_core::core::math::...`); there is no aliasing at crate roots.

- `bixverse-core`: `core/` (math primitives, `faer` linear algebra, `CompressedSparseData2`, PCA/SVD, kernel PLS (`core::math::pls`), correlations, RBF kernels, synthetic data), `utils/` (SIMD via `BixverseSimd`, matrix helpers, traits, heap structures, assertion macros), `ml/` (k-means, Gaussian processes)
- `bixverse-methods`: `enrichment/` (fgsea, GSVA, singscore, mitch, OAE, blitzGSEA, decoupler ULM / MLM in `lm_activity`), `graph/` (`SparseGraph`, community detection, PageRank), `methods/` (NMF, ICA, LDA, diffcor, graph diffusion, SNF, RBH, dgRDL, CoReMo, cis-target, `dge_bulk`), `ontology/`
- `bixverse-sc-data`: binary format (`SC_FILE_VERSION`, currently 5; `SC_FILE_VERSION_V4` still reads, `SC_FILE_VERSION_V3` only through the converters; see "Single cell binary format" below), `ParallelSparseReader` (checks the magic string, the version, the v5 header checksum and every offset and chunk length against the mmap length), in-memory reader (`InMemoryCounts` borrows CSR or CSC as given, never copies it into the other layout; `.cells()` / `.genes()` are `SingleCellReading` views, reads along the stored axis are slices and the other axis is transposed per requested block; the norm layer is stored or derived on read, so raw-only consumers call `read_cell_raw()`), h5ad / 10x h5 / MTX ingestion, `sc_traits`, `CELL_BATCH_SIZE`. Ingestion rules:
  - HDF5 serialises every call, gzip inflate included, behind one global lock. `h5::chunked::H5ChunkedReader` gets around it for chunked rank-1 datasets with exactly `[deflate]` or `[shuffle, deflate]` (h5ad and CellRanger write these): it builds the chunk index once, then `pread`s and inflates chunks in parallel off the lock. Everything else falls back to `H5Dread`. Build the reader once per dataset, outside the rayon loop. The chunk index uses `H5Dchunk_iter` on HDF5 1.14+ and `H5Dget_chunk_info_by_coord` on 1.10.5 to 1.14 (Ubuntu's system libhdf5); `build.rs` turns `DEP_HDF5_VERSION_*` into the cfgs. Never use `H5Dget_chunk_info` by index: it is linear per call.
  - MTX is parsed once (`MtxReader::parse_mtx_quality`): entries spill into cell buckets while gene counts accumulate, cell QC subtracts the dropped genes afterwards, and cell-major input skips the bucket sort. gzip is detected by magic bytes and inflated on one thread feeding rayon parsers; plain gzip cannot be split. The banner's field is honoured: `real` must be integral counts, `pattern` counts 1.
  - obs / var reach DuckDB as Parquet (`obs_var`, feature `parquet`); the R side runs `read_parquet` and casts categoricals to ENUM.
- `bixverse-sc`: processing, kNN, batch correction, annotation, analysis (Hotspot, MELD, SEACells, MetaCells2, NEBULA, pseudobulk DE, copy number inference behind `cnv`), trajectories, multi-modal (WNN). scSLIDE lives in `sc_analysis::scslide` behind `multi-modal`, because it runs a fixed-weight query WNN (`multi_modal::wnn::compute_wnn_query`); its landmarks come from `sc_processing::sketch` (Seurat's leverage score). With `n_folds > 1` each fold of donors gets its own PLS, gene selection included, and the PLS modality of the WNN (held-out cells, landmarks, bandwidths) lives in that fold's space; the PCA modality is shared
- `bixverse-gpu`, `bixverse-sc-gpu`: GPU kernels via `cubecl` / `cubek`. K-means comes from `ann-search-rs`
- `bixverse-mlx`: experimental MLX backend via `mlx-c`, f32 only

Where an sc algorithm has a GPU or MLX twin, the seam is generic over the backend's error: `FwArgminB` has `type Error: From<ScErrors> + From<CoreErrors> + Debug`, and the fastMNN drivers take a search closure returning `Result<_, E>`. `ScKnnResults<E>` and `SingleCellPcaRes<E>` default `E` to `ScErrors`. Use the same pattern for a new seam rather than adding a GPU variant to `ScErrors`.

**Errors.** One `thiserror` enum per crate: `CoreErrors`, `MethodsErrors`, `ScDataErrors`, `ScErrors`, `AtacErrors`, `ExportErrors`, `GpuErrors`, `ScGpuErrors`, `MlxErrors`, `RErrors`. Each upper enum wraps the ones below with `#[error(transparent)] Core(#[from] CoreErrors)` and so on, so `?` converts upwards; constructing a lower variant in an upper crate needs `.into()` (`Err(CoreErrors::InvalidArgument(..).into())`), and a test matching on it needs the wrapper (`Err(ScErrors::Core(CoreErrors::X { .. }))`). Add a variant to the lowest crate that raises it, in the matching subsystem section. The facade's `errors` module re-exports all of them.

**Single cell binary format.** Two files per store, cell-major (CSR) and gene-major (CSC), one independently compressed chunk per cell or gene, `mmap` reads. The chunk codec (`store::v4`) stores indices and raw counts delta bit-packed in blocks of 128 behind an uncompressed 32 byte chunk header and a per-chunk codec (`ChunkCodec`: lz4 by default, zstd, none), and drops the normalised layer: it is recomputed on read from the raw counts, library size and target size, bit for bit, and a chunk where it does not recompute keeps it verbatim (f32 in v5, f16 in v4). Version 5 (`store::v5`, the writers' default) puts that codec behind a hand-laid 128 byte header (feature kind, norm kind, raw layer count, target size, cell-ID hash, `incompat` bits) and a tail section directory: chunk offsets (read through the map, never decoded into a `Vec`), the library index or per-cell library table, an original-index section only when chunks are out of order (no hash map), the TF-IDF IDF and the genome interval index (`store::interval_index`). Rules that follow from it:

- `CellGeneSparseWriter::new` writes v5, `new_v4` and `new_v3` the legacy layouts (tests and conversion input only). Parallel payload builders encode through `writer.format()` (`ChunkFormat::encode_cell` / `encode_gene` / `encode_layers`); `to_compressed_bytes` still emits v3 payloads, so never hand it to a v4 or v5 writer.
- The norm is `ln1p(x / lib * target * w_f)`: log-CPM has `w_f = 1`, TF-IDF the per-feature IDF (`store::v5::set_tf_idf`, `tf_idf_weights`), `NormKind::None` has no norm and reads that ask for one error. Norm kind, IDF, cell IDs and the interval index are store metadata: `rewrite_sections` appends a section and patches the header, no chunk is rewritten.
- Raw layers (alleles AD / DP, later spliced / unspliced) share one index stream per chunk. `write_cell_layers` writes them, `write_gene_file` carries them into the gene file, `ParallelSparseReader::with_layer` picks the one reads return; the library size stays the sum of layer 0. With one layer and a derived norm a v5 chunk is byte-identical to v4.
- Evolving the format without a v6 (module docs of `store::v5`): a change to what a read returns sets an `incompat` bit or is a section flagged `SECTION_REQUIRED` (older builds refuse); one older builds may read but must not rewrite sets a `ro_compat` bit; anything else is a `compat` bit or an unflagged section. Rewrites patch only the known header fields on the raw bytes and carry unknown sections over (dropping those flagged `SECTION_DERIVED`), so nothing a newer build wrote is lost. Unknown `NormKind` bytes refuse, unknown `FeatureKind` bytes read as `Unknown(u8)`. The chunk header refuses unknown flags and non-zero reserved bytes, so a chunk-level change needs an `incompat` bit. `crates/bixverse-sc-data/tests/golden_store.rs` reads committed v4 and v5 stores: if it fails, the format changed; fix the reader, never the fixture.
- Every v5 file carries a header checksum (checked on open), one xxh3 per chunk (`verify_store`), a provenance section and optional caller metadata (`set_store_metadata`, `peek_store_info` reads it without mapping). `target_size` is the log-CPM target only; the TF-IDF scale has its own header field. `check_store_pair_paths` (on every Python open) refuses a cell and gene file that differ in shape, layers, kinds, scales, IDF or cell-ID hash. Merge and the gene-to-cell transpose keep the store's identity and refuse inputs that differ in it. `upgrade_store_to_v5` syncs its temporaries, swaps each file with one rename (backup by hard link) and resumes a half-done upgrade.
- The reader opens v5 and v4 (a v4 file reads as one layer, log-CPM, no IDF, no intervals) and refuses v3 with `V3NeedsConversion`; `open_any` is the converters' way in. `peek_file_version` reads byte 8, the version in every layout. `upgrade_store_to_v5` swaps a v3 or v4 store for its conversion (temporary files first, optional `.v<n>.bak`), `convert_*_to_v5` write it elsewhere. The gene file needs the cell file for its library table, so convert them together. The gene file of a v5 store inherits the cell file's kinds, layers, cell-ID hash and IDF.
- Paths that only need raw counts never decode the norm: HVG VST reads through `read_gene_parallel_raw`, and the CSR to CSC conversion scatters raw counts plus cell index (`GENE_FILE_BYTES_PER_NNZ` = 8, plus 4 per extra layer) and derives the gene file's norm from the library table. A cell file with any verbatim norm chunk (`count_norm_stored_chunks`) takes the norm-carrying path. Both paths write byte-identical gene files; keep it that way.
- The norm recompute goes through `norm_value`, the single definition of the layer, computed in f64 with `libm::log1p` and rounded to f32, so every OS derives the same bits. Changing it changes what every derived store returns; the f32 `libm::log1pf` variant shifts Seurat anchor parity, the platform `ln_1p` differs between OSes by an ulp.
- Reads prefetch their byte range into the page cache (unix only, sampled residency probe first, so warm stores pay almost nothing). Cold-read benchmarks must verify coldness with `mincore`; sizing chunks by reading their mapped bytes warms the cache.
- The archive (`store::archive`, version 2: verbatim norms at f32) only reads cells through the reader API and restores through the regular writers, so it restores to v5. It holds single-layer log-CPM stores only.

**Preludes.** Each crate has a `prelude` that re-exports the preludes below it plus its own errors and common types. Prefer `use crate::prelude::*;` in new modules. The facade prelude is the union.

## Performance conventions

Performance is a first-class concern. This crate is the fast core underneath an R package.

- Linear algebra: prefer `faer` (`Mat`, `MatRef`, `MatMut`) over `ndarray`. `ndarray` is only pulled in for HDF5 interop under `single-cell`.
- `faer` is a workspace dependency with default features off (`std`, `rayon`, `sparse-linalg`, `rand` on). Its default `npy` feature drags `npyz`, `py_literal`, `pest_derive` and `stacker` into the tree, and `stacker`'s build script fails on the Windows ARM64 r-universe build. Cargo unifies features, so one crate or upstream dependency on the defaults brings it back for everyone: check with `cargo tree -e all --target all | grep -E "npyz|stacker|pest"`, which should print nothing.
- Parallelism: `rayon` for CPU fan-out. `Par::Rayon(n_threads.try_into().unwrap())` is the standard `faer` parallelism knob.
- SIMD: use `BixverseSimd` in `utils::simd` rather than hand-writing `wide` calls.
- Hash maps/sets: use `FxHashMap` / `FxHashSet` from `rustc_hash`, not `std::collections::HashMap`.
- Release profile is already tuned (`opt-level = 3`, `lto = "thin"`, `codegen-units = 4`), so don't override per-crate.

## R interop pattern

There is no `#[extendr]` anywhere in this workspace; the entry points live downstream in the `bixverse` R package. All extendr code lives in `bixverse-r`: the `*_r_wrapper(s).rs` files and `r_rust_interface.rs` (`r_list_to_map`, `r_list_count`, `faer_to_r_matrix`, `NamedNumericVec`, `IntoExtendrErr`, `FaerRType`, ...).

The params types live in other crates, so the orphan rule rules out inherent `from_r_list` impls. Three traits in `bixverse-r/src/lib.rs`, all in its prelude:

- `FromRList::from_r_list(List) -> extendr_api::Result<Self>` for parameter structs
- `FromRMap::from_r_map(&HashMap<&str, Robj>) -> extendr_api::Result<Self>` for sub-configs read out of an already flattened list
- `ToRList::to_r_list(&self) -> List` for fitted structures that round-trip

Constructors that need extra arguments (a seed, isotype indices) are free functions in the wrapper files instead.

The convention inside a `from_r_list`: `r_list_to_map(r_list)?` then `let defaults = Self::default();`, numerics through `.and_then(|v| v.as_real()).unwrap_or(defaults.field)`, and string enums through a free `parse_*(s: &str) -> Option<T>` that errors on an unrecognised value rather than falling back.

## Testing layout

- Unit tests live inline (`#[cfg(test)] mod tests`) in each module file. A unit test that needs a crate above its own moves up: `crates/bixverse-sc/tests/in_memory_cell_subset.rs` exists because those tests use `sc_processing`
- Integration tests and benches that span crates live in the facade, `crates/bixverse-rs/{tests,benches}`, under the old module paths, each gated by a file-level `#![cfg(...)]` on facade features (`single-cell`, `h5`, `dge`, `bonsai`, `sc-gpu`, `large-test`, ...). The MLX ones live in `crates/bixverse-mlx/{tests,benches}`, because `cfg(mlx_available)` only exists in that crate. `r_ffi_bench` lives in `crates/bixverse-r/benches`
- Tests that write a store through `CellGeneSparseWriter::new` exercise v5 end to end. A test that needs v3 or v4 on purpose (conversion input, the v4 header) writes it with `new_v3` / `write_gene_file_v3` or `new_v4`, as `store::v4`'s tests do, and opens v3 with `open_any`.
- Parity fixtures are generated, never recalled. `dev/gen_edger_fixtures.R` writes `crates/bixverse-rs/tests/edger_fixtures/mod.rs` against edgeR 4.8.2; `dev/gen_blitzgsea_fixtures.py` does the same for `crates/bixverse-rs/tests/blitzgsea_fixtures/`. Both rebuild their input from a seeded LCG on each side so no float data crosses as text. Run the generators from the repository root
- CI matrix: Ubuntu / macOS / Windows for the CPU and R lanes (Windows uses msvc on the CPU lane and gnu on the R lane); Ubuntu / macOS for GPU (Linux uses Vulkan via `WGPU_BACKEND=vulkan`); plus a per-member `cargo check` on Ubuntu

### Expensive tests

Anything that takes more than a second or two goes behind a feature, placed directly after `#[test]` with a one-line comment giving the problem size. Which feature depends on whether it can fail:

- `large-test` if it asserts. These are real gates and are worth running on a schedule, but never routinely: they exist for catastrophic cancellation and other failures that only show at massive scale. Do not run them as part of a review, a baseline or a pre-commit check unless the user asks.
- `large_scale_diagnostics` if it only prints for a human to read. Running these in CI buys nothing, since they cannot fail.

If you are adding a sweep that computes a difference against a reference, assert on it and use `large-test`. A sweep that prints a number it never checks is not a test.

No CI job enables either yet, so CI runs toy sizes only.

Two consequences to keep in mind:

- Gated tests do not compile under the CI feature sets, so they can bit-rot. Run the all-features clippy line from Common commands whenever you touch them.
- Gating a test can orphan a helper or an import inside a `#[cfg(test)] mod tests` block. Carry the same `cfg` on the helper rather than reaching for `#[allow(dead_code)]` in `src/`.
- Before doing that, check whether the gate is right at all. `run_columns_a_raw` in `crates/bixverse-sc-gpu/src/seacells_gpu.rs` used to carry the gate purely because its only caller was gated, which left the shared-memory reduction arm of `fw_columns_a_gpu` executing nowhere: `plane_reduce_viable` is true on Apple Silicon, so every default run took the plane path. The fix was a cheap ungated sibling at n = 64, k = 32, not a `cfg` on the helper. A gate that hides a whole code path is a coverage hole, not a cost saving.

When gating, leave at least one cheap test covering each structural property. `test_fw_argmin_b_matches_cpu` and `test_fw_columns_a_capacity_boundary` exist for exactly that reason; do not gate them alongside their heavier siblings.

The Linux GPU runner has no real GPU and falls back to lavapipe software Vulkan. It reports a plane width of 8, so it takes the shared-memory reduction arms that Apple Silicon (which reports 32/32) never touches. That coverage is the reason the Ubuntu GPU job is worth keeping, but treat large-data failures there with suspicion: lavapipe is happy to hand back recycled uninitialised buffers.

## Python package

`python/` is its own cargo workspace root, so a root `cargo` command never compiles pyo3. Two wheels: `bixverse` (`python/bixverse/`, crate `crates/bixverse-py`) and `bixverse-gpu` (`python/gpu/bixverse_gpu/`, crate `crates/bixverse-gpu-py`), sharing `crates/py-common`. Python 3.11 or newer. `python/bixverse/_skill/` is an agent skill for users of the wheel, shipped with it; it is not a guide for this repo.

```sh
cd python
uv sync --group dev
uv run --no-sync maturin develop --release                                   # the bixverse wheel
cd gpu && uv run --no-sync maturin develop --release && cd ..               # the GPU wheel (add --features mlx on Apple Silicon with mlx-c)
uv run pytest tests -q
uv run ruff check . && uv run ruff format --check .
uv run ty check
uv run python dev/gen_skill_api_index.py                                     # after changing a public name or docstring summary
uv sync --group dev --group vignettes && uv run --no-sync python dev/vignettes.py check
```

CI (`python-test.yml`) runs Python 3.11 and 3.13 with the `sparse`, `torch`, `mlx`, `jax`, `embed` and `plots` extras, and no GPU wheel. The docs site is `python/mkdocs.yml`, styled by the shared bixverse stylesheet from `bixverse/.github`.

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands back numpy arrays and polars frames. No numerics in Python outside `bixverse.nn`.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency, a lower crate of this workspace or one of the sister crates (`ann-search-rs`, `cubecl-utils-rs`, `edge-rs`, `manifolds-rs`, `cnv-sc-rs`, `bonsai-rs`) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`, no builder for a struct with three fields. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Do not check the same thing in Python, R and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including the sister crates (local checkouts under `~/repos/shared`, or `~/.cargo/registry`), or ask. If a file is truncated or the task is unclear, ask.
- `pub` Rust items and public Python names may be used by other packages (the `bixverse` and `bixverse.gpu` R packages, the Python wheels). Ask before removing them.
- Do not touch `README.md`, `CHANGELOG.md` or `NEWS.md` unless asked. If a change alters behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Do not name a bottleneck before the stages are timed. Reference values from R or Python come from running them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `bench: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.
