---
name: rust-style
description: Rust coding rules for bixverse-rs, the cargo workspace behind the bixverse R and Python packages (single cell, enrichment, graph methods, matrix factorisation, ATAC) on CPU, cubecl GPU and MLX. Use this skill whenever writing, editing, or reviewing Rust code, including .rs files or any code blocks tagged as Rust. Covers error handling with thiserror, generic numeric traits, parallelism with Rayon, SIMD via BixverseSimd, GEMM via faer, cache-conscious data layouts, fused kernels, and documentation style. Apply these rules even when the user does not explicitly mention style.
---

# Rust style (bixverse-rs)

## Hard rules
- British English in documentation and comments: `normalise`, `centred`, `optimise`, `behaviour`.
- Every function, struct, enum and trait, public or private, has a doc comment with `### Params` and `### Returns` sections where they apply.
- Document fields in structures (even if private).
- Errors via `thiserror`. One enum per crate (`CoreErrors`, `MethodsErrors`, `ScDataErrors`, `ScErrors`, ...), each wrapping the ones below it. Add a variant to the lowest crate that raises it. No `Box<dyn Error>`, no `anyhow` in library code.
- Generic over the float type via `BixverseFloat` (and combinations such as `BixverseFloat + BixverseSimd`). Do not hardcode `f32` or `f64` in algorithm code if I do not ask explicitly for this when chasing performance.
- Numerical code is parallel by default via Rayon. Sequential is the exception, not the default.
- Heavy linear algebra goes through `faer` (GEMM, MatRef/MatMut, Par::Rayon for nested parallelism). `ndarray` only for HDF5 interop.
- If you see the opportunity for SIMD-accelerated code, let us add it. Specialised SIMD into specific functions (fused kernels), general SIMD into `BixverseSimd`. More on SIMD later.
- Hash maps and sets are `FxHashMap` / `FxHashSet` from `rustc_hash`, not `std::collections`.
- No `unwrap()` in library code except where invariants are documented and locally obvious. `expect()` with a message is acceptable for "this cannot fail by construction" cases.

## Error handling
One `thiserror`-derived enum per crate, sectioned by subsystem. Variants have struct fields (named, documented) rather than tuple variants when they carry context. Upper crates wrap lower ones transparently, so `?` converts upwards. Feature-gate variants belonging to optional features with `#[cfg(feature = "...")]`:

```rust
#[derive(Debug, Error)]
pub enum ScErrors {
    // -- lower crates --
    /// Propagates an error from `bixverse-core`.
    #[error(transparent)]
    Core(#[from] bixverse_core::errors::CoreErrors),

    // -- external crates --
    /// Propagates an error from `manifolds-rs`.
    #[cfg(feature = "multi-modal")]
    #[error("Error from the manifolds-rs crate: {0}")]
    ManifoldsRsError(#[from] manifolds_rs::errors::ManifoldsError),

    // -- Integration metrics --
    /// The label vector does not line up with the number of cells
    #[error("Expected {n_cells} labels, one per cell; got {n_labels}.")]
    MetricLabelLengthMismatch {
        /// Number of cells in the embedding or kNN graph
        n_cells: usize,
        /// Length of the provided label vector
        n_labels: usize,
    },
}
```

Library functions return `Result<T, CrateErrors>`, not panics, for any condition the caller could reasonably hit. Constructing a lower variant in an upper crate needs `.into()`. Where an algorithm has a GPU or MLX twin, make the seam generic over the backend's error (see `FwArgminB` in `AGENTS.md`) rather than adding a GPU variant to a CPU enum.

## Documentation
Every public or private function, struct, enum, and trait gets a doc comment. Format:

```rust
/// One-line summary.
///
/// Longer description if the behaviour is non-obvious. Mention algorithmic
/// properties (memory bounds, parallelism strategy, when the path is taken).
///
/// ### Params
///
/// * `data` - Description, including expected layout (row-major, flattened)
/// * `dim` - Description
///
/// ### Returns
///
/// Description of the returned value and its layout.
///
/// ### References
///
/// Author et al., Journal, Year (where relevant)
```

For structs use per-field `///` doc comments on the fields themselves. Internal helpers (`fn` not `pub`) also get documentations. Do not be lazy!

Cite papers in doc comments for algorithms (Korsunsky et al. for Harmony, Persad et al. for SEACells, Hänzelmann et al. for GSVA, etc.). Where a function ports an R or Python package, name the package and the version the parity fixtures were generated with.

## Parameter structs
Group related parameters into a `XxxParams` struct with `#[derive(Clone, Debug)]` (add `Copy` if all fields are `Copy`). Provide:

- `pub fn new(...) -> Self` documented constructor
- `impl Default for XxxParams` with sensible defaults
- An `Option<XxxParams>` parameter in the consuming function, resolved via `.unwrap_or_default()` or `.unwrap_or_else(...)` at the entry point

For optional fields where `None` means "auto-pick", resolve via a private `resolve_xxx` function with a documented heuristic. Keep the heuristic in one place. A rule that R and Python both need (k-means keys, Leiden keys) lives in one spec struct with a `TryFrom`; the bindings fill the spec and never re-encode the rule.

## Performance patterns

### Cache locality
- Store matrices as flat `Vec<T>` in row-major order with explicit `dim` and `n`. Index with `&data[i * dim..(i + 1) * dim]`. If column-major order would benefit the algorithm, use that one. Basically use what is the best solution for the problem.
- Reorder data physically when it improves locality for the dominant access pattern.
- Use `chunks_exact(dim)` over manual indexing when iterating row-by-row.

### Parallelism
- Rayon `par_iter`, `par_chunks`, `par_chunks_mut` everywhere parallelism makes sense.
- Be wary of thread contention however. Consider which loops make sense to parallelise and which to execute sequentially.
- `for_each_init` with a thread-local scratch buffer (e.g. `Mat<T>` for GEMM tiles) to avoid per-iteration allocation.
- Fold-reduce pattern for accumulators: thread-local accumulators, then merge in `reduce`.
- Chunk size: `(n + num_threads - 1) / num_threads.max(1)`.
- Do not assume parallel is faster. Threshold constants gate when each path activates; say in a `const` doc comment why the threshold exists (see Constants and tuning knobs).

### SIMD
- `BixverseSimd` in `bixverse_core::utils::simd` exposes the vector primitives. Use it, do not write `wide` calls or intrinsics inline. Single cell kernels that need more live in `bixverse-sc`'s `sc_utils/simd.rs`. If in doubt, ask.
- Implement the trait once for each float type; algorithm code remains generic.
- Inline hot path helpers with `#[inline]` or `#[inline(always)]` where measured.
- Check `ann-search-rs` before writing a new distance or SIMD kernel; it may already exist upstream.

### Fused kernels
- When two operations share an inner loop, fuse them. Compute argmin and bounds in the same scan, not in two passes.
- Avoid materialising intermediates when the final result needs only a reduction. Trace tricks: `||K - KBA||_F^2 = ||K||^2 - 2 tr(K^2 B A) + tr(A A^T B^T K^2 B)`.
- Never materialise `K^2` if `K @ (K @ X)` works. Document this in the function comment.

### GEMM via faer
- `MatRef::from_row_major_slice(slice, rows, cols)` for input matrices.
- `Mat::<T>::zeros(rows, cols)` or `Mat::<T>::new()` for outputs, reuse via `for_each_init`.
- `matmul(out.as_mut(), Accum::Replace, a, b.transpose(), T::one(), Par::Seq)` for tile-local kernels; `Par::Rayon(...)` only at the top of a non-parallel context.
- Outer parallelism via Rayon, inner GEMM with `Par::Seq` to avoid nested-parallel oversubscription.

### Sparse
- `CompressedSparseData2` from `bixverse-sparse` is the sparse type. Do not add another.
- Use `u32` for indices when the data fits.
- Prune-and-renormalise for FW-style algorithms where tiny values explode memory; gate behind a `pruning` param.

### Single cell memory
- Reads go through the store (`ParallelSparseReader`, `SingleCellReading`) in batches of `CELL_BATCH_SIZE`. Never load the full count matrix when a streaming pass works.
- Counts may sit in narrow integer types for memory; accumulate in `f64` where cancellation is a risk.

## Constants and tuning knobs
Define performance thresholds as `const` at module top, each with a doc comment saying why it exists and what it trades off:

```rust
/// How many cells to read in per given batch - global constant
pub const CELL_BATCH_SIZE: usize = 50_000;
```

Do not bury magic numbers in function bodies.

Say why, not where it was measured. Doc comments are read by people without the session context, so leave out dataset names, measured numbers, machines, dates and benchmark results ("829k sNN: max degree 172", "1.8x on an M1 Max"). Write the general reason instead ("kNN graphs stay far below it"). If a value is not tuned, say so plainly. Measurements belong in the chat, not the code.

## Sectioning
Section dividers as `//` boxes:

```rust
//////////////////////
// CentroidDistance //
//////////////////////

// or with hyphens for sub-sections

///////////
// Tests //
///////////
```

Module-level doc with `//!` at the top of each file describing what is inside and any non-obvious design choices. Keep it short and sweet however. Do not overword when not needed.

## Tests
Inline `#[cfg(test)] mod tests` at the bottom of each module. Use `approx::assert_relative_eq!` for floats. Test names describe the scenario. Anything slow goes behind `large-test` (asserts) or `large_scale_diagnostics` (prints only), see `AGENTS.md`. Parity fixtures are generated by scripts in `dev/`, never typed in from memory. Cover:

- Trivial inputs (single cluster, k=1)
- Edge cases (k larger than dataset, empty clusters)
- Reproducibility (same seed gives identical results)
- Path dispatch (forcing a specific code path via parameters)
- Numerical correctness against known values

## Things to refuse to write
- Algorithm code hardcoded to `f32` or `f64` instead of generic `T: BixverseFloat`. The exception to this rule are situations where memory constraints exist, think single cell. However, do consider catastrophic cancellation in these operations and when upcasting to f64 SHOULD be done.
- `Box<dyn Error>` or `anyhow` in library code
- A new error enum in a crate that already has one, or a GPU variant on a CPU error enum
- `wide` calls or SIMD intrinsics outside the `simd` modules
- `std::collections::HashMap` / `HashSet` in library code
- A dependency on a workspace sibling through an optional feature (only the two leaves, `bixverse-rs` and `bixverse-r`, may do that)
- `#[extendr]` or `extendr-api` types outside `bixverse-r`
- Materialising `K^2` (or any analogous intermediate) when `K @ (K @ X)` works
- Sequential loops over numerical work when parallel is the obvious choice
- Public items without doc comments
- Magic numbers in function bodies (use named `const`s)
- American spellings
