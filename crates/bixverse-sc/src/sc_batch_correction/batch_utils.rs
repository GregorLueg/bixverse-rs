//! Utilies for batch correction methods that are shared

use ann_search_rs::*;
use faer::{Mat, MatRef};
use rayon::prelude::*;

use crate::prelude::*;

/// Rows per block when accumulating row norms
const NORM_ROW_BLOCK: usize = 4096;

/// Apply cosine normalisation (L2 normalisation) to each row
///
/// Normalizes each row (cell) to unit L2 norm. Rows with near-zero norm
/// are left as zeros to avoid division by zero.
///
/// ### Params
///
/// * `mat` - The matrix on which to apply the Cosine normalisation per row
///
/// ### Returns
///
/// Per row L2-normalised data
pub fn cosine_normalise(mat: &Mat<f32>) -> Mat<f32> {
    let nrows = mat.nrows();
    let ncols = mat.ncols();

    // sum of squares per row, walking each column contiguously
    let mut norms = vec![0.0f32; nrows];
    norms
        .par_chunks_mut(NORM_ROW_BLOCK)
        .enumerate()
        .for_each(|(block, acc)| {
            let lo = block * NORM_ROW_BLOCK;
            for col in 0..ncols {
                for (i, a) in acc.iter_mut().enumerate() {
                    let v = mat[(lo + i, col)];
                    *a += v * v;
                }
            }
            acc.iter_mut().for_each(|a| *a = a.sqrt());
        });

    let mut out = Mat::<f32>::zeros(nrows, ncols);
    par_for_each_col_mut(&mut out, |col, dst| {
        for (row, d) in dst.iter_mut().enumerate() {
            let norm = norms[row];
            *d = if norm > 1e-8 {
                mat[(row, col)] / norm
            } else {
                0.0 // Zero-norm row stays zero
            };
        }
    });
    out
}

/// Run `f` on every column of `mat` in parallel.
///
/// ### Params
///
/// * `mat` - Matrix whose columns are filled in place
/// * `f` - Called as `f(col_index, column_slice)`
pub(crate) fn par_for_each_col_mut<F>(mat: &mut Mat<f32>, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    mat.as_mut()
        .par_col_chunks_mut(1)
        .enumerate()
        .for_each(|(j, col)| {
            f(
                j,
                col.col_mut(0)
                    .try_as_col_major_mut()
                    .expect("owned Mat columns are contiguous")
                    .as_slice_mut(),
            )
        });
}

/// Process the batch labels
///
/// Deduplicates the batch labels and returns the number of unique batches
///
/// ### Params
///
/// * `batch_labels` - The batch labels (length is n_cells)
///
/// ### Returns
///
/// A tuple of `(unique_batch_labels, n_batch_labels)`
pub fn process_batch_labels(batch_labels: &[usize]) -> (Vec<usize>, usize) {
    let unique_batches: Vec<usize> = {
        let mut batches: Vec<_> = batch_labels.to_vec();
        batches.sort_unstable();
        batches.dedup();
        batches
    };

    let n_batches = unique_batches.len();

    (unique_batches, n_batches)
}

/// Standardise a features x cells matrix per column: each cell has mean 0
/// and standard deviation 1 across features. Matches Seurat's `Standardize`
/// C++ helper used inside `RunCCA` prior to the cross-covariance step.
///
/// ### Params
///
/// * `mat` - Input matrix, `features x cells`. Not modified.
///
/// ### Returns
///
/// New matrix with the same shape, per-column standardised. Columns whose
/// standard deviation is below `1e-15` are returned as zeros (matches
/// Seurat's guard against constant columns).
pub fn standardise_per_column(mat: MatRef<f32>) -> Mat<f32> {
    let n_features = mat.nrows();
    let n_cells = mat.ncols();

    let stats: Vec<(f32, f32)> = (0..n_cells)
        .into_par_iter()
        .map(|col| {
            let mut sum = 0.0_f32;
            for row in 0..n_features {
                sum += *mat.get(row, col);
            }
            let mean = sum / n_features as f32;
            let mut ss = 0.0_f32;
            for row in 0..n_features {
                let d = *mat.get(row, col) - mean;
                ss += d * d;
            }
            let sd = (ss / (n_features as f32 - 1.0).max(1.0)).sqrt();
            (mean, sd)
        })
        .collect();

    let mut out = Mat::<f32>::zeros(n_features, n_cells);
    par_for_each_col_mut(&mut out, |col, dst| {
        let (mean, sd) = stats[col];
        for (row, d) in dst.iter_mut().enumerate() {
            *d = if sd > 1e-15 {
                (*mat.get(row, col) - mean) / sd
            } else {
                0.0
            };
        }
    });
    out
}

/// Build an index on `reference` and query `query` for the k nearest
/// neighbours. Dispatches over the [KnnSearch] backend chosen through
/// [KnnParams].
///
/// ### Params
///
/// * `query` - Query cells x features
/// * `reference` - Reference cells x features
/// * `k` - Number of neighbours
/// * `params` - kNN backend parameters
/// * `seed` - Random seed
/// * `verbose` - `0` silent, `1` normal, `2` detailed
///
/// ### Returns
///
/// `(indices, distances)` where `indices[i]` are the k nearest reference
/// neighbours of query cell `i`. The distances are true distances:
/// [`to_true_distances`] has already run.
pub fn batch_knn_search(
    query: MatRef<f32>,
    reference: MatRef<f32>,
    k: usize,
    params: &KnnParams,
    seed: usize,
    verbose: usize,
) -> ScKnnResults {
    // The index builds and queries only print at detailed verbosity here.
    let ann_verbosity = nested_verbosity(verbose);
    let knn_method: KnnSearch = parse_knn_method(&params.knn_method).unwrap_or_default();

    let (indices, dist) = match knn_method {
        KnnSearch::Hnsw => {
            let index = build_hnsw_index(
                reference,
                params.m,
                params.ef_construction,
                &params.ann_dist,
                seed,
                ann_verbosity,
            )?;
            query_hnsw_index(query, &index, k, params.ef_search, true, ann_verbosity)?
        }
        KnnSearch::Annoy => {
            let index = build_annoy_index(
                reference,
                &params.ann_dist,
                params.n_tree,
                seed,
                ann_verbosity,
            )?;
            query_annoy_index(query, &index, k, params.search_budget, true, ann_verbosity)?
        }
        // A graph-only build cannot answer a cross-query, so NNDescent
        // builds and searches the index here.
        KnnSearch::NNDescent => {
            let index = build_nndescent_index(
                reference,
                &params.ann_dist,
                params.delta,
                params.diversify_prob,
                None,
                None,
                None,
                None,
                seed,
                ann_verbosity,
            )?;
            query_nndescent_index(query, &index, k, params.epsilon, true, ann_verbosity)?
        }
        KnnSearch::Pipnn => {
            let index = build_pipnn_index(
                reference,
                Some(pipnn_params(params.pipnn_r)),
                &params.ann_dist,
                seed,
                ann_verbosity,
            )?;
            query_pipnn_index(
                query,
                &index,
                k,
                Some(params.pipnn_ef_search),
                true,
                ann_verbosity,
            )?
        }
        KnnSearch::Exhaustive => {
            let index = build_exhaustive_index(reference, &params.ann_dist, ann_verbosity);
            query_exhaustive_index(query, &index, k, true, ann_verbosity)?
        }
        KnnSearch::Ivf => {
            let index = build_ivf_index(
                reference,
                params.n_list,
                None,
                &params.ann_dist,
                seed,
                ann_verbosity,
            )?;
            query_ivf_index(query, &index, k, params.n_probe, true, ann_verbosity)?
        }
        KnnSearch::KmKnn => {
            let index = build_kmknn_index(
                reference,
                &params.ann_dist,
                params.n_list,
                None,
                seed,
                ann_verbosity,
            )?;
            query_kmknn_index(query, &index, k, true, ann_verbosity)?
        }
    };

    let mut dist = dist.expect("distances were requested from the index");
    to_true_distances(&mut dist, &params.ann_dist);

    Ok((indices, dist))
}

///////////
// Tests //
//////////

#[cfg(test)]
mod tests_batch_utils {
    use super::*;
    use approx::assert_relative_eq;

    /// Every row comes out with unit norm and its direction unchanged.
    #[test]
    fn test_cosine_normalise_basic() {
        // Regular vectors with different magnitudes
        let mat = Mat::from_fn(3, 3, |i, j| {
            match i {
                0 => [3.0, 4.0, 0.0][j], // norm = 5
                1 => [1.0, 0.0, 0.0][j], // norm = 1
                2 => [0.5, 0.5, 0.5][j], // norm = sqrt(0.75)
                _ => unreachable!(),
            }
        });

        let normalised = cosine_normalise(&mat);

        // Check all rows have unit norm
        for row in 0..3 {
            let norm: f32 = (0..3)
                .map(|col| normalised[(row, col)].powi(2))
                .sum::<f32>()
                .sqrt();
            assert_relative_eq!(norm, 1.0, epsilon = 1e-6);
        }

        // Check specific values
        assert_relative_eq!(normalised[(0, 0)], 3.0 / 5.0, epsilon = 1e-6);
        assert_relative_eq!(normalised[(0, 1)], 4.0 / 5.0, epsilon = 1e-6);
        assert_relative_eq!(normalised[(1, 0)], 1.0, epsilon = 1e-6);
    }

    /// The near-zero cutoff is strict, so a row sitting exactly on it is zeroed.
    #[test]
    fn test_cosine_normalise_near_zero_threshold() {
        // Test values right at the threshold
        let mat = Mat::from_fn(3, 3, |i, j| {
            match i {
                0 => [1e-9, 1e-9, 1e-9][j], // Below threshold (norm ≈ 1.7e-9)
                1 => [1e-7, 1e-7, 1e-7][j], // Above threshold (norm ≈ 1.7e-7)
                2 => [1e-8, 0.0, 0.0][j],   // Exactly at threshold (norm = 1e-8)
                _ => unreachable!(),
            }
        });

        let normalized = cosine_normalise(&mat);

        // Row 0: below threshold, should be zero
        for col in 0..3 {
            assert_eq!(normalized[(0, col)], 0.0);
        }

        // Row 1: above threshold, should be normalized
        let norm: f32 = (0..3)
            .map(|col| normalized[(1, col)].powi(2))
            .sum::<f32>()
            .sqrt();
        assert_relative_eq!(norm, 1.0, epsilon = 1e-4);

        // Row 2: exactly at threshold (1e-8 > 1e-8 is false), should be zero
        for col in 0..3 {
            assert_eq!(normalized[(2, col)], 0.0);
        }
    }

    /// With one column the result is the sign of each entry, and zero stays zero.
    #[test]
    fn test_cosine_normalise_single_column() {
        // Edge case: single column (scalars)
        let mat = Mat::from_fn(3, 1, |i, _| match i {
            0 => 5.0,
            1 => 0.0,
            2 => -3.0,
            _ => unreachable!(),
        });

        let normalised = cosine_normalise(&mat);

        assert_relative_eq!(normalised[(0, 0)], 1.0, epsilon = 1e-6);
        assert_eq!(normalised[(1, 0)], 0.0);
        assert_relative_eq!(normalised[(2, 0)], -1.0, epsilon = 1e-6);
    }

    /// Normal, zero, large and tiny rows all normalise correctly in one call.
    #[test]
    fn test_cosine_normalise_mixed_cases() {
        // Mix of normal, zero, and edge cases
        let mat = Mat::from_fn(5, 4, |i, j| {
            match i {
                0 => [3.0, 4.0, 0.0, 0.0][j],       // Normal
                1 => [0.0, 0.0, 0.0, 0.0][j],       // Zero
                2 => [1.0, 1.0, 1.0, 1.0][j],       // Equal values
                3 => [100.0, 200.0, 300.0, 0.0][j], // Large
                4 => [0.001, 0.002, 0.002, 0.0][j], // Small
                _ => unreachable!(),
            }
        });

        let normalised = cosine_normalise(&mat);

        // Check zero row
        for col in 0..4 {
            assert_eq!(normalised[(1, col)], 0.0);
        }

        // Check all non-zero rows have unit norm
        for row in [0, 2, 3, 4] {
            let norm: f32 = (0..4)
                .map(|col| normalised[(row, col)].powi(2))
                .sum::<f32>()
                .sqrt();
            assert_relative_eq!(norm, 1.0, epsilon = 1e-5);
        }
    }

    /// PiPNN and NNDescent answer a cross-query by searching an index: rows are
    /// reference-local, `k` long and agree with the exhaustive search. A wider
    /// PiPNN beam has to raise recall, so `pipnn_ef_search` reaches the query.
    #[test]
    fn test_batch_knn_search_cross_query_methods() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let (n_ref, n_query, dim, k) = (800usize, 200usize, 12usize, 10usize);
        // five clusters of uniform noise, four units apart on every axis
        let mut rng = StdRng::seed_from_u64(5);
        let mut point = |i: usize| -> f32 { rng.random::<f32>() + (i % 5) as f32 * 4.0 };
        let reference = Mat::<f32>::from_fn(n_ref, dim, |i, _| point(i));
        let query = Mat::<f32>::from_fn(n_query, dim, |i, _| point(i));

        let exact = KnnParams {
            knn_method: "exhaustive".to_string(),
            ..Default::default()
        };
        let (truth, truth_d) =
            batch_knn_search(query.as_ref(), reference.as_ref(), k, &exact, 42, 0).unwrap();

        // a PiPNN beam of k against a wide one shows the beam reaches the query
        let mut recalls = Vec::new();
        for (method, ef, epsilon) in [
            ("pipnn", k, None),
            ("pipnn", 128, None),
            ("nndescent", 64, None),
        ] {
            let params = KnnParams {
                knn_method: method.to_string(),
                pipnn_ef_search: ef,
                epsilon,
                ..Default::default()
            };
            let (got, got_d) =
                batch_knn_search(query.as_ref(), reference.as_ref(), k, &params, 42, 0).unwrap();

            let mut hits = 0usize;
            for (i, row) in got.iter().enumerate() {
                assert_eq!(row.len(), k, "{method}: row {i}");
                assert!(row.iter().all(|&j| j < n_ref), "{method}: row {i}");
                for (c, nb) in row.iter().enumerate() {
                    if let Some(p) = truth[i].iter().position(|t| t == nb) {
                        hits += 1;
                        assert!(
                            (got_d[i][c] - truth_d[i][p]).abs() < 1e-4,
                            "{method}: row {i}"
                        );
                    }
                }
            }
            let recall = hits as f32 / (n_query * k) as f32;
            recalls.push(recall);
        }
        assert!(
            recalls[1] > recalls[0],
            "PiPNN recall did not grow with the beam: {recalls:?}"
        );
        assert!(
            recalls[1] > 0.95,
            "PiPNN cross-query recall {:.4}",
            recalls[1]
        );
        assert!(
            recalls[2] > 0.95,
            "NNDescent cross-query recall {:.4}",
            recalls[2]
        );
    }

    /// `epsilon` reaches the NN-Descent query: on uniform 32-dimensional data
    /// an unrelaxed walk stops early and a relaxed one recovers recall.
    #[test]
    fn test_nndescent_epsilon_reaches_the_query() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};
        let (n_ref, n_query, dim, k) = (2_000usize, 200usize, 32usize, 15usize);
        let mut rng = StdRng::seed_from_u64(11);
        let reference = Mat::<f32>::from_fn(n_ref, dim, |_, _| rng.random::<f32>());
        let query = Mat::<f32>::from_fn(n_query, dim, |_, _| rng.random::<f32>());
        let exact = KnnParams {
            knn_method: "exhaustive".to_string(),
            ..Default::default()
        };
        let (truth, _) =
            batch_knn_search(query.as_ref(), reference.as_ref(), k, &exact, 42, 0).unwrap();
        let recall_at = |epsilon: f32| {
            let params = KnnParams {
                knn_method: "nndescent".to_string(),
                epsilon: Some(epsilon),
                ..Default::default()
            };
            let (got, _) =
                batch_knn_search(query.as_ref(), reference.as_ref(), k, &params, 42, 0).unwrap();
            let hits: usize = got
                .iter()
                .zip(&truth)
                .map(|(g, t)| g.iter().filter(|x| t.contains(x)).count())
                .sum();
            hits as f32 / (n_query * k) as f32
        };
        let (tight, loose) = (recall_at(0.0), recall_at(1.0));
        assert!(
            tight < loose,
            "epsilon 0: {tight:.4}, epsilon 1: {loose:.4}"
        );
    }
}
