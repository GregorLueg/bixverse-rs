//! Various helpers to transfer between Rust and R via the rextendr interface

use extendr_api::prelude::*;
use faer::{Mat, MatRef};
use num_traits::NumCast;
use rayon::prelude::*;
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use std::collections::{BTreeMap, HashMap};
use std::ops::{Add, Mul};

use crate::prelude::*;
use faer_entity::SimpleEntity;

#[cfg(feature = "single-cell")]
use bixverse_rs::single_cell::sc_analysis::vision::SignatureGenes;

//////////////////
// Type aliases //
//////////////////

/// Type alias for a double nested HashMap
pub type NestedHashMap = FxHashMap<String, FxHashMap<String, FxHashSet<String>>>;

/// Type alias for double nested BtreeMap
pub type NestedBtreeMap = BTreeMap<String, BTreeMap<String, FxHashSet<String>>>;

////////////
// Consts //
////////////

/// Largest count [r_list_count] accepts.
///
/// `2^53` is where `f64` stops being able to tell consecutive integers apart,
/// so past it the "is this a whole number" test stops meaning anything.
const MAX_R_COUNT: f64 = 9_007_199_254_740_992.0;

/// Largest index R's own sparse matrices can hold.
///
/// `dgCMatrix` stores `i` and `p` as INTSXP, so R cannot represent a pointer at
/// or above `2^31 - 1` whatever this crate's `u32` / `u64` buffers manage. Truncating
/// silently hands R negative column pointers, so the writer refuses instead.
const MAX_R_SPARSE_INDEX: u32 = i32::MAX as u32;

/// Minimum buffer length before the parsers switch to Rayon.
///
/// Below this the cost of splitting the work exceeds the scan itself.
/// Single-cell count matrices sit five orders of magnitude above the threshold,
/// so it only guards the small-matrix and unit-test paths. 64 Ki elements is a
/// few pages per thread on a typical 16-thread machine.
const PARALLEL_PARSE_THRESHOLD: usize = 1 << 16;

/// Elements per Rayon task in the buffer fills.
///
/// 32 Ki elements is 256 KiB of f64 output: big enough that the split cost
/// vanishes, small enough that a 10 M element buffer still spreads over every
/// thread and a tall, thin matrix parallelises within its columns.
const FILL_CHUNK: usize = 1 << 15;

/// Output columns per task in the transposing fill of a matrix whose columns
/// are not contiguous. Eight f64 is one 64-byte line per source row read; a
/// sweep over 4 to 128 on M1 Max (2000 x 10000) stayed within run-to-run noise.
const TRANSPOSE_TILE: usize = 8;

/////////////
// Helpers //
/////////////

/// Check that a parsed sparse structure is internally consistent.
///
/// The minor-axis bound on `indices` is not re-checked here: [r_index_buffer]
/// enforces it during the cast, and a second scan was half the parse time.
///
/// ### Params
///
/// * `indptr` - Row (CSR) or column (CSC) pointers.
/// * `indices` - Column (CSR) or row (CSC) indices.
/// * `nnz` - Length of the data buffer.
/// * `shape` - `(nrow, ncol)`.
/// * `cs_type` - Which of the two orientations the buffers describe.
///
/// ### Returns
///
/// Nothing on success, or an error naming the violated invariant.
fn validate_sparse_layout(
    indptr: &[u64],
    indices: &[u32],
    nnz: usize,
    shape: (usize, usize),
    cs_type: CompressedSparseFormat,
) -> Result<(), RErrors> {
    let major = match cs_type {
        CompressedSparseFormat::Csr => shape.0,
        CompressedSparseFormat::Csc => shape.1,
    };

    if indices.len() != nnz {
        return Err(RErrors::RListParse(
            "indices and data must have the same length",
        ));
    }
    if indptr.len() != major + 1 {
        return Err(RErrors::RListParse(
            "indptr length must be the major dimension plus one",
        ));
    }
    if indptr.windows(2).any(|w| w[0] > w[1]) {
        return Err(RErrors::RListParse("indptr must be non-decreasing"));
    }
    // `indptr` is non-empty here: `major + 1 >= 1`.
    if indptr[indptr.len() - 1] != nnz as u64 {
        return Err(RErrors::RListParse(
            "the last indptr entry must equal the number of stored values",
        ));
    }
    Ok(())
}

/// Map `src` element-wise into `dst`, stopping at the first error.
///
/// Writes into a preallocated buffer, which is either R memory or a zeroed
/// `Vec`. That matters: rayon's `collect` into a `Result<Vec<_>, _>` goes
/// through `while_some`, loses the exact length, and ends up concatenating
/// per-thread `Vec`s, i.e. a second copy of the whole buffer.
///
/// Parallel above [PARALLEL_PARSE_THRESHOLD].
///
/// ### Params
///
/// * `dst` - Destination, same length as `src`.
/// * `src` - Source buffer.
/// * `f` - Per-element conversion.
///
/// ### Returns
///
/// Nothing on success, or the first error `f` returned.
fn try_map_into<S, D, E, F>(dst: &mut [D], src: &[S], f: F) -> Result<(), E>
where
    S: Copy + Sync,
    D: Send,
    E: Send,
    F: Fn(S) -> Result<D, E> + Sync,
{
    debug_assert_eq!(dst.len(), src.len());
    let fill = |(d, s): (&mut [D], &[S])| {
        d.iter_mut().zip(s).try_for_each(|(d, &s)| {
            *d = f(s)?;
            Ok(())
        })
    };

    if src.len() >= PARALLEL_PARSE_THRESHOLD {
        dst.par_chunks_mut(FILL_CHUNK)
            .zip(src.par_chunks(FILL_CHUNK))
            .try_for_each(fill)
    } else {
        fill((dst, src))
    }
}

/// Write a faer matrix into a flat column-major buffer, converting on the way.
///
/// Two paths. When every column of `x` is contiguous (an owned `Mat` or a
/// column slice of one) the buffer is filled in flat [FILL_CHUNK] runs, so a
/// tall matrix with two columns parallelises as well as a wide one. Otherwise
/// (a transposed or row-major view) each task owns [TRANSPOSE_TILE] output
/// columns and walks the source rows in order.
///
/// The destination is plain memory; no R API is touched, so the Rayon threads
/// are safe even when `dst` lives in an R vector.
///
/// ### Params
///
/// * `dst` - Column-major destination of length `nrows * ncols`.
/// * `x` - Source matrix, any strides.
/// * `f` - Per-element conversion.
pub(crate) fn fill_column_major<S, D, F>(dst: &mut [D], x: MatRef<S>, f: F)
where
    S: Copy + Sync,
    D: Send,
    F: Fn(S) -> D + Sync,
{
    let (nrow, ncol) = (x.nrows(), x.ncols());
    debug_assert_eq!(dst.len(), nrow * ncol);
    if nrow == 0 || ncol == 0 {
        return;
    }
    let parallel = dst.len() >= PARALLEL_PARSE_THRESHOLD;

    if x.row_stride() == 1 {
        let fill = |(c, chunk): (usize, &mut [D])| {
            let mut flat = c * FILL_CHUNK;
            let mut rest = chunk;
            while !rest.is_empty() {
                let (i, j) = (flat % nrow, flat / nrow);
                let len = (nrow - i).min(rest.len());
                let src = x
                    .col(j)
                    .try_as_col_major()
                    .expect("row stride is 1")
                    .as_slice();
                let (head, tail) = rest.split_at_mut(len);
                head.iter_mut()
                    .zip(&src[i..i + len])
                    .for_each(|(d, &s)| *d = f(s));
                rest = tail;
                flat += len;
            }
        };
        if parallel {
            dst.par_chunks_mut(FILL_CHUNK).enumerate().for_each(fill);
        } else {
            dst.chunks_mut(FILL_CHUNK).enumerate().for_each(fill);
        }
    } else {
        let fill = |(b, block): (usize, &mut [D])| {
            let j0 = b * TRANSPOSE_TILE;
            let width = block.len() / nrow;
            for i in 0..nrow {
                let row = x.row(i).subcols(j0, width);
                match row.try_as_row_major() {
                    Some(row) => {
                        for (jj, &v) in row.as_slice().iter().enumerate() {
                            block[jj * nrow + i] = f(v);
                        }
                    }
                    None => {
                        for jj in 0..width {
                            block[jj * nrow + i] = f(row[jj]);
                        }
                    }
                }
            }
        };
        if parallel {
            dst.par_chunks_mut(nrow * TRANSPOSE_TILE)
                .enumerate()
                .for_each(fill);
        } else {
            dst.chunks_mut(nrow * TRANSPOSE_TILE)
                .enumerate()
                .for_each(fill);
        }
    }
}

/// Allocate an uninitialised R vector.
///
/// `Doubles::new` and friends zero-fill sequentially first, which is a wasted
/// pass when every element is about to be overwritten.
///
/// ### Params
///
/// * `rtype` - `Rtype::Doubles` or `Rtype::Integers`.
/// * `len` - Number of elements.
///
/// ### Returns
///
/// The protected, uninitialised vector. Callers must write every element.
fn alloc_r_vector(rtype: Rtype, len: usize) -> Robj {
    Robj::alloc_vector(extendr_api::rtype_to_sxp(rtype), len)
}

////////////
// Errors //
////////////

/// Error handling for named numeric conversion
#[derive(Debug)]
pub enum NamedVecError {
    /// Not numeric error
    NotNumeric,
    /// No Names provided error
    NoNames,
    /// Missing values in the data error
    MissingValues,
}

impl std::fmt::Display for NamedVecError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            NamedVecError::NotNumeric => write!(f, "Input is not a numeric vector"),
            NamedVecError::NoNames => write!(f, "Vector has no names attribute"),
            NamedVecError::MissingValues => write!(f, "Vector contains missing values"),
        }
    }
}

impl std::error::Error for NamedVecError {}

impl From<NamedVecError> for extendr_api::Error {
    fn from(err: NamedVecError) -> Self {
        extendr_api::Error::Other(err.to_string())
    }
}

///////////
// Lists //
///////////

/// Flatten a named R list into a name-keyed map, rejecting unnamed lists.
///
/// extendr's `TryFrom<List> for HashMap<&str, Robj>` is infallible and falls
/// back to a names vector of `NA` when the list carries no names attribute. The
/// whole list then collapses onto a single `"NA"` key, every lookup misses, and
/// a parameter block silently resolves to its defaults. `do.call(f,
/// unname(params))` is the realistic way into that, so it is checked here once
/// rather than at each of the four dozen call sites.
///
/// An empty list is allowed through: `names(list())` is `NULL` in R, and an
/// empty parameter block genuinely does mean "take every default".
///
/// ### Params
///
/// * `r_list` - The R list to flatten.
///
/// ### Returns
///
/// The name-keyed map, or an error when a non-empty list has no names.
pub fn r_list_to_map<'a>(r_list: List) -> extendr_api::Result<HashMap<&'a str, Robj>> {
    if !r_list.is_empty() && r_list.names().is_none() {
        return Err(Error::Other(
            "The parameter list has no names; did an `unname()` slip in?".to_string(),
        ));
    }
    r_list.try_into()
}

/// Read a count-like parameter out of a flattened R list.
///
/// R writes `10` as a double and only `10L` as an integer, and extendr's
/// `as_integer()` matches INTSXP alone without coercing. A caller writing
/// `list(knn = 50)` therefore hands over a double that the plain accessor drops
/// on the floor, and the default runs instead. This accepts either storage mode
/// as long as the value is a whole number.
///
/// Missing keys, `NULL` and `NA` all read as absent, so the caller's default
/// applies. Values > min are accepted and give more fine grained control if
/// a `0` value is allowed.
///
/// ### Params
///
/// * `params` - Parsed R list contents, already flattened to a map.
/// * `key` - The list element to read.
/// * `min` - Minimum value.
///
/// ### Returns
///
/// `Some(count)` when the key holds a positive whole number, `None` when it is
/// absent or `NA`, or an error naming the key.
fn r_list_bounded_count(
    params: &HashMap<&str, Robj>,
    key: &str,
    min: usize,
) -> extendr_api::Result<Option<usize>> {
    let Some(value) = params.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }

    let raw = if let Some(v) = value.as_integer() {
        if v == i32::MIN {
            return Ok(None);
        }
        v as f64
    } else if let Some(v) = value.as_real() {
        if v.is_nan() {
            return Ok(None);
        }
        v
    } else {
        return Err(Error::Other(format!(
            "'{key}' must be a single number, got something else"
        )));
    };

    if raw < min as f64 || raw.fract() != 0.0 || raw > MAX_R_COUNT {
        return Err(Error::Other(format!(
            "'{key}' must be a whole number >= {min}, got {raw}"
        )));
    }

    Ok(Some(raw as usize))
}

/// Read a count-like parameter out of a flattened R list.
///
/// R writes `10` as a double and only `10L` as an integer, and extendr's
/// `as_integer()` matches INTSXP alone without coercing. A caller writing
/// `list(knn = 50)` therefore hands over a double that the plain accessor drops
/// on the floor, and the default runs instead. This accepts either storage mode
/// as long as the value is a whole number.
///
/// Missing keys, `NULL` and `NA` all read as absent, so the caller's default
/// applies. Anything present but unusable (zero, negative, fractional, or the
/// wrong type entirely) is an error rather than a silent fallback: a typo and a
/// deliberate omission should not resolve to the same run. If you want zero
/// to pass through, use [r_list_count_allow_zero].
///
/// ### Params
///
/// * `params` - Parsed R list contents, already flattened to a map.
/// * `key` - The list element to read.
///
/// ### Returns
///
/// `Some(count)` when the key holds a positive whole number, `None` when it is
/// absent or `NA`, or an error naming the key.
pub fn r_list_count(params: &HashMap<&str, Robj>, key: &str) -> extendr_api::Result<Option<usize>> {
    r_list_bounded_count(params, key, 1)
}

/// As [r_list_count], but admits `0`, which several callers use as a
/// "derive it from the data" sentinel.
///
/// ### Params
///
/// * `params` - Parsed R list contents, already flattened to a map.
/// * `key` - The list element to read.
///
/// ### Returns
///
/// `Some(count)` when the key holds a positive whole number or zero, `None`
/// when it is absent or `NA`, or an error naming the key.
pub fn r_list_count_allow_zero(
    params: &HashMap<&str, Robj>,
    key: &str,
) -> extendr_api::Result<Option<usize>> {
    r_list_bounded_count(params, key, 0)
}

/// Read a numeric parameter out of a flattened R list.
///
/// The real-valued sibling of [r_list_count], and it exists for the same
/// reason: extendr's `as_real()` matches REALSXP alone and does not coerce, so
/// a caller writing `list(theta = 100L)` hands over an integer that the plain
/// accessor drops on the floor, and the default silently runs instead. R's own
/// idiom makes that easy to write, and several `params_*()` wrappers in the
/// downstream package do exactly this.
///
/// Missing keys, `NULL` and `NA` all read as absent, so the caller's default
/// applies. `Inf` is a legitimate value here (the Poisson limit of an
/// overdispersion, an open end of a clipping range) and passes through. Anything
/// present but not a single number is an error rather than a silent fallback.
///
/// ### Params
///
/// * `params` - Parsed R list contents, already flattened to a map.
/// * `key` - The list element to read.
///
/// ### Returns
///
/// `Some(value)` when the key holds a single number, `None` when it is absent,
/// `NULL` or `NA`, or an error naming the key.
pub fn r_list_real(params: &HashMap<&str, Robj>, key: &str) -> extendr_api::Result<Option<f64>> {
    let Some(value) = params.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }

    if let Some(v) = value.as_integer() {
        // extendr surfaces R's integer `NA` as `i32::MIN`.
        if v == i32::MIN {
            return Ok(None);
        }
        return Ok(Some(v as f64));
    }

    if let Some(v) = value.as_real() {
        if v.is_nan() {
            return Ok(None);
        }
        return Ok(Some(v));
    }

    // `as_real` rejects a length-1 `NA_real_` outright, so distinguish that
    // from a genuinely wrong type rather than calling it an error.
    if let Some(slice) = value.as_real_slice()
        && slice.len() == 1
    {
        return Ok(None);
    }

    Err(Error::Other(format!(
        "'{key}' must be a single number, got something else"
    )))
}

/// Read a required numeric field out of a flattened R list.
///
/// For deserialising a fitted model rather than a parameter set. There is no
/// default to fall back on: a model reassembled with a silently substituted
/// scalar produces plausible-looking numbers that are wrong throughout, so both
/// a missing key and a wrong type are errors.
///
/// ### Params
///
/// * `params` - Parsed R list contents, already flattened to a map.
/// * `key` - The list element to read.
/// * `what` - What is being deserialised, for the error message.
///
/// ### Returns
///
/// The value, or an error naming the field.
pub fn r_list_required_real(
    params: &HashMap<&str, Robj>,
    key: &str,
    what: &str,
) -> extendr_api::Result<f64> {
    if !params.contains_key(key) {
        return Err(Error::Other(format!("{what} is missing '{key}'")));
    }
    r_list_real(params, key)?
        .ok_or_else(|| Error::Other(format!("{what} field '{key}' is not a single number")))
}

/// Transforms a Robj List into a Hashmap
///
/// This function assumes that the R list contains string vector!
///
/// ### Params
///
/// * `r_list` - R list that has names and contains string vectors.
///
/// ### Returns
///
/// A HashMap with as keys the names of the list and values the string vectors.
pub fn r_list_to_hashmap(r_list: List) -> extendr_api::Result<FxHashMap<String, Vec<String>>> {
    let mut result = FxHashMap::with_capacity_and_hasher(r_list.len(), FxBuildHasher);

    for (n, s) in r_list {
        let s_vec = s.as_string_vector().ok_or_else(|| {
            Error::Other(format!(
                "Failed to convert value for key '{}' to string vector",
                n
            ))
        })?;
        result.insert(n.to_string(), s_vec);
    }

    Ok(result)
}

/// Transforms a Robj List into a Hashmap with HashSet values
///
/// This function assumes that the R list contains string vector!
///
/// ### Params
///
/// * `r_list` - R list that has names and contains string vectors.
///
/// ### Returns
///
/// A HashMap with as keys the names of the list and values as HashSets.
pub fn r_list_to_hashmap_set(
    r_list: List,
) -> extendr_api::Result<FxHashMap<String, FxHashSet<String>>> {
    let mut result = FxHashMap::with_capacity_and_hasher(r_list.len(), FxBuildHasher);

    for (n, s) in r_list {
        let s_vec = s.as_string_vector().ok_or_else(|| {
            Error::Other(format!(
                "Failed to convert value for key '{}' to string vector",
                n
            ))
        })?;
        let mut s_hash = FxHashSet::with_capacity_and_hasher(s_vec.len(), FxBuildHasher);
        for item in s_vec {
            s_hash.insert(item);
        }
        result.insert(n.to_string(), s_hash);
    }

    Ok(result)
}

/// Transforms an Robj nested list into a nested HashMap containing further HashMap
///
/// A helper that generates a nested HashMap from a nested R list.
///
/// ### Params
///
/// * `r_nested_list` - A named R list that contains named lists with String vectors.
///
/// ### Returns
///
/// Returns a `NestedHashMap`
#[allow(dead_code)]
pub fn r_nested_list_to_nested_hashmap(r_nested_list: List) -> extendr_api::Result<NestedHashMap> {
    let mut result = FxHashMap::with_capacity_and_hasher(r_nested_list.len(), FxBuildHasher);
    for (n, obj) in r_nested_list {
        let inner_list = obj.as_list().ok_or_else(|| {
            Error::Other(format!("Failed to convert value for key '{}' to list", n))
        })?;
        let inner_hashmap = r_list_to_hashmap_set(inner_list)?;
        result.insert(n.to_string(), inner_hashmap);
    }
    Ok(result)
}

/// Transforms an R list to a vector of HashSets
///
/// ### Params
///
/// * `r_list` - A named R list that contains named lists with String vectors.
///
/// ### Returns
///
/// Returns a Vector of FxHashSets
pub fn r_list_to_hash_vec(r_list: List) -> extendr_api::Result<Vec<FxHashSet<String>>> {
    let mut res = Vec::with_capacity(r_list.len());
    for (n, s) in r_list {
        let s_vec = s.as_string_vector().ok_or_else(|| {
            Error::Other(format!(
                "Failed to convert value for key '{}' to string vector",
                n
            ))
        })?;
        let mut s_hash = FxHashSet::with_capacity_and_hasher(s_vec.len(), FxBuildHasher);
        for item in s_vec {
            s_hash.insert(item);
        }
        res.push(s_hash)
    }

    Ok(res)
}

/// Transform a Robj List into a BTreeMap with the values as HashSet
///
/// Use where ordering of the values matters as the HashMaps have non-deterministic
/// ordering
///
/// ### Params
///
/// * `r_list` - R list that has names and contains string vectors.
///
/// ### Returns
///
/// A BTreeMap with as keys the names of the list and values as HashSets.
pub fn r_list_to_btree_set(
    r_list: List,
) -> extendr_api::Result<BTreeMap<String, FxHashSet<String>>> {
    let mut result = BTreeMap::new();
    for (n, s) in r_list {
        let s_vec = s.as_string_vector().ok_or_else(|| {
            Error::Other(format!(
                "Failed to convert value for key '{}' to string vector",
                n
            ))
        })?;
        let mut s_hash = FxHashSet::with_capacity_and_hasher(s_vec.len(), FxBuildHasher);
        for item in s_vec {
            s_hash.insert(item);
        }
        result.insert(n.to_string(), s_hash);
    }
    Ok(result)
}

/// Transform an Robj nested list into a nested BtreeMap
///
/// A helper that generates a nested BTreeMap from a nested R list.
///
/// ### Params
///
/// * `r_nested_list` - A named R list that contains named lists with String vectors.
///
/// ### Returns
///
/// Returns a `NestedBtreeMap`
pub fn r_nested_list_to_btree_nest(r_nested_list: List) -> extendr_api::Result<NestedBtreeMap> {
    let mut result = BTreeMap::new();

    for (n, obj) in r_nested_list {
        let inner_list = obj.as_list().ok_or_else(|| {
            Error::Other(format!("Failed to convert value for key '{}' to list", n))
        })?;
        let inner_tree = r_list_to_btree_set(inner_list)?;
        result.insert(n.to_string(), inner_tree);
    }

    Ok(result)
}

/////////////
// Vectors //
/////////////

/// Type alias for named numeric vectors
///
/// ### Fields
///
/// * `0` The names of the vector
/// * `1` The values of the vector
pub type NamedNumericVec = (Vec<String>, Vec<f64>);

/// Transforms a Robj List into an array of String arrays.
///
/// ### Params
///
/// * `r_list` - R list that has names and contains string vectors.
///
/// ### Returns
///
/// A vector of vectors with Strings
pub fn r_list_to_str_vec(r_list: List) -> extendr_api::Result<Vec<Vec<String>>> {
    let mut result = Vec::with_capacity(r_list.len());

    for (n, s) in r_list.into_iter() {
        let s_vec = s.as_string_vector().ok_or_else(|| {
            Error::Other(format!(
                "Failed to convert value to string vector at key '{}'",
                n
            ))
        })?;
        result.push(s_vec);
    }

    Ok(result)
}

/// Get the names and numeric values from a named R vector
///
/// ### Params
///
/// * `named_vec` - Robj that represents a named numeric in R
///
/// ### Returns
///
/// The `NamedNumericVec` type alias, or [NamedVecError::MissingValues] when any
/// entry is `NA` or `NaN`. Both arrive as a NaN payload and would otherwise
/// propagate into whatever statistic consumes the vector, surfacing much later
/// with no provenance.
pub fn r_named_vec_data(named_vec: Robj) -> extendr_api::Result<NamedNumericVec> {
    let values = named_vec
        .as_real_vector()
        .ok_or(NamedVecError::NotNumeric)?;

    if values.iter().any(|v| v.is_nan()) {
        return Err(NamedVecError::MissingValues.into());
    }

    let names_attr = named_vec.names().ok_or(NamedVecError::NoNames)?;

    // Reading the CHARSXPs goes through the R API and stays on this thread; the
    // `String` allocations, which are the larger half, do not.
    let names: Vec<&str> = names_attr.collect();
    let names: Vec<String> = if names.len() >= PARALLEL_PARSE_THRESHOLD {
        names.par_iter().map(|s| s.to_string()).collect()
    } else {
        names.iter().map(|s| s.to_string()).collect()
    };

    Ok((names, values))
}

//////////////
// Matrices //
//////////////

/// Transform an R matrix to a Faer one
///
/// ### Params
///
/// * `x` - The R matrix to transform into a faer MatRef (with `f64`)
///
/// ### Returns
///
/// The faer `MatRef` from the original R matrix.
pub fn r_matrix_to_faer<T>(x: &RMatrix<T>) -> MatRef<'_, T>
where
    T: Copy + Clone,
    extendr_api::Robj: for<'a> extendr_api::AsTypedSlice<'a, T>,
{
    let ncol = x.ncols();
    let nrow = x.nrows();
    let data = x.data();
    MatRef::from_column_major_slice(data, nrow, ncol)
}

/// Transform an R matrix into a nested vector of booleans
///
/// ### Params
///
/// * `x` - The R matrix to transform into a vector of vectors with booleans
///
/// ### Returns
///
/// The nested vector with the outer vector representing the columns.
pub fn r_matrix_to_vec_bool(x: &RMatrix<Rbool>) -> Vec<Vec<bool>> {
    let ncol = x.ncols();
    let nrow = x.nrows();
    let data = x.data();

    (0..ncol)
        .map(|j| (0..nrow).map(|i| data[i + j * nrow].to_bool()).collect())
        .collect()
}

/// Transform a faer into an R matrix
///
/// ### Params
///
/// * `x` - faer `MatRef` matrix to transform into an R matrix
///
/// ###
///
/// The R matrix based on the faer matrix.
pub fn faer_to_r_matrix<T>(x: MatRef<T>) -> extendr_api::RArray<T::RType, 2>
where
    T: FaerRType,
{
    T::to_r_matrix(x)
}

/// Transform an R matrix into a f32 one
///
/// ### Params
///
/// * `x` - R matrix with f64.
///
/// ### Returns
///
/// A faer Mat with f32
pub fn r_matrix_to_faer_fp32(x: &RMatrix<f64>) -> Mat<f32> {
    let src = r_matrix_to_faer(x);
    let (nrow, ncol) = (src.nrows(), src.ncols());
    let mut out = Mat::<f32>::zeros(nrow, ncol);
    if nrow == 0 || ncol == 0 {
        return out;
    }

    // Tiles of about FILL_CHUNK elements: several short columns per task, or a
    // row block of one tall column, so both a 2000-row and a 10 M-row matrix
    // spread over every thread.
    let width = (FILL_CHUNK / nrow).max(1);
    let height = nrow.min(FILL_CHUNK);
    let fill = |(d, s): (faer::MatMut<f32>, MatRef<f64>)| {
        for (d, s) in d.col_iter_mut().zip(s.col_iter()) {
            let s = s
                .try_as_col_major()
                .expect("R matrices are dense")
                .as_slice();
            d.try_as_col_major_mut()
                .expect("Mat columns are contiguous")
                .as_slice_mut()
                .iter_mut()
                .zip(s)
                .for_each(|(d, &s)| *d = s as f32);
        }
    };
    if nrow * ncol >= PARALLEL_PARSE_THRESHOLD {
        out.par_col_chunks_mut(width)
            .zip(src.par_col_chunks(width))
            .for_each(|(d, s)| {
                d.par_row_chunks_mut(height)
                    .zip(s.par_row_chunks(height))
                    .for_each(fill)
            });
    } else {
        fill((out.as_mut(), src));
    }
    out
}

/// Transform a [CompressedSparseData2] into an R list
///
/// ### Params
///
/// * `sparse` - The compressed sparse structure to export.
///
/// ### Returns
///
/// R list with the following slots, or an error when the index buffers cannot
/// be represented in R:
/// * `data` - The values, as a double vector
/// * `indptr` - The row (CSR) or column (CSC) pointers, as an integer vector
/// * `indices` - The column (CSR) or row (CSC) indices, as an integer vector
/// * `nrow` - Number of rows, as an integer
/// * `ncol` - Number of columns, as an integer
/// * `cs_type` - `"csr"` or `"csc"`
///
/// The key names are exactly the ones [list_to_sparse_matrix] reads, so a list
/// survives a round trip through both.
pub fn sparse_data_to_list<T>(sparse: CompressedSparseData2<T>) -> Result<List, RErrors>
where
    T: Into<Robj> + Copy + Default + Into<f64> + Sync + Add + PartialEq + Mul,
{
    let mut data = alloc_r_vector(Rtype::Doubles, sparse.data.len());
    try_map_into(
        data.as_real_slice_mut().expect("allocated as doubles"),
        &sparse.data,
        |v| Ok::<f64, RErrors>(v.into()),
    )?;
    let indptr = index_buffer_to_r(
        &sparse.indptr,
        "indptr exceeds what R's integer vectors can hold",
    )?;
    let indices = index_buffer_to_r(
        &sparse.indices,
        "indices exceed what R's integer vectors can hold",
    )?;
    let nrow = i32::try_from(sparse.shape.0)
        .map_err(|_| RErrors::RListParse("nrow exceeds what R can represent"))?;
    let ncol = i32::try_from(sparse.shape.1)
        .map_err(|_| RErrors::RListParse("ncol exceeds what R can represent"))?;
    let cs_type = match sparse.cs_type {
        CompressedSparseFormat::Csr => "csr",
        CompressedSparseFormat::Csc => "csc",
    };

    Ok(list!(
        data = data,
        indptr = indptr,
        indices = indices,
        nrow = nrow,
        ncol = ncol,
        cs_type = cs_type.to_string()
    ))
}

/// Read a matrix dimension from an R list slot.
///
/// Accepts an integer or a whole, non-negative double, because R writes `5` as
/// a double and only `5L` as an integer. Zero is legal: a sparse matrix may
/// have no rows or no columns. `NA_integer_` arrives as [i32::MIN] and
/// `NA_real_` as `NaN`, so both are rejected by the range and finiteness
/// checks.
///
/// ### Params
///
/// * `value` - The list element, if present.
/// * `message` - Error message naming the offending slot.
///
/// ### Returns
///
/// The dimension as a `usize`, or an error when the slot is missing, of the wrong
/// type, negative, fractional or `NA`.
fn r_dimension(value: Option<&Robj>, message: &'static str) -> Result<usize, RErrors> {
    let value = value.ok_or(RErrors::RListParse(message))?;
    let dimension = value
        .as_integer()
        .map(<f64 as From<i32>>::from)
        .or_else(|| value.as_real())
        .ok_or(RErrors::RListParse(message))?;
    if !dimension.is_finite() || dimension < 0.0 || dimension.fract() != 0.0 {
        return Err(RErrors::RListParse(message));
    }
    Ok(dimension as usize)
}

/// Parse an R integer vector into a sparse index buffer.
///
/// Fuses three passes that were previously separate: the `NA`/negative scan,
/// the widening cast into the internal index type, and the upper-bound check
/// that [validate_sparse_layout] would otherwise perform on a second traversal.
/// On a 354 M non-zero matrix each avoided pass is a gigabyte of memory traffic.
///
/// `NA_integer_` is [i32::MIN], so the `TryFrom` into an unsigned index type
/// rejects it along with genuine negatives; no separate `NA` test is needed.
///
/// Parallel above [PARALLEL_PARSE_THRESHOLD] via [try_map_into].
///
/// ### Params
///
/// * `value` - The list element, if present.
/// * `exclusive_bound` - Every entry must be strictly below this. `ncol` for the
///   `indices` of a CSR matrix, `nrow` for CSC, and `nnz + 1` for `indptr`.
/// * `missing` - Error message for a missing or non-integer slot.
/// * `invalid` - Error message for `NA`, negative or out-of-bounds entries.
///
/// ### Returns
///
/// The buffer in the internal index type, in R's original order.
fn r_index_buffer<I>(
    value: Option<&Robj>,
    exclusive_bound: usize,
    missing: &'static str,
    invalid: &'static str,
) -> Result<Vec<I>, RErrors>
where
    I: TryFrom<i32> + Default + Clone + Send,
{
    let slice = value
        .and_then(|v| v.as_integer_slice())
        .ok_or(RErrors::RListParse(missing))?;

    #[inline(always)]
    fn convert<I>(x: i32, exclusive_bound: usize, invalid: &'static str) -> Result<I, RErrors>
    where
        I: TryFrom<i32>,
    {
        let index = I::try_from(x).map_err(|_| RErrors::RListParse(invalid))?;
        // `x` is non-negative at this point, so the cast cannot wrap.
        if (x as usize) >= exclusive_bound {
            return Err(RErrors::RListParse(invalid));
        }
        Ok(index)
    }

    let mut buffer = vec![I::default(); slice.len()];
    try_map_into(&mut buffer, slice, |x| convert(x, exclusive_bound, invalid))?;
    Ok(buffer)
}

/// Parse an R double vector into the generic value buffer.
///
/// Preallocates and, above [PARALLEL_PARSE_THRESHOLD], parses in parallel via
/// [try_map_into]. The
/// per-element [NumCast] check is a branch the compiler cannot elide for a
/// generic `T`; it is retained because narrowing to `f32` for single-cell data
/// genuinely can overflow and a silent `inf` is worse than an error.
///
/// ### Params
///
/// * `value` - The list element, if present.
/// * `missing` - Error message for a missing or non-double slot.
/// * `out_of_range` - Error message for a value `T` cannot represent.
///
/// ### Returns
///
/// The values as `Vec<T>`, in R's original order.
fn r_value_buffer<T>(
    value: Option<&Robj>,
    missing: &'static str,
    out_of_range: &'static str,
) -> Result<Vec<T>, RErrors>
where
    T: NumCast + Default + Clone + Send,
{
    let slice = value
        .and_then(|v| v.as_real_slice())
        .ok_or(RErrors::RListParse(missing))?;

    let mut buffer = vec![T::default(); slice.len()];
    try_map_into(&mut buffer, slice, |x| {
        T::from(x).ok_or(RErrors::RListParse(out_of_range))
    })?;
    Ok(buffer)
}

/// Narrow an `indptr` (`u64`) or `indices` (`u32`) buffer into a fresh R
/// integer vector.
///
/// Fuses the bounds check into the cast and writes straight into R memory.
///
/// ### Params
///
/// * `buffer` - The `indptr` or `indices` buffer.
/// * `message` - Error message naming the offending slot.
///
/// ### Returns
///
/// The R integer vector, or an error when any entry is past
/// [MAX_R_SPARSE_INDEX].
fn index_buffer_to_r<X>(buffer: &[X], message: &'static str) -> Result<Robj, RErrors>
where
    X: Copy + Sync + Into<u64>,
{
    let mut out = alloc_r_vector(Rtype::Integers, buffer.len());
    try_map_into(
        out.as_integer_slice_mut().expect("allocated as integers"),
        buffer,
        |x| {
            let x: u64 = x.into();
            if x > MAX_R_SPARSE_INDEX as u64 {
                return Err(RErrors::RListParse(message));
            }
            Ok(x as i32)
        },
    )?;
    Ok(out)
}

/// Transform an R list storing CSR/C data into a [CompressedSparseData2].
///
/// The key names are exactly the ones [sparse_data_to_list] writes, so a list
/// survives a round trip through both. `nrow` and `ncol` are accepted as either
/// an integer or a whole double, because R writes `5` as a double and only `5L`
/// as an integer.
///
/// Slots are read in dependency order rather than declaration order: the
/// dimensions and `cs_type` come first, so the index parsers know the bound
/// each buffer has to respect and can validate during the cast instead of on a
/// second traversal. All three large buffers are read straight from R's memory
/// via zero-copy slices, converted once, and allocated once.
///
/// ### Params
///
/// * `r_list` - R list holding `indptr`, `indices`, `data`, `nrow`, `ncol` and
///   `cs_type`.
/// * `populate_data_2` - Boolean. If set to `true`, the data will also be
///   copied into `data_2` of the [CompressedSparseData2].
///
/// ### Returns
///
/// The [CompressedSparseData2].
pub fn list_to_sparse_matrix<T>(
    r_list: List,
    populate_data_2: bool,
) -> Result<CompressedSparseData2<T>, RErrors>
where
    T: Clone + Default + NumCast + Send,
{
    if !r_list.is_empty() && r_list.names().is_none() {
        return Err(RErrors::RListParse("not a named list"));
    }
    let r_data: HashMap<&str, Robj> = r_list
        .try_into()
        .map_err(|_| RErrors::RListParse("not a named list"))?;

    let nrow = r_dimension(
        r_data.get("nrow"),
        "nrow missing or not a non-negative whole number",
    )?;
    let ncol = r_dimension(
        r_data.get("ncol"),
        "ncol missing or not a non-negative whole number",
    )?;
    let cs_type = r_data
        .get("cs_type")
        .and_then(|v| v.as_str())
        .and_then(parse_compressed_sparse_format)
        .ok_or(RErrors::RListParse(
            "cs_type missing or not one of 'csr' / 'csc'",
        ))?;

    let data: Vec<T> = r_value_buffer(
        r_data.get("data"),
        "data missing or not double",
        "data value out of range",
    )?;

    // `indptr` addresses positions in `data`, so it may equal nnz but not exceed
    // it; `indices` addresses the minor axis, whichever that is for this layout.
    let indptr: Vec<u64> = r_index_buffer(
        r_data.get("indptr"),
        data.len() + 1,
        "indptr missing or not integer",
        "indptr holds NA, negative or out-of-range values",
    )?;
    let minor_dimension = match cs_type {
        CompressedSparseFormat::Csr => ncol,
        CompressedSparseFormat::Csc => nrow,
    };
    let indices: Vec<u32> = r_index_buffer(
        r_data.get("indices"),
        minor_dimension,
        "indices missing or not integer",
        "indices hold NA, negative or out-of-range values",
    )?;

    validate_sparse_layout(&indptr, &indices, data.len(), (nrow, ncol), cs_type)?;

    let data_2 = if populate_data_2 {
        Some(data.clone())
    } else {
        None
    };

    Ok(CompressedSparseData2 {
        data,
        indices,
        indptr,
        cs_type,
        data_2,
        shape: (nrow, ncol),
    })
}

/// Bridge between faer matrix types and R matrix types.
///
/// Defines how to convert faer matrices to R-compatible arrays.
pub trait FaerRType: SimpleEntity + Copy + Clone + 'static {
    /// Type definition to allow R conversion
    type RType: Copy + Clone;

    /// Transform an faer matrix (f32/f64) into an R matrix (f64)
    fn to_r_matrix(x: faer::MatRef<Self>) -> extendr_api::RArray<Self::RType, 2>;
}

impl FaerRType for f64 {
    type RType = f64;
    fn to_r_matrix(x: faer::MatRef<Self>) -> extendr_api::RArray<Self, 2> {
        let mut out = RMatrix::new(x.nrows(), x.ncols());
        fill_column_major(out.data_mut(), x, |v| v);
        out
    }
}

impl FaerRType for i32 {
    type RType = i32;
    fn to_r_matrix(x: faer::MatRef<Self>) -> extendr_api::RArray<Self, 2> {
        let mut out = RMatrix::new(x.nrows(), x.ncols());
        fill_column_major(out.data_mut(), x, |v| v);
        out
    }
}

impl FaerRType for f32 {
    type RType = f64;
    fn to_r_matrix(x: faer::MatRef<Self>) -> extendr_api::RArray<f64, 2> {
        let mut out = RMatrix::new(x.nrows(), x.ncols());
        fill_column_major(out.data_mut(), x, |v| v as f64);
        out
    }
}

/// Trait to transform errors directly into extendr results
pub trait IntoExtendrErr<T> {
    /// Transforms itself into an extendr_api::Result and transforms any errors
    /// in doing so.
    fn to_extendr(self) -> extendr_api::Result<T>;
}

impl<T, E: std::fmt::Display> IntoExtendrErr<T> for std::result::Result<T, E> {
    fn to_extendr(self) -> extendr_api::Result<T> {
        self.map_err(|e| extendr_api::Error::Other(e.to_string()))
    }
}

/// Helper function to transform an R gene set list to `Vec<SignatureGenes>`
///
/// ### Params
///
/// * `gs_list` - Initial R list with the gene sets for VISION
///
/// ### Returns
///
/// The vector of SignatureGenes
#[cfg(feature = "single-cell")]
pub fn r_list_to_sig_genes(gs_list: List) -> extendr_api::Result<Vec<SignatureGenes>> {
    let mut gene_signatures: Vec<SignatureGenes> = Vec::with_capacity(gs_list.len());

    for i in 0..gs_list.len() {
        let r_obj = gs_list.elt(i)?;
        let gs_list_i = r_obj.as_list().ok_or_else(|| {
            extendr_api::Error::from(
                "The lists in the gs_list could not be converted. Please check!",
            )
        })?;
        gene_signatures.push(SignatureGenes::from_r_list(gs_list_i)?);
    }

    Ok(gene_signatures)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// A well-formed CSR layout has to pass untouched.
    #[test]
    fn test_validate_sparse_layout_accepts_a_sound_csr() {
        // 3x4 CSR with two entries in row 0 and one in row 2.
        let indptr = [0u64, 2, 2, 3];
        let indices = [1u32, 3, 0];

        assert!(
            validate_sparse_layout(&indptr, &indices, 3, (3, 4), CompressedSparseFormat::Csr)
                .is_ok()
        );
    }

    /// The format flag picks the major axis: one valid CSC, the same buffers a broken CSR.
    #[test]
    fn test_validate_sparse_layout_reads_csc_the_other_way_round() {
        // The same buffers describe a 4x3 CSC: the major axis is the column
        // count and the indices are row indices.
        let indptr = [0u64, 2, 2, 3];
        let indices = [1u32, 3, 0];

        assert!(
            validate_sparse_layout(&indptr, &indices, 3, (4, 3), CompressedSparseFormat::Csc)
                .is_ok()
        );
        // As a CSR the same buffers want three rows, so a 4x3 shape has the
        // pointer length wrong.
        assert!(
            validate_sparse_layout(&indptr, &indices, 3, (4, 3), CompressedSparseFormat::Csr)
                .is_err()
        );
    }

    /// Each malformed layout must be refused on its own, not just the first.
    #[test]
    fn test_validate_sparse_layout_catches_each_fault() {
        // indices and data disagree.
        assert!(
            validate_sparse_layout(
                &[0u64, 2],
                &[0u32, 1],
                1,
                (1, 2),
                CompressedSparseFormat::Csr
            )
            .is_err()
        );
        // indptr the wrong length for the row count.
        assert!(
            validate_sparse_layout(&[0u64, 1], &[0u32], 1, (3, 2), CompressedSparseFormat::Csr)
                .is_err()
        );
        // Non-monotonic pointers: the Rust range comes out empty and the row is
        // silently skipped.
        assert!(
            validate_sparse_layout(
                &[0u64, 5, 2, 7],
                &[0u32; 7],
                7,
                (3, 3),
                CompressedSparseFormat::Csr
            )
            .is_err()
        );
        // The last pointer must account for every stored value.
        assert!(
            validate_sparse_layout(
                &[0u64, 1, 1],
                &[0u32, 1],
                2,
                (2, 2),
                CompressedSparseFormat::Csr
            )
            .is_err()
        );
    }

    /// An empty matrix is a legal layout, so the guards must not reject it.
    #[test]
    fn test_validate_sparse_layout_accepts_an_empty_matrix() {
        assert!(
            validate_sparse_layout(&[0u64], &[], 0, (0, 0), CompressedSparseFormat::Csr).is_ok()
        );
    }
}
