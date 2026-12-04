//! Re-exports for `use bixverse_sparse::prelude::*`.

pub use crate::errors::SparseErrors;
pub use crate::sparse::{
    CompressedSparseData2, CompressedSparseFormat, SparseAxis, indptr_to_u32,
    parse_compressed_sparse_format, thread_chunks,
};
pub use crate::traits::{BixverseNumeric, VecIndexCast};
