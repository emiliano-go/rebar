//! cert-ret: certified, budgeted retrieval over an external memory store.
//!
//! The store keeps a shadow (low-bit) copy of every key with its stored error
//! norm, a bounding-volume tree, and a certified branch-and-bound search. A
//! search returns the exact answer plus a certificate: every item it did not
//! score is provably below the returned threshold.

pub mod packing;
pub mod search;
pub mod shadow;
pub mod tree;
