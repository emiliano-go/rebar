//! C ABI so the Python decoder loop can keep its grammar, cache and proposal
//! parsing while the per-byte arithmetic happens here.
//!
//! The handle owns the KV window, the tile bank and the delta-rule memories, so
//! one `rb_step` per byte replaces one full torch call ladder per byte.

mod codec;
pub mod copy;
#[cfg(feature = "cross-fusion")]
pub mod cross_fusion;
pub mod engram;
pub mod fusion;
pub mod injection;
pub mod model;
pub mod prefix_cache;
pub mod weight;

pub const VOCAB: usize = model::VOCAB;
/// Bumped when a caller-visible entry point or its contract changes.
pub const ABI_VERSION: u32 = 7;

mod abi_core;
mod abi_fusion;
mod abi_handle;
mod abi_inject;
mod abi_mask;
mod abi_prefix;
mod abi_sample;

pub use abi_core::*;
pub use abi_fusion::*;
pub use abi_handle::*;
pub use abi_inject::*;
pub use abi_mask::*;
pub use abi_prefix::*;
pub use abi_sample::*;

#[cfg(test)]
mod abi_tests;
#[cfg(test)]
mod abi_tests_more;
