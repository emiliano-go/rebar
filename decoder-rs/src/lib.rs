//! C ABI so the Python decoder loop can keep its grammar, cache and proposal
//! parsing while the per-byte arithmetic happens here.
//!
//! The handle owns the KV window, the tile bank and the delta-rule memories, so
//! one `rb_step` per byte replaces one full torch call ladder per byte.

mod codec;
pub mod call_grammar;
pub mod copy;
pub mod cq;
pub mod cq_encoder;
pub mod engram;
pub mod model;
pub mod pcg_decoder;
pub mod prefix_cache;
pub mod vision_cq;
pub mod weight;

pub const VOCAB: usize = model::VOCAB;
/// Bumped when a caller-visible entry point or its contract changes.
pub const ABI_VERSION: u32 = 8;

mod abi_core;
mod abi_cq;
mod abi_grammar;
mod abi_handle;
mod abi_mask;
mod abi_pcg;
mod abi_prefix;
mod abi_sample;
mod abi_serving;
mod abi_vision;

pub use abi_core::*;
pub use abi_cq::*;
pub use abi_handle::*;
pub use abi_mask::*;
pub use abi_pcg::*;
pub use abi_prefix::*;
pub use abi_sample::*;
pub use abi_vision::*;

#[cfg(test)]
mod abi_tests;
#[cfg(test)]
mod abi_tests_more;
