//! C ABI for the 150M serving stack: Cactus CQ kernels, the pointer-copy
//! generative head, the vision CQ encoder and the schema call grammar.
//!
//! Each `abi_*` module exposes the `rb_*` entry points the Python organ loads
//! through `ctypes` (`organ/cq_core_backend.py`, `organ/pointer_copy_runtime.py`,
//! `organ/vision_cq_runtime.py`).

pub mod cq;
pub mod cq_encoder;
pub mod call_grammar;
pub mod graph_encoder;
pub mod pcg_decoder;
pub mod rbcq;
pub mod vision_cq;
pub mod writer_decoder;
pub mod writer_grammar;
pub mod writer_graph;

/// Bumped when a caller-visible entry point or its contract changes.
pub const ABI_VERSION: u32 = 9;

mod abi_cq;
mod abi_grammar;
mod abi_pcg;
mod abi_vision;
mod abi_writer;

pub use abi_cq::*;
pub use abi_grammar::*;
pub use abi_pcg::*;
pub use abi_vision::*;
pub use abi_writer::*;
