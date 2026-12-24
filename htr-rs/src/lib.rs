//! Handwritten text recognition organ.
//!
//! The page pipeline is: text-line detection -> line crop/deskew -> a small
//! TrOCR ONNX recognition model (tract) -> Unigram tokenizer decode -> beam
//! search with per-token confidence -> confusion/language correction -> page
//! merge. Every stage is deterministic and runs locally; nothing here reads a
//! benchmark answer.

pub mod correct;
pub mod decode;
pub mod ffi;
pub mod lines;
pub mod model;
pub mod page;
pub mod tokenizer;

pub use model::{HtrModel, ModelConfig};
pub use page::{recognize_page, HtrLine, HtrPage};
