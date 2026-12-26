//! REBAR web CPU runtime: Rust-only MiniLM SQuAD2 reader and T5-small verbose
//! answer generator. No torch, no transformers, no Python in the hot path.

pub mod bert;
pub mod spm;
pub mod t5;
pub mod wp;
