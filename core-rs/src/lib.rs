//! Fast paths for rebar's Python hot loops (ctypes FFI, mirroring
//! decoder-rs). First module: spanselect candidate enumeration
//! (organ/spanselect.py `candidates`) - the any-kind enumeration is
//! O(widths x positions) of pure Python loop work; word/digits kinds
//! were already run-based in Python and are replicated here so one
//! call covers every kind with identical semantics.
//!
//! Input is codepoints (u32 array): for a str source the caller passes
//! its characters; for a bytes source the byte values. `ascii_only`
//! selects the classification domain exactly as the Python helpers do
//! (bytes `_alnum` is ASCII [0-9A-Za-z]; str `_alnum` is Unicode-aware;
//! digits are ASCII for the helper and Unicode-Nd for the regex path
//! the Python digits branch uses on str - approximated here by
//! char::is_numeric for the non-ASCII domain).
//! Output is a flat [start, end, start, end, ...] codepoint-index
//! buffer the caller slices its own source with (and dedupes).


mod bind;
mod callplan;
mod reason;
mod head;

mod catalogue;
mod spanselect;
mod text;

pub use catalogue::*;
pub use spanselect::*;
pub use text::*;
pub(crate) use text::text_lens_to_total;

#[cfg(test)]
mod cat_tests;
