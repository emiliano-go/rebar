//! C ABI for the Rust `CallGrammar` (see `call_grammar.rs`).
//!
//! Python (`model/call_grammar_rust.py`) builds one handle per request and
//! then asks for a blocked-token mask once per decode step. The vocabulary is
//! passed once at construction as a UTF-8 blob plus offsets; the grammar spec
//! is a compact little-endian blob:
//!
//! ```text
//! "CG1\0"            u32 magic
//! u32 version        == 1
//! u32 flags          bit0 allow_none, bit1 allow_exact_names
//! u32 n_tools
//!   string name
//!   u32 n_params
//!     string name
//!     u8 kind         0 any, 1 literal, 2 number, 3 string
//!     u8 required
//!     u32 n_literals
//!       string literal
//! string query_text
//! ```
//!
//! `string` is `u32 byte_len` followed by that many UTF-8 bytes. Literal sets
//! and value kinds are computed by the Python reference, so schema semantics
//! have one owner; Rust only runs the FSM.

use std::os::raw::c_uchar;
use std::slice;

use crate::call_grammar::{CallGrammar, Param, Tool, ValueKind};

const SPEC_MAGIC: &[u8; 4] = b"CG1\0";
const SPEC_VERSION: u32 = 1;

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.buf.len() {
            return None;
        }
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Some(out)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        let b = self.take(4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        String::from_utf8(b.to_vec()).ok()
    }

    fn done(&self) -> bool {
        self.pos == self.buf.len()
    }
}

fn parse_spec(spec: &[u8]) -> Option<(Vec<Tool>, bool, bool, String)> {
    let mut r = Reader::new(spec);
    if r.take(4)? != SPEC_MAGIC {
        return None;
    }
    if r.u32()? != SPEC_VERSION {
        return None;
    }
    let flags = r.u32()?;
    let n_tools = r.u32()? as usize;
    let mut tools = Vec::with_capacity(n_tools.min(1 << 16));
    for _ in 0..n_tools {
        let name = r.string()?;
        let n_params = r.u32()? as usize;
        let mut params = Vec::with_capacity(n_params.min(1 << 16));
        for _ in 0..n_params {
            let pname = r.string()?;
            let kind = ValueKind::from_u8(r.u8()?)?;
            let required = r.u8()? != 0;
            let n_lits = r.u32()? as usize;
            let mut literals = Vec::with_capacity(n_lits.min(1 << 16));
            for _ in 0..n_lits {
                literals.push(r.string()?);
            }
            params.push(Param {
                name: pname,
                kind,
                literals,
                required,
            });
        }
        tools.push(Tool { name, params });
    }
    let query_text = r.string()?;
    if !r.done() {
        return None;
    }
    Some((tools, flags & 1 != 0, flags & 2 != 0, query_text))
}

fn parse_pieces(blob: &[u8], offsets: &[u32]) -> Option<Vec<String>> {
    if offsets.is_empty() {
        return None;
    }
    let count = offsets.len() - 1;
    let mut pieces = Vec::with_capacity(count);
    for i in 0..count {
        let a = offsets[i] as usize;
        let b = offsets[i + 1] as usize;
        if a > b || b > blob.len() {
            return None;
        }
        pieces.push(std::str::from_utf8(&blob[a..b]).ok()?.to_string());
    }
    Some(pieces)
}

/// Build a grammar handle. Returns null on bad pointers or a malformed
/// vocabulary/spec blob. `eos_token_id` may be negative for "no EOS".
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_new(
    pieces_blob: *const c_uchar,
    pieces_len: usize,
    piece_offsets: *const u32,
    piece_count: usize,
    spec: *const c_uchar,
    spec_len: usize,
    eos_token_id: i64,
) -> *mut CallGrammar {
    if pieces_blob.is_null() || piece_offsets.is_null() || spec.is_null() || piece_count == 0 {
        return std::ptr::null_mut();
    }
    let Some(offset_len) = piece_count.checked_add(1) else {
        return std::ptr::null_mut();
    };
    let blob = slice::from_raw_parts(pieces_blob, pieces_len);
    let offsets = slice::from_raw_parts(piece_offsets, offset_len);
    let spec_bytes = slice::from_raw_parts(spec, spec_len);
    let Some(pieces) = parse_pieces(blob, offsets) else {
        return std::ptr::null_mut();
    };
    let Some((tools, allow_none, allow_exact_names, query_text)) = parse_spec(spec_bytes) else {
        return std::ptr::null_mut();
    };
    let eos = if eos_token_id >= 0 {
        Some(eos_token_id as usize)
    } else {
        None
    };
    Box::into_raw(Box::new(CallGrammar::new(
        pieces,
        tools,
        allow_none,
        allow_exact_names,
        &query_text,
        eos,
    )))
}

/// Release a grammar handle. Null is a no-op.
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_free(g: *mut CallGrammar) {
    if !g.is_null() {
        drop(Box::from_raw(g));
    }
}

/// Reset to `EXPECT_CALL_OR_NONE`. Returns 0, or 1 for a null handle.
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_reset(g: *mut CallGrammar) -> i32 {
    if g.is_null() {
        return 1;
    }
    (*g).reset();
    0
}

/// Fill `out[0..vocab]` with 1 for blocked tokens, 0 for allowed ones.
/// `eos_token_id < 0` uses the EOS stored at construction. Returns 0, or 1 on
/// a null handle or a short output buffer.
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_blocked_mask(
    g: *const CallGrammar,
    eos_token_id: i64,
    out: *mut c_uchar,
    out_len: usize,
) -> i32 {
    if g.is_null() || out.is_null() {
        return 1;
    }
    let grammar = &*g;
    let v = grammar.vocab_size();
    if out_len < v {
        return 1;
    }
    let buf = slice::from_raw_parts_mut(out, out_len);
    grammar.blocked_mask(eos_token_id, buf);
    0
}

/// Consume one generated token. Returns 0, or 1 for a null handle.
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_advance(g: *mut CallGrammar, token_id: u32) -> i32 {
    if g.is_null() {
        return 1;
    }
    (*g).advance(token_id as usize);
    0
}

/// 1 when the grammar reached a terminal state (`<none>` or a closed call
/// block), 0 otherwise.
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_complete(g: *const CallGrammar) -> i32 {
    if g.is_null() {
        return 0;
    }
    i32::from((*g).is_complete())
}

/// Public phase index (0..4), or 255 for a null handle.
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_phase(g: *const CallGrammar) -> u32 {
    if g.is_null() {
        return 255;
    }
    (*g).phase_index()
}

/// Vocabulary size of the handle, 0 for null.
#[no_mangle]
pub unsafe extern "C" fn rb_grammar_vocab(g: *const CallGrammar) -> u32 {
    if g.is_null() {
        return 0;
    }
    (*g).vocab_size() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::call_grammar::Phase;

    fn put_string(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn tiny_spec() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(SPEC_MAGIC);
        out.extend_from_slice(&SPEC_VERSION.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes()); // allow_none | exact names
        out.extend_from_slice(&1u32.to_le_bytes()); // one tool
        put_string(&mut out, "fn");
        out.extend_from_slice(&1u32.to_le_bytes()); // one param
        put_string(&mut out, "arg");
        out.push(ValueKind::Number as u8);
        out.push(1); // required
        out.extend_from_slice(&0u32.to_le_bytes()); // no literals
        put_string(&mut out, "42");
        out
    }

    #[test]
    fn abi_round_trip_masks_and_advances() {
        let pieces = ["<call>", "@0", "(", "arg", "=", "42", ")", "</call>"];
        let mut blob = Vec::new();
        let mut offsets = vec![0u32];
        for p in pieces {
            blob.extend_from_slice(p.as_bytes());
            offsets.push(blob.len() as u32);
        }
        let spec = tiny_spec();
        unsafe {
            let g = rb_grammar_new(
                blob.as_ptr(),
                blob.len(),
                offsets.as_ptr(),
                pieces.len(),
                spec.as_ptr(),
                spec.len(),
                7,
            );
            assert!(!g.is_null());
            assert_eq!(rb_grammar_vocab(g), pieces.len() as u32);
            assert_eq!(rb_grammar_phase(g), 0);
            let mut mask = vec![0u8; pieces.len()];
            assert_eq!(rb_grammar_blocked_mask(g, -1, mask.as_mut_ptr(), mask.len()), 0);
            // Only "<call>" and "<none>"-ish starts; EOS is blocked.
            assert_eq!(mask[0], 0);
            assert_eq!(mask[7], 1);
            assert_eq!(rb_grammar_advance(g, 0), 0);
            assert_eq!(rb_grammar_blocked_mask(g, -1, mask.as_mut_ptr(), mask.len()), 0);
            assert_eq!(mask[1], 0); // @0
            assert_eq!(rb_grammar_advance(g, 1), 0);
            assert_eq!(rb_grammar_advance(g, 2), 0);
            assert_eq!(rb_grammar_phase(g), 2);
            assert_eq!(rb_grammar_complete(g), 0);
            assert_eq!(rb_grammar_reset(g), 0);
            assert_eq!((*g).state_phase(), Phase::Start);
            rb_grammar_free(g);
        }
    }

    #[test]
    fn malformed_spec_is_rejected() {
        let pieces = ["a"];
        let blob = b"a";
        let offsets = [0u32, 1];
        let spec = b"nope";
        unsafe {
            let g = rb_grammar_new(
                blob.as_ptr(),
                blob.len(),
                offsets.as_ptr(),
                pieces.len(),
                spec.as_ptr(),
                spec.len(),
                0,
            );
            assert!(g.is_null());
        }
    }
}
