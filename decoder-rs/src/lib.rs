//! C ABI so the Python decoder loop can keep its grammar, cache and proposal
//! parsing while the per-byte arithmetic happens here.
//!
//! The handle owns the KV window, the tile bank and the delta-rule memories, so
//! one `rb_step` per byte replaces one full torch call ladder per byte.

pub mod model;
pub mod weight;

use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

use model::Decoder;

pub const VOCAB: usize = model::VOCAB;

#[no_mangle]
pub extern "C" fn rb_vocab() -> u32 {
    VOCAB as u32
}

/// Open a weights dump. Returns null and prints why if it cannot.
#[no_mangle]
pub extern "C" fn rb_open(path: *const c_char) -> *mut Decoder {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let p = unsafe { CStr::from_ptr(path) }.to_string_lossy().to_string();
    match catch_unwind(|| Decoder::load(&p)) {
        Ok(Ok(d)) => Box::into_raw(Box::new(d)),
        Ok(Err(e)) => {
            eprintln!("rb_open: {e}");
            std::ptr::null_mut()
        }
        Err(_) => {
            eprintln!("rb_open: the loader panicked");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn rb_reset(d: *mut Decoder) {
    if d.is_null() {
        return;
    }
    let dec = unsafe { &mut *d };
    dec.reset();
}

#[no_mangle]
pub extern "C" fn rb_free(d: *mut Decoder) {
    if d.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(d));
    }
}

#[no_mangle]
pub extern "C" fn rb_position(d: *mut Decoder) -> u64 {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.position() as u64
}

/// The carried window in bytes. A caller that set `RB_WINDOW` can assert it got
/// what it asked for rather than discovering the difference as a mysteriously
/// truncated reach.
#[no_mangle]
pub extern "C" fn rb_window(d: *mut Decoder) -> u64 {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.window() as u64
}

/// Advance `n` bytes (1..=64) and write the last position's logits to `out`.
/// Returns 0 on success, 1 if a byte is outside the vocabulary or the call
/// would cross a tile edge, 2 if the forward panicked.
#[no_mangle]
pub extern "C" fn rb_step(d: *mut Decoder, tokens: *const u16, n: usize, out: *mut f32) -> i32 {
    if d.is_null() || tokens.is_null() || out.is_null() || n == 0 {
        return 1;
    }
    let dec = unsafe { &mut *d };
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let logits = match catch_unwind(AssertUnwindSafe(|| dec.step(input))) {
        Ok(v) => v,
        Err(_) => return 2,
    };
    let dst = unsafe { std::slice::from_raw_parts_mut(out, VOCAB) };
    dst.copy_from_slice(&logits);
    0
}
