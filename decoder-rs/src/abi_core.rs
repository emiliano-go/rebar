use crate::{model, ABI_VERSION, VOCAB};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::model::Decoder;

#[no_mangle]
pub extern "C" fn rb_vocab() -> u32 {
    VOCAB as u32
}

/// The C ABI this library serves. Callers feature-detect new entry points
/// instead of assuming a rebuild happened.
#[no_mangle]
pub extern "C" fn rb_abi_version() -> u32 {
    ABI_VERSION
}

/// Open a weights dump. Returns null and prints why if it cannot.
#[no_mangle]
pub extern "C" fn rb_open(path: *const c_char) -> *mut Decoder {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let p = unsafe { CStr::from_ptr(path) }
        .to_string_lossy()
        .to_string();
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

pub(crate) fn step_common(
    d: *mut Decoder,
    tokens: *const u16,
    n: usize,
    out: *mut f32,
    all_logits: bool,
) -> i32 {
    if d.is_null() {
        return 1;
    }
    let dec = unsafe { &mut *d };
    // Validate before forming slices: from_raw_parts over an undersized or
    // misaligned buffer is UB, and a call longer than one band can never
    // succeed.
    if tokens.is_null()
        || out.is_null()
        || n == 0
        || n > dec.cfg.band
        || (tokens as usize) % std::mem::align_of::<u16>() != 0
        || (out as usize) % std::mem::align_of::<f32>() != 0
    {
        return 1;
    }
    let out_len = if all_logits {
        match n.checked_mul(VOCAB) {
            Some(len) => len,
            None => return 1,
        }
    } else {
        VOCAB
    };
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let dst = unsafe { std::slice::from_raw_parts_mut(out, out_len) };
    match catch_unwind(AssertUnwindSafe(|| dec.step_into(input, all_logits, dst))) {
        Ok(()) => 0,
        Err(_) => return 2,
    }
}

/// Advance `n` bytes (1..=band) and write the last position's logits to `out`.
/// Returns 0 on success, 1 on a null, empty or oversized call, 2 if the forward panicked
/// (a byte outside the vocabulary or a call crossing a band/tile edge).
#[no_mangle]
pub extern "C" fn rb_step(d: *mut Decoder, tokens: *const u16, n: usize, out: *mut f32) -> i32 {
    step_common(d, tokens, n, out, false)
}

/// Advance `n` bytes and write every position's logits: `n * 260` floats,
/// row-major by position. Same argument checks and error codes as `rb_step`,
/// and the same band/tile edge enforcement.
#[no_mangle]
pub extern "C" fn rb_step_all(d: *mut Decoder, tokens: *const u16, n: usize, out: *mut f32) -> i32 {
    step_common(d, tokens, n, out, true)
}

/// Advance a whole prompt of any length and write the last position's logits
/// to `out`.
///
/// [`rb_step`] takes at most one band, so a caller that wants a batched prefill
/// has to reproduce the band/tile split itself - and a benchmark that instead
/// steps one byte at a time measures its own loop, not the port. This entry
/// point owns that split: the segments and their order are the ones a Python
/// stepper makes, so logits and decoder state are identical to the equivalent
/// sequence of `rb_step` calls. Returns 0 on success, 1 on null, empty or
/// misaligned arguments, 2 if the forward panicked.
#[no_mangle]
pub extern "C" fn rb_prefill(d: *mut Decoder, tokens: *const u16, n: usize, out: *mut f32) -> i32 {
    if d.is_null()
        || tokens.is_null()
        || out.is_null()
        || n == 0
        || (tokens as usize) % std::mem::align_of::<u16>() != 0
        || (out as usize) % std::mem::align_of::<f32>() != 0
    {
        return 1;
    }
    let dec = unsafe { &mut *d };
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let dst = unsafe { std::slice::from_raw_parts_mut(out, VOCAB) };
    match catch_unwind(AssertUnwindSafe(|| dec.prefill_into(input, dst))) {
        Ok(()) => 0,
        Err(_) => 2,
    }
}

/// [`rb_prefill`] followed by the mask-aware greedy pick of [`rb_step_pick`].
///
/// The whole prompt is consumed with a batched prefill and the pick reads the
/// last position's row, so a constrained decode pays the band-split cost once
/// for its prompt instead of once per band. `mask` has the same meaning as in
/// `rb_step_pick` (null allows every token). Returns 0 on success, 1 on bad
/// arguments or a mask that allows nothing, 2 if the forward panicked.
#[no_mangle]
pub extern "C" fn rb_prefill_pick(
    d: *mut Decoder,
    tokens: *const u16,
    n: usize,
    mask: *const u8,
    out_tok: *mut u16,
    out_logprob: *mut f32,
) -> i32 {
    if d.is_null()
        || tokens.is_null()
        || out_tok.is_null()
        || n == 0
        || (tokens as usize) % std::mem::align_of::<u16>() != 0
        || (out_tok as usize) % std::mem::align_of::<u16>() != 0
        || (!out_logprob.is_null() && (out_logprob as usize) % std::mem::align_of::<f32>() != 0)
    {
        return 1;
    }
    let dec = unsafe { &mut *d };
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let mask_slice = if mask.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask, VOCAB) })
    };
    if let Some(m) = mask_slice {
        if !m.iter().any(|&b| b != 0) {
            return 1;
        }
    }
    let mut logits = [0f32; VOCAB];
    match catch_unwind(AssertUnwindSafe(|| dec.prefill_into(input, &mut logits))) {
        Ok(()) => {}
        Err(_) => return 2,
    }
    let (tok, lp) = model::pick_token(&logits, mask_slice);
    unsafe {
        *out_tok = tok as u16;
        if !out_logprob.is_null() {
            *out_logprob = lp;
        }
    }
    0
}

/// Advance `n` bytes, then greedily pick the best allowed token and its
/// log-softmax probability.
///
/// `mask` is optional: null means every token is allowed, otherwise it points
/// at 260 bytes where a non-zero entry allows that token. A mask that allows
/// nothing is refused with 1 before the decoder advances. Ties keep the first
/// maximum, like Python's `argmax`. `out_tok` is required; `out_logprob` may be
/// null. Returns 0 on success, 1 on bad arguments, 2 if the forward panicked.
#[no_mangle]
pub extern "C" fn rb_step_pick(
    d: *mut Decoder,
    tokens: *const u16,
    n: usize,
    mask: *const u8,
    out_tok: *mut u16,
    out_logprob: *mut f32,
) -> i32 {
    if d.is_null() {
        return 1;
    }
    let dec = unsafe { &mut *d };
    if tokens.is_null()
        || out_tok.is_null()
        || n == 0
        || n > dec.cfg.band
        || (tokens as usize) % std::mem::align_of::<u16>() != 0
        || (out_tok as usize) % std::mem::align_of::<u16>() != 0
        || (!out_logprob.is_null() && (out_logprob as usize) % std::mem::align_of::<f32>() != 0)
    {
        return 1;
    }
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let mask_slice = if mask.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask, VOCAB) })
    };
    if let Some(m) = mask_slice {
        if !m.iter().any(|&b| b != 0) {
            return 1;
        }
    }
    let mut logits = [0f32; VOCAB];
    match catch_unwind(AssertUnwindSafe(|| {
        dec.step_into(input, false, &mut logits)
    })) {
        Ok(()) => {}
        Err(_) => return 2,
    }
    let (tok, lp) = model::pick_token(&logits, mask_slice);
    unsafe {
        *out_tok = tok as u16;
        if !out_logprob.is_null() {
            *out_logprob = lp;
        }
    }
    0
}

/// Advance `n` bytes like [`rb_step_pick`], and also write narration
/// telemetry: `out_trace` must point at `4 * n` floats, laid out per position
/// as `[copy weight, source position, source mass, confidence]`.
///
/// Copy weight is `1 - sigmoid(pointer gate)`, source position and mass are
/// the argmax of the pointer attention row and its probability (first wins on
/// ties), and confidence is the probability of the picked token. The pick and
/// the confidence use `mask` on the last position; earlier positions use the
/// unmasked argmax, because a mask describes the next byte only. The source
/// position is an f32 index, exact below 2^24 like the decoder's other f32
/// indices.
///
/// Returns 0 on success, 1 on bad arguments or a model with no active pointer
/// head, 2 if the forward panicked.
#[no_mangle]
pub extern "C" fn rb_step_pick_trace(
    d: *mut Decoder,
    tokens: *const u16,
    n: usize,
    mask: *const u8,
    out_tok: *mut u16,
    out_logprob: *mut f32,
    out_trace: *mut f32,
) -> i32 {
    if d.is_null() {
        return 1;
    }
    let dec = unsafe { &mut *d };
    if tokens.is_null()
        || out_tok.is_null()
        || out_trace.is_null()
        || n == 0
        || n > dec.cfg.band
        || (tokens as usize) % std::mem::align_of::<u16>() != 0
        || (out_tok as usize) % std::mem::align_of::<u16>() != 0
        || (out_trace as usize) % std::mem::align_of::<f32>() != 0
        || (!out_logprob.is_null() && (out_logprob as usize) % std::mem::align_of::<f32>() != 0)
    {
        return 1;
    }
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let mask_slice = if mask.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask, VOCAB) })
    };
    if let Some(m) = mask_slice {
        if !m.iter().any(|&b| b != 0) {
            return 1;
        }
    }
    // Refuse before advancing: an error that has already moved the decoder
    // would leave the caller narrating a byte it never picked.
    if !dec.pointer_active() {
        return 1;
    }
    let mut logits = vec![0f32; n * VOCAB];
    let trace = match catch_unwind(AssertUnwindSafe(|| {
        dec.step_into_traced(input, true, &mut logits)
    })) {
        Ok(t) => t,
        Err(_) => return 2,
    };
    if trace.len() != 3 * n {
        return 2;
    }
    for i in 0..n {
        let row = &logits[i * VOCAB..(i + 1) * VOCAB];
        let last = i + 1 == n;
        let (tok, lp) = model::pick_token(row, if last { mask_slice } else { None });
        let base = i * 4;
        unsafe {
            *out_trace.add(base) = trace[i * 3];
            *out_trace.add(base + 1) = trace[i * 3 + 1];
            *out_trace.add(base + 2) = trace[i * 3 + 2];
            *out_trace.add(base + 3) = lp.exp();
        }
        if last {
            unsafe {
                *out_tok = tok as u16;
                if !out_logprob.is_null() {
                    *out_logprob = lp;
                }
            }
        }
    }
    0
}
