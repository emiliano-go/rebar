//! C ABI so the Python decoder loop can keep its grammar, cache and proposal
//! parsing while the per-byte arithmetic happens here.
//!
//! The handle owns the KV window, the tile bank and the delta-rule memories, so
//! one `rb_step` per byte replaces one full torch call ladder per byte.

pub mod copy;
mod codec;
pub mod engram;
pub mod prefix_cache;
pub mod model;
pub mod weight;

use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

use model::Decoder;

pub const VOCAB: usize = model::VOCAB;
/// Bumped when a caller-visible entry point or its contract changes.
pub const ABI_VERSION: u32 = 6;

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

fn step_common(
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

/// Options for [`rb_sample`], laid out for a C caller.
///
/// `temperature == 0` is greedy. `top_p == 1` keeps the whole distribution;
/// smaller values keep the shortest descending-probability prefix whose mass
/// reaches `top_p`. `seed` fully determines the draw sequence, and `max_new`
/// bounds the number of ids written to the caller's output buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RbSampleOpts {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub max_new: usize,
}

const EOT: usize = 256;

/// SplitMix64: small, deterministic, and identical on every platform.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1): 53 random bits, so 1.0 is never returned.
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// The byte model's generation alphabet: every byte plus the stop token.
/// Other specials are not proposals, and letting them through would make the
/// Python caller's `bytes(out)` contract impossible to keep.
fn sample_eligible(i: usize) -> bool {
    i < 256 || i == EOT
}

fn argmax_eligible(logits: &[f32; VOCAB]) -> u16 {
    let mut best = EOT;
    let mut bestv = f32::NEG_INFINITY;
    for i in 0..VOCAB {
        if sample_eligible(i) && logits[i] > bestv {
            best = i;
            bestv = logits[i];
        }
    }
    best as u16
}

/// Unnormalised sampling weights after temperature and top-p, or None when no
/// eligible token has positive mass. A caller divides by the sum it computes.
fn sample_weights(logits: &[f32; VOCAB], temperature: f32, top_p: f32) -> Option<[f64; VOCAB]> {
    let inv = 1.0 / temperature;
    let mut maxv = f32::NEG_INFINITY;
    for i in 0..VOCAB {
        if sample_eligible(i) {
            let v = logits[i] * inv;
            if v > maxv {
                maxv = v;
            }
        }
    }
    if !maxv.is_finite() {
        return None;
    }
    let mut probs = [0f64; VOCAB];
    let mut total = 0f64;
    for i in 0..VOCAB {
        if sample_eligible(i) {
            let v = ((logits[i] * inv - maxv) as f64).exp();
            probs[i] = v;
            total += v;
        }
    }
    if !(total > 0.0) || !total.is_finite() {
        return None;
    }
    if top_p < 1.0 {
        let mut order = [0usize; VOCAB];
        let mut count = 0usize;
        for i in 0..VOCAB {
            if sample_eligible(i) {
                order[count] = i;
                count += 1;
            }
        }
        let order = &mut order[..count];
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let mut cum = 0.0f64;
        let mut keep = count;
        for (rank, &i) in order.iter().enumerate() {
            cum += probs[i] / total;
            if cum >= top_p as f64 {
                keep = rank + 1;
                break;
            }
        }
        for &i in &order[keep.max(1)..] {
            probs[i] = 0.0;
        }
    }
    Some(probs)
}

fn sample_token(logits: &[f32; VOCAB], temperature: f32, top_p: f32, rng: &mut SplitMix64) -> u16 {
    if temperature <= 0.0 {
        return argmax_eligible(logits);
    }
    let Some(probs) = sample_weights(logits, temperature, top_p) else {
        return EOT as u16;
    };
    let mass: f64 = probs.iter().sum();
    let target = rng.next_f64() * mass;
    let mut cum = 0.0f64;
    let mut last = EOT;
    for i in 0..VOCAB {
        if probs[i] > 0.0 {
            last = i;
            cum += probs[i];
            if target < cum {
                return i as u16;
            }
        }
    }
    last as u16
}

/// Run a whole sampled generation inside Rust.
///
/// `tokens`/`n` are the prompt, consumed from the decoder's current state
/// (call [`rb_reset`] first for an independent sample). The prompt is split at
/// band and tile edges exactly as a Python stepper would split it.
/// `opts.max_new` ids at most are written to `out_ids`; the caller must provide
/// that much room. `out_len` receives the number written. Generation stops
/// before writing EOT.
///
/// Returns 0 on success, 1 on null, empty, misaligned or invalid arguments, and
/// 2 if the forward panicked. On error `out_len` is left at 0.
#[no_mangle]
pub extern "C" fn rb_sample(
    d: *mut Decoder,
    tokens: *const u16,
    n: usize,
    opts: *const RbSampleOpts,
    out_ids: *mut u16,
    out_len: *mut usize,
) -> i32 {
    if out_len.is_null() {
        return 1;
    }
    unsafe {
        *out_len = 0;
    }
    if d.is_null()
        || tokens.is_null()
        || opts.is_null()
        || out_ids.is_null()
        || n == 0
        || (tokens as usize) % std::mem::align_of::<u16>() != 0
        || (opts as usize) % std::mem::align_of::<RbSampleOpts>() != 0
        || (out_ids as usize) % std::mem::align_of::<u16>() != 0
        || (out_len as usize) % std::mem::align_of::<usize>() != 0
    {
        return 1;
    }
    let o = unsafe { *opts };
    if !o.temperature.is_finite()
        || o.temperature < 0.0
        || !o.top_p.is_finite()
        || o.top_p <= 0.0
        || o.top_p > 1.0
    {
        return 1;
    }
    if o.max_new == 0 {
        return 0;
    }
    let dec = unsafe { &mut *d };
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ids, o.max_new) };
    let mut rng = SplitMix64::new(o.seed);
    let run = catch_unwind(AssertUnwindSafe(|| {
        let mut logits = [0f32; VOCAB];
        let mut i = 0usize;
        while i < n {
            let pos = dec.position();
            let room = std::cmp::min(
                dec.cfg.band - pos % dec.cfg.band,
                dec.cfg.tile - pos % dec.cfg.tile,
            );
            let j = std::cmp::min(n, i + room);
            dec.step_into(&input[i..j], false, &mut logits);
            i = j;
        }
        let mut written = 0usize;
        for _ in 0..o.max_new {
            let tok = sample_token(&logits, o.temperature, o.top_p, &mut rng);
            if tok as usize == EOT {
                break;
            }
            out[written] = tok;
            written += 1;
            dec.step_into(&[tok], false, &mut logits);
        }
        written
    }));
    match run {
        Ok(written) => {
            unsafe {
                *out_len = written;
            }
            0
        }
        Err(_) => 2,
    }
}

/// A determinized byte grammar, in the layout `organ/grammar.py`'s ByteDFA
/// already has: the Python side owns the grammar definition and hands Rust an
/// immutable table, so the per-byte loop never crosses back into Python.
///
/// `allowed` is `n_states * 32` bytes of bits (bit i of state s allows byte
/// i), `term` is `n_states` bytes (non-zero: EOT and newline are legal), and
/// `trans` is `n_states * 256` u32 next-state ids with `NO_STATE` meaning the
/// grammar is dead there. A state id is an index below `n_states`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RbMaskDfa {
    pub n_states: usize,
    pub start: usize,
    pub term: *const u8,
    pub allowed: *const u8,
    pub trans: *const u32,
}

/// Sentinel in [`RbMaskDfa::trans`] for a byte the state does not accept.
pub const NO_STATE: u32 = u32::MAX;

/// [`rb_sample`] under a determinized byte grammar.
///
/// `dfa` points at the immutable table described by [`RbMaskDfa`]; Rust owns
/// the grammar cursor for the whole generation, so the per-byte loop has the
/// same zero Python crossings as the unconstrained call. The mask is the one
/// organ/decoder.py's `_keep_mask` derives from `Grammar.allowed()`: the DFA's
/// byte set, plus newline and EOT only where the grammar accepts termination.
/// Generation stops on EOT, on newline (the constrained path's terminator) or
/// after `opts.max_new` ids.
///
/// Returns 0 on success, 1 on bad arguments or a malformed table, 2 if the
/// forward panicked, and 3 if the generated byte has no transition (a table
/// that disagrees with its own mask).
#[no_mangle]
pub extern "C" fn rb_sample_masked(
    d: *mut Decoder,
    tokens: *const u16,
    n: usize,
    opts: *const RbSampleOpts,
    dfa: *const RbMaskDfa,
    out_ids: *mut u16,
    out_len: *mut usize,
) -> i32 {
    rb_sample_masked_ex(d, tokens, n, opts, dfa, 0, out_ids, out_len)
}

/// Bit in [`rb_sample_masked_ex`]'s `flags`: fold maximal grammar-forced byte
/// runs into one forward pass. Only honoured for greedy sampling.
pub const RB_MASKED_BATCH_FORCED: u32 = 1;

/// [`rb_sample_masked`] with behaviour flags. Unknown bits are ignored, so a
/// caller can pass a future flag to an older library and still decode.
#[no_mangle]
pub extern "C" fn rb_sample_masked_ex(
    d: *mut Decoder,
    tokens: *const u16,
    n: usize,
    opts: *const RbSampleOpts,
    dfa: *const RbMaskDfa,
    flags: u32,
    out_ids: *mut u16,
    out_len: *mut usize,
) -> i32 {
    if out_len.is_null() {
        return 1;
    }
    unsafe {
        *out_len = 0;
    }
    if d.is_null()
        || tokens.is_null()
        || opts.is_null()
        || dfa.is_null()
        || out_ids.is_null()
        || n == 0
        || (tokens as usize) % std::mem::align_of::<u16>() != 0
        || (opts as usize) % std::mem::align_of::<RbSampleOpts>() != 0
        || (out_ids as usize) % std::mem::align_of::<u16>() != 0
        || (out_len as usize) % std::mem::align_of::<usize>() != 0
    {
        return 1;
    }
    let o = unsafe { *opts };
    if !o.temperature.is_finite()
        || o.temperature < 0.0
        || !o.top_p.is_finite()
        || o.top_p <= 0.0
        || o.top_p > 1.0
    {
        return 1;
    }
    // Validate the grammar table before forming any slice over it.
    let t = unsafe { &*dfa };
    if t.n_states == 0
        || t.start >= t.n_states
        || t.term.is_null()
        || t.allowed.is_null()
        || t.trans.is_null()
    {
        return 1;
    }
    if o.max_new == 0 {
        return 0;
    }
    let dec = unsafe { &mut *d };
    let input = unsafe { std::slice::from_raw_parts(tokens, n) };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ids, o.max_new) };
    let batch = flags & RB_MASKED_BATCH_FORCED != 0;
    let run = catch_unwind(AssertUnwindSafe(|| {
        masked_generate(dec, input, out, o, t, batch)
    }));
    match run {
        Ok(Ok(written)) => {
            unsafe {
                *out_len = written;
            }
            0
        }
        Ok(Err(())) => 3,
        Err(_) => 2,
    }
}

/// The byte a DFA state forces, and the state after it: exactly one byte is
/// allowed, termination is not, and that byte has a transition. `None` means
/// a caller must sample (or the grammar is dead).
fn forced_byte(t: &RbMaskDfa, sid: usize) -> Option<(u16, usize)> {
    if unsafe { *t.term.add(sid) } != 0 {
        return None;
    }
    let bits = unsafe { std::slice::from_raw_parts(t.allowed.add(sid * 32), 32) };
    let mut found = None;
    for i in 0..256 {
        if bits[i / 8] & (1 << (i % 8)) != 0 {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    let b = found?;
    let next = unsafe { *t.trans.add(sid * 256 + b) };
    if next == NO_STATE {
        return None;
    }
    Some((b as u16, next as usize))
}

/// The shared generation loop. `batch` folds maximal forced runs into one
/// forward pass; it is only honoured for greedy sampling, where a forced byte
/// consumes no randomness, so the emitted sequence is the same either way.
fn masked_generate(
    dec: &mut Decoder,
    input: &[u16],
    out: &mut [u16],
    o: RbSampleOpts,
    t: &RbMaskDfa,
    batch: bool,
) -> Result<usize, ()> {
    let mut rng = SplitMix64::new(o.seed);
    let mut logits = [0f32; VOCAB];
    let mut i = 0usize;
    while i < input.len() {
        let pos = dec.position();
        let room = std::cmp::min(
            dec.cfg.band - pos % dec.cfg.band,
            dec.cfg.tile - pos % dec.cfg.tile,
        );
        let j = std::cmp::min(input.len(), i + room);
        dec.step_into(&input[i..j], false, &mut logits);
        i = j;
    }
    let mut written = 0usize;
    let mut sid = t.start;
    let batch = batch && o.temperature <= 0.0;
    while written < o.max_new {
        if batch {
            // Collect the longest forced run that fits this band/tile slice.
            let pos = dec.position();
            let room = std::cmp::min(
                dec.cfg.band - pos % dec.cfg.band,
                dec.cfg.tile - pos % dec.cfg.tile,
            )
            .min(o.max_new - written);
            let mut run: Vec<u16> = Vec::new();
            let mut cur = sid;
            while run.len() < room {
                let Some((b, next)) = forced_byte(t, cur) else { break };
                run.push(b);
                cur = next;
            }
            if !run.is_empty() {
                dec.step_into(&run, false, &mut logits);
                out[written..written + run.len()].copy_from_slice(&run);
                written += run.len();
                sid = cur;
                continue;
            }
        }
        let Some(tok) = sample_masked_token(&logits, o.temperature, o.top_p, &mut rng, t, sid)
        else {
            return Err(());
        };
        if tok as usize == EOT || tok == 10 {
            break;
        }
        out[written] = tok;
        written += 1;
        dec.step_into(&[tok], false, &mut logits);
        let next = unsafe { *t.trans.add(sid * 256 + tok as usize) };
        if next == NO_STATE {
            return Err(());
        }
        sid = next as usize;
    }
    Ok(written)
}

/// One draw under DFA state `sid`, with `_keep_mask`'s rule: the state's byte
/// set, plus newline and EOT where the grammar accepts termination, and EOT
/// alone when the state allows nothing (the exhausted-grammar case). Returns
/// None only when no token has positive mass at all.
fn sample_masked_token(
    logits: &[f32; VOCAB],
    temperature: f32,
    top_p: f32,
    rng: &mut SplitMix64,
    t: &RbMaskDfa,
    sid: usize,
) -> Option<u16> {
    let bits = unsafe { std::slice::from_raw_parts(t.allowed.add(sid * 32), 32) };
    let term = unsafe { *t.term.add(sid) } != 0;
    let mut allow = [false; VOCAB];
    let mut any = false;
    for i in 0..256 {
        if bits[i / 8] & (1 << (i % 8)) != 0 {
            allow[i] = true;
            any = true;
        }
    }
    if term {
        allow[10] = true;
        allow[EOT] = true;
    } else if !any {
        allow[EOT] = true;
    }
    if temperature <= 0.0 {
        let mut best = usize::MAX;
        let mut bestv = f32::NEG_INFINITY;
        for i in 0..VOCAB {
            if allow[i] && (best == usize::MAX || logits[i] > bestv) {
                best = i;
                bestv = logits[i];
            }
        }
        return (best != usize::MAX).then(|| best as u16);
    }
    let inv = 1.0 / temperature;
    let mut maxv = f32::NEG_INFINITY;
    for i in 0..VOCAB {
        if allow[i] {
            let v = logits[i] * inv;
            if v > maxv {
                maxv = v;
            }
        }
    }
    if !maxv.is_finite() {
        return None;
    }
    let mut probs = [0f64; VOCAB];
    let mut total = 0f64;
    for i in 0..VOCAB {
        if allow[i] {
            let v = ((logits[i] * inv - maxv) as f64).exp();
            probs[i] = v;
            total += v;
        }
    }
    if !(total > 0.0) || !total.is_finite() {
        return None;
    }
    if top_p < 1.0 {
        let mut order: Vec<usize> = (0..VOCAB).filter(|&i| probs[i] > 0.0).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let mut cum = 0.0f64;
        let mut keep = order.len();
        for (rank, &i) in order.iter().enumerate() {
            cum += probs[i] / total;
            if cum >= top_p as f64 {
                keep = rank + 1;
                break;
            }
        }
        for &i in &order[keep.max(1)..] {
            probs[i] = 0.0;
        }
    }
    let mass: f64 = probs.iter().sum();
    let target = rng.next_f64() * mass;
    let mut cum = 0.0f64;
    let mut last = EOT;
    for i in 0..VOCAB {
        if probs[i] > 0.0 {
            last = i;
            cum += probs[i];
            if target < cum {
                return Some(i as u16);
            }
        }
    }
    Some(last as u16)
}

/// What this handle can do, as a bitset (see `Decoder::features`), or 0 for a
/// null handle.
#[no_mangle]
pub extern "C" fn rb_features(d: *mut Decoder) -> u32 {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.features()
}

/// Configure inference-time thinking.
///
/// `mode`: 0 off, 1 naive (`steps` passes), 2 damped, 3 damped_layer.
/// `lo`/`hi` below zero select the Python v6 defaults
/// (`lo = nblk / 4`, `hi = lo + max(1, nblk / 2) - 1`; a negative `hi` uses
/// the resolved `lo`). `steps >= 1` and `0 <= anchor <= 1` are required in
/// every mode, and damped_layer also needs `0 <= lo <= hi < nblk`.
///
/// Returns 0 on success, 1 for a null handle or an invalid configuration
/// (the previous configuration is kept). The configuration persists across
/// [`rb_reset`] and is **not** part of [`rb_snapshot`]/[`rb_restore`], which
/// carry decoder state only: a caller restoring elsewhere must set the
/// configuration on that handle itself. Thinking is inactive while the
/// feature bit 512 is cleared with [`rb_set_features`].
#[no_mangle]
pub extern "C" fn rb_set_think(
    d: *mut Decoder,
    mode: i32,
    steps: u32,
    anchor: f32,
    lo: i32,
    hi: i32,
) -> i32 {
    if d.is_null() {
        return 1;
    }
    let dec = unsafe { &mut *d };
    if dec.set_think(mode, steps, anchor, lo, hi) {
        0
    } else {
        1
    }
}

/// Replace the active optional-feature mask. Only bits >= 256 are
/// considered; unknown future bits are retained for later stages. The
/// default is every loaded optional feature: 256 pointer, 512 think,
/// 1024 copy gate, 2048 persistent index, 4096 engram and 8192 summaries
/// when their weights/geometry are present. A loaded feature is off while
/// its bit is absent from `mask`; clearing a bit never unloads it. Capability
/// is reported separately by [`rb_features`], which this does not change.
/// Changing a feature's bit resets that feature's session state (pointer,
/// copy and index histories are cleared and the index returns to its loaded
/// table; the summarised carry restarts the session), so it resumes clean
/// instead of reading a stale past. The think configuration is kept.
///
/// Returns 0 on success, 1 for a null handle.
#[no_mangle]
pub extern "C" fn rb_set_features(d: *mut Decoder, mask: u32) -> i32 {
    if d.is_null() {
        return 1;
    }
    unsafe { &mut *d }.set_features(mask);
    0
}

/// A self-contained decoder snapshot. The geometry tag lets a restore refuse
/// a snapshot taken from a differently shaped handle instead of copying
/// mismatched strides.
struct Snap {
    geom: Geom,
    spec: model::SpecSnapshot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Geom {
    d: usize,
    layers: usize,
    heads: usize,
    hd: usize,
    cap: usize,
    tile: usize,
    band: usize,
    window: usize,
    /// The carry split and the summary geometry. `cap`/`keep` are derived
    /// from them, and two different splits can give the same ring size, so a
    /// restore that compared only the ring would copy a carry that the next
    /// tile close reinterprets under a different `win_kv`.
    win_kv: usize,
    summary_tiles: usize,
    summary_rate: usize,
    sink_tiles: usize,
    /// Zero when the handle has no persistent index; a snapshot's table is
    /// only restorable into a handle whose index has the same slot count.
    index_size: usize,
    /// The index's key width, associativity, value mode and value width. Two
    /// handles with the same slot count can still interpret a table row
    /// differently, so the restore contract compares these too.
    key_order: usize,
    index_ways: usize,
    index_val: model::IndexVal,
    index_width: usize,
}

impl Geom {
    fn of(d: &Decoder) -> Geom {
        let cfg = d.cfg;
        let (key_order, index_ways, index_val, index_width) = d.index_geometry();
        Geom {
            d: cfg.d,
            layers: cfg.layers,
            heads: cfg.heads,
            hd: cfg.hd,
            cap: cfg.cap,
            tile: cfg.tile,
            band: cfg.band,
            window: cfg.window,
            win_kv: cfg.win_kv,
            summary_tiles: cfg.summary_tiles,
            summary_rate: cfg.summary_rate,
            sink_tiles: cfg.sink_tiles,
            index_size: d.index_table_size(),
            key_order,
            index_ways,
            index_val,
            index_width,
        }
    }
}

/// Copy the whole mutable decoder state into `*out` (an opaque pointer for
/// `rb_snap_free`). Unlike the speculative rollback snapshot this saves the
/// entire KV ring and bank, so it can be restored into any handle with the
/// same geometry, not just the one it came from. The pointer history is part
/// of the state; the think and feature configuration is not (see
/// [`rb_set_think`]). Returns 0, 1 on bad arguments, 2 if the copy panicked.
#[no_mangle]
pub extern "C" fn rb_snapshot(d: *mut Decoder, out: *mut *mut c_void) -> i32 {
    if d.is_null() || out.is_null() {
        return 1;
    }
    // A failed snapshot must leave a pointer the caller can safely free.
    unsafe { *out = std::ptr::null_mut() };
    let dec = unsafe { &*d };
    let geom = Geom::of(dec);
    match catch_unwind(AssertUnwindSafe(|| {
        Box::new(Snap {
            geom,
            spec: dec.snapshot_full(),
        })
    })) {
        Ok(b) => {
            unsafe { *out = Box::into_raw(b) as *mut c_void };
            0
        }
        Err(_) => 2,
    }
}

/// Restore a snapshot into a handle of the same geometry. The snapshot is
/// cloned, never consumed or mutated, so it can be restored again. Returns 0,
/// 1 on bad arguments or a geometry mismatch, 2 if the restore panicked.
#[no_mangle]
pub extern "C" fn rb_restore(d: *mut Decoder, snap: *const c_void) -> i32 {
    if d.is_null() || snap.is_null() {
        return 1;
    }
    let dec = unsafe { &mut *d };
    let snap = unsafe { &*(snap as *const Snap) };
    if snap.geom != Geom::of(dec) {
        return 1;
    }
    match catch_unwind(AssertUnwindSafe(|| dec.restore(snap.spec.clone()))) {
        Ok(()) => 0,
        Err(_) => 2,
    }
}

/// Release a snapshot from `rb_snapshot`. Null is a no-op.
#[no_mangle]
pub extern "C" fn rb_snap_free(snap: *mut c_void) {
    if snap.is_null() {
        return;
    }
    unsafe { drop(Box::from_raw(snap as *mut Snap)) };
}

// ---------------------------------------------------------------------------
// Prefix-snapshot cache ABI
// ---------------------------------------------------------------------------

fn cstr_string(p: *const c_char) -> String {
    if p.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
}

/// Open a prefix cache. `dir` may be null for a memory-only cache.
/// `fingerprint` names the model weights (null is the empty fingerprint, so
/// callers should pass the checkpoint identity); `page_size` 0 selects
/// [`prefix_cache::DEFAULT_PAGE_SIZE`]. `max_bytes`/`max_disk_bytes` are caps,
/// with 0 meaning unbounded. Returns null if the directory cannot be created
/// or the page size is out of range.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_open(
    dir: *const c_char,
    fingerprint: *const c_char,
    max_bytes: usize,
    max_disk_bytes: u64,
    page_size: usize,
) -> *mut prefix_cache::PrefixCache {
    let dir = cstr_string(dir);
    let page_size = if page_size == 0 {
        prefix_cache::DEFAULT_PAGE_SIZE
    } else {
        page_size
    };
    let root = if dir.is_empty() {
        None
    } else {
        Some(std::path::Path::new(&dir))
    };
    match prefix_cache::PrefixCache::open(
        root,
        &cstr_string(fingerprint),
        max_bytes,
        max_disk_bytes,
        page_size,
    ) {
        Ok(c) => Box::into_raw(Box::new(c)),
        Err(e) => {
            eprintln!("rb_prefix_cache_open: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Release a cache from [`rb_prefix_cache_open`]. Null is a no-op.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_free(c: *mut prefix_cache::PrefixCache) {
    if c.is_null() {
        return;
    }
    unsafe { drop(Box::from_raw(c)) };
}

/// Snapshot the handle's state under `tokens` for one tenant
/// (`org`/`owner`/`scope`, null treated as empty). Returns 0 on success, 1 if
/// the handle is not exactly at the end of the prefix, 3 on a disk write
/// failure and 4 if the snapshot could not be decoded back.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_put(
    c: *mut prefix_cache::PrefixCache,
    d: *mut Decoder,
    org: *const c_char,
    owner: *const c_char,
    scope: *const c_char,
    tokens: *const u16,
    n: usize,
) -> i32 {
    if c.is_null() || d.is_null() || (n > 0 && tokens.is_null()) {
        return 1;
    }
    if n > 0 && (tokens as usize) % std::mem::align_of::<u16>() != 0 {
        return 1;
    }
    let toks: &[u16] = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(tokens, n) }
    };
    let tenant = prefix_cache::TenantTag::of(
        &cstr_string(org),
        &cstr_string(owner),
        &cstr_string(scope),
    );
    let cache = unsafe { &*c };
    let dec = unsafe { &*d };
    match cache.put(dec, tenant, toks) {
        Ok(()) => 0,
        Err(prefix_cache::PutError::PositionMismatch) => 1,
        Err(prefix_cache::PutError::Storage) => 3,
        Err(prefix_cache::PutError::Decode) => 4,
    }
}

/// Restore the cached state for this tenant and token prefix into `d`.
/// Returns 0 on a hit, 1 on a miss (absent, evicted or corrupt) and 2 when an
/// entry exists but does not match this request (prefix length, position or
/// geometry); the handle is untouched unless the return is 0.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_get(
    c: *mut prefix_cache::PrefixCache,
    d: *mut Decoder,
    org: *const c_char,
    owner: *const c_char,
    scope: *const c_char,
    tokens: *const u16,
    n: usize,
) -> i32 {
    if c.is_null() || d.is_null() || (n > 0 && tokens.is_null()) {
        return 1;
    }
    if n > 0 && (tokens as usize) % std::mem::align_of::<u16>() != 0 {
        return 1;
    }
    let toks: &[u16] = if n == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(tokens, n) }
    };
    let tenant = prefix_cache::TenantTag::of(
        &cstr_string(org),
        &cstr_string(owner),
        &cstr_string(scope),
    );
    let cache = unsafe { &*c };
    let dec = unsafe { &mut *d };
    match cache.get(dec, tenant, toks) {
        prefix_cache::GetOutcome::Hit => 0,
        prefix_cache::GetOutcome::Miss => 1,
        prefix_cache::GetOutcome::Refused => 2,
    }
}

/// Copy the cache counters into `out`. Returns 0, or 1 for a null argument.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_stats(
    c: *mut prefix_cache::PrefixCache,
    out: *mut prefix_cache::RbPrefixStats,
) -> i32 {
    if c.is_null() || out.is_null() {
        return 1;
    }
    let cache = unsafe { &*c };
    unsafe { *out = cache.stats() };
    0
}

/// Drop one tenant's entries in memory and its directory on disk. Returns the
/// number of in-memory entries removed; other tenants are untouched even when
/// their page content is identical.
#[no_mangle]
pub extern "C" fn rb_prefix_cache_purge(
    c: *mut prefix_cache::PrefixCache,
    org: *const c_char,
    owner: *const c_char,
    scope: *const c_char,
) -> u64 {
    if c.is_null() {
        return 0;
    }
    let tenant = prefix_cache::TenantTag::of(
        &cstr_string(org),
        &cstr_string(owner),
        &cstr_string(scope),
    );
    unsafe { &*c }.purge_tenant(tenant)
}
#[cfg(test)]
mod abi_tests {
    use super::*;
    use std::ffi::CString;
    use std::ptr;

    /// A tiny determinized grammar for the literals `templates`, with
    /// termination legal at every literal's end. Returns the flat table the
    /// ABI takes, kept alive by the caller.
    struct TestDfa {
        term: Vec<u8>,
        allowed: Vec<u8>,
        trans: Vec<u32>,
    }

    impl TestDfa {
        fn literals(templates: &[&[u8]]) -> Self {
            // States: (template, position), position == len is terminal.
            let mut states: Vec<(usize, usize)> = Vec::new();
            for (ti, t) in templates.iter().enumerate() {
                for p in 0..=t.len() {
                    states.push((ti, p));
                }
            }
            let index = |pair: (usize, usize)| {
                states.iter().position(|&s| s == pair).unwrap()
            };
            let n = states.len();
            let mut term = vec![0u8; n];
            let mut allowed = vec![0u8; n * 32];
            let mut trans = vec![NO_STATE; n * 256];
            for (sid, &(ti, p)) in states.iter().enumerate() {
                let t = templates[ti];
                if p == t.len() {
                    term[sid] = 1;
                    continue;
                }
                let b = t[p] as usize;
                allowed[sid * 32 + b / 8] |= 1 << (b % 8);
                trans[sid * 256 + b] = index((ti, p + 1)) as u32;
            }
            Self { term, allowed, trans }
        }

        fn table(&self) -> RbMaskDfa {
            RbMaskDfa {
                n_states: self.term.len(),
                start: 0,
                term: self.term.as_ptr(),
                allowed: self.allowed.as_ptr(),
                trans: self.trans.as_ptr(),
            }
        }

        fn allows(&self, sid: usize, b: usize) -> bool {
            self.allowed[sid * 32 + b / 8] & (1 << (b % 8)) != 0
        }
    }

    #[test]
    fn masked_greedy_follows_the_dfa_and_stops_at_termination() {
        let dfa = TestDfa::literals(&[b"ab", b"ac"]);
        let t = dfa.table();
        let mut row = [-100f32; VOCAB];
        row[255] = 50.0; // a byte outside the grammar is never proposed
        row[b'a' as usize] = 4.0;
        row[b'b' as usize] = 3.0;
        row[b'c' as usize] = 3.0;
        row[EOT] = -10.0;
        let mut rng = SplitMix64::new(1);
        let first = sample_masked_token(&row, 0.0, 1.0, &mut rng, &t, 0).unwrap();
        assert_eq!(first, b'a' as u16);
        let sid = dfa.trans[b'a' as usize] as usize;
        let second = sample_masked_token(&row, 0.0, 1.0, &mut rng, &t, sid).unwrap();
        assert_eq!(second, b'b' as u16);
        let end = dfa.trans[sid * 256 + b'b' as usize] as usize;
        // At a terminal state EOT is legal, and it is the greedy choice here.
        assert_eq!(sample_masked_token(&row, 0.0, 1.0, &mut rng, &t, end), Some(EOT as u16));
    }

    #[test]
    fn masked_sampling_never_leaves_the_grammar() {
        let dfa = TestDfa::literals(&[b"add milk to my shopping list"]);
        let t = dfa.table();
        let mut row = [0f32; VOCAB];
        for i in 0..256 {
            row[i] = ((i * 37) % 23) as f32 * 0.1;
        }
        row[EOT] = -8.0;
        let mut rng = SplitMix64::new(11);
        let mut sid = 0usize;
        let mut out = Vec::new();
        for _ in 0..64 {
            let tok = sample_masked_token(&row, 1.3, 0.9, &mut rng, &t, sid).unwrap();
            if tok as usize == EOT || tok == 10 {
                break;
            }
            assert!(dfa.allows(sid, tok as usize), "byte {tok} not allowed at {sid}");
            let next = dfa.trans[sid * 256 + tok as usize];
            assert_ne!(next, NO_STATE);
            sid = next as usize;
            out.push(tok as u8);
        }
        assert_eq!(out, b"add milk to my shopping list".to_vec());
    }

    /// The shipped arm's dump when the test runs from a full checkout. A
    /// missing dump is a skip, not a failure: the arithmetic tests above do
    /// not need it.
    fn dump_path() -> Option<String> {
        let p = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../models/rebar-intent-v3d.pt.rs.bin"
        );
        std::path::Path::new(p).exists().then(|| p.to_string())
    }

    struct Handle(*mut Decoder);
    impl Drop for Handle {
        fn drop(&mut self) {
            rb_free(self.0);
        }
    }

    fn open() -> Option<Handle> {
        let path = dump_path()?;
        let c = CString::new(path).unwrap();
        let d = rb_open(c.as_ptr());
        assert!(!d.is_null(), "rb_open refused the shipped dump");
        Some(Handle(d))
    }

    fn argmax(row: &[f32]) -> usize {
        let mut best = 0usize;
        for i in 1..row.len() {
            if row[i] > row[best] {
                best = i;
            }
        }
        best
    }

    fn argmax_masked(row: &[f32], mask: &[u8]) -> usize {
        let mut best = usize::MAX;
        for i in 0..row.len() {
            if mask[i] != 0 && (best == usize::MAX || row[i] > row[best]) {
                best = i;
            }
        }
        best
    }

    fn logprob(row: &[f32], i: usize) -> f32 {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = row.iter().map(|&v| ((v - m) as f64).exp()).sum();
        ((row[i] - m) as f64 - sum.ln()) as f32
    }

    fn logprob_masked(row: &[f32], i: usize, mask: &[u8]) -> f32 {
        let m = row
            .iter()
            .enumerate()
            .filter(|(j, _)| mask[*j] != 0)
            .map(|(_, &v)| v)
            .fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = row
            .iter()
            .enumerate()
            .filter(|(j, _)| mask[*j] != 0)
            .map(|(_, &v)| ((v - m) as f64).exp())
            .sum();
        ((row[i] - m) as f64 - sum.ln()) as f32
    }

    #[test]
    fn sample_temperature_zero_is_argmax_and_specials_are_not_proposals() {
        let mut row = [-100f32; VOCAB];
        row[42] = 5.0;
        row[EOT] = 3.0;
        row[257] = 100.0;
        let mut rng = SplitMix64::new(9);
        assert_eq!(sample_token(&row, 0.0, 1.0, &mut rng), 42);
        assert_eq!(sample_token(&row, 0.7, 1.0, &mut rng), 42);
    }

    #[test]
    fn sample_is_deterministic_per_seed_and_seed_sensitive() {
        let mut row = [0f32; VOCAB];
        for i in 0..256 {
            row[i] = (i % 17) as f32 * 0.25;
        }
        row[EOT] = -5.0;
        let draw = |seed: u64| {
            let mut rng = SplitMix64::new(seed);
            (0..16)
                .map(|_| sample_token(&row, 0.8, 0.95, &mut rng))
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(1234), draw(1234));
        assert_ne!(draw(1234), draw(1235));
    }

    #[test]
    fn top_p_one_keeps_the_whole_distribution() {
        let mut row = [-100f32; VOCAB];
        row[10] = 2.0;
        row[20] = 1.0;
        row[30] = 0.5;
        let full = sample_weights(&row, 1.0, 1.0).unwrap();
        assert!(full[10] > 0.0 && full[20] > 0.0 && full[30] > 0.0);
        let cut = sample_weights(&row, 1.0, 0.5).unwrap();
        assert!(cut[10] > 0.0);
        assert_eq!(cut[20], 0.0);
        assert_eq!(cut[30], 0.0);
    }

    #[test]
    fn step_all_matches_repeated_step() {
        let (Some(d1), Some(d2)) = (open(), open()) else {
            return;
        };
        let toks = [32u16, 33, 34, 35, 36];
        let n = toks.len();
        let mut all = vec![0f32; n * VOCAB];
        assert_eq!(rb_step_all(d1.0, toks.as_ptr(), n, all.as_mut_ptr()), 0);
        for i in 0..n {
            let mut row = vec![0f32; VOCAB];
            assert_eq!(
                rb_step(d2.0, toks[i..i + 1].as_ptr(), 1, row.as_mut_ptr()),
                0
            );
            let got = &all[i * VOCAB..(i + 1) * VOCAB];
            let worst = got
                .iter()
                .zip(&row)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(worst <= 5e-2, "row {i}: worst |a-b| {worst}");
            assert_eq!(argmax(got), argmax(&row), "row {i}: argmax differs");
        }
        assert_eq!(rb_position(d1.0), rb_position(d2.0));
    }

    #[test]
    fn step_all_checks_arguments_and_edges() {
        let mut out = vec![0f32; 64 * VOCAB];
        let one = [1u16];
        assert_eq!(
            rb_step_all(ptr::null_mut(), one.as_ptr(), 1, out.as_mut_ptr()),
            1
        );
        let Some(d) = open() else { return };
        assert_eq!(rb_step_all(d.0, one.as_ptr(), 0, out.as_mut_ptr()), 1);
        assert_eq!(rb_step_all(d.0, ptr::null(), 1, out.as_mut_ptr()), 1);
        assert_eq!(rb_step_all(d.0, one.as_ptr(), 1, ptr::null_mut()), 1);
        // Fill most of the first tile, then ask for two more positions.
        let fill = [1u16; 63];
        assert_eq!(rb_step(d.0, fill.as_ptr(), 63, out.as_mut_ptr()), 0);
        let two = [2u16; 2];
        assert_eq!(rb_step_all(d.0, two.as_ptr(), 2, out.as_mut_ptr()), 2);
    }

    #[test]
    fn oversized_calls_are_refused_before_the_forward() {
        let Some(d) = open() else { return };
        let band = unsafe { (*d.0).cfg.band };
        let toks = vec![1u16; band + 1];
        let mut out = vec![0f32; (band + 1) * VOCAB];
        let before = rb_position(d.0);
        assert_eq!(
            rb_step_all(d.0, toks.as_ptr(), band + 1, out.as_mut_ptr()),
            1,
            "a call longer than one band is a bad argument, not a forward"
        );
        let mut tok = 0u16;
        let mut lp = 0f32;
        assert_eq!(
            rb_step_pick(d.0, toks.as_ptr(), band + 1, ptr::null(), &mut tok, &mut lp),
            1
        );
        assert_eq!(
            rb_position(d.0),
            before,
            "a refused call advanced the decoder"
        );
    }

    /// Advance `d` over `toks` the way the Python stepper does: one call per
    /// band/tile segment. The last call's row is written to `row`.
    fn step_banded(d: *mut Decoder, toks: &[u16], row: &mut [f32]) {
        let band = unsafe { (*d).cfg.band };
        let tile = unsafe { (*d).cfg.tile };
        let mut i = 0;
        while i < toks.len() {
            let pos = rb_position(d) as usize;
            let room = (band - pos % band).min(tile - pos % tile);
            let j = (i + room).min(toks.len());
            assert_eq!(
                rb_step(d, toks[i..j].as_ptr(), j - i, row.as_mut_ptr()),
                0
            );
            i = j;
        }
    }

    #[test]
    fn prefill_matches_banded_step_exactly() {
        let (Some(d1), Some(d2)) = (open(), open()) else {
            return;
        };
        // Longer than a tile and than a band, so the internal split runs.
        let toks: Vec<u16> = (0..150).map(|i| (32 + (i * 7) % 200) as u16).collect();
        let mut batched = vec![0f32; VOCAB];
        assert_eq!(
            rb_prefill(d1.0, toks.as_ptr(), toks.len(), batched.as_mut_ptr()),
            0
        );
        let mut banded = vec![0f32; VOCAB];
        step_banded(d2.0, &toks, &mut banded);
        // Same step_into calls in the same order: bit-exact, not merely close.
        assert_eq!(batched, banded, "prefill row differs from banded steps");
        assert_eq!(rb_position(d1.0), rb_position(d2.0));
        // The carried state (KV ring, tile clock, memories) must match too:
        // the next byte's row is the cheapest probe of all of it.
        let one = [7u16];
        let (mut a, mut b) = (vec![0f32; VOCAB], vec![0f32; VOCAB]);
        assert_eq!(rb_step(d1.0, one.as_ptr(), 1, a.as_mut_ptr()), 0);
        assert_eq!(rb_step(d2.0, one.as_ptr(), 1, b.as_mut_ptr()), 0);
        assert_eq!(a, b, "prefill left different carried state");
    }

    #[test]
    fn prefill_checks_arguments_and_spans_tiles() {
        let one = [1u16];
        let mut out = vec![0f32; VOCAB];
        assert_eq!(
            rb_prefill(ptr::null_mut(), one.as_ptr(), 1, out.as_mut_ptr()),
            1
        );
        let Some(d) = open() else { return };
        assert_eq!(rb_prefill(d.0, one.as_ptr(), 0, out.as_mut_ptr()), 1);
        assert_eq!(rb_prefill(d.0, ptr::null(), 1, out.as_mut_ptr()), 1);
        assert_eq!(rb_prefill(d.0, one.as_ptr(), 1, ptr::null_mut()), 1);
        // Three tiles' worth in one call: the entry point rb_step refuses.
        let toks = vec![2u16; 150];
        assert_eq!(
            rb_prefill(d.0, toks.as_ptr(), toks.len(), out.as_mut_ptr()),
            0
        );
        assert_eq!(rb_position(d.0), 150);
    }

    #[test]
    fn prefill_pick_matches_banded_pick() {
        let (Some(d1), Some(d2)) = (open(), open()) else {
            return;
        };
        let toks: Vec<u16> = (0..140).map(|i| (40 + (i * 5) % 180) as u16).collect();
        let mut mask = vec![0u8; VOCAB];
        for b in 32..128 {
            mask[b] = 1;
        }
        let (mut tok1, mut lp1) = (0u16, 0f32);
        assert_eq!(
            rb_prefill_pick(
                d1.0,
                toks.as_ptr(),
                toks.len(),
                mask.as_ptr(),
                &mut tok1,
                &mut lp1
            ),
            0
        );
        let mut row = vec![0f32; VOCAB];
        step_banded(d2.0, &toks, &mut row);
        let (tok2, lp2) = model::pick_token(&row, Some(&mask));
        assert_eq!((tok1, lp1), (tok2 as u16, lp2));
    }

    #[test]
    fn band_edge_is_refused() {
        let Some(d) = open() else { return };
        // The shipped geometry has band == tile; shrink the band so the band
        // check is the one that fires (16 + 17 fits the tile, not the band).
        unsafe { (*d.0).cfg.band = 32 };
        let mut out = vec![0f32; VOCAB];
        let first = [3u16; 16];
        assert_eq!(rb_step(d.0, first.as_ptr(), 16, out.as_mut_ptr()), 0);
        let second = [4u16; 17];
        assert_eq!(rb_step(d.0, second.as_ptr(), 17, out.as_mut_ptr()), 2);
        // The refused call did not advance. Reaching the band edge exactly
        // (t = 32) is allowed, and a new band starts there.
        assert_eq!(rb_step(d.0, first.as_ptr(), 16, out.as_mut_ptr()), 0);
    }

    #[test]
    fn step_pick_matches_scalar_reference() {
        let (Some(d1), Some(d2), Some(d3)) = (open(), open(), open()) else {
            return;
        };
        let toks = [40u16, 41, 42];
        let mut all = vec![0f32; toks.len() * VOCAB];
        assert_eq!(
            rb_step_all(d1.0, toks.as_ptr(), toks.len(), all.as_mut_ptr()),
            0
        );
        let row = &all[(toks.len() - 1) * VOCAB..];

        let mut tok = 0u16;
        let mut lp = 0f32;
        assert_eq!(
            rb_step_pick(
                d2.0,
                toks.as_ptr(),
                toks.len(),
                ptr::null(),
                &mut tok,
                &mut lp
            ),
            0
        );
        assert_eq!(tok as usize, argmax(row));
        assert!((lp - logprob(row, tok as usize)).abs() < 1e-3, "{lp}");

        let best = argmax(row);
        let mut mask = [1u8; VOCAB];
        mask[best] = 0;
        let mut tok2 = 0u16;
        let mut lp2 = 0f32;
        assert_eq!(
            rb_step_pick(
                d3.0,
                toks.as_ptr(),
                toks.len(),
                mask.as_ptr(),
                &mut tok2,
                &mut lp2
            ),
            0
        );
        assert_ne!(tok2 as usize, best);
        assert_eq!(tok2 as usize, argmax_masked(row, &mask));
        assert!((lp2 - logprob_masked(row, tok2 as usize, &mask)).abs() < 1e-3);

        // An all-zero mask is refused before the decoder advances.
        let before = rb_position(d3.0);
        let zero = [0u8; VOCAB];
        assert_eq!(
            rb_step_pick(
                d3.0,
                toks.as_ptr(),
                toks.len(),
                zero.as_ptr(),
                &mut tok2,
                &mut lp2
            ),
            1
        );
        assert_eq!(rb_position(d3.0), before);
        // The probability output is optional.
        assert_eq!(
            rb_step_pick(
                d1.0,
                toks[..1].as_ptr(),
                1,
                ptr::null(),
                &mut tok2,
                ptr::null_mut()
            ),
            0
        );
    }

    #[test]
    fn sample_ffi_replays_a_seed_and_respects_its_bounds() {
        let (Some(d1), Some(d2), Some(d3)) = (open(), open(), open()) else {
            return;
        };
        let prompt = [EOT as u16, 32, 33, 34, 35];
        let opts = RbSampleOpts {
            temperature: 0.8,
            top_p: 0.9,
            seed: 7,
            max_new: 16,
        };
        let mut a = [0u16; 16];
        let mut b = [0u16; 16];
        let mut c = [0u16; 16];
        let (mut la, mut lb, mut lc) = (0usize, 0usize, 0usize);
        assert_eq!(
            rb_sample(
                d1.0,
                prompt.as_ptr(),
                prompt.len(),
                &opts,
                a.as_mut_ptr(),
                &mut la
            ),
            0
        );
        assert_eq!(
            rb_sample(
                d2.0,
                prompt.as_ptr(),
                prompt.len(),
                &opts,
                b.as_mut_ptr(),
                &mut lb
            ),
            0
        );
        assert_eq!(la, lb);
        assert_eq!(&a[..la], &b[..lb]);
        assert!(la > 0 && la <= opts.max_new);
        assert!(a[..la].iter().all(|&t| t < EOT as u16));

        let other = RbSampleOpts { seed: 8, ..opts };
        assert_eq!(
            rb_sample(
                d3.0,
                prompt.as_ptr(),
                prompt.len(),
                &other,
                c.as_mut_ptr(),
                &mut lc
            ),
            0
        );
        assert_ne!(&a[..la], &c[..lc], "a different seed drew the same ids");

        // Zero work is a successful empty call; invalid options are refused.
        let mut len = 99usize;
        let empty = RbSampleOpts { max_new: 0, ..opts };
        assert_eq!(
            rb_sample(
                d1.0,
                prompt.as_ptr(),
                prompt.len(),
                &empty,
                a.as_mut_ptr(),
                &mut len
            ),
            0
        );
        assert_eq!(len, 0);
        let bad = RbSampleOpts {
            temperature: -1.0,
            ..opts
        };
        assert_eq!(
            rb_sample(
                d1.0,
                prompt.as_ptr(),
                prompt.len(),
                &bad,
                a.as_mut_ptr(),
                &mut len
            ),
            1
        );
        assert_eq!(
            rb_sample(
                d1.0,
                prompt.as_ptr(),
                prompt.len(),
                &opts,
                a.as_mut_ptr(),
                ptr::null_mut()
            ),
            1
        );
    }

    #[test]
    fn snapshot_restores_identically_and_is_isolated() {
        let (Some(d1), Some(d2)) = (open(), open()) else {
            return;
        };
        let mut out = vec![0f32; VOCAB];
        let warm = [10u16, 11, 12];
        assert_eq!(
            rb_step(d1.0, warm.as_ptr(), warm.len(), out.as_mut_ptr()),
            0
        );
        let mut snap: *mut c_void = ptr::null_mut();
        assert_eq!(rb_snapshot(d1.0, &mut snap), 0);
        assert!(!snap.is_null());
        assert_eq!(rb_snapshot(d1.0, ptr::null_mut()), 1);
        assert_eq!(rb_restore(d1.0, ptr::null()), 1);

        let probe = [20u16, 21, 22, 23];
        let mut after = vec![0f32; probe.len() * VOCAB];
        assert_eq!(
            rb_step_all(d1.0, probe.as_ptr(), probe.len(), after.as_mut_ptr()),
            0
        );
        assert_eq!(rb_restore(d1.0, snap), 0);
        let mut replay = vec![0f32; probe.len() * VOCAB];
        assert_eq!(
            rb_step_all(d1.0, probe.as_ptr(), probe.len(), replay.as_mut_ptr()),
            0
        );
        assert_eq!(after, replay, "restore did not replay the same logits");

        // d2 never saw the warm-up: a self-contained snapshot must still
        // reproduce the same continuation there.
        assert_eq!(rb_restore(d2.0, snap), 0);
        let mut isolated = vec![0f32; probe.len() * VOCAB];
        assert_eq!(
            rb_step_all(d2.0, probe.as_ptr(), probe.len(), isolated.as_mut_ptr()),
            0
        );
        assert_eq!(isolated, replay, "snapshot was not self-contained");

        // A different geometry is refused rather than copied into mismatched
        // strides.
        let tile = unsafe { (*d2.0).cfg.tile };
        unsafe { (*d2.0).cfg.tile = tile + 1 };
        assert_eq!(rb_restore(d2.0, snap), 1);
        unsafe { (*d2.0).cfg.tile = tile };
        // The carry split is geometry too, even when the ring size it derives
        // happens to be unchanged.
        let win_kv = unsafe { (*d2.0).cfg.win_kv };
        unsafe { (*d2.0).cfg.win_kv = win_kv + 1 };
        assert_eq!(rb_restore(d2.0, snap), 1);
        unsafe { (*d2.0).cfg.win_kv = win_kv };
        // The persistent index's geometry is part of the tag too: one table
        // row means a different thing under another key width, way count or
        // value mode, so each one alone must refuse the restore.
        let (key_order, ways, val) = unsafe {
            (
                (*d2.0).cfg.key_order,
                (*d2.0).cfg.index_ways,
                (*d2.0).cfg.index_val,
            )
        };
        unsafe { (*d2.0).cfg.key_order = key_order + 1 };
        assert_eq!(rb_restore(d2.0, snap), 1, "key_order is not in the tag");
        unsafe { (*d2.0).cfg.key_order = key_order };
        unsafe { (*d2.0).cfg.index_ways = 2 };
        assert_eq!(rb_restore(d2.0, snap), 1, "index_ways is not in the tag");
        unsafe { (*d2.0).cfg.index_ways = ways };
        unsafe { (*d2.0).cfg.index_val = crate::model::IndexVal::Byte };
        assert_eq!(rb_restore(d2.0, snap), 1, "index_val is not in the tag");
        unsafe { (*d2.0).cfg.index_val = val };
        assert_eq!(rb_restore(d2.0, snap), 0);

        // Restoring again proves the snapshot was cloned, not consumed.
        assert_eq!(rb_restore(d1.0, snap), 0);
        rb_snap_free(snap);
        rb_snap_free(ptr::null_mut());
    }

    /// The traced pick validates like the plain one, and a dump with no
    /// pointer head reports that instead of writing a made-up record.
    #[test]
    fn step_pick_trace_validates_and_needs_a_pointer_head() {
        assert_eq!(
            rb_step_pick_trace(
                ptr::null_mut(),
                ptr::null(),
                1,
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut()
            ),
            1
        );
        let Some(d) = open() else { return };
        let toks = [5u16, 6];
        let mut tok = 0u16;
        let mut lp = 0f32;
        let mut rec = [0f32; 8];
        // Null trace buffer is a bad argument, not a crash.
        assert_eq!(
            rb_step_pick_trace(
                d.0,
                toks.as_ptr(),
                toks.len(),
                ptr::null(),
                &mut tok,
                &mut lp,
                ptr::null_mut()
            ),
            1
        );
        let before = rb_position(d.0);
        assert_eq!(
            rb_step_pick_trace(
                d.0,
                toks.as_ptr(),
                toks.len(),
                ptr::null(),
                &mut tok,
                &mut lp,
                rec.as_mut_ptr()
            ),
            1,
            "the shipped arm has no pointer head"
        );
        assert_eq!(rb_position(d.0), before, "a refused call did not advance");
    }

    #[test]
    fn abi_version_and_features() {
        // 6 adds the prefix-snapshot cache and the flagged masked sampler
        // beside rb_sample (5) and rb_step_pick_trace.
        assert_eq!(rb_abi_version(), 6);
        assert_eq!(rb_features(ptr::null_mut()), 0);
        let Some(d) = open() else { return };
        let f = rb_features(d.0);
        assert!(f & 4 != 0, "the shipped arm has an exact bank: {f:#x}");
        assert!(f & 16 != 0, "the shipped arm has a MoE pool: {f:#x}");
        assert!(f & 512 != 0, "thinking is always supported: {f:#x}");
    }

    #[test]
    fn think_and_feature_config_are_validated() {
        assert_eq!(rb_set_think(ptr::null_mut(), 0, 1, 0.0, -1, -1), 1);
        assert_eq!(rb_set_features(ptr::null_mut(), 0), 1);
        let Some(d) = open() else { return };
        assert_eq!(rb_set_think(d.0, 9, 1, 0.0, -1, -1), 1, "unknown mode");
        assert_eq!(rb_set_think(d.0, 1, 0, 0.0, -1, -1), 1, "zero steps");
        assert_eq!(rb_set_think(d.0, 1, 1, -0.1, -1, -1), 1, "anchor below 0");
        assert_eq!(rb_set_think(d.0, 1, 1, 1.1, -1, -1), 1, "anchor above 1");
        assert_eq!(rb_set_think(d.0, 1, 1, f32::NAN, -1, -1), 1, "NaN anchor");
        assert_eq!(rb_set_think(d.0, 3, 2, 0.0, 5, 2), 1, "inverted window");
        assert_eq!(
            rb_set_think(d.0, 3, 2, 0.0, 0, 999),
            1,
            "window past the last layer"
        );
        assert_eq!(rb_set_think(d.0, 1, 2, 0.0, -1, -1), 0);
        assert_eq!(rb_set_think(d.0, 2, 2, 0.5, -1, -1), 0);
        assert_eq!(rb_set_think(d.0, 3, 2, 0.0, -1, -1), 0);
        assert_eq!(rb_set_think(d.0, 0, 1, 0.0, -1, -1), 0);
        // The active mask does not change capability.
        let before = rb_features(d.0);
        assert_eq!(rb_set_features(d.0, 0), 0);
        assert_eq!(rb_features(d.0), before);
        assert_eq!(rb_set_features(d.0, 0xffff_ff00), 0);
    }

    /// The C signatures callers bind to, as Rust types: a change here is the
    /// ABI break `rb_abi_version` exists to announce.
    #[test]
    fn abi_signatures_are_stable() {
        let _: extern "C" fn() -> u32 = rb_abi_version;
        let _: extern "C" fn() -> u32 = rb_vocab;
        let _: extern "C" fn(*const c_char) -> *mut Decoder = rb_open;
        let _: extern "C" fn(*mut Decoder) = rb_reset;
        let _: extern "C" fn(*mut Decoder) = rb_free;
        let _: extern "C" fn(*mut Decoder) -> u64 = rb_position;
        let _: extern "C" fn(*mut Decoder) -> u64 = rb_window;
        let _: extern "C" fn(*mut Decoder, *const u16, usize, *mut f32) -> i32 = rb_step;
        let _: extern "C" fn(*mut Decoder, *const u16, usize, *mut f32) -> i32 = rb_step_all;
        let _: extern "C" fn(
            *mut Decoder,
            *const u16,
            usize,
            *const u8,
            *mut u16,
            *mut f32,
        ) -> i32 = rb_step_pick;
        let _: extern "C" fn(
            *mut Decoder,
            *const u16,
            usize,
            *const u8,
            *mut u16,
            *mut f32,
            *mut f32,
        ) -> i32 = rb_step_pick_trace;
        let _: extern "C" fn(
            *mut Decoder,
            *const u16,
            usize,
            *const RbSampleOpts,
            *mut u16,
            *mut usize,
        ) -> i32 = rb_sample;
        let _: extern "C" fn(
            *mut Decoder,
            *const u16,
            usize,
            *const RbSampleOpts,
            *const RbMaskDfa,
            *mut u16,
            *mut usize,
        ) -> i32 = rb_sample_masked;
        let _: extern "C" fn(*mut Decoder) -> u32 = rb_features;
        let _: extern "C" fn(*mut Decoder, i32, u32, f32, i32, i32) -> i32 = rb_set_think;
        let _: extern "C" fn(*mut Decoder, u32) -> i32 = rb_set_features;
        let _: extern "C" fn(*mut Decoder, *mut *mut c_void) -> i32 = rb_snapshot;
        let _: extern "C" fn(*mut Decoder, *const c_void) -> i32 = rb_restore;
        let _: extern "C" fn(*mut c_void) = rb_snap_free;
        let _: extern "C" fn(
            *const c_char,
            *const c_char,
            usize,
            u64,
            usize,
        ) -> *mut prefix_cache::PrefixCache = rb_prefix_cache_open;
        let _: extern "C" fn(*mut prefix_cache::PrefixCache) = rb_prefix_cache_free;
        let _: extern "C" fn(
            *mut prefix_cache::PrefixCache,
            *mut Decoder,
            *const c_char,
            *const c_char,
            *const c_char,
            *const u16,
            usize,
        ) -> i32 = rb_prefix_cache_put;
        let _: extern "C" fn(
            *mut prefix_cache::PrefixCache,
            *mut Decoder,
            *const c_char,
            *const c_char,
            *const c_char,
            *const u16,
            usize,
        ) -> i32 = rb_prefix_cache_get;
        let _: extern "C" fn(
            *mut prefix_cache::PrefixCache,
            *mut prefix_cache::RbPrefixStats,
        ) -> i32 = rb_prefix_cache_stats;
        let _: extern "C" fn(
            *mut prefix_cache::PrefixCache,
            *const c_char,
            *const c_char,
            *const c_char,
        ) -> u64 = rb_prefix_cache_purge;
    }

    /// The C surface of the prefix cache: a hit restores, a different tenant
    /// misses, stats report it, and a purge removes only that tenant's entry.
    #[test]
    fn prefix_cache_ffi_round_trips_and_counts() {
        let Some(d) = open() else { return };
        let model = CString::new("ffi-model").unwrap();
        let c = rb_prefix_cache_open(
            ptr::null(),
            model.as_ptr(),
            1 << 26,
            0,
            0,
        );
        assert!(!c.is_null());
        let org = CString::new("acme").unwrap();
        let owner = CString::new("alice").unwrap();
        let scope = CString::new("decode").unwrap();
        let other = CString::new("globex").unwrap();

        let toks: Vec<u16> = (0..64).map(|i| (i * 3 % 256) as u16).collect();
        let mut row = vec![0f32; VOCAB];
        assert_eq!(
            rb_step(d.0, toks.as_ptr(), toks.len(), row.as_mut_ptr()),
            0
        );
        assert_eq!(
            rb_prefix_cache_put(
                c,
                d.0,
                org.as_ptr(),
                owner.as_ptr(),
                scope.as_ptr(),
                toks.as_ptr(),
                toks.len()
            ),
            0
        );
        rb_reset(d.0);
        assert_eq!(
            rb_prefix_cache_get(
                c,
                d.0,
                org.as_ptr(),
                owner.as_ptr(),
                scope.as_ptr(),
                toks.as_ptr(),
                toks.len()
            ),
            0
        );
        assert_eq!(rb_position(d.0), toks.len() as u64);
        rb_reset(d.0);
        assert_eq!(
            rb_prefix_cache_get(
                c,
                d.0,
                other.as_ptr(),
                owner.as_ptr(),
                scope.as_ptr(),
                toks.as_ptr(),
                toks.len()
            ),
            1
        );
        let mut stats = prefix_cache::RbPrefixStats::default();
        assert_eq!(rb_prefix_cache_stats(c, &mut stats), 0);
        assert_eq!(stats.puts, 1);
        assert_eq!(stats.hits, 1);
        assert_eq!(stats.entries, 1);
        assert_eq!(
            rb_prefix_cache_purge(c, org.as_ptr(), owner.as_ptr(), scope.as_ptr()),
            1
        );
        assert_eq!(rb_prefix_cache_stats(c, &mut stats), 0);
        assert_eq!(stats.entries, 0);
        rb_prefix_cache_free(c);
    }

    #[test]
    fn masked_ffi_matches_unmasked_when_the_grammar_allows_everything() {
        let (Some(d1), Some(d2)) = (open(), open()) else {
            return;
        };
        // 257 states of a one-byte-always-legal grammar is wasteful; build the
        // all-allowed table directly: every byte from one state to itself,
        // termination legal.
        let mut allowed = vec![0u8; 32];
        for i in 0..256 {
            allowed[i / 8] |= 1 << (i % 8);
        }
        let term = [1u8];
        let trans = vec![0u32; 256];
        let dfa = RbMaskDfa {
            n_states: 1,
            start: 0,
            term: term.as_ptr(),
            allowed: allowed.as_ptr(),
            trans: trans.as_ptr(),
        };
        let prompt = [EOT as u16, 32, 33, 34, 35];
        let opts = RbSampleOpts {
            temperature: 0.9,
            top_p: 1.0,
            seed: 5,
            max_new: 12,
        };
        let mut a = [0u16; 12];
        let mut b = [0u16; 12];
        let (mut la, mut lb) = (0usize, 0usize);
        assert_eq!(
            rb_sample(d1.0, prompt.as_ptr(), prompt.len(), &opts, a.as_mut_ptr(), &mut la),
            0
        );
        assert_eq!(
            rb_sample_masked(
                d2.0,
                prompt.as_ptr(),
                prompt.len(),
                &opts,
                &dfa,
                b.as_mut_ptr(),
                &mut lb
            ),
            0
        );
        assert_eq!(la, lb);
        assert_eq!(&a[..la], &b[..lb]);
    }

    #[test]
    fn masked_ffi_refuses_a_table_whose_transition_is_missing() {
        let Some(d) = open() else {
            return;
        };
        // The mask allows 'a' but the transition table has no entry for it:
        // the call reports 3 instead of emitting a byte it cannot follow.
        let mut allowed = vec![0u8; 32];
        allowed[b'a' as usize / 8] |= 1 << (b'a' as usize % 8);
        let term = [0u8];
        let trans = vec![NO_STATE; 256];
        let dfa = RbMaskDfa {
            n_states: 1,
            start: 0,
            term: term.as_ptr(),
            allowed: allowed.as_ptr(),
            trans: trans.as_ptr(),
        };
        let prompt = [EOT as u16, 32, 33];
        let opts = RbSampleOpts {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_new: 4,
        };
        let mut out = [0u16; 4];
        let mut len = 0usize;
        assert_eq!(
            rb_sample_masked(
                d.0,
                prompt.as_ptr(),
                prompt.len(),
                &opts,
                &dfa,
                out.as_mut_ptr(),
                &mut len
            ),
            3
        );
    }

    /// A forced byte is only one when the state allows exactly one byte, is
    /// not terminal (newline/EOT would be legal there) and has a transition.
    #[test]
    fn forced_byte_requires_a_unique_nonterminal_transition() {
        let dfa = TestDfa::literals(&[b"ab"]);
        let t = dfa.table();
        // State 0 allows 'a' only: forced.
        assert_eq!(forced_byte(&t, 0), Some((b'a' as u16, 1)));
        // A state that allows many bytes is never forced.
        let mut many_bits = vec![0u8; 32];
        for i in 0..256 {
            many_bits[i / 8] |= 1 << (i % 8);
        }
        let many_term = [0u8];
        let many_trans = vec![0u32; 256];
        let many = RbMaskDfa {
            n_states: 1,
            start: 0,
            term: many_term.as_ptr(),
            allowed: many_bits.as_ptr(),
            trans: many_trans.as_ptr(),
        };
        assert_eq!(forced_byte(&many, 0), None);
        // A terminal state has termination legal, so it is never forced.
        let one = TestDfa::literals(&[b"z"]);
        let t1 = one.table();
        assert_eq!(forced_byte(&t1, 0), Some((b'z' as u16, 1)));
        assert_eq!(forced_byte(&t1, 1), None);
        // A mask without a transition is not a forced byte: the per-byte path
        // must be the one that reports the dead table.
        let mut allowed = vec![0u8; 32];
        allowed[b'a' as usize / 8] |= 1 << (b'a' as usize % 8);
        let term = [0u8];
        let trans = vec![NO_STATE; 256];
        let dead = RbMaskDfa {
            n_states: 1,
            start: 0,
            term: term.as_ptr(),
            allowed: allowed.as_ptr(),
            trans: trans.as_ptr(),
        };
        assert_eq!(forced_byte(&dead, 0), None);
    }

    /// The sequence-level parity gate: batching forced runs must emit exactly
    /// what the per-byte loop emits. It is not a logit gate - a batched forward
    /// reassociates its sums - so the contract is the bytes.
    #[test]
    fn batched_forced_runs_match_the_per_byte_sequence() {
        let (Some(d1), Some(d2)) = (open(), open()) else {
            return;
        };
        let grammar = TestDfa::literals(&[b"add milk to my list", b"add eggs to my list"]);
        let t = grammar.table();
        // The shared "add " head is one forced run, so the flag has something
        // to batch; a grammar of one-byte branches would pass trivially.
        let mut sid = t.start;
        let mut run = 0;
        while let Some((_, next)) = forced_byte(&t, sid) {
            run += 1;
            sid = next;
        }
        assert!(run >= 2, "the grammar has no forced run to batch: {run}");

        let prompt = [EOT as u16, 32, 33, 34, 35, 36];
        let mut a = [0u16; 24];
        let mut b = [0u16; 24];
        for (temperature, seed) in [(0.0f32, 0u64), (0.0, 7), (0.8, 5)] {
            let opts = RbSampleOpts {
                temperature,
                top_p: 1.0,
                seed,
                max_new: 24,
            };
            let (mut la, mut lb) = (0usize, 0usize);
            rb_reset(d1.0);
            rb_reset(d2.0);
            assert_eq!(
                rb_sample_masked(
                    d1.0,
                    prompt.as_ptr(),
                    prompt.len(),
                    &opts,
                    &t,
                    a.as_mut_ptr(),
                    &mut la
                ),
                0
            );
            assert_eq!(
                rb_sample_masked_ex(
                    d2.0,
                    prompt.as_ptr(),
                    prompt.len(),
                    &opts,
                    &t,
                    RB_MASKED_BATCH_FORCED,
                    b.as_mut_ptr(),
                    &mut lb
                ),
                0
            );
            assert_eq!(la, lb, "length differs at temperature {temperature}");
            assert_eq!(
                &a[..la],
                &b[..lb],
                "batched output differs at temperature {temperature} seed {seed}"
            );
            assert!(la > 0);
        }
    }
}
