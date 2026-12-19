use crate::VOCAB;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::model::Decoder;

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

pub(crate) const EOT: usize = 256;

/// SplitMix64: small, deterministic, and identical on every platform.
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1): 53 random bits, so 1.0 is never returned.
    pub(crate) fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// The byte model's generation alphabet: every byte plus the stop token.
/// Other specials are not proposals, and letting them through would make the
/// Python caller's `bytes(out)` contract impossible to keep.
pub(crate) fn sample_eligible(i: usize) -> bool {
    i < 256 || i == EOT
}

pub(crate) fn argmax_eligible(logits: &[f32; VOCAB]) -> u16 {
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
pub(crate) fn sample_weights(
    logits: &[f32; VOCAB],
    temperature: f32,
    top_p: f32,
) -> Option<[f64; VOCAB]> {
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

pub(crate) fn sample_token(
    logits: &[f32; VOCAB],
    temperature: f32,
    top_p: f32,
    rng: &mut SplitMix64,
) -> u16 {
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
