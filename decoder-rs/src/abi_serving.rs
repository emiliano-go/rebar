//! C ABI for the unified row-stream serving loop.
//!
//! The loop itself lives in Rust (`model::serving_sched::ServingDecoder`):
//! rows are packed and stepped here, and the caller only samples the logits
//! rows the loop hands back and feeds the chosen byte. A caller that finds no
//! `rb_serve_*` entry points, or `rb_serve_can_batch` returning 0, keeps the
//! serialized per-request path.

use crate::model::serving_sched::{ServeCfg, ServingDecoder};
use crate::model::Decoder;
use crate::VOCAB;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

/// Open a serving loop over a weights dump. Returns null if the dump cannot
/// load. The loop owns its own decoder, so it never aliases the caller's
/// handle.
#[no_mangle]
pub extern "C" fn rb_serve_open(path: *const c_char) -> *mut ServingDecoder {
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let p = unsafe { CStr::from_ptr(path) }
        .to_string_lossy()
        .to_string();
    match catch_unwind(|| Decoder::load(&p)) {
        Ok(Ok(d)) => {
            let cfg = ServeCfg::new(d.cfg.band);
            Box::into_raw(Box::new(ServingDecoder::new(d, cfg)))
        }
        Ok(Err(e)) => {
            eprintln!("rb_serve_open: {e}");
            std::ptr::null_mut()
        }
        Err(_) => {
            eprintln!("rb_serve_open: the loader panicked");
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub extern "C" fn rb_serve_free(sv: *mut ServingDecoder) {
    if sv.is_null() {
        return;
    }
    unsafe {
        drop(Box::from_raw(sv));
    }
}

/// Set the loop's knobs. Returns 0 on success, 1 for a null handle.
#[no_mangle]
pub extern "C" fn rb_serve_configure(
    sv: *mut ServingDecoder,
    cap: u32,
    cap_interactive: u32,
    cap_background: u32,
    floor: u32,
    fill: u32,
) -> i32 {
    if sv.is_null() {
        return 1;
    }
    let sd = unsafe { &mut *sv };
    let band = sd.dec.cfg.band;
    let cap = (cap as usize).clamp(1, band);
    sd.cfg = ServeCfg {
        cap,
        cap_interactive: (cap_interactive as usize).clamp(1, cap),
        cap_background: (cap_background as usize).clamp(1, cap),
        floor: (floor as usize).min(cap),
        fill: (fill as usize).min(cap),
        serial: false,
        memory_prefix: 0,
    };
    0
}

/// 1 when the loop can serve this checkpoint with batched rows, 0 when the
/// caller must keep the serialized path.
#[no_mangle]
pub extern "C" fn rb_serve_can_batch(sv: *mut ServingDecoder) -> i32 {
    if sv.is_null() {
        return 0;
    }
    i32::from(unsafe { &*sv }.can_serve())
}

/// Enqueue a request; returns its id (>= 1), or 0 on a null handle or a bad
/// prompt.
#[no_mangle]
pub extern "C" fn rb_serve_request(
    sv: *mut ServingDecoder,
    prompt: *const u16,
    n: usize,
    max_new: usize,
    interactive: i32,
) -> u64 {
    if sv.is_null() || prompt.is_null() || n == 0 || (prompt as usize) % 2 != 0 {
        return 0;
    }
    let sd = unsafe { &mut *sv };
    let p = unsafe { std::slice::from_raw_parts(prompt, n) };
    sd.open(p.to_vec(), max_new, interactive != 0)
}

/// Hand back the sampled byte for a request the last step produced logits
/// for. Returns 0 on success, 1 for an unknown request.
#[no_mangle]
pub extern "C" fn rb_serve_feed(sv: *mut ServingDecoder, id: u64, tok: u16) -> i32 {
    if sv.is_null() {
        return 1;
    }
    let sd = unsafe { &mut *sv };
    if !sd.reqs.contains_key(&id) {
        return 1;
    }
    sd.feed(id, tok);
    0
}

/// Stop a request and return its session to the pool.
#[no_mangle]
pub extern "C" fn rb_serve_finish(sv: *mut ServingDecoder, id: u64) -> i32 {
    if sv.is_null() {
        return 1;
    }
    unsafe { &mut *sv }.finish(id);
    0
}

/// One band pass. Writes the request id of every produced row to `out_id`
/// and its logits row (VOCAB floats each) to `out_logits`, up to `out_cap`
/// rows. Returns the row count (0 when there is nothing to run), or -1 on a
/// null handle, a short output buffer, or a panic inside the step.
#[no_mangle]
pub extern "C" fn rb_serve_step(
    sv: *mut ServingDecoder,
    out_id: *mut u64,
    out_logits: *mut f32,
    out_cap: usize,
) -> i32 {
    if sv.is_null() || out_id.is_null() || out_logits.is_null() {
        return -1;
    }
    let sd = unsafe { &mut *sv };
    match catch_unwind(AssertUnwindSafe(|| sd.step())) {
        Ok(outs) => {
            if outs.len() > out_cap {
                return -1;
            }
            let ids = unsafe { std::slice::from_raw_parts_mut(out_id, outs.len()) };
            let lg = unsafe { std::slice::from_raw_parts_mut(out_logits, outs.len() * VOCAB) };
            for (k, o) in outs.iter().enumerate() {
                ids[k] = o.id;
                lg[k * VOCAB..(k + 1) * VOCAB].copy_from_slice(&o.logits);
            }
            outs.len() as i32
        }
        Err(_) => -1,
    }
}

#[no_mangle]
pub extern "C" fn rb_serve_in_flight(sv: *mut ServingDecoder) -> u32 {
    if sv.is_null() {
        return 0;
    }
    unsafe { &*sv }.in_flight() as u32
}

#[no_mangle]
pub extern "C" fn rb_serve_waiting(sv: *mut ServingDecoder) -> u32 {
    if sv.is_null() {
        return 0;
    }
    unsafe { &*sv }.waiting() as u32
}

/// Counters of the last steps, in a fixed order: steps, rows, decode rows,
/// prefill rows, admitted, finished, emitted, max rows in a step.
pub const SERVE_STAT_LEN: usize = 8;

#[no_mangle]
pub extern "C" fn rb_serve_stats(sv: *mut ServingDecoder, out: *mut u64, n: usize) -> i32 {
    if sv.is_null() || out.is_null() || n < SERVE_STAT_LEN {
        return 1;
    }
    let s = &unsafe { &*sv }.stats;
    let vals = [
        s.steps,
        s.rows,
        s.decode_rows,
        s.prefill_rows,
        s.admitted,
        s.finished,
        s.emitted,
        s.max_rows as u64,
    ];
    let dst = unsafe { std::slice::from_raw_parts_mut(out, SERVE_STAT_LEN) };
    dst.copy_from_slice(&vals);
    0
}
