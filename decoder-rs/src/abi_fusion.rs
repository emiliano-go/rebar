use crate::fusion;
use crate::model::Decoder;

// ---------------------------------------------------------------------------
// Deep-fusion ABI
//
// The optional entry points are additive: a caller feature-detects them by
// symbol presence (organ/decoder_rs_runtime.py binds each with _bind and
// reports supports_fusion), so a library without them keeps the baseline path
// instead of failing to load.
// ---------------------------------------------------------------------------

/// The residual width `d` this handle computes with, or 0 for a null handle.
///
/// Deep fusion (`rb_fusion_set`) needs rows of exactly this width, and the
/// adapter that builds them lives on the Python side, so the width is asked
/// for instead of being duplicated in a constant there.
#[no_mangle]
pub extern "C" fn rb_dim(d: *mut Decoder) -> u32 {
    if d.is_null() {
        return 0;
    }
    unsafe { (*d).cfg.d as u32 }
}

/// One token's input embedding row into `out` (`rb_dim` floats).
///
/// The deep-fusion adapter reads this to build memory rows in the decoder's
/// own residual space. Returns 0 on success, 1 on a null argument or a token
/// outside the vocabulary.
#[no_mangle]
pub extern "C" fn rb_embed(d: *mut Decoder, token: u16, out: *mut f32) -> i32 {
    if d.is_null() || out.is_null() {
        return 1;
    }
    let dec = unsafe { &*d };
    let Some(row) = dec.embedding(token) else {
        return 1;
    };
    unsafe { std::ptr::copy_nonoverlapping(row.as_ptr(), out, row.len()) };
    0
}

/// Inject organ-computed memory rows into the input residual.
///
/// `positions[i]` is the absolute token position the row
/// `rows[i * dim..(i + 1) * dim]` belongs to; a position the decoder has
/// already passed (or has not reached) is ignored by that call. `dim` must be
/// [`rb_dim`]'s width. `gain` scales every row, so 0 is exactly the baseline
/// path. Passing `n_rows == 0` clears the memory. The memory is transient
/// configuration, like the think recipe: it is not part of a snapshot, and
/// `rb_fusion_clear` restores the baseline.
///
/// Returns 0 on success, 1 on bad arguments (null handle/pointers, a wrong
/// width, a non-finite gain, or rows that do not match positions).
#[no_mangle]
pub extern "C" fn rb_fusion_set(
    d: *mut Decoder,
    positions: *const u32,
    rows: *const f32,
    n_rows: usize,
    dim: usize,
    gain: f32,
) -> i32 {
    if d.is_null() {
        return 1;
    }
    let dec = unsafe { &mut *d };
    if n_rows == 0 {
        dec.fusion = None;
        return 0;
    }
    if positions.is_null() || rows.is_null() || dim != dec.cfg.d {
        return 1;
    }
    let positions = unsafe { std::slice::from_raw_parts(positions, n_rows) }.to_vec();
    let rows = unsafe { std::slice::from_raw_parts(rows, n_rows * dim) }.to_vec();
    match fusion::FusionMemory::new(positions, rows, dim, gain) {
        Some(mem) => {
            dec.fusion = Some(mem);
            0
        }
        None => 1,
    }
}

/// Drop the injected memory: the next call is the baseline path again.
#[no_mangle]
pub extern "C" fn rb_fusion_clear(d: *mut Decoder) {
    if d.is_null() {
        return;
    }
    unsafe { &mut *d }.fusion = None;
}

/// How many memory rows are currently set (0 when cleared).
#[no_mangle]
pub extern "C" fn rb_fusion_rows(d: *mut Decoder) -> usize {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }
        .fusion
        .as_ref()
        .map(|m| m.len())
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// CrossFusion ABI (cargo feature `cross-fusion`)
//
// Like the memory rows above, the entry points are additive and optional:
// a caller negotiates with FEATURE_CROSS_FUSION in `rb_features` and binds
// these symbols only when they exist. The injector is configuration, not
// state: a snapshot does not carry it, and a handle without it is the
// baseline path bit for bit.
// ---------------------------------------------------------------------------

/// Install one CrossFusion injector on `layer`.
///
/// `weights` is `[Wq; Wk; Wv; Wo; gate]`, each projection `d * d` and the gate
/// `d` floats, row-major; `mem` is `m * d` memory-token rows and `mask` is `m`
/// bytes (non-zero = visible, null = all visible). `heads` must divide the
/// handle's width. `m == 0` clears the injector. The injector takes effect
/// only while FEATURE_CROSS_FUSION is in the active feature mask
/// (`rb_set_features`).
///
/// Returns 0 on success, 1 on bad arguments or a shape mismatch.
#[cfg(feature = "cross-fusion")]
#[no_mangle]
pub extern "C" fn rb_cross_fusion_set(
    d: *mut Decoder,
    layer: usize,
    heads: usize,
    weights: *const f32,
    mem: *const f32,
    mask: *const u8,
    m: usize,
) -> i32 {
    use crate::cross_fusion::CrossFusion;
    if d.is_null() || weights.is_null() {
        return 1;
    }
    let dec = unsafe { &mut *d };
    if m == 0 {
        dec.cross_fusion = None;
        return 0;
    }
    if mem.is_null() || layer >= dec.cfg.layers {
        return 1;
    }
    let dim = dec.cfg.d;
    let w = unsafe { std::slice::from_raw_parts(weights, 4 * dim * dim + dim) };
    let memory = unsafe { std::slice::from_raw_parts(mem, m * dim) };
    let mask = if mask.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(mask, m) })
    };
    match CrossFusion::new(layer, heads, dim, dec.cfg.layers, w, memory, mask, m) {
        Some(cf) => {
            dec.cross_fusion = Some(cf);
            0
        }
        None => 1,
    }
}

/// Drop the CrossFusion injector: the next call is the baseline path again.
#[cfg(feature = "cross-fusion")]
#[no_mangle]
pub extern "C" fn rb_cross_fusion_clear(d: *mut Decoder) {
    if d.is_null() {
        return;
    }
    unsafe { &mut *d }.cross_fusion = None;
}

/// Memory rows the configured injector reads (0 when none is configured).
#[cfg(feature = "cross-fusion")]
#[no_mangle]
pub extern "C" fn rb_cross_fusion_rows(d: *mut Decoder) -> usize {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }
        .cross_fusion
        .as_ref()
        .map(|c| c.rows())
        .unwrap_or(0)
}

/// The active injector's identity (0 when it cannot change a computation).
///
/// This is the value the prefix cache and snapshot geometry mix in, exposed so
/// a caller can compare two handles before sharing a snapshot.
#[cfg(feature = "cross-fusion")]
#[no_mangle]
pub extern "C" fn rb_cross_fusion_digest(d: *mut Decoder) -> u64 {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.cross_fusion_identity()
}
