use crate::injection::{InjectError, InjectKind, InjectTarget, ModuleInjection, MAX_RANK};
use crate::model::Decoder;

// ---------------------------------------------------------------------------
// General per-session injection ABI
//
// Additive and optional like every entry point the library grew later: a
// caller feature-detects them by symbol presence and negotiates capability
// with FEATURE_INJECTION in `rb_features`. The injection itself is
// configuration, not state: a snapshot does not carry it, and a handle
// without one is the baseline path bit for bit.
// ---------------------------------------------------------------------------

/// The (in, out) width of one targeted block module, or None when the target
/// does not exist in this geometry.
pub(crate) fn target_dims(cfg: &crate::model::Cfg, target: InjectTarget) -> Option<(usize, usize)> {
    match target {
        InjectTarget::Qkv => Some((cfg.d, 3 * cfg.d)),
        InjectTarget::Out => Some((cfg.d, cfg.d)),
        InjectTarget::W1 => Some((cfg.d, cfg.ffn)),
        InjectTarget::W2 => Some((cfg.ffn, cfg.d)),
    }
}

/// Install one context-generated delta on a block module.
///
/// `layer` is a block index, `target` 0 qkv / 1 out / 2 w1 / 3 w2, and `kind`
/// 1 bias / 2 film / 3 low-rank / 4 steer. `gate` scales the delta; 0 is
/// exactly the baseline. `data` is the flat payload and `(rows, rank, cols)`
/// its declared shape, validated against the target:
/// - bias/steer: rows 1, rank 1, cols `out`, `out` values;
/// - film: rows 2, rank 1, cols `out`, `2 * out` values (scale then shift);
/// - low-rank: rows `out`, rank `r <= 64`, cols `in`,
///   `r * in + out * r` values (A then B).
///
/// The delta is arithmetic on the module's output (and, for low-rank, its
/// input); the loaded weights are never modified. It takes effect only while
/// FEATURE_INJECTION is in the active mask ([`rb_set_features`]), which also
/// resets the session when it changes, because KV computed without the delta
/// cannot be reused with it.
///
/// Returns 0 on success, 1 on bad arguments, 2 for an unknown target/kind or
/// a layer outside the stack, 3 when the handle's payload bound is reached.
/// A refused call leaves the previous injection in place.
#[no_mangle]
pub extern "C" fn rb_inject_set(
    d: *mut Decoder,
    layer: usize,
    target: u32,
    kind: u32,
    gate: f32,
    data: *const f32,
    len: usize,
    rows: usize,
    rank: usize,
    cols: usize,
) -> i32 {
    if d.is_null() || data.is_null() || len == 0 {
        return InjectError::BadArgs.code();
    }
    if layer >= usize::MAX / 2 {
        return InjectError::Unsupported.code();
    }
    let dec = unsafe { &mut *d };
    let Some(target) = InjectTarget::from_u32(target) else {
        return InjectError::Unsupported.code();
    };
    let Some(kind) = InjectKind::from_u32(kind) else {
        return InjectError::Unsupported.code();
    };
    let Some((in_dim, out_dim)) = target_dims(&dec.cfg, target) else {
        return InjectError::Unsupported.code();
    };
    if rank > MAX_RANK {
        return InjectError::BadArgs.code();
    }
    // The length is caller-supplied: refuse an impossible slice before
    // building one, so a bad length cannot read past the buffer.
    let max_len = match kind {
        InjectKind::Bias | InjectKind::Steer => out_dim,
        InjectKind::Film => 2 * out_dim,
        InjectKind::LowRank => MAX_RANK * in_dim + out_dim * MAX_RANK,
    };
    if len > max_len {
        return InjectError::BadArgs.code();
    }
    let payload = unsafe { std::slice::from_raw_parts(data, len) };
    let module = match ModuleInjection::new(kind, gate, payload, rows, rank, cols, in_dim, out_dim)
    {
        Ok(m) => m,
        Err(e) => return e.code(),
    };
    match dec.injection.set(dec.cfg.layers, layer, target, module) {
        Ok(()) => 0,
        Err(e) => e.code(),
    }
}

/// Drop every installed delta. The journal keeps the state before the clear,
/// so [`rb_inject_rollback`] can bring it back.
#[no_mangle]
pub extern "C" fn rb_inject_clear(d: *mut Decoder) {
    if d.is_null() {
        return;
    }
    unsafe { &mut *d }.injection.clear();
}

/// Stable identity of the active injection, or 0 for the identity. The
/// prefix cache and the handle snapshot mix this into their geometry tags, so
/// KV computed under one injector is never served to another; exposed here so
/// a caller can compare two handles before sharing a snapshot.
#[no_mangle]
pub extern "C" fn rb_inject_digest(d: *mut Decoder) -> u64 {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.injection_identity()
}

/// How many module deltas are installed (0 when none).
#[no_mangle]
pub extern "C" fn rb_inject_entries(d: *mut Decoder) -> usize {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.injection.entries()
}

/// Payload size in f32 elements.
#[no_mangle]
pub extern "C" fn rb_inject_bytes(d: *mut Decoder) -> usize {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.injection.bytes()
}

/// How many previous states a rollback can still reach.
#[no_mangle]
pub extern "C" fn rb_inject_journal(d: *mut Decoder) -> usize {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.injection.journal_len()
}

/// Restore the state `steps` mutations back; returns how many were restored.
#[no_mangle]
pub extern "C" fn rb_inject_rollback(d: *mut Decoder, steps: usize) -> usize {
    if d.is_null() {
        return 0;
    }
    unsafe { &mut *d }.injection.rollback(steps)
}

/// Serialize the injection set into `out` as an RBIJ v1 payload and return the
/// number of bytes it needs. Nothing is written when `out` is null or `cap`
/// is smaller than that, so a caller can size the buffer with one call.
#[no_mangle]
pub extern "C" fn rb_inject_encode(d: *mut Decoder, out: *mut u8, cap: usize) -> usize {
    let Some(dec) = (unsafe { d.as_ref() }) else {
        return 0;
    };
    let bytes = dec.injection.encode();
    if !out.is_null() && cap >= bytes.len() {
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len()) };
    }
    bytes.len()
}

/// Replace the injection set with an RBIJ v1 payload (the format
/// [`rb_inject_encode`] writes and `training/fusion/inject_export.py` reads).
/// The header digest must match the body, and the import is journalled.
///
/// Returns 0 on success, 1 on bad arguments or a malformed/mismatched payload.
#[no_mangle]
pub extern "C" fn rb_inject_decode(d: *mut Decoder, data: *const u8, len: usize) -> i32 {
    if d.is_null() || data.is_null() || len == 0 {
        return 1;
    }
    let dec = unsafe { &mut *d };
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    match dec.injection.decode(bytes, dec.cfg.layers) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("rb_inject_decode: {e}");
            1
        }
    }
}

/// Materialize one module's effective affine transform: `out` receives
/// `out_dim * in_dim` row-major weight floats followed by `out_dim` bias
/// floats, with the installed delta folded in. Returns the number of floats
/// needed, so a null `out` sizes the buffer first.
///
/// Returns 0 when the target is unknown, the layer is outside the stack, or
/// f16 mode dropped the f32 masters (`REBAR_RS_F16_KEEP_MASTERS=1` keeps
/// them). The base weight is read, never written: materialization is a copy.
#[no_mangle]
pub extern "C" fn rb_inject_materialize(
    d: *mut Decoder,
    layer: usize,
    target: u32,
    out: *mut f32,
    cap: usize,
) -> usize {
    let Some(dec) = (unsafe { d.as_ref() }) else {
        return 0;
    };
    let Some(target) = InjectTarget::from_u32(target) else {
        return 0;
    };
    let buf: &mut [f32] = if out.is_null() || cap == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(out, cap) }
    };
    dec.materialize_injection(layer, target, buf)
}

/// How many blocks this handle has. The RBIJ header's digest covers it, so a
/// caller writing or reading a checkpoint needs it to agree with the handle.
#[no_mangle]
pub extern "C" fn rb_inject_layers(d: *mut Decoder) -> u32 {
    match unsafe { d.as_ref() } {
        Some(dec) => dec.cfg.layers as u32,
        None => 0,
    }
}

/// The (input, output) width of one injectable module, or 0 when the target
/// is unknown. Written through two out-pointers so a caller can shape a
/// payload without hard-coding the geometry.
#[no_mangle]
pub extern "C" fn rb_inject_dims(
    d: *mut Decoder,
    target: u32,
    in_dim: *mut u32,
    out_dim: *mut u32,
) -> i32 {
    let Some(dec) = (unsafe { d.as_ref() }) else {
        return 0;
    };
    let Some(target) = InjectTarget::from_u32(target) else {
        return 0;
    };
    let Some((i, o)) = target_dims(&dec.cfg, target) else {
        return 0;
    };
    if !in_dim.is_null() {
        unsafe { *in_dim = i as u32 };
    }
    if !out_dim.is_null() {
        unsafe { *out_dim = o as u32 };
    }
    1
}

/// Whether the handle keeps its f32 weight masters alongside the f16 copies.
///
/// f16 mode normally drops the f32 tensors it converted (they are dead weight
/// for decoding). A caller that wants to materialize or export effective
/// weights can opt in with `REBAR_RS_F16_KEEP_MASTERS=1`; additive injection
/// does not need them, because its deltas are applied in f32 after the f16
/// matmul. Returns 1 when masters are kept, 0 otherwise.
#[no_mangle]
pub extern "C" fn rb_masters_kept(d: *mut Decoder) -> u32 {
    if d.is_null() {
        return 0;
    }
    u32::from(unsafe { &*d }.masters_kept())
}

/// The effective input residual width, exposed again here so a caller of the
/// injection ABI does not have to link the fusion section to validate a
/// payload. Same contract as [`rb_dim`](crate::rb_dim).
#[no_mangle]
pub extern "C" fn rb_inject_dim(d: *mut Decoder) -> u32 {
    if d.is_null() {
        return 0;
    }
    unsafe { (*d).cfg.d as u32 }
}
