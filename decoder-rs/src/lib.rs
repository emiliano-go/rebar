//! C ABI so the Python decoder loop can keep its grammar, cache and proposal
//! parsing while the per-byte arithmetic happens here.
//!
//! The handle owns the KV window, the tile bank and the delta-rule memories, so
//! one `rb_step` per byte replaces one full torch call ladder per byte.

pub mod copy;
pub mod engram;
pub mod model;
pub mod weight;

use std::ffi::{c_char, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

use model::Decoder;

pub const VOCAB: usize = model::VOCAB;
/// Bumped when a caller-visible entry point or its contract changes.
pub const ABI_VERSION: u32 = 3;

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

#[cfg(test)]
mod abi_tests {
    use super::*;
    use std::ffi::CString;
    use std::ptr;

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

    #[test]
    fn abi_version_and_features() {
        assert_eq!(rb_abi_version(), 3);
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
        let _: extern "C" fn(*mut Decoder) -> u32 = rb_features;
        let _: extern "C" fn(*mut Decoder, i32, u32, f32, i32, i32) -> i32 = rb_set_think;
        let _: extern "C" fn(*mut Decoder, u32) -> i32 = rb_set_features;
        let _: extern "C" fn(*mut Decoder, *mut *mut c_void) -> i32 = rb_snapshot;
        let _: extern "C" fn(*mut Decoder, *const c_void) -> i32 = rb_restore;
        let _: extern "C" fn(*mut c_void) = rb_snap_free;
    }
}
