use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::model::{self, Decoder};

/// What this handle can do, as a bitset (see `Decoder::features`), or 0 for a
/// null handle.
#[no_mangle]
pub extern "C" fn rb_features(d: *mut Decoder) -> u32 {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.features()
}

/// The features currently switched on, as opposed to [`rb_features`], which
/// reports what the handle can run. They differ for every optional feature
/// whose default is off (general injection, for one), so a caller that flips
/// one bit must start from this mask, not from the capability mask.
#[no_mangle]
pub extern "C" fn rb_active_features(d: *mut Decoder) -> u32 {
    if d.is_null() {
        return 0;
    }
    unsafe { &*d }.active_feature_mask()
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
/// when their weights/geometry are present, plus 16384 cross fusion when the
/// `cross-fusion` cargo feature is compiled in (the injector itself is still
/// optional configuration, so the bit alone cannot change a byte). A loaded
/// feature is off while its bit is absent from `mask`; clearing a bit never
/// unloads it. Capability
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
pub(crate) struct Snap {
    geom: Geom,
    spec: model::SpecSnapshot,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Geom {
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
    /// Active cross-fusion identity: a restore into a handle configured with
    /// a different injector would reinterpret the restored KV.
    cross_fusion: u64,
    /// Active general-injection identity, for the same reason.
    injection: u64,
    /// Injected deep-fusion memory identity: the KV was computed from a
    /// residual this memory changed, so it is only valid under the same one.
    fusion: u64,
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
            cross_fusion: d.cross_fusion_identity(),
            injection: d.injection_identity(),
            fusion: d.fusion_identity(),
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
