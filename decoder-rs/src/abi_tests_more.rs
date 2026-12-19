use super::abi_mask::forced_byte;
use super::abi_sample::EOT;
use super::abi_tests::*;
use super::*;
use crate::model::Decoder;
use std::ffi::{c_char, c_void, CString};
use std::ptr;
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

    // An injected deep-fusion memory changes the KV, so a snapshot taken
    // under one memory must not be restored under another (or the baseline).
    let dim = rb_dim(d1.0) as usize;
    let pos = [0u32];
    let rows = vec![0.25f32; dim];
    assert_eq!(
        rb_fusion_set(d1.0, pos.as_ptr(), rows.as_ptr(), 1, dim, 1.0),
        0
    );
    let mut fused_snap: *mut c_void = ptr::null_mut();
    assert_eq!(rb_snapshot(d1.0, &mut fused_snap), 0);
    rb_fusion_clear(d1.0);
    assert_eq!(
        rb_restore(d1.0, fused_snap),
        1,
        "a fused snapshot was restored into the baseline"
    );
    assert_eq!(
        rb_fusion_set(d1.0, pos.as_ptr(), rows.as_ptr(), 1, dim, 1.0),
        0
    );
    assert_eq!(
        rb_restore(d1.0, fused_snap),
        0,
        "the same memory must restore its own snapshot"
    );
    rb_fusion_clear(d1.0);
    rb_snap_free(fused_snap);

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

/// Deep fusion: the organ's memory rows are optional, width-checked, and
/// exactly the baseline at zero gain or after a clear.
#[test]
fn fusion_memory_is_optional_and_position_targeted() {
    assert_eq!(rb_dim(ptr::null_mut()), 0);
    assert_eq!(
        rb_fusion_set(ptr::null_mut(), ptr::null(), ptr::null(), 0, 0, 1.0),
        1
    );
    let Some(d) = open() else { return };
    let dim = rb_dim(d.0) as usize;
    assert!(dim > 0, "a loaded handle reports its width");
    let pos = [0u32];
    let rows = vec![0.25f32; dim];
    assert_eq!(
        rb_fusion_set(d.0, pos.as_ptr(), rows.as_ptr(), 1, dim + 1, 1.0),
        1,
        "a row of the wrong width is refused"
    );
    assert_eq!(
        rb_fusion_set(d.0, pos.as_ptr(), rows.as_ptr(), 1, dim, f32::NAN),
        1,
        "a non-finite gain is refused"
    );
    let prompt = [EOT as u16, b'h' as u16, b'i' as u16];
    let mut base = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(
        rb_step(d.0, prompt.as_ptr(), prompt.len(), base.as_mut_ptr()),
        0
    );
    assert_eq!(
        rb_fusion_set(d.0, pos.as_ptr(), rows.as_ptr(), 1, dim, 0.0),
        0
    );
    assert_eq!(rb_fusion_rows(d.0), 1);
    let mut zero = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(
        rb_step(d.0, prompt.as_ptr(), prompt.len(), zero.as_mut_ptr()),
        0
    );
    assert_eq!(base, zero, "zero gain moved the logits");
    assert_eq!(
        rb_fusion_set(d.0, pos.as_ptr(), rows.as_ptr(), 1, dim, 1.0),
        0
    );
    let mut moved = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(
        rb_step(d.0, prompt.as_ptr(), prompt.len(), moved.as_mut_ptr()),
        0
    );
    assert_ne!(base, moved, "a memory row at position 0 did nothing");
    rb_fusion_clear(d.0);
    assert_eq!(rb_fusion_rows(d.0), 0);
    let mut after = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(
        rb_step(d.0, prompt.as_ptr(), prompt.len(), after.as_mut_ptr()),
        0
    );
    assert_eq!(base, after, "clear did not restore the baseline");
    assert_eq!(
        rb_fusion_set(d.0, pos.as_ptr(), rows.as_ptr(), 0, dim, 1.0),
        0
    );
    assert_eq!(rb_fusion_rows(d.0), 0, "n_rows == 0 clears");
    // The prefix cache and snapshot geometry must see the memory: KV
    // computed under these rows must not be served to another memory (or to
    // the baseline). A cleared handle is the baseline key.
    let baseline_tag = crate::prefix_cache::geometry_tag(unsafe { &*d.0 });
    assert_eq!(
        rb_fusion_set(d.0, pos.as_ptr(), rows.as_ptr(), 1, dim, 1.0),
        0
    );
    let fused_tag = crate::prefix_cache::geometry_tag(unsafe { &*d.0 });
    assert_ne!(
        baseline_tag, fused_tag,
        "a fused prefill shared the baseline cache key"
    );
    let other = vec![0.5f32; dim];
    assert_eq!(
        rb_fusion_set(d.0, pos.as_ptr(), other.as_ptr(), 1, dim, 1.0),
        0
    );
    assert_ne!(
        fused_tag,
        crate::prefix_cache::geometry_tag(unsafe { &*d.0 }),
        "two memories shared one cache key"
    );
    rb_fusion_clear(d.0);
    assert_eq!(
        baseline_tag,
        crate::prefix_cache::geometry_tag(unsafe { &*d.0 }),
        "clear did not restore the baseline cache key"
    );
}

#[test]
fn abi_version_and_features() {
    // 6 adds the prefix-snapshot cache and the flagged masked sampler
    // beside rb_sample (5) and rb_step_pick_trace; 7 adds the deep-fusion
    // memory rows (rb_dim, rb_embed, rb_fusion_set/clear/rows).
    assert_eq!(rb_abi_version(), 7);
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
    let _: extern "C" fn(*mut Decoder, *const u16, usize, *const u8, *mut u16, *mut f32) -> i32 =
        rb_step_pick;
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
    let _: extern "C" fn(*mut prefix_cache::PrefixCache, *mut prefix_cache::RbPrefixStats) -> i32 =
        rb_prefix_cache_stats;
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
    let c = rb_prefix_cache_open(ptr::null(), model.as_ptr(), 1 << 26, 0, 0);
    assert!(!c.is_null());
    let org = CString::new("acme").unwrap();
    let owner = CString::new("alice").unwrap();
    let scope = CString::new("decode").unwrap();
    let other = CString::new("globex").unwrap();

    let toks: Vec<u16> = (0..64).map(|i| (i * 3 % 256) as u16).collect();
    let mut row = vec![0f32; VOCAB];
    assert_eq!(rb_step(d.0, toks.as_ptr(), toks.len(), row.as_mut_ptr()), 0);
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

/// CrossFusion (cargo feature `cross-fusion`): negotiated by the feature bit,
/// optional at the ABI, exactly the baseline at a zero gate, and cleared back
/// to it.
#[cfg(feature = "cross-fusion")]
#[test]
fn cross_fusion_is_negotiated_and_baseline_safe() {
    use crate::model::FEATURE_CROSS_FUSION;
    assert_eq!(rb_cross_fusion_rows(ptr::null_mut()), 0);
    assert_eq!(rb_cross_fusion_digest(ptr::null_mut()), 0);
    let Some(d) = open() else { return };
    let dim = rb_dim(d.0) as usize;
    assert!(dim > 0);
    assert!(
        rb_features(d.0) & FEATURE_CROSS_FUSION != 0,
        "the build carries cross fusion, so the handle reports it"
    );
    let heads = 4;
    let weights = vec![0f32; 4 * dim * dim + dim];
    let mem = vec![0.25f32; dim];
    assert_eq!(
        rb_cross_fusion_set(d.0, 0, 3, weights.as_ptr(), mem.as_ptr(), ptr::null(), 1),
        1,
        "heads must divide the width"
    );
    assert_eq!(
        rb_cross_fusion_set(d.0, 99, heads, weights.as_ptr(), mem.as_ptr(), ptr::null(), 1),
        1,
        "a layer outside the stack is refused"
    );
    assert_eq!(
        rb_cross_fusion_set(d.0, 0, heads, weights.as_ptr(), mem.as_ptr(), ptr::null(), 0),
        0,
        "m == 0 clears"
    );
    assert_eq!(
        rb_cross_fusion_set(d.0, 0, heads, weights.as_ptr(), mem.as_ptr(), ptr::null(), 1),
        0
    );
    assert_eq!(rb_cross_fusion_rows(d.0), 1);
    assert_eq!(rb_cross_fusion_digest(d.0), 0, "a zero gate cannot move a byte");

    let prompt = [EOT as u16, b'h' as u16, b'i' as u16];
    let mut base = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(rb_step(d.0, prompt.as_ptr(), prompt.len(), base.as_mut_ptr()), 0);
    let mut zero = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(rb_step(d.0, prompt.as_ptr(), prompt.len(), zero.as_mut_ptr()), 0);
    assert_eq!(base, zero, "a zero gate moved the logits");

    let mut w = weights.clone();
    for i in 0..dim {
        for proj in 0..4 {
            w[proj * dim * dim + i * dim + i] = 0.05;
        }
        w[4 * dim * dim + i] = 0.2;
    }
    assert_eq!(
        rb_cross_fusion_set(d.0, 0, heads, w.as_ptr(), mem.as_ptr(), ptr::null(), 1),
        0
    );
    assert_ne!(rb_cross_fusion_digest(d.0), 0);
    let mut moved = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(rb_step(d.0, prompt.as_ptr(), prompt.len(), moved.as_mut_ptr()), 0);
    assert_ne!(base, moved, "a nonzero injector did nothing");
    rb_cross_fusion_clear(d.0);
    assert_eq!(rb_cross_fusion_rows(d.0), 0);
    let mut after = vec![0f32; VOCAB];
    rb_reset(d.0);
    assert_eq!(rb_step(d.0, prompt.as_ptr(), prompt.len(), after.as_mut_ptr()), 0);
    assert_eq!(base, after, "clear did not restore the baseline");
}

/// General injection: negotiated by the feature bit, optional at the ABI,
/// exactly the baseline at a zero gate or with the bit cleared, and fully
/// reversible through the journal.
#[test]
fn injection_is_negotiated_and_baseline_safe() {
    use crate::injection::{InjectKind, InjectTarget};
    use crate::model::FEATURE_INJECTION;
    assert_eq!(rb_inject_digest(ptr::null_mut()), 0);
    assert_eq!(rb_inject_entries(ptr::null_mut()), 0);
    assert_eq!(rb_inject_bytes(ptr::null_mut()), 0);
    assert_eq!(rb_inject_rollback(ptr::null_mut(), 1), 0);
    assert_eq!(rb_inject_encode(ptr::null_mut(), ptr::null_mut(), 0), 0);
    let Some(d) = open() else { return };
    let dim = rb_inject_dim(d.0) as usize;
    assert_eq!(dim, rb_dim(d.0) as usize);
    assert!(rb_inject_layers(d.0) > 0);
    let (mut i, mut o) = (0u32, 0u32);
    assert_eq!(rb_inject_dims(d.0, 0, &mut i, &mut o), 1);
    assert_eq!((i as usize, o as usize), (dim, 3 * dim), "qkv shape");
    assert_eq!(rb_inject_dims(d.0, 99, &mut i, &mut o), 0);
    assert!(rb_features(d.0) & FEATURE_INJECTION != 0);
    // The delta is live only while its bit is active; the default mask does
    // not include a feature that changes the baseline, so the caller opts in.
    rb_set_features(d.0, rb_features(d.0));

    // A valid payload: an additive bias on qkv's 3d output.
    let out = 3 * dim;
    let bias: Vec<f32> = (0..out).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
    // Bad arguments are refused before anything is stored.
    assert_eq!(
        rb_inject_set(d.0, 0, 0, 1, 1.0, ptr::null(), out, 1, 1, out),
        1
    );
    assert_eq!(
        rb_inject_set(d.0, 0, 99, 1, 1.0, bias.as_ptr(), out, 1, 1, out),
        2,
        "unknown target"
    );
    assert_eq!(
        rb_inject_set(d.0, 99, 0, 1, 1.0, bias.as_ptr(), out, 1, 1, out),
        2,
        "layer outside the stack"
    );
    assert_eq!(
        rb_inject_set(d.0, 0, 0, 1, 1.0, bias.as_ptr(), out - 1, 1, 1, out),
        1,
        "length does not match the declared shape"
    );
    assert_eq!(rb_inject_entries(d.0), 0, "a refused call stored nothing");

    let prompt = [EOT as u16, b'h' as u16, b'i' as u16];
    let step = |d: *mut Decoder| {
        let mut row = vec![0f32; VOCAB];
        rb_reset(d);
        assert_eq!(rb_step(d, prompt.as_ptr(), prompt.len(), row.as_mut_ptr()), 0);
        row
    };
    let base = step(d.0);

    // Zero gate: stored, but not a byte of difference and no cache identity.
    assert_eq!(
        rb_inject_set(d.0, 0, 0, 1, 0.0, bias.as_ptr(), out, 1, 1, out),
        0
    );
    assert_eq!(rb_inject_entries(d.0), 1);
    assert_eq!(rb_inject_digest(d.0), 0);
    assert_eq!(step(d.0), base, "a zero gate moved the logits");

    // Nonzero gate, bit cleared: still the baseline (activation is the bit).
    assert_eq!(
        rb_inject_set(d.0, 0, 0, 1, 1.0, bias.as_ptr(), out, 1, 1, out),
        0
    );
    let digest = rb_inject_digest(d.0);
    assert_ne!(digest, 0);
    rb_set_features(d.0, rb_features(d.0) & !FEATURE_INJECTION);
    assert_eq!(step(d.0), base, "the cleared bit must disable the delta");

    // Bit set: the delta moves the logits.
    rb_set_features(d.0, rb_features(d.0));
    let moved = step(d.0);
    assert_ne!(base, moved, "a nonzero delta did nothing");

    // The journal rolls the set back to the empty baseline.
    assert_eq!(rb_inject_rollback(d.0, 1), 1);
    assert_eq!(rb_inject_digest(d.0), 0);
    assert_eq!(step(d.0), base, "rollback did not restore the baseline");
    rb_inject_clear(d.0);
    assert_eq!(rb_inject_entries(d.0), 0);
    let _ = (InjectKind::Bias, InjectTarget::Qkv);
}

/// Two handles are two sessions: a delta on one cannot move the other, and a
/// payload exported from one decodes into the other with the same identity.
#[test]
fn injection_is_per_handle_and_roundtrips() {
    let (Some(d1), Some(d2)) = (open(), open()) else {
        return;
    };
    for d in [d1.0, d2.0] {
        rb_set_features(d, rb_features(d));
    }
    let dim = rb_inject_dim(d1.0) as usize;
    let out = dim; // bias on `out`: out = d
    let a: Vec<f32> = (0..out).map(|i| (i as f32) * 0.001).collect();
    let b: Vec<f32> = (0..out).map(|i| -((i as f32) * 0.002)).collect();
    assert_eq!(rb_inject_set(d1.0, 0, 1, 1, 1.0, a.as_ptr(), out, 1, 1, out), 0);
    assert_eq!(rb_inject_set(d2.0, 0, 1, 1, 1.0, b.as_ptr(), out, 1, 1, out), 0);
    let (g1, g2) = (rb_inject_digest(d1.0), rb_inject_digest(d2.0));
    assert_ne!(g1, 0);
    assert_ne!(g1, g2, "different payloads must not share an identity");

    // Encode d1's set, wipe it, decode it back: identity and payload survive.
    let need = rb_inject_encode(d1.0, ptr::null_mut(), 0);
    assert!(need > 0);
    let mut buf = vec![0u8; need];
    assert_eq!(rb_inject_encode(d1.0, buf.as_mut_ptr(), need), need);
    rb_inject_clear(d1.0);
    assert_eq!(rb_inject_digest(d1.0), 0);
    assert_eq!(rb_inject_decode(d1.0, buf.as_ptr(), need), 0);
    assert_eq!(rb_inject_digest(d1.0), g1, "export/import changed identity");
    assert_eq!(rb_inject_digest(d2.0), g2, "d2 was disturbed by d1");
    // A corrupted body is refused and leaves the current set in place.
    let mut bad = buf.clone();
    let n = bad.len();
    bad[n - 1] ^= 0x20;
    assert_eq!(rb_inject_decode(d1.0, bad.as_ptr(), n), 1);
    assert_eq!(rb_inject_digest(d1.0), g1);

    // The same payload on two fresh handles has the same digest: identity is
    // a function of the payload, not of the handle.
    let (Some(d3), Some(d4)) = (open(), open()) else {
        return;
    };
    for d in [d3.0, d4.0] {
        rb_set_features(d, rb_features(d));
    }
    assert_eq!(rb_inject_set(d3.0, 0, 1, 1, 1.0, a.as_ptr(), out, 1, 1, out), 0);
    assert_eq!(rb_inject_set(d4.0, 0, 1, 1, 1.0, a.as_ptr(), out, 1, 1, out), 0);
    assert_eq!(rb_inject_digest(d3.0), rb_inject_digest(d4.0));
}

/// Materialization is a read-only copy of the master plus the delta: the
/// size query works with a null buffer, the base is unchanged, and the
/// written affine is base + gate * B A for a low-rank delta.
#[test]
fn injection_materializes_without_touching_the_base() {
    use crate::injection::{InjectKind, InjectTarget};
    let Some(d) = open() else { return };
    let Some(base_handle) = open() else { return };
    rb_set_features(d.0, rb_features(d.0));
    let dim = rb_inject_dim(d.0) as usize;
    let need = dim * dim + dim;
    assert_eq!(
        rb_inject_materialize(d.0, 0, InjectTarget::Out as u32, ptr::null_mut(), 0),
        need,
        "a null buffer is a size query"
    );
    assert_eq!(
        rb_inject_materialize(d.0, 999, InjectTarget::Out as u32, ptr::null_mut(), 0),
        0,
        "a layer outside the stack has no material"
    );
    assert_eq!(
        rb_inject_materialize(d.0, 0, 99, ptr::null_mut(), 0),
        0,
        "an unknown target has no material"
    );

    let mut base = vec![0f32; need];
    assert_eq!(
        rb_inject_materialize(base_handle.0, 0, InjectTarget::Out as u32, base.as_mut_ptr(), need),
        need
    );

    // rank 2, A (2 x d), B (d x 2), gate 3.
    let rank = 2usize;
    let a: Vec<f32> = (0..rank * dim).map(|i| ((i % 5) as f32 - 2.0) * 0.01).collect();
    let bmat: Vec<f32> = (0..dim * rank).map(|i| ((i % 7) as f32 - 3.0) * 0.02).collect();
    let mut data = a.clone();
    data.extend_from_slice(&bmat);
    let gate = 3.0f32;
    assert_eq!(
        rb_inject_set(
            d.0, 0, InjectTarget::Out as u32, InjectKind::LowRank as u32, gate,
            data.as_ptr(), data.len(), dim, rank, dim
        ),
        0
    );
    let mut eff = vec![0f32; need];
    assert_eq!(
        rb_inject_materialize(d.0, 0, InjectTarget::Out as u32, eff.as_mut_ptr(), need),
        need
    );
    for o in 0..dim {
        for j in 0..dim {
            let mut delta = 0.0f32;
            for i in 0..rank {
                delta += bmat[o * rank + i] * a[i * dim + j];
            }
            let got = eff[o * dim + j] - base[o * dim + j];
            assert!((got - gate * delta).abs() < 1e-5, "w[{o},{j}]: {got} != {}", gate * delta);
        }
        assert_eq!(eff[dim * dim + o], 0.0, "low rank writes no bias");
    }
    // The same call twice writes the same bits: the order is fixed.
    let mut eff2 = vec![0f32; need];
    assert_eq!(
        rb_inject_materialize(d.0, 0, InjectTarget::Out as u32, eff2.as_mut_ptr(), need),
        need
    );
    assert_eq!(eff, eff2, "materialization must be deterministic");
    // A short buffer writes nothing and still reports the size.
    let before = eff.clone();
    assert_eq!(
        rb_inject_materialize(d.0, 0, InjectTarget::Out as u32, eff.as_mut_ptr(), need - 1),
        need
    );
    assert_eq!(eff, before);
    // The base handle never saw the delta.
    let mut base_again = vec![0f32; need];
    rb_inject_materialize(base_handle.0, 0, InjectTarget::Out as u32, base_again.as_mut_ptr(), need);
    assert_eq!(base_again, base);
}

/// A snapshot carries KV computed under one injector; restoring it into a
/// handle with another (or none) must be refused, while the same injector
/// accepts it.
#[test]
fn snapshot_refuses_cross_injector() {
    use crate::injection::InjectTarget;
    let (Some(a), Some(b), Some(same)) = (open(), open(), open()) else {
        return;
    };
    for h in [a.0, b.0, same.0] {
        rb_set_features(h, rb_active_features(h) | crate::model::FEATURE_INJECTION);
    }
    let dim = rb_inject_dim(a.0) as usize;
    let pa: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.001).collect();
    let pb: Vec<f32> = (0..dim).map(|i| -((i as f32) * 0.002)).collect();
    assert_eq!(rb_inject_set(a.0, 0, InjectTarget::Out as u32, 1, 1.0, pa.as_ptr(), dim, 1, 1, dim), 0);
    assert_eq!(rb_inject_set(b.0, 0, InjectTarget::Out as u32, 1, 1.0, pb.as_ptr(), dim, 1, 1, dim), 0);
    assert_eq!(rb_inject_set(same.0, 0, InjectTarget::Out as u32, 1, 1.0, pa.as_ptr(), dim, 1, 1, dim), 0);

    let prompt = [EOT as u16, b's' as u16];
    let mut row = vec![0f32; VOCAB];
    assert_eq!(rb_step(a.0, prompt.as_ptr(), prompt.len(), row.as_mut_ptr()), 0);

    let mut snap: *mut core::ffi::c_void = core::ptr::null_mut();
    assert_eq!(rb_snapshot(a.0, &mut snap), 0);
    assert!(!snap.is_null());
    assert_eq!(rb_restore(b.0, snap), 1, "another injector must be refused");
    assert_eq!(rb_restore(same.0, snap), 0, "the same injector restores");
    rb_snap_free(snap);
}
