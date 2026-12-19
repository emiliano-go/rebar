use super::*;

#[test]
fn think_config_resolves_python_defaults() {
    let c = resolve_think(8, 3, 2, 0.0, -1, -1).unwrap();
    assert_eq!((c.lo, c.hi), (2, 5));
    // A default hi is based on the resolved lo, as in model/v6.py.
    let c = resolve_think(8, 3, 2, 0.0, 0, -1).unwrap();
    assert_eq!((c.lo, c.hi), (0, 3));
    // An explicit hi is kept even when lo defaulted.
    let c = resolve_think(8, 3, 2, 0.0, -1, 4).unwrap();
    assert_eq!((c.lo, c.hi), (2, 4));
    assert!(
        resolve_think(8, 4, 1, 0.0, -1, -1).is_none(),
        "unknown mode"
    );
    assert!(resolve_think(8, 1, 0, 0.0, -1, -1).is_none(), "zero steps");
    assert!(resolve_think(8, 1, 1, -0.1, -1, -1).is_none());
    assert!(resolve_think(8, 1, 1, 1.1, -1, -1).is_none());
    assert!(resolve_think(8, 1, 1, f32::NAN, -1, -1).is_none());
    assert!(
        resolve_think(8, 3, 1, 0.0, 4, 3).is_none(),
        "inverted window"
    );
    assert!(
        resolve_think(8, 3, 1, 0.0, 0, 8).is_none(),
        "window past the end"
    );
    // The shared arguments are validated in every mode, including off.
    assert!(resolve_think(8, 0, 0, 0.0, -1, -1).is_none());
    assert!(resolve_think(8, 0, 1, 0.0, -1, -1).is_some());
}

/// K == 1 must be the plain stack (the reference returns it before the
/// damping loop), and a full-window layer mode anchored at 1 returns the
/// first sub-step exactly.
#[test]
fn think_off_and_one_step_match_the_plain_stack() {
    let Some(path) = shipped_dump() else { return };
    let toks = [32u16, 33, 34, 35];
    let mut plain = Decoder::load(path).unwrap();
    let want = plain.step_all(&toks);
    for (mode, anchor) in [(1, 0.0), (2, 0.0), (3, 1.0)] {
        let mut dec = Decoder::load(path).unwrap();
        assert!(dec.set_think(mode, 1, anchor, -1, -1));
        let got = dec.step_all(&toks);
        assert_eq!(want, got, "mode {mode} with K=1 is not the plain stack");
    }
}

/// Multi-step think modes must replay exactly after a full snapshot,
/// including the ring, the tile sums and the pointer history.
#[test]
fn think_modes_replay_exactly_after_restore() {
    let Some(path) = shipped_dump() else { return };
    for (mode, steps, anchor) in [(1, 2, 0.0), (2, 2, 0.5), (3, 2, 0.5)] {
        let mut dec = Decoder::load(path).unwrap();
        assert!(dec.set_think(mode, steps, anchor, -1, -1));
        let warm = [1u16, 2, 3, 4];
        let _ = dec.step(&warm);
        let snap = dec.snapshot_full();
        let probe = [10u16, 11, 12];
        let first = dec.step_all(&probe);
        dec.restore(snap);
        assert_eq!(dec.position(), warm.len());
        let second = dec.step_all(&probe);
        assert_eq!(first, second, "mode {mode} did not replay exactly");
    }
}

/// The optional-feature mask, the pointer history and the think config
/// have distinct lifetimes: mask/config persist across reset, history does
/// not, and a snapshot carries the history.
#[test]
fn pointer_features_history_reset_and_snapshot() {
    let Some(path) = shipped_dump() else { return };
    let mut dec = Decoder::load(path).unwrap();
    let d = dec.cfg.d;
    assert_eq!(dec.features() & 512, 512, "think is always supported");
    assert_eq!(dec.features() & 256, 0, "the shipped arm has no pointer");
    assert_eq!(
        dec.features() & FEATURE_INDEX,
        0,
        "the shipped arm has no persistent index"
    );
    assert_eq!(
        dec.features() & FEATURE_SUMMARIES,
        0,
        "the shipped arm has no summary slots"
    );
    dec.ptr = Some(Pointer {
        q: identity(d),
        k: identity(d),
        gate_w: vec![0.0; d],
        gate_b: 0.0,
        temp: 1.0,
    });
    assert_eq!(dec.features() & 256, 256, "loaded pointer is a capability");
    dec.set_features(0xffff_ff00);
    assert!(dec.pointer_active());
    dec.st.ptr_keys.extend_from_slice(&vec![0.25; d]);
    dec.st.ptr_ids.push(7);
    let snap = dec.snapshot_full();
    dec.st.ptr_keys[0] = 9.0;
    dec.st.ptr_ids.push(8);
    dec.restore(snap.clone());
    assert_eq!(dec.st.ptr_ids, vec![7]);
    assert_eq!(dec.st.ptr_keys[0], 0.25);
    assert_eq!(dec.st.ptr_keys.len(), d);
    dec.restore(snap);
    assert!(dec.set_think(1, 2, 0.0, -1, -1));
    dec.reset();
    assert!(dec.st.ptr_keys.is_empty());
    assert!(dec.st.ptr_ids.is_empty());
    assert_eq!(dec.think().mode, ThinkMode::Naive, "reset keeps the config");
    // Disabling the bit turns both optional features off without
    // unloading the weights or dropping the config.
    dec.set_features(0);
    assert!(!dec.pointer_active());
    assert!(!dec.think_active());
    assert_eq!(dec.features() & 256, 256);
}

/// The pointer mixture is a probability distribution: closed gate gives
/// the copy distribution, open gate gives the trunk softmax, and the
/// empty-past row is the reference's constant log(1e-9).
#[test]
fn pointer_mix_renormalizes_and_respects_the_gate() {
    let Some(path) = shipped_dump() else { return };
    let d = Decoder::load(path).unwrap().cfg.d;
    let hn = vec![0.2f32; d];
    let mut closed = Decoder::load(path).unwrap();
    closed.ptr = Some(Pointer {
        q: identity(d),
        k: identity(d),
        gate_w: vec![0.0; d],
        gate_b: -100.0,
        temp: 1.0,
    });
    closed.set_features(0xffff_ff00);
    closed.st.ptr_ids = vec![5, 6];
    closed.st.ptr_keys = vec![0.1f32; 2 * d];
    let mut out = vec![0f32; VOCAB];
    closed.pointer_apply(&[9u16], &hn, 1, false, &mut out);
    let mass: f32 = out.iter().map(|&v| v.exp()).sum();
    assert!((mass - 1.0).abs() < 1e-3, "copy mixture mass {mass}");
    assert_eq!(
        closed.st.ptr_ids,
        vec![5, 6, 9],
        "one history entry per call"
    );
    assert_eq!(closed.st.ptr_keys.len(), 3 * d);

    let mut open = Decoder::load(path).unwrap();
    open.ptr = Some(Pointer {
        q: identity(d),
        k: identity(d),
        gate_w: vec![0.0; d],
        gate_b: 100.0,
        temp: 1.0,
    });
    open.set_features(0xffff_ff00);
    let mut out = vec![0f32; VOCAB];
    open.pointer_apply(&[10u16], &hn, 1, false, &mut out);
    let want = -(VOCAB as f32).ln();
    for v in out {
        assert!((v - want).abs() < 1e-4, "open gate {v} != {want}");
    }

    let mut empty = Decoder::load(path).unwrap();
    empty.ptr = Some(Pointer {
        q: identity(d),
        k: identity(d),
        gate_w: vec![0.0; d],
        gate_b: -100.0,
        temp: 1.0,
    });
    empty.set_features(0xffff_ff00);
    let mut out = vec![0f32; VOCAB];
    empty.pointer_apply(&[1u16], &hn, 1, false, &mut out);
    for v in out {
        assert!((v - 1e-9f32.ln()).abs() < 1e-6, "empty past {v}");
    }
}

/// The traced step is the plain step plus a record: the same logits come
/// out, and the record has one finite, in-range triple per position.
#[test]
fn traced_step_records_one_triple_per_position_without_moving_logits() {
    let Some(path) = shipped_dump() else { return };
    let d = Decoder::load(path).unwrap().cfg.d;
    let mut traced = Decoder::load(path).unwrap();
    traced.ptr = Some(Pointer {
        q: identity(d),
        k: identity(d),
        gate_w: vec![0.01; d],
        gate_b: 0.1,
        temp: 1.0,
    });
    traced.set_features(traced.active_features | FEATURE_POINTER);
    let warm = [1u16, 2, 3, 4, 5];
    let _ = traced.step(&warm);
    let probe = [6u16, 7, 8];
    let mut traced_out = vec![0f32; probe.len() * VOCAB];
    let rec = traced.step_into_traced(&probe, true, &mut traced_out);
    assert_eq!(rec.len(), 3 * probe.len());
    for i in 0..probe.len() {
        let (copy_w, src, mass) = (rec[i * 3], rec[i * 3 + 1], rec[i * 3 + 2]);
        assert!((0.0..=1.0).contains(&copy_w), "copy weight {copy_w}");
        assert!(
            src >= 0.0 && (src as usize) < warm.len() + i,
            "source {src}"
        );
        assert!(mass > 0.0 && mass <= 1.0, "mass {mass}");
    }

    // One branch in the pointer block, no change to the logits: replay
    // the same prefix on a second handle and compare.
    let mut plain = Decoder::load(path).unwrap();
    plain.ptr = Some(Pointer {
        q: identity(d),
        k: identity(d),
        gate_w: vec![0.01; d],
        gate_b: 0.1,
        temp: 1.0,
    });
    plain.set_features(plain.active_features | FEATURE_POINTER);
    let _ = plain.step(&warm);
    let plain_out = plain.step_all(&probe);
    assert_eq!(traced_out, plain_out, "tracing moved the logits");

    // Without an active pointer head there are no signals to record.
    let mut headless = Decoder::load(path).unwrap();
    let mut out = vec![0f32; VOCAB];
    assert!(headless
        .step_into_traced(&[9u16], false, &mut out)
        .is_empty());
    assert_eq!(headless.position(), 1, "the step still advanced");
}

/// The full snapshot backs the C ABI: it must restore state the
/// speculative snapshot is allowed to skip (the bank and the slow
/// memories), even when the next chunk cannot close a tile.
#[test]
fn full_snapshot_restores_bank_and_memories() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    if !std::path::Path::new(path).exists() {
        eprintln!("skipping: {path} is not in this checkout");
        return;
    }
    let mut dec = Decoder::load(path).expect("load the shipped dump");
    let tok = [7u16];
    for _ in 0..dec.cfg.tile {
        let _ = dec.step(&tok);
    }
    assert!(!dec.st.bank.is_empty(), "a closed tile appends to the bank");
    // A tile longer than the ring is the case the speculative rule
    // misses; the full snapshot must still carry the memories.
    dec.cfg.tile = dec.cfg.cap + 1;
    let has_mems = dec.st.mems.first().is_some_and(|m| !m.is_empty());
    let snap = dec.snapshot_full();
    let (bank0, mem0) = (
        dec.st.bank[0],
        if has_mems { dec.st.mems[0][0] } else { 0.0 },
    );
    let (ts0, rv0) = (dec.st.tile_sums[0][0], dec.st.read_vec[0]);
    dec.st.bank[0] += 1.0;
    if has_mems {
        dec.st.mems[0][0] += 1.0;
    }
    dec.st.tile_sums[0][0] += 1.0;
    dec.st.read_vec[0] += 1.0;
    dec.restore(snap.clone());
    assert_eq!(dec.st.bank[0], bank0, "the bank was not restored");
    if has_mems {
        assert_eq!(
            dec.st.mems[0][0], mem0,
            "the slow memories were not restored"
        );
    }
    assert_eq!(dec.st.tile_sums[0][0], ts0);
    assert_eq!(dec.st.read_vec[0], rv0);
    // Cloned, not consumed: the same snapshot restores again.
    dec.st.bank[0] += 2.0;
    dec.restore(snap);
    assert_eq!(dec.st.bank[0], bank0);
}
