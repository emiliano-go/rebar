use super::*;

#[test]
fn geometry_is_read_from_the_dump() {
    let path = dump_with(
        "geometry",
        &[("__geometry.window", 32.0), ("__geometry.tile", 32.0)],
    );
    let mut w = Weights::load(&path).unwrap();
    // Recorded entries win over the shipped arm's constants ...
    assert_eq!(
        geometry_value(&mut w, "window", DEFAULT_WINDOW).unwrap(),
        32
    );
    assert_eq!(geometry_value(&mut w, "tile", DEFAULT_TILE).unwrap(), 32);
    // ... an entry the dump does not carry keeps the old behavior ...
    assert_eq!(geometry_value(&mut w, "band", DEFAULT_BAND).unwrap(), 64);
    // ... and a zero is refused instead of dividing the tile clock by it.
    let zero_path = dump_with("geometry-zero", &[("__geometry.band", 0.0)]);
    let mut zero = Weights::load(&zero_path).unwrap();
    assert!(geometry_value(&mut zero, "band", DEFAULT_BAND).is_err());
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&zero_path);
}

/// The two key widths `v6.pack_keys` defines are accepted; anything else
/// is refused by name instead of served against a different key space.
#[test]
fn key_order_geometry_accepts_only_8_and_16() {
    for (tag, value, want) in [
        ("8", 8.0, Some(8)),
        ("16", 16.0, Some(16)),
        ("32", 32.0, None),
        ("frac", 8.5, None),
    ] {
        let path = dump_with(
            &format!("key-order-{tag}"),
            &[("__geometry.key_order", value)],
        );
        let mut w = Weights::load(&path).unwrap();
        match want {
            Some(order) => assert_eq!(geometry_key_order(&mut w).unwrap(), order),
            None => {
                let err = geometry_key_order(&mut w).unwrap_err();
                assert!(err.contains("key_order"), "{err}");
                assert!(err.contains(&format!("{value}")), "{err}");
            }
        }
        let _ = std::fs::remove_file(&path);
    }
    // Absent is the long-standing eight-byte default.
    let path = dump_with("key-order-none", &[]);
    let mut w = Weights::load(&path).unwrap();
    assert_eq!(geometry_key_order(&mut w).unwrap(), 8);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn default_feature_mask_is_every_loaded_feature() {
    // The CrossFusion injector is a build capability: when the cargo feature
    // is on it is part of the default mask too (and inert until configured).
    let cross = if cfg!(feature = "cross-fusion") {
        FEATURE_CROSS_FUSION
    } else {
        0
    };
    assert_eq!(
        default_active_features(false, false, false, false, false),
        FEATURE_THINK | cross
    );
    assert_eq!(
        default_active_features(true, false, false, false, false),
        FEATURE_POINTER | FEATURE_THINK | cross
    );
    assert_eq!(
        default_active_features(false, true, false, false, false),
        FEATURE_COPY_GATE | FEATURE_THINK | cross
    );
    assert_eq!(
        default_active_features(false, false, true, false, false),
        FEATURE_INDEX | FEATURE_THINK | cross
    );
    assert_eq!(
        default_active_features(false, false, false, true, false),
        FEATURE_ENGRAM | FEATURE_THINK | cross
    );
    assert_eq!(
        default_active_features(false, false, false, false, true),
        FEATURE_SUMMARIES | FEATURE_THINK | cross
    );
    assert_eq!(
        default_active_features(true, true, true, true, true),
        FEATURE_POINTER
            | FEATURE_THINK
            | FEATURE_COPY_GATE
            | FEATURE_INDEX
            | FEATURE_ENGRAM
            | FEATURE_SUMMARIES
            | cross
    );
}

#[test]
fn optional_weights_load_and_features_switch_them() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let Some(path) = aug_dump("optional", &optional_tensors(d)) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    assert_eq!(dec.features() & FEATURE_COPY_GATE, FEATURE_COPY_GATE);
    assert_eq!(dec.features() & FEATURE_ENGRAM, FEATURE_ENGRAM);
    assert!(dec.copy_active(), "loaded features start on");
    assert!(dec.engram_active());
    // The mask selects, it does not unload.
    dec.set_features(0);
    assert!(!dec.copy_active());
    assert!(!dec.engram_active());
    assert_eq!(dec.features() & FEATURE_COPY_GATE, FEATURE_COPY_GATE);
    dec.set_features(FEATURE_COPY_GATE);
    assert!(dec.copy_active());
    assert!(!dec.engram_active());
    // Like the think configuration, the mask survives reset.
    dec.reset();
    assert!(dec.copy_active());
    assert!(!dec.engram_active());
    let _ = std::fs::remove_file(&path);
}

/// Clearing the engram bit must leave the logits exactly as a handle
/// without the engram weights: the feature is off, not merely reported
/// off. Its byte history still advances, so the state stays usable if the
/// caller switches it back on.
#[test]
fn engram_feature_mask_switches_the_prior() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let Some(path) = aug_dump("engram-mask", &optional_tensors(d)) else {
        return;
    };
    let toks = [1u16, 2, 3, 4, 5, 6, 7, 8];
    let mut on = Decoder::load(&path).unwrap();
    assert!(on.engram_active());
    let want_on = on.step_all(&toks);

    let keep_copy = FEATURE_COPY_GATE;
    let mut off = Decoder::load(&path).unwrap();
    off.set_features(keep_copy);
    assert!(!off.engram_active());
    let got_off = off.step_all(&toks);

    let mut none = Decoder::load(&path).unwrap();
    none.engram = None;
    none.set_features(keep_copy);
    let want_off = none.step_all(&toks);
    assert_eq!(
        got_off, want_off,
        "a disabled engram still moved the logits"
    );
    assert_ne!(
        want_on, got_off,
        "the fixture's engram has no effect at all"
    );
    // The history is session state, not a side effect of being enabled.
    assert_eq!(off.eng_hist.len(), 4);
    let _ = std::fs::remove_file(&path);
}

/// The residual variant rides the same feature bit but loads its own
/// weights, and without recorded orders it uses the conventional (2, 3)
/// prefix the Python loader also falls back to.
#[test]
fn residual_engram_loads_and_shares_the_feature_bit() {
    let Some((path, d)) = residual_dump("residual-load") else {
        return;
    };
    let dec = Decoder::load(&path).unwrap();
    assert!(
        dec.engram.is_none(),
        "the additive prior must not also load"
    );
    let eng = dec.res_engram.as_ref().expect("residual engram");
    assert_eq!(eng.buckets, 8);
    assert_eq!(eng.dim, 2);
    assert_eq!(eng.d, d);
    assert_eq!(eng.orders, vec![2, 3]);
    assert_eq!(eng.history_len(), 2);
    assert!(dec.features() & FEATURE_ENGRAM != 0);
    assert!(dec.engram_active());
    let _ = std::fs::remove_file(&path);
}

/// A recorded `__geometry.engram_orders` vector (the shape the dumper
/// writes) overrides the (2, 3, ...) fallback, is paired with the tables
/// in order, and a vector of the wrong length is refused instead of
/// silently hashed with different orders.
#[test]
fn residual_engram_reads_recorded_orders() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let mut extra = residual_tensors(d);
    extra.push(("__geometry.engram_orders", vec![2], vec![2.0, 4.0]));
    let Some(path) = aug_dump("residual-orders", &extra) else {
        return;
    };
    let dec = Decoder::load(&path).unwrap();
    let eng = dec.res_engram.as_ref().expect("residual engram");
    assert_eq!(eng.orders, vec![2, 4], "the recorded vector was not read");
    assert_eq!(eng.history_len(), 3, "order 4 needs three prior bytes");

    // The order list indexes the tables: order j reads tables[j].
    let hash_ref = |ids: &[u16], t: usize, order: usize| -> usize {
        let mut h = 0u64;
        for off in (0..order).rev() {
            let idx = t as isize - off as isize;
            let id = if idx >= 0 {
                ids[idx as usize] as u64
            } else {
                0
            };
            h = (h.wrapping_mul(1000003).wrapping_add(id)) % eng.buckets as u64;
        }
        ((h + order as u64 * 7919) % eng.buckets as u64) as usize
    };
    let ids = [9u16, 4, 7, 1];
    let t = 3;
    let mut cat = Vec::new();
    for (oi, &order) in eng.orders.iter().enumerate() {
        let h = hash_ref(&ids, t, order);
        cat.extend_from_slice(&eng.tables[oi][h * eng.dim..(h + 1) * eng.dim]);
    }
    let mut want = vec![0f32; d];
    for j in 0..d {
        let mut acc = 0f32;
        for k in 0..cat.len() {
            acc += cat[k] * eng.proj[j * cat.len() + k];
        }
        want[j] = eng.gate.tanh() * acc;
    }
    let mut got = vec![0f32; d];
    eng.add_row(&ids, t, &mut got);
    assert_eq!(got, want);
    let _ = std::fs::remove_file(&path);

    // A recorded vector that does not name every table is an error.
    let mut bad = residual_tensors(d);
    bad.push(("__geometry.engram_orders", vec![3], vec![2.0, 3.0, 4.0]));
    let Some(path) = aug_dump("residual-orders-bad", &bad) else {
        return;
    };
    let err = match Decoder::load(&path) {
        Ok(_) => panic!("a three-entry order vector loaded for two tables"),
        Err(e) => e,
    };
    assert!(err.contains("engram_orders"), "{err}");
    assert!(err.contains('3'), "{err}");
    let _ = std::fs::remove_file(&path);
}

/// A zero gate and a cleared feature bit both leave the input embeddings
/// exactly as a handle without the residual engram; the history advances
/// either way.
#[test]
fn residual_engram_mask_and_gate_switch_the_embedding() {
    let Some((path, _)) = residual_dump("residual-mask") else {
        return;
    };
    let toks = [1u16, 2, 3, 4, 5, 6, 7, 8];
    let mut dec = Decoder::load(&path).unwrap();
    let on = dec.step_all(&toks);
    let saved = dec.res_engram.take();
    dec.reset();
    let plain = dec.step_all(&toks);
    dec.res_engram = saved;
    assert_ne!(on, plain, "the fixture's residual engram has no effect");

    dec.reset();
    dec.res_engram.as_mut().unwrap().gate = 0.0;
    assert_eq!(
        dec.step_all(&toks),
        plain,
        "a zero gate moved the embedding"
    );

    dec.reset();
    dec.res_engram.as_mut().unwrap().gate = 1.0;
    dec.set_features(0);
    assert_eq!(
        dec.step_all(&toks),
        plain,
        "a disabled residual engram moved the embedding"
    );
    assert_eq!(dec.eng_hist.len(), 2, "history advances while disabled");
    let _ = std::fs::remove_file(&path);
}

/// `_tile_embed` hands the engram one tile's ids, so the hash of a tile's
/// opening positions folds a zero prefix: history must not cross the tile
/// boundary, and it advances even while the feature is off.
#[test]
fn residual_engram_history_is_tile_local() {
    let Some((path, _)) = residual_dump("residual-tile") else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    let tile = dec.cfg.tile;
    let warm: Vec<u16> = (0..tile).map(|i| 256 + (i % 4) as u16).collect();
    let _ = dec.step(&warm);
    assert_eq!(dec.st.tile_n, 0, "the call closed the tile");
    assert_eq!(dec.eng_hist, warm[tile - 2..].to_vec());

    let _ = dec.step(&[259u16]);
    assert_eq!(
        dec.eng_hist,
        vec![259],
        "the new tile kept the previous tile's bytes"
    );

    dec.set_features(0);
    let _ = dec.step(&[1u16, 2, 3]);
    assert_eq!(dec.eng_hist, vec![2, 3]);
    let _ = std::fs::remove_file(&path);
}

/// The tile-local history is session state: a snapshot carries it, a
/// restore brings it back, and a reset clears it while keeping the mask.
#[test]
fn residual_engram_state_reset_and_snapshot() {
    let Some((path, _)) = residual_dump("residual-snap") else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    let warm = [256u16, 1, 2, 3, 4, 5];
    let _ = dec.step(&warm);
    assert_eq!(dec.eng_hist, vec![4, 5]);
    let snap = dec.snapshot_full();
    let probe = [6u16, 7, 8];
    let first = dec.step_all(&probe);
    dec.restore(snap.clone());
    let second = dec.step_all(&probe);
    assert_eq!(first, second, "residual engram state did not replay");
    dec.eng_hist.push(99);
    dec.restore(snap);
    assert_ne!(dec.eng_hist.last(), Some(&99));
    dec.reset();
    assert!(dec.eng_hist.is_empty());
    assert!(dec.engram_active(), "reset keeps the feature mask");
    let _ = std::fs::remove_file(&path);
}

/// A residual engram missing its tables, or mixed with the additive
/// variant's projections, is a load error that names the engram.
#[test]
fn residual_engram_malformed_weights_are_refused() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let lone = [("engram.proj.weight", vec![d, 4], vec![0f32; d * 4])];
    let Some(path) = aug_dump("residual-lone-proj", &lone) else {
        return;
    };
    let err = match Decoder::load(&path) {
        Ok(_) => panic!("expected a load error"),
        Err(e) => e,
    };
    assert!(err.contains("engram"), "{err}");
    let _ = std::fs::remove_file(&path);

    let mut mixed = residual_tensors(d);
    mixed.push((
        "engram.proj.0.weight",
        vec![VOCAB, 4],
        vec![0f32; VOCAB * 4],
    ));
    let Some(path) = aug_dump("residual-mixed", &mixed) else {
        return;
    };
    let err = match Decoder::load(&path) {
        Ok(_) => panic!("expected a load error"),
        Err(e) => e,
    };
    assert!(err.contains("one variant"), "{err}");
    let _ = std::fs::remove_file(&path);
}

/// The copy gate's bit is a real switch: cleared, the row is exactly the
/// trunk row a handle without the gate weights gives.
#[test]
fn copy_feature_mask_switches_the_mixer() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let Some(path) = aug_dump("copy-mask", &optional_tensors(d)) else {
        return;
    };
    // Eight repeating bytes so the streaming index has a completed
    // 8-gram and a hit is possible.
    let toks = [9u16, 8, 7, 6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2];
    let keep_engram = FEATURE_ENGRAM;
    let mut on = Decoder::load(&path).unwrap();
    assert!(on.copy_active());
    on.set_features(keep_engram);
    assert!(!on.copy_active());
    let off = on.step_all(&toks);

    let mut bare = Decoder::load(&path).unwrap();
    bare.copy_gate = None;
    bare.set_features(keep_engram);
    assert_eq!(
        off,
        bare.step_all(&toks),
        "a disabled copy gate still mixed"
    );

    let mut live = Decoder::load(&path).unwrap();
    live.set_features(keep_engram | FEATURE_COPY_GATE);
    assert_ne!(live.step_all(&toks), off, "the fixture's gate never opened");
    let _ = std::fs::remove_file(&path);
}

/// What a changed feature bit must take with it: every field the feature
/// accumulates, and the index back on the loaded table (sharing its pages).
fn assert_feature_cleared(dec: &Decoder, bit: u32) {
    use std::sync::Arc;
    match bit {
        FEATURE_POINTER => {
            assert!(dec.st.ptr_keys.is_empty(), "pointer keys survived");
            assert!(dec.st.ptr_ids.is_empty(), "pointer ids survived");
        }
        FEATURE_COPY_GATE => {
            assert!(dec.copy_state.ids.is_empty(), "copy history survived");
            assert_eq!(dec.copy_state.stored_upto, 0, "copy clock survived");
            assert_eq!(dec.copy_state.index.entries(), 0, "copy table survived");
        }
        FEATURE_INDEX => {
            let ix = dec.index.as_ref().unwrap();
            assert!(ix.hist.is_empty(), "index key history survived");
            assert!(ix.tile_keys.is_empty(), "index tile keys survived");
            assert!(ix.pending.is_none(), "index pending store survived");
            assert_eq!(ix.st.tick, ix.base.tick, "index clock survived");
            assert!(
                ix.st
                    .pages
                    .iter()
                    .zip(&ix.base.pages)
                    .all(|(a, b)| Arc::ptr_eq(a, b)),
                "index state is not the shared loaded table"
            );
        }
        FEATURE_ENGRAM => assert!(dec.eng_hist.is_empty(), "engram history survived"),
        _ => unreachable!("not a stateful optional feature: {bit:#x}"),
    }
}

/// The same clearing done by hand, so the toggle can be compared against
/// something other than itself.
fn clear_feature_state(dec: &mut Decoder, bit: u32) {
    match bit {
        FEATURE_POINTER => {
            dec.st.ptr_keys.clear();
            dec.st.ptr_ids.clear();
        }
        FEATURE_COPY_GATE => dec.copy_state.reset(),
        FEATURE_INDEX => {
            let ix = dec.index.as_mut().unwrap();
            ix.st = ix.base.clone();
            ix.hist.clear();
            ix.tile_keys.clear();
            ix.pending = None;
        }
        FEATURE_ENGRAM => dec.eng_hist.clear(),
        _ => unreachable!("not a stateful optional feature: {bit:#x}"),
    }
}

/// A feature bit toggled mid-stream takes its session state with it, so a
/// re-enabled feature starts clean instead of reading a stale past.
#[test]
fn feature_toggles_clear_their_state_midstream() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let mut extra = optional_tensors(d);
    extra.extend(index_extra(d, 256, 5, 21));
    let Some(path) = aug_dump("toggle-state", &extra) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    dec.ptr = Some(Pointer {
        q: identity(d),
        k: identity(d),
        gate_w: vec![0.01; d],
        gate_b: 0.1,
        temp: 1.0,
    });
    dec.set_features(dec.active_features | FEATURE_POINTER);
    let all = dec.active_features;
    let warm: Vec<u16> = (0..dec.cfg.tile)
        .map(|i| ((i * 19 + 7) % 256) as u16)
        .collect();
    for chunk in warm.chunks(dec.cfg.band) {
        let _ = dec.step(chunk);
    }
    assert!(!dec.st.ptr_ids.is_empty() && !dec.copy_state.ids.is_empty());
    assert!(!dec.eng_hist.is_empty());
    assert!(!dec.index.as_ref().unwrap().hist.is_empty());

    let probe = [11u16, 13, 17];
    let off_toks = [3u16, 5, 7];
    for bit in [
        FEATURE_POINTER,
        FEATURE_COPY_GATE,
        FEATURE_INDEX,
        FEATURE_ENGRAM,
    ] {
        let snap = dec.snapshot_full();
        dec.set_features(all & !bit);
        assert_feature_cleared(&dec, bit);
        let _ = dec.step(&off_toks);
        dec.set_features(all);
        assert_feature_cleared(&dec, bit);
        let got = dec.step_all(&probe);

        // The same off-step, then the mask switched on without the
        // toggle's clearing, then the clear done by hand.
        dec.restore(snap.clone());
        dec.set_features(all & !bit);
        let _ = dec.step(&off_toks);
        dec.active_features = all;
        clear_feature_state(&mut dec, bit);
        let want = dec.step_all(&probe);
        assert_eq!(got, want, "toggle of {bit:#x} left stale state");

        // A snapshot taken before the toggle still restores and replays.
        dec.restore(snap.clone());
        if let Some(saved) = snap.index.as_ref() {
            assert!(
                dec.index
                    .as_ref()
                    .unwrap()
                    .st
                    .pages
                    .iter()
                    .zip(&saved.pages)
                    .all(|(a, b)| std::sync::Arc::ptr_eq(a, b)),
                "restore copied the index instead of sharing pages"
            );
        }
        let first = dec.step_all(&probe);
        dec.restore(snap);
        assert_eq!(
            dec.step_all(&probe),
            first,
            "snapshot after a {bit:#x} toggle did not replay"
        );
    }
    let _ = std::fs::remove_file(&path);
}

/// The summarised carry is a compressed ring: once a tile close pooled it
/// there is no way back, so changing the bit restarts the session instead
/// of resuming a ring that no longer means what it did.
#[test]
fn summary_feature_toggle_restarts_the_session() {
    let Some(base) = shipped_dump() else { return };
    let probe = Decoder::load(base).unwrap();
    let (d, heads) = (probe.cfg.d, probe.cfg.heads);
    let Some(path) = aug_dump("toggle-sum", &summary_extra(d, heads, 4, 2, 2, false)) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    let all = dec.active_features;
    assert!(dec.summaries_active());
    let warm: Vec<u16> = (0..2 * dec.cfg.tile)
        .map(|i| ((i * 7 + 11) % 256) as u16)
        .collect();
    for chunk in warm.chunks(dec.cfg.band) {
        let _ = dec.step(chunk);
    }
    assert_eq!(dec.position(), warm.len());
    let snap = dec.snapshot_full();
    dec.set_features(all & !FEATURE_SUMMARIES);
    assert_eq!(
        dec.position(),
        0,
        "changing the summary bit restarts the session"
    );
    dec.set_features(all);
    assert_eq!(dec.position(), 0);
    let toks = [9u16, 8, 7, 6];
    let got = dec.step_all(&toks);
    let mut fresh = Decoder::load(&path).unwrap();
    assert_eq!(
        got,
        fresh.step_all(&toks),
        "the restarted session is a fresh one"
    );
    dec.restore(snap);
    assert_eq!(dec.position(), warm.len());
    assert!(dec.summaries_active());
    let _ = std::fs::remove_file(&path);
}

/// The think bit is a real switch too: with the bit cleared a configured
/// damped mode leaves the plain stack's row.
#[test]
fn think_feature_mask_switches_the_mode() {
    let Some(path) = shipped_dump() else { return };
    let toks = [32u16, 33, 34, 35];
    let mut plain = Decoder::load(path).unwrap();
    let want = plain.step_all(&toks);

    let mut off = Decoder::load(path).unwrap();
    assert!(off.set_think(2, 3, 0.5, -1, -1));
    off.set_features(0);
    assert!(!off.think_active());
    assert_eq!(off.step_all(&toks), want, "a disabled think mode still ran");

    let mut on = Decoder::load(path).unwrap();
    assert!(on.set_think(2, 3, 0.5, -1, -1));
    assert_ne!(on.step_all(&toks), want, "the damped mode had no effect");
}

#[test]
fn invalid_optional_weight_shapes_are_load_errors() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let bad_gate = [("copy_gate.net.0.weight", vec![2, 3], vec![0f32; 6])];
    let Some(path) = aug_dump("bad-gate", &bad_gate) else {
        return;
    };
    let err = match Decoder::load(&path) {
        Ok(_) => panic!("expected a load error"),
        Err(e) => e,
    };
    assert!(err.contains("copy_gate.net.0.weight"), "{err}");
    let _ = std::fs::remove_file(&path);

    let bad_table = [("engram.tables.0.weight", vec![4, 3], vec![0f32; 12])];
    let Some(path) = aug_dump("bad-engram", &bad_table) else {
        return;
    };
    let err = match Decoder::load(&path) {
        Ok(_) => panic!("expected a load error"),
        Err(e) => e,
    };
    assert!(err.contains("engram.tables.0.weight"), "{err}");
    let _ = std::fs::remove_file(&path);

    // A missing partner tensor is named, not read as a neighbour.
    let lonely = [(
        "copy_gate.net.0.weight",
        vec![1, VOCAB + d + 1],
        vec![0f32; VOCAB + d + 1],
    )];
    let Some(path) = aug_dump("lonely-gate", &lonely) else {
        return;
    };
    let err = match Decoder::load(&path) {
        Ok(_) => panic!("expected a load error"),
        Err(e) => e,
    };
    assert!(err.contains("copy_gate.net.0.bias"), "{err}");
    let _ = std::fs::remove_file(&path);
}

/// The copy index and the engram history are session state: a snapshot
/// carries them, a restore brings them back, and a reset clears them
/// while leaving the weights and the feature mask in place.
#[test]
fn copy_and_engram_state_reset_and_snapshot() {
    let Some(path) = shipped_dump() else { return };
    let mut dec = Decoder::load(path).unwrap();
    let d = dec.cfg.d;
    dec.copy_gate = Some(CopyGate {
        w0: vec![0.0; VOCAB + d + 1],
        b0: vec![0.0],
        w2: vec![0.0],
        b2: 0.0,
        hidden: 1,
        d,
    });
    dec.engram = Some(Engram {
        buckets: 4,
        tables: (0..3)
            .map(|o| (0..16).map(|i| (o + i) as f32 * 0.01).collect())
            .collect(),
        projs: (0..3).map(|_| vec![0.02; VOCAB * 4]).collect(),
        biases: vec![None, None, None],
    });
    dec.set_features(0xffff_ff00);
    assert!(dec.copy_active() && dec.engram_active());

    let warm = [3u16, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5, 6, 7, 8, 9];
    let _ = dec.step(&warm);
    assert_eq!(dec.copy_state.ids.len(), warm.len());
    assert!(!dec.eng_hist.is_empty());
    let snap = dec.snapshot_full();

    let probe = [11u16, 12, 13];
    let first = dec.step_all(&probe);
    dec.restore(snap.clone());
    assert_eq!(dec.copy_state.ids.len(), warm.len());
    let second = dec.step_all(&probe);
    assert_eq!(first, second, "copy/engram state did not replay");

    // A mutation of the live state is undone by the snapshot, and the
    // snapshot is cloned rather than consumed.
    dec.copy_state.ids.push(99);
    dec.eng_hist.push(99);
    dec.restore(snap);
    assert_eq!(dec.copy_state.ids.len(), warm.len());
    assert_ne!(dec.eng_hist.last(), Some(&99));

    dec.reset();
    assert!(dec.copy_state.ids.is_empty());
    assert!(dec.copy_state.index.entries() == 0);
    assert_eq!(dec.copy_state.stored_upto, 0);
    assert!(dec.eng_hist.is_empty());
    assert!(dec.copy_active(), "reset keeps the feature mask");
}
