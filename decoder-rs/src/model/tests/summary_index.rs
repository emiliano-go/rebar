use super::*;

/// A tile close with summary slots rewrites the carry to
/// [sink][pooled summaries][recent], and a snapshot taken after it
/// replays identically.
#[test]
fn summary_carry_pools_and_keeps_the_ring_invariants() {
    let Some(base) = shipped_dump() else { return };
    let probe = Decoder::load(base).unwrap();
    let (d, heads, hd) = (probe.cfg.d, probe.cfg.heads, probe.cfg.hd);
    let (slots, rate, sink) = (4usize, 2usize, 2usize);
    let Some(on_path) = aug_dump("sum-on", &summary_extra(d, heads, slots, rate, sink, false))
    else {
        return;
    };
    let mut on = Decoder::load(&on_path).unwrap();
    let mut off = Decoder::load(&on_path).unwrap();
    off.set_features(0);
    assert!(on.summaries_active() && !off.summaries_active());
    assert_eq!(on.features() & FEATURE_SUMMARIES, FEATURE_SUMMARIES);
    let cfg = on.cfg;
    assert!(cfg.summary_tiles == slots && cfg.sink_tiles == sink);
    assert!(cfg.keep >= cfg.win_kv + slots + cfg.tile);
    assert!(cfg.cap >= cfg.keep + cfg.band);
    let n_tiles = 3usize;
    let prompt: Vec<u16> = (0..n_tiles * cfg.tile)
        .map(|i| ((i * 7 + 11) % 256) as u16)
        .collect();
    for &b in &prompt {
        let _ = on.step(&[b]);
        let _ = off.step(&[b]);
    }
    assert_eq!(off.st.n, n_tiles * cfg.tile, "the control never compresses");
    assert_eq!(on.st.n, cfg.win_kv + slots);
    assert_eq!(on.st.ring0, 0);
    assert_eq!(on.st.k0, on.st.t - on.st.n);
    let n = off.st.n;
    let recent = cfg.win_kv - sink;
    let end = n - recent;
    let groups = (end - sink).div_ceil(rate);
    assert!(groups >= slots);
    for li in 0..cfg.layers {
        for hh in 0..heads {
            let got = carry_logical(&on, li, hh);
            let all = carry_logical(&off, li, hh);
            let mut want: Vec<f32> = Vec::new();
            want.extend_from_slice(&all[..sink * hd]);
            for t in 0..slots {
                let g = groups - slots + t;
                let start = (sink + g * rate) * hd;
                for o in 0..hd {
                    let mut acc = 0f64;
                    for q in 0..rate {
                        acc += all[start + q * hd + o] as f64;
                    }
                    want.push((acc / rate as f64) as f32);
                }
            }
            want.extend_from_slice(&all[end * hd..]);
            assert_eq!(got, want, "layer {li} head {hh}");
        }
    }
    // A snapshot taken after the compressed carry replays the same
    // continuation, and a reset starts the whole prompt over.
    let snap = on.snapshot_full();
    let probe = [1u16, 2, 3, 4, 5];
    let first = on.step_all(&probe);
    on.restore(snap);
    assert_eq!(on.st.n, cfg.win_kv + slots);
    assert_eq!(on.step_all(&probe), first, "summary carry did not replay");
    on.reset();
    assert_eq!(on.st.n, 0);
    let mut fresh = Decoder::load(&on_path).unwrap();
    for &b in &prompt {
        let _ = on.step(&[b]);
        let _ = fresh.step(&[b]);
    }
    assert_eq!(on.step_all(&probe), fresh.step_all(&probe));
    let _ = std::fs::remove_file(&on_path);
}

/// A speculative snapshot taken mid-tile must replay a continuation that
/// CLOSES the tile: the close rewrites the whole carry, so the snapshot
/// has to save every ring slot, not only the ones the next appends land
/// on. (The compaction writes from slot 0, far behind the append point.)
#[test]
fn summary_snapshot_across_a_tile_close_replays() {
    let Some(base) = shipped_dump() else { return };
    let probe = Decoder::load(base).unwrap();
    let (d, heads) = (probe.cfg.d, probe.cfg.heads);
    let (slots, rate, sink) = (4usize, 2usize, 1usize);
    let Some(path) = aug_dump(
        "sum-snap",
        &summary_extra(d, heads, slots, rate, sink, false),
    ) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    let cfg = dec.cfg;
    if cfg.win_kv >= 3 * cfg.tile {
        let _ = std::fs::remove_file(&path);
        return;
    }
    // Warm past win_kv so the coming close actually compresses.
    let warm: Vec<u16> = (0..cfg.win_kv + cfg.tile - 3)
        .map(|i| ((i * 7 + 3) % 256) as u16)
        .collect();
    for call in warm.chunks(cfg.band.min(cfg.tile)) {
        let _ = dec.step(call);
    }
    assert!(dec.st.n > cfg.win_kv, "the close would not compress");
    let probe_len = (cfg.tile - dec.st.tile_n).min(cfg.band);
    assert!(probe_len > 0);
    let snap = dec.snapshot(probe_len);
    let probe: Vec<u16> = (0..probe_len)
        .map(|i| ((i * 11 + 1) % 256) as u16)
        .collect();
    let first = dec.step_all(&probe);
    dec.restore(snap);
    let second = dec.step_all(&probe);
    assert_eq!(first, second, "summary snapshot lost the compacted carry");
    let _ = std::fs::remove_file(&path);
}

/// The conv path reads the evicted body with kernel == stride and drops a
/// tail shorter than the kernel; the one-tap fixture makes the expected
/// summary exactly the first key of each group.
#[test]
fn summary_conv_reads_the_evicted_body() {
    let Some(base) = shipped_dump() else { return };
    let probe = Decoder::load(base).unwrap();
    let (d, heads, hd) = (probe.cfg.d, probe.cfg.heads, probe.cfg.hd);
    let (slots, rate, sink) = (3usize, 2usize, 1usize);
    let Some(path) = aug_dump(
        "sum-conv",
        &summary_extra(d, heads, slots, rate, sink, true),
    ) else {
        return;
    };
    let mut on = Decoder::load(&path).unwrap();
    let mut off = Decoder::load(&path).unwrap();
    off.set_features(0);
    let cfg = on.cfg;
    let prompt: Vec<u16> = (0..2 * cfg.tile)
        .map(|i| ((i * 5 + 3) % 256) as u16)
        .collect();
    for &b in &prompt {
        let _ = on.step(&[b]);
        let _ = off.step(&[b]);
    }
    // Two tiles of 64 make n = 128 == win_kv: nothing evicted yet, and a
    // third tile is what evicts the body this fixture summarises.
    if cfg.win_kv >= 3 * cfg.tile {
        let _ = std::fs::remove_file(&path);
        return;
    }
    for &b in &prompt[..cfg.tile] {
        let _ = on.step(&[b]);
        let _ = off.step(&[b]);
    }
    assert_eq!(on.st.n, cfg.win_kv + slots);
    let n = off.st.n;
    let recent = cfg.win_kv - sink;
    let end = n - recent;
    let n_out = (end - sink) / rate;
    assert!(n_out >= slots, "the fixture body has too few conv outputs");
    for li in 0..cfg.layers {
        for hh in 0..heads {
            let got = carry_logical(&on, li, hh);
            let all = carry_logical(&off, li, hh);
            for t in 0..slots {
                let p = n_out - slots + t;
                for o in 0..hd {
                    // The single tap is (out 0, in 0, kernel 0) with a zero
                    // bias, so Y[0, tt] is the channel-0 body value at
                    // position tt and every other output channel is 0.
                    // The kept summary (t, o) is Y[o, p] (the conv output
                    // is regrouped by the reshape).
                    let want = if o == 0 {
                        all[(sink + p * rate) * hd]
                    } else {
                        0.0
                    };
                    let g = got[(sink + t) * hd + o];
                    assert!(
                        (g - want).abs() < 1e-6,
                        "l{li} h{hh} s{t} c{o}: {g} != {want}"
                    );
                }
            }
            assert_eq!(&got[(sink + slots) * hd..], &all[end * hd..]);
        }
    }
    let _ = std::fs::remove_file(&path);
}

/// `conv_summaries` against the conv's own definition:
/// `Y[o, p] = bias[o] + sum_c sum_k W[o, c, k] * body[p*rate + k, c]`,
/// and the join keeps the last `take` outputs as `summary[t, o] =
/// Y[o, n_out - take + t]`. The one-tap fixture above only uses channel 0
/// of a square-ish layout, so it cannot see a channel/position swap; this
/// one uses every weight and a non-square output.
#[test]
fn conv_summaries_matches_the_conv_definition() {
    let (hd, rate, len, take) = (2usize, 2usize, 6usize, 2usize);
    let body: Vec<f32> = (0..len * hd).map(|i| (i as f32) * 0.37 - 1.0).collect();
    let weight: Vec<f32> = (0..hd * hd * rate)
        .map(|i| ((i * 7 + 3) % 11) as f32 * 0.2 - 1.0)
        .collect();
    let bias = [0.25f32, -0.5];
    let mut got = vec![0f32; take * hd];
    conv_summaries(&body, hd, len, rate, &weight, &bias, take, &mut got);
    let n_out = len / rate;
    for t in 0..take {
        let p = n_out - take + t;
        for o in 0..hd {
            let mut want = bias[o] as f64;
            for c in 0..hd {
                for k in 0..rate {
                    want += (weight[(o * hd + c) * rate + k] as f64)
                        * (body[(p * rate + k) * hd + c] as f64);
                }
            }
            let g = got[t * hd + o] as f64;
            assert!((g - want).abs() < 1e-5, "t{t} o{o}: {g} != {want}");
        }
    }
}

/// The two summary kernels on their own: a conv keeps only whole kernel
/// groups and the last slots, a pool keeps the short tail as one honest
/// mean.
#[test]
fn summary_kernels_drop_the_conv_tail_and_mean_the_short_group() {
    let hd = 2usize;
    let body = [1f32, 10.0, 3.0, 30.0, 5.0, 50.0, 7.0, 70.0, 9.0, 90.0];
    // (o, i, k) layout: o0 sums x[i=0,k=0] + x[i=1,k=1],
    // o1 sums x[i=0,k=1] + x[i=1,k=0].
    let w = [1f32, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let bias = [0.5f32, -0.5];
    let mut conv_out = [0f32; 2];
    // len 5, rate 2: two conv outputs, the fifth position is a dropped
    // tail; keeping one summary keeps the last output p = 1. The summary
    // is Y[o, p] (the conv output is channel-major and the reshape
    // regroups it), so with this weight:
    //   o0 = Y[0, 1] = bias[0] + body[2, 0] + body[3, 1] = 0.5 + 5 + 70
    //   o1 = Y[1, 1] = bias[1] + body[3, 0] + body[2, 1] = -0.5 + 7 + 50
    conv_summaries(&body, hd, 5, 2, &w, &bias, 1, &mut conv_out);
    assert_eq!(conv_out[0], 0.5 + 5.0 + 70.0);
    assert_eq!(conv_out[1], -0.5 + 7.0 + 50.0);

    let mut pool_out = [0f32; 4];
    pool_summaries(&body, hd, 5, 2, 2, &mut pool_out);
    // groups: (0,1), (2,3), short tail (4). The last two are kept.
    assert_eq!(pool_out, [6.0, 60.0, 9.0, 90.0]);
}

/// The persistent index stores one summary per kept tile position with
/// the slot's fingerprint, position and eviction stamp together, hits
/// only on the same 8-gram, and a reset puts the loaded state back.
#[test]
fn index_stores_retrieves_and_resets() {
    let Some(base) = shipped_dump() else { return };
    let probe = Decoder::load(base).unwrap();
    let d = probe.cfg.d;
    let (tile, band) = (probe.cfg.tile, probe.cfg.band);
    let size = 256usize;
    let tick0 = 7i64;
    let Some(path) = aug_dump("index", &index_extra(d, size, tick0, 3)) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    assert_eq!(dec.features() & FEATURE_INDEX, FEATURE_INDEX);
    assert!(dec.index_active());
    let first: Vec<u16> = (0..tile).map(|i| ((i * 13 + 5) % 256) as u16).collect();
    for chunk in first.chunks(tile.min(band)) {
        let _ = dec.step(chunk);
    }
    let z = dec.st.bank[..d].to_vec();
    let keys = pack8_ref(&first);
    let mut want: std::collections::HashMap<usize, (i64, i64)> = std::collections::HashMap::new();
    for local in 7..tile {
        let key = keys[local];
        want.insert(key.rem_euclid(size as i64) as usize, (key, local as i64));
    }
    {
        let ix = dec.index.as_ref().unwrap();
        assert_eq!(ix.st.tick, tick0 + 1, "one store call, one tick");
        for (&slot, &(key, pos)) in &want {
            assert_eq!(ix.st.seen(slot), 1.0, "slot {slot} not seen");
            assert_eq!(ix.st.fp(slot), key, "slot {slot} fingerprint");
            assert_eq!(ix.st.pos(slot), pos, "slot {slot} position");
            assert_eq!(ix.st.age(slot), tick0, "slot {slot} age");
            assert_eq!(ix.st.row(slot), &z[..], "slot {slot} value");
        }
    }
    // The same bytes again: every 8-gram from local 7 on is now in the
    // table, so the index residual changes the row. Switching the bit
    // off must give the control row and leave the table alone.
    let snap = dec.snapshot_full();
    let second = dec.step_all(&first);
    dec.restore(snap.clone());
    dec.set_features(0);
    assert!(!dec.index_active());
    assert_eq!(
        dec.index.as_ref().unwrap().st.tick,
        tick0,
        "switching the index off restores the loaded state"
    );
    let control = dec.step_all(&first);
    assert_ne!(second, control, "the retrieval never fired");
    assert_eq!(
        dec.index.as_ref().unwrap().st.tick,
        tick0,
        "a disabled feature still stored"
    );
    dec.set_features(0xffff_ff00);
    dec.restore(snap);
    assert_eq!(
        dec.step_all(&first),
        second,
        "index snapshot did not replay"
    );
    dec.reset();
    let ix = dec.index.as_ref().unwrap();
    assert_eq!(ix.st.tick, tick0);
    assert_eq!(ix.st.fp_vec(), ix.base.fp_vec());
    assert_eq!(ix.st.pos_vec(), ix.base.pos_vec());
    assert_eq!(ix.st.table_vec(), ix.base.table_vec());
    assert!(ix.hist.is_empty() && ix.tile_keys.is_empty());
    assert!(dec.index_active(), "reset keeps the feature mask");
    let _ = std::fs::remove_file(&path);
}

/// The index table is paged behind `Arc`s: a clone is a snapshot that
/// shares every page, and a store copies at most the page it writes. The
/// dense clone this replaces was `size*d` floats plus the bookkeeping.
#[test]
fn index_state_is_copy_on_write() {
    use std::sync::Arc;
    let size = 4096usize;
    let vw = 16usize;
    let pages = size / INDEX_PAGE_SLOTS;
    let mut st = IndexState::new(size, vw, 3);
    for slot in 0..size {
        let row: Vec<f32> = (0..vw).map(|k| slot as f32 + k as f32 * 0.25).collect();
        st.store_slot(slot, &row, slot as i64, 1, slot as i64);
    }
    st.tick = 11;

    let snap = st.clone();
    assert_eq!(snap.pages.len(), pages);
    assert!(
        st.pages
            .iter()
            .zip(&snap.pages)
            .all(|(a, b)| Arc::ptr_eq(a, b)),
        "a snapshot must share every page, not copy the table"
    );
    let dense = size * vw * 4 + size * 4 + size * 8 * 3;
    let shared = snap.pages.len() * std::mem::size_of::<Arc<IndexPage>>();
    assert!(
        shared * 100 < dense,
        "snapshot keeps {shared} B of pointers, dense clone was {dense} B"
    );

    // Writing one slot copies exactly its page.
    let slot = 7 * INDEX_PAGE_SLOTS + 5;
    let row = vec![9.0f32; vw];
    st.store_slot(slot, &row, 99, 2, 77);
    for p in 0..pages {
        if p == slot / INDEX_PAGE_SLOTS {
            assert!(
                !Arc::ptr_eq(&st.pages[p], &snap.pages[p]),
                "the written page must be copied, not mutated in place"
            );
        } else {
            assert!(
                Arc::ptr_eq(&st.pages[p], &snap.pages[p]),
                "page {p} was copied without a write"
            );
        }
    }
    // Both sides kept exact values.
    assert_eq!(snap.fp(slot), slot as i64);
    let want: Vec<f32> = (0..vw).map(|k| slot as f32 + k as f32 * 0.25).collect();
    assert_eq!(snap.row(slot), &want[..]);
    assert_eq!(st.fp(slot), 99);
    assert_eq!(st.row(slot), &row[..]);
    assert_eq!(st.tick, 11, "a store does not move the clock by itself");

    // Two snapshots restore independent states.
    let s1 = st.clone();
    st.store_slot(slot, &vec![1.0; vw], 1, 3, 1);
    let s2 = st.clone();
    st.store_slot(slot, &vec![2.0; vw], 2, 4, 2);
    st = s1.clone();
    assert_eq!(st.fp(slot), 99);
    st = s2.clone();
    assert_eq!(st.fp(slot), 1);
}

/// A table whose slot count is not a multiple of the page size has a short
/// last page: the slot arithmetic must stay inside it, and a write there
/// copies that page only.
#[test]
fn index_state_handles_a_partial_last_page() {
    use std::sync::Arc;
    let (size, vw) = (300usize, 3usize);
    let mut st = IndexState::new(size, vw, 0);
    assert_eq!(st.pages.len(), 2);
    assert_eq!(st.pages[1].table.len(), 44 * vw, "the last page is short");
    let snap = st.clone();
    let last = size - 1;
    let row = [1.0f32, 2.0, 3.0];
    st.store_slot(last, &row, 7, 4, 5);
    assert_eq!(st.row(last), &row[..]);
    assert_eq!(st.fp(last), 7);
    assert_eq!(st.age(last), 4);
    assert_eq!(st.pos(last), 5);
    assert_eq!(st.seen(last), 1.0);
    assert!(!Arc::ptr_eq(&st.pages[1], &snap.pages[1]));
    assert!(
        Arc::ptr_eq(&st.pages[0], &snap.pages[0]),
        "page 0 untouched"
    );
    assert_eq!(snap.seen(last), 0.0, "the snapshot is isolated");
}

/// A decoder snapshot carries the index by sharing its pages, and a
/// restore puts every value back - into this handle or another one with
/// the same geometry.
#[test]
fn index_snapshot_shares_pages_and_restores() {
    use std::sync::Arc;
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let size = 4096usize;
    let Some(path) = aug_dump("index-cow", &index_extra(d, size, 4, 13)) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    let warm: Vec<u16> = (0..dec.cfg.tile)
        .map(|i| ((i * 17 + 3) % 256) as u16)
        .collect();
    for chunk in warm.chunks(dec.cfg.band) {
        let _ = dec.step(chunk);
    }

    let snap = dec.snapshot_full();
    {
        let live = dec.index.as_ref().unwrap();
        let saved = snap
            .index
            .as_ref()
            .expect("a full snapshot saves the index");
        assert_eq!(saved.pages.len(), size / INDEX_PAGE_SLOTS);
        assert!(
            live.st
                .pages
                .iter()
                .zip(&saved.pages)
                .all(|(a, b)| Arc::ptr_eq(a, b)),
            "the snapshot copied the table instead of sharing pages"
        );
    }

    // Mutate one slot of one page behind the snapshot.
    let slot = 3 * INDEX_PAGE_SLOTS + 2;
    let row = vec![0.5f32; d];
    dec.index
        .as_mut()
        .unwrap()
        .st
        .store_slot(slot, &row, 12345, 5, 9);
    {
        let live = dec.index.as_ref().unwrap();
        let saved = snap.index.as_ref().unwrap();
        for p in 0..live.st.pages.len() {
            if p == slot / INDEX_PAGE_SLOTS {
                assert!(!Arc::ptr_eq(&live.st.pages[p], &saved.pages[p]));
            } else {
                assert!(Arc::ptr_eq(&live.st.pages[p], &saved.pages[p]));
            }
        }
    }
    let second = dec.snapshot_full();

    dec.restore(snap.clone());
    assert_eq!(
        dec.index.as_ref().unwrap().st.fp(slot),
        snap.index.as_ref().unwrap().fp(slot)
    );
    assert_eq!(
        dec.index.as_ref().unwrap().st.row(slot),
        snap.index.as_ref().unwrap().row(slot)
    );
    dec.restore(second.clone());
    assert_eq!(dec.index.as_ref().unwrap().st.fp(slot), 12345);
    assert_eq!(dec.index.as_ref().unwrap().st.row(slot), &row[..]);

    // The same snapshot into another handle of the same geometry.
    let mut other = Decoder::load(&path).unwrap();
    other.restore(second);
    assert_eq!(other.index.as_ref().unwrap().st.fp(slot), 12345);
    assert_eq!(other.index.as_ref().unwrap().st.row(slot), &row[..]);
    let _ = std::fs::remove_file(&path);
}

/// The 16-byte persistent key against torch `v6.pack_keys` on ids
/// 10..27. The first fifteen positions are the -1 sentinel; the three
/// real keys exercise the int64 mix, whose arithmetic shifts and
/// wrapping multiplies are the parts a naive port gets wrong.
#[test]
fn index_key_order16_matches_pack_keys() {
    let ids: Vec<u16> = (10..28).collect();
    let mut ix8 = tiny_index(8, 1, 8, 1, IndexVal::Tile);
    let k8: Vec<i64> = ids.iter().map(|&b| ix8.key_for(b)).collect();
    assert!(k8[..7].iter().all(|&k| k == -1));
    assert_eq!(
        &k8[7..],
        &[
            1490494603487429396,
            1573317556448902284,
            1656140509410375172,
            1738963462371848060,
            1821786415333320948,
            1904609368294793836,
            1987432321256266724,
            2070255274217739612,
            2153078227179212500,
            2235901180140685388,
            2318724133102158276,
        ]
    );
    let mut ix16 = tiny_index(16, 1, 8, 1, IndexVal::Tile);
    let k16: Vec<i64> = ids.iter().map(|&b| ix16.key_for(b)).collect();
    assert!(k16[..15].iter().all(|&k| k == -1));
    assert_eq!(
        &k16[15..],
        &[
            6648705411568943739,
            7909192811369366234,
            6855461168431389174
        ]
    );
    // The history keeps exactly the fifteen bytes the second fold can
    // reach, so the next key is the same as one computed from the stream.
    assert_eq!(ix16.hist, ids[ids.len() - 15..]);
}

/// The two-way table's slot choice, latest-wins dedupe and eviction clock
/// against a `PersistentIndex(ways=2)` trace from torch. Each case is one
/// single-key store followed by the fingerprint, age, slot and hit
/// columns the reference produced.
#[test]
fn index_ways2_matches_the_reference() {
    let keys = [5i64, 13, 5, 21, 29, 5, -3];
    let cases: Vec<(i64, Vec<i64>, Vec<i64>, Vec<usize>, Vec<bool>)> = vec![
        (
            5,
            vec![-1, -1, 5, -1, -1, -1, -1, -1],
            vec![0, 0, 0, 0, 0, 0, 0, 0],
            vec![2, 3, 2, 3, 3, 2, 3],
            vec![true, false, true, false, false, true, false],
        ),
        (
            13,
            vec![-1, -1, 5, 13, -1, -1, -1, -1],
            vec![0, 0, 0, 1, 0, 0, 0, 0],
            vec![2, 3, 2, 3, 3, 2, 3],
            vec![true, true, true, false, false, true, false],
        ),
        (
            5,
            vec![-1, -1, 5, 13, -1, -1, -1, -1],
            vec![0, 0, 2, 1, 0, 0, 0, 0],
            vec![2, 3, 2, 3, 3, 2, 3],
            vec![true, true, true, false, false, true, false],
        ),
        (
            21,
            vec![-1, -1, 5, 21, -1, -1, -1, -1],
            vec![0, 0, 2, 3, 0, 0, 0, 0],
            vec![2, 3, 2, 3, 3, 2, 3],
            vec![true, false, true, true, false, true, false],
        ),
        (
            29,
            vec![-1, -1, 29, 21, -1, -1, -1, -1],
            vec![0, 0, 4, 3, 0, 0, 0, 0],
            vec![3, 3, 3, 3, 2, 3, 3],
            vec![false, false, false, true, true, false, false],
        ),
        (
            5,
            vec![-1, -1, 29, 5, -1, -1, -1, -1],
            vec![0, 0, 4, 5, 0, 0, 0, 0],
            vec![3, 3, 3, 3, 2, 3, 3],
            vec![true, false, true, false, true, true, false],
        ),
        (
            -3,
            vec![-1, -1, -3, 5, -1, -1, -1, -1],
            vec![0, 0, 6, 5, 0, 0, 0, 0],
            vec![3, 3, 3, 3, 3, 3, 2],
            vec![true, false, true, false, false, true, true],
        ),
    ];
    let mut ix = tiny_index(8, 2, 8, 2, IndexVal::Tile);
    for (i, (key, fp, age, slots, hits)) in cases.into_iter().enumerate() {
        let row = [i as f32, i as f32 + 10.0];
        ix.store(&[key], &[i as i64], &row, 2);
        assert_eq!(ix.st.fp_vec(), fp, "fingerprints after store {i}");
        assert_eq!(ix.st.age_vec(), age, "ages after store {i}");
        assert_eq!(
            keys.iter().map(|&k| ix.slot_of(k)).collect::<Vec<_>>(),
            slots,
            "slots after store {i}"
        );
        for (j, &k) in keys.iter().enumerate() {
            assert_eq!(ix.hit(k).is_some(), hits[j], "hit {k} after store {i}");
        }
    }
    // One call with three keys: the last writer per resolved slot wins for
    // every field together, and the clock advances once for the call.
    ix.store(&[13, 13, 37], &[9, 10, 11], &[7.0; 6], 2);
    assert_eq!(ix.st.fp(2), -3);
    assert_eq!(ix.st.fp(3), 37);
    assert_eq!(ix.st.age(3), 7);
    assert_eq!(ix.st.tick, 8);
    assert_eq!(ix.st.pos(3), 11, "the last writer's position");
}

/// Each value mode's table width is enforced, and unknown modes, way
/// counts and non-divisible sizes are refused by name.
#[test]
fn index_value_mode_geometry_is_validated() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let size = 64usize;
    for (mode, vw, tag) in [
        (0.0f32, d, "tile"),
        (1.0, 1, "byte"),
        (2.0, VOCAB, "logit"),
        (3.0, d, "next"),
    ] {
        let mut extra = index_extra_width(d, size, 3, 5, vw);
        extra.push(("__geometry.index_val", vec![1], vec![mode]));
        let path = aug_dump(&format!("idx-mode-{tag}"), &extra).unwrap();
        let dec = Decoder::load(&path).unwrap();
        assert_eq!(dec.index_geometry().3, vw, "{tag} width");
        let _ = std::fs::remove_file(&path);
    }
    // A table whose width disagrees with the mode is a load error, not a
    // decoder that reads the wrong numbers.
    let mut extra = index_extra_width(d, size, 3, 5, d);
    extra.push(("__geometry.index_val", vec![1], vec![1.0]));
    let path = aug_dump("idx-mode-bad-width", &extra).unwrap();
    let err = match Decoder::load(&path) {
        Err(e) => e,
        Ok(_) => panic!("a byte-mode table of width d loaded"),
    };
    assert!(err.contains("index_state.table"), "{err}");
    assert!(err.contains("Byte"), "{err}");
    let _ = std::fs::remove_file(&path);
    // An unknown mode is refused by its number.
    let path = aug_dump(
        "idx-mode-bad",
        &[("__geometry.index_val", vec![1], vec![4.0])],
    )
    .unwrap();
    let err = match Decoder::load(&path) {
        Err(e) => e,
        Ok(_) => panic!("index_val 4 loaded"),
    };
    assert!(err.contains("index_val 4"), "{err}");
    let _ = std::fs::remove_file(&path);
    // A three-way table is not in the reference.
    let path = aug_dump(
        "idx-ways-bad",
        &[("__geometry.index_ways", vec![1], vec![3.0])],
    )
    .unwrap();
    let err = match Decoder::load(&path) {
        Err(e) => e,
        Ok(_) => panic!("index_ways 3 loaded"),
    };
    assert!(err.contains("index_ways 3"), "{err}");
    let _ = std::fs::remove_file(&path);
    // Set-mapping needs the slot count divisible by the way count.
    let extra = index_extra_width(d, 63, 3, 5, d);
    let mut extra = extra;
    extra.push(("__geometry.index_ways", vec![1], vec![2.0]));
    let path = aug_dump("idx-ways-nondiv", &extra).unwrap();
    let err = match Decoder::load(&path) {
        Err(e) => e,
        Ok(_) => panic!("a non-divisible table loaded"),
    };
    assert!(err.contains("not divisible"), "{err}");
    let _ = std::fs::remove_file(&path);
}

/// Position modes store on every call, so a speculative snapshot that
/// cannot close a tile must still save the table and the waiting key.
#[test]
fn index_next_mode_snapshot_carries_pending_store() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let mut extra = index_extra_width(d, 64, 0, 9, d);
    extra.push(("__geometry.index_val", vec![1], vec![3.0]));
    let path = aug_dump("idx-next-snap", &extra).unwrap();
    let mut dec = Decoder::load(&path).unwrap();
    let warm: Vec<u16> = (0..10).map(|i| ((i * 3 + 1) % 256) as u16).collect();
    let _ = dec.step(&warm);
    let pending = dec.index.as_ref().unwrap().pending;
    assert!(pending.is_some(), "the last token waits for its next byte");
    let table = dec.index.as_ref().unwrap().st.table_vec();
    let fp = dec.index.as_ref().unwrap().st.fp_vec();
    // A one-token chunk cannot close a tile, but it stores the waiting
    // key before retrieving.
    let snap = dec.snapshot(1);
    let _ = dec.step(&[77]);
    assert_ne!(dec.index.as_ref().unwrap().st.table_vec(), table);
    dec.restore(snap);
    assert_eq!(dec.index.as_ref().unwrap().st.table_vec(), table);
    assert_eq!(dec.index.as_ref().unwrap().st.fp_vec(), fp);
    assert_eq!(dec.index.as_ref().unwrap().pending, pending);
    // Full snapshot replays the same continuation.
    let snap = dec.snapshot_full();
    let probe: Vec<u16> = (0..7).map(|i| ((i * 5 + 2) % 256) as u16).collect();
    let first = dec.step_all(&probe);
    dec.restore(snap);
    assert_eq!(dec.step_all(&probe), first);
    // Reset restores the loaded index and clears the per-stream history.
    dec.reset();
    let ix = dec.index.as_ref().unwrap();
    assert!(ix.pending.is_none());
    assert!(ix.hist.is_empty() && ix.tile_keys.is_empty());
    assert_eq!(ix.st.table_vec(), ix.base.table_vec());
    assert_eq!(ix.st.tick, ix.base.tick);
    let _ = std::fs::remove_file(&path);
}

/// The f32 copy of an int64 index field is rounded past 2^24, which is
/// every real 8-gram key: a reloaded fingerprint would never equal its
/// key. The `__i64` limbs must win over that copy, carry negatives as
/// two's complement and cover the clock too; a partial or non-integral
/// limb set is refused rather than guessed.
#[test]
fn index_state_limbs_load_i64_exactly() {
    let Some(base) = shipped_dump() else { return };
    let d = Decoder::load(base).unwrap().cfg.d;
    let size = 64usize;
    let big = (1i64 << 60) + 12345; // a real 8-gram key's scale
    let neg = -(1i64 << 40) - 7; // two's complement, not a magnitude
    let age = (1i64 << 50) + 3;
    let tick = (1i64 << 40) + 9; // past f32's exact integer range
    let extra = |fields: &[(&str, i64)]| -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = index_extra(d, size, 7, 3)
            .into_iter()
            .map(|(n, s, v)| (n.to_string(), s, v))
            .collect();
        for &(name, value) in fields {
            for (i, limb) in i64_limbs(value).into_iter().enumerate() {
                let dims = if name == "tick" { vec![1] } else { vec![size] };
                let n = dims[0];
                out.push((format!("__i64.index_state.{name}.{i}"), dims, vec![limb; n]));
            }
        }
        out
    };
    let load = |tag: &str, rows: &[(String, Vec<usize>, Vec<f32>)]| -> Result<Decoder, String> {
        let refs: Vec<(&str, Vec<usize>, Vec<f32>)> = rows
            .iter()
            .map(|(n, s, v)| (n.as_str(), s.clone(), v.clone()))
            .collect();
        let path = aug_dump(tag, &refs).unwrap();
        let out = Decoder::load(&path);
        let _ = std::fs::remove_file(&path);
        out
    };

    let rows = extra(&[("fp", big), ("pos", neg), ("age", age), ("tick", tick)]);
    let dec = load("index-limbs", &rows).unwrap();
    {
        let ix = dec.index.as_ref().unwrap();
        let fp = ix.st.fp_vec();
        assert!(fp.iter().all(|&v| v == big), "fp limbs: {:?}", &fp[..3]);
        assert!(ix.st.pos_vec().iter().all(|&v| v == neg), "pos limbs");
        assert!(ix.st.age_vec().iter().all(|&v| v == age), "age limbs");
        assert_eq!(ix.st.tick, tick, "tick limbs beat __geometry.index_tick");
        assert_eq!(ix.base.fp(0), big, "the reset state is exact too");
        assert_eq!(ix.base.tick, tick);
    }

    // Limb 0 alone: the set is incomplete, and a zero high half would be
    // a silently wrong key instead of an error.
    let mut partial: Vec<(String, Vec<usize>, Vec<f32>)> = extra(&[]).into_iter().collect();
    partial.push(("__i64.index_state.fp.0".into(), vec![size], vec![0.0; size]));
    let err = match load("index-limbs-partial", &partial) {
        Err(e) => e,
        Ok(_) => panic!("a partial limb set loaded"),
    };
    assert!(err.contains("incomplete"), "{err}");

    // A limb that is not a 16-bit integer is a dump bug, not a value.
    let mut bad: Vec<(String, Vec<usize>, Vec<f32>)> = extra(&[]).into_iter().collect();
    for i in 0..4 {
        bad.push((
            format!("__i64.index_state.fp.{i}"),
            vec![size],
            vec![if i == 0 { 70000.0 } else { 0.0 }; size],
        ));
    }
    let err = match load("index-limbs-bad", &bad) {
        Err(e) => e,
        Ok(_) => panic!("a non-integral limb loaded"),
    };
    assert!(err.contains("16-bit integer"), "{err}");
}

/// The index's rolling key history across calls: every position's key is
/// `pack_keys`'s newest-first base-261 fold of the trailing eight bytes,
/// -1 at the stream head, and a call boundary changes nothing. This is
/// the key the loaded table's fingerprints are compared against, so a
/// different byte order would silently never hit.
#[test]
fn index_key_history_matches_pack_keys_across_calls() {
    let Some(base) = shipped_dump() else { return };
    let probe = Decoder::load(base).unwrap();
    let d = probe.cfg.d;
    let (tile, band) = (probe.cfg.tile, probe.cfg.band);
    let Some(path) = aug_dump("index-keys", &index_extra(d, 256, 0, 5)) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    let bytes: Vec<u16> = (0..tile - 1).map(|i| ((i * 13 + 5) % 256) as u16).collect();
    // Two calls, so the history has to survive the boundary.
    let split = (tile - 1) / 2;
    for chunk in [&bytes[..split], &bytes[split..]] {
        for call in chunk.chunks(band.min(chunk.len())) {
            let _ = dec.step(call);
        }
    }
    let want = pack8_ref(&bytes);
    let ix = dec.index.as_ref().unwrap();
    assert_eq!(ix.tile_keys.len(), bytes.len());
    for p in 0..bytes.len() {
        assert_eq!(ix.tile_keys[p], want[p], "position {p}");
    }
    assert_eq!(ix.hist, bytes[bytes.len() - 7..]);
    let _ = std::fs::remove_file(&path);
}
