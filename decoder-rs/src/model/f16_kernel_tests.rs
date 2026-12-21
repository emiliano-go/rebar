use super::*;

fn rng(seed: &mut u32) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    (*seed as f32 / u32::MAX as f32 - 0.5) * 0.1
}

fn check(out_n: usize, in_n: usize) {
    let mut seed = 0x1357_9bdfu32;
    let w: Vec<f32> = (0..out_n * in_n).map(|_| rng(&mut seed)).collect();
    let x: Vec<f32> = (0..in_n).map(|_| rng(&mut seed)).collect();
    let wh = to_half(&w);
    let mut wide = vec![0f32; out_n];
    let mut narrow = vec![0f32; out_n];
    matvec(&x, &w, None, out_n, in_n, &mut wide);
    matvec(&x, &w, Some(wh.as_slice()), out_n, in_n, &mut narrow);
    let worst = wide
        .iter()
        .zip(narrow.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(worst < 2e-3, "{out_n}x{in_n}: f16 drift {worst}");
    let arg = |v: &[f32]| {
        (0..v.len())
            .max_by(|i, j| v[*i].partial_cmp(&v[*j]).unwrap())
            .unwrap()
    };
    assert_eq!(arg(&wide), arg(&narrow), "{out_n}x{in_n}: argmax moved");
}

#[test]
fn f16_matvec_tracks_f32() {
    check(64, 128);
    check(260, 128);
    check(96, 250);
    check(37, 129);
}

/// The scalar half conversion is the fallback for a row tail and for the
/// pool transpose, so it must round like the hardware: nearest, ties to
/// even. A midpoint between two adjacent halves has exactly 0x1000
/// dropped bits; the obvious `(man + 0x1000) >> 13` rounds every tie up
/// even when the lower neighbour is the even one.
#[test]
fn scalar_half_conversion_rounds_ties_to_even() {
    for h in [0x3c00u16, 0x3c01, 0x3800, 0x3801, 0x4000, 0x4001] {
        let lo = f16_bits_to_f32(h);
        let hi = f16_bits_to_f32(h + 1);
        let mid = lo + 0.5 * (hi - lo);
        let want = if h & 1 == 0 { h } else { h + 1 };
        assert_eq!(
            f32_to_f16_bits(mid),
            want,
            "tie between {h:#06x} and {:#06x}",
            h + 1
        );
    }
    // Every finite normal half survives the f32 round trip unchanged.
    for h in (0x0400u16..=0x7bff).chain(0x8400u16..=0xfbff) {
        let f = f16_bits_to_f32(h);
        assert_eq!(f32_to_f16_bits(f), h, "round trip of {h:#06x}");
    }
    // The scalar path agrees with the f16c hardware conversion when the
    // processor has it (eight values, so `to_half` takes the wide path).
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("f16c") {
        let vals = [
            1.00048828125f32,
            1.00146484375,
            0.500244140625,
            0.501220703125,
            2.0009765625,
            2.001953125,
            -1.00048828125,
            -2.001953125,
        ];
        let hw = to_half(&vals);
        for (i, &v) in vals.iter().enumerate() {
            assert_eq!(f32_to_f16_bits(v), hw[i], "hardware disagrees at {v}");
        }
    }
}

/// Compare one row-wise result against its f32 reference: the drift is
/// bounded relative to the row's own scale and the argmax must not move.
fn check_rows(wide: &[f32], narrow: &[f32], out_n: usize, what: &str) {
    assert_eq!(wide.len(), narrow.len(), "{what}: length");
    for row in wide.chunks(out_n).zip(narrow.chunks(out_n)) {
        let scale = row.0.iter().fold(1f32, |m, v| m.max(v.abs()));
        let worst = row
            .0
            .iter()
            .zip(row.1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            worst <= 3e-2 * scale,
            "{what}: f16 drift {worst} at scale {scale}"
        );
        let arg = |v: &[f32]| {
            (0..v.len())
                .max_by(|i, j| v[*i].partial_cmp(&v[*j]).unwrap())
                .unwrap()
        };
        assert_eq!(arg(row.0), arg(row.1), "{what}: argmax moved");
    }
}

/// `matmat_rows` must use the half weights for every token count, whether
/// the f32 copy is still there (the embedding, `sq`) or was dropped.
#[test]
fn f16_matmat_tracks_f32_across_token_counts() {
    let d = 128usize;
    let half = 48usize;
    // (out_n, in_n) of the real matrices: output head, qkv, MLP in/out,
    // pool expert up and down.
    let shapes = [(VOCAB, d), (3 * d, d), (96, d), (d, half), (2 * half, d)];
    for (out_n, in_n) in shapes {
        for nt in [1usize, 2, 3, 8, 16, 17, 33] {
            let mut seed = 0x2468_ace1u32 ^ ((out_n * 31 + in_n * 17 + nt) as u32);
            let w: Vec<f32> = (0..out_n * in_n).map(|_| rng(&mut seed)).collect();
            let x: Vec<f32> = (0..nt * in_n).map(|_| rng(&mut seed)).collect();
            let wh = to_half(&w);
            let mut wide = vec![0f32; nt * out_n];
            let mut narrow = vec![0f32; nt * out_n];
            matmat_rows(&x, nt, &w, None, out_n, in_n, &mut wide, None, false);
            matmat_rows(&x, nt, &w, Some(&wh), out_n, in_n, &mut narrow, None, false);
            check_rows(&wide, &narrow, out_n, &format!("{out_n}x{in_n} nt={nt}"));

            // The half-only layout a f16 decoder keeps for most matrices.
            let mut half_only = vec![0f32; nt * out_n];
            matmat_rows(
                &x,
                nt,
                &[],
                Some(&wh),
                out_n,
                in_n,
                &mut half_only,
                None,
                false,
            );
            assert_eq!(
                half_only, narrow,
                "{out_n}x{in_n} nt={nt}: dropping the f32 copy changed the result"
            );
        }
    }
}

/// End to end: a decoder loaded with half weights produces the same rows
/// (within f16 tolerance) as the f32 one, and the single-token path agrees
/// with the batched row it is compared against by `step_pick`.
#[test]
fn f16_step_all_matches_f32() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../models/rebar-intent-v3d.pt.rs.bin"
    );
    if !std::path::Path::new(path).exists() {
        return;
    }
    let toks = [32u16, 33, 34, 35, 36, 37, 38, 39];
    let mut wide = Decoder::load(path).unwrap();
    let mut half = Decoder::load_with(path, true).unwrap();
    let a = wide.step_all(&toks);
    let b = half.step_all(&toks);
    check_rows(&a, &b, VOCAB, "step_all f32 vs f16");

    let mut single = Decoder::load_with(path, true).unwrap();
    let last = single.step(&toks);
    let batched = &b[(toks.len() - 1) * VOCAB..];
    let worst = last
        .iter()
        .zip(batched.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(worst < 1e-4, "step vs step_all last row drifted {worst}");
}

/// The precision policy is a group list: global, embedding-only (the
/// priority tensor), trunk-only without the embedding, or explicit groups.
#[test]
fn f16_scope_parses_every_mode() {
    use super::load::F16Cfg;
    let off = F16Cfg::parse("", false);
    assert_eq!(off, F16Cfg::OFF);
    assert!(!off.any());
    assert_eq!(F16Cfg::parse("0", false), F16Cfg::OFF);
    assert_eq!(F16Cfg::parse("1", false), F16Cfg::all(false));
    assert_eq!(F16Cfg::parse("true", true), F16Cfg::all(true));
    assert_eq!(F16Cfg::parse("all", false), F16Cfg::all(false));
    let priority = F16Cfg::parse("mixed", false);
    assert!(priority.emb && !priority.blocks && !priority.pool && !priority.slow);
    let trunk = F16Cfg::parse("blocks", false);
    assert!(!trunk.emb && trunk.blocks && trunk.pool && trunk.slow);
    let explicit = F16Cfg::parse("emb, pool", false);
    assert!(explicit.emb && explicit.pool);
    assert!(!explicit.blocks && !explicit.slow);
    assert!(F16Cfg::parse("mixed", true).keep_masters);
    // Row-count-adaptive needs every group in halves *and* the masters alive,
    // or a call past the crossover would have no f32 kernel to fall back to.
    let auto = F16Cfg::parse("auto", false);
    assert_eq!(auto, F16Cfg::all(true));
    assert!(auto.keep_masters);
}

/// The pool-dispatched f16 tile writes the same rows as the inline one:
/// the job carries row ranges, so a wrong split would leave gaps.
#[test]
fn f16_matmat_pool_matches_inline() {
    let Some(pool) = WorkerPool::new_capped() else {
        return;
    };
    if pool.workers() <= 1 {
        return;
    }
    let (out_n, in_n, nt) = (96usize, 128usize, 17usize);
    let mut seed = 0x5eed_1234u32;
    let w: Vec<f32> = (0..out_n * in_n).map(|_| rng(&mut seed)).collect();
    let x: Vec<f32> = (0..nt * in_n).map(|_| rng(&mut seed)).collect();
    let wh = to_half(&w);
    let mut inline = vec![0f32; nt * out_n];
    let mut pooled = vec![0f32; nt * out_n];
    matmat_rows(&x, nt, &[], Some(&wh), out_n, in_n, &mut inline, None, false);
    matmat_rows(
        &x,
        nt,
        &[],
        Some(&wh),
        out_n,
        in_n,
        &mut pooled,
        Some(&pool),
        false,
    );
    assert_eq!(inline, pooled, "pool split changed the f16 tile result");
}
