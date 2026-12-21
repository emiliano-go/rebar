//! ConvByte-Stem: arithmetic, streaming state, loader and cost.

use super::*;
use crate::model::conv::conv_stem_apply;

fn silu_ref(x: f32) -> f32 {
    (x as f64 / (1.0 + (-(x as f64)).exp())) as f32
}

/// Deterministic pseudo-random values without a dependency.
fn rng(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (((*seed >> 33) as u32) as f32 / (u32::MAX >> 1) as f32) - 1.0
}

fn rand_vec(len: usize, seed: &mut u64) -> Vec<f32> {
    (0..len).map(|_| rng(seed)).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

fn stem(d: usize, branches: &[(usize, usize)], seed: &mut u64) -> ConvStem {
    let bs: Vec<ConvBranch> = branches
        .iter()
        .map(|&(kernel, dilation)| ConvBranch {
            kernel,
            dilation,
            weight: rand_vec(d * kernel, seed),
        })
        .collect();
    let history = bs
        .iter()
        .map(|b| (b.kernel - 1) * b.dilation)
        .max()
        .unwrap_or(0);
    ConvStem {
        branches: bs,
        scale: rand_vec(d, seed),
        history,
    }
}

/// The definition, written the obvious way: a zero-padded causal conv over
/// the whole sequence.
fn naive(stem: &ConvStem, x: &[f32], n: usize, d: usize) -> Vec<f32> {
    let mut out = x.to_vec();
    for t in 0..n {
        for c in 0..d {
            let mut feat = 0f32;
            for br in &stem.branches {
                let mut y = 0f32;
                for j in 0..br.kernel {
                    let lag = (br.kernel - 1 - j) * br.dilation;
                    if t >= lag {
                        y += br.weight[c * br.kernel + j] * x[(t - lag) * d + c];
                    }
                }
                feat += silu_ref(y);
            }
            out[t * d + c] += stem.scale[c] * feat;
        }
    }
    out
}

#[test]
fn conv_matches_the_naive_definition() {
    let d = 8;
    let n = 11;
    let mut seed = 7u64;
    let st = stem(d, &[(3, 1), (3, 2), (5, 1)], &mut seed);
    let x = rand_vec(n * d, &mut seed);
    let mut buf = vec![0f32; st.history * d];
    let mut out = x.clone();
    conv_stem_apply(&st, &mut buf, &x, &mut out, n, d);
    let want = naive(&st, &x, n, d);
    for (i, (a, b)) in out.iter().zip(want.iter()).enumerate() {
        assert!((a - b).abs() <= 1e-5, "position {i}: {a} != {b} (d={d})");
    }
}

#[test]
fn streaming_chunks_match_one_pass_and_keep_the_history() {
    let d = 6;
    let n = 13;
    let mut seed = 11u64;
    let st = stem(d, &[(4, 1), (3, 2)], &mut seed);
    let x = rand_vec(n * d, &mut seed);

    let mut full_buf = vec![0f32; st.history * d];
    let mut full = x.clone();
    conv_stem_apply(&st, &mut full_buf, &x, &mut full, n, d);

    let mut buf = vec![0f32; st.history * d];
    let mut chunked = Vec::new();
    let mut at = 0;
    for len in [1usize, 2, 4, 6] {
        let end = (at + len).min(n);
        let xin = &x[at * d..end * d];
        let mut out = xin.to_vec();
        conv_stem_apply(&st, &mut buf, xin, &mut out, end - at, d);
        chunked.extend_from_slice(&out);
        at = end;
        if at == n {
            break;
        }
    }
    assert_eq!(at, n);
    for (i, (a, b)) in chunked.iter().zip(full.iter()).enumerate() {
        assert!((a - b).abs() <= 1e-5, "chunked position {i}: {a} != {b}");
    }
    assert_eq!(buf, full_buf, "history after chunks differs from one pass");
    // The buffer is exactly the last `history` input vectors.
    assert_eq!(buf, x[(n - st.history) * d..].to_vec());
}

#[test]
fn zero_weights_are_an_exact_identity() {
    let d = 5;
    let n = 4;
    let mut seed = 3u64;
    let mut st = stem(d, &[(3, 1), (5, 1)], &mut seed);
    for br in &mut st.branches {
        br.weight.iter_mut().for_each(|w| *w = 0.0);
    }
    let x = rand_vec(n * d, &mut seed);
    let mut out = x.clone();
    let mut buf = vec![0f32; st.history * d];
    conv_stem_apply(&st, &mut buf, &x, &mut out, n, d);
    assert_eq!(out, x, "zero weights must return the input unchanged");
}

/// The augmented shipped dump: conv tensors appended to the trunk dump.
fn conv_dump(tag: &str, kernel: usize, dilation: usize, zero: bool) -> Option<(String, usize)> {
    let base = shipped_dump()?;
    let d = Decoder::load(base).ok()?.cfg.d;
    let mut seed = 99u64;
    let mut weight = rand_vec(d * kernel, &mut seed);
    if zero {
        weight.iter_mut().for_each(|w| *w = 0.0);
    }
    let scale = vec![1.0f32; d];
    let name = "conv_stem.convs.0.weight".to_string();
    let dil = "__geometry.conv_dilations".to_string();
    let extra: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
        (name.as_str(), vec![d, 1, kernel], weight),
        ("conv_stem.scale", vec![d], scale),
        (dil.as_str(), vec![1], vec![dilation as f32]),
    ];
    aug_dump(tag, &extra).map(|p| (p, d))
}

#[test]
fn loader_reads_the_stem_and_the_feature_bit_gates_it() {
    let Some((path, _d)) = conv_dump("conv-load", 3, 1, false) else {
        return;
    };
    let mut dec = Decoder::load(&path).unwrap();
    assert_eq!(dec.features() & FEATURE_CONV_STEM, FEATURE_CONV_STEM);
    assert!(dec.conv_stem_active());
    let toks = [10u16, 11, 12, 13, 14, 15];
    let with = dec.step_all(&toks);
    dec.set_features(0);
    dec.reset();
    assert!(!dec.conv_stem_active());
    let without = dec.step_all(&toks);
    assert!(
        with.iter().zip(without.iter()).any(|(a, b)| a != b),
        "a trained stem must change the logits"
    );
    // Re-enabling starts from a clean history: the same tokens replay exactly.
    dec.set_features(FEATURE_CONV_STEM);
    dec.reset();
    let again = dec.step_all(&toks);
    assert_eq!(with, again, "conv history was not reset with its bit");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn zero_init_stem_is_bit_identical_at_graft() {
    let Some((path, _d)) = conv_dump("conv-zero", 5, 1, true) else {
        return;
    };
    let base = shipped_dump().unwrap();
    let toks = [3u16, 1, 4, 1, 5, 9, 2, 6];
    let mut with = Decoder::load(&path).unwrap();
    let mut without = Decoder::load(base).unwrap();
    assert_eq!(
        with.step_all(&toks),
        without.step_all(&toks),
        "zero weights + scale one must not change a single logit"
    );
    let _ = std::fs::remove_file(&path);
}

#[test]
fn decoder_streaming_and_snapshot_carry_the_conv_history() {
    let Some((path, _d)) = conv_dump("conv-stream", 4, 1, false) else {
        return;
    };
    let toks = [7u16, 8, 9, 10, 11, 12, 13, 14];
    let mut dec = Decoder::load(&path).unwrap();
    let full = dec.step_all(&toks);

    let mut dec = Decoder::load(&path).unwrap();
    let _ = dec.step_all(&toks[..3]);
    let tail = dec.step_all(&toks[3..]);
    // step_all of the tail returns rows for positions 3..; compare them with
    // the corresponding rows of the single pass. The decoder's arithmetic is
    // not bit-identical across different call shapes (its parity gate compares
    // proposed bytes, not floats), so this is a tolerance, not equality.
    let delta = max_abs_diff(&full[3 * VOCAB..], &tail);
    assert!(delta < 1e-2, "streamed logits differ by {delta}");

    // A snapshot after a partial pass must restore the conv history too.
    let mut dec = Decoder::load(&path).unwrap();
    let _ = dec.step_all(&toks[..5]);
    let snap = dec.snapshot_full();
    let first = dec.step_all(&toks[5..]);
    dec.restore(snap);
    let second = dec.step_all(&toks[5..]);
    assert_eq!(first, second, "conv history is missing from the snapshot");
    let _ = std::fs::remove_file(&path);
}

/// Not a pass/fail budget: the actual conv cost and its share of a 64-byte
/// decode step are printed and recorded in the results file. Run with
/// `cargo test conv_stem_cost -- --nocapture`.
#[test]
fn conv_stem_cost() {
    let d = 128;
    let n = 64;
    let mut seed = 5u64;
    let x = rand_vec(n * d, &mut seed);
    for &(kernel, dilation, iters) in &[(3usize, 1usize, 4000usize), (5, 1, 4000), (3, 4, 2000)] {
        let st = stem(d, &[(kernel, dilation)], &mut seed);
        let mut buf = vec![0f32; st.history * d];
        let mut out = x.clone();
        // Warm up, then time the steady state.
        conv_stem_apply(&st, &mut buf, &x, &mut out, n, d);
        // The host may be shared: report the minimum batch, which is the
        // least-contended estimate, instead of a mean that includes
        // scheduler preemption.
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                out.copy_from_slice(&x);
                conv_stem_apply(&st, &mut buf, &x, &mut out, n, d);
            }
            best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
        }
        eprintln!(
            "CONV_COST d={d} n={n} kernel={kernel} dilation={dilation} \
             iters={iters} best_of=7 per_apply_us={:.3}",
            best * 1e6
        );
    }
}

/// End-to-end cost in the production step path: the same trunk with and
/// without a k=3 stem, interleaved rounds, minimum of each. Printed, not
/// asserted, and recorded in the results file. Run with
/// `cargo test --release conv_stem_inference_cost -- --nocapture`.
#[test]
fn conv_stem_inference_cost() {
    let Some((path, _d)) = conv_dump("conv-bench", 3, 1, false) else {
        return;
    };
    let mut with = Decoder::load(&path).unwrap();
    let mut without = Decoder::load(shipped_dump().unwrap()).unwrap();
    let toks: Vec<u16> = (0..64).map(|i| (32 + (i * 37) % 200) as u16).collect();
    // Warm both paths.
    let _ = with.step_all(&toks);
    let _ = without.step_all(&toks);

    let mut best_with = f64::INFINITY;
    let mut best_without = f64::INFINITY;
    let mut best_dec_with = f64::INFINITY;
    let mut best_dec_without = f64::INFINITY;
    for _ in 0..9 {
        with.reset();
        without.reset();
        let t0 = std::time::Instant::now();
        let _ = with.step_all(&toks);
        best_with = best_with.min(t0.elapsed().as_secs_f64());
        let t0 = std::time::Instant::now();
        let _ = without.step_all(&toks);
        best_without = best_without.min(t0.elapsed().as_secs_f64());

        with.reset();
        without.reset();
        let t0 = std::time::Instant::now();
        for &t in &toks[..32] {
            let _ = with.step(&[t]);
        }
        best_dec_with = best_dec_with.min(t0.elapsed().as_secs_f64());
        let t0 = std::time::Instant::now();
        for &t in &toks[..32] {
            let _ = without.step(&[t]);
        }
        best_dec_without = best_dec_without.min(t0.elapsed().as_secs_f64());
    }
    eprintln!(
        "CONV_E2E prefill64_ms with={:.3} without={:.3} overhead_pct={:.2}",
        best_with * 1e3,
        best_without * 1e3,
        100.0 * (best_with / best_without - 1.0)
    );
    eprintln!(
        "CONV_E2E decode32_ms with={:.3} without={:.3} overhead_pct={:.2}",
        best_dec_with * 1e3,
        best_dec_without * 1e3,
        100.0 * (best_dec_with / best_dec_without - 1.0)
    );
    let _ = std::fs::remove_file(&path);
}
