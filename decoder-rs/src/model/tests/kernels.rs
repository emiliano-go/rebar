use super::*;

#[cfg(target_arch = "x86_64")]
#[test]
fn exp256_matches_scalar() {
    use std::arch::x86_64::*;
    if !lanes() {
        return;
    }
    let mut worst = 0f32;
    let mut worst_x = 0f32;
    for xi in -870i32..=0 {
        let x = xi as f32 / 10.0;
        let got = unsafe { exp256_ps(_mm256_set1_ps(x)) };
        let mut buf = [0f32; 8];
        unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), got) };
        let want = x.exp();
        for &g in &buf {
            assert!(g.is_finite(), "exp({x}) = {g}");
            let rel = ((g - want) / want).abs();
            if rel > worst {
                worst = rel;
                worst_x = x;
            }
        }
    }
    assert!(worst < 1e-4, "worst rel err {worst} at x={worst_x}");
}

#[test]
fn gemm_rows_matches_reference() {
    fn fill(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                ((s >> 9) as f32) / 8388608.0 - 1.0
            })
            .collect()
    }
    for (nt, out_n, in_n) in [
        (64usize, 384usize, 128usize),
        (32, 1024, 128),
        (5, 37, 29),
        (16, 32, 32),
        (2, 3, 7),
    ] {
        let x = fill(nt * in_n, 7);
        let w = fill(out_n * in_n, 13);
        let mut got = vec![0f32; nt * out_n];
        gemm_rows(&x, nt, &w, out_n, in_n, &mut got, None);
        for t in 0..nt {
            for o in 0..out_n {
                let mut s = 0f32;
                for k in 0..in_n {
                    s += x[t * in_n + k] * w[o * in_n + k];
                }
                let g = got[t * out_n + o];
                assert!(
                    (s - g).abs() <= 1e-3 * (1.0 + s.abs()),
                    "shape {nt}x{out_n}x{in_n} at {t},{o}: ref {s} got {g}"
                );
            }
        }
    }
}

#[test]
fn pick_token_ties_mask_and_infinities() {
    // Ties keep the first maximum, like Python's argmax.
    let row = [1.0f32, 1.0, 0.5];
    assert_eq!(pick_token(&row, None).0, 0);
    // A mask restricts both the pick and the normalizer.
    let mask = [0u8, 1, 1];
    let (tok, lp) = pick_token(&row, Some(&mask));
    assert_eq!(tok, 1);
    let want = -(((1.0f64 - 1.0).exp() + (0.5f64 - 1.0).exp()).ln()) as f32;
    assert!((lp - want).abs() < 1e-6, "masked logprob {lp} != {want}");
    // No allowed token is reported, not panicked.
    assert_eq!(pick_token(&row, Some(&[0u8; 3])), (0, f32::NEG_INFINITY));
    // +inf must not become NaN.
    let inf = [0.0f32, f32::INFINITY, 1.0];
    let (tok, lp) = pick_token(&inf, None);
    assert_eq!(tok, 1);
    assert_eq!(lp, 0.0);
    let (tok, lp) = pick_token(&[f32::INFINITY, f32::INFINITY], None);
    assert_eq!(tok, 0);
    assert!(!lp.is_nan());
    let (_, lp) = pick_token(&[f32::NEG_INFINITY; 3], None);
    assert_eq!(lp, f32::NEG_INFINITY);
}

/// A snapshot's bytes are a function of the state, and decoding them gives
/// back a state that replays the same logits. This is the contract the
/// prefix cache's page hashes rest on: if two equal states could encode
/// differently, a content address would not mean anything.
#[test]
fn snapshot_encoding_is_deterministic_and_round_trips() {
    let Some(path) = shipped_dump() else { return };
    let mut dec = Decoder::load(path).unwrap();
    let toks: Vec<u16> = (0..300).map(|i| (i * 7 % 256) as u16).collect();
    for chunk in toks.chunks(64) {
        dec.step_all(chunk);
    }
    let snap = dec.snapshot_full();
    let a = snap.encode();
    let b = snap.encode();
    assert_eq!(a, b, "the same state encoded differently twice");
    assert_eq!(snap.position(), dec.position());

    let back = SpecSnapshot::decode(&a).expect("own encoding did not decode");
    assert_eq!(back.position(), snap.position());
    assert_eq!(back.encode(), a, "decode then encode changed the bytes");
    let want = dec.step_all(&[65, 66, 67]);
    dec.restore(back);
    let got = dec.step_all(&[65, 66, 67]);
    assert_eq!(got, want, "the decoded snapshot did not replay");

    // A truncation and a flipped header are refused, not panicked on.
    assert!(SpecSnapshot::decode(&a[..a.len() - 1]).is_none());
    let mut bad = a.clone();
    bad[0] ^= 0xff;
    assert!(SpecSnapshot::decode(&bad).is_none());
}

/// The row-packed block sweep must reproduce the 4x16 kernel bit for bit,
/// for every shape class the decoder runs: token counts that are exact
/// blocks, leave a 1..7 tail (the scalar tail's rounding), or are shorter
/// than one 16-wide tile; output counts that leave a 1..3 row tail; odd
/// inner widths; and output ranges that start and end mid-matrix, as a pool
/// worker's slice does. Bit equality, not a tolerance: the flag may change
/// the schedule, never a logit.
#[cfg(target_arch = "x86_64")]
#[test]
fn block8_sweep_matches_the_row_kernel_bit_for_bit() {
    if !lanes() {
        return;
    }
    let shapes = [
        (8usize, 5usize, 7usize),
        (9, 4, 9),
        (15, 33, 31),
        (16, 32, 32),
        (17, 37, 29),
        (23, 7, 13),
        (31, 64, 64),
        (32, 6, 128),
        (64, 128, 96),
        (63, 40, 24),
        (64, 512, 128),
    ];
    for (nt, out_n, in_n) in shapes {
        let x = fill(nt * in_n, 0x5eed ^ (nt * 131 + out_n * 7 + in_n) as u32, 1.0);
        let w = fill(out_n * in_n, 0xfeed ^ (nt * 17 + out_n * 31 + in_n) as u32, 1.0);
        let mut xt = vec![0f32; in_n * nt];
        for t in 0..nt {
            for k in 0..in_n {
                xt[k * nt + t] = x[t * in_n + k];
            }
        }
        let base = out_n / 4;
        let hi = if base + 3 < out_n { base + 3 } else { out_n };
        for (lo, hi) in [(0, out_n), (base, hi), (out_n.saturating_sub(1), out_n)] {
            if lo >= hi {
                continue;
            }
            let mut want = vec![f32::NAN; nt * out_n];
            let mut got = vec![f32::NAN; nt * out_n];
            unsafe {
                matmat_range_avx2(&xt, nt, &w, out_n, in_n, want.as_mut_ptr(), lo, hi);
                let used = matmat_block8(&xt, nt, &w, out_n, in_n, got.as_mut_ptr(), lo, hi);
                assert_eq!(used, nt >= 4, "shape {nt}x{out_n}x{in_n}: block8 declined");
            }
            for t in 0..nt {
                for o in lo..hi {
                    let i = t * out_n + o;
                    assert_eq!(
                        want[i].to_bits(),
                        got[i].to_bits(),
                        "shape {nt}x{out_n}x{in_n} rows [{lo},{hi}) at t={t} o={o}: {} != {}",
                        want[i],
                        got[i]
                    );
                }
            }
        }
    }
}



