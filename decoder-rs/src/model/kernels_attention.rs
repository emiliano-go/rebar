//! Extracted from model.rs: kernel implementation.
use super::*;

pub(crate) fn rope_with(x: &mut [f32], sin: &[f32], cos: &[f32], hd: usize) {
    let half = hd / 2;
    let mut x1 = [0f32; 64];
    let mut x2 = [0f32; 64];
    x1[..half].copy_from_slice(&x[..half]);
    x2[..half].copy_from_slice(&x[half..hd]);
    for i in 0..half {
        let (s, c) = (sin[i], cos[i]);
        x[i] = x1[i] * c - x2[i] * s;
        x[half + i] = x2[i] * c + x1[i] * s;
    }
}

/// Attention for one head with hd == 32 and the vectorized exp path. The
/// generic path calls `dot` and `axpy` once per key and horizontal-sums a
/// separate vector each time; that per-key call and reduction was a third of
/// the attention cost. Here `q` and the accumulator stay in registers for
/// the whole head and the block loop is inline, so a 32-wide key costs one
/// multiply-add and one horizontal sum.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn block_dot32(
    q0: std::arch::x86_64::__m256,
    q1: std::arch::x86_64::__m256,
    q2: std::arch::x86_64::__m256,
    q3: std::arch::x86_64::__m256,
    kp: *const f32,
    kstride: usize,
    n: usize,
    scale: f32,
    scores: &mut [f32; 64],
) {
    use std::arch::x86_64::*;
    for j in 0..n {
        let p = kp.add(j * kstride);
        let k0 = _mm256_loadu_ps(p);
        let k1 = _mm256_loadu_ps(p.add(8));
        let k2 = _mm256_loadu_ps(p.add(16));
        let k3 = _mm256_loadu_ps(p.add(24));
        let s01 = _mm256_fmadd_ps(q0, k0, _mm256_mul_ps(q1, k1));
        let s23 = _mm256_fmadd_ps(q2, k2, _mm256_mul_ps(q3, k3));
        scores[j] = hsum256(_mm256_add_ps(s01, s23)) * scale;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn block_upd32(
    scores: &mut [f32; 64],
    n: usize,
    vp: *const f32,
    vstride: usize,
    acc: &mut [std::arch::x86_64::__m256; 4],
    m: &mut f32,
    l: &mut f32,
) {
    use std::arch::x86_64::*;
    let mut bmax = f32::NEG_INFINITY;
    for j in 0..n {
        if scores[j] > bmax {
            bmax = scores[j];
        }
    }
    if bmax == f32::NEG_INFINITY {
        return;
    }
    let new_m = (*m).max(bmax);
    let corr = (*m - new_m).exp();
    softmax_exp_avx2(&mut scores[..n], new_m);
    let cv = _mm256_set1_ps(corr);
    for a in acc.iter_mut() {
        *a = _mm256_mul_ps(*a, cv);
    }
    let mut bsum = 0f32;
    for j in 0..n {
        let e = scores[j];
        bsum += e;
        let ev = _mm256_set1_ps(e);
        let p = vp.add(j * vstride);
        acc[0] = _mm256_fmadd_ps(ev, _mm256_loadu_ps(p), acc[0]);
        acc[1] = _mm256_fmadd_ps(ev, _mm256_loadu_ps(p.add(8)), acc[1]);
        acc[2] = _mm256_fmadd_ps(ev, _mm256_loadu_ps(p.add(16)), acc[2]);
        acc[3] = _mm256_fmadd_ps(ev, _mm256_loadu_ps(p.add(24)), acc[3]);
    }
    *l = *l * corr + bsum;
    *m = new_m;
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn attend_hd32(
    q: &[f32],
    sink_k: &[f32],
    sink_v: &[f32],
    sinks: usize,
    bank_k: &[f32],
    bank_v: &[f32],
    cut: usize,
    nbank: usize,
    ring0: usize,
    cap: usize,
    kk: &[f32],
    vv: &[f32],
    h: usize,
    hh: usize,
    qi: usize,
    scale: f32,
    out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let qp = q.as_ptr();
    let q0 = _mm256_loadu_ps(qp);
    let q1 = _mm256_loadu_ps(qp.add(8));
    let q2 = _mm256_loadu_ps(qp.add(16));
    let q3 = _mm256_loadu_ps(qp.add(24));
    let mut acc = [
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    ];
    let mut m = f32::NEG_INFINITY;
    let mut l = 0f32;
    let mut scores = [0f32; 64];

    if sinks > 0 {
        block_dot32(
            q0,
            q1,
            q2,
            q3,
            sink_k.as_ptr(),
            32,
            sinks,
            scale,
            &mut scores,
        );
        block_upd32(
            &mut scores,
            sinks,
            sink_v.as_ptr(),
            32,
            &mut acc,
            &mut m,
            &mut l,
        );
    }
    let mut slot = cut;
    while slot < nbank {
        let phys = (ring0 + slot) % cap;
        let take = (nbank - slot).min(64).min(cap - phys);
        block_dot32(
            q0,
            q1,
            q2,
            q3,
            bank_k.as_ptr().add(phys * 32),
            32,
            take,
            scale,
            &mut scores,
        );
        block_upd32(
            &mut scores,
            take,
            bank_v.as_ptr().add(phys * 32),
            32,
            &mut acc,
            &mut m,
            &mut l,
        );
        slot += take;
    }
    let mut j0 = 0usize;
    while j0 <= qi {
        let end = (j0 + 64).min(qi + 1);
        let n = end - j0;
        let kbase = (j0 * h + hh) * 32;
        block_dot32(
            q0,
            q1,
            q2,
            q3,
            kk.as_ptr().add(kbase),
            h * 32,
            n,
            scale,
            &mut scores,
        );
        let vbase = (j0 * h + hh) * 32;
        block_upd32(
            &mut scores,
            n,
            vv.as_ptr().add(vbase),
            h * 32,
            &mut acc,
            &mut m,
            &mut l,
        );
        j0 = end;
    }
    let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
    let iv = _mm256_set1_ps(inv);
    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op, _mm256_mul_ps(acc[0], iv));
    _mm256_storeu_ps(op.add(8), _mm256_mul_ps(acc[1], iv));
    _mm256_storeu_ps(op.add(16), _mm256_mul_ps(acc[2], iv));
    _mm256_storeu_ps(op.add(24), _mm256_mul_ps(acc[3], iv));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_one(
    q_row: &[f32],
    kk: &[f32],
    vv: &[f32],
    sink_k: &[f32],
    sink_v: &[f32],
    bank_k: &[f32],
    bank_v: &[f32],
    cut: usize,
    nbank: usize,
    ring0: usize,
    cap: usize,
    sinks: usize,
    hd: usize,
    h: usize,
    hh: usize,
    qi: usize,
    scale: f32,
    use_exp: bool,
    acc: &mut [f32],
    out: &mut [f32],
) {
    // Online softmax over KV blocks (sinks, carried bank in 64-key
    // blocks, causal tile): scores are never materialized beyond one
    // block, and exp runs vectorized per block. Mathematically the
    // same softmax as the materialized form.
    debug_assert!(cut <= nbank, "the mask starts past the carried keys");
    debug_assert!(nbank <= cap, "more carried keys than the ring holds");
    debug_assert!(ring0 < cap, "the ring pointer left the ring");
    #[cfg(target_arch = "x86_64")]
    if hd == 32 && lanes() && use_exp && sinks <= 64 {
        // SAFETY: lanes() asked the processor for avx2/fma, and hd == 32 is
        // the shape attend_hd32 loads unconditionally.
        unsafe {
            attend_hd32(
                q_row, sink_k, sink_v, sinks, bank_k, bank_v, cut, nbank, ring0, cap, kk, vv, h,
                hh, qi, scale, out,
            );
        }
        return;
    }
    let mut m = f32::NEG_INFINITY;
    let mut l = 0f32;
    acc.iter_mut().for_each(|v| *v = 0.0);
    let upd =
        |scores: &[f32], vs: &[f32], vstride: usize, m: &mut f32, l: &mut f32, acc: &mut [f32]| {
            if scores.is_empty() {
                return;
            }
            let bmax = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            if bmax == f32::NEG_INFINITY {
                return;
            }
            let new_m = (*m).max(bmax);
            let corr = (*m - new_m).exp();
            #[cfg(target_arch = "x86_64")]
            if lanes() && use_exp {
                let mut tmp = [0f32; 64];
                tmp[..scores.len()].copy_from_slice(scores);
                unsafe { softmax_exp_avx2(&mut tmp[..scores.len()], new_m) };
                let mut bsum = 0f32;
                acc.iter_mut().for_each(|v| *v *= corr);
                for (j, &e) in tmp[..scores.len()].iter().enumerate() {
                    bsum += e;
                    axpy(e, &vs[j * vstride..j * vstride + hd], acc);
                }
                *l = *l * corr + bsum;
                *m = new_m;
                return;
            }
            #[allow(unreachable_code)]
            {
                let mut bsum = 0f32;
                let mut exps = [0f32; 64];
                for (j, &s) in scores.iter().enumerate() {
                    exps[j] = (s - new_m).exp();
                    bsum += exps[j];
                }
                acc.iter_mut().for_each(|v| *v *= corr);
                for (j, &e) in exps[..scores.len()].iter().enumerate() {
                    axpy(e, &vs[j * vstride..j * vstride + hd], acc);
                }
                *l = *l * corr + bsum;
                *m = new_m;
            }
        };
    let mut buf = [0f32; 64];
    for s in 0..sinks {
        buf[s] = dot(q_row, &sink_k[s * hd..s * hd + hd], hd) * scale;
    }
    upd(&buf[..sinks], sink_v, hd, &mut m, &mut l, acc);
    let mut slot = cut;
    while slot < nbank {
        let phys = (ring0 + slot) % cap;
        let take = (nbank - slot).min(64).min(cap - phys);
        for (j, sl) in (slot..slot + take).enumerate() {
            let pp = phys + j;
            debug_assert_eq!(pp, (ring0 + sl) % cap);
            buf[j] = dot(q_row, &bank_k[pp * hd..pp * hd + hd], hd) * scale;
        }
        upd(&buf[..take], &bank_v[phys * hd..], hd, &mut m, &mut l, acc);
        slot += take;
    }
    let mut j0 = 0usize;
    while j0 <= qi {
        let end = (j0 + 64).min(qi + 1);
        for (t, j) in (j0..end).enumerate() {
            let base = (j * h + hh) * hd;
            buf[t] = dot(q_row, &kk[base..base + hd], hd) * scale;
        }
        upd(
            &buf[..end - j0],
            &vv[(j0 * h + hh) * hd..],
            h * hd,
            &mut m,
            &mut l,
            acc,
        );
        j0 = end;
    }
    if l > 0.0 {
        let inv = 1.0 / l;
        acc.iter_mut().for_each(|v| *v *= inv);
    }
    out.copy_from_slice(acc);
}
