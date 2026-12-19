//! Extracted from model.rs: kernel implementation.

/// The learned half of the carry compression: `take` summaries from a
/// Conv1d over `body` (one head's keys, `len` positions of width `hd`).
///
/// The reference is `SummaryConv.forward` on a `(B, H, T, hd)` carry, and
/// both of its reshapes are flat reinterpretations rather than per-head
/// transposes. Reproducing the arithmetic exactly is what a parity gate
/// compares, so this does:
///
/// 1. `t[:, :, :n*rate].reshape(B*H, hd, n*rate)` reads channel `c` at
///    `body[c * n*rate + l]` of the first `n*rate` positions.
/// 2. PyTorch's Conv1d is cross-correlation with kernel == stride == `rate`:
///    `Y[o, t] = bias[o] + sum_c sum_k weight[o, c, k] * X[c, t*rate + k]`.
/// 3. `y.reshape(B, H, n, hd)` regroups `Y`'s `(hd, n)` flat layout into
///    `(n, hd)`, so the returned summary at `(p, o)` is
///    `Y[(p*hd + o) / n, (p*hd + o) % n]`.
pub(crate) fn conv_summaries(
    body: &[f32],
    hd: usize,
    len: usize,
    rate: usize,
    weight: &[f32],
    bias: &[f32],
    take: usize,
    out: &mut [f32],
) {
    let n_out = len / rate;
    debug_assert!(take <= n_out && out.len() >= take * hd);
    // The join keeps the LAST summaries.
    for t in 0..take {
        let p = n_out - take + t;
        for o in 0..hd {
            // The summary's flat index is p * hd + o, while the conv output Y
            // is stored channel-major, Y[o, p] at o * n_out + p. Invert the
            // reshape's transpose: p = flat / hd, o = flat % hd.
            let flat = p * hd + o;
            let oo = flat % hd;
            let tt = flat / hd;
            let mut acc = bias[oo] as f64;
            for c in 0..hd {
                for k in 0..rate {
                    // body is position-major: (position, channel).
                    acc += (weight[(oo * hd + c) * rate + k] as f64)
                        * (body[(tt * rate + k) * hd + c] as f64);
                }
            }
            out[t * hd + o] = acc as f32;
        }
    }
}

/// The fixed half of the carry compression, `model/carry.py` `_pool_groups`:
/// mean-pool `body` in groups of `rate`, the last group averaged over the
/// positions it actually has (a zero-padded group would claim bytes that
/// were not there). Keeps the last `take` group means.
pub(crate) fn pool_summaries(
    body: &[f32],
    hd: usize,
    len: usize,
    rate: usize,
    take: usize,
    out: &mut [f32],
) {
    let groups = len.div_ceil(rate);
    debug_assert!(take <= groups && out.len() >= take * hd);
    for t in 0..take {
        let g = groups - take + t;
        let start = g * rate;
        let cnt = (len - start).min(rate);
        for o in 0..hd {
            let mut acc = 0f64;
            for q in 0..cnt {
                acc += body[(start + q) * hd + o] as f64;
            }
            out[t * hd + o] = (acc / cnt as f64) as f32;
        }
    }
}

/// L2-normalise a row in place, with PyTorch `F.normalize`'s epsilon.
pub(crate) fn normalize_row(v: &mut [f32]) {
    let mut ss = 0f64;
    for &x in v.iter() {
        ss += (x as f64) * (x as f64);
    }
    let norm = (ss.sqrt() as f32).max(1e-12);
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    (x as f64 / (1.0 + (-(x as f64)).exp())) as f32
}
