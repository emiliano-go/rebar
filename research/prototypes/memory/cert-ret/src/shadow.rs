//! Shadow keys: a low-bit copy of a memory item's key plus its stored error norm.
//!
//! The contract is the one used by certified sparse attention (Penumbra,
//! arXiv:2612.23910) but applied to an external store: for every item `i` and
//! query `q`,
//!
//! ```text
//! |<q, k_i> - <q, khat_i>| <= ||q|| * ||k_i - khat_i|| =: eps_i(q)
//! ```
//!
//! `err2` stores `||k_i - khat_i||^2`, so the bound is computed at query time
//! with one integer square root and never needs the full-precision key.

/// A quantized key and the squared L2 norm of its quantization error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowKey {
    pub key: Vec<i8>,
    pub err2: u64,
}

/// Quantize an i8 key to `bits` signed levels. `bits = 8` is exact.
pub fn quantize(key: &[i8], bits: u32) -> ShadowKey {
    assert!((1..=8).contains(&bits));
    let step: i64 = 1i64 << (8 - bits); // bits=8 -> 1, bits=4 -> 16
    let mut q = Vec::with_capacity(key.len());
    let mut err2 = 0u64;
    for &k in key {
        let k = k as i64;
        let rounded = ((k + step / 2) / step) * step;
        let rounded = rounded.clamp(-127, 127) as i8;
        let d = k - rounded as i64;
        err2 += (d * d) as u64;
        q.push(rounded);
    }
    ShadowKey { key: q, err2 }
}

/// Integer dot product, widened to i64.
pub fn dot(a: &[i8], b: &[i8]) -> i64 {
    debug_assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as i64) * (y as i64))
        .sum()
}

/// Squared L2 norm of an i8 vector.
pub fn norm2(a: &[i8]) -> u64 {
    a.iter().map(|&x| (x as i64 * x as i64) as u64).sum()
}

/// Integer square root (floor), exact for all u64.
pub fn isqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u64;
    // Correct the floating-point guess with exact integer steps.
    while x.checked_mul(x).map_or(true, |sq| sq > n) {
        x -= 1;
    }
    while (x + 1).checked_mul(x + 1).map_or(false, |sq| sq <= n) {
        x += 1;
    }
    x
}

/// `eps_i(q) = ||q|| * ||k_i - khat_i||`, rounded up by taking the floor of the
/// product's square root plus one when it is not exact.
pub fn error_bound(q: &[i8], shadow: &ShadowKey) -> u64 {
    let prod = norm2(q).saturating_mul(shadow.err2);
    let r = isqrt(prod);
    if r * r == prod {
        r
    } else {
        r + 1
    }
}

/// Score of a query against a full key.
pub fn exact_score(q: &[i8], key: &[i8]) -> i64 {
    dot(q, key)
}

/// Score of a query against a shadow key.
pub fn shadow_score(q: &[i8], shadow: &ShadowKey) -> i64 {
    dot(q, &shadow.key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(seed: &mut u64, d: usize) -> Vec<i8> {
        (0..d)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((*seed >> 33) % 255) as i8 - 127
            })
            .collect()
    }

    #[test]
    fn error_bound_holds_for_every_item() {
        let mut seed = 7u64;
        for bits in [2u32, 4, 6, 8] {
            for _ in 0..50 {
                let q = lcg_vec(&mut seed, 64);
                let k = lcg_vec(&mut seed, 64);
                let sh = quantize(&k, bits);
                let true_s = exact_score(&q, &k);
                let sh_s = shadow_score(&q, &sh);
                let eps = error_bound(&q, &sh) as i64;
                assert!((true_s - sh_s).abs() <= eps, "bits={bits} diff={} eps={}", (true_s - sh_s).abs(), eps);
            }
        }
    }

    #[test]
    fn more_bits_never_increase_error() {
        let mut seed = 11u64;
        for _ in 0..50 {
            let k = lcg_vec(&mut seed, 64);
            let e4 = quantize(&k, 4).err2;
            let e6 = quantize(&k, 6).err2;
            let e8 = quantize(&k, 8).err2;
            assert!(e8 <= e6 && e6 <= e4);
            assert_eq!(e8, 0);
        }
    }

    #[test]
    fn isqrt_is_exact() {
        for n in [0u64, 1, 2, 3, 4, 15, 16, 17, 1_000_000, u64::MAX / 4] {
            let r = isqrt(n);
            assert!(r * r <= n);
            assert!((r + 1).checked_mul(r + 1).map_or(true, |s| s > n));
        }
    }
}
