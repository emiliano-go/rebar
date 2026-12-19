//! Cross-attention from decoder hidden states to organ memory tokens.
//!
//! This is the Rust port of the `CrossFusion` injector the fusion research
//! trained (`training/fusion/adapter.py`), whose dependency-free reference
//! port is `training/fusion/rust_parity/src/main.rs`:
//!
//! ```text
//! y = x + tanh(gate) * o( heads( softmax(q k^T / sqrt(hd)) v ) )
//! q = x Wq,  k = mem Wk,  v = mem Wv
//! ```
//!
//! `x` is the block's hidden state for the call's positions, `mem` is one row
//! per organ memory token and `mask` decides which memory rows a position may
//! read. Every op is dense matmul, softmax and an elementwise gate - the same
//! ops the decoder already runs - so the injector adds no new arithmetic
//! dependency.
//!
//! The injector is optional configuration, like the think recipe: it is not
//! part of a snapshot and a handle without it is exactly the baseline path.
//! [`CrossFusion::identity`] is true when the gate is all zero (the trained
//! initialisation: `gate = 0`, `o.weight = 0`), and `apply` then returns
//! without touching a single float, so enabling the feature alone cannot
//! change a byte.

/// One cross-fusion injector, attached after a block's forward pass.
#[derive(Clone, Debug)]
pub struct CrossFusion {
    layer: usize,
    heads: usize,
    hd: usize,
    d: usize,
    wq: Vec<f32>,
    wo: Vec<f32>,
    /// `tanh(gate)` computed once: the applied gate.
    gated: Vec<f32>,
    mem: Vec<f32>,
    mask: Vec<u8>,
    m: usize,
    /// `mem Wk^T` and `mem Wv^T`, computed once per set: the memory side of
    /// the attention does not depend on the decoder position.
    k: Vec<f32>,
    v: Vec<f32>,
}

/// `y[n, out] = sum_i w[out, i] * x[n, i]`, the same row-major weight
/// convention the parity reference uses.
fn linear(x: &[f32], w: &[f32], n: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * out_dim];
    for row in 0..n {
        for o in 0..out_dim {
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc += w[o * in_dim + i] * x[row * in_dim + i];
            }
            y[row * out_dim + o] = acc;
        }
    }
    y
}

/// FNV-1a over a canonical byte encoding: a stable identity for a cache tag,
/// independent of the Rust version's hash implementation.
fn digest_bytes(seed: u64, bytes: &[u8]) -> u64 {
    let mut h = seed;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl CrossFusion {
    /// A validated injector for `layer`, or None when a shape disagrees.
    ///
    /// `weights` is `[Wq; Wk; Wv; Wo; gate]`, each projection `d * d` and the
    /// gate `d`, row-major - the layout the parity dump writes. `mem` is
    /// `m * d` and `mask` is `m` bytes (non-zero = visible); a null/empty mask
    /// is every row visible. `m == 0` is refused here: the ABI treats it as a
    /// clear instead.
    pub fn new(
        layer: usize,
        heads: usize,
        d: usize,
        layers: usize,
        weights: &[f32],
        mem: &[f32],
        mask: Option<&[u8]>,
        m: usize,
    ) -> Option<Self> {
        if d == 0 || heads == 0 || d % heads != 0 || layer >= layers || m == 0 {
            return None;
        }
        if weights.len() != 4 * d * d + d || mem.len() != m * d {
            return None;
        }
        if weights.iter().chain(mem).any(|v| !v.is_finite()) {
            return None;
        }
        let mask = match mask {
            Some(bytes) if bytes.len() == m => bytes.to_vec(),
            Some(_) => return None,
            None => vec![1u8; m],
        };
        let (wq, rest) = weights.split_at(d * d);
        let (wk, rest) = rest.split_at(d * d);
        let (wv, rest) = rest.split_at(d * d);
        let (wo, gate) = rest.split_at(d * d);
        let gated: Vec<f32> = gate.iter().map(|g| g.tanh()).collect();
        let k = linear(mem, wk, m, d, d);
        let v = linear(mem, wv, m, d, d);
        Some(CrossFusion {
            layer,
            heads,
            hd: d / heads,
            d,
            wq: wq.to_vec(),
            wo: wo.to_vec(),
            gated,
            mem: mem.to_vec(),
            mask,
            m,
            k,
            v,
        })
    }

    /// The block index this injector follows.
    pub fn layer(&self) -> usize {
        self.layer
    }

    /// How many memory rows it reads.
    pub fn rows(&self) -> usize {
        self.m
    }

    /// Whether `apply` would leave every float untouched.
    ///
    /// A zero gate is the trained start (`gate = 0`, `o.weight = 0`) and the
    /// exact baseline: the check is on the applied `tanh(gate)` values, and
    /// the early return means no `x + 0 * y` rounding can reach the residual.
    pub fn identity(&self) -> bool {
        self.m == 0
            || self.mask.iter().all(|m| *m == 0)
            || self.gated.iter().all(|g| *g == 0.0)
    }

    /// A stable identity of everything `apply` depends on, for cache tags.
    ///
    /// Two injectors with the same digest compute the same hidden states from
    /// the same inputs; a prefix snapshot taken under one must not be served
    /// to the other. Returns 0 for the identity injector so a cache tag can
    /// leave the baseline untouched.
    pub fn digest(&self) -> u64 {
        if self.identity() {
            return 0;
        }
        let mut h = digest_bytes(0xcbf29ce484222325, b"rebar-cross-fusion-v1\0");
        for v in [self.layer, self.heads, self.hd, self.d, self.m] {
            h = digest_bytes(h, &(v as u64).to_le_bytes());
        }
        for chunk in [&self.wq, &self.k, &self.v, &self.wo, &self.gated,
                      &self.mem]
        {
            for v in chunk {
                h = digest_bytes(h, &v.to_bits().to_le_bytes());
            }
        }
        h = digest_bytes(h, &self.mask);
        h
    }

    /// Add the gated cross-attention output to `x`, the call's `n` hidden
    /// rows of width `d`.
    ///
    /// The arithmetic order follows the parity reference: projection rows in
    /// output order, scores over memory rows in order, max-subtracted
    /// softmax, then the value accumulation per head coordinate. Only the
    /// positions in this call are touched, so a call that visits a suffix
    /// behaves exactly like the same suffix inside a longer call.
    pub fn apply(&self, x: &mut [f32], n: usize) {
        if self.identity() {
            return;
        }
        let d = self.d;
        assert_eq!(x.len(), n * d, "cross fusion got a partial residual");
        let q = linear(x, &self.wq, n, d, d);
        let mut attn = vec![0.0f32; n * d];
        let mut scores = vec![0.0f32; self.m];
        let hd = self.hd;
        let scale = 1.0 / (hd as f32).sqrt();
        for ti in 0..n {
            for hi in 0..self.heads {
                let base = hi * hd;
                for mi in 0..self.m {
                    if self.mask[mi] == 0 {
                        scores[mi] = f32::NEG_INFINITY;
                        continue;
                    }
                    let mut acc = 0.0f32;
                    for j in 0..hd {
                        acc += q[ti * d + base + j] * self.k[mi * d + base + j];
                    }
                    scores[mi] = acc * scale;
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                if mx == f32::NEG_INFINITY {
                    // Every memory row masked: no attention output at all,
                    // rather than a 0/0 softmax.
                    continue;
                }
                let mut sum = 0.0f32;
                for sc in scores.iter_mut() {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                for sc in scores.iter_mut() {
                    *sc /= sum;
                }
                for j in 0..hd {
                    let mut acc = 0.0f32;
                    for mi in 0..self.m {
                        acc += scores[mi] * self.v[mi * d + base + j];
                    }
                    attn[ti * d + base + j] = acc;
                }
            }
        }
        let proj = linear(&attn, &self.wo, n, d, d);
        for ti in 0..n {
            for j in 0..d {
                x[ti * d + j] += self.gated[j] * proj[ti * d + j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random floats, so a failure is reproducible.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((self.0 >> 33) as f32 / (u32::MAX >> 1) as f32) - 1.0
        }

        fn vec(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.next()).collect()
        }
    }

    /// The parity reference's math, written out independently: one head at a
    /// time, dense projections, masked softmax, gated residual.
    fn reference(
        x: &[f32],
        mem: &[f32],
        wq: &[f32],
        wk: &[f32],
        wv: &[f32],
        wo: &[f32],
        gate: &[f32],
        mask: &[u8],
        t: usize,
        m: usize,
        d: usize,
        h: usize,
    ) -> Vec<f32> {
        let hd = d / h;
        let scale = 1.0 / (hd as f32).sqrt();
        let q = linear(x, wq, t, d, d);
        let k = linear(mem, wk, m, d, d);
        let v = linear(mem, wv, m, d, d);
        let mut attn = vec![0.0f32; t * d];
        for ti in 0..t {
            for hi in 0..h {
                let base = hi * hd;
                let mut scores = vec![0.0f32; m];
                for mi in 0..m {
                    if mask[mi] == 0 {
                        scores[mi] = f32::NEG_INFINITY;
                        continue;
                    }
                    let mut acc = 0.0f32;
                    for j in 0..hd {
                        acc += q[ti * d + base + j] * k[mi * d + base + j];
                    }
                    scores[mi] = acc * scale;
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                if mx == f32::NEG_INFINITY {
                    // Every memory row masked: no attention output at all,
                    // rather than a 0/0 softmax.
                    continue;
                }
                let mut sum = 0.0f32;
                for sc in scores.iter_mut() {
                    *sc = (*sc - mx).exp();
                    sum += *sc;
                }
                for sc in scores.iter_mut() {
                    *sc /= sum;
                }
                for j in 0..hd {
                    let mut acc = 0.0f32;
                    for mi in 0..m {
                        acc += scores[mi] * v[mi * d + base + j];
                    }
                    attn[ti * d + base + j] = acc;
                }
            }
        }
        let proj = linear(&attn, wo, t, d, d);
        let mut y = vec![0.0f32; t * d];
        for ti in 0..t {
            for j in 0..d {
                y[ti * d + j] = x[ti * d + j] + gate[j].tanh() * proj[ti * d + j];
            }
        }
        y
    }

    fn fixture(seed: u64, t: usize, m: usize, d: usize, h: usize)
        -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>)
    {
        let mut rng = Lcg(seed);
        let x = rng.vec(t * d);
        let weights = rng.vec(4 * d * d + d);
        let mem = rng.vec(m * d);
        let mask = (0..m).map(|i| u8::from(i % 3 != 0)).collect();
        let _ = h;
        (x, weights, mem, mask)
    }

    #[test]
    fn matches_the_reference_math() {
        for (t, m, d, h) in [(4usize, 5usize, 8usize, 2usize), (1, 3, 16, 4),
                            (7, 2, 12, 3)]
        {
            let (x, weights, mem, mask) = fixture(7 + t as u64, t, m, d, h);
            let cf = CrossFusion::new(0, h, d, 4, &weights, &mem, Some(&mask), m)
                .unwrap();
            let (wq, rest) = weights.split_at(d * d);
            let (wk, rest) = rest.split_at(d * d);
            let (wv, rest) = rest.split_at(d * d);
            let (wo, gate) = rest.split_at(d * d);
            let want = reference(&x, &mem, wq, wk, wv, wo, gate, &mask, t, m,
                                 d, h);
            let mut got = x.clone();
            cf.apply(&mut got, t);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!((g - w).abs() <= 1e-5,
                        "t={t} m={m} d={d} h={h} at {i}: {g} != {w}");
            }
        }
    }

    #[test]
    fn a_zero_gate_is_the_exact_identity() {
        let (x, mut weights, mem, _mask) = fixture(11, 3, 4, 8, 2);
        let d = 8;
        let gate_at = 4 * d * d;
        for g in &mut weights[gate_at..] {
            *g = 0.0;
        }
        let cf = CrossFusion::new(0, 2, d, 4, &weights, &mem, None, 4).unwrap();
        assert!(cf.identity());
        let mut got = x.clone();
        cf.apply(&mut got, 3);
        assert_eq!(got, x, "a zero gate must not round the residual");
        assert_eq!(cf.digest(), 0);
    }

    #[test]
    fn masks_and_shapes_are_enforced() {
        let d = 8;
        let weights = vec![0.0f32; 4 * d * d + d];
        let mem = vec![0.0f32; 2 * d];
        assert!(CrossFusion::new(0, 2, d, 4, &weights, &mem, None, 2).is_some());
        assert!(CrossFusion::new(0, 0, d, 4, &weights, &mem, None, 2).is_none());
        assert!(CrossFusion::new(0, 3, d, 4, &weights, &mem, None, 2).is_none());
        assert!(CrossFusion::new(4, 2, d, 4, &weights, &mem, None, 2).is_none());
        assert!(CrossFusion::new(0, 2, d, 4, &weights, &mem, Some(&[1]), 2)
            .is_none());
        assert!(CrossFusion::new(0, 2, d, 4, &weights[..10], &mem, None, 2)
            .is_none());
        assert!(CrossFusion::new(0, 2, d, 4, &weights, &mem[..d], None, 2)
            .is_none());
        let nan = f32::NAN;
        let mut bad = weights.clone();
        bad[0] = nan;
        assert!(CrossFusion::new(0, 2, d, 4, &bad, &mem, None, 2).is_none());
    }

    #[test]
    fn a_masked_out_memory_row_is_never_read() {
        let (t, m, d, h) = (3usize, 4usize, 8usize, 2usize);
        let (x, weights, mem, _) = fixture(21, t, m, d, h);
        let all_hidden = vec![0u8; m];
        let cf = CrossFusion::new(0, h, d, 4, &weights, &mem,
                                  Some(&all_hidden), m).unwrap();
        assert!(cf.identity(), "no visible row is the identity");
        let mut got = x.clone();
        cf.apply(&mut got, t);
        assert_eq!(got, x, "a fully masked memory must not round the residual");
        let one = CrossFusion::new(0, h, d, 4, &weights, &mem[..d],
                                   Some(&[1u8]), 1).unwrap();
        assert_eq!(one.rows(), 1);
    }

    /// The reference port's own dump, when a caller points at one:
    /// `REBAR_CROSS_FUSION_DUMP` is the tensor dump `rust_parity` reads and
    /// `REBAR_CROSS_FUSION_EXPECT` its output. Skipped (not failed) without
    /// the artifacts, like the decoder's other dump-dependent tests.
    #[test]
    fn matches_the_parity_reference_dump() {
        let (Ok(dump), Ok(expect)) = (
            std::env::var("REBAR_CROSS_FUSION_DUMP"),
            std::env::var("REBAR_CROSS_FUSION_EXPECT"),
        ) else {
            return;
        };
        let dtext = std::fs::read_to_string(dump).expect("dump");
        let mut lines = dtext.lines();
        let head: Vec<usize> = lines
            .next()
            .expect("header")
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let (t, m, d, h) = (head[0], head[1], head[2], head[3]);
        let vals: Vec<f32> = lines
            .flat_map(|l| l.split_whitespace())
            .map(|v| v.parse().unwrap())
            .collect();
        let mut at = 0;
        let mut take = |n: usize| {
            let out = vals[at..at + n].to_vec();
            at += n;
            out
        };
        let x = take(t * d);
        let mem = take(m * d);
        let mut weights = take(4 * d * d + d);
        let _ = &mut weights;
        let mask: Vec<u8> = take(m).iter().map(|v| *v as u8).collect();
        let cf = CrossFusion::new(0, h, d, 1, &weights, &mem, Some(&mask), m)
            .expect("injector");
        let mut got = x.clone();
        cf.apply(&mut got, t);

        let etext = std::fs::read_to_string(expect).expect("expect");
        let mut elines = etext.lines();
        let ehead: Vec<usize> = elines
            .next()
            .expect("expect header")
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!((ehead[0], ehead[1]), (t, d), "shape mismatch");
        let want: Vec<f32> = elines
            .flat_map(|l| l.split_whitespace())
            .map(|v| v.parse().unwrap())
            .collect();
        assert_eq!(want.len(), t * d);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0f32, f32::max);
        assert!(worst <= 2e-6, "max abs diff {worst}");
    }

    #[test]
    fn the_digest_tracks_everything_apply_reads() {
        let (t, m, d, h) = (2usize, 3usize, 8usize, 2usize);
        let (_x, weights, mem, mask) = fixture(31, t, m, d, h);
        let base = CrossFusion::new(0, h, d, 4, &weights, &mem, Some(&mask), m)
            .unwrap();
        let digest = base.digest();
        assert_ne!(digest, 0);
        let same = CrossFusion::new(0, h, d, 4, &weights, &mem, Some(&mask), m)
            .unwrap();
        assert_eq!(digest, same.digest(), "digest must be deterministic");
        let mut other_mem = mem.clone();
        other_mem[0] += 0.5;
        let moved = CrossFusion::new(0, h, d, 4, &weights, &other_mem,
                                     Some(&mask), m).unwrap();
        assert_ne!(digest, moved.digest(), "memory must be in the digest");
        let mut other_mask = mask.clone();
        other_mask[0] ^= 1;
        let remasked = CrossFusion::new(0, h, d, 4, &weights, &mem,
                                        Some(&other_mask), m).unwrap();
        assert_ne!(digest, remasked.digest(), "mask must be in the digest");
        let relocated = CrossFusion::new(1, h, d, 4, &weights, &mem,
                                         Some(&mask), m).unwrap();
        assert_ne!(digest, relocated.digest(), "layer must be in the digest");
    }
}
