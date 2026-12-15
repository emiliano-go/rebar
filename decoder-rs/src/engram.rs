//! Hashed n-gram memory ("engram") in both the forms this checkout defines.
//!
//! [`Engram`] is the additive logit prior of `research/scripts/engram.py`:
//! orders 2, 3 and 4, `2^18` buckets of four learned values by default, and
//! one `(4 -> vocab)` projection per order. A position's prior is
//!
//! ```text
//! for order in (2, 3, 4):
//!     h = 0
//!     for j in 0..order:
//!         shift = id[t - j] if t - j >= 0 else 0
//!         h = (h * 1000003 + clamp(shift, 0, 259)) % BUCKETS
//!     val += table[h] @ proj^T (+ bias)
//! ```
//!
//! [`ResidualEngram`] is the other form, `model/engram.py`: the same hashed
//! tables, but their concatenation is projected back into the residual width
//! `d` and added to the input embeddings (gated by one scalar) instead of to
//! the logits. `model/v6.py` `_tile_embed` calls it as `apply(x, ids)`. Its
//! hash folds oldest to newest and adds a per-order salt, and because
//! `_tile_embed` passes one tile's ids the history is tile-local: a tile's
//! opening positions fold a zero prefix. The two variants are distinguished by
//! their state dict: the residual one has `engram.proj.weight`, the additive
//! one `engram.proj.<i>.weight`.
//!
//! The bucket count comes from the loaded table shape instead of a constant:
//! the hash is modular, so a dump with fewer buckets is still exactly the
//! reference's arithmetic with `BUCKETS` smaller, which keeps unit tests and
//! cross-language fixtures cheap. The vocabulary width is repeated here so
//! the module stands alone; `model.rs` asserts the two agree.

/// Output width of the decoder head, same as `model::VOCAB`.
pub const VOCAB: usize = 260;
/// The reference's `ORDERS`.
pub const ORDERS: [usize; 3] = [2, 3, 4];
/// The reference's `SLOTS`.
pub const SLOTS: usize = 4;
/// Fold multiplier of the residual hash (`model/engram.py` `MULT`).
pub const MULT: u64 = 1000003;
/// Per-order salt of the residual hash (`model/engram.py` `SALT`).
pub const SALT: u64 = 7919;

/// The residual engram of `model/engram.py`: one `(buckets, dim)` table per
/// order, one bias-free `(d, dim * orders)` projection and a scalar gate.
///
/// A position's contribution is `tanh(gate) * proj(concat_i table_i[h_i])`,
/// added to that position's input embedding.
#[derive(Clone)]
pub struct ResidualEngram {
    pub buckets: usize,
    pub dim: usize,
    /// The n-gram orders, one per table. Weights alone cannot say which
    /// orders trained the tables, so the loader infers them (see model.rs).
    pub orders: Vec<usize>,
    pub tables: Vec<Vec<f32>>,
    /// `(d, dim * orders)`, row-major: row `j` maps the concatenated read to
    /// output dimension `j`. Bias-free.
    pub proj: Vec<f32>,
    pub gate: f32,
    /// Residual width, `proj`'s row length.
    pub d: usize,
}

impl ResidualEngram {
    /// The longest order: how many prior bytes a hash can reach.
    pub fn max_order(&self) -> usize {
        self.orders.iter().copied().max().unwrap_or(0)
    }

    /// How many bytes of tile-local history the next position needs.
    pub fn history_len(&self) -> usize {
        self.max_order().saturating_sub(1)
    }

    /// `model/engram.py` `buckets(ids, order)[t]`: fold the `order` bytes
    /// ending at `t` oldest to newest, then add `order * 7919`.
    ///
    /// Positions before the slice start contribute 0, exactly like the
    /// reference's zero padding; `_tile_embed` passes one tile's ids, so that
    /// zero prefix is the tile's start, not the sequence's.
    pub fn key(&self, ids: &[u16], t: usize, order: usize) -> usize {
        let mut h: u64 = 0;
        for offset in (0..order).rev() {
            let idx = t as isize - offset as isize;
            let id = if idx >= 0 {
                (ids[idx as usize] as u64).min(259)
            } else {
                0
            };
            h = (h.wrapping_mul(MULT).wrapping_add(id)) % self.buckets as u64;
        }
        ((h + (order as u64) * SALT) % self.buckets as u64) as usize
    }

    /// Add this position's residual contribution into an `x` row of `d`.
    /// `ids` must contain the position and the tile-local history before it.
    pub fn add_row(&self, ids: &[u16], t: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.d);
        let g = self.gate.tanh();
        // A zero gate is exactly no contribution: skip the multiply so the
        // row stays bit-identical instead of being perturbed by signed zero.
        if g == 0.0 {
            return;
        }
        let n = self.orders.len();
        let mut cat = vec![0f32; self.dim * n];
        for oi in 0..n {
            let h = self.key(ids, t, self.orders[oi]);
            let base = h * self.dim;
            cat[oi * self.dim..(oi + 1) * self.dim]
                .copy_from_slice(&self.tables[oi][base..base + self.dim]);
        }
        let width = self.dim * n;
        for j in 0..self.d {
            let row = &self.proj[j * width..(j + 1) * width];
            let mut acc = 0f32;
            for k in 0..width {
                acc += cat[k] * row[k];
            }
            out[j] += g * acc;
        }
    }
}

/// Loaded engram weights. One table `(buckets, 4)` and one projection
/// `(vocab, 4)` per order, with the projection's optional bias.
#[derive(Clone)]
pub struct Engram {
    pub buckets: usize,
    pub tables: Vec<Vec<f32>>,
    pub projs: Vec<Vec<f32>>,
    pub biases: Vec<Option<Vec<f32>>>,
}

impl Engram {
    /// `Engram.keys(ids, order)[t]`: the hash of the `order` bytes ending at
    /// position `t`, with out-of-range positions contributing 0.
    pub fn key(&self, ids: &[u16], t: usize, order: usize) -> usize {
        let mut h: u64 = 0;
        for j in 0..order {
            let idx = t as isize - j as isize;
            let shift = if idx >= 0 {
                (ids[idx as usize] as u64).min(259)
            } else {
                0
            };
            h = (h.wrapping_mul(1000003).wrapping_add(shift)) % self.buckets as u64;
        }
        h as usize
    }

    /// Add the engram prior for position `t` of `ids` into a logits row.
    /// `ids` must contain the position and however much history the caller
    /// carries; positions before the slice start are treated as 0 exactly
    /// like the reference's zero padding.
    pub fn add_row(&self, ids: &[u16], t: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), VOCAB);
        for oi in 0..ORDERS.len() {
            let h = self.key(ids, t, ORDERS[oi]);
            let table = &self.tables[oi][h * SLOTS..(h + 1) * SLOTS];
            let proj = &self.projs[oi];
            for v in 0..VOCAB {
                let p = &proj[v * SLOTS..(v + 1) * SLOTS];
                let mut acc = 0f32;
                for s in 0..SLOTS {
                    acc += table[s] * p[s];
                }
                out[v] += acc;
            }
            if let Some(bias) = &self.biases[oi] {
                for v in 0..VOCAB {
                    out[v] += bias[v];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny() -> Engram {
        // buckets = 4, deterministic weights.
        let mut tables = Vec::new();
        let mut projs = Vec::new();
        for o in 0..3 {
            let mut table = Vec::new();
            for h in 0..4 {
                for s in 0..4 {
                    table.push((o as f32 + 1.0) * (h as f32 + 1.0) * 0.1 + (s as f32) * 0.01);
                }
            }
            tables.push(table);
            let mut proj = vec![0f32; VOCAB * SLOTS];
            for v in 0..VOCAB {
                for s in 0..4 {
                    proj[v * 4 + s] = ((v + s + o) % 7) as f32 * 0.1;
                }
            }
            projs.push(proj);
        }
        Engram {
            buckets: 4,
            tables,
            projs,
            biases: vec![None, None, None],
        }
    }

    #[test]
    fn key_is_the_reference_modular_hash() {
        let e = tiny();
        let ids = [5u16, 6, 7, 8];
        // order 2 at t = 3 folds the newest byte first: 8, then 7.
        let want = ((((0u64 * 1000003) + 8) % 4) * 1000003 + 7) % 4;
        assert_eq!(e.key(&ids, 3, 2), want as usize);
        // order 4 at t = 3 folds all four bytes, newest last.
        let mut h = 0u64;
        for j in 0..4 {
            h = (h * 1000003 + ids[3 - j] as u64) % 4;
        }
        assert_eq!(e.key(&ids, 3, 4), h as usize);
        // t = 0: positions before the start contribute 0, so order 2 folds
        // 5 then 0, and order 4 folds 5 then three zeros: no panic on the
        // negative index, and the zeros still multiply.
        let mut h2 = 0u64;
        for id in [5u64, 0] {
            h2 = (h2 * 1000003 + id) % 4;
        }
        assert_eq!(e.key(&ids, 0, 2), h2 as usize);
        let mut h4 = 0u64;
        for id in [5u64, 0, 0, 0] {
            h4 = (h4 * 1000003 + id) % 4;
        }
        assert_eq!(e.key(&ids, 0, 4), h4 as usize);
    }

    #[test]
    fn add_row_sums_every_order_and_its_bias() {
        let mut e = tiny();
        e.biases[1] = Some(vec![0.25; VOCAB]);
        let ids = [1u16, 2, 3];
        let t = 2;
        let mut got = vec![0f32; VOCAB];
        e.add_row(&ids, t, &mut got);

        // Independent per-order evaluation of the same definition.
        let mut want = vec![0f32; VOCAB];
        for (oi, order) in ORDERS.iter().enumerate() {
            let mut h = 0u64;
            for j in 0..*order {
                let idx = t as isize - j as isize;
                let shift = if idx >= 0 {
                    ids[idx as usize] as u64
                } else {
                    0
                };
                h = (h * 1000003 + shift) % 4;
            }
            for v in 0..VOCAB {
                for s in 0..4 {
                    want[v] += e.tables[oi][h as usize * 4 + s] * e.projs[oi][v * 4 + s];
                }
                if let Some(b) = &e.biases[oi] {
                    want[v] += b[v];
                }
            }
        }
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "worst {worst}");
    }

    struct Cursor<'a> {
        it: std::str::SplitWhitespace<'a>,
    }

    impl<'a> Cursor<'a> {
        fn new(text: &'a str) -> Cursor<'a> {
            Cursor {
                it: text.split_whitespace(),
            }
        }
        fn word(&mut self) -> &'a str {
            self.it.next().unwrap()
        }
        fn expect(&mut self, want: &str) {
            assert_eq!(self.word(), want);
        }
        fn usize(&mut self) -> usize {
            self.word().parse().unwrap()
        }
        fn f32(&mut self) -> f32 {
            self.word().parse().unwrap()
        }
        fn floats(&mut self, n: usize) -> Vec<f32> {
            (0..n).map(|_| self.f32()).collect()
        }
    }

    /// The whole engram read against `research/scripts/engram.py`
    /// `Engram.read` on a repeating sequence, weights and expected rows
    /// embedded by `testdata/engram_rows.txt`. The second half replays the
    /// same stream one position at a time with only a four-byte history,
    /// which must give the same rows as reading the full sequence.
    #[test]
    fn golden_engram_read_matches_the_python_reference() {
        let mut c = Cursor::new(include_str!("testdata/engram_rows.txt"));
        c.expect("engram");
        assert_eq!(c.usize(), 1);
        c.expect("buckets");
        let buckets = c.usize();
        c.expect("tables");
        let table_data = c.floats(3 * buckets * SLOTS);
        c.expect("projs");
        let proj_data = c.floats(3 * VOCAB * SLOTS);
        c.expect("biases");
        let bias_present: Vec<bool> = (0..3).map(|_| c.usize() != 0).collect();
        c.expect("seq");
        let seq_n = c.usize();
        let seq: Vec<u16> = (0..seq_n).map(|_| c.usize() as u16).collect();
        c.expect("rows");
        let rows = c.usize();

        let tables: Vec<Vec<f32>> = table_data
            .chunks(buckets * SLOTS)
            .map(|t| t.to_vec())
            .collect();
        let projs: Vec<Vec<f32>> = proj_data
            .chunks(VOCAB * SLOTS)
            .map(|p| p.to_vec())
            .collect();
        let eng = Engram {
            buckets,
            tables,
            projs,
            biases: bias_present
                .iter()
                .map(|&b| b.then(|| vec![0.0; VOCAB]))
                .collect(),
        };

        let mut worst = 0f32;
        // Full-sequence reads.
        for (t, _) in seq.iter().enumerate().take(rows) {
            c.expect("row");
            let want = c.floats(VOCAB);
            let mut got = vec![0f32; VOCAB];
            eng.add_row(&seq, t, &mut got);
            for (g, w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs());
            }
        }
        // Byte-at-a-time decode with a four-byte history.
        let mut hist: Vec<u16> = Vec::new();
        for (t, &tok) in seq.iter().take(rows).enumerate() {
            let mut call = hist.clone();
            call.push(tok);
            let pos = hist.len();
            let mut got = vec![0f32; VOCAB];
            eng.add_row(&call, pos, &mut got);
            let mut want = vec![0f32; VOCAB];
            eng.add_row(&seq, t, &mut want);
            for (g, w) in got.iter().zip(&want) {
                worst = worst.max((g - w).abs());
            }
            hist.push(tok);
            if hist.len() > 4 {
                hist.remove(0);
            }
        }
        eprintln!("engram golden worst = {worst:e}");
        assert!(worst < 1e-5, "worst {worst:e}");
    }

    /// A residual engram with deterministic weights; `orders` picks the
    /// table count, so the same fixture covers the two- and three-order
    /// shapes.
    fn residual(
        orders: &[usize],
        buckets: usize,
        dim: usize,
        d: usize,
        gate: f32,
    ) -> ResidualEngram {
        let mut tables = Vec::new();
        for (oi, _) in orders.iter().enumerate() {
            let mut table = Vec::new();
            for h in 0..buckets {
                for s in 0..dim {
                    table.push(((oi + 1) * (h + 1)) as f32 * 0.1 + s as f32 * 0.01);
                }
            }
            tables.push(table);
        }
        let width = dim * orders.len();
        let mut proj = vec![0f32; d * width];
        for j in 0..d {
            for k in 0..width {
                proj[j * width + k] = ((j + k) % 7) as f32 * 0.05 - 0.1;
            }
        }
        ResidualEngram {
            buckets,
            dim,
            orders: orders.to_vec(),
            tables,
            proj,
            gate,
            d,
        }
    }

    /// The constants `research/scripts/verify_s127.py` pins for the residual
    /// hash: probe [1, 2, 3, 4] at bits=8, folded oldest to newest and salted
    /// by order * 7919.
    #[test]
    fn residual_key_matches_the_verify_s127_probes() {
        let e = residual(&[2, 3], 256, 2, 8, 0.0);
        let ids = [1u16, 2, 3, 4];
        assert_eq!(
            e.key(&ids, 3, 2),
            ((3u64 * 1000003 + 4 + 2 * 7919) % 256) as usize
        );
        // t = 0 folds the zero prefix, then 1.
        assert_eq!(e.key(&ids, 0, 2), ((1u64 + 2 * 7919) % 256) as usize);
        assert_eq!(
            e.key(&ids, 3, 3),
            ((((2u64 * 1000003 + 3) * 1000003 + 4) + 3 * 7919) % 256) as usize
        );
    }

    /// `add_row` is tanh(gate) times the projection of the per-order table
    /// rows, evaluated independently here from the same definition.
    #[test]
    fn residual_add_row_matches_the_manual_forward() {
        let e = residual(&[2, 3], 8, 2, 4, 0.5);
        let ids = [5u16, 2, 7, 1];
        let t = 3;
        let mut got = vec![0.25f32; 4];
        e.add_row(&ids, t, &mut got);

        let mut cat = Vec::new();
        for order in &e.orders {
            let mut h = 0u64;
            for offset in (0..*order).rev() {
                let idx = t as isize - offset as isize;
                let id = if idx >= 0 {
                    ids[idx as usize] as u64
                } else {
                    0
                };
                h = (h * 1000003 + id) % 8;
            }
            let h = ((h + *order as u64 * 7919) % 8) as usize;
            cat.extend_from_slice(
                &e.tables[e.orders.iter().position(|o| o == order).unwrap()][h * 2..(h + 1) * 2],
            );
        }
        let mut want = vec![0.25f32; 4];
        for j in 0..4 {
            let mut acc = 0f32;
            for k in 0..cat.len() {
                acc += cat[k] * e.proj[j * cat.len() + k];
            }
            want[j] += 0.5f32.tanh() * acc;
        }
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-6, "worst {worst}");
    }

    /// The hash reaches only its own order's bytes, and the loader's default
    /// order list is what makes a two-table engram (2, 3).
    #[test]
    fn residual_geometry_drives_the_history() {
        let two = residual(&[2, 3], 4, 2, 8, 1.0);
        assert_eq!(two.max_order(), 3);
        assert_eq!(two.history_len(), 2);
        let four = residual(&[2, 3, 4], 4, 2, 8, 1.0);
        assert_eq!(four.history_len(), 3);
        // A zero gate adds nothing, not even signed zero.
        let zero = residual(&[2, 3], 4, 2, 4, 0.0);
        let mut row = vec![1.5f32, -2.0, 0.0, 3.25];
        let before = row.clone();
        zero.add_row(&[1, 2, 3], 2, &mut row);
        assert_eq!(row, before);
    }
}
