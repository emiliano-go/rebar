//! Organ-value memory rows injected into the decoder's input residual.
//!
//! The organ computes values, evidence and state before the decoder runs
//! (`organ/fused_context.py`). The shallow crossing hands them over as prompt
//! text, which the attention window may never reach. This module is the deep
//! crossing: a row of `d` floats per organ field, applied to the input
//! residual at the absolute position the field was rendered at, before the
//! blocks read it.
//!
//! The rows are produced by a [`FusionAdapter`] on the Python side, so the
//! arithmetic here stays generic: the Rust decoder carries no organ knowledge
//! and no adapter weights. An empty or zero-gain memory is exactly the
//! baseline path (the apply loop adds `0.0`, and a `None` memory is skipped),
//! which is what keeps the deterministic fallback byte-identical.

/// Memory rows at absolute positions of one decoder session.
///
/// `positions[i]` is the absolute token position (the decoder's `st.t` clock)
/// the row `rows[i * dim..(i + 1) * dim]` belongs to. Positions outside the
/// current call are ignored, so a memory set before a prefill applies to the
/// positions that prefill actually visits and nothing later.
#[derive(Clone, Debug, PartialEq)]
pub struct FusionMemory {
    pub positions: Vec<u32>,
    pub rows: Vec<f32>,
    pub dim: usize,
    pub gain: f32,
}

impl FusionMemory {
    /// A validated memory, or None when the shapes disagree.
    pub fn new(positions: Vec<u32>, rows: Vec<f32>, dim: usize, gain: f32) -> Option<Self> {
        if dim == 0 || rows.len() != positions.len() * dim || !gain.is_finite() {
            return None;
        }
        Some(Self {
            positions,
            rows,
            dim,
            gain,
        })
    }

    /// How many rows this memory carries.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// A stable identity of everything this memory changes: width, gain and
    /// every position and row (rows by bit pattern, so equal floats and
    /// `-0.0`/`0.0` are told apart exactly as the arithmetic tells them).
    ///
    /// Prefix pages and snapshots are keyed by geometry. KV bytes computed
    /// under one memory must never be served to another (or to the
    /// baseline), so a caller mixes this value into that tag. Zero is
    /// reserved for "no memory" by the caller; a non-empty memory with a
    /// nonzero gain never claims it because the caller maps a zero hash to 1.
    pub fn identity(&self) -> u64 {
        fn mix(h: &mut u64, v: u64) {
            *h ^= v;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        mix(&mut h, self.dim as u64);
        mix(&mut h, u64::from(self.gain.to_bits()));
        mix(&mut h, self.positions.len() as u64);
        for &p in &self.positions {
            mix(&mut h, u64::from(p));
        }
        for &r in &self.rows {
            mix(&mut h, u64::from(r.to_bits()));
        }
        h
    }

    /// Add every row whose position falls inside `[t0, t0 + n)` to `x`.
    ///
    /// `x` is the call's input residual, `n * dim` floats. A row is added
    /// once per call; a position the call does not visit is left for a later
    /// call (or never, when the session has already passed it).
    pub fn apply(&self, t0: usize, n: usize, x: &mut [f32]) {
        if self.gain == 0.0 {
            return;
        }
        debug_assert_eq!(x.len(), n * self.dim);
        for (i, &p) in self.positions.iter().enumerate() {
            let p = p as usize;
            if p < t0 || p >= t0 + n {
                continue;
            }
            let at = (p - t0) * self.dim;
            let row = &self.rows[i * self.dim..(i + 1) * self.dim];
            for j in 0..self.dim {
                x[at + j] += self.gain * row[j];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_are_validated() {
        assert!(FusionMemory::new(vec![0], vec![1.0, 2.0], 2, 1.0).is_some());
        assert!(FusionMemory::new(vec![0], vec![1.0], 2, 1.0).is_none());
        assert!(FusionMemory::new(vec![0], vec![1.0, 2.0], 2, f32::NAN).is_none());
        assert!(FusionMemory::new(vec![0], vec![1.0], 0, 1.0).is_none());
    }

    #[test]
    fn rows_land_only_on_their_positions() {
        // d = 2, rows at positions 5 and 7.
        let mem = FusionMemory::new(vec![5, 7], vec![1.0, 2.0, 10.0, 20.0], 2, 0.5).unwrap();
        let mut x = vec![0.0f32; 8]; // positions 4..8
        mem.apply(4, 4, &mut x);
        assert_eq!(x, vec![0.0, 0.0, 0.5, 1.0, 0.0, 0.0, 5.0, 10.0]);
    }

    #[test]
    fn zero_gain_is_the_identity() {
        let mem = FusionMemory::new(vec![0, 1], vec![3.0, 4.0, 5.0, 6.0], 2, 0.0).unwrap();
        let mut x = vec![1.0f32; 4];
        mem.apply(0, 2, &mut x);
        assert_eq!(x, vec![1.0; 4]);
    }

    #[test]
    fn positions_outside_the_call_are_skipped() {
        let mem = FusionMemory::new(vec![2, 9], vec![1.0, 1.0], 1, 1.0).unwrap();
        let mut x = vec![0.0f32; 3]; // positions 3..6
        mem.apply(3, 3, &mut x);
        assert_eq!(x, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn identity_distinguishes_what_changes_the_residual() {
        let base = FusionMemory::new(vec![1, 2], vec![1.0, 2.0, 3.0, 4.0], 2, 1.0).unwrap();
        let same = FusionMemory::new(vec![1, 2], vec![1.0, 2.0, 3.0, 4.0], 2, 1.0).unwrap();
        assert_eq!(base.identity(), same.identity(), "deterministic");
        let moved = FusionMemory::new(vec![2, 1], vec![1.0, 2.0, 3.0, 4.0], 2, 1.0).unwrap();
        let scaled = FusionMemory::new(vec![1, 2], vec![1.0, 2.0, 3.0, 4.0], 2, 2.0).unwrap();
        let other = FusionMemory::new(vec![1, 2], vec![1.0, 2.0, 3.0, 5.0], 2, 1.0).unwrap();
        let wide = FusionMemory::new(vec![1], vec![1.0, 2.0], 2, 1.0).unwrap();
        for (a, b) in [(base.identity(), moved.identity()),
                       (base.identity(), scaled.identity()),
                       (base.identity(), other.identity()),
                       (base.identity(), wide.identity())] {
            assert_ne!(a, b);
        }
    }
}
