//! Streaming 8-gram copy index and the learned copy gate.
//!
//! Ports `model/copyfix2.py`: `ByteIndex` (8-gram key -> following byte with
//! a slot/fingerprint table), `stream_hits`' sub-chunk timing, `CopyGate` and
//! `mixed_lp_full`, plus `StreamingCopyMixer`'s incremental form of the same
//! timing. `model/v6.py` `pack_keys` defines the key: fold the last eight ids
//! in base 261 over `(id + 1)` with int64 wraparound, and `-1` at the stream
//! head where the 8-gram is partial.
//!
//! The table is a sparse `HashMap` instead of the reference's dense CUDA
//! tensors: only slots that were actually stored cost anything, so a snapshot
//! clones the entries a stream has seen instead of 262144 slots of mostly
//! zeros, and the slot/fingerprint semantics are unchanged because a missing
//! slot is exactly `seen == 0`.
//!
//! The vocabulary width is repeated here rather than imported so this module
//! (and its tests) stands alone; `model.rs` asserts the two agree at compile
//! time.

use std::collections::HashMap;

use crate::codec::{Reader, Writer};

/// Output width of the decoder head, same as `model::VOCAB`.
pub const VOCAB: usize = 260;
/// `ByteIndex(table_bits=18)`: 2^18 slots.
pub const TABLE_BITS: u32 = 18;
pub const TABLE_SIZE: u32 = 1 << TABLE_BITS;
/// Sub-chunk width of the streaming store timing.
pub const SUB: usize = 8;
/// Default length of the folded n-gram key. The arm may ask for 16
/// (`__geometry.key_order`), which mixes two 8-gram folds; see
/// [`CopyState::key_at`].
pub const KEY_ORDER: usize = 8;

/// `v6.pack_keys._mix`: the 64-bit avalanche that combines two 8-gram folds
/// into one int64 key at order 16. Both constants fit in signed int64 and
/// every operation wraps, which is what torch's int64 arithmetic does.
pub fn mix_keys(a: i64, b: i64) -> i64 {
    let mut h = a
        .wrapping_mul(6364136223846793005)
        .wrapping_add(b.wrapping_mul(1442695040888963407));
    h ^= h >> 33; // arithmetic shift, like torch on a signed int64
    h = h.wrapping_mul(3202034522624059733);
    h ^= h >> 29;
    h
}

/// One occupied index slot. `seen` is always true for a stored entry, but is
/// kept because the reference distinguishes "never stored" from "stored with
/// fingerprint -1", and a miss must not depend on the default fingerprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry {
    pub fp: i64,
    pub nb: i64,
    pub amb: bool,
    pub seen: bool,
}

impl Entry {
    fn fresh() -> Entry {
        Entry {
            fp: -1,
            nb: 0,
            amb: false,
            seen: false,
        }
    }
}

/// The reference's slot table: `keys % size`, fingerprint = the whole key,
/// value = the byte that followed it. A slot that ever saw two different
/// continuations for the same key is ambiguous forever and never hits.
#[derive(Clone)]
pub struct ByteIndex {
    size: u32,
    table: HashMap<u32, Entry>,
}

impl Default for ByteIndex {
    fn default() -> Self {
        ByteIndex::new()
    }
}

impl ByteIndex {
    pub fn new() -> ByteIndex {
        ByteIndex::with_bits(TABLE_BITS)
    }

    pub fn with_bits(bits: u32) -> ByteIndex {
        ByteIndex {
            size: 1u32 << bits,
            table: HashMap::new(),
        }
    }

    pub fn size(&self) -> u32 {
        self.size
    }

    pub fn entries(&self) -> usize {
        self.table.len()
    }

    pub fn clear(&mut self) {
        self.table.clear();
    }

    /// Python/torch `%` on int64 is the non-negative remainder; Rust's `%`
    /// keeps the sign of the dividend, and a folded key can be negative from
    /// int64 wraparound, so use `rem_euclid`.
    fn slot(&self, key: i64) -> u32 {
        key.rem_euclid(self.size as i64) as u32
    }

    /// Latest-wins, deduped per slot, with permanent ambiguity on a repeated
    /// key that points at a different continuation (audit F1).
    ///
    /// Mirrors the reference loop exactly: entries are visited in stable
    /// slot order, the *first* `(key, value)` of a slot decides an in-call
    /// conflict, every entry is also compared against what the slot already
    /// held, and the *last* entry of each slot is the one written. Ambiguity
    /// is only read by `retrieve`, after the store, so setting it at the end
    /// is the same as setting it during the loop.
    pub fn store(&mut self, keys: &[i64], next_bytes: &[u16]) {
        debug_assert_eq!(keys.len(), next_bytes.len());
        if keys.is_empty() {
            return;
        }
        let mut items: Vec<(u32, i64, i64)> = keys
            .iter()
            .zip(next_bytes)
            .map(|(&k, &v)| (self.slot(k), k, v as i64))
            .collect();
        // Stable: equal slots keep their original order, so the last entry of
        // a slot is the latest occurrence.
        items.sort_by_key(|e| e.0);

        let mut first: HashMap<u32, (i64, i64)> = HashMap::new();
        let mut ambiguous: Vec<u32> = Vec::new();
        for &(slot, key, val) in &items {
            match first.get(&slot) {
                Some(&(fk, fv)) if fk == key && fv != val => ambiguous.push(slot),
                Some(_) => {}
                None => {
                    first.insert(slot, (key, val));
                }
            }
            if let Some(e) = self.table.get(&slot) {
                if e.seen && e.fp == key && e.nb != val {
                    ambiguous.push(slot);
                }
            }
        }
        for &(slot, key, val) in &items {
            let e = self.table.entry(slot).or_insert_with(Entry::fresh);
            e.fp = key;
            e.nb = val;
            e.seen = true;
        }
        for slot in ambiguous {
            if let Some(e) = self.table.get_mut(&slot) {
                e.amb = true;
            }
        }
    }

    /// `(stored next byte, hit)` for one key. The byte is 0 on a miss, like the
    /// reference's zero-initialised table (only read when `hit`).
    pub fn retrieve(&self, key: i64) -> (i64, bool) {
        match self.table.get(&self.slot(key)) {
            Some(e) if e.seen && e.fp == key && !e.amb => (e.nb, true),
            _ => (0, false),
        }
    }
}

/// The incremental `StreamingCopyMixer` state: the observed byte history, the
/// index, and how many sub-chunks have been stored.
#[derive(Clone)]
pub struct CopyState {
    pub index: ByteIndex,
    pub ids: Vec<u16>,
    pub stored_upto: usize,
    /// The key width this stream was configured for: 8 (default) or 16.
    order: usize,
}

impl Default for CopyState {
    fn default() -> CopyState {
        CopyState::new()
    }
}

impl CopyState {
    pub fn new() -> CopyState {
        CopyState::with_order(KEY_ORDER)
    }

    /// A stream whose keys are folded over `order` bytes. The loader has
    /// already validated the value; the assert keeps a direct caller honest.
    pub fn with_order(order: usize) -> CopyState {
        assert!(order == 8 || order == 16, "key_order must be 8 or 16");
        CopyState {
            index: ByteIndex::new(),
            ids: Vec::new(),
            stored_upto: 0,
            order,
        }
    }

    pub fn order(&self) -> usize {
        self.order
    }

    /// Deterministic byte encoding for a snapshot: the slot table is written
    /// in slot order (a HashMap's iteration order is not stable), so the same
    /// stream always encodes to the same bytes and a content-addressed page
    /// hash means the same state.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = Writer::with_capacity(64 + self.index.table.len() * 22);
        w.u32(self.order as u32);
        w.u32(self.index.size);
        let mut slots: Vec<(&u32, &Entry)> = self.index.table.iter().collect();
        slots.sort_by_key(|(slot, _)| **slot);
        w.usize(slots.len());
        for (slot, e) in slots {
            w.u32(*slot);
            w.i64(e.fp);
            w.i64(e.nb);
            w.u8(e.amb as u8);
            w.u8(e.seen as u8);
        }
        w.vec_u16(&self.ids);
        w.usize(self.stored_upto);
        w.into_vec()
    }

    /// Inverse of [`CopyState::encode`]; `None` for a truncated or malformed
    /// buffer rather than a partially initialised mixer.
    pub fn decode(bytes: &[u8]) -> Option<CopyState> {
        let mut r = Reader::new(bytes);
        let order = r.u32()? as usize;
        if order != 8 && order != 16 {
            return None;
        }
        let size = r.u32()?;
        if size == 0 || !size.is_power_of_two() {
            return None;
        }
        let mut index = ByteIndex {
            size,
            table: HashMap::new(),
        };
        let count = r.usize()?;
        if count > r.remaining() / 18 {
            return None;
        }
        for _ in 0..count {
            let slot = r.u32()?;
            if slot >= size {
                return None;
            }
            index.table.insert(
                slot,
                Entry {
                    fp: r.i64()?,
                    nb: r.i64()?,
                    amb: r.u8()? != 0,
                    seen: r.u8()? != 0,
                },
            );
        }
        let ids = r.vec_u16()?;
        let stored_upto = r.usize()?;
        if stored_upto > ids.len() || !r.done() {
            return None;
        }
        Some(CopyState {
            index,
            ids,
            stored_upto,
            order,
        })
    }

    pub fn reset(&mut self) {
        self.index.clear();
        self.ids.clear();
        self.stored_upto = 0;
    }

    pub fn observe(&mut self, byte: u16) {
        self.ids.push(byte);
    }

    /// `v6.pack_keys` at one absolute position: `-1` while the n-gram is
    /// partial, otherwise the base-261 fold of the trailing eight ids with
    /// int64 wraparound, mixed with the fold eight bytes earlier at order 16.
    ///
    /// The fold visits the NEWEST byte first (`_fold8`: `keys = keys * 261 +
    /// (shifted + 1)` with `k` bytes of shift), so the newest id ends up in
    /// the highest digit. Folding oldest-first is the same 8-gram under a
    /// different permutation, which still self-matches but no longer names
    /// the same slot or fingerprint as a table written by the Python
    /// reference.
    pub fn key_at(&self, pos: usize) -> i64 {
        if pos + 1 < self.order {
            return -1;
        }
        let mut key: i64 = 0;
        for j in (0..KEY_ORDER).rev() {
            // Newest first: position, then position - 1, ...
            let src = pos as isize - (KEY_ORDER as isize - 1) + j as isize;
            let id = if src >= 0 {
                self.ids[src as usize] as i64 + 1
            } else {
                1 // the reference's zero padding, shifted by +1
            };
            key = key.wrapping_mul(261).wrapping_add(id);
        }
        if self.order == 8 {
            return key;
        }
        // `_mix(keys, _fold8(prev))` with `prev[p] = id[p - 8]` (zero before
        // that). A zero prev byte is the reference's padding, so it folds as
        // (0 + 1), exactly like the current fold's out-of-range positions.
        let mut prev: i64 = 0;
        for j in (0..KEY_ORDER).rev() {
            let src = pos as isize - (2 * KEY_ORDER as isize - 1) + j as isize;
            let id = if src >= 0 {
                self.ids[src as usize] as i64 + 1
            } else {
                1
            };
            prev = prev.wrapping_mul(261).wrapping_add(id);
        }
        mix_keys(key, prev)
    }

    /// Store the completed 8-grams of every sub-chunk below `upto_sub`.
    /// Sub-chunk `c` stores positions `[max(c*SUB, 7), min((c+1)*SUB, len-1))`
    /// with the following byte as value, so position 0..6's sentinel keys
    /// never enter the table and the last observed position (no next byte yet)
    /// is never stored.
    pub fn apply_stores(&mut self, upto_sub: usize) {
        if upto_sub <= self.stored_upto || self.ids.len() < 2 {
            return;
        }
        let len = self.ids.len();
        for c in self.stored_upto..upto_sub {
            let lo = (c * SUB).max(7);
            let hi = ((c + 1) * SUB).min(len - 1);
            if hi > lo {
                let keys: Vec<i64> = (lo..hi).map(|p| self.key_at(p)).collect();
                let next: Vec<u16> = (lo + 1..=hi).map(|p| self.ids[p]).collect();
                self.index.store(&keys, &next);
            }
        }
        self.stored_upto = upto_sub;
    }

    /// Replace one logits row with the reference's output for it: the mixed
    /// log-probabilities when this position has a copy hit, otherwise plain
    /// log-softmax. The byte must already have been observed.
    ///
    /// `StreamingCopyMixer.row`: below eight observed bytes nothing is stored
    /// or mixed; otherwise stores below the current sub-chunk are applied
    /// first, then the current position retrieves.
    pub fn row(&mut self, gate: &CopyGate, emb: &[f32], d: usize, row: &mut [f32]) {
        debug_assert_eq!(row.len(), VOCAB);
        log_softmax(row);
        if self.ids.len() < KEY_ORDER {
            return;
        }
        let t = self.ids.len() - 1;
        self.apply_stores(t / SUB);
        let (nb, hit) = self.index.retrieve(self.key_at(t));
        if !hit {
            return;
        }
        let nb = (nb as usize).min(VOCAB - 1);
        let g = gate.forward(row, &emb[nb * d..(nb + 1) * d], 1.0);
        // mixed_lp_full: lp += log1p(-g) everywhere, then the stored byte's
        // entry becomes logaddexp(lp[stored], log(g)).
        let ln1p = (-g).ln_1p();
        for v in row.iter_mut() {
            *v += ln1p;
        }
        row[nb] = logaddexp(row[nb], (g + 1e-45).ln());
    }
}

/// The learned gate `sigmoid(W2 GELU(W0 x + b0) + b2 - 6)` over
/// `x = [base log-probs, embedding of the stored byte, hit]`.
///
/// Kept f32 like the pointer head (`REBAR_RS_F16` does not quantise it): the
/// matrices are O(vocab * hidden) and this path is the optional one.
pub struct CopyGate {
    pub w0: Vec<f32>, // (hidden, VOCAB + d + 1)
    pub b0: Vec<f32>, // (hidden,)
    pub w2: Vec<f32>, // (1, hidden) flattened
    pub b2: f32,
    pub hidden: usize,
    pub d: usize,
}

impl CopyGate {
    pub fn in_features(&self) -> usize {
        VOCAB + self.d + 1
    }

    /// The gate value for one position. `base_lp` are log-probabilities (the
    /// reference feeds the gate `F.log_softmax(row)`, not raw logits).
    pub fn forward(&self, base_lp: &[f32], nb_emb: &[f32], hit: f32) -> f32 {
        let in_n = self.in_features();
        debug_assert_eq!(base_lp.len(), VOCAB);
        debug_assert_eq!(nb_emb.len(), self.d);
        let mut out = self.b2 as f64;
        for h in 0..self.hidden {
            let w = &self.w0[h * in_n..(h + 1) * in_n];
            let mut acc = self.b0[h] as f64;
            for j in 0..VOCAB {
                acc += w[j] as f64 * base_lp[j] as f64;
            }
            for j in 0..self.d {
                acc += w[VOCAB + j] as f64 * nb_emb[j] as f64;
            }
            acc += w[VOCAB + self.d] as f64 * hit as f64;
            out += self.w2[h] as f64 * gelu(acc as f32) as f64;
        }
        sigmoid((out - 6.0) as f32)
    }
}

/// In-place log-softmax, f64 accumulation like the rest of the port.
pub fn log_softmax(row: &mut [f32]) {
    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&v| ((v - m) as f64).exp()).sum();
    let lse = m + sum.ln() as f32;
    for v in row.iter_mut() {
        *v -= lse;
    }
}

/// `torch.logaddexp` for two f32 values.
pub fn logaddexp(a: f32, b: f32) -> f32 {
    let m = a.max(b);
    if !m.is_finite() {
        return m;
    }
    m + ((a - m).exp() + (b - m).exp()).ln()
}

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact-erf GELU (`nn.GELU()`'s default), the reference's activation.
pub fn gelu(x: f32) -> f32 {
    let x = x as f64;
    (0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
}

/// Abramowitz & Stegun 7.1.26, evaluated in f64: absolute error <= 1.5e-7,
/// far below the gate's own f32 rounding and the decoder's logit budget.
pub fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-x * x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `v6.pack_keys._fold8` for one position: newest byte first, so the
    /// newest id is the most significant base-261 digit.
    fn fold8(ids: &[u16], pos: usize) -> i64 {
        let mut key: i64 = 0;
        for j in (0..8).rev() {
            let src = pos as isize - 7 + j as isize;
            let id = if src >= 0 {
                ids[src as usize] as i64 + 1
            } else {
                1
            };
            key = key.wrapping_mul(261).wrapping_add(id);
        }
        key
    }

    #[test]
    fn key_at_matches_the_reference_fold_and_its_sentinels() {
        let ids: Vec<u16> = (0..20).collect();
        let mut st = CopyState::new();
        for &b in &ids {
            st.observe(b);
        }
        for p in 0..ids.len() {
            if p < 7 {
                assert_eq!(st.key_at(p), -1, "partial 8-gram at {p} must be -1");
            } else {
                assert_eq!(st.key_at(p), fold8(&ids, p), "position {p}");
            }
        }
        // The fold wraps int64 for ordinary bytes (261^8 overflows it), so a
        // real key can be negative; the sentinel is still distinguishable
        // because it is exactly -1 and the fingerprint check compares the
        // whole key.
        assert!(st.key_at(19) != -1);
        // Cross-language constant: torch `v6.pack_keys._fold8` on
        // [10..18) gives this exact int64. A fold in the other byte order
        // gives 911371032395284356, so this pins the direction, not just
        // self-consistency.
        let mut ids8 = CopyState::new();
        for b in [10u16, 11, 12, 13, 14, 15, 16, 17] {
            ids8.observe(b);
        }
        assert_eq!(ids8.key_at(7), 1490494603487429396);
    }

    /// The 16-byte key against torch `v6.pack_keys` on ids 10..27: the first
    /// fifteen positions are the -1 sentinel, and the three real keys are
    /// `_mix(_fold8(ids), _fold8(prev))`. The constants also pin the
    /// arithmetic right shifts and the wrapping multiplies.
    #[test]
    fn key_at_order16_matches_the_reference_mix() {
        let ids: Vec<u16> = (10..28).collect();
        let mut st = CopyState::with_order(16);
        for &b in &ids {
            st.observe(b);
        }
        for p in 0..15 {
            assert_eq!(st.key_at(p), -1, "partial 16-gram at {p} must be -1");
        }
        assert_eq!(st.key_at(15), 6648705411568943739);
        assert_eq!(st.key_at(16), 7909192811369366234);
        assert_eq!(st.key_at(17), 6855461168431389174);
        // One mix pair from torch, including a negative operand: arithmetic
        // shift and int64 wraparound are the parts a naive port gets wrong.
        assert_eq!(
            mix_keys(123456789012345, -98765432109876),
            543150979539506659
        );
    }

    #[test]
    fn byte_index_latest_wins_within_one_call() {
        let mut ix = ByteIndex::new();
        // Two keys in one slot: the last one written is the one the slot
        // holds, and the earlier fingerprint simply misses.
        let other = 5 + TABLE_SIZE as i64;
        ix.store(&[5, other], &[1, 2]);
        assert_eq!(ix.retrieve(5), (0, false));
        assert_eq!(ix.retrieve(other), (2, true), "the last writer wins");
        // Repeating the same (key, value) is not ambiguous, and storing it
        // again is a fresh latest write.
        ix.store(&[other, other], &[2, 2]);
        assert_eq!(ix.retrieve(other), (2, true));
        ix.store(&[5], &[7]);
        assert_eq!(ix.retrieve(5), (7, true));
        assert_eq!(ix.retrieve(other), (0, false));
    }

    #[test]
    fn byte_index_ambiguity_is_permanent() {
        let mut ix = ByteIndex::new();
        ix.store(&[7], &[1]);
        assert_eq!(ix.retrieve(7), (1, true));
        ix.store(&[7], &[2]);
        assert_eq!(ix.retrieve(7), (0, false), "ambiguous forever");
        // The same continuation again does not clear it ...
        ix.store(&[7], &[2]);
        assert_eq!(ix.retrieve(7), (0, false));
        // ... and ambiguity is a property of the slot: a later different key
        // in the same slot cannot hit either.
        let other = 7 + TABLE_SIZE as i64;
        ix.store(&[other], &[3]);
        assert_eq!(ix.retrieve(other), (0, false));
        assert_eq!(ix.retrieve(7), (0, false));
    }

    #[test]
    fn byte_index_in_call_ambiguity_and_dedupe() {
        let mut ix = ByteIndex::new();
        // Same key twice with different values in one call: ambiguous.
        ix.store(&[11, 11], &[4, 5]);
        assert_eq!(ix.retrieve(11), (0, false));
        // Same key twice with the same value: no ambiguity, latest wins.
        let mut ix = ByteIndex::new();
        ix.store(&[12, 12], &[4, 4]);
        assert_eq!(ix.retrieve(12), (4, true));
        // Duplicate of an existing (key, value) is harmless.
        ix.store(&[12], &[4]);
        assert_eq!(ix.retrieve(12), (4, true));
    }

    #[test]
    fn byte_index_sentinel_never_hits() {
        let mut ix = ByteIndex::new();
        assert_eq!(ix.retrieve(-1), (0, false), "empty table");
        // Occupy the sentinel's slot with a real key.
        let slot_key = (TABLE_SIZE - 1) as i64;
        ix.store(&[slot_key], &[3]);
        assert_eq!(ix.retrieve(slot_key), (3, true));
        assert_eq!(ix.retrieve(-1), (0, false), "fingerprint mismatch");
    }

    #[test]
    fn streaming_stores_land_a_subchunk_late() {
        // Two copies of the same 8-byte block. The second copy's last position
        // (t = 15) can only hit once sub-chunk 0 has been stored, which the
        // streaming rule does after every position of sub-chunk 1 is retrieved.
        let block = [10u16, 11, 12, 13, 14, 15, 16, 17];
        let mut st = CopyState::new();
        for b in block {
            st.observe(b);
        }
        // len == 8, t == 7: nothing stored yet, the first real key misses.
        assert_eq!(st.index.retrieve(st.key_at(7)), (0, false));
        for b in block {
            st.observe(b);
        }
        // t == 15; applying stores below sub-chunk 1 stores key(7) -> 10.
        let t = st.ids.len() - 1;
        st.apply_stores(t / SUB);
        assert_eq!(st.stored_upto, 1);
        assert_eq!(st.index.retrieve(st.key_at(15)), (10, true));
        // A position inside the block it would store is retrieved before that
        // store: key(14) is not in the table yet even though it is old enough.
        assert_eq!(st.index.retrieve(st.key_at(14)), (0, false));
    }

    /// The order-16 sentinel quirk, matching `StreamingCopyMixer` exactly:
    /// `pack_keys` blanks positions 0..14, but the sub-chunk store still
    /// writes the sentinel at position 7 (`lo = max(c*sub, 7)`), so positions
    /// 8..14 retrieve key -1 and mix in `ids[8]`. The next sub-chunk's stores
    /// disagree on that slot's value and it goes ambiguous for good. This pins
    /// parity with the reference, quirk included; the trace was produced by
    /// running `model/copyfix2.py` at `key_order = 16`.
    #[test]
    fn order16_sentinel_keys_follow_the_reference_quirk() {
        let ids: Vec<u16> = (0..20).map(|i| 100 + i).collect();
        let mut st = CopyState::with_order(16);
        let mut got = vec![(0i64, false); ids.len()];
        for &tok in &ids {
            st.observe(tok);
            if st.ids.len() < 8 {
                continue;
            }
            let t = st.ids.len() - 1;
            st.apply_stores(t / SUB);
            got[t] = st.index.retrieve(st.key_at(t));
        }
        assert_eq!(
            got[7],
            (0, false),
            "the first real 8-gram is not stored yet"
        );
        for t in 8..=14 {
            assert_eq!(
                got[t],
                (ids[8] as i64, true),
                "position {t} reads the stored sentinel"
            );
        }
        for t in 15..ids.len() {
            assert!(
                !got[t].1,
                "position {t} hit after the sentinel went ambiguous"
            );
        }
    }

    #[test]
    fn row_without_a_hit_is_plain_log_softmax() {
        let gate = CopyGate {
            w0: vec![0.0; 2 * (VOCAB + 2 + 1)],
            b0: vec![0.0; 2],
            w2: vec![0.0; 2],
            b2: 0.0,
            hidden: 2,
            d: 2,
        };
        let mut st = CopyState::new();
        let mut row: Vec<f32> = (0..VOCAB).map(|i| (i as f32) * 0.01 - 1.0).collect();
        let want = {
            let mut r = row.clone();
            log_softmax(&mut r);
            r
        };
        st.row(&gate, &[0.0; 260 * 2], 2, &mut row);
        assert_eq!(row, want, "a miss leaves log-softmax untouched");
    }

    #[test]
    fn row_hit_applies_the_exact_log_space_mixture() {
        // hidden = 1, W0 = 0, b0 = 0, W2 = 0, b2 = 0: g = sigmoid(-6).
        let gate = CopyGate {
            w0: vec![0.0; VOCAB + 2 + 1],
            b0: vec![0.0],
            w2: vec![0.0],
            b2: 0.0,
            hidden: 1,
            d: 2,
        };
        let g = sigmoid(-6.0);
        // Two copies of [0..8): the 8-gram ending at 15 repeats the one ending
        // at 7, and the streaming store of sub-chunk 0 has already recorded
        // key(7) -> ids[8] = 0 by the time position 15 retrieves.
        let mut st = CopyState::new();
        let ids: Vec<u16> = (0..16).map(|i| (i % 8) as u16).collect();
        for &b in &ids {
            st.observe(b);
        }
        let key = st.key_at(7);
        assert_eq!(st.key_at(15), key);
        let mut row: Vec<f32> = (0..VOCAB).map(|i| (i as f32) * 0.003).collect();
        let base = {
            let mut r = row.clone();
            log_softmax(&mut r);
            r
        };
        let emb = vec![0.0f32; 260 * 2];
        st.row(&gate, &emb, 2, &mut row);
        let mut want = base.clone();
        for v in want.iter_mut() {
            *v += (-g).ln_1p();
        }
        // The stored continuation is ids[8] = 0.
        want[0] = logaddexp(want[0], (g + 1e-45).ln());
        let worst = want
            .iter()
            .zip(&row)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "worst {worst}");
        // The mixture is still a distribution.
        let mass: f32 = row.iter().map(|v| v.exp()).sum();
        assert!((mass - 1.0).abs() < 1e-4, "mass {mass}");
    }

    #[test]
    fn gelu_matches_the_exact_erf_values() {
        // torch.nn.functional.gelu at these points (float64), 1e-6 tolerance
        // covers the erf approximation.
        for (x, want) in [
            (0.0f32, 0.0f32),
            (1.0, 0.8413447460685429),
            (-1.0, -0.15865525393145707),
            (2.0, 1.9544997361036416),
            (-2.0, -0.0455002638963584),
            (0.5, 0.34573123063700655),
        ] {
            let got = gelu(x);
            assert!((got - want).abs() < 1e-6, "gelu({x}) = {got}, want {want}");
        }
    }

    #[test]
    fn gate_forward_is_the_reference_mlp() {
        // hidden = 1, d = 2, in = 263. Chosen so the arithmetic is checkable
        // by hand: x = [lp0, lp1, ..., emb0, emb1, hit].
        let d = 2;
        let in_n = VOCAB + d + 1;
        let mut w0 = vec![0f32; in_n];
        w0[0] = 1.0; // lp[0]
        w0[VOCAB] = 2.0; // emb[0]
        w0[VOCAB + d] = 3.0; // hit
        let gate = CopyGate {
            w0,
            b0: vec![0.5],
            w2: vec![2.0],
            b2: 0.25,
            hidden: 1,
            d,
        };
        let mut lp = vec![0f32; VOCAB];
        lp[0] = -1.0;
        let emb = [0.5f32, 0.0];
        let pre = -1.0 + 0.5 * 2.0 + 3.0 + 0.5; // x . w0 + b0
        let want = sigmoid(2.0 * gelu(pre) + 0.25 - 6.0);
        let got = gate.forward(&lp, &emb, 1.0);
        assert!((got - want).abs() < 1e-6, "{got} != {want}");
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

    /// The whole streaming path against `model/copyfix2.py`
    /// `StreamingCopyMixer` on a periodic stream (25 hits), weights and
    /// expected rows embedded by `testdata/copy_rows.txt`. This is the
    /// cross-language parity gate for the copy feature.
    #[test]
    fn golden_streaming_copy_matches_the_python_reference() {
        let mut c = Cursor::new(include_str!("testdata/copy_rows.txt"));
        c.expect("copy");
        assert_eq!(c.usize(), 1);
        c.expect("d");
        let d = c.usize();
        c.expect("hidden");
        let hidden = c.usize();
        c.expect("emb");
        let emb = c.floats(VOCAB * d);
        c.expect("w0");
        let w0 = c.floats(hidden * (VOCAB + d + 1));
        c.expect("b0");
        let b0 = c.floats(hidden);
        c.expect("w2");
        let w2 = c.floats(hidden);
        c.expect("b2");
        let b2 = c.f32();
        c.expect("seq");
        let seq_n = c.usize();
        let seq: Vec<u16> = (0..seq_n).map(|_| c.usize() as u16).collect();
        c.expect("rows");
        let rows = c.usize();

        let gate = CopyGate {
            w0,
            b0,
            w2,
            b2,
            hidden,
            d,
        };
        let mut st = CopyState::new();
        let mut worst = 0f32;
        let mut hits = 0usize;
        for (t, &tok) in seq.iter().enumerate().take(rows) {
            c.expect("row");
            let want_hit = c.usize();
            let want_nb = c.usize();
            let want_g = c.f32();
            c.expect("lp");
            let want_lp = c.floats(VOCAB);

            st.observe(tok);
            let mut row: Vec<f32> = (0..VOCAB)
                .map(|v| {
                    let v = v as f64;
                    let t = t as f64;
                    ((0.05 * v + 0.17 * t).sin() * 2.0 + (0.011 * v * t).cos() * 0.5) as f32
                })
                .collect();
            let mut base = row.clone();
            log_softmax(&mut base);
            st.row(&gate, &emb, d, &mut row);
            let (nb, hit) = st.index.retrieve(st.key_at(t));
            assert_eq!(hit as usize, want_hit, "hit at {t}");
            if hit {
                hits += 1;
                assert_eq!(nb as usize, want_nb, "stored byte at {t}");
                let g = gate.forward(&base, &emb[want_nb * d..(want_nb + 1) * d], 1.0);
                assert!((g - want_g).abs() < 1e-5, "gate at {t}: {g} != {want_g}");
            }
            for (got, want) in row.iter().zip(&want_lp) {
                // Both may be -inf when the gate saturates; equal poles match.
                let diff = if got == want { 0.0 } else { (got - want).abs() };
                worst = worst.max(diff);
            }
            // Argmax must agree everywhere: the proposal is what serves.
            let am = |r: &[f32]| {
                let mut b = 0;
                for i in 1..r.len() {
                    if r[i] > r[b] {
                        b = i;
                    }
                }
                b
            };
            assert_eq!(am(&row), am(&want_lp), "argmax at {t}");
        }
        assert_eq!(hits, 25, "fixture should exercise 25 hits");
        eprintln!("copy golden worst |lp| = {worst:e}");
        assert!(worst < 1e-4, "worst {worst:e}");
    }
}
