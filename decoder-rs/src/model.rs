//! The intent decoder as arithmetic: bytes in, logits out.
//!
//! This is a port of the decode path in `model/v2.py` (block, pool, slow path),
//! `model/v5.py` (gated grafts) and `model/kvcache.py` (`SlowStepper`): one
//! block pass per byte over the checkpoint's carried window, four sink slots
//! per head, a tile-keyed bank on the blocks that declare `exact`, a 4-level
//! delta rule closed once per tile, and `zp` mixing of the eight layers' tile
//! means. Geometry comes from the checkpoint: tensor shapes give the widths,
//! and the dump's `__geometry.*` entries give the carried window, the tile
//! clock and the band the mask anchors to. A model with different widths, or
//! an arm trained at 32/32, therefore loads as itself rather than being run
//! with the shipped arm's constants.
//!
//! Arithmetic is f32: eight lanes with fused multiply-add where the processor
//! has them, four accumulators in f64 where it does not, chosen at run time by
//! asking the processor. Neither is bit-identical to BLAS, which is why the port
//! ships with a parity gate rather than a claim: what must match is the proposed
//! bytes, and the gate compares those.

use crate::codec;
use crate::copy::{CopyGate, CopyState};
use crate::engram::{Engram, ResidualEngram};
use crate::weight::Weights;
use std::sync::Arc;

pub const VOCAB: usize = 260;
// The optional-feature modules repeat the vocabulary width so they can stand
// alone; this is the one place that guarantees they cannot drift apart.
const _: () = assert!(crate::copy::VOCAB == VOCAB);
const _: () = assert!(crate::engram::VOCAB == VOCAB);
const RMS_EPS: f32 = 1e-6;
/// The default key width in bytes: `pack_keys` folds eight bytes in base 261.
/// `__geometry.key_order` may ask for the 16-byte mixed key instead.
const DEFAULT_KEY_ORDER: usize = 8;

/// What the persistent index stores per key (`model/v6.py` `index_val`).
///
/// The numeric sidecar encoding is fixed: 0 tile, 1 byte, 2 logit, 3 next.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndexVal {
    /// The tile summary `z`, read back as a residual.
    Tile,
    /// The id of the byte that followed the key, read back as a logit bonus.
    Byte,
    /// A one-hot distribution over the next byte, added to the logits.
    Logit,
    /// The embedding of the byte that followed the key, read back as a
    /// residual like [`IndexVal::Tile`].
    Next,
}

impl IndexVal {
    fn from_geometry(value: f32) -> Result<IndexVal, String> {
        match value {
            v if v == 0.0 => Ok(IndexVal::Tile),
            v if v == 1.0 => Ok(IndexVal::Byte),
            v if v == 2.0 => Ok(IndexVal::Logit),
            v if v == 3.0 => Ok(IndexVal::Next),
            _ => Err(format!(
                "index_val {value} is not supported: 0 tile, 1 byte, 2 logit, 3 next"
            )),
        }
    }

    /// The table's value width for this mode, given the model width and
    /// vocabulary. `index_state.table` must agree.
    fn width(self, d: usize) -> usize {
        match self {
            IndexVal::Tile | IndexVal::Next => d,
            IndexVal::Byte => 1,
            IndexVal::Logit => VOCAB,
        }
    }

    fn uses_residual(self) -> bool {
        matches!(self, IndexVal::Tile | IndexVal::Next)
    }
}
/// The geometry the shipped arm was trained with, and the fallback for a dump
/// written before the dump recorded geometry.
const DEFAULT_WINDOW: usize = 128;
const DEFAULT_TILE: usize = 64;
const DEFAULT_BAND: usize = 64;

/// Optional-feature bits: the low bits of `features()` are build
/// capabilities, these are features the caller can switch with
/// `rb_set_features`.
pub const FEATURE_POINTER: u32 = 256;
pub const FEATURE_THINK: u32 = 512;
pub const FEATURE_COPY_GATE: u32 = 1024;
pub const FEATURE_INDEX: u32 = 2048;
pub const FEATURE_ENGRAM: u32 = 4096;
pub const FEATURE_SUMMARIES: u32 = 8192;

/// One `__geometry.<name>` entry, or the shipped default when the dump has
/// none. A recorded zero is refused: a zero tile or band would divide by zero
/// in the tile clock rather than fail at the edge.
fn geometry_value(w: &mut Weights, name: &str, default: usize) -> Result<usize, String> {
    match w.find(&format!("__geometry.{name}")) {
        Some(_) => {
            let value = w.need(&format!("__geometry.{name}"))[0] as usize;
            if value == 0 {
                return Err(format!("__geometry.{name} is zero"));
            }
            Ok(value)
        }
        None => Ok(default),
    }
}

/// One optional `__geometry.<name>` count, zero when the dump has none.
/// Unlike [`geometry_value`] a recorded zero is meaningful: it is how the
/// dump says "no summary slots" or "no sink tiles", which is the shipped
/// behavior and must stay bit-identical.
fn geometry_count(w: &mut Weights, name: &str) -> usize {
    match w.find(&format!("__geometry.{name}")) {
        Some(_) => w.need(&format!("__geometry.{name}"))[0].max(0.0) as usize,
        None => 0,
    }
}

/// One optional `__geometry.<name>` scalar, kept as f32. The dump's payload is
/// f32, so this copy of an index clock is exact only below 2^24; the exact
/// clock rides beside it as `__i64` limbs.
fn geometry_scalar(w: &mut Weights, name: &str) -> Option<f32> {
    if w.find(&format!("__geometry.{name}")).is_none() {
        return None;
    }
    Some(w.need(&format!("__geometry.{name}"))[0])
}

/// One persistent-index int64 field: the exact `__i64` limbs when the dump has
/// them, else the rounded f32 tensor, else the default.
///
/// The f32 copy stays in the dump for older readers; the limbs are what let an
/// 8-gram key near 2^60 survive the reload (see [`Weights::i64_limbs`]).
fn index_i64_field(
    w: &mut Weights,
    name: &str,
    size: usize,
    default: i64,
) -> Result<Vec<i64>, String> {
    let full = format!("index_state.{name}");
    let limb0 = format!("__i64.{full}.0");
    if let Some(dims) = w.find(&limb0).map(|t| t.dims.clone()) {
        if dims != [size] {
            return Err(format!("{limb0} is {dims:?}, expected [{size}]"));
        }
        let exact = w
            .i64_limbs(&full)?
            .ok_or_else(|| format!("{limb0} disappeared while loading"))?;
        if exact.len() != size {
            return Err(format!(
                "__i64.{full} has {} values, expected {size}",
                exact.len()
            ));
        }
        return Ok(exact);
    }
    if w.has(&full) {
        Ok(w.need(&full).into_iter().map(|v| v as i64).collect())
    } else {
        Ok(vec![default; size])
    }
}

/// The index/copy key width: `__geometry.key_order`, default 8, and only the
/// two widths `v6.pack_keys` defines. A wider or fractional value is refused
/// by name rather than served against a different key space.
fn geometry_key_order(w: &mut Weights) -> Result<usize, String> {
    match geometry_scalar(w, "key_order") {
        None => Ok(DEFAULT_KEY_ORDER),
        Some(order) if order == 8.0 => Ok(8),
        Some(order) if order == 16.0 => Ok(16),
        Some(order) => Err(format!(
            "key_order {order} is not supported: must be 8 or 16"
        )),
    }
}

/// What the persistent index stores (`__geometry.index_val`), default tile.
fn geometry_index_val(w: &mut Weights) -> Result<IndexVal, String> {
    match geometry_scalar(w, "index_val") {
        None => Ok(IndexVal::Tile),
        Some(v) => IndexVal::from_geometry(v),
    }
}

/// The index's logit-bonus weight (`__geometry.index_w`), default 4.0.
fn geometry_index_w(w: &mut Weights) -> Result<f32, String> {
    match geometry_scalar(w, "index_w") {
        None => Ok(4.0),
        Some(v) if v.is_finite() => Ok(v),
        Some(v) => Err(format!("index_w {v} is not finite")),
    }
}

/// The index's associativity (`__geometry.index_ways`), default 1-way.
fn geometry_index_ways(w: &mut Weights) -> Result<usize, String> {
    match geometry_scalar(w, "index_ways") {
        None => Ok(1),
        Some(v) if v == 1.0 => Ok(1),
        Some(v) if v == 2.0 => Ok(2),
        Some(v) => Err(format!("index_ways {v} is not supported: must be 1 or 2")),
    }
}

/// `torch.round` for a float: nearest integer, ties to even. The byte-mode
/// index value is a float id, and Rust's `round` breaks ties away from zero.
fn round_ties_even(x: f32) -> f32 {
    x.round_ties_even()
}

#[derive(Clone, Copy)]
pub struct Cfg {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub hd: usize,
    pub sinks: usize,
    pub tile: usize,
    pub window: usize,
    pub band: usize,
    /// Index/copy key width in bytes: 8 (default) or 16.
    pub key_order: usize,
    /// What the persistent index stores.
    pub index_val: IndexVal,
    /// Weight of the index's logit contribution in byte/logit modes.
    pub index_w: f32,
    /// 1 direct-mapped, 2 two-way associative.
    pub index_ways: usize,
    /// How many keys survive a tile join (`model/carry.py` `wlim`).
    pub win_kv: usize,
    /// Summary slots carried between the sink and the recent keys.
    pub summary_tiles: usize,
    /// Kernel/stride of the summary compressor.
    pub summary_rate: usize,
    /// Oldest keys kept verbatim before the summaries.
    pub sink_tiles: usize,
    pub keep: usize,
    pub cap: usize,
    pub ffn: usize,
    pub experts: usize,
    pub top_k: usize,
    pub levels: usize,
    pub branch: usize,
}

/// A learned carry compressor (`model/carry.py` `SummaryConv`): the per-head
/// Conv1d whose kernel and stride are both the summary rate.
struct SummaryConv {
    /// (hd, hd, rate) in PyTorch's [out][in][kernel] order.
    weight: Vec<f32>,
    /// (hd,)
    bias: Vec<f32>,
}

/// Slots per copy-on-write page of a persistent index. A store touches one
/// page per written slot; a snapshot shares every untouched page with the
/// live state instead of copying the whole table.
const INDEX_PAGE_SLOTS: usize = 256;

/// One page of a persistent index: up to `INDEX_PAGE_SLOTS` slots of the
/// table plus their bookkeeping, kept together so a store to any field of a
/// slot copies exactly one page.
#[derive(Clone)]
struct IndexPage {
    table: Vec<f32>, // (slots, vw)
    seen: Vec<f32>,  // (slots,)
    fp: Vec<i64>,    // (slots,)
    age: Vec<i64>,   // (slots,)
    pos: Vec<i64>,   // (slots,)
}

impl IndexPage {
    fn empty(slots: usize, vw: usize) -> IndexPage {
        IndexPage {
            table: vec![0.0; slots * vw],
            seen: vec![0.0; slots],
            fp: vec![-1; slots],
            age: vec![0; slots],
            pos: vec![-1; slots],
        }
    }
}

/// One persistent index's mutable state: what a reset puts back and what a
/// snapshot carries. `seen` is float in the reference; the integer fields
/// arrive as a rounded f32 copy plus exact 16-bit limbs, and are reconstructed
/// from the limbs on load so a real 8-gram key still matches.
///
/// The table is paged behind `Arc`s: `Clone` copies the page pointers and the
/// metadata only, so a snapshot (or a reset back to the loaded state) is
/// O(pages) regardless of the table size. A store copies at most the one page
/// it writes, and retrieval never clones.
#[derive(Clone)]
struct IndexState {
    pages: Vec<Arc<IndexPage>>,
    size: usize,
    vw: usize,
    tick: i64,
}

impl IndexState {
    fn new(size: usize, vw: usize, tick: i64) -> IndexState {
        let pages = (0..size.div_ceil(INDEX_PAGE_SLOTS))
            .map(|p| {
                let slots = (size - p * INDEX_PAGE_SLOTS).min(INDEX_PAGE_SLOTS);
                Arc::new(IndexPage::empty(slots, vw))
            })
            .collect();
        IndexState {
            pages,
            size,
            vw,
            tick,
        }
    }

    /// Build the paged state from the loader's flat vectors. The page layout
    /// is derived from `size`, so callers never spell it out.
    fn from_parts(
        size: usize,
        vw: usize,
        table: Vec<f32>,
        seen: Vec<f32>,
        fp: Vec<i64>,
        age: Vec<i64>,
        pos: Vec<i64>,
        tick: i64,
    ) -> IndexState {
        assert_eq!(table.len(), size * vw, "index table has the wrong size");
        assert_eq!(seen.len(), size, "index seen has the wrong size");
        assert_eq!(fp.len(), size, "index fingerprints have the wrong size");
        assert_eq!(age.len(), size, "index ages have the wrong size");
        assert_eq!(pos.len(), size, "index positions have the wrong size");
        let mut st = IndexState::new(size, vw, tick);
        let mut slot0 = 0usize;
        while slot0 < size {
            let slots = (size - slot0).min(INDEX_PAGE_SLOTS);
            let page = Arc::make_mut(&mut st.pages[slot0 / INDEX_PAGE_SLOTS]);
            page.table
                .copy_from_slice(&table[slot0 * vw..(slot0 + slots) * vw]);
            page.seen.copy_from_slice(&seen[slot0..slot0 + slots]);
            page.fp.copy_from_slice(&fp[slot0..slot0 + slots]);
            page.age.copy_from_slice(&age[slot0..slot0 + slots]);
            page.pos.copy_from_slice(&pos[slot0..slot0 + slots]);
            slot0 += slots;
        }
        st
    }

    #[inline]
    fn page(&self, slot: usize) -> &IndexPage {
        debug_assert!(slot < self.size);
        &self.pages[slot / INDEX_PAGE_SLOTS]
    }

    #[inline]
    fn seen(&self, slot: usize) -> f32 {
        self.page(slot).seen[slot % INDEX_PAGE_SLOTS]
    }

    #[inline]
    fn fp(&self, slot: usize) -> i64 {
        self.page(slot).fp[slot % INDEX_PAGE_SLOTS]
    }

    #[inline]
    fn age(&self, slot: usize) -> i64 {
        self.page(slot).age[slot % INDEX_PAGE_SLOTS]
    }

    #[cfg(test)]
    #[inline]
    fn pos(&self, slot: usize) -> i64 {
        self.page(slot).pos[slot % INDEX_PAGE_SLOTS]
    }

    /// One slot's table row. The page owns it contiguously, so retrieval reads
    /// it without copying.
    #[inline]
    fn row(&self, slot: usize) -> &[f32] {
        let off = slot % INDEX_PAGE_SLOTS;
        &self.page(slot).table[off * self.vw..(off + 1) * self.vw]
    }

    /// Write one slot. `Arc::make_mut` copies the page only if a snapshot (or
    /// the base state) still shares it; after the first write to a page in a
    /// call it is uniquely owned and later writes are in place.
    fn store_slot(&mut self, slot: usize, row: &[f32], fp: i64, age: i64, pos: i64) {
        debug_assert!(slot < self.size);
        let vw = self.vw;
        let off = slot % INDEX_PAGE_SLOTS;
        let page = Arc::make_mut(&mut self.pages[slot / INDEX_PAGE_SLOTS]);
        page.table[off * vw..(off + 1) * vw].copy_from_slice(row);
        page.seen[off] = 1.0;
        page.fp[off] = fp;
        page.age[off] = age;
        page.pos[off] = pos;
    }

    /// Flatten the pages for tests and diagnostics that compare whole fields.
    #[cfg(test)]
    fn table_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.size * self.vw);
        for p in &self.pages {
            out.extend_from_slice(&p.table);
        }
        out
    }

    #[cfg(test)]
    fn fp_vec(&self) -> Vec<i64> {
        self.pages
            .iter()
            .flat_map(|p| p.fp.iter().copied())
            .collect()
    }

    #[cfg(test)]
    fn age_vec(&self) -> Vec<i64> {
        self.pages
            .iter()
            .flat_map(|p| p.age.iter().copied())
            .collect()
    }

    #[cfg(test)]
    fn pos_vec(&self) -> Vec<i64> {
        self.pages
            .iter()
            .flat_map(|p| p.pos.iter().copied())
            .collect()
    }

    /// Deterministic encoding of the paged table for a snapshot. The pages
    /// are written in slot order, so the bytes depend on the state only.
    fn encode(&self) -> Vec<u8> {
        let mut w = codec::Writer::new();
        w.usize(self.size);
        w.usize(self.vw);
        w.i64(self.tick);
        w.usize(self.pages.len());
        for p in &self.pages {
            w.vec_f32(&p.table);
            w.vec_f32(&p.seen);
            w.vec_i64(&p.fp);
            w.vec_i64(&p.age);
            w.vec_i64(&p.pos);
        }
        w.into_vec()
    }

    /// Inverse of [`IndexState::encode`]. Every page is checked to have the
    /// slot count its position implies, so a corrupt table cannot make a later
    /// retrieval read outside a page.
    fn decode(bytes: &[u8]) -> Option<IndexState> {
        let mut r = codec::Reader::new(bytes);
        let size = r.usize()?;
        let vw = r.usize()?;
        let tick = r.i64()?;
        let npages = r.usize()?;
        if npages != size.div_ceil(INDEX_PAGE_SLOTS) {
            return None;
        }
        let mut pages = Vec::with_capacity(npages);
        for p in 0..npages {
            let slots = (size - p * INDEX_PAGE_SLOTS).min(INDEX_PAGE_SLOTS);
            let table = r.vec_f32()?;
            let seen = r.vec_f32()?;
            let fp = r.vec_i64()?;
            let age = r.vec_i64()?;
            let pos = r.vec_i64()?;
            if table.len() != slots * vw
                || seen.len() != slots
                || fp.len() != slots
                || age.len() != slots
                || pos.len() != slots
            {
                return None;
            }
            pages.push(Arc::new(IndexPage {
                table,
                seen,
                fp,
                age,
                pos,
            }));
        }
        if !r.done() {
            return None;
        }
        Some(IndexState {
            pages,
            size,
            vw,
            tick,
        })
    }
}

/// The persistent cross-stream index (`model/v6.py` `PersistentIndex`) plus
/// the projections and gate that turn a retrieved row into a residual.
struct PersistentIndex {
    size: usize,
    /// 1 direct-mapped, 2 two-way associative (`model/v6.py` `ways`).
    ways: usize,
    /// Value width in floats: `index_state.table`'s second dimension.
    vw: usize,
    /// What a retrieved row is: a residual, a byte id or a logit vector.
    val: IndexVal,
    /// Weight of a byte/logit contribution to the output logits.
    w: f32,
    /// Key width in bytes (8 or 16).
    order: usize,
    /// (d, d), no bias. Empty for byte/logit modes when the dump omits it:
    /// the reference never calls these projections there.
    proj: Vec<f32>,
    /// (d,) and a scalar: `idx_gate` is a Linear with a bias.
    gate_w: Vec<f32>,
    gate_b: f32,
    /// `gates.index`, 1.0 when the graft has no gate.
    g: f32,
    st: IndexState,
    /// The state at load; `reset` puts it back.
    base: IndexState,
    /// The last (up to) order-1 bytes of the stream, so the n-gram key at the
    /// next position is these plus that position's byte.
    hist: Vec<u16>,
    /// The keys of the open tile in position order. A call appends, the tile
    /// close stores them and clears the buffer.
    tile_keys: Vec<i64>,
    /// Position modes store every position but the last of a call. The last
    /// one's next byte is only known by the following call, so its key and
    /// position wait here and are stored before that call's retrieval.
    pending: Option<(i64, i64)>,
}

impl PersistentIndex {
    /// Slots per set: the table is `ways`-associative.
    fn sets(&self) -> usize {
        self.size / self.ways
    }

    /// The reference's `_slot`: the first way whose fingerprint matches,
    /// else the second way (or the only slot when direct-mapped).
    fn slot_of(&self, key: i64) -> usize {
        if self.ways == 2 {
            let base = (key.rem_euclid(self.sets() as i64) as usize) * 2;
            let hit0 = self.st.seen(base) > 0.0 && self.st.fp(base) == key;
            if hit0 {
                base
            } else {
                base + 1
            }
        } else {
            key.rem_euclid(self.size as i64) as usize
        }
    }

    /// The occupied slot for `key`, or None when the fingerprint does not
    /// match (a colliding n-gram never reads another's value).
    fn hit(&self, key: i64) -> Option<usize> {
        let idx = self.slot_of(key);
        (self.st.seen(idx) > 0.0 && self.st.fp(idx) == key).then_some(idx)
    }

    /// `v6.pack_keys` at one position: fold the trailing bytes, remember the
    /// byte for the next position, and return -1 while the key is partial.
    fn key_for(&mut self, tok: u16) -> i64 {
        let order = self.order;
        let key = if self.hist.len() + 1 >= order {
            // _fold8 visits the NEWEST byte first: it is the most significant
            // base-261 digit and older bytes are less significant.
            let mut a = tok as i64 + 1;
            for &b in self.hist.iter().rev().take(7) {
                a = a.wrapping_mul(261).wrapping_add(b as i64 + 1);
            }
            if order == 8 {
                a
            } else {
                // prev[p] = id[p - 8] (zero before that); _fold8(prev) folds
                // those eight bytes newest first, and zero folds as (0 + 1).
                let mut b = 0i64;
                for j in (0..8).rev() {
                    b = b.wrapping_mul(261).wrapping_add(self.hist[j] as i64 + 1);
                }
                crate::copy::mix_keys(a, b)
            }
        } else {
            -1
        };
        self.hist.push(tok);
        if self.hist.len() > order - 1 {
            self.hist.remove(0);
        }
        key
    }

    /// `PersistentIndex.store`: resolve each key to a slot (ways=2 follows the
    /// reference's take0/own0/take1/empty1/older0 rule), keep the LAST writer
    /// per slot for every field together, and advance the clock once.
    fn store(&mut self, keys: &[i64], positions: &[i64], rows: &[f32], vw: usize) {
        debug_assert_eq!(keys.len(), positions.len());
        debug_assert_eq!(keys.len() * vw, rows.len());
        if keys.is_empty() {
            self.st.tick += 1;
            return;
        }
        let n = keys.len();
        let mut idx = vec![0usize; n];
        if self.ways == 2 {
            let sets = self.sets();
            let base: Vec<usize> = keys
                .iter()
                .map(|&k| (k.rem_euclid(sets as i64) as usize) * 2)
                .collect();
            // At most one key per set may take way 0 in a call: the first in
            // stable input order. Without this two keys of one set would both
            // see an empty slot 0 and overwrite each other.
            let mut order_b: Vec<usize> = (0..n).collect();
            order_b.sort_by_key(|&i| base[i]);
            let mut own0 = vec![false; n];
            own0[order_b[0]] = true;
            for t in 1..n {
                if base[order_b[t]] != base[order_b[t - 1]] {
                    own0[order_b[t]] = true;
                }
            }
            for i in 0..n {
                let b = base[i];
                let take0 = self.st.fp(b) == keys[i] || self.st.seen(b) == 0.0;
                let take1 = self.st.fp(b + 1) == keys[i];
                let empty1 = self.st.seen(b + 1) == 0.0;
                let older0 = self.st.age(b) <= self.st.age(b + 1);
                idx[i] = if take0 && own0[i] {
                    b
                } else if take1 || empty1 {
                    b + 1
                } else if older0 {
                    b
                } else {
                    b + 1
                };
            }
        } else {
            for i in 0..n {
                idx[i] = keys[i].rem_euclid(self.size as i64) as usize;
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| idx[i]);
        // Keep only the last occurrence of each slot.
        let mut keep = vec![true; n];
        for t in 0..n - 1 {
            if idx[order[t]] == idx[order[t + 1]] {
                keep[t] = false;
            }
        }
        let tick = self.st.tick;
        for t in 0..n {
            if !keep[t] {
                continue;
            }
            let i = order[t];
            let slot = idx[i];
            self.st.store_slot(
                slot,
                &rows[i * vw..(i + 1) * vw],
                keys[i],
                tick,
                positions[i],
            );
        }
        self.st.tick += 1;
    }
}

/// Inference-time thinking mode, matching `model/v6.py`'s `think_mode`.
///
/// `Naive` re-applies the whole block stack (`steps` passes), `Damped` takes
/// `steps` damped Euler sub-steps of the whole stack, and `DampedLayer` does
/// the same per layer inside the inclusive `[lo, hi]` window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ThinkMode {
    Off,
    Naive,
    Damped,
    DampedLayer,
}

/// A validated think configuration. `lo`/`hi` are already resolved against
/// the model's layer count: a caller's negative index means the Python v6
/// default (`lo = nblk // 4`, `hi = lo + max(1, nblk // 2) - 1`).
#[derive(Clone, Copy, Debug)]
pub struct ThinkCfg {
    pub mode: ThinkMode,
    pub steps: u32,
    pub anchor: f32,
    pub lo: usize,
    pub hi: usize,
}

impl ThinkCfg {
    pub fn off(layers: usize) -> ThinkCfg {
        let lo = layers / 4;
        ThinkCfg {
            mode: ThinkMode::Off,
            steps: 1,
            anchor: 0.0,
            lo,
            hi: lo + (layers / 2).max(1) - 1,
        }
    }
}

/// Resolve the C ABI's think arguments the way `model/v6.py` resolves
/// `think_mode`/`think_steps`/`think_anchor`/`think_lo`/`think_hi`.
///
/// `mode`: 0 off, 1 naive, 2 damped, 3 damped_layer. A negative `lo`/`hi`
/// selects the default. `steps >= 1` and `0 <= anchor <= 1` are required in
/// every mode, and `damped_layer` additionally needs `0 <= lo <= hi < layers`.
pub fn resolve_think(
    layers: usize,
    mode: i32,
    steps: u32,
    anchor: f32,
    lo: i32,
    hi: i32,
) -> Option<ThinkCfg> {
    let mode = match mode {
        0 => ThinkMode::Off,
        1 => ThinkMode::Naive,
        2 => ThinkMode::Damped,
        3 => ThinkMode::DampedLayer,
        _ => return None,
    };
    // NaN fails both bounds, which is the intended refusal.
    if steps < 1 || !(0.0..=1.0).contains(&anchor) {
        return None;
    }
    let lo = if lo < 0 { layers / 4 } else { lo as usize };
    let hi = if hi < 0 {
        lo + (layers / 2).max(1) - 1
    } else {
        hi as usize
    };
    if mode == ThinkMode::DampedLayer && !(lo <= hi && hi < layers) {
        return None;
    }
    Some(ThinkCfg {
        mode,
        steps,
        anchor,
        lo,
        hi,
    })
}

/// The mask a fresh handle starts with: every loaded optional feature on.
/// `features()` reports what was loaded; the mask says what is switched on.
pub fn default_active_features(
    pointer: bool,
    copy_gate: bool,
    index: bool,
    engram: bool,
    summaries: bool,
) -> u32 {
    FEATURE_THINK
        | if pointer { FEATURE_POINTER } else { 0 }
        | if copy_gate { FEATURE_COPY_GATE } else { 0 }
        | if index { FEATURE_INDEX } else { 0 }
        | if engram { FEATURE_ENGRAM } else { 0 }
        | if summaries { FEATURE_SUMMARIES } else { 0 }
}

/// Optional learned pointer head (`model/v6.py` `_head_biases`, pointer
/// branch). Weights stay f32 even under `REBAR_RS_F16`: they are O(d^2) and
/// the pointer path is already the optional, allocation-tolerant one.
struct Pointer {
    q: Vec<f32>,      // (d, d)
    k: Vec<f32>,      // (d, d)
    gate_w: Vec<f32>, // (1, d)
    gate_b: f32,
    temp: f32,
}

pub struct Block {
    n1: Vec<f32>,
    qkv: Vec<f32>,
    qkv_h: Option<Vec<u16>>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    rope_inv: Vec<f32>,
    sink_k: Vec<f32>,
    sink_v: Vec<f32>,
    out: Vec<f32>,
    out_h: Option<Vec<u16>>,
    n2: Vec<f32>,
    w1: Vec<f32>,
    w1_h: Option<Vec<u16>>,
    w2: Vec<f32>,
    w2_h: Option<Vec<u16>>,
    w3: Vec<f32>,
    w3_h: Option<Vec<u16>>,
    sq: Option<Vec<f32>>,
    sq_h: Option<Vec<u16>>,
    sg_w: Option<Vec<f32>>,
    sg_b: f32,
}

struct Pool {
    routers: Vec<Vec<f32>>,
    // transposes built at load for the grouped GEMM path:
    // w1t[e] is (2*half, d), w2t[e] is (d, half), row-major for matmat_rows.
    w1t: Vec<f32>,
    w1t_h: Option<Vec<u16>>,
    w2t: Vec<f32>,
    w2t_h: Option<Vec<u16>>,
    experts: usize,
    top_k: usize,
    half: usize,
}

struct Slow {
    gates: Vec<f32>,
    wq: Vec<f32>,
    wq_h: Option<Vec<u16>>,
    wk: Vec<f32>,
    wk_h: Option<Vec<u16>>,
    wv: Vec<f32>,
    wv_h: Option<Vec<u16>>,
    read_proj: Vec<f32>,
    read_proj_h: Option<Vec<u16>>,
    erase_w: Vec<f32>,
    erase_b: Vec<f32>,
    write_w: Vec<f32>,
    write_b: Vec<f32>,
    branch: usize,
    levels: usize,
}

pub struct State {
    t: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    n: usize,
    k0: usize,
    ring0: usize,
    bank: Vec<f32>,
    mems: Vec<Vec<f32>>,
    read_vec: Vec<f32>,
    tile_sums: Vec<Vec<f32>>,
    tile_n: usize,
    /// Pointer history: one key per past position (`ptr_ids.len() * d`
    /// floats, row-major) and the byte id at each past position. The Python
    /// stepper keeps the same list as `(k_cur, ids)` per call; flattening it
    /// is the same sequence and makes a snapshot one clone.
    ptr_keys: Vec<f32>,
    ptr_ids: Vec<u16>,
}

/// One unit of tile-parallel work. A closed enum instead of a boxed
/// closure, so no job is boxed: the prefill loops send these straight
/// through the pool's channel, tensors named by address because the
/// caller keeps them alive until the pool drains. (The completion
/// channel is still one allocation per dispatch.)
pub enum Job {
    Matmat {
        xt: usize,
        nt: usize,
        w: usize,
        out_n: usize,
        in_n: usize,
        out: usize,
        lo: usize,
        hi: usize,
    },
    Gemm {
        x: usize,
        nt: usize,
        w: usize,
        out_n: usize,
        in_n: usize,
        out: usize,
        lo: usize,
        cn: usize,
    },
    Attend {
        q: usize,
        kk: usize,
        vv: usize,
        sk: usize,
        sv: usize,
        bk: usize,
        bv: usize,
        out: usize,
        acc: usize,
        n: usize,
        h: usize,
        hd: usize,
        sinks: usize,
        cap: usize,
        cut: usize,
        nbank: usize,
        ring0: usize,
        scale: f32,
        j0: usize,
        nw: usize,
        items: usize,
        use_exp: bool,
    },
}

impl Job {
    fn run(self) {
        match self {
            Job::Matmat {
                xt,
                nt,
                w,
                out_n,
                in_n,
                out,
                lo,
                hi,
            } => {
                let xt = unsafe { std::slice::from_raw_parts(xt as *const f32, nt * in_n) };
                let w = unsafe { std::slice::from_raw_parts(w as *const f32, out_n * in_n) };
                unsafe { matmat_range(&xt, nt, &w, out_n, in_n, out as *mut f32, lo, hi) };
            }
            Job::Gemm {
                x,
                nt,
                w,
                out_n,
                in_n,
                out,
                lo,
                cn,
            } => {
                let x = unsafe { std::slice::from_raw_parts(x as *const f32, nt * in_n) };
                let w = unsafe { std::slice::from_raw_parts(w as *const f32, out_n * in_n) };
                unsafe { gemm_call(out as *mut f32, out_n, lo, cn, &x, nt, &w, in_n) };
            }
            Job::Attend {
                q,
                kk,
                vv,
                sk,
                sv,
                bk,
                bv,
                out,
                acc,
                n,
                h,
                hd,
                sinks,
                cap,
                cut,
                nbank,
                ring0,
                scale,
                j0,
                nw,
                items,
                use_exp,
            } => {
                let q = unsafe { std::slice::from_raw_parts(q as *const f32, n * h * hd) };
                let kk = unsafe { std::slice::from_raw_parts(kk as *const f32, n * h * hd) };
                let vv = unsafe { std::slice::from_raw_parts(vv as *const f32, n * h * hd) };
                let sk = unsafe { std::slice::from_raw_parts(sk as *const f32, h * sinks * hd) };
                let sv = unsafe { std::slice::from_raw_parts(sv as *const f32, h * sinks * hd) };
                let bk = unsafe { std::slice::from_raw_parts(bk as *const f32, h * cap * hd) };
                let bv = unsafe { std::slice::from_raw_parts(bv as *const f32, h * cap * hd) };
                let out = unsafe { std::slice::from_raw_parts_mut(out as *mut f32, n * h * hd) };
                let accv = unsafe { std::slice::from_raw_parts_mut(acc as *mut f32, hd) };
                let mut idx = j0;
                while idx < items {
                    let i = idx / h;
                    let hh = idx % h;
                    let qd = (i * h + hh) * hd;
                    attend_one(
                        &q[qd..qd + hd],
                        &kk,
                        &vv,
                        &sk[hh * sinks * hd..(hh + 1) * sinks * hd],
                        &sv[hh * sinks * hd..(hh + 1) * sinks * hd],
                        &bk[hh * cap * hd..(hh + 1) * cap * hd],
                        &bv[hh * cap * hd..(hh + 1) * cap * hd],
                        cut,
                        nbank,
                        ring0,
                        cap,
                        sinks,
                        hd,
                        h,
                        hh,
                        i,
                        scale,
                        use_exp,
                        accv,
                        &mut out[qd..qd + hd],
                    );
                    idx += nw;
                }
            }
        }
    }
}

/// Persistent worker pool for tile-parallel kernels (prefill GEMM
/// and attention items). Workers block on a shared receiver; jobs
/// are fire-and-wait via a completion channel. One pool per Decoder;
/// dropped with it (closing the channel lets workers exit).
/// NOTE: a spin-wake replacement was tried and measured slower
/// (spinners steal cores during serial sections); do not retry
/// without parking idle workers.
pub struct WorkerPool {
    tx: Option<std::sync::mpsc::SyncSender<(Job, std::sync::mpsc::Sender<bool>)>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    workers: usize,
}

impl WorkerPool {
    fn new_capped() -> Option<WorkerPool> {
        if std::env::var("RB_POOL").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let n = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(16);
        if n <= 1 {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Job, std::sync::mpsc::Sender<bool>)>(64);
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let mut handles = Vec::new();
        for _ in 0..n {
            let rx = rx.clone();
            handles.push(std::thread::spawn(move || loop {
                let job = {
                    let lock = rx.lock().unwrap();
                    lock.recv()
                };
                match job {
                    Ok((job, done)) => {
                        // A panicking kernel must not kill the worker: the
                        // pool would silently stop doing work for every
                        // later call. Report the panic to the waiter.
                        let ok =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.run()))
                                .is_ok();
                        let _ = done.send(ok);
                    }
                    Err(_) => break,
                }
            }));
        }
        Some(WorkerPool {
            tx: Some(tx),
            handles,
            workers: n,
        })
    }

    /// Send every job and wait for the pool to drain them. The iterator is
    /// consumed on the calling thread, so no job list is ever allocated.
    fn run_jobs<I: IntoIterator<Item = Job>>(&self, jobs: I) {
        let Some(tx) = &self.tx else { return };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<bool>();
        let mut n = 0usize;
        for job in jobs {
            if tx.send((job, done_tx.clone())).is_ok() {
                n += 1;
            }
        }
        drop(done_tx);
        let mut panicked = false;
        for _ in 0..n {
            match done_rx.recv() {
                Ok(ok) => panicked |= !ok,
                Err(_) => panicked = true,
            }
        }
        assert!(!panicked, "a worker job panicked");
    }

    fn workers(&self) -> usize {
        self.workers
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.tx.take();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Versioned container for [`SpecSnapshot::encode`]. A decode refuses any
/// other magic or version rather than reinterpreting an older layout.
pub const SNAPSHOT_MAGIC: &[u8; 4] = b"RBSS";
pub const SNAPSHOT_VERSION: u32 = 1;

#[derive(Clone)]
pub struct SpecSnapshot {
    t: usize,
    n: usize,
    /// The ring was saved whole, so the KV list covers every slot and can be
    /// written in physical order (the layout that lets branches share pages).
    ring_full: bool,
    cap: usize,
    hd: usize,
    k0: usize,
    ring0: usize,
    tile_n: usize,
    tile_sums: Vec<Vec<f32>>,
    read_vec: Vec<f32>,
    bank: Vec<f32>,
    mems: Option<Vec<Vec<f32>>>,
    kv: Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)>,
    ptr_keys: Vec<f32>,
    ptr_ids: Vec<u16>,
    copy: CopyState,
    eng_hist: Vec<u16>,
    /// The persistent index's mutable state, when the chunk may write it (or
    /// when this is a full snapshot).
    index: Option<IndexState>,
    idx_hist: Vec<u16>,
    idx_tile_keys: Vec<i64>,
    /// A position-mode store waiting for the next byte.
    idx_pending: Option<(i64, i64)>,
}


/// Inverse of [`SpecSnapshot::encode_kv`]: `(kv, ring_full, cap, hd)`. A
/// canonical full-ring entry decodes to one segment per head starting at
/// physical slot 0, which restore copies to the same places the segmented
/// form would have.
fn decode_kv(
    r: &mut codec::Reader,
) -> Option<(Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)>, bool, usize, usize)> {
    match r.u8()? {
        0 => {
            let n = r.usize()?;
            // Three widths plus two vector lengths at least.
            if n > r.remaining() / 40 {
                return None;
            }
            let mut kv = Vec::with_capacity(n);
            for _ in 0..n {
                let li = r.usize()?;
                let hh = r.usize()?;
                let p0 = r.usize()?;
                let ks = r.vec_f32()?;
                let vs = r.vec_f32()?;
                if ks.len() != vs.len() {
                    return None;
                }
                kv.push((li, hh, p0, ks, vs));
            }
            Some((kv, false, 0, 0))
        }
        1 => {
            let cap = r.usize()?;
            let hd = r.usize()?;
            let layers = r.usize()?;
            let heads = r.usize()?;
            if cap == 0 || hd == 0 || layers == 0 || heads == 0 {
                return None;
            }
            let slots = layers.checked_mul(heads)?.checked_mul(cap)?;
            if slots > r.remaining() / 8 {
                return None;
            }
            let mut kv = Vec::with_capacity(layers * heads);
            for li in 0..layers {
                for hh in 0..heads {
                    let ks = r.vec_f32()?;
                    let vs = r.vec_f32()?;
                    if ks.len() != cap * hd || vs.len() != cap * hd {
                        return None;
                    }
                    kv.push((li, hh, 0, ks, vs));
                }
            }
            Some((kv, true, cap, hd))
        }
        _ => None,
    }
}

impl SpecSnapshot {
    /// The absolute stream position this snapshot restores.
    pub fn position(&self) -> usize {
        self.t
    }

    /// Deterministic byte encoding of the whole snapshot: a fixed field
    /// order, little-endian widths and float bit patterns, with the copy
    /// index's hash table written in slot order. Encoding the same state
    /// twice gives the same bytes, which is what makes a page hash a content
    /// address.
    pub fn encode(&self) -> Vec<u8> {
        let mut w = codec::Writer::new();
        w.raw(SNAPSHOT_MAGIC);
        w.u32(SNAPSHOT_VERSION);
        w.usize(self.t);
        w.usize(self.n);
        w.usize(self.k0);
        w.usize(self.ring0);
        w.usize(self.tile_n);
        // The ring comes first so its pages line up between two snapshots of
        // the same prefix taken at different lengths: every field after it has
        // a length that grows with the stream and would shift the offsets.
        self.encode_kv(&mut w);
        w.vec_vec_f32(&self.tile_sums);
        w.vec_f32(&self.read_vec);
        w.vec_f32(&self.bank);
        w.opt_vec_vec_f32(self.mems.as_deref());
        w.vec_f32(&self.ptr_keys);
        w.vec_u16(&self.ptr_ids);
        let copy = self.copy.encode();
        w.usize(copy.len());
        w.raw(&copy);
        w.vec_u16(&self.eng_hist);
        match &self.index {
            None => w.u8(0),
            Some(ix) => {
                w.u8(1);
                let idx = ix.encode();
                w.usize(idx.len());
                w.raw(&idx);
            }
        }
        w.vec_u16(&self.idx_hist);
        w.vec_i64(&self.idx_tile_keys);
        match self.idx_pending {
            None => w.u8(0),
            Some((key, pos)) => {
                w.u8(1);
                w.i64(key);
                w.i64(pos);
            }
        }
        w.into_vec()
    }

    /// Inverse of [`SpecSnapshot::encode`]. `None` for a buffer that is
    /// truncated, has a bad magic or version, or carries a field that does not
    /// match its own length: a cache hit is only a hit when the bytes are the
    /// state they claim to be.
    pub fn decode(bytes: &[u8]) -> Option<SpecSnapshot> {
        let mut r = codec::Reader::new(bytes);
        if r.raw(4)? != SNAPSHOT_MAGIC {
            return None;
        }
        if r.u32()? != SNAPSHOT_VERSION {
            return None;
        }
        let t = r.usize()?;
        let n = r.usize()?;
        let k0 = r.usize()?;
        let ring0 = r.usize()?;
        let tile_n = r.usize()?;
        let (kv, ring_full, cap, hd) = decode_kv(&mut r)?;
        let tile_sums = r.vec_vec_f32()?;
        let read_vec = r.vec_f32()?;
        let bank = r.vec_f32()?;
        let mems = r.opt_vec_vec_f32()?;
        let ptr_keys = r.vec_f32()?;
        let ptr_ids = r.vec_u16()?;
        let copy_len = r.usize()?;
        let copy = CopyState::decode(r.raw(copy_len)?)?;
        let eng_hist = r.vec_u16()?;
        let index = match r.u8()? {
            0 => None,
            1 => {
                let len = r.usize()?;
                Some(IndexState::decode(r.raw(len)?)?)
            }
            _ => return None,
        };
        let idx_hist = r.vec_u16()?;
        let idx_tile_keys = r.vec_i64()?;
        let idx_pending = match r.u8()? {
            0 => None,
            1 => Some((r.i64()?, r.i64()?)),
            _ => return None,
        };
        if !r.done() {
            return None;
        }
        Some(SpecSnapshot {
            t,
            n,
            ring_full,
            cap,
            hd,
            k0,
            ring0,
            tile_n,
            tile_sums,
            read_vec,
            bank,
            mems,
            kv,
            ptr_keys,
            ptr_ids,
            copy,
            eng_hist,
            index,
            idx_hist,
            idx_tile_keys,
            idx_pending,
        })
    }

    /// Write the KV ring. A snapshot that covers the whole ring is written in
    /// physical slot order; anything else keeps its segment list, because
    /// restore is defined to copy the segments it was given and nothing else.
    fn encode_kv(&self, w: &mut codec::Writer) {
        if self.ring_full {
            // Physical slot order: the same slot sits at the same offset in
            // every snapshot of this model, whatever the ring rotation, so a
            // branch that grew a prefix shares the pages it did not rewrite.
            let layers = self.kv.iter().map(|e| e.0 + 1).max().unwrap_or(0);
            let heads = self.kv.iter().map(|e| e.1 + 1).max().unwrap_or(0);
            w.u8(1);
            w.usize(self.cap);
            w.usize(self.hd);
            w.usize(layers);
            w.usize(heads);
            for li in 0..layers {
                for hh in 0..heads {
                    let mut k = vec![0f32; self.cap * self.hd];
                    let mut v = vec![0f32; self.cap * self.hd];
                    for (l2, h2, p0, ks, vs) in &self.kv {
                        if *l2 == li && *h2 == hh {
                            let at = p0 * self.hd;
                            k[at..at + ks.len()].copy_from_slice(ks);
                            v[at..at + vs.len()].copy_from_slice(vs);
                        }
                    }
                    w.vec_f32(&k);
                    w.vec_f32(&v);
                }
            }
        } else {
            w.u8(0);
            w.usize(self.kv.len());
            for (li, hh, p0, ks, vs) in &self.kv {
                w.usize(*li);
                w.usize(*hh);
                w.usize(*p0);
                w.vec_f32(ks);
                w.vec_f32(vs);
            }
        }
    }

}

/// Reusable buffers for one step. Every vector is cleared and resized in
/// place, so a steady-state decode allocates nothing here: the capacity
/// earned by the first step (or by the largest prefill chunk) is kept for
/// the life of the decoder. Taken out of `Decoder` for the duration of a
/// step so the step can hold it mutably while it still borrows `self`.
#[derive(Default)]
struct Scratch {
    x: Vec<f32>,
    xn: Vec<f32>,
    qkv: Vec<f32>,
    q: Vec<f32>,
    kk: Vec<f32>,
    vv: Vec<f32>,
    att: Vec<f32>,
    sin_t: Vec<f32>,
    cos_t: Vec<f32>,
    acc: Vec<f32>,
    oall: Vec<f32>,
    qs_all: Vec<f32>,
    bank_sc: Vec<f32>,
    xm_all: Vec<f32>,
    h1_all: Vec<f32>,
    h3_all: Vec<f32>,
    o_all: Vec<f32>,
    sc_all: Vec<f32>,
    probs: Vec<f32>,
    order: Vec<usize>,
    groups: Vec<Vec<(usize, f32)>>,
    xg: Vec<f32>,
    h_all: Vec<f32>,
    a_all: Vec<f32>,
    o_grp: Vec<f32>,
    out_i: Vec<f32>,
    wof: Vec<f32>,
    xn_all: Vec<f32>,
    xl: Vec<f32>,
    attn_acc: Vec<f32>,
    // close_tile
    ct_means: Vec<Vec<f32>>,
    ct_zp: Vec<f32>,
    ct_z: Vec<f32>,
    ct_mix: Vec<f32>,
    ct_q: Vec<f32>,
    ct_k: Vec<f32>,
    ct_v: Vec<f32>,
    ct_mk: Vec<f32>,
    ct_erase: Vec<f32>,
    ct_write: Vec<f32>,
    ct_upd: Vec<f32>,
    ct_read: Vec<f32>,
    ct_rv: Vec<f32>,
    // compress_carry: one head's carried keys/values and the rewritten carry
    // for that head. Taken out of the scratch while all four are live, because
    // the rewrite reads the source and writes the result at the same time.
    ct_src_k: Vec<f32>,
    ct_src_v: Vec<f32>,
    ct_res_k: Vec<f32>,
    ct_res_v: Vec<f32>,
    // index retrieval: the projected table row.
    ix_proj: Vec<f32>,
    // index retrieval in byte/logit modes: one entry per call position.
    // ix_byte is the stored id (-1 = no contribution), ix_w the weight, and
    // ix_logit holds n * VOCAB values for logit mode.
    ix_byte: Vec<i64>,
    ix_w: Vec<f32>,
    ix_logit: Vec<f32>,
}

/// Resize in place and hand out the first `len` elements. Values are not
/// zeroed: every caller below writes what it reads, and an accumulator that
/// needs a zero start clears itself.
fn sized(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    buf.resize(len, 0.0);
    &mut buf[..len]
}

/// The identity permutation, so a stable sort breaks ties by token id the way
/// Python's `sorted(range(n), key=..., reverse=True)` does.
fn identity_order(buf: &mut Vec<usize>, len: usize) -> &mut [usize] {
    buf.resize(len, 0);
    for (i, v) in buf[..len].iter_mut().enumerate() {
        *v = i;
    }
    &mut buf[..len]
}

/// Per-section timings for one step, accumulated across think passes.
#[derive(Default)]
struct Segs {
    pre: std::time::Duration,
    attn: std::time::Duration,
    out: std::time::Duration,
    bank: std::time::Duration,
    ffn: std::time::Duration,
    pool: std::time::Duration,
}

pub struct Decoder {
    pub cfg: Cfg,
    emb: Vec<f32>,
    emb_h: Option<Vec<u16>>,
    norm: Vec<f32>,
    blocks: Vec<Block>,
    pool: Option<Pool>,
    slow: Option<Slow>,
    zp_w: Vec<f32>,
    g_bank: f32,
    g_moe: f32,
    g_slow: f32,
    g_zp: f32,
    /// Bit mask of components to skip, for bisecting a parity difference:
    /// 1 pool, 2 mlp, 4 bank, 8 slow. Zero in every real run.
    skip: u32,
    pub debug: bool,
    rope_shared: bool,
    pub trace: Vec<(String, Vec<f32>)>,
    pub st: State,
    exec: Option<WorkerPool>,
    /// Environment read once at load instead of once per step. Tests that
    /// exercise a switch must set the variable before opening the decoder.
    profile: bool,
    gemm: bool,
    pool_group: bool,
    noexp: bool,
    think: ThinkCfg,
    /// Active optional-feature mask (bits >= 256). `features()` reports what
    /// the handle *can* do; this reports what the caller turned on.
    active_features: u32,
    ptr: Option<Pointer>,
    /// Narration telemetry from the last traced call: three f32 per
    /// position the pointer block processed (copy weight, source position,
    /// source mass). Filled only while `trace_pick` is set, so the ordinary
    /// path pays one branch per position rather than a record per byte.
    pub pick_trace: Vec<f32>,
    trace_pick: bool,
    /// Copy gate weights, when the dump carries them (`model/v7.py`).
    copy_gate: Option<CopyGate>,
    /// The streaming index and byte history the copy gate reads. Session
    /// state: reset clears it, a snapshot carries it.
    copy_state: CopyState,
    /// Hashed n-gram prior weights, when the dump carries them.
    engram: Option<Engram>,
    /// Residual engram weights (`model/engram.py`), when the dump carries
    /// them: the same feature bit as the additive prior above, but added to
    /// the input embeddings instead of the logits. A dump may carry one
    /// variant, never both.
    res_engram: Option<ResidualEngram>,
    /// The last few bytes the engram read: the longest order is 4, so four
    /// ids always contain every history a position can reach. The residual
    /// variant keeps only the current tile's bytes here and empties it at a
    /// tile boundary; the two variants never load together.
    eng_hist: Vec<u16>,
    /// The learned carry compressor, when the dump carries one.
    summary: Option<SummaryConv>,
    /// The persistent index, when the dump carries both its projections and
    /// its table.
    index: Option<PersistentIndex>,
    scratch: Scratch,
}

/// Whether this processor can do this arithmetic eight lanes at a time. Asked
/// once per process: `is_x86_feature_detected!` keeps its own cache, and the
/// answer cannot change under a running one.
#[cfg(target_arch = "x86_64")]
#[inline]
fn lanes() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static HAVE: AtomicU8 = AtomicU8::new(0);
    let seen = HAVE.load(Ordering::Relaxed);
    if seen != 0 {
        return seen == 1;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    HAVE.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
    ok
}

#[inline]
fn dot(a: &[f32], b: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        // SAFETY: `lanes` asked this processor, and the answer is cached.
        return unsafe { dot_avx2(a, b, n) };
    }
    dot_scalar(a, b, n)
}

/// Σ a[i]·b[i] four wide in f64: the fallback for a processor without the wide
/// instructions, and the reference the wide path is checked against.
fn dot_scalar(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut acc = 0f64;
    let mut i = 0usize;
    while i + 4 <= n {
        acc += (a[i] as f64) * (b[i] as f64)
            + (a[i + 1] as f64) * (b[i + 1] as f64)
            + (a[i + 2] as f64) * (b[i + 2] as f64)
            + (a[i + 3] as f64) * (b[i + 3] as f64);
        i += 4;
    }
    while i < n {
        acc += (a[i] as f64) * (b[i] as f64);
        i += 1;
    }
    acc as f32
}

/// Σ a[i]·b[i] eight lanes at a time. Four accumulators because an FMA's result
/// is not readable for four cycles while the unit can start one every half
/// cycle, so a single chain spends most of its time waiting on itself.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_avx2(a: &[f32], b: &[f32], n: usize) -> f32 {
    use core::arch::x86_64::*;
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0usize;
    while i + 32 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
        a1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            a1,
        );
        a2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
            a2,
        );
        a3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
            a3,
        );
        i += 32;
    }
    while i + 8 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
        i += 8;
    }
    let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    let mut acc = _mm_cvtss_f32(q);
    while i < n {
        acc += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    acc
}

/// out[i] += a·b[i], eight lanes at a time where the processor has them. The
/// accumulations this stands in for (a residual, an attention weighted sum, an
/// expert's weighted output) were the other half of the profile.
#[inline]
fn axpy(a: f32, b: &[f32], out: &mut [f32]) {
    let n = b.len().min(out.len());
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        // SAFETY: `lanes` asked this processor; the pointers are two distinct
        // buffers, `out` mutable for n elements.
        unsafe { axpy_avx2(a, b.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    for i in 0..n {
        out[i] += a * b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(a: f32, b: *const f32, out: *mut f32, n: usize) {
    use core::arch::x86_64::*;
    let va = _mm256_set1_ps(a);
    let mut i = 0usize;
    while i + 8 <= n {
        let bv = _mm256_loadu_ps(b.add(i));
        let ov = _mm256_loadu_ps(out.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(va, bv, ov));
        i += 8;
    }
    while i < n {
        *out.add(i) += a * *b.add(i);
        i += 1;
    }
}

/// out = x @ wᵀ for w laid out (out_n, in_n).
///
/// `wh` is the same matrix narrowed to f16 (REBAR_RS_F16=1). Decode is
/// bandwidth-bound on these weights - 12.37 MB re-read per generated byte -
/// so halving their size is the one change that moves the wall. The
/// arithmetic stays f32: each eight-wide chunk is widened by `cvtph2ps`
/// before the FMA.
fn matvec(x: &[f32], w: &[f32], wh: Option<&[u16]>, out_n: usize, in_n: usize, out: &mut [f32]) {
    assert!(
        out_n == 0 || !w.is_empty() || wh.is_some(),
        "matvec has neither f32 nor f16 weights"
    );
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        if let Some(h) = wh {
            if std::is_x86_feature_detected!("f16c") {
                // SAFETY: `lanes` asked this processor, and f16c was asked too.
                unsafe { matvec_f16_avx2(x, h, out_n, in_n, out) };
                return;
            }
        }
        if !w.is_empty() {
            // SAFETY: `lanes` asked this processor, and the answer is cached.
            unsafe { matvec_avx2(x, w, out_n, in_n, out) };
            return;
        }
    }
    // A half-only matrix (REBAR_RS_F16 drops the f32 copy) on a processor
    // without f16c: widen scalars rather than index the empty f32 slice.
    if let Some(h) = wh {
        if w.is_empty() {
            for j in 0..out_n {
                let mut acc = 0f64;
                for k in 0..in_n {
                    acc += (x[k] as f64) * (f16_bits_to_f32(h[j * in_n + k]) as f64);
                }
                out[j] = acc as f32;
            }
            return;
        }
    }
    for j in 0..out_n {
        out[j] = dot_scalar(x, &w[j * in_n..j * in_n + in_n], in_n);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_avx2(x: &[f32], w: &[f32], out_n: usize, in_n: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    // Four output rows share each x load: 4 accumulators over k, one
    // x ymm load per 8-wide k-chunk feeds all four rows.
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add(j * in_n + k)), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 1) * in_n + k)), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 2) * in_n + k)), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 3) * in_n + k)), a3);
            k += 8;
        }
        let hsum = |a: std::arch::x86_64::__m256| -> f32 {
            let hi = _mm256_extractf128_ps(a, 1);
            let lo = _mm256_castps256_ps128(a);
            let q = _mm_add_ps(lo, hi);
            let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
            let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
            _mm_cvtss_f32(q)
        };
        let k_tail = k;
        let finish = |acc: std::arch::x86_64::__m256, row: usize| -> f32 {
            let mut s = hsum(acc);
            let mut kk = k_tail;
            while kk < in_n {
                s += x[kk] * w[row * in_n + kk];
                kk += 1;
            }
            s
        };
        out[j] = finish(a0, j);
        out[j + 1] = finish(a1, j + 1);
        out[j + 2] = finish(a2, j + 2);
        out[j + 3] = finish(a3, j + 3);
        j += 4;
    }
    while j < out_n {
        out[j] = dot_avx2(x, &w[j * in_n..j * in_n + in_n], in_n);
        j += 1;
    }
}

/// f16 weights, f32 arithmetic: eight half-precision weights are widened per
/// load, so the same matrix costs half the bytes on the wire. Same four rows
/// per `x` load as `matvec_avx2`, so the two kernels differ only in the width
/// of what they fetch.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_f16_avx2(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(
                xv,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    w.as_ptr().add(j * in_n + k) as *const __m128i
                )),
                a0,
            );
            a1 = _mm256_fmadd_ps(
                xv,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    w.as_ptr().add((j + 1) * in_n + k) as *const __m128i
                )),
                a1,
            );
            a2 = _mm256_fmadd_ps(
                xv,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    w.as_ptr().add((j + 2) * in_n + k) as *const __m128i
                )),
                a2,
            );
            a3 = _mm256_fmadd_ps(
                xv,
                _mm256_cvtph_ps(_mm_loadu_si128(
                    w.as_ptr().add((j + 3) * in_n + k) as *const __m128i
                )),
                a3,
            );
            k += 8;
        }
        let mut s0 = hsum256(a0);
        let mut s1 = hsum256(a1);
        let mut s2 = hsum256(a2);
        let mut s3 = hsum256(a3);
        let mut kk = k;
        while kk < in_n {
            let xv = *x.get_unchecked(kk);
            s0 += xv * f16_bits_to_f32(*w.get_unchecked(j * in_n + kk));
            s1 += xv * f16_bits_to_f32(*w.get_unchecked((j + 1) * in_n + kk));
            s2 += xv * f16_bits_to_f32(*w.get_unchecked((j + 2) * in_n + kk));
            s3 += xv * f16_bits_to_f32(*w.get_unchecked((j + 3) * in_n + kk));
            kk += 1;
        }
        *out.get_unchecked_mut(j) = s0;
        *out.get_unchecked_mut(j + 1) = s1;
        *out.get_unchecked_mut(j + 2) = s2;
        *out.get_unchecked_mut(j + 3) = s3;
        j += 4;
    }
    while j < out_n {
        let mut s = 0f32;
        for k in 0..in_n {
            s += *x.get_unchecked(k) * f16_bits_to_f32(*w.get_unchecked(j * in_n + k));
        }
        *out.get_unchecked_mut(j) = s;
        j += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn hsum256(a: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(a, 1);
    let lo = _mm256_castps256_ps128(a);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    _mm_cvtss_f32(q)
}

/// Narrow a weight matrix to f16 bits: half the bytes, the same values to
/// about 1e-3 relative. Built once at load, only when REBAR_RS_F16=1.
pub fn to_half(v: &[f32]) -> Vec<u16> {
    let mut out = vec![0u16; v.len()];
    #[cfg(target_arch = "x86_64")]
    // The wide conversion loads and converts eight lanes with AVX registers,
    // so AVX is required as well as F16C; F16C alone is not a guarantee that
    // the 256-bit form is available.
    if std::is_x86_feature_detected!("f16c") && std::is_x86_feature_detected!("avx") {
        // SAFETY: f16c and avx were asked.
        unsafe { to_half_f16c(v, &mut out) };
        return out;
    }
    for (o, &f) in out.iter_mut().zip(v.iter()) {
        *o = f32_to_f16_bits(f);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn to_half_f16c(v: &[f32], out: &mut [u16]) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= v.len() {
        let s = _mm256_loadu_ps(v.as_ptr().add(i));
        let h = _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(s);
        _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < v.len() {
        out[i] = f32_to_f16_bits(v[i]);
        i += 1;
    }
}

/// Scalar f32 -> f16 bits, round to nearest even, for the tail of a row and
/// for processors without f16c.
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut e = 127i32 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

fn f32_to_f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        // Subnormal halves are below the resolution this model needs; flush
        // rather than emit a wrong value.
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    // Round to nearest, ties to even: the 13 dropped mantissa bits are the
    // remainder, and a tie only rounds up when the kept LSB is odd. Always
    // adding half an ulp (the obvious version) rounds every tie away from
    // zero, which is one ulp off half the time.
    let rest = man & 0x1fff;
    let mut kept = man >> 13;
    if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        kept += 1;
    }
    if kept >= 0x400 {
        return sign | (((exp + 1) as u16) << 10);
    }
    sign | ((exp as u16) << 10) | kept as u16
}

/// out[t * out_n + o] = sum_k x[t * in_n + k] * w[o * in_n + k] for a
/// tile of nt tokens. Weights stream once per tile (not per token):
/// activations transpose to (in_n, nt) so the inner loop runs over
/// tokens with a broadcast weight scalar. nt == 1 keeps the matvec
/// path (decode steps are single-token; the transpose would only
/// add overhead). nt >= 16 splits output rows across the pool.
fn matmat_rows(
    x: &[f32],
    nt: usize,
    w: &[f32],
    wh: Option<&[u16]>,
    out_n: usize,
    in_n: usize,
    out: &mut [f32],
    pool: Option<&WorkerPool>,
    use_gemm: bool,
) {
    assert!(
        out_n == 0 || !w.is_empty() || wh.is_some(),
        "matmat_rows has neither f32 nor f16 weights"
    );
    if nt == 1 {
        matvec(x, w, wh, out_n, in_n, out);
        return;
    }
    // A decoder loaded with REBAR_RS_F16 may keep only the half copy, and some
    // matrices (the embedding, `sq`) keep both. The batched kernels below are
    // f32-only, so walk the rows through the same `matvec` decode uses: that
    // picks the half kernel whenever `wh` is present and the processor can
    // widen it, and it keeps a prefill row numerically identical to a
    // single-token row instead of silently reading an empty f32 slice.
    // About 1.5x slower than the gemm batch path, which is the price of the
    // 12.3 MB of resident memory the f32 copy would need.
    if let Some(h) = wh {
        for i in 0..nt {
            matvec(
                &x[i * in_n..(i + 1) * in_n],
                w,
                Some(h),
                out_n,
                in_n,
                &mut out[i * out_n..(i + 1) * out_n],
            );
        }
        return;
    }
    if use_gemm {
        gemm_rows(x, nt, w, out_n, in_n, out, pool);
        return;
    }
    // Reused transpose scratch: allocating + zeroing per call cost more
    // than the transpose itself at these sizes.
    thread_local! {
        static XT_SCRATCH: std::cell::RefCell<Vec<f32>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    XT_SCRATCH.with(|c| {
        let mut buf = c.borrow_mut();
        buf.clear();
        buf.resize(in_n * nt, 0.0);
        for t in 0..nt {
            for k in 0..in_n {
                buf[k * nt + t] = x[t * in_n + k];
            }
        }
        if let Some(pool) = pool {
            if nt >= 16 && out_n >= 32 && pool.workers() > 1 {
                // The jobs only read the transpose and write disjoint output
                // rows; the borrow stays here until the pool drains, so no
                // Arc or job boxes are needed.
                let xt_ptr = buf.as_ptr() as usize;
                let w_ptr = w.as_ptr() as usize;
                let out_ptr = out.as_mut_ptr() as usize;
                let nw = pool.workers();
                let span = out_n.div_ceil(nw);
                pool.run_jobs((0..nw).filter_map(move |j| {
                    let o = j * span;
                    if o >= out_n {
                        return None;
                    }
                    Some(Job::Matmat {
                        xt: xt_ptr,
                        nt,
                        w: w_ptr,
                        out_n,
                        in_n,
                        out: out_ptr,
                        lo: o,
                        hi: (o + span).min(out_n),
                    })
                }));
                return;
            }
        }
        unsafe { matmat_range(&buf, nt, w, out_n, in_n, out.as_mut_ptr(), 0, out_n) };
    });
}

/// GEMM-backed matmat via the `gemm` crate (packed, cache-blocked
/// kernels): C[t][o] = sum_k x[t*in_n+k] * w[o*in_n+k]. The hand
/// kernel below re-reads the transposed activations once per 4-row
/// block and measured bandwidth-bound (flat scaling 4->16 cores);
/// gemm packs panels under its own blocking. RB_GEMM=0 falls back.
fn gemm_rows(
    x: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out: &mut [f32],
    pool: Option<&WorkerPool>,
) {
    if let Some(pool) = pool {
        if nt >= 16 && out_n >= 32 && pool.workers() > 1 {
            let x_ptr = x.as_ptr() as usize;
            let w_ptr = w.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            let nw = pool.workers();
            let span = out_n.div_ceil(nw);
            pool.run_jobs((0..nw).filter_map(move |j| {
                let o = j * span;
                if o >= out_n {
                    return None;
                }
                Some(Job::Gemm {
                    x: x_ptr,
                    nt,
                    w: w_ptr,
                    out_n,
                    in_n,
                    out: out_ptr,
                    lo: o,
                    cn: (o + span).min(out_n) - o,
                })
            }));
            return;
        }
    }
    unsafe { gemm_call(out.as_mut_ptr(), out_n, 0, out_n, x, nt, w, in_n) };
}

unsafe fn gemm_call(
    dst: *mut f32,
    out_n: usize,
    lo: usize,
    cn: usize,
    x: &[f32],
    nt: usize,
    w: &[f32],
    in_n: usize,
) {
    // dst (nt x out_n) row-major submatrix cols [lo, lo+cn): cs=1, rs=out_n
    // lhs A = x (nt x in_n) row-major: cs=1, rs=in_n
    // rhs B[k][o] = w[o][k]: row (k) stride 1, col (o) stride in_n
    gemm::gemm(
        nt,
        cn,
        in_n,
        dst.add(lo),
        1,
        out_n as isize,
        false,
        x.as_ptr(),
        1,
        in_n as isize,
        w.as_ptr().add(lo * in_n),
        in_n as isize,
        1,
        // gemm 0.19: alpha scales the old dst (zeroed when
        // read_dst=false), beta scales A*B. Not BLAS order.
        0.0,
        1.0,
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

unsafe fn matmat_range(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        matmat_range_avx2(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi);
        return;
    }
    matmat_range_scalar(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi);
}

unsafe fn matmat_range_scalar(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    let mut acc = [0f32; 64];
    for o in o_lo..o_hi {
        acc[..nt].fill(0.0);
        let wrow = &w[o * in_n..o * in_n + in_n];
        for k in 0..in_n {
            let wv = wrow[k];
            let xcol = &xt[k * nt..k * nt + nt];
            for t in 0..nt {
                acc[t] += wv * xcol[t];
            }
        }
        for t in 0..nt {
            *out_ptr.add(t * out_n + o) = acc[t];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmat_row_tail(
    xt: &[f32],
    nt: usize,
    wrow: &[f32],
    out_n: usize,
    out_ptr: *mut f32,
    o: usize,
    t_lo: usize,
) {
    use std::arch::x86_64::*;
    let in_n = wrow.len();
    let mut acc = [0f32; 64];
    acc[t_lo..nt].fill(0.0);
    for k in 0..in_n {
        let wv = _mm256_set1_ps(wrow[k]);
        let xcol = xt.as_ptr().add(k * nt);
        let mut t = t_lo;
        while t + 8 <= nt {
            let xv = _mm256_loadu_ps(xcol.add(t));
            let av = _mm256_loadu_ps(acc.as_ptr().add(t));
            _mm256_storeu_ps(acc.as_mut_ptr().add(t), _mm256_fmadd_ps(wv, xv, av));
            t += 8;
        }
        while t < nt {
            acc[t] += wrow[k] * xt[k * nt + t];
            t += 1;
        }
    }
    for t in t_lo..nt {
        *out_ptr.add(t * out_n + o) = acc[t];
    }
}

/// Register-blocked kernel: 4 output rows x 16 tokens with eight ymm
/// accumulators held across the whole k loop (the memory-resident
/// accumulator version spent a load+store per FMA). Tails fall back
/// to the per-row loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmat_range_avx2(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    use std::arch::x86_64::*;
    let mut o = o_lo;
    while o + 4 <= o_hi {
        let mut t = 0usize;
        while t + 16 <= nt {
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = a00;
            let mut a10 = a00;
            let mut a11 = a00;
            let mut a20 = a00;
            let mut a21 = a00;
            let mut a30 = a00;
            let mut a31 = a00;
            for k in 0..in_n {
                let xp = xt.as_ptr().add(k * nt + t);
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let w0 = _mm256_set1_ps(*w.as_ptr().add(o * in_n + k));
                let w1 = _mm256_set1_ps(*w.as_ptr().add((o + 1) * in_n + k));
                let w2 = _mm256_set1_ps(*w.as_ptr().add((o + 2) * in_n + k));
                let w3 = _mm256_set1_ps(*w.as_ptr().add((o + 3) * in_n + k));
                a00 = _mm256_fmadd_ps(w0, x0, a00);
                a01 = _mm256_fmadd_ps(w0, x1, a01);
                a10 = _mm256_fmadd_ps(w1, x0, a10);
                a11 = _mm256_fmadd_ps(w1, x1, a11);
                a20 = _mm256_fmadd_ps(w2, x0, a20);
                a21 = _mm256_fmadd_ps(w2, x1, a21);
                a30 = _mm256_fmadd_ps(w3, x0, a30);
                a31 = _mm256_fmadd_ps(w3, x1, a31);
            }
            let mut tmp = [0f32; 16];
            for (r, accs) in [(a00, a01), (a10, a11), (a20, a21), (a30, a31)]
                .into_iter()
                .enumerate()
            {
                _mm256_storeu_ps(tmp.as_mut_ptr(), accs.0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), accs.1);
                for tt in 0..16 {
                    *out_ptr.add((t + tt) * out_n + o + r) = tmp[tt];
                }
            }
            t += 16;
        }
        for r in 0..4 {
            matmat_row_tail(
                xt,
                nt,
                &w[(o + r) * in_n..(o + r + 1) * in_n],
                out_n,
                out_ptr,
                o + r,
                t,
            );
        }
        o += 4;
    }
    while o < o_hi {
        matmat_row_tail(xt, nt, &w[o * in_n..(o + 1) * in_n], out_n, out_ptr, o, 0);
        o += 1;
    }
}

fn rmsnorm_row(x: &[f32], w: &[f32], out: &mut [f32], n: usize, eps: f32) {
    let mut ss = 0f64;
    for i in 0..n {
        ss += (x[i] as f64) * (x[i] as f64);
    }
    let mean = (ss / n as f64) as f32;
    let r = 1.0f32 / (mean + eps).sqrt();
    for i in 0..n {
        out[i] = w[i] * x[i] * r;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn exp256_ps(x_in: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(x_in, _mm256_set1_ps(-87.0));
    let k = _mm256_floor_ps(_mm256_add_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634)),
        _mm256_set1_ps(0.5),
    ));
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.6931471805599453), x);
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 720.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let ki = _mm256_cvtps_epi32(k);
    let bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn softmax_exp_avx2(s: &mut [f32], m: f32) {
    use std::arch::x86_64::*;
    let mv = _mm256_set1_ps(m);
    let mut i = 0usize;
    while i + 8 <= s.len() {
        let v = _mm256_loadu_ps(s.as_ptr().add(i));
        let e = exp256_ps(_mm256_sub_ps(v, mv));
        _mm256_storeu_ps(s.as_mut_ptr().add(i), e);
        i += 8;
    }
    while i < s.len() {
        s[i] = (s[i] - m).exp();
        i += 1;
    }
}

/// a[i] = silu(a[i]) * y[i] in place. Scalar libm exp per element
/// dominated the expert/FFN sections (~100M calls at 8K tokens);
/// the AVX2 path reuses the softmax polynomial exp.
fn silu_mul(a: &mut [f32], y: &[f32], use_exp: bool) {
    #[cfg(target_arch = "x86_64")]
    if lanes() && use_exp {
        unsafe { silu_mul_avx2(a, y) };
        return;
    }
    for i in 0..a.len() {
        a[i] = silu(a[i]) * y[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn silu_mul_avx2(a: &mut [f32], y: &[f32]) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(87.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= a.len() {
        let xv = _mm256_loadu_ps(a.as_ptr().add(i));
        let neg = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(zero, xv), lo), hi);
        let e = exp256_ps(neg);
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        let r = _mm256_mul_ps(_mm256_mul_ps(xv, sig), _mm256_loadu_ps(y.as_ptr().add(i)));
        _mm256_storeu_ps(a.as_mut_ptr().add(i), r);
        i += 8;
    }
    while i < a.len() {
        a[i] = silu(a[i]) * y[i];
        i += 1;
    }
}

fn softmax_inplace(s: &mut [f32], use_exp: bool) {
    let mut m = f32::NEG_INFINITY;
    for &v in s.iter() {
        if v > m {
            m = v;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if lanes() && use_exp {
        unsafe { softmax_exp_avx2(s, m) };
        let sum: f64 = s.iter().map(|&v| v as f64).sum();
        for v in s.iter_mut() {
            *v = (*v as f64 / sum) as f32;
        }
        return;
    }
    let mut sum = 0f64;
    for v in s.iter_mut() {
        let e = ((*v - m) as f64).exp();
        *v = e as f32;
        sum += e;
    }
    for v in s.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    (1.0f64 / (1.0 + (-(x as f64)).exp())) as f32
}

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
fn conv_summaries(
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
fn pool_summaries(body: &[f32], hd: usize, len: usize, rate: usize, take: usize, out: &mut [f32]) {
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
fn normalize_row(v: &mut [f32]) {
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
fn silu(x: f32) -> f32 {
    (x as f64 / (1.0 + (-(x as f64)).exp())) as f32
}

/// Greedy pick from one logits row, with an optional 0/1 mask.
///
/// Ties keep the first maximum, matching Python's `max`/`argmax` (`>` rather
/// than `>=`). The probability is the log-softmax of the row over the allowed
/// entries, computed in f64 and written so `+inf` never turns into `NaN`:
/// one infinite maximum gets probability 1 (log 0), several share the
/// infinite mass and are also reported as 0, and an all `-inf` row reports
/// `-inf`.
pub fn pick_token(logits: &[f32], mask: Option<&[u8]>) -> (usize, f32) {
    let allowed = |i: usize| mask.map_or(true, |m| m.get(i).copied().unwrap_or(0) != 0);
    let mut best = usize::MAX;
    let mut bv = f32::NEG_INFINITY;
    for i in 0..logits.len() {
        if allowed(i) && (best == usize::MAX || logits[i] > bv) {
            best = i;
            bv = logits[i];
        }
    }
    if best == usize::MAX {
        return (0, f32::NEG_INFINITY);
    }
    let mut m = f32::NEG_INFINITY;
    for i in 0..logits.len() {
        if allowed(i) && logits[i] > m {
            m = logits[i];
        }
    }
    let lp = if m == f32::INFINITY {
        if bv == f32::INFINITY {
            0.0
        } else {
            f32::NEG_INFINITY
        }
    } else if m == f32::NEG_INFINITY {
        f32::NEG_INFINITY
    } else {
        let mut sum = 0f64;
        for i in 0..logits.len() {
            if allowed(i) {
                sum += ((logits[i] - m) as f64).exp();
            }
        }
        (-sum.ln()) as f32
    };
    (best, lp)
}

fn rope_with(x: &mut [f32], sin: &[f32], cos: &[f32], hd: usize) {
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
unsafe fn block_dot32(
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
unsafe fn block_upd32(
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
unsafe fn attend_hd32(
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
fn attend_one(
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

impl Decoder {
    pub fn load(path: &str) -> Result<Decoder, String> {
        let f16_mode = std::env::var("REBAR_RS_F16")
            .map(|v| v == "1" || v == "true")
            .unwrap_or(false);
        Decoder::load_with(path, f16_mode)
    }

    /// `load` with the f16 choice explicit. The environment is process-wide
    /// and tests run in parallel, so a test that compares the two precisions
    /// calls this instead of setting `REBAR_RS_F16`.
    fn load_with(path: &str, f16_mode: bool) -> Result<Decoder, String> {
        let mut w = Weights::load(path)?;
        let d = w.find("emb.weight").map(|t| t.dims[1]).ok_or("no emb")?;
        let vocab = w.find("emb.weight").map(|t| t.dims[0]).ok_or("no emb")?;
        if vocab != VOCAB {
            return Err(format!("vocabulary is {vocab}, expected {VOCAB}"));
        }
        // Everything `find` is asked for later, before the tensors that back
        // it get moved out below.
        let ffn = w
            .find("blocks.0.mlp.w1.weight")
            .map(|t| t.dims[0])
            .ok_or("no w1")?;
        // Tensors are moved, not copied: copying them left the parsed dump
        // and the decoder's own weights alive together, which was the peak.
        let emb = w.take_owned("emb.weight");
        let emb_h = if f16_mode { Some(to_half(&emb)) } else { None };
        let mut blocks = Vec::new();
        let mut li = 0;
        while w.has(&format!("blocks.{li}.qkv.weight")) {
            let p = format!("blocks.{li}");
            let exact = w.has(&format!("{p}.sq.weight"));
            let mut b = Block {
                n1: w.need(&format!("{p}.n1.weight")),
                qkv: w.take_owned(&format!("{p}.qkv.weight")),
                qkv_h: None,
                q_norm: w.need(&format!("{p}.q_norm.weight")),
                k_norm: w.need(&format!("{p}.k_norm.weight")),
                rope_inv: w.need(&format!("{p}.rope.inv")),
                sink_k: w.need(&format!("{p}.sink_k")),
                sink_v: w.need(&format!("{p}.sink_v")),
                out: w.take_owned(&format!("{p}.out.weight")),
                out_h: None,
                n2: w.need(&format!("{p}.n2.weight")),
                w1: w.take_owned(&format!("{p}.mlp.w1.weight")),
                w1_h: None,
                w2: w.take_owned(&format!("{p}.mlp.w2.weight")),
                w2_h: None,
                w3: w.take_owned(&format!("{p}.mlp.w3.weight")),
                w3_h: None,
                sq: if exact {
                    Some(w.need(&format!("{p}.sq.weight")))
                } else {
                    None
                },
                sq_h: None,
                sg_w: if exact {
                    Some(w.need(&format!("{p}.sg.weight")))
                } else {
                    None
                },
                sg_b: if exact {
                    w.scalar(&format!("{p}.sg.bias"))
                } else {
                    0.0
                },
            };
            if f16_mode {
                b.qkv_h = Some(to_half(&b.qkv));
                b.out_h = Some(to_half(&b.out));
                b.w1_h = Some(to_half(&b.w1));
                b.w2_h = Some(to_half(&b.w2));
                b.w3_h = Some(to_half(&b.w3));
                // Keep one representation, not two: these are the bytes that
                // decode actually reads, so the f32 copy is dead weight.
                b.qkv = Vec::new();
                b.out = Vec::new();
                b.w1 = Vec::new();
                b.w2 = Vec::new();
                b.w3 = Vec::new();
                b.sq_h = b.sq.as_ref().map(|sq| to_half(sq));
            }
            blocks.push(b);
            li += 1;
        }
        if blocks.is_empty() {
            return Err("no blocks".into());
        }
        let layers = blocks.len();
        let sink_dims = w
            .find("blocks.0.sink_k")
            .map(|t| t.dims.clone())
            .ok_or("no sink_k")?;
        let heads = sink_dims[0];
        let sinks = sink_dims[1];
        let hd = sink_dims[2];
        if heads * hd != d {
            return Err(format!("{heads} heads of {hd} do not make {d}"));
        }
        let pool = if w.has("pool.w1") {
            let pw1_dims = w.find("pool.w1").unwrap().dims.clone();
            let pw2_dims = w.find("pool.w2").unwrap().dims.clone();
            let experts = pw1_dims[0];
            let half = pw1_dims[2] / 2;
            if pw2_dims[1] != half {
                return Err("pool halves disagree".into());
            }
            let mut routers = Vec::new();
            for l in 0..layers {
                routers.push(w.need(&format!("pool.routers.{l}.weight")));
            }
            // In f16 mode the transpose is written straight to halves: building
            // the f32 transpose first meant the source, the transpose and the
            // halves were all alive, which was most of the load-time peak.
            let d_in = pw1_dims[1];
            let pw1 = w.take_owned("pool.w1");
            let mut w1t = Vec::new();
            let mut w1t_h: Option<Vec<u16>> = None;
            if f16_mode {
                let mut h = vec![0u16; pw1.len()];
                for e in 0..experts {
                    for k in 0..d_in {
                        for o in 0..2 * half {
                            h[e * d_in * 2 * half + o * d_in + k] =
                                f32_to_f16_bits(pw1[e * d_in * 2 * half + k * 2 * half + o]);
                        }
                    }
                }
                w1t_h = Some(h);
            } else {
                w1t = vec![0f32; pw1.len()];
                for e in 0..experts {
                    for k in 0..d_in {
                        for o in 0..2 * half {
                            w1t[e * d_in * 2 * half + o * d_in + k] =
                                pw1[e * d_in * 2 * half + k * 2 * half + o];
                        }
                    }
                }
            }
            drop(pw1);
            let d_out = pw2_dims[2];
            let pw2 = w.take_owned("pool.w2");
            let mut w2t = Vec::new();
            let mut w2t_h: Option<Vec<u16>> = None;
            if f16_mode {
                let mut h = vec![0u16; pw2.len()];
                for e in 0..experts {
                    for ii in 0..half {
                        for j in 0..d_out {
                            h[e * half * d_out + j * half + ii] =
                                f32_to_f16_bits(pw2[e * half * d_out + ii * d_out + j]);
                        }
                    }
                }
                w2t_h = Some(h);
            } else {
                w2t = vec![0f32; pw2.len()];
                for e in 0..experts {
                    for ii in 0..half {
                        for j in 0..d_out {
                            w2t[e * half * d_out + j * half + ii] =
                                pw2[e * half * d_out + ii * d_out + j];
                        }
                    }
                }
            }
            drop(pw2);
            Some(Pool {
                routers,
                w1t_h,
                w2t_h,
                w1t,
                w2t,
                experts,
                top_k: 2,
                half,
            })
        } else {
            None
        };

        let slow = if w.has("slow.wq.weight") {
            let mut wq = w.take_owned("slow.wq.weight");
            let mut wk = w.take_owned("slow.wk.weight");
            let mut wv = w.take_owned("slow.wv.weight");
            let mut read_proj = w.take_owned("slow.read_proj.weight");
            let wq_h = if f16_mode { Some(to_half(&wq)) } else { None };
            let wk_h = if f16_mode { Some(to_half(&wk)) } else { None };
            let wv_h = if f16_mode { Some(to_half(&wv)) } else { None };
            let read_proj_h = if f16_mode {
                Some(to_half(&read_proj))
            } else {
                None
            };
            if f16_mode {
                wq = Vec::new();
                wk = Vec::new();
                wv = Vec::new();
                read_proj = Vec::new();
            }
            Some(Slow {
                gates: w.need("slow.gates"),
                wq_h,
                wk_h,
                wv_h,
                read_proj_h,
                wq,
                wk,
                wv,
                read_proj,
                erase_w: w.take_owned("slow.erase_g.weight"),
                erase_b: w.need("slow.erase_g.bias"),
                write_w: w.take_owned("slow.write_g.weight"),
                write_b: w.need("slow.write_g.bias"),
                branch: 4,
                levels: w.need("slow.gates").len(),
            })
        } else {
            None
        };

        // The pointer head is optional: a dump without it is the trunk-only
        // arm. Its projections are (d, d) and the gate is one scalar per
        // position, so they read the same d the rest of the port uses.
        // `ptr_temp` defaults to 1.0 for a dump written before it existed.
        let ptr = if w.has("ptr_q.weight") {
            let q_dims = w.find("ptr_q.weight").unwrap().dims.clone();
            let k_dims = w
                .find("ptr_k.weight")
                .map(|t| t.dims.clone())
                .ok_or("ptr_q.weight without ptr_k.weight")?;
            let g_dims = w
                .find("ptr_gate.weight")
                .map(|t| t.dims.clone())
                .ok_or("ptr_q.weight without ptr_gate.weight")?;
            let b_dims = w
                .find("ptr_gate.bias")
                .map(|t| t.dims.clone())
                .ok_or("ptr_q.weight without ptr_gate.bias")?;
            if q_dims != [d, d] || k_dims != [d, d] {
                return Err(format!(
                    "pointer projections are {q_dims:?}/{k_dims:?}, expected [{d}, {d}]"
                ));
            }
            if g_dims != [1, d] || b_dims != [1] {
                return Err(format!(
                    "pointer gate is {g_dims:?} + {b_dims:?}, expected [1, {d}] + [1]"
                ));
            }
            Some(Pointer {
                q: w.take_owned("ptr_q.weight"),
                k: w.take_owned("ptr_k.weight"),
                gate_w: w.take_owned("ptr_gate.weight"),
                gate_b: w.scalar("ptr_gate.bias"),
                temp: if w.has("ptr_temp") {
                    w.scalar("ptr_temp")
                } else {
                    1.0
                },
            })
        } else {
            None
        };
        // The copy gate is optional (`model/v7.py` `copy_gate`). Its first
        // layer reads [base log-probs (vocab), stored-byte embedding (d),
        // hit], so a gate whose input width disagrees with this trunk is a
        // load error rather than a row read out of bounds at decode time.
        // Kept f32 even under REBAR_RS_F16, like the pointer head.
        let copy_gate = if w.has("copy_gate.net.0.weight") {
            let in_n = VOCAB + d + 1;
            let w0_dims = w.find("copy_gate.net.0.weight").unwrap().dims.clone();
            if w0_dims.len() != 2 || w0_dims[1] != in_n {
                return Err(format!(
                    "copy_gate.net.0.weight is {w0_dims:?}, expected [hidden, {in_n}]"
                ));
            }
            let hidden = w0_dims[0];
            let b0_dims = w
                .find("copy_gate.net.0.bias")
                .map(|t| t.dims.clone())
                .ok_or("copy_gate.net.0.weight without copy_gate.net.0.bias")?;
            let w2_dims = w
                .find("copy_gate.net.2.weight")
                .map(|t| t.dims.clone())
                .ok_or("copy_gate.net.0.weight without copy_gate.net.2.weight")?;
            let b2_dims = w
                .find("copy_gate.net.2.bias")
                .map(|t| t.dims.clone())
                .ok_or("copy_gate.net.0.weight without copy_gate.net.2.bias")?;
            if b0_dims != [hidden] {
                return Err(format!(
                    "copy_gate.net.0.bias is {b0_dims:?}, expected [{hidden}]"
                ));
            }
            if w2_dims != [1, hidden] || b2_dims != [1] {
                return Err(format!(
                    "copy_gate.net.2 is {w2_dims:?} + {b2_dims:?}, expected [1, {hidden}] + [1]"
                ));
            }
            Some(CopyGate {
                w0: w.take_owned("copy_gate.net.0.weight"),
                b0: w.need("copy_gate.net.0.bias"),
                w2: w.take_owned("copy_gate.net.2.weight"),
                b2: w.scalar("copy_gate.net.2.bias"),
                hidden,
                d,
            })
        } else {
            None
        };

        // The engram prior is optional too (`research/scripts/engram.py`):
        // three hashed tables of four values and one 4 -> vocab projection
        // each. The bucket count is read from the table shape so a small
        // fixture is the same arithmetic with a smaller modulus.
        //
        // `engram.proj.weight` marks the residual variant (`model/engram.py`)
        // instead, whose projections are not per order. A dump carrying both
        // markers would be two priors behind one gate, so it is refused.
        let residual_marker = w.has("engram.proj.weight");
        if residual_marker && w.has("engram.proj.0.weight") {
            return Err(
                "engram weights mix the residual form (engram.proj.weight) with the \
                 additive form (engram.proj.0.weight); load one variant"
                    .into(),
            );
        }
        let engram = if !residual_marker && w.has("engram.tables.0.weight") {
            let mut tables = Vec::new();
            let mut buckets: Option<usize> = None;
            for i in 0..crate::engram::ORDERS.len() {
                let name = format!("engram.tables.{i}.weight");
                let dims = w
                    .find(&name)
                    .map(|t| t.dims.clone())
                    .ok_or_else(|| format!("engram.tables.0.weight without {name}"))?;
                if dims.len() != 2 || dims[1] != crate::engram::SLOTS {
                    return Err(format!(
                        "{name} is {dims:?}, expected [BUCKETS, {}]",
                        crate::engram::SLOTS
                    ));
                }
                match buckets {
                    Some(b) if b != dims[0] => {
                        return Err(format!("{name} has {} buckets, expected {b}", dims[0]));
                    }
                    None => buckets = Some(dims[0]),
                    _ => {}
                }
                tables.push(w.take_owned(&name));
            }
            let buckets = buckets.unwrap();
            if buckets == 0 {
                return Err("engram tables have zero buckets".into());
            }
            let mut projs = Vec::new();
            let mut biases = Vec::new();
            for i in 0..crate::engram::ORDERS.len() {
                let name = format!("engram.proj.{i}.weight");
                let dims = w
                    .find(&name)
                    .map(|t| t.dims.clone())
                    .ok_or_else(|| format!("engram.tables.{i}.weight without {name}"))?;
                if dims != [VOCAB, crate::engram::SLOTS] {
                    return Err(format!(
                        "{name} is {dims:?}, expected [{VOCAB}, {}]",
                        crate::engram::SLOTS
                    ));
                }
                projs.push(w.take_owned(&name));
                let bname = format!("engram.proj.{i}.bias");
                if w.has(&bname) {
                    let bdims = w.find(&bname).unwrap().dims.clone();
                    if bdims != [VOCAB] {
                        return Err(format!("{bname} is {bdims:?}, expected [{VOCAB}]"));
                    }
                    biases.push(Some(w.need(&bname)));
                } else {
                    biases.push(None);
                }
            }
            Some(Engram {
                buckets,
                tables,
                projs,
                biases,
            })
        } else {
            None
        };

        // The residual engram (`model/engram.py`): one (buckets, dim) table
        // per order, one bias-free (d, dim * orders) projection and a scalar
        // gate. It shares the engram feature bit but not the weights.
        let res_engram = if residual_marker {
            let mut tables: Vec<Vec<f32>> = Vec::new();
            let mut buckets: Option<usize> = None;
            let mut dim: Option<usize> = None;
            let mut i = 0usize;
            loop {
                let name = format!("engram.tables.{i}.weight");
                let Some(info) = w.find(&name) else { break };
                let shape = info.dims.clone();
                if shape.len() != 2 || shape[0] == 0 || shape[1] == 0 {
                    return Err(format!(
                        "{name} is {shape:?}, expected [BUCKETS, DIM] with both positive"
                    ));
                }
                match buckets {
                    Some(b) if b != shape[0] => {
                        return Err(format!("{name} has {} buckets, expected {b}", shape[0]));
                    }
                    _ => buckets = Some(shape[0]),
                }
                match dim {
                    Some(m) if m != shape[1] => {
                        return Err(format!("{name} has dim {}, expected {m}", shape[1]));
                    }
                    _ => dim = Some(shape[1]),
                }
                tables.push(w.take_owned(&name));
                i += 1;
            }
            let buckets = buckets
                .ok_or_else(|| "engram.proj.weight without engram.tables.0.weight".to_string())?;
            if buckets < 2 || !buckets.is_power_of_two() {
                return Err(format!(
                    "engram.tables.0.weight has {buckets} buckets, expected a power of two >= 2"
                ));
            }
            let dim = dim.unwrap();
            let stray = w.index.iter().find(|(name, _)| {
                match name
                    .strip_prefix("engram.tables.")
                    .and_then(|rest| rest.strip_suffix(".weight"))
                {
                    Some(k) => k.parse::<usize>().map_or(true, |j| j >= i),
                    None => false,
                }
            });
            if let Some((stray, _)) = stray {
                return Err(format!(
                    "{stray}: residual engram tables must be contiguous from engram.tables.0"
                ));
            }
            let proj_name = "engram.proj.weight";
            let pshape = w.find(proj_name).map(|t| t.dims.clone()).unwrap();
            let width = dim * tables.len();
            if pshape != [d, width] {
                return Err(format!(
                    "{proj_name} is {pshape:?}, expected [{d}, {width}]"
                ));
            }
            let proj = w.take_owned(proj_name);
            let gate_dims = w
                .find("engram.gate")
                .map(|t| t.dims.clone())
                .ok_or("engram.proj.weight without engram.gate")?;
            if gate_dims.iter().product::<usize>() != 1 {
                return Err(format!("engram.gate is {gate_dims:?}, expected one scalar"));
            }
            let gate = w.scalar("engram.gate");
            // Weights cannot say which n-gram orders trained the tables. The
            // Python loader takes arm_kw["engram_orders"] when it is recorded
            // and otherwise (2, 3, ...); the dump can record them as one
            // __geometry.engram_orders tensor (any shape with one entry per
            // table, so the natural [n] vector works).
            let mut orders = Vec::new();
            if let Some(info) = w.find("__geometry.engram_orders") {
                let len: usize = info.dims.iter().product();
                if len != tables.len() {
                    // Silently falling back would hash with different orders
                    // than the ones the checkpoint was trained with, which no
                    // later check can see.
                    return Err(format!(
                        "__geometry.engram_orders has {len} entries, expected one \
                         per engram table ({})",
                        tables.len()
                    ));
                }
                let recorded = w.take_owned("__geometry.engram_orders");
                for (j, &v) in recorded.iter().enumerate() {
                    if v < 1.0 || v.fract() != 0.0 {
                        return Err(format!(
                            "__geometry.engram_orders[{j}] is {v}, expected a positive integer"
                        ));
                    }
                    orders.push(v as usize);
                }
            }
            if orders.is_empty() {
                orders = (0..tables.len()).map(|j| j + 2).collect();
            }
            Some(ResidualEngram {
                buckets,
                dim,
                orders,
                tables,
                proj,
                gate,
                d,
            })
        } else {
            None
        };

        // Geometry belongs to the checkpoint, not to the port: the tile clock,
        // the band the mask anchors to and the carried window all come with the
        // dump. The defaults are the shipped arm's, so an older dump still
        // loads, and a 32/32 arm is no longer silently run as 128/64.
        let tile = geometry_value(&mut w, "tile", DEFAULT_TILE)?;
        let band = geometry_value(&mut w, "band", DEFAULT_BAND)?;
        let trained = geometry_value(&mut w, "window", DEFAULT_WINDOW)?;
        // RB_WINDOW stays as the explicit experiment override. Long reach is
        // the one thing a small machine pays for by the byte, and a measurement
        // needs to widen it without editing a dump. It is not a repair for a
        // missing geometry entry: an unparsable value is refused, not replaced.
        let window = match std::env::var("RB_WINDOW") {
            Ok(text) => match text.trim().parse::<usize>() {
                Ok(n) if n >= 1 => n,
                _ => {
                    return Err(format!("RB_WINDOW {text:?} is not a positive window"));
                }
            },
            Err(_) => trained,
        };

        // The summarised carry's geometry. Zero counts are the shipped arm
        // and keep the old ring exactly; a positive summary count widens the
        // ring so a whole tile plus the previous carry always fits before the
        // close compresses it.
        let win_kv = geometry_value(&mut w, "win_kv", trained)?;
        let summary_tiles = geometry_count(&mut w, "summary_tiles");
        let summary_rate = geometry_value(&mut w, "summary_rate", 2)?;
        let sink_tiles = geometry_count(&mut w, "sink_tiles");
        // The clock is an int64 too: the f32 geometry entry is the fallback for
        // an older dump, the limbs are exact past 2^24.
        let index_tick = match w.find("__i64.index_state.tick.0").map(|t| t.dims.clone()) {
            Some(dims) => {
                if dims != [1] {
                    return Err(format!("__i64.index_state.tick is {dims:?}, expected [1]"));
                }
                let exact = w
                    .i64_limbs("index_state.tick")?
                    .ok_or("__i64.index_state.tick.0 disappeared while loading")?;
                if exact.len() != 1 {
                    return Err(format!(
                        "__i64.index_state.tick has {} values, expected 1",
                        exact.len()
                    ));
                }
                exact[0]
            }
            None => geometry_scalar(&mut w, "index_tick")
                .map(|v| v as i64)
                .unwrap_or(0),
        };
        // The index/copy key width, the index's value mode and weight, and its
        // associativity. Every one is read once here and carried on Cfg and the
        // index itself; a value this port cannot serve is refused by name.
        let key_order = geometry_key_order(&mut w)?;
        let index_val = geometry_index_val(&mut w)?;
        let index_w = geometry_index_w(&mut w)?;
        let index_ways = geometry_index_ways(&mut w)?;

        // The learned carry compressor (`model/carry.py` SummaryConv): one
        // Conv1d over each head's key axis, kernel and stride both the rate.
        // A multi-rate checkpoint names its convs by rate; the single-rate
        // form is the `conv` alias every older checkpoint carries.
        let conv_name = format!("summary_conv.convs.{summary_rate}.weight");
        let summary = if w.has(&conv_name) {
            let wd = w.find(&conv_name).unwrap().dims.clone();
            if wd != [hd, hd, summary_rate] {
                return Err(format!(
                    "{conv_name} is {wd:?}, expected [{hd}, {hd}, {summary_rate}]"
                ));
            }
            let bname = format!("summary_conv.convs.{summary_rate}.bias");
            let bd = w
                .find(&bname)
                .map(|t| t.dims.clone())
                .ok_or_else(|| format!("{conv_name} without {bname}"))?;
            if bd != [hd] {
                return Err(format!("{bname} is {bd:?}, expected [{hd}]"));
            }
            Some(SummaryConv {
                weight: w.take_owned(&conv_name),
                bias: w.need(&bname),
            })
        } else if w.has("summary_conv.conv.weight") {
            let wd = w.find("summary_conv.conv.weight").unwrap().dims.clone();
            if wd != [hd, hd, summary_rate] {
                return Err(format!(
                    "summary_conv.conv.weight is {wd:?}, expected [{hd}, {hd}, {summary_rate}] \
                     (summary_rate); a conv with a different kernel cannot stand in"
                ));
            }
            let bd = w
                .find("summary_conv.conv.bias")
                .map(|t| t.dims.clone())
                .ok_or("summary_conv.conv.weight without summary_conv.conv.bias")?;
            if bd != [hd] {
                return Err(format!("summary_conv.conv.bias is {bd:?}, expected [{hd}]"));
            }
            Some(SummaryConv {
                weight: w.take_owned("summary_conv.conv.weight"),
                bias: w.need("summary_conv.conv.bias"),
            })
        } else {
            None
        };

        // The persistent index (`model/v6.py` PersistentIndex): trained table
        // state plus the two projections that read it. A table without its
        // projections (or the reverse) is refused rather than half-loaded: an
        // index that cannot hit is not an index, and a handle that silently
        // dropped one would decode a different model.
        let index = if w.has("index_state.table") || w.has("idx_proj.weight") {
            if !w.has("index_state.table") {
                return Err("idx_proj.weight without index_state.table".into());
            }
            let residual = index_val.uses_residual();
            if residual && !w.has("idx_proj.weight") {
                return Err("index_state.table without idx_proj.weight".into());
            }
            // The residual read is `tanh(idx_proj(raw)) * sigmoid(idx_gate(raw))`;
            // both are required, or the gate dot would read an empty vector at
            // decode time instead of failing here.
            if residual && !w.has("idx_gate.weight") {
                return Err("index_state.table without idx_gate.weight".into());
            }
            let table_dims = w.find("index_state.table").unwrap().dims.clone();
            let vw = index_val.width(d);
            if table_dims.len() != 2 || table_dims[1] != vw {
                return Err(format!(
                    "index_state.table is {table_dims:?}, expected [size, {vw}] \
                     for index_val {index_val:?}"
                ));
            }
            let size = table_dims[0];
            if size == 0 {
                return Err("index_state.table has no slots".into());
            }
            if size % index_ways != 0 {
                return Err(format!(
                    "index_state.table has {size} slots, not divisible by \
                     index_ways {index_ways}"
                ));
            }
            if let Some(proj_dims) = w.find("idx_proj.weight").map(|t| t.dims.clone()) {
                if proj_dims != [d, d] {
                    return Err(format!(
                        "idx_proj.weight is {proj_dims:?}, expected [{d}, {d}]"
                    ));
                }
            }
            if w.has("idx_gate.weight") || w.has("idx_gate.bias") {
                let gw_dims = w
                    .find("idx_gate.weight")
                    .map(|t| t.dims.clone())
                    .ok_or("idx_gate.bias without idx_gate.weight")?;
                let gb_dims = w
                    .find("idx_gate.bias")
                    .map(|t| t.dims.clone())
                    .ok_or("idx_gate.weight without idx_gate.bias")?;
                if gw_dims != [1, d] || gb_dims != [1] {
                    return Err(format!(
                        "idx_gate is {gw_dims:?} + {gb_dims:?}, expected [1, {d}] + [1]"
                    ));
                }
            }
            if let Some(dims) = w.find("index_state.seen").map(|t| t.dims.clone()) {
                if dims != [size] && dims != [size, 1] {
                    return Err(format!(
                        "index_state.seen is {dims:?}, expected [{size}] or [{size}, 1]"
                    ));
                }
            }
            for name in ["fp", "age", "pos"] {
                if let Some(dims) = w
                    .find(&format!("index_state.{name}"))
                    .map(|t| t.dims.clone())
                {
                    if dims != [size] {
                        return Err(format!(
                            "index_state.{name} is {dims:?}, expected [{size}]"
                        ));
                    }
                }
            }
            let fp = index_i64_field(&mut w, "fp", size, -1)?;
            let age = index_i64_field(&mut w, "age", size, 0)?;
            let pos = index_i64_field(&mut w, "pos", size, -1)?;
            let seen = if w.has("index_state.seen") {
                w.need("index_state.seen")
            } else {
                vec![0.0; size]
            };
            let st = IndexState::from_parts(
                size,
                vw,
                w.take_owned("index_state.table"),
                seen,
                fp,
                age,
                pos,
                index_tick,
            );
            Some(PersistentIndex {
                size,
                ways: index_ways,
                vw,
                val: index_val,
                w: index_w,
                order: key_order,
                proj: if w.has("idx_proj.weight") {
                    w.take_owned("idx_proj.weight")
                } else {
                    Vec::new()
                },
                gate_w: if w.has("idx_gate.weight") {
                    w.need("idx_gate.weight")
                } else {
                    Vec::new()
                },
                gate_b: if w.has("idx_gate.bias") {
                    w.scalar("idx_gate.bias")
                } else {
                    0.0
                },
                g: if w.has("gates.index") {
                    w.scalar("gates.index")
                } else {
                    1.0
                },
                base: st.clone(),
                st,
                hist: Vec::new(),
                tile_keys: Vec::new(),
                pending: None,
            })
        } else {
            None
        };

        // Everything a loaded optional feature can do is on by default; the
        // caller narrows it with rb_set_features.
        let active_features = default_active_features(
            ptr.is_some(),
            copy_gate.is_some(),
            index.is_some(),
            engram.is_some() || res_engram.is_some(),
            summary_tiles > 0,
        );

        let (keep, cap) = if summary_tiles > 0 {
            // The ring must hold the previous carry plus a whole tile before
            // the close compresses it; the carry itself never exceeds
            // win_kv + summary_tiles after a close.
            let keep = win_kv + summary_tiles + tile;
            (keep, keep + band)
        } else {
            (window + band + 8, window + band + 8 + band)
        };
        let cfg = Cfg {
            d,
            layers,
            heads,
            hd,
            sinks,
            tile,
            window,
            band,
            key_order,
            index_val,
            index_w,
            index_ways,
            win_kv,
            summary_tiles,
            summary_rate,
            sink_tiles,
            keep,
            cap,
            ffn,
            experts: pool.as_ref().map(|p| p.experts).unwrap_or(0),
            top_k: pool.as_ref().map(|p| p.top_k).unwrap_or(0),
            levels: slow.as_ref().map(|s| s.levels).unwrap_or(0),
            branch: 4,
        };

        let norm = w.need("norm.weight");
        let zp_w = if w.has("zp_w") {
            w.need("zp_w")
        } else {
            vec![1.0; layers]
        };
        let mut gate = |name: &str| if w.has(name) { w.scalar(name) } else { 1.0 };
        let g_bank = gate("gates.bank");
        let g_moe = gate("gates.moe");
        let g_slow = gate("gates.slow");
        let g_zp = gate("gates.zp");

        let rope_shared = blocks.windows(2).all(|w| w[0].rope_inv == w[1].rope_inv);
        // Ring invariants: every live slot plus the next worst-case call has to
        // fit, or an append would overwrite a key the mask can still see.
        if cfg.cap < cfg.keep + cfg.band || cfg.keep < cfg.band {
            return Err(format!(
                "geometry window={} band={} gives keep={} cap={}: the ring cannot hold a call",
                cfg.window, cfg.band, cfg.keep, cfg.cap
            ));
        }
        // One calloc per ring, never a clone of a first ring: `vec![inner; n]`
        // copies `inner` n-1 times, which touches every page of every layer's
        // ring at load (270 MB of faults here) even though a decode reads only
        // the slots it has written. A fresh zeroed Vec is lazy zero pages.
        let ring = |n: usize| (0..layers).map(|_| vec![0f32; n]).collect::<Vec<_>>();
        let st = State {
            t: 0,
            k: ring(cfg.cap * heads * hd),
            v: ring(cfg.cap * heads * hd),
            n: 0,
            k0: 0,
            ring0: 0,
            bank: Vec::new(),
            mems: (0..cfg.levels).map(|_| vec![0f32; d * d]).collect(),
            read_vec: vec![0f32; d],
            tile_sums: ring(d),
            tile_n: 0,
            ptr_keys: Vec::new(),
            ptr_ids: Vec::new(),
        };

        let mut dec = Decoder {
            cfg,
            emb,
            emb_h,
            norm,
            blocks,
            pool,
            slow,
            zp_w,
            g_bank,
            g_moe,
            g_slow,
            g_zp,
            skip: std::env::var("RB_SKIP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            rope_shared,
            debug: std::env::var("RB_DEBUG").is_ok(),
            trace: Vec::new(),
            st,
            exec: WorkerPool::new_capped(),
            profile: std::env::var_os("RB_PROFILE").is_some(),
            gemm: std::env::var("RB_GEMM").map(|v| v != "0").unwrap_or(true),
            pool_group: std::env::var("RB_POOL_GROUP")
                .map(|v| v != "0")
                .unwrap_or(true),
            noexp: std::env::var("RB_NOEXP").map(|v| v == "1").unwrap_or(false),
            think: ThinkCfg::off(layers),
            active_features,
            ptr,
            pick_trace: Vec::new(),
            trace_pick: false,
            copy_gate,
            copy_state: CopyState::with_order(key_order),
            engram,
            res_engram,
            eng_hist: Vec::new(),
            summary,
            index,
            scratch: Scratch::default(),
        };
        dec.reset();
        Ok(dec)
    }

    pub fn reset(&mut self) {
        // Slots past `n` hold nothing a read can see: writes start at ring0
        // and advance with n, and this sets ring0 back to 0 below. So when no
        // byte has been decoded since the last reset the rings are already as
        // empty as this loop would make them - and at load they are fresh
        // zero pages, which clearing would fault in (270 MB here).
        let written = self.st.n;
        self.st.t = 0;
        self.st.n = 0;
        self.st.k0 = 0;
        self.st.ring0 = 0;
        self.st.bank.clear();
        self.st.ptr_keys.clear();
        self.st.ptr_ids.clear();
        self.copy_state.reset();
        self.eng_hist.clear();
        if let Some(ix) = self.index.as_mut() {
            // The table is trained state: a reset puts back what was loaded,
            // not an empty index, or the first decode would run blind.
            ix.st = ix.base.clone();
            ix.hist.clear();
            ix.tile_keys.clear();
            ix.pending = None;
        }
        self.st.read_vec.iter_mut().for_each(|x| *x = 0.0);
        if written > 0 {
            for l in 0..self.cfg.layers {
                self.st.k[l].iter_mut().for_each(|x| *x = 0.0);
                self.st.v[l].iter_mut().for_each(|x| *x = 0.0);
                self.st.tile_sums[l].iter_mut().for_each(|x| *x = 0.0);
            }
            for mem in self.st.mems.iter_mut() {
                mem.iter_mut().for_each(|x| *x = 0.0);
            }
        }
        self.st.tile_n = 0;
    }

    fn visible_from(&self, t: usize) -> usize {
        let cfg = self.cfg;
        let t_off = (t / cfg.tile) * cfg.tile;
        let anchor = t_off + cfg.band * ((t - t_off) / cfg.band);
        anchor.saturating_sub(cfg.window)
    }

    pub fn position(&self) -> usize {
        self.st.t
    }

    /// The window this process is actually running, so a caller can compare it
    /// with what it believes it configured instead of assuming agreement.
    pub fn window(&self) -> usize {
        self.cfg.window
    }

    /// What this build/handle can do, as a bitset: 1 wide arithmetic,
    /// 2 worker pool, 4 exact bank, 8 slow memory, 16 MoE pool, 32 shared
    /// RoPE, 64 packed GEMM, 128 grouped MoE, 256 pointer head loaded,
    /// 512 inference-time thinking supported, 1024 copy gate loaded,
    /// 2048 persistent index loaded, 4096 engram loaded, 8192 summarised
    /// carry configured. Capability is not activation: see
    /// `copy_active`/`index_active`/`engram_active` for what the caller
    /// switched on.
    pub fn features(&self) -> u32 {
        let mut f = 0u32;
        if lanes() {
            f |= 1;
        }
        if self.exec.is_some() {
            f |= 2;
        }
        if self.blocks.iter().any(|b| b.sq.is_some()) {
            f |= 4;
        }
        if self.slow.is_some() {
            f |= 8;
        }
        if self.pool.is_some() {
            f |= 16;
        }
        if self.rope_shared {
            f |= 32;
        }
        if self.gemm {
            f |= 64;
        }
        if self.pool_group {
            f |= 128;
        }
        if self.ptr.is_some() {
            f |= FEATURE_POINTER;
        }
        if self.copy_gate.is_some() {
            f |= FEATURE_COPY_GATE;
        }
        if self.index.is_some() {
            f |= FEATURE_INDEX;
        }
        if self.engram.is_some() || self.res_engram.is_some() {
            f |= FEATURE_ENGRAM;
        }
        if self.cfg.summary_tiles > 0 {
            f |= FEATURE_SUMMARIES;
        }
        f |= FEATURE_THINK;
        f
    }

    /// Whether the optional think feature is switched on for this handle.
    /// The configuration itself (`rb_set_think`) persists while it is off.
    pub fn think_active(&self) -> bool {
        self.active_features & FEATURE_THINK != 0
    }

    /// Whether the pointer head is loaded and switched on.
    pub fn pointer_active(&self) -> bool {
        self.active_features & FEATURE_POINTER != 0 && self.ptr.is_some()
    }

    /// Whether the copy gate is loaded and switched on.
    pub fn copy_active(&self) -> bool {
        self.active_features & FEATURE_COPY_GATE != 0 && self.copy_gate.is_some()
    }

    /// Whether the persistent index is loaded and switched on.
    pub fn index_active(&self) -> bool {
        self.active_features & FEATURE_INDEX != 0 && self.index.is_some()
    }

    /// Whether the engram prior is loaded and switched on.
    pub fn engram_active(&self) -> bool {
        self.active_features & FEATURE_ENGRAM != 0
            && (self.engram.is_some() || self.res_engram.is_some())
    }

    /// Whether the summarised carry is configured and switched on.
    pub fn summaries_active(&self) -> bool {
        self.active_features & FEATURE_SUMMARIES != 0 && self.cfg.summary_tiles > 0
    }

    /// The index table's slot count, for the ABI's geometry tag.
    pub fn index_table_size(&self) -> usize {
        self.index.as_ref().map(|ix| ix.size).unwrap_or(0)
    }

    /// (key order, ways, value mode, value width) for the ABI's geometry tag.
    /// A handle without an index reports the configured geometry and a zero
    /// width, so two handles that would interpret a snapshot's table
    /// differently never compare equal.
    pub fn index_geometry(&self) -> (usize, usize, IndexVal, usize) {
        match self.index.as_ref() {
            Some(ix) => (ix.order, ix.ways, ix.val, ix.vw),
            None => (self.cfg.key_order, self.cfg.index_ways, self.cfg.index_val, 0),
        }
    }

    /// Replace the active optional-feature mask. Only bits >= 256 are
    /// considered; unknown future bits are kept for later stages.
    ///
    /// A feature that changes state is reset with its bit, so a stream that
    /// was paused while it was off resumes clean instead of reading the stale
    /// history it kept. Applied in a fixed order (summaries, pointer, copy,
    /// index, engram); the think configuration and the mask itself survive.
    pub fn set_features(&mut self, mask: u32) {
        let new = mask & 0xffff_ff00;
        let changed = self.active_features ^ new;
        self.active_features = new;
        if changed == 0 {
            return;
        }
        // The summarised carry is a compressed ring: once a tile close has
        // pooled it there is no way back to the uncompressed KV, so any change
        // of this bit restarts the session. `reset` also clears the other
        // features' state, so the remaining steps would be redundant.
        if changed & FEATURE_SUMMARIES != 0 {
            self.reset();
            return;
        }
        if changed & FEATURE_POINTER != 0 {
            self.st.ptr_keys.clear();
            self.st.ptr_ids.clear();
        }
        if changed & FEATURE_COPY_GATE != 0 {
            self.copy_state.reset();
        }
        if changed & FEATURE_INDEX != 0 {
            if let Some(ix) = self.index.as_mut() {
                // Back to the loaded table, sharing its pages until a store.
                ix.st = ix.base.clone();
                ix.hist.clear();
                ix.tile_keys.clear();
                ix.pending = None;
            }
        }
        if changed & FEATURE_ENGRAM != 0 {
            self.eng_hist.clear();
        }
    }

    /// Validate and install a think configuration. Returns false (leaving the
    /// old configuration in place) for an invalid mode, steps, anchor or
    /// damped-layer window.
    pub fn set_think(&mut self, mode: i32, steps: u32, anchor: f32, lo: i32, hi: i32) -> bool {
        match resolve_think(self.cfg.layers, mode, steps, anchor, lo, hi) {
            Some(cfg) => {
                self.think = cfg;
                true
            }
            None => false,
        }
    }

    pub fn think(&self) -> ThinkCfg {
        self.think
    }

    /// Apply the optional pointer head to the output logits.
    ///
    /// Port of the pointer branch in `model/v6.py` `_head_biases` and
    /// `SlowStepper._ptr_apply`: queries and keys are L2-normalised
    /// projections of the final normalised hidden state, attention is
    /// strictly backward over the accumulated history plus this call's
    /// earlier positions, and the next-byte copy distribution mixes with the
    /// trunk softmax through a learned gate before the log. `hn` is
    /// `norm(x)`, the same row the output head used.
    ///
    /// The history is not capped: the Python stepper keeps every past key,
    /// and a cap would make a long decode answer from a different past than
    /// the one it was trained to read.
    fn pointer_apply(
        &mut self,
        tokens: &[u16],
        hn: &[f32],
        n: usize,
        all_logits: bool,
        out: &mut [f32],
    ) {
        let Some(ptr) = self.ptr.as_ref() else {
            return;
        };
        let d = self.cfg.d;
        let mut q = vec![0f32; n * d];
        let mut k = vec![0f32; n * d];
        for i in 0..n {
            matvec(
                &hn[i * d..(i + 1) * d],
                &ptr.q,
                None,
                d,
                d,
                &mut q[i * d..(i + 1) * d],
            );
            normalize_row(&mut q[i * d..(i + 1) * d]);
            matvec(
                &hn[i * d..(i + 1) * d],
                &ptr.k,
                None,
                d,
                d,
                &mut k[i * d..(i + 1) * d],
            );
            normalize_row(&mut k[i * d..(i + 1) * d]);
        }
        let past = self.st.ptr_ids.len();
        debug_assert_eq!(self.st.ptr_keys.len(), past * d);
        let total = past + n;
        let mut scores = vec![0f32; total];
        let mut probs = vec![0f32; VOCAB];
        let mut copy = vec![0f32; VOCAB];
        for i in 0..n {
            if !all_logits && i + 1 != n {
                continue;
            }
            let allowed = past + i;
            let mut mx = f32::NEG_INFINITY;
            for j in 0..allowed {
                let key: &[f32] = if j < past {
                    &self.st.ptr_keys[j * d..(j + 1) * d]
                } else {
                    &k[(j - past) * d..(j - past + 1) * d]
                };
                let sc = ptr.temp * dot(&q[i * d..(i + 1) * d], key, d);
                scores[j] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let mut sum = 0f64;
            for j in 0..allowed {
                let e = ((scores[j] - mx) as f64).exp();
                scores[j] = e as f32;
                sum += e;
            }
            copy.iter_mut().for_each(|v| *v = 0.0);
            let mut top = 0usize;
            let mut top_mass = 0f32;
            if sum > 0.0 {
                for j in 0..allowed {
                    let a = (scores[j] as f64 / sum) as f32;
                    // The narration's source is the argmax of this attention
                    // row and its mass the probability there, both taken
                    // before the row is folded into next-byte candidates.
                    // First-wins on ties, like Python's argmax.
                    if a > top_mass {
                        top_mass = a;
                        top = j;
                    }
                    // Next byte after key j in history + this call. The final
                    // position has none, but no query can see it.
                    let cand = if j + 1 < total {
                        if j + 1 < past {
                            self.st.ptr_ids[j + 1]
                        } else {
                            tokens[j + 1 - past]
                        }
                    } else {
                        0
                    };
                    copy[cand as usize] += a;
                }
            }
            let g = sigmoid(dot(&hn[i * d..(i + 1) * d], &ptr.gate_w, d) + ptr.gate_b);
            if self.trace_pick {
                self.pick_trace.push(1.0 - g);
                self.pick_trace.push(top as f32);
                self.pick_trace.push(top_mass);
            }
            let base = if all_logits { i * VOCAB } else { 0 };
            let row = &mut out[base..base + VOCAB];
            let mut lmax = f32::NEG_INFINITY;
            for &v in row.iter() {
                if v > lmax {
                    lmax = v;
                }
            }
            let mut lsum = 0f64;
            for v in 0..VOCAB {
                let e = ((row[v] - lmax) as f64).exp();
                probs[v] = e as f32;
                lsum += e;
            }
            let mut psum = 0f32;
            for v in 0..VOCAB {
                let lv = if lsum > 0.0 {
                    (probs[v] as f64 / lsum) as f32
                } else {
                    0.0
                };
                let p = g * lv + (1.0 - g) * copy[v];
                probs[v] = p;
                psum += p;
            }
            let denom = psum.max(1e-9);
            for v in 0..VOCAB {
                row[v] = ((probs[v] / denom) + 1e-9).ln();
            }
        }
        // The Python stepper appends one (keys, ids) entry per call; the flat
        // history is the same sequence, and appending once keeps a multi-byte
        // call from inserting its positions twice.
        for i in 0..n {
            self.st.ptr_keys.extend_from_slice(&k[i * d..(i + 1) * d]);
            self.st.ptr_ids.push(tokens[i]);
        }
    }

    /// Add the engram prior to the rows this call produced, then extend its
    /// byte history. Called before the pointer head, which mixes
    /// probabilities rather than adding logits.
    fn engram_apply(&mut self, tokens: &[u16], n: usize, all_logits: bool, out: &mut [f32]) {
        {
            // One history field serves both variants, and they never load
            // together; the residual path owns it when it is the one loaded.
            if self.res_engram.is_some() {
                return;
            }
            let Some(eng) = self.engram.as_ref() else {
                return;
            };
            let h = self.eng_hist.len();
            // A loaded but switched-off feature must not move a logit. The
            // history below still advances, like the index's key history, so
            // re-enabling it later reads the right bytes.
            if self.active_features & FEATURE_ENGRAM != 0 {
                let mut seq = Vec::with_capacity(h + n);
                seq.extend_from_slice(&self.eng_hist);
                seq.extend_from_slice(tokens);
                if all_logits {
                    for i in 0..n {
                        eng.add_row(&seq, h + i, &mut out[i * VOCAB..(i + 1) * VOCAB]);
                    }
                } else {
                    eng.add_row(&seq, h + n - 1, out);
                }
            }
        }
        self.eng_hist.extend_from_slice(tokens);
        // The longest order is 4: three prior bytes plus the current one.
        let keep = 4;
        if self.eng_hist.len() > keep {
            let drop = self.eng_hist.len() - keep;
            self.eng_hist.drain(0..drop);
        }
    }

    /// Add the residual engram's contribution to this call's input rows and
    /// advance its tile-local history. `model/v6.py` `_tile_embed` applies it
    /// to one tile's ids right after the embedding, before the slow read and
    /// the index, so the history resets at a tile boundary and a tile's
    /// opening positions fold a zero prefix exactly like the reference's zero
    /// padding.
    fn residual_engram_embed(&mut self, tokens: &[u16], n: usize, x: &mut [f32]) {
        let d = self.cfg.d;
        if self.res_engram.is_none() {
            return;
        }
        if self.st.tile_n == 0 {
            self.eng_hist.clear();
        }
        let h = self.eng_hist.len();
        let mut seq = Vec::with_capacity(h + n);
        seq.extend_from_slice(&self.eng_hist);
        seq.extend_from_slice(tokens);
        let active = self.active_features & FEATURE_ENGRAM != 0;
        // The history advances even while the feature is off, exactly like the
        // additive prior's: re-enabling it later must read the right bytes.
        let keep = {
            let eng = self.res_engram.as_ref().unwrap();
            if active {
                for i in 0..n {
                    eng.add_row(&seq, h + i, &mut x[i * d..(i + 1) * d]);
                }
            }
            eng.history_len()
        };
        self.eng_hist.extend_from_slice(tokens);
        if self.eng_hist.len() > keep {
            let drop = self.eng_hist.len() - keep;
            self.eng_hist.drain(0..drop);
        }
    }

    /// Run the streaming copy mixer over this call's bytes: observe each byte
    /// in order, and mix the rows the caller asked for. Stores are driven by
    /// the bytes alone, so skipping the intermediate rows of a single-row call
    /// leaves the index exactly where the byte-at-a-time reference leaves it.
    fn copy_apply(&mut self, tokens: &[u16], n: usize, all_logits: bool, out: &mut [f32]) {
        let d = self.cfg.d;
        let Some(gate) = self.copy_gate.as_ref() else {
            return;
        };
        let emb = &self.emb;
        let st = &mut self.copy_state;
        for (i, &tok) in tokens.iter().enumerate() {
            st.observe(tok);
            if all_logits || i + 1 == n {
                let row = if all_logits {
                    &mut out[i * VOCAB..(i + 1) * VOCAB]
                } else {
                    &mut out[..VOCAB]
                };
                st.row(gate, emb, d, row);
            }
        }
    }

    /// One call of at most `band` bytes. Returns the logits for the last one.
    pub fn step(&mut self, tokens: &[u16]) -> Vec<f32> {
        self.step_impl(tokens, false)
    }

    /// Like step, but returns logits for every position (flat
    /// `n * VOCAB`): the verification forward for speculative decoding.
    pub fn step_all(&mut self, tokens: &[u16]) -> Vec<f32> {
        self.step_impl(tokens, true)
    }

    /// Advance through `tokens` in one call and write the last position's
    /// logits to `out`.
    ///
    /// The prompt is split at band and tile edges internally, exactly where a
    /// caller looping over `step_into` would split it, and each segment runs
    /// the same `step_into` - so logits, KV ring, carry and every other piece
    /// of state are identical to that loop. The difference is only who runs
    /// the loop: a prefill of a long prompt is one crossing of the ABI instead
    /// of one per band, and a caller cannot accidentally measure (or serve) a
    /// token-by-token walk as if it were a batched prefill.
    pub fn prefill_into(&mut self, tokens: &[u16], out: &mut [f32]) {
        assert!(!tokens.is_empty(), "a prefill needs at least one token");
        assert_eq!(out.len(), VOCAB, "a prefill writes one logits row");
        let mut i = 0;
        while i < tokens.len() {
            let pos = self.st.t;
            let room = (self.cfg.band - pos % self.cfg.band)
                .min(self.cfg.tile - pos % self.cfg.tile);
            let j = std::cmp::min(tokens.len(), i + room);
            self.step_into(&tokens[i..j], false, out);
            i = j;
        }
    }

    /// [`prefill_into`](Self::prefill_into) into a fresh row.
    pub fn prefill(&mut self, tokens: &[u16]) -> Vec<f32> {
        let mut out = vec![0f32; VOCAB];
        self.prefill_into(tokens, &mut out);
        out
    }

    pub fn tile(&self) -> usize {
        self.cfg.tile
    }

    fn step_impl(&mut self, tokens: &[u16], all_logits: bool) -> Vec<f32> {
        let out_len = if all_logits {
            tokens.len() * VOCAB
        } else {
            VOCAB
        };
        let mut out = vec![0f32; out_len];
        self.step_into(tokens, all_logits, &mut out);
        out
    }

    /// Advance `tokens` and write the logits to `out`: `VOCAB` floats for the
    /// last position, or `tokens.len() * VOCAB` rows when `all_logits`.
    pub fn step_into(&mut self, tokens: &[u16], all_logits: bool, out: &mut [f32]) {
        let cfg = self.cfg;
        let d = cfg.d;
        let n = tokens.len();
        assert!(n >= 1 && n <= cfg.band, "a call must fit inside one band");
        let t0 = self.st.t;
        assert!(
            (t0 % cfg.tile) + n <= cfg.tile,
            "a call crossed a tile edge at {t0}"
        );
        // The mask anchors at the band edge as well as the tile edge; a call
        // that straddles one would attend with a half-updated anchor.
        assert!(
            (t0 % cfg.band) + n <= cfg.band,
            "a call crossed a band edge at {t0}"
        );
        debug_assert_eq!(
            t0 % cfg.tile,
            self.st.tile_n,
            "tile clock and position disagree"
        );
        debug_assert!(self.st.n <= cfg.keep, "the carried window outgrew its ring");
        debug_assert!(self.st.ring0 < cfg.cap, "the ring pointer left the ring");
        debug_assert!(
            cfg.cap >= cfg.keep + cfg.band,
            "the ring cannot hold a call"
        );
        debug_assert_eq!(out.len(), if all_logits { n * VOCAB } else { VOCAB });
        if self.st.n == 0 {
            self.st.k0 = t0;
        }
        let mut s = std::mem::take(&mut self.scratch);

        // Kept out of `s` while the layers run: the think modes call the
        // block kernel several times per layer and each call needs the
        // hidden state mutably while the scratch is borrowed separately.
        let mut x = std::mem::take(&mut s.x);
        x.resize(n * d, 0.0);
        for (i, &b) in tokens.iter().enumerate() {
            let bi = b as usize;
            assert!(bi < VOCAB, "byte {bi} is outside the vocabulary");
            x[i * d..i * d + d].copy_from_slice(&self.emb[bi * d..bi * d + d]);
        }
        // `_tile_embed` adds the residual engram to the embeddings before the
        // slow read and the index, and only once per tile.
        self.residual_engram_embed(tokens, n, &mut x);
        if self.skip & 8 == 0 && self.slow.is_some() {
            let g = self.g_slow;
            for i in 0..n {
                axpy(g, &self.st.read_vec, &mut x[i * d..i * d + d]);
            }
        }
        // The persistent index reads this call's keys before the blocks and
        // adds what it finds to the input residual, exactly where v6's
        // `_tile_embed` does: after the embedding and the slow read.
        self.index_observe(tokens, &mut x, &mut s);
        let dbg = self.debug;
        let mut trace: Vec<(String, Vec<f32>)> = Vec::new();
        if dbg {
            trace.push(("emb".to_string(), x[..d].to_vec()));
        }

        let prof_on = self.profile;

        let mut segs = Segs::default();
        let think = self.think;
        let mode = if self.think_active() {
            think.mode
        } else {
            ThinkMode::Off
        };
        match mode {
            ThinkMode::Off => {
                self.run_stack(&mut x, n, t0, &mut s, true, &mut segs, &mut trace);
            }
            ThinkMode::Naive => {
                // model/v6.py `n_passes`: reapply the same stack to the same
                // x with the same incoming window KV; only the last pass's
                // hs/kv are returned.
                let passes = think.steps.max(1) as usize;
                for pass in 0..passes {
                    let commit = pass + 1 == passes;
                    self.run_stack(&mut x, n, t0, &mut s, commit, &mut segs, &mut trace);
                }
            }
            ThinkMode::Damped => {
                let k = think.steps.max(1) as usize;
                if k == 1 || think.anchor == 1.0 {
                    // The reference returns the plain stack for K == 1, and
                    // beta == 1 returns the first pass's endpoint and KV
                    // unchanged, so later sub-steps cannot affect the result.
                    self.run_stack(&mut x, n, t0, &mut s, true, &mut segs, &mut trace);
                } else {
                    let len = n * d;
                    let mut prev = vec![0f32; len];
                    let mut anchor = Vec::new();
                    for pass in 0..k {
                        prev.copy_from_slice(&x);
                        let commit = pass + 1 == k;
                        self.run_stack(&mut x, n, t0, &mut s, commit, &mut segs, &mut trace);
                        if pass == 0 && think.anchor != 0.0 {
                            anchor = x.clone();
                        }
                        let kf = k as f32;
                        for j in 0..len {
                            x[j] = prev[j] + (x[j] - prev[j]) / kf;
                        }
                    }
                    if think.anchor != 0.0 {
                        let beta = think.anchor;
                        for j in 0..len {
                            x[j] = beta * anchor[j] + (1.0 - beta) * x[j];
                        }
                    }
                }
            }
            ThinkMode::DampedLayer => {
                let k = think.steps.max(1) as usize;
                let beta = think.anchor;
                let len = n * d;
                let kf = k as f32;
                let mut prev = vec![0f32; len];
                let mut anchor = vec![0f32; len];
                for li in 0..cfg.layers {
                    if li < think.lo || li > think.hi {
                        self.block_forward(li, &mut x, n, t0, &mut s, &mut segs, &mut trace);
                        self.commit_layer(li, &x, n, &s.kk, &s.vv);
                        continue;
                    }
                    prev.copy_from_slice(&x);
                    // beta == 1 returns the first sub-step's hidden state and
                    // KV, so that sub-step is the one to commit; K == 1 has no
                    // other sub-step.
                    let first = beta == 1.0;
                    self.block_forward(li, &mut x, n, t0, &mut s, &mut segs, &mut trace);
                    if first || k == 1 {
                        self.commit_layer(li, &x, n, &s.kk, &s.vv);
                    }
                    anchor.copy_from_slice(&x);
                    for j in 0..len {
                        x[j] = prev[j] + (x[j] - prev[j]) / kf;
                    }
                    if first {
                        x.copy_from_slice(&anchor);
                    } else {
                        for pass in 1..k {
                            prev.copy_from_slice(&x);
                            let commit = pass + 1 == k;
                            self.block_forward(li, &mut x, n, t0, &mut s, &mut segs, &mut trace);
                            if commit {
                                self.commit_layer(li, &x, n, &s.kk, &s.vv);
                            }
                            for j in 0..len {
                                x[j] = prev[j] + (x[j] - prev[j]) / kf;
                            }
                        }
                        if beta != 0.0 {
                            for j in 0..len {
                                x[j] = beta * anchor[j] + (1.0 - beta) * x[j];
                            }
                        }
                    }
                    self.add_tile_sums(li, &x, n);
                }
            }
        }
        let tail_start = std::time::Instant::now();
        self.st.n += n;
        if self.st.n > cfg.keep {
            let drop = self.st.n - cfg.keep;
            self.st.ring0 = (self.st.ring0 + drop) % cfg.cap;
            self.st.n -= drop;
            self.st.k0 += drop;
        }

        // The pointer head reads the same normalised final hidden the output
        // head does, and every position becomes a history key, so when it is
        // active the norm is computed for all positions even for a single-row
        // step.
        let pointer_on = self.pointer_active();
        if all_logits || pointer_on {
            let xn_all = sized(&mut s.xn_all, n * d);
            for i in 0..n {
                rmsnorm_row(
                    &x[i * d..i * d + d],
                    &self.norm,
                    &mut xn_all[i * d..i * d + d],
                    d,
                    RMS_EPS,
                );
            }
            if all_logits {
                matmat_rows(
                    xn_all,
                    n,
                    &self.emb,
                    self.emb_h.as_deref(),
                    VOCAB,
                    d,
                    out,
                    self.exec.as_ref(),
                    self.gemm,
                );
            } else {
                let last = n - 1;
                matvec(
                    &xn_all[last * d..(last + 1) * d],
                    &self.emb,
                    self.emb_h.as_deref(),
                    VOCAB,
                    d,
                    out,
                );
            }
            // The engram is a logit prior: add it before the pointer head
            // turns the row into probabilities.
            self.engram_apply(tokens, n, all_logits, out);
            if pointer_on {
                self.pointer_apply(tokens, xn_all, n, all_logits, out);
            }
        } else {
            let last = n - 1;
            let xl = sized(&mut s.xl, d);
            rmsnorm_row(&x[last * d..last * d + d], &self.norm, xl, d, RMS_EPS);
            matvec(xl, &self.emb, self.emb_h.as_deref(), VOCAB, d, out);
            self.engram_apply(tokens, n, all_logits, out);
        }
        // The index's byte/logit contribution sits after the pointer head and
        // before the copy gate, the slot `_head_biases` gives `lg_adds`.
        self.index_apply(n, all_logits, out, &s);
        // The copy gate reads the row after the pointer, as
        // StreamingCopyMixer does in organ/decoder.py.
        if self.copy_active() {
            self.copy_apply(tokens, n, all_logits, out);
        }

        self.st.t = t0 + n;
        self.st.tile_n += n;
        if dbg {
            trace.push(("logits".to_string(), out.to_vec()));
            self.trace = trace;
        }
        if self.st.tile_n >= cfg.tile {
            assert_eq!(self.st.tile_n, cfg.tile, "a call crossed a tile edge");
            self.close_tile(&mut s);
        }
        if prof_on {
            eprintln!(
                "PROFILE {} {} {} {} {} {} {} {} {}",
                t0,
                n,
                segs.pre.as_micros(),
                segs.attn.as_micros(),
                segs.out.as_micros(),
                segs.bank.as_micros(),
                segs.ffn.as_micros(),
                segs.pool.as_micros(),
                tail_start.elapsed().as_micros()
            );
        }
        s.x = x;
        self.scratch = s;
    }

    /// Advance like [`Decoder::step_into`] and return narration telemetry:
    /// three f32 per position (copy weight, source position, source mass), or
    /// an empty vector when the pointer head is not active.
    ///
    /// `all_logits` must be true so every position's pointer row runs; the
    /// record is the argmax of that row's attention and its probability, the
    /// same two numbers the Python hook path takes from `ptr_k`/`ptr_q`, plus
    /// the copy weight `1 - sigmoid(gate)`.
    pub fn step_into_traced(
        &mut self,
        tokens: &[u16],
        all_logits: bool,
        out: &mut [f32],
    ) -> Vec<f32> {
        if !self.pointer_active() {
            self.step_into(tokens, all_logits, out);
            return Vec::new();
        }
        self.pick_trace.clear();
        self.trace_pick = true;
        self.step_into(tokens, all_logits, out);
        self.trace_pick = false;
        std::mem::take(&mut self.pick_trace)
    }

    /// One block pass over `n` positions with the ring state as it is on
    /// entry. The think modes call this several times per layer and commit
    /// only the pass whose k/v the reference returns; the caller still owns
    /// `s.kk`/`s.vv` when this returns, so committing is its decision.
    fn block_forward(
        &mut self,
        li: usize,
        x: &mut [f32],
        n: usize,
        t0: usize,
        s: &mut Scratch,
        segs: &mut Segs,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        let cfg = self.cfg;
        let d = cfg.d;
        let h = cfg.heads;
        let hd = cfg.hd;
        let use_exp = !self.noexp;
        let use_gemm = self.gemm;
        let dbg = self.debug;
        let half_h0 = hd / 2;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut tseg = std::time::Instant::now();
        let xn = sized(&mut s.xn, n * d);
        let qkv = sized(&mut s.qkv, n * 3 * d);
        let q = sized(&mut s.q, n * h * hd);
        let kk = sized(&mut s.kk, n * h * hd);
        let vv = sized(&mut s.vv, n * h * hd);
        let att = sized(&mut s.att, n * h * hd);
        let sin_t = sized(&mut s.sin_t, n * half_h0);
        let cos_t = sized(&mut s.cos_t, n * half_h0);
        let lo = self.visible_from(t0);
        let cut = if self.st.n == 0 {
            0
        } else {
            lo.saturating_sub(self.st.k0).min(self.st.n)
        };
        let blk = &self.blocks[li];
        for i in 0..n {
            rmsnorm_row(
                &x[i * d..i * d + d],
                &blk.n1,
                &mut xn[i * d..i * d + d],
                d,
                RMS_EPS,
            );
        }
        if dbg && li == 0 {
            trace.push(("l0.xn".to_string(), xn[..d].to_vec()));
        }
        matmat_rows(
            &xn,
            n,
            &blk.qkv,
            blk.qkv_h.as_deref(),
            3 * d,
            d,
            qkv,
            self.exec.as_ref(),
            use_gemm,
        );
        let half_h = hd / 2;
        if li == 0 || !self.rope_shared {
            for i in 0..n {
                let pos = (t0 + i) as f64;
                for j in 0..half_h {
                    let f = pos * (blk.rope_inv[j] as f64);
                    let (s, c) = f.sin_cos();
                    sin_t[i * half_h + j] = s as f32;
                    cos_t[i * half_h + j] = c as f32;
                }
            }
        }
        for i in 0..n {
            for hh in 0..h {
                let base = i * 3 * d + hh * hd;
                let qd = (i * h + hh) * hd;
                rmsnorm_row(
                    &qkv[base..base + hd],
                    &blk.q_norm,
                    &mut q[qd..qd + hd],
                    hd,
                    RMS_EPS,
                );
                rope_with(
                    &mut q[qd..qd + hd],
                    &sin_t[i * half_h..(i + 1) * half_h],
                    &cos_t[i * half_h..(i + 1) * half_h],
                    hd,
                );
                rmsnorm_row(
                    &qkv[base + d..base + d + hd],
                    &blk.k_norm,
                    &mut kk[qd..qd + hd],
                    hd,
                    RMS_EPS,
                );
                rope_with(
                    &mut kk[qd..qd + hd],
                    &sin_t[i * half_h..(i + 1) * half_h],
                    &cos_t[i * half_h..(i + 1) * half_h],
                    hd,
                );
                vv[qd..qd + hd].copy_from_slice(&qkv[base + 2 * d..base + 2 * d + hd]);
            }
        }
        if dbg && li == 0 {
            trace.push(("l0.q0".to_string(), q[..hd].to_vec()));
            trace.push(("l0.k0".to_string(), kk[..hd].to_vec()));
        }
        segs.pre += tseg.elapsed();
        tseg = std::time::Instant::now();
        let acc = sized(&mut s.acc, hd);
        if n >= 16 {
            if let Some(pool) = self.exec.as_ref() {
                let q_ptr = q.as_ptr() as usize;
                let kk_ptr = kk.as_ptr() as usize;
                let vv_ptr = vv.as_ptr() as usize;
                let sk_ptr = blk.sink_k.as_ptr() as usize;
                let sv_ptr = blk.sink_v.as_ptr() as usize;
                let bk_ptr = self.st.k[li].as_ptr() as usize;
                let bv_ptr = self.st.v[li].as_ptr() as usize;
                let att_ptr = att.as_mut_ptr() as usize;
                let (sinks_, hd_, h_, cap_, cut_, nbank_, scale_, ring0_) = (
                    cfg.sinks,
                    hd,
                    h,
                    cfg.cap,
                    cut,
                    self.st.n,
                    scale,
                    self.st.ring0,
                );
                let items = n * h_;
                let nw = (pool.workers() * 2).min(items).max(1);
                // One accumulator per worker, carved from a step-owned
                // buffer: no job allocates its own.
                let acc_ptr = sized(&mut s.attn_acc, nw * hd).as_mut_ptr() as usize;
                pool.run_jobs((0..nw).map(move |j0| Job::Attend {
                    q: q_ptr,
                    kk: kk_ptr,
                    vv: vv_ptr,
                    sk: sk_ptr,
                    sv: sv_ptr,
                    bk: bk_ptr,
                    bv: bv_ptr,
                    out: att_ptr,
                    // acc_ptr is a byte address; each worker's slice is
                    // hd_ f32s, so the stride is hd_ elements, not bytes.
                    acc: acc_ptr + j0 * hd_ * std::mem::size_of::<f32>(),
                    n,
                    h: h_,
                    hd: hd_,
                    sinks: sinks_,
                    cap: cap_,
                    cut: cut_,
                    nbank: nbank_,
                    ring0: ring0_,
                    scale: scale_,
                    j0,
                    nw,
                    items,
                    use_exp,
                }));
            } else {
                for i in 0..n {
                    for hh in 0..h {
                        let qd = (i * h + hh) * hd;
                        attend_one(
                            &q[qd..qd + hd],
                            &kk,
                            &vv,
                            &blk.sink_k[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                            &blk.sink_v[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                            &self.st.k[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                            &self.st.v[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                            cut,
                            self.st.n,
                            self.st.ring0,
                            cfg.cap,
                            cfg.sinks,
                            hd,
                            h,
                            hh,
                            i,
                            scale,
                            use_exp,
                            acc,
                            &mut att[qd..qd + hd],
                        );
                    }
                }
            }
        } else {
            for i in 0..n {
                for hh in 0..h {
                    let qd = (i * h + hh) * hd;
                    attend_one(
                        &q[qd..qd + hd],
                        &kk,
                        &vv,
                        &blk.sink_k[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                        &blk.sink_v[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                        &self.st.k[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                        &self.st.v[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                        cut,
                        self.st.n,
                        self.st.ring0,
                        cfg.cap,
                        cfg.sinks,
                        hd,
                        h,
                        hh,
                        i,
                        scale,
                        use_exp,
                        acc,
                        &mut att[qd..qd + hd],
                    );
                }
            }
        }
        if dbg && li == 0 {
            trace.push(("l0.att0".to_string(), att[..hd].to_vec()));
        }
        segs.attn += tseg.elapsed();
        tseg = std::time::Instant::now();
        let oall = sized(&mut s.oall, n * d);
        matmat_rows(
            &att,
            n,
            &blk.out,
            blk.out_h.as_deref(),
            d,
            h * hd,
            oall,
            self.exec.as_ref(),
            use_gemm,
        );
        for i in 0..n {
            axpy(1.0, &oall[i * d..i * d + d], &mut x[i * d..i * d + d]);
        }

        if dbg && li == 0 {
            trace.push(("l0.out".to_string(), x[..d].to_vec()));
        }
        segs.out += tseg.elapsed();
        tseg = std::time::Instant::now();
        if let Some(sq) = if self.skip & 4 == 0 {
            blk.sq.as_ref()
        } else {
            None
        } {
            let nbank = self.st.bank.len() / d;
            if nbank > 0 {
                let qs_all = sized(&mut s.qs_all, n * d);
                matmat_rows(
                    &x,
                    n,
                    sq,
                    blk.sq_h.as_deref(),
                    d,
                    d,
                    qs_all,
                    self.exec.as_ref(),
                    use_gemm,
                );
                for i in 0..n {
                    let qs = &qs_all[i * d..i * d + d];
                    let sc = sized(&mut s.bank_sc, nbank);
                    for si in 0..nbank {
                        sc[si] = dot(qs, &self.st.bank[si * d..si * d + d], d);
                    }
                    softmax_inplace(sc, use_exp);
                    let sgv = dot(&x[i * d..i * d + d], blk.sg_w.as_ref().unwrap(), d) + blk.sg_b;
                    let gate = self.g_bank * sigmoid(sgv);
                    for si in 0..nbank {
                        let w = gate * sc[si];
                        axpy(
                            w,
                            &self.st.bank[si * d..si * d + d],
                            &mut x[i * d..i * d + d],
                        );
                    }
                }
            }
        }

        segs.bank += tseg.elapsed();
        tseg = std::time::Instant::now();
        let ff = cfg.ffn;
        // skipped in place rather than duplicated behind an `if`: the mask is
        // only ever used to bisect a parity difference
        if self.skip & 2 == 0 {
            let xm_all = sized(&mut s.xm_all, n * d);
            for i in 0..n {
                rmsnorm_row(
                    &x[i * d..i * d + d],
                    &blk.n2,
                    &mut xm_all[i * d..i * d + d],
                    d,
                    RMS_EPS,
                );
            }
            let h1_all = sized(&mut s.h1_all, n * ff);
            let h3_all = sized(&mut s.h3_all, n * ff);
            matmat_rows(
                &xm_all,
                n,
                &blk.w1,
                blk.w1_h.as_deref(),
                ff,
                d,
                h1_all,
                self.exec.as_ref(),
                use_gemm,
            );
            matmat_rows(
                &xm_all,
                n,
                &blk.w3,
                blk.w3_h.as_deref(),
                ff,
                d,
                h3_all,
                self.exec.as_ref(),
                use_gemm,
            );
            silu_mul(h1_all, &h3_all, use_exp);
            let o_all = sized(&mut s.o_all, n * d);
            matmat_rows(
                &h1_all,
                n,
                &blk.w2,
                blk.w2_h.as_deref(),
                d,
                ff,
                o_all,
                self.exec.as_ref(),
                use_gemm,
            );
            for i in 0..n {
                axpy(1.0, &o_all[i * d..i * d + d], &mut x[i * d..i * d + d]);
            }
        }

        if dbg && li == 0 {
            trace.push(("l0.mlp".to_string(), x[..d].to_vec()));
        }
        segs.ffn += tseg.elapsed();
        tseg = std::time::Instant::now();
        if let Some(pool) = if self.skip & 1 == 0 {
            self.pool.as_ref()
        } else {
            None
        } {
            let half = pool.half;
            let e_n = pool.experts;
            // Grouped path: router scores for all tokens in one GEMM,
            // then one GEMM per expert over its tokens (weights stream
            // once per group instead of once per token). The per-token
            // path remains for dbg traces and single-token steps.
            let grouped = !dbg && n > 1 && self.pool_group;
            if grouped {
                let sc_all = sized(&mut s.sc_all, n * e_n);
                matmat_rows(
                    &x,
                    n,
                    &pool.routers[li],
                    None,
                    e_n,
                    d,
                    sc_all,
                    self.exec.as_ref(),
                    use_gemm,
                );
                if s.groups.len() != e_n {
                    s.groups.resize_with(e_n, Vec::new);
                }
                for grp in s.groups.iter_mut() {
                    grp.clear();
                }
                let probs = sized(&mut s.probs, e_n);
                for i in 0..n {
                    probs.copy_from_slice(&sc_all[i * e_n..(i + 1) * e_n]);
                    softmax_inplace(probs, use_exp);
                    let order = identity_order(&mut s.order, e_n);
                    order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap());
                    let sel = &order[..pool.top_k.min(e_n)];
                    let tot: f32 = sel.iter().map(|e| probs[*e]).sum();
                    for &e in sel {
                        s.groups[e].push((i, probs[e] / tot));
                    }
                }
                let g = self.g_moe;
                for e in 0..e_n {
                    let grp = &s.groups[e];
                    if grp.is_empty() {
                        continue;
                    }
                    let m = grp.len();
                    let xg = sized(&mut s.xg, m * d);
                    for (r, &(tok, _)) in grp.iter().enumerate() {
                        xg[r * d..(r + 1) * d].copy_from_slice(&x[tok * d..(tok + 1) * d]);
                    }
                    let w1t: &[f32] = if pool.w1t.is_empty() {
                        &[]
                    } else {
                        &pool.w1t[e * d * 2 * half..(e + 1) * d * 2 * half]
                    };
                    let w1t_h = pool
                        .w1t_h
                        .as_deref()
                        .map(|h| &h[e * d * 2 * half..(e + 1) * d * 2 * half]);
                    let h_all = sized(&mut s.h_all, m * 2 * half);
                    matmat_rows(
                        xg,
                        m,
                        w1t,
                        w1t_h,
                        2 * half,
                        d,
                        h_all,
                        self.exec.as_ref(),
                        use_gemm,
                    );
                    let a_all = sized(&mut s.a_all, m * half);
                    for r in 0..m {
                        let hh = &s.h_all[r * 2 * half..(r + 1) * 2 * half];
                        let act = &mut a_all[r * half..(r + 1) * half];
                        act.copy_from_slice(&hh[..half]);
                        silu_mul(act, &hh[half..], use_exp);
                    }
                    let w2t: &[f32] = if pool.w2t.is_empty() {
                        &[]
                    } else {
                        &pool.w2t[e * half * d..(e + 1) * half * d]
                    };
                    let w2t_h = pool
                        .w2t_h
                        .as_deref()
                        .map(|h| &h[e * half * d..(e + 1) * half * d]);
                    let o_grp = sized(&mut s.o_grp, m * d);
                    matmat_rows(
                        &s.a_all,
                        m,
                        w2t,
                        w2t_h,
                        d,
                        half,
                        o_grp,
                        self.exec.as_ref(),
                        use_gemm,
                    );
                    for (r, &(tok, wgt)) in grp.iter().enumerate() {
                        let src = &s.o_grp[r * d..(r + 1) * d];
                        axpy(g * wgt, src, &mut x[tok * d..(tok + 1) * d]);
                    }
                }
            } else {
                for i in 0..n {
                    let sc = sized(&mut s.sc_all, e_n);
                    matvec(&x[i * d..i * d + d], &pool.routers[li], None, e_n, d, sc);
                    let probs = sized(&mut s.probs, e_n);
                    probs.copy_from_slice(sc);
                    softmax_inplace(probs, use_exp);
                    if dbg && li == 0 {
                        trace.push(("l0.probs".to_string(), probs.to_vec()));
                    }
                    let order = identity_order(&mut s.order, e_n);
                    order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap());
                    let sel = &order[..pool.top_k.min(e_n)];
                    let tot: f32 = sel.iter().map(|e| probs[*e]).sum();
                    let wof = sized(&mut s.wof, e_n);
                    wof.iter_mut().for_each(|v| *v = 0.0);
                    for &e in sel {
                        wof[e] += probs[e] / tot;
                    }
                    let hh = sized(&mut s.h_all, 2 * half);
                    let act = sized(&mut s.a_all, half);
                    let oe = sized(&mut s.o_grp, d);
                    // The experts read the same input: accumulate their outputs
                    // here and touch x once, at the end, the way the reference
                    // adds `g_moe * pool(x)` to a fresh tensor.
                    let out_i = sized(&mut s.out_i, d);
                    out_i.iter_mut().for_each(|v| *v = 0.0);
                    for e in 0..e_n {
                        if wof[e] == 0.0 {
                            continue;
                        }
                        // dot formulation over the load-time transposes
                        // (w1t is (2h, d) row-major): each output is a
                        // contiguous dot AVX2 kernel, no hh re-reads.
                        let w1t: &[f32] = if pool.w1t.is_empty() {
                            &[]
                        } else {
                            &pool.w1t[e * d * 2 * half..(e + 1) * d * 2 * half]
                        };
                        let w1t_h = pool
                            .w1t_h
                            .as_deref()
                            .map(|h| &h[e * d * 2 * half..(e + 1) * d * 2 * half]);
                        matvec(&x[i * d..i * d + d], w1t, w1t_h, 2 * half, d, hh);
                        // Same shape the grouped path uses: silu over the
                        // first half, gated by the second, eight lanes at a
                        // time. The scalar form called libm exp twice per
                        // element and measured 3-4% of a decode byte.
                        act.copy_from_slice(&hh[..half]);
                        silu_mul(act, &hh[half..2 * half], use_exp);
                        if dbg && li == 0 {
                            trace.push((format!("l0.hh{e}"), hh.to_vec()));
                            trace.push((format!("l0.act{e}"), act.to_vec()));
                        }
                        let w2t: &[f32] = if pool.w2t.is_empty() {
                            &[]
                        } else {
                            &pool.w2t[e * half * d..(e + 1) * half * d]
                        };
                        let w2t_h = pool
                            .w2t_h
                            .as_deref()
                            .map(|h| &h[e * half * d..(e + 1) * half * d]);
                        matvec(act, w2t, w2t_h, d, half, oe);
                        let w = wof[e];
                        axpy(w, &oe, out_i);
                    }
                    let g = self.g_moe;
                    axpy(g, out_i, &mut x[i * d..i * d + d]);
                }
            }
        }

        segs.pool += tseg.elapsed();
        if dbg && li == 0 {
            trace.push(("l0.pool".to_string(), x[..d].to_vec()));
        }
        if dbg {
            trace.push((format!("x{li}"), x[..d].to_vec()));
        }
    }

    /// Run every block once. `commit` writes this pass's k/v into the ring and
    /// adds its per-layer hidden states to the tile sums, which is what the
    /// reference returns from the final pass only.
    fn run_stack(
        &mut self,
        x: &mut [f32],
        n: usize,
        t0: usize,
        s: &mut Scratch,
        commit: bool,
        segs: &mut Segs,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        for li in 0..self.cfg.layers {
            self.block_forward(li, x, n, t0, s, segs, trace);
            if commit {
                self.commit_layer(li, x, n, &s.kk, &s.vv);
            }
        }
    }

    /// Commit one layer's k/v for this call and add its hidden state to the
    /// open tile's sums. `kk`/`vv` are the block kernel's per-position keys
    /// and values, still in the scratch they were written to.
    fn commit_layer(&mut self, li: usize, x: &[f32], n: usize, kk: &[f32], vv: &[f32]) {
        let d = self.cfg.d;
        for i in 0..n {
            axpy(1.0, &x[i * d..(i + 1) * d], &mut self.st.tile_sums[li][..d]);
        }
        self.commit_kv(li, n, kk, vv);
    }

    fn commit_kv(&mut self, li: usize, n: usize, kk: &[f32], vv: &[f32]) {
        let cfg = self.cfg;
        let h = cfg.heads;
        let hd = cfg.hd;
        for hh in 0..h {
            for i in 0..n {
                let phys = (self.st.ring0 + self.st.n + i) % cfg.cap;
                let dst = (hh * cfg.cap + phys) * hd;
                let src = (i * h + hh) * hd;
                self.st.k[li][dst..dst + hd].copy_from_slice(&kk[src..src + hd]);
                self.st.v[li][dst..dst + hd].copy_from_slice(&vv[src..src + hd]);
            }
        }
    }

    fn add_tile_sums(&mut self, li: usize, x: &[f32], n: usize) {
        let d = self.cfg.d;
        for i in 0..n {
            axpy(1.0, &x[i * d..(i + 1) * d], &mut self.st.tile_sums[li][..d]);
        }
    }

    /// Snapshot the mutable state a following chunk of `chunk_len`
    /// tokens will touch, for speculative verification rollback.
    /// KV slots the chunk's appends will overwrite are copied;
    /// slow memories are cloned only when the chunk may close a tile.
    /// The pointer history is always cloned: a replayed chunk must see
    /// exactly the keys and ids the first run saw.
    pub fn snapshot(&self, chunk_len: usize) -> SpecSnapshot {
        self.snapshot_inner(chunk_len, false)
    }

    /// A self-contained snapshot: the whole KV ring, the bank and the slow
    /// memories, for the C ABI handle snapshot that may be restored into a
    /// different handle. `snapshot` stays cheap by saving only one chunk.
    pub fn snapshot_full(&self) -> SpecSnapshot {
        self.snapshot_inner(self.cfg.cap, true)
    }

    fn snapshot_inner(&self, chunk_len: usize, full: bool) -> SpecSnapshot {
        let cfg = &self.cfg;
        assert!(
            chunk_len <= cfg.cap,
            "a snapshot chunk cannot exceed the ring"
        );
        let may_close = self.st.tile_n + chunk_len >= cfg.tile;
        // A tile close with summaries rewrites the whole carry, not just the
        // slots the next appends land on, so that snapshot saves every slot.
        let chunk_len = if cfg.summary_tiles > 0 && may_close {
            cfg.cap
        } else {
            chunk_len
        };
        let hd = cfg.hd;
        let start = (self.st.ring0 + self.st.n) % cfg.cap;
        let segs: Vec<(usize, usize)> = if start + chunk_len <= cfg.cap {
            vec![(start, chunk_len)]
        } else {
            vec![(start, cfg.cap - start), (0, chunk_len - (cfg.cap - start))]
        };
        let mut kv: Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)> = Vec::new();
        for li in 0..cfg.layers {
            for hh in 0..cfg.heads {
                for &(p0, len) in &segs {
                    let base = (hh * cfg.cap + p0) * hd;
                    kv.push((
                        li,
                        hh,
                        p0,
                        self.st.k[li][base..base + len * hd].to_vec(),
                        self.st.v[li][base..base + len * hd].to_vec(),
                    ));
                }
            }
        }
        // A full snapshot may be restored into a handle whose memories are
        // not the ones this tile clock left behind, so it cannot rely on the
        // next chunk closing a tile: save them unconditionally.
        let mems = if full || may_close {
            Some(self.st.mems.clone())
        } else {
            None
        };
        // A tile-valued index only mutates on a tile close, so a chunk that
        // cannot close one needs no copy of its table. The position-valued
        // modes store on every call, so they always save it. The small
        // bookkeeping is always kept because retrieval reads it every call.
        let per_call_index = self
            .index
            .as_ref()
            .map(|ix| ix.val != IndexVal::Tile)
            .unwrap_or(false);
        let index = if self.index.is_some() && (full || may_close || per_call_index) {
            self.index.as_ref().map(|ix| ix.st.clone())
        } else {
            None
        };
        SpecSnapshot {
            t: self.st.t,
            n: self.st.n,
            ring_full: chunk_len == cfg.cap,
            cap: cfg.cap,
            hd: cfg.hd,
            k0: self.st.k0,
            ring0: self.st.ring0,
            tile_n: self.st.tile_n,
            tile_sums: self.st.tile_sums.clone(),
            read_vec: self.st.read_vec.clone(),
            bank: self.st.bank.clone(),
            mems,
            kv,
            ptr_keys: self.st.ptr_keys.clone(),
            ptr_ids: self.st.ptr_ids.clone(),
            copy: self.copy_state.clone(),
            eng_hist: self.eng_hist.clone(),
            index,
            idx_hist: self
                .index
                .as_ref()
                .map(|ix| ix.hist.clone())
                .unwrap_or_default(),
            idx_tile_keys: self
                .index
                .as_ref()
                .map(|ix| ix.tile_keys.clone())
                .unwrap_or_default(),
            idx_pending: self.index.as_ref().and_then(|ix| ix.pending),
        }
    }

    pub fn restore(&mut self, snap: SpecSnapshot) {
        self.st.t = snap.t;
        self.st.n = snap.n;
        self.st.k0 = snap.k0;
        self.st.ring0 = snap.ring0;
        self.st.tile_n = snap.tile_n;
        self.st.tile_sums = snap.tile_sums;
        self.st.read_vec = snap.read_vec;
        self.st.bank = snap.bank;
        if let Some(m) = snap.mems {
            self.st.mems = m;
        }
        self.st.ptr_keys = snap.ptr_keys;
        self.st.ptr_ids = snap.ptr_ids;
        self.copy_state = snap.copy;
        self.eng_hist = snap.eng_hist;
        if let Some(ix) = self.index.as_mut() {
            if let Some(st) = snap.index {
                ix.st = st;
            }
            ix.hist = snap.idx_hist;
            ix.tile_keys = snap.idx_tile_keys;
            ix.pending = snap.idx_pending;
        }
        for (li, hh, p0, ks, vs) in snap.kv {
            let base = (hh * self.cfg.cap + p0) * self.cfg.hd;
            self.st.k[li][base..base + ks.len()].copy_from_slice(&ks);
            self.st.v[li][base..base + vs.len()].copy_from_slice(&vs);
        }
    }

    /// Fold this call's n-gram keys, keep the key history for the next call,
    /// buffer the keys for the tile close and, when the feature is on, read
    /// the index.
    ///
    /// `model/v6.py` `pack_keys`: the key is `(id + 1)` folded in base 261
    /// over the trailing `key_order` bytes, with -1 as the sentinel while
    /// fewer bytes exist. A slot only hits when `seen > 0` and its
    /// fingerprint is the whole key, so two n-grams colliding on a slot never
    /// read each other. Tile/next values are added to the input residual here
    /// (the reference's `_tile_embed`); byte/logit values are recorded for
    /// [`Self::index_apply`], which runs after the pointer and before the copy
    /// gate, matching `_head_biases`' `lg_adds`.
    fn index_observe(&mut self, tokens: &[u16], x: &mut [f32], s: &mut Scratch) {
        let Some(ix) = self.index.as_mut() else {
            return;
        };
        let d = self.cfg.d;
        let t0 = self.st.t;
        let n = tokens.len();
        let active = self.active_features & FEATURE_INDEX != 0;
        let mode = ix.val;
        s.ix_byte.clear();
        s.ix_w.clear();
        s.ix_logit.clear();
        if !active && mode != IndexVal::Tile {
            // A switched-off index must not store the waiting position later:
            // its next byte would be from a different stretch of the stream.
            ix.pending = None;
        }

        // A position-mode store waits for the next byte. The reference's
        // tile-tail store of the previous call ran before this call's
        // retrieval, so this does too.
        if active && mode != IndexVal::Tile {
            if let Some((key, pos)) = ix.pending.take() {
                let next = tokens[0] as usize;
                let vw = ix.vw;
                let mut row = vec![0f32; vw];
                match mode {
                    IndexVal::Next => {
                        row.copy_from_slice(&self.emb[next * d..(next + 1) * d]);
                    }
                    IndexVal::Byte => row[0] = next as f32,
                    IndexVal::Logit => row[next] = 1.0,
                    IndexVal::Tile => unreachable!(),
                }
                ix.store(&[key], &[pos], &row, vw);
            }
        }

        let start = ix.tile_keys.len();
        for (i, &tok) in tokens.iter().enumerate() {
            let p = t0 + i;
            let key = ix.key_for(tok);
            ix.tile_keys.push(key);
            if !active {
                continue;
            }
            // Positions before the first full key are the stream head: their
            // partial key aliases any stored n-gram ending in the same byte.
            if p + 1 < ix.order {
                if mode == IndexVal::Byte {
                    s.ix_byte.push(0);
                    s.ix_w.push(0.0);
                } else if mode == IndexVal::Logit {
                    s.ix_logit.resize(s.ix_logit.len() + VOCAB, 0.0);
                    s.ix_w.push(0.0);
                }
                continue;
            }
            let Some(slot) = ix.hit(key) else {
                if mode == IndexVal::Byte {
                    s.ix_byte.push(0);
                    s.ix_w.push(0.0);
                } else if mode == IndexVal::Logit {
                    s.ix_logit.resize(s.ix_logit.len() + VOCAB, 0.0);
                    s.ix_w.push(0.0);
                }
                continue;
            };
            match mode {
                IndexVal::Tile | IndexVal::Next => {
                    let raw = ix.st.row(slot);
                    let gate = sigmoid(dot(&ix.gate_w, raw, d) + ix.gate_b);
                    let proj = sized(&mut s.ix_proj, d);
                    matvec(raw, &ix.proj, None, d, d, proj);
                    let add = ix.g * gate;
                    for j in 0..d {
                        x[i * d + j] += add * (proj[j] as f64).tanh() as f32;
                    }
                }
                IndexVal::Byte => {
                    s.ix_byte.push(round_ties_even(ix.st.row(slot)[0]) as i64);
                    s.ix_w.push(1.0);
                }
                IndexVal::Logit => {
                    s.ix_logit.extend_from_slice(ix.st.row(slot));
                    s.ix_w.push(1.0);
                }
            }
        }

        // Position modes store every position of this call whose next byte is
        // inside the call, after the call's retrieval (`_tile_tail`). The last
        // position waits for the next call to supply its next byte. With one
        // tile per call this is exactly the full-forward tile-tail timing; a
        // call that is only part of a tile follows the reference's per-call
        // window semantics.
        if active && mode != IndexVal::Tile {
            let vw = ix.vw;
            let mut keys: Vec<i64> = Vec::new();
            let mut positions: Vec<i64> = Vec::new();
            let mut rows: Vec<f32> = Vec::new();
            for i in 0..n.saturating_sub(1) {
                let key = ix.tile_keys[start + i];
                if key == -1 {
                    continue;
                }
                keys.push(key);
                positions.push((t0 + i) as i64);
                let next = tokens[i + 1] as usize;
                match mode {
                    IndexVal::Next => {
                        rows.extend_from_slice(&self.emb[next * d..(next + 1) * d]);
                    }
                    IndexVal::Byte => rows.push(next as f32),
                    IndexVal::Logit => {
                        let off = rows.len();
                        rows.resize(off + VOCAB, 0.0);
                        rows[off + next] = 1.0;
                    }
                    IndexVal::Tile => unreachable!(),
                }
            }
            if !keys.is_empty() {
                ix.store(&keys, &positions, &rows, vw);
            }
            let key = ix.tile_keys[start + n - 1];
            if key != -1 {
                ix.pending = Some((key, (t0 + n - 1) as i64));
            }
        }
    }

    /// Apply the byte/logit index contributions this call retrieved. Runs
    /// after the pointer head and before the copy gate, the slot `_head_biases`
    /// gives `lg_adds`.
    fn index_apply(&self, n: usize, all_logits: bool, out: &mut [f32], s: &Scratch) {
        let Some(ix) = self.index.as_ref() else {
            return;
        };
        if s.ix_w.len() != n {
            return;
        }
        let w = ix.w;
        let (lo, hi) = if all_logits { (0, n) } else { (n - 1, n) };
        for i in lo..hi {
            let wt = w * s.ix_w[i];
            if wt == 0.0 {
                continue;
            }
            let row = if all_logits {
                &mut out[i * VOCAB..(i + 1) * VOCAB]
            } else {
                &mut out[..VOCAB]
            };
            match ix.val {
                IndexVal::Byte => {
                    // A stale or empty slot can hand back anything; the
                    // reference clamps before the scatter.
                    let b = s.ix_byte[i].clamp(0, VOCAB as i64 - 1) as usize;
                    row[b] += wt;
                }
                IndexVal::Logit => {
                    for v in 0..VOCAB {
                        row[v] += wt * s.ix_logit[i * VOCAB + v];
                    }
                }
                IndexVal::Tile | IndexVal::Next => {}
            }
        }
    }

    /// Scatter the closed tile's summary into the persistent index.
    ///
    /// `model/v6.py` `_tile_tail` stores the tile summary `z` at positions
    /// `local % tile >= key_order - 1` whose key is real. Three independent
    /// scatters over duplicate slots would let the fingerprint name one
    /// writer while the table holds another, so the last writer per slot wins
    /// for every field together.
    fn index_store(&mut self, z: &[f32]) {
        let Some(ix) = self.index.as_mut() else {
            return;
        };
        // Only tile mode stores a tile summary. Byte/logit/next values are
        // position-local and were already flushed by `index_observe`.
        if ix.val != IndexVal::Tile {
            ix.tile_keys.clear();
            return;
        }
        let tile_len = ix.tile_keys.len();
        let active = self.active_features & FEATURE_INDEX != 0;
        if !active || tile_len < 8 || tile_len != self.cfg.tile {
            ix.tile_keys.clear();
            return;
        }
        let vw = ix.vw;
        let order = ix.order;
        let t_end = self.st.t;
        let mut keys: Vec<i64> = Vec::new();
        let mut positions: Vec<i64> = Vec::new();
        for local in 0..tile_len {
            // Positions 0..key_order-2 of a tile have leading context in the
            // previous tile; the reference skips them for summary values.
            if local % self.cfg.tile < order - 1 {
                continue;
            }
            let key = ix.tile_keys[local];
            if key == -1 {
                continue;
            }
            keys.push(key);
            positions.push((t_end - tile_len + local) as i64);
        }
        let mut rows = vec![0f32; keys.len() * vw];
        for i in 0..keys.len() {
            rows[i * vw..(i + 1) * vw].copy_from_slice(z);
        }
        ix.store(&keys, &positions, &rows, vw);
        ix.tile_keys.clear();
    }

    /// Compress the carried K/V at a tile close (`model/carry.py`
    /// `compress_carry`): `[sink][summaries][recent]`, per layer and head.
    ///
    /// `slots=0` never reaches here, so the shipped arm's ring is untouched.
    /// The summary is written only after a whole tile has been appended, and
    /// the ring is sized to hold that tile plus the previous carry, so no
    /// trim can run before this does.
    fn compress_carry(&mut self, s: &mut Scratch) {
        let cfg = self.cfg;
        if cfg.summary_tiles == 0 || !self.summaries_active() || self.st.n <= cfg.win_kv {
            return;
        }
        let n = self.st.n;
        let h = cfg.heads;
        let hd = cfg.hd;
        let sink = cfg.sink_tiles.min(cfg.win_kv - 1);
        let recent = cfg.win_kv - sink;
        let end = n - recent;
        let body = end - sink;
        let rate = cfg.summary_rate.max(1);
        // A conv drops the tail shorter than its kernel; the mean path keeps
        // it as one short group.
        let avail = if self.summary.is_some() {
            body / rate
        } else {
            body.div_ceil(rate)
        };
        let take = cfg.summary_tiles.min(avail);
        let result_len = sink + take + recent;
        debug_assert!(result_len <= cfg.keep);
        let ring0 = self.st.ring0;
        let mut src_k = std::mem::take(&mut s.ct_src_k);
        let mut src_v = std::mem::take(&mut s.ct_src_v);
        let mut res_k = std::mem::take(&mut s.ct_res_k);
        let mut res_v = std::mem::take(&mut s.ct_res_v);
        src_k.resize(n * hd, 0.0);
        src_v.resize(n * hd, 0.0);
        res_k.resize(result_len * hd, 0.0);
        res_v.resize(result_len * hd, 0.0);
        for li in 0..cfg.layers {
            for hh in 0..h {
                for j in 0..n {
                    let phys = (ring0 + j) % cfg.cap;
                    let src = (hh * cfg.cap + phys) * hd;
                    src_k[j * hd..(j + 1) * hd]
                        .copy_from_slice(&self.st.k[li][src..src + hd]);
                    src_v[j * hd..(j + 1) * hd]
                        .copy_from_slice(&self.st.v[li][src..src + hd]);
                }
                res_k[..sink * hd].copy_from_slice(&src_k[..sink * hd]);
                res_v[..sink * hd].copy_from_slice(&src_v[..sink * hd]);
                if take > 0 {
                    let out_k = &mut res_k[sink * hd..(sink + take) * hd];
                    let out_v = &mut res_v[sink * hd..(sink + take) * hd];
                    match self.summary.as_ref() {
                        Some(conv) => {
                            conv_summaries(
                                &src_k[sink * hd..end * hd],
                                hd,
                                body,
                                rate,
                                &conv.weight,
                                &conv.bias,
                                take,
                                out_k,
                            );
                            conv_summaries(
                                &src_v[sink * hd..end * hd],
                                hd,
                                body,
                                rate,
                                &conv.weight,
                                &conv.bias,
                                take,
                                out_v,
                            );
                        }
                        None => {
                            pool_summaries(
                                &src_k[sink * hd..end * hd],
                                hd,
                                body,
                                rate,
                                take,
                                out_k,
                            );
                            pool_summaries(
                                &src_v[sink * hd..end * hd],
                                hd,
                                body,
                                rate,
                                take,
                                out_v,
                            );
                        }
                    }
                }
                for j in 0..recent {
                    let from = (end + j) * hd;
                    let to = (sink + take + j) * hd;
                    res_k[to..to + hd].copy_from_slice(&src_k[from..from + hd]);
                    res_v[to..to + hd].copy_from_slice(&src_v[from..from + hd]);
                }
                for j in 0..result_len {
                    let dst = (hh * cfg.cap + j) * hd;
                    self.st.k[li][dst..dst + hd].copy_from_slice(&res_k[j * hd..(j + 1) * hd]);
                    self.st.v[li][dst..dst + hd].copy_from_slice(&res_v[j * hd..(j + 1) * hd]);
                }
            }
        }
        s.ct_src_k = src_k;
        s.ct_src_v = src_v;
        s.ct_res_k = res_k;
        s.ct_res_v = res_v;
        // The carry is now contiguous from the ring's start at real stream
        // positions, so the mask's existing cut arithmetic applies unchanged.
        self.st.ring0 = 0;
        self.st.n = result_len;
        self.st.k0 = self.st.t - result_len;
    }

    fn close_tile(&mut self, s: &mut Scratch) {
        let cfg = self.cfg;
        let d = cfg.d;
        let tn = self.st.tile_n as f32;
        if s.ct_means.len() != cfg.layers {
            s.ct_means.resize_with(cfg.layers, Vec::new);
        }
        for l in 0..cfg.layers {
            let mrow = sized(&mut s.ct_means[l], d);
            for j in 0..d {
                mrow[j] = self.st.tile_sums[l][j] / tn;
            }
        }
        let w = sized(&mut s.ct_zp, cfg.layers);
        w.copy_from_slice(&self.zp_w);
        softmax_inplace(w, !self.noexp);
        let z = sized(&mut s.ct_z, d);
        let mix = sized(&mut s.ct_mix, d);
        mix.iter_mut().for_each(|v| *v = 0.0);
        for l in 0..cfg.layers {
            for j in 0..d {
                mix[j] += w[l] * s.ct_means[l][j];
            }
        }
        let g = self.g_zp;
        for j in 0..d {
            z[j] = ((1.0 - g) * s.ct_means[cfg.layers - 1][j] + g * mix[j]).tanh();
        }
        self.st.bank.extend_from_slice(z);

        let tile_idx = self.st.t / cfg.tile - 1;
        if let Some(slow) = &self.slow {
            let mems = &mut self.st.mems;
            let q = sized(&mut s.ct_q, d);
            let k = sized(&mut s.ct_k, d);
            let v = sized(&mut s.ct_v, d);
            matvec(z, &slow.wq, slow.wq_h.as_deref(), d, d, q);
            matvec(z, &slow.wk, slow.wk_h.as_deref(), d, d, k);
            matvec(z, &slow.wv, slow.wv_h.as_deref(), d, d, v);
            for j in 0..d {
                v[j] = v[j].tanh();
            }
            let mut kn = 0f64;
            for j in 0..d {
                kn += (k[j] as f64) * (k[j] as f64);
            }
            let kn = kn.sqrt() as f32 + 1e-6;
            for j in 0..d {
                k[j] /= kn;
            }
            let mut lvl = 0usize;
            for cand in (1..slow.levels).rev() {
                let mut step = 1usize;
                for _ in 0..cand {
                    step *= slow.branch;
                }
                if (tile_idx + 1) % step == 0 {
                    lvl = cand;
                    break;
                }
            }
            let m = &mems[lvl];
            let mk = sized(&mut s.ct_mk, d);
            for i in 0..d {
                let mut acc = 0f64;
                for j in 0..d {
                    acc += (m[i * d + j] as f64) * (k[j] as f64);
                }
                mk[i] = acc as f32;
            }
            let erase = sized(&mut s.ct_erase, d);
            let write = sized(&mut s.ct_write, d);
            for i in 0..d {
                let mut ae = slow.erase_b[i] as f64;
                let mut aw = slow.write_b[i] as f64;
                for j in 0..d {
                    ae += (slow.erase_w[i * d + j] as f64) * (z[j] as f64);
                    aw += (slow.write_w[i * d + j] as f64) * (z[j] as f64);
                }
                erase[i] = sigmoid(ae as f32);
                write[i] = sigmoid(aw as f32);
            }
            let upd = sized(&mut s.ct_upd, d * d);
            for i in 0..d {
                let dv = v[i] - mk[i];
                for j in 0..d {
                    upd[i * d + j] = dv * k[j];
                }
            }
            let mem = &mut mems[lvl];
            for i in 0..d {
                for j in 0..d {
                    mem[i * d + j] = erase[i] * mem[i * d + j] + write[i] * upd[i * d + j];
                }
            }
            let read = sized(&mut s.ct_read, d);
            read.iter_mut().for_each(|v| *v = 0.0);
            for l in 0..slow.levels {
                let g_l = slow.gates[l];
                let mem = &mems[l];
                for i in 0..d {
                    let mut acc = 0f64;
                    for j in 0..d {
                        acc += (mem[i * d + j] as f64) * (q[j] as f64);
                    }
                    read[i] += g_l * acc as f32;
                }
            }
            let rv = sized(&mut s.ct_rv, d);
            matvec(read, &slow.read_proj, slow.read_proj_h.as_deref(), d, d, rv);
            for j in 0..d {
                rv[j] = rv[j].tanh();
            }
            self.st.read_vec.copy_from_slice(rv);
        }

        // The tail grafts the tile feeds: the index stores the same summary
        // the bank just read, then the carry is compressed for the next tile.
        self.index_store(&s.ct_z);
        self.compress_carry(s);

        for l in 0..cfg.layers {
            for j in 0..d {
                self.st.tile_sums[l][j] = 0.0;
            }
        }
        self.st.tile_n = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shipped arm's dump when the test runs from a full checkout.
    fn shipped_dump() -> Option<&'static str> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../models/rebar-intent-v3d.pt.rs.bin"
        );
        std::path::Path::new(path).exists().then_some(path)
    }

    fn identity(d: usize) -> Vec<f32> {
        let mut m = vec![0f32; d * d];
        for i in 0..d {
            m[i * d + i] = 1.0;
        }
        m
    }

    /// A scratch path for a generated fixture. The repository's target tree
    /// is used instead of the system temp directory: /tmp is a tmpfs shared
    /// with every session on this machine, and when it fills a fixture write
    /// fails as if the test were wrong.
    fn test_tmp(tag: &str) -> String {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-tmp");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(format!("{tag}-{}.bin", std::process::id()))
            .to_string_lossy()
            .into_owned()
    }

    /// Build a one-float-per-tensor RBW1 dump so the loader can be exercised
    /// without a checkpoint.
    fn dump_with(tag: &str, entries: &[(&str, f32)]) -> String {
        let mut bytes = b"RBW1".to_vec();
        bytes.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for (name, value) in entries {
            bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&1u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let path = test_tmp(&format!("rbw-{tag}"));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    /// Append tensors to the shipped dump: the loader's optional-feature
    /// shapes are checked against the real trunk geometry, and the base dump
    /// is already on disk. The RBW1 format is a count followed by
    /// self-delimiting tensor records, so appending and bumping the count is
    /// the same file the Python dumper would have written.
    fn aug_dump(tag: &str, extra: &[(&str, Vec<usize>, Vec<f32>)]) -> Option<String> {
        let base = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../models/rebar-intent-v3d.pt.rs.bin"
        );
        let mut bytes = std::fs::read(base).ok()?;
        let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        bytes[4..8].copy_from_slice(&(count + extra.len() as u32).to_le_bytes());
        for (name, dims, data) in extra {
            bytes.extend_from_slice(&(name.len() as u32).to_le_bytes());
            bytes.extend_from_slice(name.as_bytes());
            bytes.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for dim in dims {
                bytes.extend_from_slice(&(*dim as u32).to_le_bytes());
            }
            assert_eq!(dims.iter().product::<usize>(), data.len());
            bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let path = test_tmp(&format!("rbw-aug-{tag}"));
        std::fs::write(&path, bytes).unwrap();
        Some(path)
    }

    /// Everything the copy gate and the engram need, with the trunk's own
    /// width: one hidden unit and a few buckets keep the fixture small.
    fn optional_tensors(d: usize) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
        let in_n = VOCAB + d + 1;
        let mut w0 = vec![0f32; 2 * in_n];
        for j in 0..in_n {
            w0[j] = ((j as f32) * 0.01).sin();
            w0[in_n + j] = ((j as f32) * 0.02).cos();
        }
        let buckets = 4;
        let mut tables = Vec::new();
        for o in 0..3 {
            for h in 0..buckets {
                for s in 0..4 {
                    tables.push((o as f32 + 1.0) * 0.1 * (h as f32 + 1.0) + s as f32 * 0.01);
                }
            }
        }
        let mut projs = Vec::new();
        for o in 0..3 {
            for v in 0..VOCAB {
                for s in 0..4 {
                    projs.push(((v + s + o) % 7) as f32 * 0.05);
                }
            }
        }
        vec![
            ("copy_gate.net.0.weight", vec![2, in_n], w0),
            ("copy_gate.net.0.bias", vec![2], vec![0.1, -0.2]),
            ("copy_gate.net.2.weight", vec![1, 2], vec![0.3, -0.4]),
            ("copy_gate.net.2.bias", vec![1], vec![0.05]),
            (
                "engram.tables.0.weight",
                vec![buckets, 4],
                tables[..16].to_vec(),
            ),
            (
                "engram.tables.1.weight",
                vec![buckets, 4],
                tables[16..32].to_vec(),
            ),
            (
                "engram.tables.2.weight",
                vec![buckets, 4],
                tables[32..].to_vec(),
            ),
            (
                "engram.proj.0.weight",
                vec![VOCAB, 4],
                projs[..VOCAB * 4].to_vec(),
            ),
            (
                "engram.proj.1.weight",
                vec![VOCAB, 4],
                projs[VOCAB * 4..2 * VOCAB * 4].to_vec(),
            ),
            (
                "engram.proj.2.weight",
                vec![VOCAB, 4],
                projs[2 * VOCAB * 4..].to_vec(),
            ),
            ("engram.proj.1.bias", vec![VOCAB], vec![0.01; VOCAB]),
        ]
    }

    /// A residual engram fixture (`model/engram.py`): two orders of two
    /// values, one bias-free projection into the trunk width, one gate. The
    /// absence of `engram.proj.<i>.weight` is what marks it residual.
    fn residual_tensors(d: usize) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
        let buckets = 8;
        let dim = 2;
        let orders = 2;
        let mut tables = Vec::new();
        for o in 0..orders {
            for h in 0..buckets {
                for s in 0..dim {
                    tables.push((o as f32 + 1.0) * 0.1 + h as f32 * 0.01 + s as f32 * 0.001);
                }
            }
        }
        let width = dim * orders;
        let mut proj = vec![0f32; d * width];
        for j in 0..d {
            for k in 0..width {
                proj[j * width + k] = ((j + k) % 5) as f32 * 0.01 - 0.02;
            }
        }
        let table = |o: usize| tables[o * buckets * dim..(o + 1) * buckets * dim].to_vec();
        vec![
            ("engram.tables.0.weight", vec![buckets, dim], table(0)),
            ("engram.tables.1.weight", vec![buckets, dim], table(1)),
            ("engram.proj.weight", vec![d, width], proj),
            ("engram.gate", vec![1], vec![1.0]),
        ]
    }

    /// A shipped-trunk dump augmented with the residual engram fixture, plus
    /// the trunk width its projection was built for.
    fn residual_dump(tag: &str) -> Option<(String, usize)> {
        let base = shipped_dump()?;
        let d = Decoder::load(base).ok()?.cfg.d;
        let path = aug_dump(tag, &residual_tensors(d))?;
        Some((path, d))
    }

    #[test]
    fn geometry_is_read_from_the_dump() {
        let path = dump_with(
            "geometry",
            &[("__geometry.window", 32.0), ("__geometry.tile", 32.0)],
        );
        let mut w = Weights::load(&path).unwrap();
        // Recorded entries win over the shipped arm's constants ...
        assert_eq!(
            geometry_value(&mut w, "window", DEFAULT_WINDOW).unwrap(),
            32
        );
        assert_eq!(geometry_value(&mut w, "tile", DEFAULT_TILE).unwrap(), 32);
        // ... an entry the dump does not carry keeps the old behavior ...
        assert_eq!(geometry_value(&mut w, "band", DEFAULT_BAND).unwrap(), 64);
        // ... and a zero is refused instead of dividing the tile clock by it.
        let zero_path = dump_with("geometry-zero", &[("__geometry.band", 0.0)]);
        let mut zero = Weights::load(&zero_path).unwrap();
        assert!(geometry_value(&mut zero, "band", DEFAULT_BAND).is_err());
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&zero_path);
    }

    /// The two key widths `v6.pack_keys` defines are accepted; anything else
    /// is refused by name instead of served against a different key space.
    #[test]
    fn key_order_geometry_accepts_only_8_and_16() {
        for (tag, value, want) in [("8", 8.0, Some(8)), ("16", 16.0, Some(16)),
                                  ("32", 32.0, None), ("frac", 8.5, None)] {
            let path = dump_with(&format!("key-order-{tag}"), &[("__geometry.key_order", value)]);
            let mut w = Weights::load(&path).unwrap();
            match want {
                Some(order) => assert_eq!(geometry_key_order(&mut w).unwrap(), order),
                None => {
                    let err = geometry_key_order(&mut w).unwrap_err();
                    assert!(err.contains("key_order"), "{err}");
                    assert!(err.contains(&format!("{value}")), "{err}");
                }
            }
            let _ = std::fs::remove_file(&path);
        }
        // Absent is the long-standing eight-byte default.
        let path = dump_with("key-order-none", &[]);
        let mut w = Weights::load(&path).unwrap();
        assert_eq!(geometry_key_order(&mut w).unwrap(), 8);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn default_feature_mask_is_every_loaded_feature() {
        assert_eq!(
            default_active_features(false, false, false, false, false),
            FEATURE_THINK
        );
        assert_eq!(
            default_active_features(true, false, false, false, false),
            FEATURE_POINTER | FEATURE_THINK
        );
        assert_eq!(
            default_active_features(false, true, false, false, false),
            FEATURE_COPY_GATE | FEATURE_THINK
        );
        assert_eq!(
            default_active_features(false, false, true, false, false),
            FEATURE_INDEX | FEATURE_THINK
        );
        assert_eq!(
            default_active_features(false, false, false, true, false),
            FEATURE_ENGRAM | FEATURE_THINK
        );
        assert_eq!(
            default_active_features(false, false, false, false, true),
            FEATURE_SUMMARIES | FEATURE_THINK
        );
        assert_eq!(
            default_active_features(true, true, true, true, true),
            FEATURE_POINTER
                | FEATURE_THINK
                | FEATURE_COPY_GATE
                | FEATURE_INDEX
                | FEATURE_ENGRAM
                | FEATURE_SUMMARIES
        );
    }

    #[test]
    fn optional_weights_load_and_features_switch_them() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let Some(path) = aug_dump("optional", &optional_tensors(d)) else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        assert_eq!(dec.features() & FEATURE_COPY_GATE, FEATURE_COPY_GATE);
        assert_eq!(dec.features() & FEATURE_ENGRAM, FEATURE_ENGRAM);
        assert!(dec.copy_active(), "loaded features start on");
        assert!(dec.engram_active());
        // The mask selects, it does not unload.
        dec.set_features(0);
        assert!(!dec.copy_active());
        assert!(!dec.engram_active());
        assert_eq!(dec.features() & FEATURE_COPY_GATE, FEATURE_COPY_GATE);
        dec.set_features(FEATURE_COPY_GATE);
        assert!(dec.copy_active());
        assert!(!dec.engram_active());
        // Like the think configuration, the mask survives reset.
        dec.reset();
        assert!(dec.copy_active());
        assert!(!dec.engram_active());
        let _ = std::fs::remove_file(&path);
    }

    /// Clearing the engram bit must leave the logits exactly as a handle
    /// without the engram weights: the feature is off, not merely reported
    /// off. Its byte history still advances, so the state stays usable if the
    /// caller switches it back on.
    #[test]
    fn engram_feature_mask_switches_the_prior() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let Some(path) = aug_dump("engram-mask", &optional_tensors(d)) else {
            return;
        };
        let toks = [1u16, 2, 3, 4, 5, 6, 7, 8];
        let mut on = Decoder::load(&path).unwrap();
        assert!(on.engram_active());
        let want_on = on.step_all(&toks);

        let keep_copy = FEATURE_COPY_GATE;
        let mut off = Decoder::load(&path).unwrap();
        off.set_features(keep_copy);
        assert!(!off.engram_active());
        let got_off = off.step_all(&toks);

        let mut none = Decoder::load(&path).unwrap();
        none.engram = None;
        none.set_features(keep_copy);
        let want_off = none.step_all(&toks);
        assert_eq!(got_off, want_off, "a disabled engram still moved the logits");
        assert_ne!(want_on, got_off, "the fixture's engram has no effect at all");
        // The history is session state, not a side effect of being enabled.
        assert_eq!(off.eng_hist.len(), 4);
        let _ = std::fs::remove_file(&path);
    }

    /// The residual variant rides the same feature bit but loads its own
    /// weights, and without recorded orders it uses the conventional (2, 3)
    /// prefix the Python loader also falls back to.
    #[test]
    fn residual_engram_loads_and_shares_the_feature_bit() {
        let Some((path, d)) = residual_dump("residual-load") else {
            return;
        };
        let dec = Decoder::load(&path).unwrap();
        assert!(
            dec.engram.is_none(),
            "the additive prior must not also load"
        );
        let eng = dec.res_engram.as_ref().expect("residual engram");
        assert_eq!(eng.buckets, 8);
        assert_eq!(eng.dim, 2);
        assert_eq!(eng.d, d);
        assert_eq!(eng.orders, vec![2, 3]);
        assert_eq!(eng.history_len(), 2);
        assert!(dec.features() & FEATURE_ENGRAM != 0);
        assert!(dec.engram_active());
        let _ = std::fs::remove_file(&path);
    }

    /// A recorded `__geometry.engram_orders` vector (the shape the dumper
    /// writes) overrides the (2, 3, ...) fallback, is paired with the tables
    /// in order, and a vector of the wrong length is refused instead of
    /// silently hashed with different orders.
    #[test]
    fn residual_engram_reads_recorded_orders() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let mut extra = residual_tensors(d);
        extra.push(("__geometry.engram_orders", vec![2], vec![2.0, 4.0]));
        let Some(path) = aug_dump("residual-orders", &extra) else {
            return;
        };
        let dec = Decoder::load(&path).unwrap();
        let eng = dec.res_engram.as_ref().expect("residual engram");
        assert_eq!(eng.orders, vec![2, 4], "the recorded vector was not read");
        assert_eq!(eng.history_len(), 3, "order 4 needs three prior bytes");

        // The order list indexes the tables: order j reads tables[j].
        let hash_ref = |ids: &[u16], t: usize, order: usize| -> usize {
            let mut h = 0u64;
            for off in (0..order).rev() {
                let idx = t as isize - off as isize;
                let id = if idx >= 0 { ids[idx as usize] as u64 } else { 0 };
                h = (h.wrapping_mul(1000003).wrapping_add(id)) % eng.buckets as u64;
            }
            ((h + order as u64 * 7919) % eng.buckets as u64) as usize
        };
        let ids = [9u16, 4, 7, 1];
        let t = 3;
        let mut cat = Vec::new();
        for (oi, &order) in eng.orders.iter().enumerate() {
            let h = hash_ref(&ids, t, order);
            cat.extend_from_slice(&eng.tables[oi][h * eng.dim..(h + 1) * eng.dim]);
        }
        let mut want = vec![0f32; d];
        for j in 0..d {
            let mut acc = 0f32;
            for k in 0..cat.len() {
                acc += cat[k] * eng.proj[j * cat.len() + k];
            }
            want[j] = eng.gate.tanh() * acc;
        }
        let mut got = vec![0f32; d];
        eng.add_row(&ids, t, &mut got);
        assert_eq!(got, want);
        let _ = std::fs::remove_file(&path);

        // A recorded vector that does not name every table is an error.
        let mut bad = residual_tensors(d);
        bad.push((
            "__geometry.engram_orders",
            vec![3],
            vec![2.0, 3.0, 4.0],
        ));
        let Some(path) = aug_dump("residual-orders-bad", &bad) else {
            return;
        };
        let err = match Decoder::load(&path) {
            Ok(_) => panic!("a three-entry order vector loaded for two tables"),
            Err(e) => e,
        };
        assert!(err.contains("engram_orders"), "{err}");
        assert!(err.contains('3'), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// A zero gate and a cleared feature bit both leave the input embeddings
    /// exactly as a handle without the residual engram; the history advances
    /// either way.
    #[test]
    fn residual_engram_mask_and_gate_switch_the_embedding() {
        let Some((path, _)) = residual_dump("residual-mask") else {
            return;
        };
        let toks = [1u16, 2, 3, 4, 5, 6, 7, 8];
        let mut dec = Decoder::load(&path).unwrap();
        let on = dec.step_all(&toks);
        let saved = dec.res_engram.take();
        dec.reset();
        let plain = dec.step_all(&toks);
        dec.res_engram = saved;
        assert_ne!(on, plain, "the fixture's residual engram has no effect");

        dec.reset();
        dec.res_engram.as_mut().unwrap().gate = 0.0;
        assert_eq!(
            dec.step_all(&toks),
            plain,
            "a zero gate moved the embedding"
        );

        dec.reset();
        dec.res_engram.as_mut().unwrap().gate = 1.0;
        dec.set_features(0);
        assert_eq!(
            dec.step_all(&toks),
            plain,
            "a disabled residual engram moved the embedding"
        );
        assert_eq!(dec.eng_hist.len(), 2, "history advances while disabled");
        let _ = std::fs::remove_file(&path);
    }

    /// `_tile_embed` hands the engram one tile's ids, so the hash of a tile's
    /// opening positions folds a zero prefix: history must not cross the tile
    /// boundary, and it advances even while the feature is off.
    #[test]
    fn residual_engram_history_is_tile_local() {
        let Some((path, _)) = residual_dump("residual-tile") else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        let tile = dec.cfg.tile;
        let warm: Vec<u16> = (0..tile).map(|i| 256 + (i % 4) as u16).collect();
        let _ = dec.step(&warm);
        assert_eq!(dec.st.tile_n, 0, "the call closed the tile");
        assert_eq!(dec.eng_hist, warm[tile - 2..].to_vec());

        let _ = dec.step(&[259u16]);
        assert_eq!(
            dec.eng_hist,
            vec![259],
            "the new tile kept the previous tile's bytes"
        );

        dec.set_features(0);
        let _ = dec.step(&[1u16, 2, 3]);
        assert_eq!(dec.eng_hist, vec![2, 3]);
        let _ = std::fs::remove_file(&path);
    }

    /// The tile-local history is session state: a snapshot carries it, a
    /// restore brings it back, and a reset clears it while keeping the mask.
    #[test]
    fn residual_engram_state_reset_and_snapshot() {
        let Some((path, _)) = residual_dump("residual-snap") else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        let warm = [256u16, 1, 2, 3, 4, 5];
        let _ = dec.step(&warm);
        assert_eq!(dec.eng_hist, vec![4, 5]);
        let snap = dec.snapshot_full();
        let probe = [6u16, 7, 8];
        let first = dec.step_all(&probe);
        dec.restore(snap.clone());
        let second = dec.step_all(&probe);
        assert_eq!(first, second, "residual engram state did not replay");
        dec.eng_hist.push(99);
        dec.restore(snap);
        assert_ne!(dec.eng_hist.last(), Some(&99));
        dec.reset();
        assert!(dec.eng_hist.is_empty());
        assert!(dec.engram_active(), "reset keeps the feature mask");
        let _ = std::fs::remove_file(&path);
    }

    /// A residual engram missing its tables, or mixed with the additive
    /// variant's projections, is a load error that names the engram.
    #[test]
    fn residual_engram_malformed_weights_are_refused() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let lone = [("engram.proj.weight", vec![d, 4], vec![0f32; d * 4])];
        let Some(path) = aug_dump("residual-lone-proj", &lone) else {
            return;
        };
        let err = match Decoder::load(&path) {
            Ok(_) => panic!("expected a load error"),
            Err(e) => e,
        };
        assert!(err.contains("engram"), "{err}");
        let _ = std::fs::remove_file(&path);

        let mut mixed = residual_tensors(d);
        mixed.push((
            "engram.proj.0.weight",
            vec![VOCAB, 4],
            vec![0f32; VOCAB * 4],
        ));
        let Some(path) = aug_dump("residual-mixed", &mixed) else {
            return;
        };
        let err = match Decoder::load(&path) {
            Ok(_) => panic!("expected a load error"),
            Err(e) => e,
        };
        assert!(err.contains("one variant"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// The copy gate's bit is a real switch: cleared, the row is exactly the
    /// trunk row a handle without the gate weights gives.
    #[test]
    fn copy_feature_mask_switches_the_mixer() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let Some(path) = aug_dump("copy-mask", &optional_tensors(d)) else {
            return;
        };
        // Eight repeating bytes so the streaming index has a completed
        // 8-gram and a hit is possible.
        let toks = [9u16, 8, 7, 6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2];
        let keep_engram = FEATURE_ENGRAM;
        let mut on = Decoder::load(&path).unwrap();
        assert!(on.copy_active());
        on.set_features(keep_engram);
        assert!(!on.copy_active());
        let off = on.step_all(&toks);

        let mut bare = Decoder::load(&path).unwrap();
        bare.copy_gate = None;
        bare.set_features(keep_engram);
        assert_eq!(off, bare.step_all(&toks), "a disabled copy gate still mixed");

        let mut live = Decoder::load(&path).unwrap();
        live.set_features(keep_engram | FEATURE_COPY_GATE);
        assert_ne!(live.step_all(&toks), off, "the fixture's gate never opened");
        let _ = std::fs::remove_file(&path);
    }

    /// What a changed feature bit must take with it: every field the feature
    /// accumulates, and the index back on the loaded table (sharing its pages).
    fn assert_feature_cleared(dec: &Decoder, bit: u32) {
        use std::sync::Arc;
        match bit {
            FEATURE_POINTER => {
                assert!(dec.st.ptr_keys.is_empty(), "pointer keys survived");
                assert!(dec.st.ptr_ids.is_empty(), "pointer ids survived");
            }
            FEATURE_COPY_GATE => {
                assert!(dec.copy_state.ids.is_empty(), "copy history survived");
                assert_eq!(dec.copy_state.stored_upto, 0, "copy clock survived");
                assert_eq!(dec.copy_state.index.entries(), 0, "copy table survived");
            }
            FEATURE_INDEX => {
                let ix = dec.index.as_ref().unwrap();
                assert!(ix.hist.is_empty(), "index key history survived");
                assert!(ix.tile_keys.is_empty(), "index tile keys survived");
                assert!(ix.pending.is_none(), "index pending store survived");
                assert_eq!(ix.st.tick, ix.base.tick, "index clock survived");
                assert!(
                    ix.st
                        .pages
                        .iter()
                        .zip(&ix.base.pages)
                        .all(|(a, b)| Arc::ptr_eq(a, b)),
                    "index state is not the shared loaded table"
                );
            }
            FEATURE_ENGRAM => assert!(dec.eng_hist.is_empty(), "engram history survived"),
            _ => unreachable!("not a stateful optional feature: {bit:#x}"),
        }
    }

    /// The same clearing done by hand, so the toggle can be compared against
    /// something other than itself.
    fn clear_feature_state(dec: &mut Decoder, bit: u32) {
        match bit {
            FEATURE_POINTER => {
                dec.st.ptr_keys.clear();
                dec.st.ptr_ids.clear();
            }
            FEATURE_COPY_GATE => dec.copy_state.reset(),
            FEATURE_INDEX => {
                let ix = dec.index.as_mut().unwrap();
                ix.st = ix.base.clone();
                ix.hist.clear();
                ix.tile_keys.clear();
                ix.pending = None;
            }
            FEATURE_ENGRAM => dec.eng_hist.clear(),
            _ => unreachable!("not a stateful optional feature: {bit:#x}"),
        }
    }

    /// A feature bit toggled mid-stream takes its session state with it, so a
    /// re-enabled feature starts clean instead of reading a stale past.
    #[test]
    fn feature_toggles_clear_their_state_midstream() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let mut extra = optional_tensors(d);
        extra.extend(index_extra(d, 256, 5, 21));
        let Some(path) = aug_dump("toggle-state", &extra) else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        dec.ptr = Some(Pointer {
            q: identity(d),
            k: identity(d),
            gate_w: vec![0.01; d],
            gate_b: 0.1,
            temp: 1.0,
        });
        dec.set_features(dec.active_features | FEATURE_POINTER);
        let all = dec.active_features;
        let warm: Vec<u16> = (0..dec.cfg.tile)
            .map(|i| ((i * 19 + 7) % 256) as u16)
            .collect();
        for chunk in warm.chunks(dec.cfg.band) {
            let _ = dec.step(chunk);
        }
        assert!(!dec.st.ptr_ids.is_empty() && !dec.copy_state.ids.is_empty());
        assert!(!dec.eng_hist.is_empty());
        assert!(!dec.index.as_ref().unwrap().hist.is_empty());

        let probe = [11u16, 13, 17];
        let off_toks = [3u16, 5, 7];
        for bit in [
            FEATURE_POINTER,
            FEATURE_COPY_GATE,
            FEATURE_INDEX,
            FEATURE_ENGRAM,
        ] {
            let snap = dec.snapshot_full();
            dec.set_features(all & !bit);
            assert_feature_cleared(&dec, bit);
            let _ = dec.step(&off_toks);
            dec.set_features(all);
            assert_feature_cleared(&dec, bit);
            let got = dec.step_all(&probe);

            // The same off-step, then the mask switched on without the
            // toggle's clearing, then the clear done by hand.
            dec.restore(snap.clone());
            dec.set_features(all & !bit);
            let _ = dec.step(&off_toks);
            dec.active_features = all;
            clear_feature_state(&mut dec, bit);
            let want = dec.step_all(&probe);
            assert_eq!(got, want, "toggle of {bit:#x} left stale state");

            // A snapshot taken before the toggle still restores and replays.
            dec.restore(snap.clone());
            if let Some(saved) = snap.index.as_ref() {
                assert!(
                    dec.index
                        .as_ref()
                        .unwrap()
                        .st
                        .pages
                        .iter()
                        .zip(&saved.pages)
                        .all(|(a, b)| std::sync::Arc::ptr_eq(a, b)),
                    "restore copied the index instead of sharing pages"
                );
            }
            let first = dec.step_all(&probe);
            dec.restore(snap);
            assert_eq!(
                dec.step_all(&probe),
                first,
                "snapshot after a {bit:#x} toggle did not replay"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    /// The summarised carry is a compressed ring: once a tile close pooled it
    /// there is no way back, so changing the bit restarts the session instead
    /// of resuming a ring that no longer means what it did.
    #[test]
    fn summary_feature_toggle_restarts_the_session() {
        let Some(base) = shipped_dump() else { return };
        let probe = Decoder::load(base).unwrap();
        let (d, heads) = (probe.cfg.d, probe.cfg.heads);
        let Some(path) = aug_dump("toggle-sum", &summary_extra(d, heads, 4, 2, 2, false)) else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        let all = dec.active_features;
        assert!(dec.summaries_active());
        let warm: Vec<u16> = (0..2 * dec.cfg.tile)
            .map(|i| ((i * 7 + 11) % 256) as u16)
            .collect();
        for chunk in warm.chunks(dec.cfg.band) {
            let _ = dec.step(chunk);
        }
        assert_eq!(dec.position(), warm.len());
        let snap = dec.snapshot_full();
        dec.set_features(all & !FEATURE_SUMMARIES);
        assert_eq!(
            dec.position(),
            0,
            "changing the summary bit restarts the session"
        );
        dec.set_features(all);
        assert_eq!(dec.position(), 0);
        let toks = [9u16, 8, 7, 6];
        let got = dec.step_all(&toks);
        let mut fresh = Decoder::load(&path).unwrap();
        assert_eq!(
            got,
            fresh.step_all(&toks),
            "the restarted session is a fresh one"
        );
        dec.restore(snap);
        assert_eq!(dec.position(), warm.len());
        assert!(dec.summaries_active());
        let _ = std::fs::remove_file(&path);
    }

    /// The think bit is a real switch too: with the bit cleared a configured
    /// damped mode leaves the plain stack's row.
    #[test]
    fn think_feature_mask_switches_the_mode() {
        let Some(path) = shipped_dump() else { return };
        let toks = [32u16, 33, 34, 35];
        let mut plain = Decoder::load(path).unwrap();
        let want = plain.step_all(&toks);

        let mut off = Decoder::load(path).unwrap();
        assert!(off.set_think(2, 3, 0.5, -1, -1));
        off.set_features(0);
        assert!(!off.think_active());
        assert_eq!(off.step_all(&toks), want, "a disabled think mode still ran");

        let mut on = Decoder::load(path).unwrap();
        assert!(on.set_think(2, 3, 0.5, -1, -1));
        assert_ne!(on.step_all(&toks), want, "the damped mode had no effect");
    }

    #[test]
    fn invalid_optional_weight_shapes_are_load_errors() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let bad_gate = [("copy_gate.net.0.weight", vec![2, 3], vec![0f32; 6])];
        let Some(path) = aug_dump("bad-gate", &bad_gate) else {
            return;
        };
        let err = match Decoder::load(&path) {
            Ok(_) => panic!("expected a load error"),
            Err(e) => e,
        };
        assert!(err.contains("copy_gate.net.0.weight"), "{err}");
        let _ = std::fs::remove_file(&path);

        let bad_table = [("engram.tables.0.weight", vec![4, 3], vec![0f32; 12])];
        let Some(path) = aug_dump("bad-engram", &bad_table) else {
            return;
        };
        let err = match Decoder::load(&path) {
            Ok(_) => panic!("expected a load error"),
            Err(e) => e,
        };
        assert!(err.contains("engram.tables.0.weight"), "{err}");
        let _ = std::fs::remove_file(&path);

        // A missing partner tensor is named, not read as a neighbour.
        let lonely = [(
            "copy_gate.net.0.weight",
            vec![1, VOCAB + d + 1],
            vec![0f32; VOCAB + d + 1],
        )];
        let Some(path) = aug_dump("lonely-gate", &lonely) else {
            return;
        };
        let err = match Decoder::load(&path) {
            Ok(_) => panic!("expected a load error"),
            Err(e) => e,
        };
        assert!(err.contains("copy_gate.net.0.bias"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// The copy index and the engram history are session state: a snapshot
    /// carries them, a restore brings them back, and a reset clears them
    /// while leaving the weights and the feature mask in place.
    #[test]
    fn copy_and_engram_state_reset_and_snapshot() {
        let Some(path) = shipped_dump() else { return };
        let mut dec = Decoder::load(path).unwrap();
        let d = dec.cfg.d;
        dec.copy_gate = Some(CopyGate {
            w0: vec![0.0; VOCAB + d + 1],
            b0: vec![0.0],
            w2: vec![0.0],
            b2: 0.0,
            hidden: 1,
            d,
        });
        dec.engram = Some(Engram {
            buckets: 4,
            tables: (0..3)
                .map(|o| (0..16).map(|i| (o + i) as f32 * 0.01).collect())
                .collect(),
            projs: (0..3).map(|_| vec![0.02; VOCAB * 4]).collect(),
            biases: vec![None, None, None],
        });
        dec.set_features(0xffff_ff00);
        assert!(dec.copy_active() && dec.engram_active());

        let warm = [3u16, 4, 5, 6, 7, 8, 9, 10, 3, 4, 5, 6, 7, 8, 9];
        let _ = dec.step(&warm);
        assert_eq!(dec.copy_state.ids.len(), warm.len());
        assert!(!dec.eng_hist.is_empty());
        let snap = dec.snapshot_full();

        let probe = [11u16, 12, 13];
        let first = dec.step_all(&probe);
        dec.restore(snap.clone());
        assert_eq!(dec.copy_state.ids.len(), warm.len());
        let second = dec.step_all(&probe);
        assert_eq!(first, second, "copy/engram state did not replay");

        // A mutation of the live state is undone by the snapshot, and the
        // snapshot is cloned rather than consumed.
        dec.copy_state.ids.push(99);
        dec.eng_hist.push(99);
        dec.restore(snap);
        assert_eq!(dec.copy_state.ids.len(), warm.len());
        assert_ne!(dec.eng_hist.last(), Some(&99));

        dec.reset();
        assert!(dec.copy_state.ids.is_empty());
        assert!(dec.copy_state.index.entries() == 0);
        assert_eq!(dec.copy_state.stored_upto, 0);
        assert!(dec.eng_hist.is_empty());
        assert!(dec.copy_active(), "reset keeps the feature mask");
    }

    /// Deterministic filler for a fixture tensor.
    fn fill(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (((s >> 8) as f32) / 16777216.0 - 0.5) * scale
            })
            .collect()
    }

    /// One head's carried keys in logical order.
    fn carry_logical(dec: &Decoder, li: usize, hh: usize) -> Vec<f32> {
        let cfg = dec.cfg;
        let mut out = Vec::with_capacity(dec.st.n * cfg.hd);
        for j in 0..dec.st.n {
            let phys = (dec.st.ring0 + j) % cfg.cap;
            let base = (hh * cfg.cap + phys) * cfg.hd;
            out.extend_from_slice(&dec.st.k[li][base..base + cfg.hd]);
        }
        out
    }

    /// `pack_keys` for a whole stream, independent of the decoder: base-261
    /// fold of (id+1) over the trailing eight bytes, newest first, -1 before
    /// the eighth.
    fn pack8_ref(bytes: &[u16]) -> Vec<i64> {
        let mut keys = Vec::with_capacity(bytes.len());
        for p in 0..bytes.len() {
            if p < 7 {
                keys.push(-1);
            } else {
                let mut key = 0i64;
                for &b in bytes[p - 7..=p].iter().rev() {
                    key = key.wrapping_mul(261).wrapping_add(b as i64 + 1);
                }
                keys.push(key);
            }
        }
        keys
    }

    /// The four 16-bit f32 limbs of `v`, low first: what the dumper writes as
    /// `__i64.<name>.0..3` (two's complement, so negatives are all-ones high).
    fn i64_limbs(v: i64) -> Vec<f32> {
        (0..4)
            .map(|i| (((v as u64) >> (16 * i)) & 0xFFFF) as f32)
            .collect()
    }

    /// Geometry and (optionally) a one-tap conv that keeps summary channel 0
    /// equal to the first key of each pooled group.
    fn summary_extra(
        d: usize,
        heads: usize,
        slots: usize,
        rate: usize,
        sink: usize,
        conv: bool,
    ) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
        assert_eq!(rate, 2, "the fixture names summary_conv.convs.2");
        let hd = d / heads;
        let mut out: Vec<(&'static str, Vec<usize>, Vec<f32>)> = vec![
            ("__geometry.summary_tiles", vec![1], vec![slots as f32]),
            ("__geometry.summary_rate", vec![1], vec![rate as f32]),
        ];
        if sink > 0 {
            out.push(("__geometry.sink_tiles", vec![1], vec![sink as f32]));
        }
        if conv {
            let mut w = vec![0f32; hd * hd * rate];
            w[0] = 1.0; // out 0 reads in 0 at kernel tap 0
            out.push(("summary_conv.convs.2.weight", vec![hd, hd, rate], w));
            out.push(("summary_conv.convs.2.bias", vec![hd], vec![0.0; hd]));
        }
        out
    }

    /// Index projections plus a trained-looking table state.
    fn index_extra(d: usize, size: usize, tick: i64, seed: u32) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
        index_extra_width(d, size, tick, seed, d)
    }

    /// The same index fixture with an explicit table value width, for the
    /// byte (1) and logit (VOCAB) modes.
    fn index_extra_width(
        d: usize,
        size: usize,
        tick: i64,
        seed: u32,
        vw: usize,
    ) -> Vec<(&'static str, Vec<usize>, Vec<f32>)> {
        vec![
            ("idx_proj.weight", vec![d, d], fill(d * d, seed, 0.08)),
            ("idx_gate.weight", vec![1, d], fill(d, seed + 1, 0.2)),
            ("idx_gate.bias", vec![1], vec![0.05]),
            ("index_state.table", vec![size, vw], fill(size * vw, seed + 2, 0.5)),
            ("index_state.seen", vec![size, 1], vec![1.0; size]),
            (
                "index_state.fp",
                vec![size],
                (0..size).map(|i| (i as f32) - 1.0).collect(),
            ),
            (
                "index_state.pos",
                vec![size],
                (0..size).map(|i| (i as f32) * 3.0 - 1.0).collect(),
            ),
            (
                "index_state.age",
                vec![size],
                (0..size).map(|i| (i % 5) as f32).collect(),
            ),
            ("__geometry.index_tick", vec![1], vec![tick as f32]),
        ]
    }

    /// A persistent index with empty state, for the store/key unit tests.
    fn tiny_index(
        order: usize,
        ways: usize,
        size: usize,
        vw: usize,
        val: IndexVal,
    ) -> PersistentIndex {
        let st = IndexState::new(size, vw, 0);
        PersistentIndex {
            size,
            ways,
            vw,
            val,
            w: 4.0,
            order,
            proj: Vec::new(),
            gate_w: Vec::new(),
            gate_b: 0.0,
            g: 1.0,
            st: st.clone(),
            base: st,
            hist: Vec::new(),
            tile_keys: Vec::new(),
            pending: None,
        }
    }

    /// A tile close with summary slots rewrites the carry to
    /// [sink][pooled summaries][recent], and a snapshot taken after it
    /// replays identically.
    #[test]
    fn summary_carry_pools_and_keeps_the_ring_invariants() {
        let Some(base) = shipped_dump() else { return };
        let probe = Decoder::load(base).unwrap();
        let (d, heads, hd) = (probe.cfg.d, probe.cfg.heads, probe.cfg.hd);
        let (slots, rate, sink) = (4usize, 2usize, 2usize);
        let Some(on_path) = aug_dump("sum-on", &summary_extra(d, heads, slots, rate, sink, false))
        else {
            return;
        };
        let mut on = Decoder::load(&on_path).unwrap();
        let mut off = Decoder::load(&on_path).unwrap();
        off.set_features(0);
        assert!(on.summaries_active() && !off.summaries_active());
        assert_eq!(on.features() & FEATURE_SUMMARIES, FEATURE_SUMMARIES);
        let cfg = on.cfg;
        assert!(cfg.summary_tiles == slots && cfg.sink_tiles == sink);
        assert!(cfg.keep >= cfg.win_kv + slots + cfg.tile);
        assert!(cfg.cap >= cfg.keep + cfg.band);
        let n_tiles = 3usize;
        let prompt: Vec<u16> = (0..n_tiles * cfg.tile)
            .map(|i| ((i * 7 + 11) % 256) as u16)
            .collect();
        for &b in &prompt {
            let _ = on.step(&[b]);
            let _ = off.step(&[b]);
        }
        assert_eq!(off.st.n, n_tiles * cfg.tile, "the control never compresses");
        assert_eq!(on.st.n, cfg.win_kv + slots);
        assert_eq!(on.st.ring0, 0);
        assert_eq!(on.st.k0, on.st.t - on.st.n);
        let n = off.st.n;
        let recent = cfg.win_kv - sink;
        let end = n - recent;
        let groups = (end - sink).div_ceil(rate);
        assert!(groups >= slots);
        for li in 0..cfg.layers {
            for hh in 0..heads {
                let got = carry_logical(&on, li, hh);
                let all = carry_logical(&off, li, hh);
                let mut want: Vec<f32> = Vec::new();
                want.extend_from_slice(&all[..sink * hd]);
                for t in 0..slots {
                    let g = groups - slots + t;
                    let start = (sink + g * rate) * hd;
                    for o in 0..hd {
                        let mut acc = 0f64;
                        for q in 0..rate {
                            acc += all[start + q * hd + o] as f64;
                        }
                        want.push((acc / rate as f64) as f32);
                    }
                }
                want.extend_from_slice(&all[end * hd..]);
                assert_eq!(got, want, "layer {li} head {hh}");
            }
        }
        // A snapshot taken after the compressed carry replays the same
        // continuation, and a reset starts the whole prompt over.
        let snap = on.snapshot_full();
        let probe = [1u16, 2, 3, 4, 5];
        let first = on.step_all(&probe);
        on.restore(snap);
        assert_eq!(on.st.n, cfg.win_kv + slots);
        assert_eq!(on.step_all(&probe), first, "summary carry did not replay");
        on.reset();
        assert_eq!(on.st.n, 0);
        let mut fresh = Decoder::load(&on_path).unwrap();
        for &b in &prompt {
            let _ = on.step(&[b]);
            let _ = fresh.step(&[b]);
        }
        assert_eq!(on.step_all(&probe), fresh.step_all(&probe));
        let _ = std::fs::remove_file(&on_path);
    }

    /// A speculative snapshot taken mid-tile must replay a continuation that
    /// CLOSES the tile: the close rewrites the whole carry, so the snapshot
    /// has to save every ring slot, not only the ones the next appends land
    /// on. (The compaction writes from slot 0, far behind the append point.)
    #[test]
    fn summary_snapshot_across_a_tile_close_replays() {
        let Some(base) = shipped_dump() else { return };
        let probe = Decoder::load(base).unwrap();
        let (d, heads) = (probe.cfg.d, probe.cfg.heads);
        let (slots, rate, sink) = (4usize, 2usize, 1usize);
        let Some(path) = aug_dump("sum-snap", &summary_extra(d, heads, slots, rate, sink, false))
        else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        let cfg = dec.cfg;
        if cfg.win_kv >= 3 * cfg.tile {
            let _ = std::fs::remove_file(&path);
            return;
        }
        // Warm past win_kv so the coming close actually compresses.
        let warm: Vec<u16> = (0..cfg.win_kv + cfg.tile - 3)
            .map(|i| ((i * 7 + 3) % 256) as u16)
            .collect();
        for call in warm.chunks(cfg.band.min(cfg.tile)) {
            let _ = dec.step(call);
        }
        assert!(dec.st.n > cfg.win_kv, "the close would not compress");
        let probe_len = (cfg.tile - dec.st.tile_n).min(cfg.band);
        assert!(probe_len > 0);
        let snap = dec.snapshot(probe_len);
        let probe: Vec<u16> = (0..probe_len)
            .map(|i| ((i * 11 + 1) % 256) as u16)
            .collect();
        let first = dec.step_all(&probe);
        dec.restore(snap);
        let second = dec.step_all(&probe);
        assert_eq!(first, second, "summary snapshot lost the compacted carry");
        let _ = std::fs::remove_file(&path);
    }

    /// The conv path reads the evicted body with kernel == stride and drops a
    /// tail shorter than the kernel; the one-tap fixture makes the expected
    /// summary exactly the first key of each group.
    #[test]
    fn summary_conv_reads_the_evicted_body() {
        let Some(base) = shipped_dump() else { return };
        let probe = Decoder::load(base).unwrap();
        let (d, heads, hd) = (probe.cfg.d, probe.cfg.heads, probe.cfg.hd);
        let (slots, rate, sink) = (3usize, 2usize, 1usize);
        let Some(path) = aug_dump("sum-conv", &summary_extra(d, heads, slots, rate, sink, true))
        else {
            return;
        };
        let mut on = Decoder::load(&path).unwrap();
        let mut off = Decoder::load(&path).unwrap();
        off.set_features(0);
        let cfg = on.cfg;
        let prompt: Vec<u16> = (0..2 * cfg.tile)
            .map(|i| ((i * 5 + 3) % 256) as u16)
            .collect();
        for &b in &prompt {
            let _ = on.step(&[b]);
            let _ = off.step(&[b]);
        }
        // Two tiles of 64 make n = 128 == win_kv: nothing evicted yet, and a
        // third tile is what evicts the body this fixture summarises.
        if cfg.win_kv >= 3 * cfg.tile {
            let _ = std::fs::remove_file(&path);
            return;
        }
        for &b in &prompt[..cfg.tile] {
            let _ = on.step(&[b]);
            let _ = off.step(&[b]);
        }
        assert_eq!(on.st.n, cfg.win_kv + slots);
        let n = off.st.n;
        let recent = cfg.win_kv - sink;
        let end = n - recent;
        let n_out = (end - sink) / rate;
        assert!(n_out >= slots, "the fixture body has too few conv outputs");
        for li in 0..cfg.layers {
            for hh in 0..heads {
                let got = carry_logical(&on, li, hh);
                let all = carry_logical(&off, li, hh);
                for t in 0..slots {
                    let p = n_out - slots + t;
                    for o in 0..hd {
                        // The single tap is (out 0, in 0, kernel 0) with a zero
                        // bias, so Y[0, tt] is the channel-0 body value at
                        // position tt and every other output channel is 0.
                        // The kept summary (t, o) is Y[o, p] (the conv output
                        // is regrouped by the reshape).
                        let want = if o == 0 {
                            all[(sink + p * rate) * hd]
                        } else {
                            0.0
                        };
                        let g = got[(sink + t) * hd + o];
                        assert!((g - want).abs() < 1e-6, "l{li} h{hh} s{t} c{o}: {g} != {want}");
                    }
                }
                assert_eq!(&got[(sink + slots) * hd..], &all[end * hd..]);
            }
        }
        let _ = std::fs::remove_file(&path);
    }

    /// `conv_summaries` against the conv's own definition:
    /// `Y[o, p] = bias[o] + sum_c sum_k W[o, c, k] * body[p*rate + k, c]`,
    /// and the join keeps the last `take` outputs as `summary[t, o] =
    /// Y[o, n_out - take + t]`. The one-tap fixture above only uses channel 0
    /// of a square-ish layout, so it cannot see a channel/position swap; this
    /// one uses every weight and a non-square output.
    #[test]
    fn conv_summaries_matches_the_conv_definition() {
        let (hd, rate, len, take) = (2usize, 2usize, 6usize, 2usize);
        let body: Vec<f32> = (0..len * hd).map(|i| (i as f32) * 0.37 - 1.0).collect();
        let weight: Vec<f32> = (0..hd * hd * rate)
            .map(|i| ((i * 7 + 3) % 11) as f32 * 0.2 - 1.0)
            .collect();
        let bias = [0.25f32, -0.5];
        let mut got = vec![0f32; take * hd];
        conv_summaries(&body, hd, len, rate, &weight, &bias, take, &mut got);
        let n_out = len / rate;
        for t in 0..take {
            let p = n_out - take + t;
            for o in 0..hd {
                let mut want = bias[o] as f64;
                for c in 0..hd {
                    for k in 0..rate {
                        want += (weight[(o * hd + c) * rate + k] as f64)
                            * (body[(p * rate + k) * hd + c] as f64);
                    }
                }
                let g = got[t * hd + o] as f64;
                assert!((g - want).abs() < 1e-5, "t{t} o{o}: {g} != {want}");
            }
        }
    }

    /// The two summary kernels on their own: a conv keeps only whole kernel
    /// groups and the last slots, a pool keeps the short tail as one honest
    /// mean.
    #[test]
    fn summary_kernels_drop_the_conv_tail_and_mean_the_short_group() {
        let hd = 2usize;
        let body = [1f32, 10.0, 3.0, 30.0, 5.0, 50.0, 7.0, 70.0, 9.0, 90.0];
        // (o, i, k) layout: o0 sums x[i=0,k=0] + x[i=1,k=1],
        // o1 sums x[i=0,k=1] + x[i=1,k=0].
        let w = [1f32, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let bias = [0.5f32, -0.5];
        let mut conv_out = [0f32; 2];
        // len 5, rate 2: two conv outputs, the fifth position is a dropped
        // tail; keeping one summary keeps the last output p = 1. The summary
        // is Y[o, p] (the conv output is channel-major and the reshape
        // regroups it), so with this weight:
        //   o0 = Y[0, 1] = bias[0] + body[2, 0] + body[3, 1] = 0.5 + 5 + 70
        //   o1 = Y[1, 1] = bias[1] + body[3, 0] + body[2, 1] = -0.5 + 7 + 50
        conv_summaries(&body, hd, 5, 2, &w, &bias, 1, &mut conv_out);
        assert_eq!(conv_out[0], 0.5 + 5.0 + 70.0);
        assert_eq!(conv_out[1], -0.5 + 7.0 + 50.0);

        let mut pool_out = [0f32; 4];
        pool_summaries(&body, hd, 5, 2, 2, &mut pool_out);
        // groups: (0,1), (2,3), short tail (4). The last two are kept.
        assert_eq!(pool_out, [6.0, 60.0, 9.0, 90.0]);
    }

    /// The persistent index stores one summary per kept tile position with
    /// the slot's fingerprint, position and eviction stamp together, hits
    /// only on the same 8-gram, and a reset puts the loaded state back.
    #[test]
    fn index_stores_retrieves_and_resets() {
        let Some(base) = shipped_dump() else { return };
        let probe = Decoder::load(base).unwrap();
        let d = probe.cfg.d;
        let (tile, band) = (probe.cfg.tile, probe.cfg.band);
        let size = 256usize;
        let tick0 = 7i64;
        let Some(path) = aug_dump("index", &index_extra(d, size, tick0, 3)) else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        assert_eq!(dec.features() & FEATURE_INDEX, FEATURE_INDEX);
        assert!(dec.index_active());
        let first: Vec<u16> = (0..tile).map(|i| ((i * 13 + 5) % 256) as u16).collect();
        for chunk in first.chunks(tile.min(band)) {
            let _ = dec.step(chunk);
        }
        let z = dec.st.bank[..d].to_vec();
        let keys = pack8_ref(&first);
        let mut want: std::collections::HashMap<usize, (i64, i64)> =
            std::collections::HashMap::new();
        for local in 7..tile {
            let key = keys[local];
            want.insert(key.rem_euclid(size as i64) as usize, (key, local as i64));
        }
        {
            let ix = dec.index.as_ref().unwrap();
            assert_eq!(ix.st.tick, tick0 + 1, "one store call, one tick");
            for (&slot, &(key, pos)) in &want {
                assert_eq!(ix.st.seen(slot), 1.0, "slot {slot} not seen");
                assert_eq!(ix.st.fp(slot), key, "slot {slot} fingerprint");
                assert_eq!(ix.st.pos(slot), pos, "slot {slot} position");
                assert_eq!(ix.st.age(slot), tick0, "slot {slot} age");
                assert_eq!(ix.st.row(slot), &z[..], "slot {slot} value");
            }
        }
        // The same bytes again: every 8-gram from local 7 on is now in the
        // table, so the index residual changes the row. Switching the bit
        // off must give the control row and leave the table alone.
        let snap = dec.snapshot_full();
        let second = dec.step_all(&first);
        dec.restore(snap.clone());
        dec.set_features(0);
        assert!(!dec.index_active());
        assert_eq!(
            dec.index.as_ref().unwrap().st.tick,
            tick0,
            "switching the index off restores the loaded state"
        );
        let control = dec.step_all(&first);
        assert_ne!(second, control, "the retrieval never fired");
        assert_eq!(
            dec.index.as_ref().unwrap().st.tick,
            tick0,
            "a disabled feature still stored"
        );
        dec.set_features(0xffff_ff00);
        dec.restore(snap);
        assert_eq!(dec.step_all(&first), second, "index snapshot did not replay");
        dec.reset();
        let ix = dec.index.as_ref().unwrap();
        assert_eq!(ix.st.tick, tick0);
        assert_eq!(ix.st.fp_vec(), ix.base.fp_vec());
        assert_eq!(ix.st.pos_vec(), ix.base.pos_vec());
        assert_eq!(ix.st.table_vec(), ix.base.table_vec());
        assert!(ix.hist.is_empty() && ix.tile_keys.is_empty());
        assert!(dec.index_active(), "reset keeps the feature mask");
        let _ = std::fs::remove_file(&path);
    }

    /// The index table is paged behind `Arc`s: a clone is a snapshot that
    /// shares every page, and a store copies at most the page it writes. The
    /// dense clone this replaces was `size*d` floats plus the bookkeeping.
    #[test]
    fn index_state_is_copy_on_write() {
        use std::sync::Arc;
        let size = 4096usize;
        let vw = 16usize;
        let pages = size / INDEX_PAGE_SLOTS;
        let mut st = IndexState::new(size, vw, 3);
        for slot in 0..size {
            let row: Vec<f32> = (0..vw).map(|k| slot as f32 + k as f32 * 0.25).collect();
            st.store_slot(slot, &row, slot as i64, 1, slot as i64);
        }
        st.tick = 11;

        let snap = st.clone();
        assert_eq!(snap.pages.len(), pages);
        assert!(
            st.pages
                .iter()
                .zip(&snap.pages)
                .all(|(a, b)| Arc::ptr_eq(a, b)),
            "a snapshot must share every page, not copy the table"
        );
        let dense = size * vw * 4 + size * 4 + size * 8 * 3;
        let shared = snap.pages.len() * std::mem::size_of::<Arc<IndexPage>>();
        assert!(
            shared * 100 < dense,
            "snapshot keeps {shared} B of pointers, dense clone was {dense} B"
        );

        // Writing one slot copies exactly its page.
        let slot = 7 * INDEX_PAGE_SLOTS + 5;
        let row = vec![9.0f32; vw];
        st.store_slot(slot, &row, 99, 2, 77);
        for p in 0..pages {
            if p == slot / INDEX_PAGE_SLOTS {
                assert!(
                    !Arc::ptr_eq(&st.pages[p], &snap.pages[p]),
                    "the written page must be copied, not mutated in place"
                );
            } else {
                assert!(
                    Arc::ptr_eq(&st.pages[p], &snap.pages[p]),
                    "page {p} was copied without a write"
                );
            }
        }
        // Both sides kept exact values.
        assert_eq!(snap.fp(slot), slot as i64);
        let want: Vec<f32> = (0..vw).map(|k| slot as f32 + k as f32 * 0.25).collect();
        assert_eq!(snap.row(slot), &want[..]);
        assert_eq!(st.fp(slot), 99);
        assert_eq!(st.row(slot), &row[..]);
        assert_eq!(st.tick, 11, "a store does not move the clock by itself");

        // Two snapshots restore independent states.
        let s1 = st.clone();
        st.store_slot(slot, &vec![1.0; vw], 1, 3, 1);
        let s2 = st.clone();
        st.store_slot(slot, &vec![2.0; vw], 2, 4, 2);
        st = s1.clone();
        assert_eq!(st.fp(slot), 99);
        st = s2.clone();
        assert_eq!(st.fp(slot), 1);
    }

    /// A table whose slot count is not a multiple of the page size has a short
    /// last page: the slot arithmetic must stay inside it, and a write there
    /// copies that page only.
    #[test]
    fn index_state_handles_a_partial_last_page() {
        use std::sync::Arc;
        let (size, vw) = (300usize, 3usize);
        let mut st = IndexState::new(size, vw, 0);
        assert_eq!(st.pages.len(), 2);
        assert_eq!(st.pages[1].table.len(), 44 * vw, "the last page is short");
        let snap = st.clone();
        let last = size - 1;
        let row = [1.0f32, 2.0, 3.0];
        st.store_slot(last, &row, 7, 4, 5);
        assert_eq!(st.row(last), &row[..]);
        assert_eq!(st.fp(last), 7);
        assert_eq!(st.age(last), 4);
        assert_eq!(st.pos(last), 5);
        assert_eq!(st.seen(last), 1.0);
        assert!(!Arc::ptr_eq(&st.pages[1], &snap.pages[1]));
        assert!(Arc::ptr_eq(&st.pages[0], &snap.pages[0]), "page 0 untouched");
        assert_eq!(snap.seen(last), 0.0, "the snapshot is isolated");
    }

    /// A decoder snapshot carries the index by sharing its pages, and a
    /// restore puts every value back - into this handle or another one with
    /// the same geometry.
    #[test]
    fn index_snapshot_shares_pages_and_restores() {
        use std::sync::Arc;
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let size = 4096usize;
        let Some(path) = aug_dump("index-cow", &index_extra(d, size, 4, 13)) else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        let warm: Vec<u16> = (0..dec.cfg.tile)
            .map(|i| ((i * 17 + 3) % 256) as u16)
            .collect();
        for chunk in warm.chunks(dec.cfg.band) {
            let _ = dec.step(chunk);
        }

        let snap = dec.snapshot_full();
        {
            let live = dec.index.as_ref().unwrap();
            let saved = snap
                .index
                .as_ref()
                .expect("a full snapshot saves the index");
            assert_eq!(saved.pages.len(), size / INDEX_PAGE_SLOTS);
            assert!(
                live.st
                    .pages
                    .iter()
                    .zip(&saved.pages)
                    .all(|(a, b)| Arc::ptr_eq(a, b)),
                "the snapshot copied the table instead of sharing pages"
            );
        }

        // Mutate one slot of one page behind the snapshot.
        let slot = 3 * INDEX_PAGE_SLOTS + 2;
        let row = vec![0.5f32; d];
        dec.index
            .as_mut()
            .unwrap()
            .st
            .store_slot(slot, &row, 12345, 5, 9);
        {
            let live = dec.index.as_ref().unwrap();
            let saved = snap.index.as_ref().unwrap();
            for p in 0..live.st.pages.len() {
                if p == slot / INDEX_PAGE_SLOTS {
                    assert!(!Arc::ptr_eq(&live.st.pages[p], &saved.pages[p]));
                } else {
                    assert!(Arc::ptr_eq(&live.st.pages[p], &saved.pages[p]));
                }
            }
        }
        let second = dec.snapshot_full();

        dec.restore(snap.clone());
        assert_eq!(
            dec.index.as_ref().unwrap().st.fp(slot),
            snap.index.as_ref().unwrap().fp(slot)
        );
        assert_eq!(
            dec.index.as_ref().unwrap().st.row(slot),
            snap.index.as_ref().unwrap().row(slot)
        );
        dec.restore(second.clone());
        assert_eq!(dec.index.as_ref().unwrap().st.fp(slot), 12345);
        assert_eq!(dec.index.as_ref().unwrap().st.row(slot), &row[..]);

        // The same snapshot into another handle of the same geometry.
        let mut other = Decoder::load(&path).unwrap();
        other.restore(second);
        assert_eq!(other.index.as_ref().unwrap().st.fp(slot), 12345);
        assert_eq!(other.index.as_ref().unwrap().st.row(slot), &row[..]);
        let _ = std::fs::remove_file(&path);
    }

    /// The 16-byte persistent key against torch `v6.pack_keys` on ids
    /// 10..27. The first fifteen positions are the -1 sentinel; the three
    /// real keys exercise the int64 mix, whose arithmetic shifts and
    /// wrapping multiplies are the parts a naive port gets wrong.
    #[test]
    fn index_key_order16_matches_pack_keys() {
        let ids: Vec<u16> = (10..28).collect();
        let mut ix8 = tiny_index(8, 1, 8, 1, IndexVal::Tile);
        let k8: Vec<i64> = ids.iter().map(|&b| ix8.key_for(b)).collect();
        assert!(k8[..7].iter().all(|&k| k == -1));
        assert_eq!(
            &k8[7..],
            &[
                1490494603487429396,
                1573317556448902284,
                1656140509410375172,
                1738963462371848060,
                1821786415333320948,
                1904609368294793836,
                1987432321256266724,
                2070255274217739612,
                2153078227179212500,
                2235901180140685388,
                2318724133102158276,
            ]
        );
        let mut ix16 = tiny_index(16, 1, 8, 1, IndexVal::Tile);
        let k16: Vec<i64> = ids.iter().map(|&b| ix16.key_for(b)).collect();
        assert!(k16[..15].iter().all(|&k| k == -1));
        assert_eq!(
            &k16[15..],
            &[6648705411568943739, 7909192811369366234, 6855461168431389174]
        );
        // The history keeps exactly the fifteen bytes the second fold can
        // reach, so the next key is the same as one computed from the stream.
        assert_eq!(ix16.hist, ids[ids.len() - 15..]);
    }

    /// The two-way table's slot choice, latest-wins dedupe and eviction clock
    /// against a `PersistentIndex(ways=2)` trace from torch. Each case is one
    /// single-key store followed by the fingerprint, age, slot and hit
    /// columns the reference produced.
    #[test]
    fn index_ways2_matches_the_reference() {
        let keys = [5i64, 13, 5, 21, 29, 5, -3];
        let cases: Vec<(i64, Vec<i64>, Vec<i64>, Vec<usize>, Vec<bool>)> = vec![
            (
                5,
                vec![-1, -1, 5, -1, -1, -1, -1, -1],
                vec![0, 0, 0, 0, 0, 0, 0, 0],
                vec![2, 3, 2, 3, 3, 2, 3],
                vec![true, false, true, false, false, true, false],
            ),
            (
                13,
                vec![-1, -1, 5, 13, -1, -1, -1, -1],
                vec![0, 0, 0, 1, 0, 0, 0, 0],
                vec![2, 3, 2, 3, 3, 2, 3],
                vec![true, true, true, false, false, true, false],
            ),
            (
                5,
                vec![-1, -1, 5, 13, -1, -1, -1, -1],
                vec![0, 0, 2, 1, 0, 0, 0, 0],
                vec![2, 3, 2, 3, 3, 2, 3],
                vec![true, true, true, false, false, true, false],
            ),
            (
                21,
                vec![-1, -1, 5, 21, -1, -1, -1, -1],
                vec![0, 0, 2, 3, 0, 0, 0, 0],
                vec![2, 3, 2, 3, 3, 2, 3],
                vec![true, false, true, true, false, true, false],
            ),
            (
                29,
                vec![-1, -1, 29, 21, -1, -1, -1, -1],
                vec![0, 0, 4, 3, 0, 0, 0, 0],
                vec![3, 3, 3, 3, 2, 3, 3],
                vec![false, false, false, true, true, false, false],
            ),
            (
                5,
                vec![-1, -1, 29, 5, -1, -1, -1, -1],
                vec![0, 0, 4, 5, 0, 0, 0, 0],
                vec![3, 3, 3, 3, 2, 3, 3],
                vec![true, false, true, false, true, true, false],
            ),
            (
                -3,
                vec![-1, -1, -3, 5, -1, -1, -1, -1],
                vec![0, 0, 6, 5, 0, 0, 0, 0],
                vec![3, 3, 3, 3, 3, 3, 2],
                vec![true, false, true, false, false, true, true],
            ),
        ];
        let mut ix = tiny_index(8, 2, 8, 2, IndexVal::Tile);
        for (i, (key, fp, age, slots, hits)) in cases.into_iter().enumerate() {
            let row = [i as f32, i as f32 + 10.0];
            ix.store(&[key], &[i as i64], &row, 2);
            assert_eq!(ix.st.fp_vec(), fp, "fingerprints after store {i}");
            assert_eq!(ix.st.age_vec(), age, "ages after store {i}");
            assert_eq!(
                keys.iter().map(|&k| ix.slot_of(k)).collect::<Vec<_>>(),
                slots,
                "slots after store {i}"
            );
            for (j, &k) in keys.iter().enumerate() {
                assert_eq!(ix.hit(k).is_some(), hits[j], "hit {k} after store {i}");
            }
        }
        // One call with three keys: the last writer per resolved slot wins for
        // every field together, and the clock advances once for the call.
        ix.store(&[13, 13, 37], &[9, 10, 11], &[7.0; 6], 2);
        assert_eq!(ix.st.fp(2), -3);
        assert_eq!(ix.st.fp(3), 37);
        assert_eq!(ix.st.age(3), 7);
        assert_eq!(ix.st.tick, 8);
        assert_eq!(ix.st.pos(3), 11, "the last writer's position");
    }

    /// Each value mode's table width is enforced, and unknown modes, way
    /// counts and non-divisible sizes are refused by name.
    #[test]
    fn index_value_mode_geometry_is_validated() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let size = 64usize;
        for (mode, vw, tag) in [
            (0.0f32, d, "tile"),
            (1.0, 1, "byte"),
            (2.0, VOCAB, "logit"),
            (3.0, d, "next"),
        ] {
            let mut extra = index_extra_width(d, size, 3, 5, vw);
            extra.push(("__geometry.index_val", vec![1], vec![mode]));
            let path = aug_dump(&format!("idx-mode-{tag}"), &extra).unwrap();
            let dec = Decoder::load(&path).unwrap();
            assert_eq!(dec.index_geometry().3, vw, "{tag} width");
            let _ = std::fs::remove_file(&path);
        }
        // A table whose width disagrees with the mode is a load error, not a
        // decoder that reads the wrong numbers.
        let mut extra = index_extra_width(d, size, 3, 5, d);
        extra.push(("__geometry.index_val", vec![1], vec![1.0]));
        let path = aug_dump("idx-mode-bad-width", &extra).unwrap();
        let err = match Decoder::load(&path) {
            Err(e) => e,
            Ok(_) => panic!("a byte-mode table of width d loaded"),
        };
        assert!(err.contains("index_state.table"), "{err}");
        assert!(err.contains("Byte"), "{err}");
        let _ = std::fs::remove_file(&path);
        // An unknown mode is refused by its number.
        let path = aug_dump("idx-mode-bad", &[("__geometry.index_val", vec![1], vec![4.0])])
            .unwrap();
        let err = match Decoder::load(&path) {
            Err(e) => e,
            Ok(_) => panic!("index_val 4 loaded"),
        };
        assert!(err.contains("index_val 4"), "{err}");
        let _ = std::fs::remove_file(&path);
        // A three-way table is not in the reference.
        let path = aug_dump("idx-ways-bad", &[("__geometry.index_ways", vec![1], vec![3.0])])
            .unwrap();
        let err = match Decoder::load(&path) {
            Err(e) => e,
            Ok(_) => panic!("index_ways 3 loaded"),
        };
        assert!(err.contains("index_ways 3"), "{err}");
        let _ = std::fs::remove_file(&path);
        // Set-mapping needs the slot count divisible by the way count.
        let extra = index_extra_width(d, 63, 3, 5, d);
        let mut extra = extra;
        extra.push(("__geometry.index_ways", vec![1], vec![2.0]));
        let path = aug_dump("idx-ways-nondiv", &extra).unwrap();
        let err = match Decoder::load(&path) {
            Err(e) => e,
            Ok(_) => panic!("a non-divisible table loaded"),
        };
        assert!(err.contains("not divisible"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    /// Position modes store on every call, so a speculative snapshot that
    /// cannot close a tile must still save the table and the waiting key.
    #[test]
    fn index_next_mode_snapshot_carries_pending_store() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let mut extra = index_extra_width(d, 64, 0, 9, d);
        extra.push(("__geometry.index_val", vec![1], vec![3.0]));
        let path = aug_dump("idx-next-snap", &extra).unwrap();
        let mut dec = Decoder::load(&path).unwrap();
        let warm: Vec<u16> = (0..10).map(|i| ((i * 3 + 1) % 256) as u16).collect();
        let _ = dec.step(&warm);
        let pending = dec.index.as_ref().unwrap().pending;
        assert!(pending.is_some(), "the last token waits for its next byte");
        let table = dec.index.as_ref().unwrap().st.table_vec();
        let fp = dec.index.as_ref().unwrap().st.fp_vec();
        // A one-token chunk cannot close a tile, but it stores the waiting
        // key before retrieving.
        let snap = dec.snapshot(1);
        let _ = dec.step(&[77]);
        assert_ne!(dec.index.as_ref().unwrap().st.table_vec(), table);
        dec.restore(snap);
        assert_eq!(dec.index.as_ref().unwrap().st.table_vec(), table);
        assert_eq!(dec.index.as_ref().unwrap().st.fp_vec(), fp);
        assert_eq!(dec.index.as_ref().unwrap().pending, pending);
        // Full snapshot replays the same continuation.
        let snap = dec.snapshot_full();
        let probe: Vec<u16> = (0..7).map(|i| ((i * 5 + 2) % 256) as u16).collect();
        let first = dec.step_all(&probe);
        dec.restore(snap);
        assert_eq!(dec.step_all(&probe), first);
        // Reset restores the loaded index and clears the per-stream history.
        dec.reset();
        let ix = dec.index.as_ref().unwrap();
        assert!(ix.pending.is_none());
        assert!(ix.hist.is_empty() && ix.tile_keys.is_empty());
        assert_eq!(ix.st.table_vec(), ix.base.table_vec());
        assert_eq!(ix.st.tick, ix.base.tick);
        let _ = std::fs::remove_file(&path);
    }

    /// The f32 copy of an int64 index field is rounded past 2^24, which is
    /// every real 8-gram key: a reloaded fingerprint would never equal its
    /// key. The `__i64` limbs must win over that copy, carry negatives as
    /// two's complement and cover the clock too; a partial or non-integral
    /// limb set is refused rather than guessed.
    #[test]
    fn index_state_limbs_load_i64_exactly() {
        let Some(base) = shipped_dump() else { return };
        let d = Decoder::load(base).unwrap().cfg.d;
        let size = 64usize;
        let big = (1i64 << 60) + 12345; // a real 8-gram key's scale
        let neg = -(1i64 << 40) - 7; // two's complement, not a magnitude
        let age = (1i64 << 50) + 3;
        let tick = (1i64 << 40) + 9; // past f32's exact integer range
        let extra = |fields: &[(&str, i64)]| -> Vec<(String, Vec<usize>, Vec<f32>)> {
            let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = index_extra(d, size, 7, 3)
                .into_iter()
                .map(|(n, s, v)| (n.to_string(), s, v))
                .collect();
            for &(name, value) in fields {
                for (i, limb) in i64_limbs(value).into_iter().enumerate() {
                    let dims = if name == "tick" { vec![1] } else { vec![size] };
                    let n = dims[0];
                    out.push((format!("__i64.index_state.{name}.{i}"), dims, vec![limb; n]));
                }
            }
            out
        };
        let load = |tag: &str, rows: &[(String, Vec<usize>, Vec<f32>)]| -> Result<Decoder, String> {
            let refs: Vec<(&str, Vec<usize>, Vec<f32>)> =
                rows.iter().map(|(n, s, v)| (n.as_str(), s.clone(), v.clone())).collect();
            let path = aug_dump(tag, &refs).unwrap();
            let out = Decoder::load(&path);
            let _ = std::fs::remove_file(&path);
            out
        };

        let rows = extra(&[("fp", big), ("pos", neg), ("age", age), ("tick", tick)]);
        let dec = load("index-limbs", &rows).unwrap();
        {
            let ix = dec.index.as_ref().unwrap();
            let fp = ix.st.fp_vec();
            assert!(fp.iter().all(|&v| v == big), "fp limbs: {:?}", &fp[..3]);
            assert!(ix.st.pos_vec().iter().all(|&v| v == neg), "pos limbs");
            assert!(ix.st.age_vec().iter().all(|&v| v == age), "age limbs");
            assert_eq!(ix.st.tick, tick, "tick limbs beat __geometry.index_tick");
            assert_eq!(ix.base.fp(0), big, "the reset state is exact too");
            assert_eq!(ix.base.tick, tick);
        }

        // Limb 0 alone: the set is incomplete, and a zero high half would be
        // a silently wrong key instead of an error.
        let mut partial: Vec<(String, Vec<usize>, Vec<f32>)> =
            extra(&[]).into_iter().collect();
        partial.push(("__i64.index_state.fp.0".into(), vec![size], vec![0.0; size]));
        let err = match load("index-limbs-partial", &partial) {
            Err(e) => e,
            Ok(_) => panic!("a partial limb set loaded"),
        };
        assert!(err.contains("incomplete"), "{err}");

        // A limb that is not a 16-bit integer is a dump bug, not a value.
        let mut bad: Vec<(String, Vec<usize>, Vec<f32>)> = extra(&[]).into_iter().collect();
        for i in 0..4 {
            bad.push((format!("__i64.index_state.fp.{i}"), vec![size],
                      vec![if i == 0 { 70000.0 } else { 0.0 }; size]));
        }
        let err = match load("index-limbs-bad", &bad) {
            Err(e) => e,
            Ok(_) => panic!("a non-integral limb loaded"),
        };
        assert!(err.contains("16-bit integer"), "{err}");
    }

    /// The index's rolling key history across calls: every position's key is
    /// `pack_keys`'s newest-first base-261 fold of the trailing eight bytes,
    /// -1 at the stream head, and a call boundary changes nothing. This is
    /// the key the loaded table's fingerprints are compared against, so a
    /// different byte order would silently never hit.
    #[test]
    fn index_key_history_matches_pack_keys_across_calls() {
        let Some(base) = shipped_dump() else { return };
        let probe = Decoder::load(base).unwrap();
        let d = probe.cfg.d;
        let (tile, band) = (probe.cfg.tile, probe.cfg.band);
        let Some(path) = aug_dump("index-keys", &index_extra(d, 256, 0, 5)) else {
            return;
        };
        let mut dec = Decoder::load(&path).unwrap();
        let bytes: Vec<u16> = (0..tile - 1).map(|i| ((i * 13 + 5) % 256) as u16).collect();
        // Two calls, so the history has to survive the boundary.
        let split = (tile - 1) / 2;
        for chunk in [&bytes[..split], &bytes[split..]] {
            for call in chunk.chunks(band.min(chunk.len())) {
                let _ = dec.step(call);
            }
        }
        let want = pack8_ref(&bytes);
        let ix = dec.index.as_ref().unwrap();
        assert_eq!(ix.tile_keys.len(), bytes.len());
        for p in 0..bytes.len() {
            assert_eq!(ix.tile_keys[p], want[p], "position {p}");
        }
        assert_eq!(ix.hist, bytes[bytes.len() - 7..]);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn think_config_resolves_python_defaults() {
        let c = resolve_think(8, 3, 2, 0.0, -1, -1).unwrap();
        assert_eq!((c.lo, c.hi), (2, 5));
        // A default hi is based on the resolved lo, as in model/v6.py.
        let c = resolve_think(8, 3, 2, 0.0, 0, -1).unwrap();
        assert_eq!((c.lo, c.hi), (0, 3));
        // An explicit hi is kept even when lo defaulted.
        let c = resolve_think(8, 3, 2, 0.0, -1, 4).unwrap();
        assert_eq!((c.lo, c.hi), (2, 4));
        assert!(
            resolve_think(8, 4, 1, 0.0, -1, -1).is_none(),
            "unknown mode"
        );
        assert!(resolve_think(8, 1, 0, 0.0, -1, -1).is_none(), "zero steps");
        assert!(resolve_think(8, 1, 1, -0.1, -1, -1).is_none());
        assert!(resolve_think(8, 1, 1, 1.1, -1, -1).is_none());
        assert!(resolve_think(8, 1, 1, f32::NAN, -1, -1).is_none());
        assert!(
            resolve_think(8, 3, 1, 0.0, 4, 3).is_none(),
            "inverted window"
        );
        assert!(
            resolve_think(8, 3, 1, 0.0, 0, 8).is_none(),
            "window past the end"
        );
        // The shared arguments are validated in every mode, including off.
        assert!(resolve_think(8, 0, 0, 0.0, -1, -1).is_none());
        assert!(resolve_think(8, 0, 1, 0.0, -1, -1).is_some());
    }

    /// K == 1 must be the plain stack (the reference returns it before the
    /// damping loop), and a full-window layer mode anchored at 1 returns the
    /// first sub-step exactly.
    #[test]
    fn think_off_and_one_step_match_the_plain_stack() {
        let Some(path) = shipped_dump() else { return };
        let toks = [32u16, 33, 34, 35];
        let mut plain = Decoder::load(path).unwrap();
        let want = plain.step_all(&toks);
        for (mode, anchor) in [(1, 0.0), (2, 0.0), (3, 1.0)] {
            let mut dec = Decoder::load(path).unwrap();
            assert!(dec.set_think(mode, 1, anchor, -1, -1));
            let got = dec.step_all(&toks);
            assert_eq!(want, got, "mode {mode} with K=1 is not the plain stack");
        }
    }

    /// Multi-step think modes must replay exactly after a full snapshot,
    /// including the ring, the tile sums and the pointer history.
    #[test]
    fn think_modes_replay_exactly_after_restore() {
        let Some(path) = shipped_dump() else { return };
        for (mode, steps, anchor) in [(1, 2, 0.0), (2, 2, 0.5), (3, 2, 0.5)] {
            let mut dec = Decoder::load(path).unwrap();
            assert!(dec.set_think(mode, steps, anchor, -1, -1));
            let warm = [1u16, 2, 3, 4];
            let _ = dec.step(&warm);
            let snap = dec.snapshot_full();
            let probe = [10u16, 11, 12];
            let first = dec.step_all(&probe);
            dec.restore(snap);
            assert_eq!(dec.position(), warm.len());
            let second = dec.step_all(&probe);
            assert_eq!(first, second, "mode {mode} did not replay exactly");
        }
    }

    /// The optional-feature mask, the pointer history and the think config
    /// have distinct lifetimes: mask/config persist across reset, history does
    /// not, and a snapshot carries the history.
    #[test]
    fn pointer_features_history_reset_and_snapshot() {
        let Some(path) = shipped_dump() else { return };
        let mut dec = Decoder::load(path).unwrap();
        let d = dec.cfg.d;
        assert_eq!(dec.features() & 512, 512, "think is always supported");
        assert_eq!(dec.features() & 256, 0, "the shipped arm has no pointer");
        assert_eq!(
            dec.features() & FEATURE_INDEX,
            0,
            "the shipped arm has no persistent index"
        );
        assert_eq!(
            dec.features() & FEATURE_SUMMARIES,
            0,
            "the shipped arm has no summary slots"
        );
        dec.ptr = Some(Pointer {
            q: identity(d),
            k: identity(d),
            gate_w: vec![0.0; d],
            gate_b: 0.0,
            temp: 1.0,
        });
        assert_eq!(dec.features() & 256, 256, "loaded pointer is a capability");
        dec.set_features(0xffff_ff00);
        assert!(dec.pointer_active());
        dec.st.ptr_keys.extend_from_slice(&vec![0.25; d]);
        dec.st.ptr_ids.push(7);
        let snap = dec.snapshot_full();
        dec.st.ptr_keys[0] = 9.0;
        dec.st.ptr_ids.push(8);
        dec.restore(snap.clone());
        assert_eq!(dec.st.ptr_ids, vec![7]);
        assert_eq!(dec.st.ptr_keys[0], 0.25);
        assert_eq!(dec.st.ptr_keys.len(), d);
        dec.restore(snap);
        assert!(dec.set_think(1, 2, 0.0, -1, -1));
        dec.reset();
        assert!(dec.st.ptr_keys.is_empty());
        assert!(dec.st.ptr_ids.is_empty());
        assert_eq!(dec.think().mode, ThinkMode::Naive, "reset keeps the config");
        // Disabling the bit turns both optional features off without
        // unloading the weights or dropping the config.
        dec.set_features(0);
        assert!(!dec.pointer_active());
        assert!(!dec.think_active());
        assert_eq!(dec.features() & 256, 256);
    }

    /// The pointer mixture is a probability distribution: closed gate gives
    /// the copy distribution, open gate gives the trunk softmax, and the
    /// empty-past row is the reference's constant log(1e-9).
    #[test]
    fn pointer_mix_renormalizes_and_respects_the_gate() {
        let Some(path) = shipped_dump() else { return };
        let d = Decoder::load(path).unwrap().cfg.d;
        let hn = vec![0.2f32; d];
        let mut closed = Decoder::load(path).unwrap();
        closed.ptr = Some(Pointer {
            q: identity(d),
            k: identity(d),
            gate_w: vec![0.0; d],
            gate_b: -100.0,
            temp: 1.0,
        });
        closed.set_features(0xffff_ff00);
        closed.st.ptr_ids = vec![5, 6];
        closed.st.ptr_keys = vec![0.1f32; 2 * d];
        let mut out = vec![0f32; VOCAB];
        closed.pointer_apply(&[9u16], &hn, 1, false, &mut out);
        let mass: f32 = out.iter().map(|&v| v.exp()).sum();
        assert!((mass - 1.0).abs() < 1e-3, "copy mixture mass {mass}");
        assert_eq!(
            closed.st.ptr_ids,
            vec![5, 6, 9],
            "one history entry per call"
        );
        assert_eq!(closed.st.ptr_keys.len(), 3 * d);

        let mut open = Decoder::load(path).unwrap();
        open.ptr = Some(Pointer {
            q: identity(d),
            k: identity(d),
            gate_w: vec![0.0; d],
            gate_b: 100.0,
            temp: 1.0,
        });
        open.set_features(0xffff_ff00);
        let mut out = vec![0f32; VOCAB];
        open.pointer_apply(&[10u16], &hn, 1, false, &mut out);
        let want = -(VOCAB as f32).ln();
        for v in out {
            assert!((v - want).abs() < 1e-4, "open gate {v} != {want}");
        }

        let mut empty = Decoder::load(path).unwrap();
        empty.ptr = Some(Pointer {
            q: identity(d),
            k: identity(d),
            gate_w: vec![0.0; d],
            gate_b: -100.0,
            temp: 1.0,
        });
        empty.set_features(0xffff_ff00);
        let mut out = vec![0f32; VOCAB];
        empty.pointer_apply(&[1u16], &hn, 1, false, &mut out);
        for v in out {
            assert!((v - 1e-9f32.ln()).abs() < 1e-6, "empty past {v}");
        }
    }

    /// The traced step is the plain step plus a record: the same logits come
    /// out, and the record has one finite, in-range triple per position.
    #[test]
    fn traced_step_records_one_triple_per_position_without_moving_logits() {
        let Some(path) = shipped_dump() else { return };
        let d = Decoder::load(path).unwrap().cfg.d;
        let mut traced = Decoder::load(path).unwrap();
        traced.ptr = Some(Pointer {
            q: identity(d),
            k: identity(d),
            gate_w: vec![0.01; d],
            gate_b: 0.1,
            temp: 1.0,
        });
        traced.set_features(traced.active_features | FEATURE_POINTER);
        let warm = [1u16, 2, 3, 4, 5];
        let _ = traced.step(&warm);
        let probe = [6u16, 7, 8];
        let mut traced_out = vec![0f32; probe.len() * VOCAB];
        let rec = traced.step_into_traced(&probe, true, &mut traced_out);
        assert_eq!(rec.len(), 3 * probe.len());
        for i in 0..probe.len() {
            let (copy_w, src, mass) = (rec[i * 3], rec[i * 3 + 1], rec[i * 3 + 2]);
            assert!((0.0..=1.0).contains(&copy_w), "copy weight {copy_w}");
            assert!(src >= 0.0 && (src as usize) < warm.len() + i, "source {src}");
            assert!(mass > 0.0 && mass <= 1.0, "mass {mass}");
        }

        // One branch in the pointer block, no change to the logits: replay
        // the same prefix on a second handle and compare.
        let mut plain = Decoder::load(path).unwrap();
        plain.ptr = Some(Pointer {
            q: identity(d),
            k: identity(d),
            gate_w: vec![0.01; d],
            gate_b: 0.1,
            temp: 1.0,
        });
        plain.set_features(plain.active_features | FEATURE_POINTER);
        let _ = plain.step(&warm);
        let plain_out = plain.step_all(&probe);
        assert_eq!(traced_out, plain_out, "tracing moved the logits");

        // Without an active pointer head there are no signals to record.
        let mut headless = Decoder::load(path).unwrap();
        let mut out = vec![0f32; VOCAB];
        assert!(headless.step_into_traced(&[9u16], false, &mut out).is_empty());
        assert_eq!(headless.position(), 1, "the step still advanced");
    }

    /// The full snapshot backs the C ABI: it must restore state the
    /// speculative snapshot is allowed to skip (the bank and the slow
    /// memories), even when the next chunk cannot close a tile.
    #[test]
    fn full_snapshot_restores_bank_and_memories() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../models/rebar-intent-v3d.pt.rs.bin"
        );
        if !std::path::Path::new(path).exists() {
            eprintln!("skipping: {path} is not in this checkout");
            return;
        }
        let mut dec = Decoder::load(path).expect("load the shipped dump");
        let tok = [7u16];
        for _ in 0..dec.cfg.tile {
            let _ = dec.step(&tok);
        }
        assert!(!dec.st.bank.is_empty(), "a closed tile appends to the bank");
        // A tile longer than the ring is the case the speculative rule
        // misses; the full snapshot must still carry the memories.
        dec.cfg.tile = dec.cfg.cap + 1;
        let has_mems = dec.st.mems.first().is_some_and(|m| !m.is_empty());
        let snap = dec.snapshot_full();
        let (bank0, mem0) = (
            dec.st.bank[0],
            if has_mems { dec.st.mems[0][0] } else { 0.0 },
        );
        let (ts0, rv0) = (dec.st.tile_sums[0][0], dec.st.read_vec[0]);
        dec.st.bank[0] += 1.0;
        if has_mems {
            dec.st.mems[0][0] += 1.0;
        }
        dec.st.tile_sums[0][0] += 1.0;
        dec.st.read_vec[0] += 1.0;
        dec.restore(snap.clone());
        assert_eq!(dec.st.bank[0], bank0, "the bank was not restored");
        if has_mems {
            assert_eq!(
                dec.st.mems[0][0], mem0,
                "the slow memories were not restored"
            );
        }
        assert_eq!(dec.st.tile_sums[0][0], ts0);
        assert_eq!(dec.st.read_vec[0], rv0);
        // Cloned, not consumed: the same snapshot restores again.
        dec.st.bank[0] += 2.0;
        dec.restore(snap);
        assert_eq!(dec.st.bank[0], bank0);
    }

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
}

#[cfg(test)]
mod f16_kernel_tests {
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
}
