//! Rust analog of `EngramStepper` (organ/kvcache.py): a fixed-slot
//! PersistentIndex over 8-gram keys selects which earlier tile summaries
//! a chunk may read, plus a recency tail. Admission: all | first | needle.

#[derive(Clone, Debug)]
pub struct Slot {
    pub seen: bool,
    pub fp: u64,
    pub pos: i64,
}

#[derive(Clone, Debug)]
pub struct PersistentIndex {
    pub slots: Vec<Slot>,
    pub size: usize,
}

impl PersistentIndex {
    pub fn new(table_bits: u32) -> Self {
        let size = 1usize << table_bits.min(24);
        PersistentIndex { slots: vec![Slot { seen: false, fp: 0, pos: -1 }; size], size }
    }
    pub fn store(&mut self, key: u64, pos: i64) {
        let idx = (key % self.size as u64) as usize;
        self.slots[idx] = Slot { seen: true, fp: key, pos };
    }
    pub fn lookup(&self, key: u64) -> Option<i64> {
        let idx = (key % self.size as u64) as usize;
        let s = &self.slots[idx];
        if s.seen && s.fp == key { Some(s.pos) } else { None }
    }
    pub fn held(&self, key: u64) -> bool { self.lookup(key).is_some() }
}

pub fn gram_windows(vals: &[u16], gram: usize) -> Vec<u64> {
    if vals.len() < gram || gram == 0 { return Vec::new(); }
    // rolling polynomial hash, O(1) per window; arithmetic mod 2^64 then
    // masked to 63 bits equals the direct masked computation mod 2^63
    let mask: u64 = (1u64 << 63) - 1;
    let mut pow = 1u64;
    for _ in 1..gram { pow = pow.wrapping_mul(257); }
    let mut g: u64 = 0;
    for &v in &vals[..gram] { g = g.wrapping_mul(257).wrapping_add(v as u64); }
    let mut out = Vec::with_capacity(vals.len() - gram + 1);
    out.push(g & mask);
    for i in gram..vals.len() {
        g = g.wrapping_sub((vals[i - gram] as u64).wrapping_mul(pow));
        g = g.wrapping_mul(257).wrapping_add(vals[i] as u64);
        out.push(g & mask);
    }
    out
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Admission { All, First, Needle }

impl Admission {
    pub fn parse(s: &str) -> Option<Self> {
        match s { "all" => Some(Self::All), "first" => Some(Self::First),
            "needle" => Some(Self::Needle), _ => None }
    }
}

pub struct EngramSelector {
    pub index: PersistentIndex,
    pub topk: usize,
    pub recency: usize,
    pub admission: Admission,
    pub gram: usize,
    pub bank_len: usize,
    hist: std::collections::VecDeque<u16>,
    pub stores: usize,
}

impl EngramSelector {
    pub fn new(table_bits: u32, topk: usize, recency: usize, admission: Admission, gram: usize) -> Self {
        EngramSelector { index: PersistentIndex::new(table_bits), topk, recency,
            admission, gram: gram.max(1), bank_len: 0,
            hist: std::collections::VecDeque::new(), stores: 0 }
    }
    fn admit(&self, keys: &[u64], window_vals: &[u16]) -> Vec<u64> {
        match self.admission {
            Admission::All => keys.to_vec(),
            Admission::First => keys.iter().copied().filter(|k| !self.index.held(*k)).collect(),
            Admission::Needle => {
                let mut out = Vec::new();
                for (i, &k) in keys.iter().enumerate() {
                    let w = &window_vals[i..i+self.gram.min(window_vals.len())];
                    if w.iter().any(|&c| (48..=57).contains(&c) || (65..=90).contains(&c)) {
                        out.push(k);
                    }
                }
                out
            }
        }
    }
    /// Observe one tile's token ids (0..=256 incl. EOT), then close it:
    /// index its grams at the current bank position and advance bank_len.
    pub fn observe_tile(&mut self, ids: &[u16]) {
        // python _close_tile: windows over (prev gram-1 tail + this tile)
        let prev_tail_len = self.gram.saturating_sub(1).min(self.hist.len());
        let mut window_vals: Vec<u16> = Vec::with_capacity(prev_tail_len + ids.len());
        if prev_tail_len > 0 {
            let skip = self.hist.len() - prev_tail_len;
            window_vals.extend(self.hist.iter().skip(skip).copied());
        }
        window_vals.extend_from_slice(ids);
        let tile_idx = self.bank_len as i64;
        let keys = gram_windows(&window_vals, self.gram);
        let admitted = self.admit(&keys, &window_vals);
        for k in admitted { self.index.store(k, tile_idx); self.stores += 1; }
        self.bank_len += 1;
        for &v in ids { self.hist.push_back(v); }
        // python keeps last tile+gram-1 ids in hist for _select windows
        let keep_hist = ids.len() + self.gram - 1;
        while self.hist.len() > keep_hist { self.hist.pop_front(); }
    }
    pub fn observe_bytes(&mut self, bytes: &[u8]) {
        let ids: Vec<u16> = bytes.iter().map(|&b| b as u16).collect();
        self.observe_tile(&ids);
    }
    /// Selection for a new chunk (python: hist extended with the chunk,
    /// then _select windows over it). Windows over prev tail + chunk ids.
    pub fn select_for(&self, chunk: &[u16]) -> Vec<usize> {
        let n = self.bank_len;
        if n == 0 { return Vec::new(); }
        if n <= self.recency + 8 { return (0..n).collect(); }
        let mut vals: Vec<u16> = Vec::new();
        let tail_len = self.gram.saturating_sub(1).min(self.hist.len());
        if tail_len > 0 { vals.extend(self.hist.iter().skip(self.hist.len()-tail_len).copied()); }
        vals.extend_from_slice(chunk);
        let keys = gram_windows(&vals, self.gram);
        let mut pos: Vec<usize> = Vec::new();
        for k in keys {
            if let Some(p) = self.index.lookup(k) {
                if p >= 0 && (p as usize) < n { pos.push(p as usize); }
            }
        }
        pos.sort_unstable(); pos.dedup();
        let rec_start = n.saturating_sub(self.recency);
        let mut sel: Vec<usize> = pos.into_iter().filter(|&p| p < rec_start).collect();
        sel.extend(rec_start..n);
        sel.sort_unstable(); sel.dedup();
        let cap = self.topk + self.recency;
        if sel.len() > cap { sel = sel[sel.len()-cap..].to_vec(); }
        sel
    }
    /// Bank slice: selected positions + recency tail, capped at
    /// topk+recency keeping the most recent, sorted. If the whole bank
    /// fits (<= recency+8) the slice is the whole bank (python rule).
    pub fn select(&self) -> Vec<usize> {
        let n = self.bank_len;
        if n == 0 { return Vec::new(); }
        if n <= self.recency + 8 { return (0..n).collect(); }
        let hist: Vec<u16> = self.hist.iter().copied().collect();
        let keys = gram_windows(&hist, self.gram);
        let mut pos: Vec<usize> = Vec::new();
        for k in keys {
            if let Some(p) = self.index.lookup(k) {
                if p >= 0 && (p as usize) < n { pos.push(p as usize); }
            }
        }
        pos.sort_unstable(); pos.dedup();
        let rec_start = n.saturating_sub(self.recency);
        let mut sel: Vec<usize> = pos.into_iter().filter(|&p| p < rec_start).collect();
        sel.extend(rec_start..n);
        sel.sort_unstable(); sel.dedup();
        let cap = self.topk + self.recency;
        if sel.len() > cap { sel = sel[sel.len()-cap..].to_vec(); }
        sel
    }
}

/// Compressed recurrent state (EMA over tile vectors). `guide` returns
/// ranked doc-id *hints only* — evidence still requires fetched spans.
pub struct SummaryBank {
    pub state: Vec<f32>,
    pub alpha: f32,
    pub docs: Vec<(String, Vec<f32>)>,
}
impl SummaryBank {
    pub fn new(dim: usize, alpha: f32) -> Self {
        SummaryBank { state: vec![0.0; dim], alpha, docs: Vec::new() }
    }
    pub fn update(&mut self, tile: &[f32]) {
        if self.state.is_empty() { self.state = tile.to_vec(); return; }
        for i in 0..self.state.len().min(tile.len()) {
            self.state[i] = (1.0 - self.alpha) * self.state[i] + self.alpha * tile[i];
        }
    }
    pub fn register_doc(&mut self, id: &str, vec: Vec<f32>) { self.docs.push((id.into(), vec)); }
    pub fn guide(&self, query: &[f32]) -> Vec<String> {
        let mut scored: Vec<(&String, f32)> = self.docs.iter().map(|(id, v)| {
            let mut s = 0f32;
            for i in 0..query.len().min(v.len()) { s += query[i] * v[i]; }
            (id, s)
        }).collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(b.0)));
        scored.into_iter().map(|(id, _)| id.clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ids(s: &str) -> Vec<u16> { s.bytes().map(|b| b as u16).collect() }
    #[test]
    fn exact_gram_selects_tile() {
        let mut e = EngramSelector::new(12, 64, 4, Admission::All, 8);
        // 30 tiny tiles so bank > recency+8 triggers selection path... but
        // observe_tile keeps a 1024 window; use small grams directly via many tiles
        for i in 0..30 {
            if i == 3 {
                e.observe_tile(&ids("ABCDEFGH needle tile content here"));
            } else {
                e.observe_tile(&ids(&format!("filler{i} ordinary words run here now")));
            }
        }
        // query grams identical to tile 3 content must select position 3
        let q = gram_windows(&ids("ABCDEFGH"), 8);
        assert_eq!(q.len(), 1);
        assert_eq!(e.index.lookup(q[0]), Some(3));
        let sel = e.select_for(&ids("ABCDEFGH again now"));
        assert!(sel.contains(&3), "{sel:?}");
        assert!(sel.len() <= e.topk + e.recency);
        // recency tail present
        assert!(sel.contains(&(e.bank_len - 1)));
    }
    #[test]
    fn collision_fingerprint_rejects() {
        let mut idx = PersistentIndex::new(4); // 16 slots, collisions forced
        idx.store(16, 7); // slot 0
        assert_eq!(idx.lookup(16), Some(7));
        assert_eq!(idx.lookup(32), None); // same slot, different fp
    }
    #[test]
    fn admission_first_and_needle() {
        let mut e = EngramSelector::new(12, 64, 4, Admission::First, 8);
        e.observe_tile(&ids("repeated repeated repeated words here"));
        let s1 = e.stores;
        e.observe_tile(&ids("repeated repeated repeated words here"));
        assert!(s1 > 0);
        let s2 = e.stores;
        e.observe_tile(&ids("repeated repeated repeated words here"));
        assert_eq!(e.stores, s2, "first admission must not re-store held grams");
        let mut n = EngramSelector::new(12, 64, 4, Admission::Needle, 8);
        n.observe_tile(&ids("all lowercase no digits or caps at all here"));
        assert_eq!(n.stores, 0);
        n.observe_tile(&ids("has Digit9 in it yes indeed it does"));
        assert!(n.stores > 0);
    }
    #[test]
    fn summary_bank_guides_only() {
        let mut b = SummaryBank::new(3, 0.5);
        b.register_doc("alpha", vec![1.0, 0.0, 0.0]);
        b.register_doc("beta", vec![0.0, 1.0, 0.0]);
        let hints = b.guide(&[0.9, 0.1, 0.0]);
        assert_eq!(hints[0], "alpha");
    }
}
