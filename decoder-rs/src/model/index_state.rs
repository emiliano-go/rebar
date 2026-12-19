//! Persistent-index page and table implementations.
use super::*;

impl IndexPage {
    pub(super) fn empty(slots: usize, vw: usize) -> IndexPage {
        IndexPage {
            table: vec![0.0; slots * vw],
            seen: vec![0.0; slots],
            fp: vec![-1; slots],
            age: vec![0; slots],
            pos: vec![-1; slots],
        }
    }
}

impl IndexVal {
    pub(super) fn from_geometry(value: f32) -> Result<IndexVal, String> {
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
    pub(super) fn width(self, d: usize) -> usize {
        match self {
            IndexVal::Tile | IndexVal::Next => d,
            IndexVal::Byte => 1,
            IndexVal::Logit => VOCAB,
        }
    }

    pub(super) fn uses_residual(self) -> bool {
        matches!(self, IndexVal::Tile | IndexVal::Next)
    }
}
impl IndexState {
    pub(super) fn new(size: usize, vw: usize, tick: i64) -> IndexState {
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
    pub(super) fn from_parts(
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
    pub(super) fn page(&self, slot: usize) -> &IndexPage {
        debug_assert!(slot < self.size);
        &self.pages[slot / INDEX_PAGE_SLOTS]
    }

    #[inline]
    pub(super) fn seen(&self, slot: usize) -> f32 {
        self.page(slot).seen[slot % INDEX_PAGE_SLOTS]
    }

    #[inline]
    pub(super) fn fp(&self, slot: usize) -> i64 {
        self.page(slot).fp[slot % INDEX_PAGE_SLOTS]
    }

    #[inline]
    pub(super) fn age(&self, slot: usize) -> i64 {
        self.page(slot).age[slot % INDEX_PAGE_SLOTS]
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn pos(&self, slot: usize) -> i64 {
        self.page(slot).pos[slot % INDEX_PAGE_SLOTS]
    }

    /// One slot's table row. The page owns it contiguously, so retrieval reads
    /// it without copying.
    #[inline]
    pub(super) fn row(&self, slot: usize) -> &[f32] {
        let off = slot % INDEX_PAGE_SLOTS;
        &self.page(slot).table[off * self.vw..(off + 1) * self.vw]
    }

    /// Write one slot. `Arc::make_mut` copies the page only if a snapshot (or
    /// the base state) still shares it; after the first write to a page in a
    /// call it is uniquely owned and later writes are in place.
    pub(super) fn store_slot(&mut self, slot: usize, row: &[f32], fp: i64, age: i64, pos: i64) {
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
    pub(super) fn table_vec(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.size * self.vw);
        for p in &self.pages {
            out.extend_from_slice(&p.table);
        }
        out
    }

    #[cfg(test)]
    pub(super) fn fp_vec(&self) -> Vec<i64> {
        self.pages
            .iter()
            .flat_map(|p| p.fp.iter().copied())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn age_vec(&self) -> Vec<i64> {
        self.pages
            .iter()
            .flat_map(|p| p.age.iter().copied())
            .collect()
    }

    #[cfg(test)]
    pub(super) fn pos_vec(&self) -> Vec<i64> {
        self.pages
            .iter()
            .flat_map(|p| p.pos.iter().copied())
            .collect()
    }

    /// Deterministic encoding of the paged table for a snapshot. The pages
    /// are written in slot order, so the bytes depend on the state only.
    pub(super) fn encode(&self) -> Vec<u8> {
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
    pub(super) fn decode(bytes: &[u8]) -> Option<IndexState> {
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
impl PersistentIndex {
    /// Slots per set: the table is `ways`-associative.
    pub(super) fn sets(&self) -> usize {
        self.size / self.ways
    }

    /// The reference's `_slot`: the first way whose fingerprint matches,
    /// else the second way (or the only slot when direct-mapped).
    pub(super) fn slot_of(&self, key: i64) -> usize {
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
    pub(super) fn hit(&self, key: i64) -> Option<usize> {
        let idx = self.slot_of(key);
        (self.st.seen(idx) > 0.0 && self.st.fp(idx) == key).then_some(idx)
    }

    /// `v6.pack_keys` at one position: fold the trailing bytes, remember the
    /// byte for the next position, and return -1 while the key is partial.
    pub(super) fn key_for(&mut self, tok: u16) -> i64 {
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
    pub(super) fn store(&mut self, keys: &[i64], positions: &[i64], rows: &[f32], vw: usize) {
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
