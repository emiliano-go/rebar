//! Snapshot serialization for speculative rollback.
use super::*;

/// Inverse of [`SpecSnapshot::encode_kv`]: `(kv, ring_full, cap, hd)`. A
/// canonical full-ring entry decodes to one segment per head starting at
/// physical slot 0, which restore copies to the same places the segmented
/// form would have.
pub(super) fn decode_kv(
    r: &mut codec::Reader,
) -> Option<(
    Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)>,
    bool,
    usize,
    usize,
)> {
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
        w.vec_f32(&self.conv_buf);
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
        let conv_buf = r.vec_f32()?;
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
            conv_buf,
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
    pub(super) fn encode_kv(&self, w: &mut codec::Writer) {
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
