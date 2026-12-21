//! Decoder methods extracted from model.rs.
use super::*;

impl Decoder {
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

    pub(super) fn snapshot_inner(&self, chunk_len: usize, full: bool) -> SpecSnapshot {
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
            conv_buf: self.st.conv_buf.clone(),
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
        self.st.conv_buf = snap.conv_buf;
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
}
