//! Decoder methods extracted from model.rs.
use super::*;

impl Decoder {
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
    pub(super) fn index_observe(&mut self, tokens: &[u16], x: &mut [f32], s: &mut Scratch) {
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
    pub(super) fn index_apply(&self, n: usize, all_logits: bool, out: &mut [f32], s: &Scratch) {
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
    pub(super) fn index_store(&mut self, z: &[f32]) {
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
    pub(super) fn compress_carry(&mut self, s: &mut Scratch) {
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
                    src_k[j * hd..(j + 1) * hd].copy_from_slice(&self.st.k[li][src..src + hd]);
                    src_v[j * hd..(j + 1) * hd].copy_from_slice(&self.st.v[li][src..src + hd]);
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

    pub(super) fn close_tile(&mut self, s: &mut Scratch) {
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
