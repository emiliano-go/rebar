//! Unified row stream: one band pass serves rows from many sessions.
//!
//! The band is the scheduling quantum. A step takes up to `band` rows, each
//! row is `(session, token)`, a session's rows form one contiguous run at
//! that session's own positions, and every matrix product streams the
//! weights once for all of them. What is per session is the carried state
//! (KV ring, bank, slow memories, read vector, tile sums) and the mask; what
//! is shared is every weight.
//!
//! The base checkpoint carries its whole session state in [`State`]. The
//! optional grafts (persistent index, copy gate, engram history, pointer
//! head, summarised carry) keep mutable state on the `Decoder` itself, not in
//! `State`, so a batch would share it across sessions; `can_batch` refuses
//! those and the caller keeps the serialized path.

use super::*;

impl State {
    /// A fresh session state for this geometry: the same zeroed rings the
    /// loader builds, without touching the decoder's own state.
    pub fn fresh(cfg: &Cfg) -> State {
        let ring = |n: usize| (0..cfg.layers).map(|_| vec![0f32; n]).collect::<Vec<_>>();
        State {
            t: 0,
            k: ring(cfg.cap * cfg.heads * cfg.hd),
            v: ring(cfg.cap * cfg.heads * cfg.hd),
            n: 0,
            k0: 0,
            ring0: 0,
            bank: Vec::new(),
            mems: (0..cfg.levels).map(|_| vec![0f32; cfg.d * cfg.d]).collect(),
            read_vec: vec![0f32; cfg.d],
            tile_sums: ring(cfg.d),
            tile_n: 0,
            ptr_keys: Vec::new(),
            ptr_ids: Vec::new(),
            // The conv-stem history is sized from the loaded graft, which a
            // bare geometry does not carry; the shipped checkpoint has no
            // stem. (master's merge of the row stream lost this field.)
            conv_buf: Vec::new(),
        }
    }

    /// Reset a pooled session for reuse: the ring's live region is empty and
    /// every per-session accumulator is back to a fresh session's value.
    /// Stale KV slots past `n` are never read (writes start at `ring0` and
    /// advance with `n`), so they are left alone, as `Decoder::reset` does.
    /// This session's next absolute position, for a scheduler slicing at
    /// band edges.
    pub fn position(&self) -> usize {
        self.t
    }

    pub fn reset_session(&mut self) {
        self.t = 0;
        self.n = 0;
        self.k0 = 0;
        self.ring0 = 0;
        self.bank.clear();
        self.ptr_keys.clear();
        self.ptr_ids.clear();
        self.read_vec.iter_mut().for_each(|x| *x = 0.0);
        for mem in self.mems.iter_mut() {
            mem.iter_mut().for_each(|x| *x = 0.0);
        }
        for ts in self.tile_sums.iter_mut() {
            ts.iter_mut().for_each(|x| *x = 0.0);
        }
        self.tile_n = 0;
    }
}

impl Decoder {
    /// Whether a row batch can be served by the shared-weight path.
    ///
    /// The batch keeps every session's state in `State`; a graft whose state
    /// lives on the decoder (index table and history, copy stream, engram
    /// history, pointer history, summarised carry) would be shared by every
    /// session, so any of them present refuses the batch even when switched
    /// off - its stream state advances on every call in the serial path.
    pub fn can_batch(&self) -> bool {
        // THINK sits in the default mask; only a non-off mode changes the
        // forward, so the mode decides, not the bit.
        self.think.mode == ThinkMode::Off
            && self.active_features & (0xffff_ff00 & !FEATURE_THINK) == 0
            && self.index.is_none()
            && self.copy_gate.is_none()
            && self.engram.is_none()
            && self.res_engram.is_none()
            && self.ptr.is_none()
            && self.summary.is_none()
            && !self.debug
    }

    /// One band pass over rows from several sessions.
    ///
    /// `rows[i] = (session, token)`; a session's rows are one contiguous run,
    /// and each run stays inside its session's current band and tile. Returns
    /// one logits row per input row (`n * VOCAB`), which is what a scheduler
    /// needs to sample every request that finishes a token in this step.
    pub fn step_rows(&mut self, sess: &mut [State], rows: &[(u32, u16)]) -> Vec<f32> {
        let t_all = std::time::Instant::now();
        assert!(self.can_batch(), "this decoder cannot serve a row batch");
        let cfg = self.cfg;
        let d = cfg.d;
        let n = rows.len();
        assert!(n >= 1, "a band step needs at least one row");
        assert!(n <= cfg.cap, "a band step cannot exceed the ring");

        // Row metadata: which session, which row inside its run, absolute
        // position, and the runs themselves as (session, first, end).
        let mut row_sess = vec![0usize; n];
        let mut row_off = vec![0usize; n];
        let mut pos = vec![0usize; n];
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for (i, &(s, tok)) in rows.iter().enumerate() {
            let s = s as usize;
            assert!(s < sess.len(), "row {i} names session {s}");
            assert!((tok as usize) < VOCAB, "row {i} is outside the vocabulary");
            row_sess[i] = s;
            match runs.last_mut() {
                Some(r) if r.0 == s => r.2 = i + 1,
                _ => {
                    assert!(
                        !runs.iter().any(|r| r.0 == s),
                        "session {s} is split across the batch"
                    );
                    runs.push((s, i, i + 1));
                }
            }
            let a = runs.last().unwrap().1;
            row_off[i] = i - a;
            pos[i] = sess[s].t + row_off[i];
        }
        for &(s, a, b) in &runs {
            let st = &sess[s];
            let len = b - a;
            assert!(
                (st.t % cfg.band) + len <= cfg.band,
                "session {s} crossed a band edge at {} with {len} rows",
                st.t
            );
            assert!(
                (st.t % cfg.tile) + len <= cfg.tile,
                "session {s} crossed a tile edge at {} with {len} rows",
                st.t
            );
            assert!(
                st.n + len <= cfg.cap,
                "session {s} would overflow its ring"
            );
        }

        // The mask is per row: each session's own anchor, k0 and carried count.
        let mut cuts = vec![0usize; n];
        for &(s, a, b) in &runs {
            let st = &sess[s];
            for i in a..b {
                let lo = self.visible_from(pos[i]);
                cuts[i] = if st.n == 0 {
                    0
                } else {
                    lo.saturating_sub(st.k0).min(st.n)
                };
            }
        }

        let mut s = std::mem::take(&mut self.scratch);
        let mut trace: Vec<(String, Vec<f32>)> = Vec::new();
        let mut xv = std::mem::take(&mut s.x);
        let x = sized(&mut xv, n * d);
        for i in 0..n {
            let tok = rows[i].1 as usize;
            x[i * d..(i + 1) * d].copy_from_slice(&self.emb[tok * d..(tok + 1) * d]);
        }
        if self.skip & 8 == 0 && self.slow.is_some() {
            let g = self.g_slow;
            for i in 0..n {
                let rv = &sess[row_sess[i]].read_vec;
                axpy(g, rv, &mut x[i * d..(i + 1) * d]);
            }
        }

        let use_exp = !self.noexp;
        let use_gemm = self.gemm;
        let mut attn_us = 0u128;
        for li in 0..cfg.layers {
            self.block_qkv(li, x, n, &pos, &mut s, &mut trace);
            let t_attn = std::time::Instant::now();
            self.block_attend_rows(
                li,
                n,
                &cuts,
                sess,
                &row_sess,
                &row_off,
                &mut s,
                use_exp,
                &mut trace,
            );
            attn_us += t_attn.elapsed().as_micros();
            self.block_out(li, x, n, &mut s, use_gemm, &mut trace);
            let banks: Vec<&[f32]> = (0..n).map(|i| &sess[row_sess[i]].bank[..]).collect();
            self.block_bank(li, x, n, &banks, &mut s, use_exp);
            self.block_mlp(li, x, n, &mut s, use_exp, use_gemm, &mut trace);
            self.block_moe(li, x, n, &mut s, &mut trace);
            self.commit_rows(li, x, n, &s.kk, &s.vv, sess, &row_sess, &row_off);
        }

        // Carry bookkeeping per session: append this step's keys, then drop
        // what fell out of the window.
        for &(si, a, b) in &runs {
            let st = &mut sess[si];
            st.n += b - a;
            if st.n > cfg.keep {
                let drop = st.n - cfg.keep;
                st.ring0 = (st.ring0 + drop) % cfg.cap;
                st.n -= drop;
                st.k0 += drop;
            }
        }

        // One logits row per input row. The head is a matrix product like any
        // other, so it streams the embedding once for the whole batch.
        let xn_all = sized(&mut s.xn_all, n * d);
        for i in 0..n {
            rmsnorm_row(
                &x[i * d..(i + 1) * d],
                &self.norm,
                &mut xn_all[i * d..(i + 1) * d],
                d,
                RMS_EPS,
            );
        }
        let mut out = vec![0f32; n * VOCAB];
        matmat_rows(
            xn_all,
            n,
            &self.emb,
            self.emb_h.as_deref(),
            VOCAB,
            d,
            &mut out,
            self.exec.as_ref(),
            self.gemm,
        );

        for &(si, a, b) in &runs {
            let st = &mut sess[si];
            st.t += b - a;
            st.tile_n += b - a;
        }
        // A tile closes per session, at that session's own clock. The decoder's
        // own state is the spare slot the session is swapped through, so the
        // existing close_tile runs unchanged.
        for &(si, _, _) in &runs {
            if sess[si].tile_n >= cfg.tile {
                assert_eq!(sess[si].tile_n, cfg.tile, "a call crossed a tile edge");
                std::mem::swap(&mut self.st, &mut sess[si]);
                self.close_tile(&mut s);
                std::mem::swap(&mut self.st, &mut sess[si]);
            }
        }

        s.x = xv;
        self.scratch = s;
        if self.rows_profile {
            eprintln!(
                "ROWS n={n} attn_us={attn_us} total_us={}",
                t_all.elapsed().as_micros()
            );
        }
        out
    }

    /// Attention for every row over its own session's carried keys.
    ///
    /// `kk`/`vv` hold the whole call's keys, so a row's causal prefix is the
    /// slice starting at its run: row `i` of session run `[a, b)` sees rows
    /// `a..=i` and its session's ring, exactly as `block_attend` sees the one
    /// sequence it serves.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn block_attend_rows(
        &self,
        li: usize,
        n: usize,
        cuts: &[usize],
        sess: &[State],
        row_sess: &[usize],
        row_off: &[usize],
        s: &mut Scratch,
        use_exp: bool,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        let cfg = self.cfg;
        let h = cfg.heads;
        let hd = cfg.hd;
        let cap = cfg.cap;
        let sinks = cfg.sinks;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let blk = &self.blocks[li];
        let Scratch {
            q,
            kk,
            vv,
            att,
            acc,
            attn_acc,
            ..
        } = s;
        let att = sized(att, n * h * hd);
        if self.attn_rows && self.exec.is_some() {
            // Band-major sweep: one pool item per (row, head) instead of one
            // row at a time. The items are independent - each writes only its
            // own attention row and accumulator - so the pool can spread them
            // across cores the way the single-sequence path already does.
            let accs = sized(attn_acc, n * h * hd);
            let q_addr = q.as_ptr() as usize;
            let kk_addr = kk.as_ptr() as usize;
            let vv_addr = vv.as_ptr() as usize;
            let att_addr = att.as_mut_ptr() as usize;
            let acc_addr = accs.as_mut_ptr() as usize;
            let cuts_addr = cuts.as_ptr() as usize;
            let row_sess_addr = row_sess.as_ptr() as usize;
            let row_off_addr = row_off.as_ptr() as usize;
            let sess_addr = sess.as_ptr() as usize;
            let sess_len = sess.len();
            let sk_addr = blk.sink_k.as_ptr() as usize;
            let sv_addr = blk.sink_v.as_ptr() as usize;
            let items = n * h;
            par_rows(self.exec.as_ref(), items, move |item| {
                let i = item / h;
                let hh = item % h;
                // SAFETY: par_rows drains before returning, so every slice
                // reconstructed here outlives the dispatch. Item (i, hh)
                // reads row i of q/cuts and session state, and writes only
                // attention row i, head hh, and its own accumulator.
                let cuts = unsafe { std::slice::from_raw_parts(cuts_addr as *const usize, n) };
                let row_sess =
                    unsafe { std::slice::from_raw_parts(row_sess_addr as *const usize, n) };
                let row_off =
                    unsafe { std::slice::from_raw_parts(row_off_addr as *const usize, n) };
                let sess =
                    unsafe { std::slice::from_raw_parts(sess_addr as *const State, sess_len) };
                let q = unsafe { std::slice::from_raw_parts(q_addr as *const f32, n * h * hd) };
                let kk = unsafe { std::slice::from_raw_parts(kk_addr as *const f32, n * h * hd) };
                let vv = unsafe { std::slice::from_raw_parts(vv_addr as *const f32, n * h * hd) };
                let att =
                    unsafe { std::slice::from_raw_parts_mut(att_addr as *mut f32, n * h * hd) };
                let accs =
                    unsafe { std::slice::from_raw_parts_mut(acc_addr as *mut f32, n * h * hd) };
                let sk =
                    unsafe { std::slice::from_raw_parts(sk_addr as *const f32, h * sinks * hd) };
                let sv =
                    unsafe { std::slice::from_raw_parts(sv_addr as *const f32, h * sinks * hd) };
                let st = &sess[row_sess[i]];
                let a = i - row_off[i];
                let qi = row_off[i];
                let qd = (i * h + hh) * hd;
                attend_one(
                    &q[qd..qd + hd],
                    &kk[a * h * hd..],
                    &vv[a * h * hd..],
                    &sk[hh * sinks * hd..(hh + 1) * sinks * hd],
                    &sv[hh * sinks * hd..(hh + 1) * sinks * hd],
                    &st.k[li][hh * cap * hd..(hh + 1) * cap * hd],
                    &st.v[li][hh * cap * hd..(hh + 1) * cap * hd],
                    cuts[i],
                    st.n,
                    st.ring0,
                    cap,
                    sinks,
                    hd,
                    h,
                    hh,
                    qi,
                    scale,
                    use_exp,
                    &mut accs[item * hd..(item + 1) * hd],
                    &mut att[qd..qd + hd],
                );
            });
            if self.debug && li == 0 {
                trace.push(("l0.att0".to_string(), att[..hd].to_vec()));
            }
            return;
        }
        let acc = sized(acc, hd);
        for i in 0..n {
            let st = &sess[row_sess[i]];
            let a = i - row_off[i];
            let qi = row_off[i];
            for hh in 0..h {
                let qd = (i * h + hh) * hd;
                attend_one(
                    &q[qd..qd + hd],
                    &kk[a * h * hd..],
                    &vv[a * h * hd..],
                    &blk.sink_k[hh * sinks * hd..(hh + 1) * sinks * hd],
                    &blk.sink_v[hh * sinks * hd..(hh + 1) * sinks * hd],
                    &st.k[li][hh * cap * hd..(hh + 1) * cap * hd],
                    &st.v[li][hh * cap * hd..(hh + 1) * cap * hd],
                    cuts[i],
                    st.n,
                    st.ring0,
                    cap,
                    sinks,
                    hd,
                    h,
                    hh,
                    qi,
                    scale,
                    use_exp,
                    acc,
                    &mut att[qd..qd + hd],
                );
            }
        }
        if self.debug && li == 0 {
            trace.push(("l0.att0".to_string(), att[..hd].to_vec()));
        }
    }

    /// Write this call's keys and values into each row's own session ring and
    /// add the hidden rows to their sessions' open tile.
    pub(super) fn commit_rows(
        &self,
        li: usize,
        x: &[f32],
        n: usize,
        kk: &[f32],
        vv: &[f32],
        sess: &mut [State],
        row_sess: &[usize],
        row_off: &[usize],
    ) {
        let cfg = self.cfg;
        let d = cfg.d;
        let h = cfg.heads;
        let hd = cfg.hd;
        for i in 0..n {
            let st = &mut sess[row_sess[i]];
            let off = row_off[i];
            for hh in 0..h {
                let phys = (st.ring0 + st.n + off) % cfg.cap;
                let dst = (hh * cfg.cap + phys) * hd;
                let src = (i * h + hh) * hd;
                st.k[li][dst..dst + hd].copy_from_slice(&kk[src..src + hd]);
                st.v[li][dst..dst + hd].copy_from_slice(&vv[src..src + hd]);
            }
            axpy(1.0, &x[i * d..(i + 1) * d], &mut st.tile_sums[li][..d]);
        }
    }

    /// The serialized path for one session's run: the session state is
    /// swapped into the decoder, the ordinary step runs, and the state is
    /// swapped back. Used by the serving loop when `can_batch` is false and
    /// only one session is open, so a feature checkpoint keeps working with
    /// exactly the serialized semantics it had.
    pub fn step_session(&mut self, st: &mut State, tokens: &[u16]) -> Vec<f32> {
        std::mem::swap(&mut self.st, st);
        let mut out = vec![0f32; tokens.len() * VOCAB];
        self.step_into(tokens, true, &mut out);
        std::mem::swap(&mut self.st, st);
        out
    }
}
