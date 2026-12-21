//! Decoder methods extracted from model.rs.
use super::*;

impl Decoder {
    /// One block pass over `n` positions with the ring state as it is on
    /// entry. The think modes call this several times per layer and commit
    /// only the pass whose k/v the reference returns; the caller still owns
    /// `s.kk`/`s.vv` when this returns, so committing is its decision.
    pub(super) fn block_forward(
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
        let use_exp = !self.noexp;
        let use_gemm = self.gemm;
        let dbg = self.debug;
        let mut tseg = std::time::Instant::now();

        // The mask anchor is constant inside one band, so the first row's
        // position gives the whole call's cut.
        let lo = self.visible_from(t0);
        let cut = if self.st.n == 0 {
            0
        } else {
            lo.saturating_sub(self.st.k0).min(self.st.n)
        };
        let pos: Vec<usize> = (t0..t0 + n).collect();
        self.block_qkv(li, x, n, &pos, s, trace);
        segs.pre += tseg.elapsed();
        tseg = std::time::Instant::now();

        self.block_attend(li, n, cut, s, use_exp, trace);
        segs.attn += tseg.elapsed();
        tseg = std::time::Instant::now();

        self.block_out(li, x, n, s, use_gemm, trace);
        segs.out += tseg.elapsed();
        tseg = std::time::Instant::now();

        let banks: Vec<&[f32]> = vec![&self.st.bank; n];
        self.block_bank(li, x, n, &banks, s, use_exp);
        segs.bank += tseg.elapsed();
        tseg = std::time::Instant::now();

        self.block_mlp(li, x, n, s, use_exp, use_gemm, trace);
        segs.ffn += tseg.elapsed();
        tseg = std::time::Instant::now();

        self.block_moe(li, x, n, s, trace);
        segs.pool += tseg.elapsed();
        if dbg && li == 0 {
            trace.push(("l0.pool".to_string(), x[..d].to_vec()));
        }
        if dbg {
            trace.push((format!("x{li}"), x[..d].to_vec()));
        }
    }

    /// The output projection and residual add of one block pass.
    pub(super) fn block_out(
        &self,
        li: usize,
        x: &mut [f32],
        n: usize,
        s: &mut Scratch,
        use_gemm: bool,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        let cfg = self.cfg;
        let d = cfg.d;
        let hd = cfg.hd;
        let dbg = self.debug;
        let att = sized(&mut s.att, n * cfg.heads * hd);
        let blk = &self.blocks[li];
        let oall = sized(&mut s.oall, n * d);
        matmat_rows(
            att,
            n,
            &blk.out,
            blk.out_h.as_deref(),
            d,
            cfg.heads * hd,
            oall,
            self.exec.as_ref(),
            use_gemm,
        );
        let o_addr = oall.as_ptr() as usize;
        let x_addr = x.as_mut_ptr() as usize;
        par_rows(self.exec.as_ref(), n, |i| {
            // SAFETY: job i adds row i of oall into row i of x.
            let oall = unsafe { std::slice::from_raw_parts(o_addr as *const f32, n * d) };
            let x = unsafe { std::slice::from_raw_parts_mut(x_addr as *mut f32, n * d) };
            axpy(1.0, &oall[i * d..i * d + d], &mut x[i * d..i * d + d]);
        });
        if dbg && li == 0 {
            trace.push(("l0.out".to_string(), x[..d].to_vec()));
        }
    }

    /// The exact bank cross-attention of one block pass. `banks[i]` is row
    /// i's bank, so a row batch over sessions reads each row's own bank.
    pub(super) fn block_bank(
        &self,
        li: usize,
        x: &mut [f32],
        n: usize,
        banks: &[&[f32]],
        s: &mut Scratch,
        use_exp: bool,
    ) {
        let cfg = self.cfg;
        let d = cfg.d;
        let use_gemm = self.gemm;
        let blk = &self.blocks[li];
        let sq = if self.skip & 4 == 0 {
            blk.sq.as_ref()
        } else {
            None
        };
        let Some(sq) = sq else { return };
        if banks.iter().all(|b| b.is_empty()) {
            return;
        }
        let qs_all = sized(&mut s.qs_all, n * d);
        matmat_rows(
            x,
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
            let bank = banks[i];
            let nbank = bank.len() / d;
            if nbank == 0 {
                continue;
            }
            let qs = &qs_all[i * d..i * d + d];
            let sc = sized(&mut s.bank_sc, nbank);
            for si in 0..nbank {
                sc[si] = dot(qs, &bank[si * d..si * d + d], d);
            }
            softmax_inplace(sc, use_exp);
            let sgv = dot(&x[i * d..i * d + d], blk.sg_w.as_ref().unwrap(), d) + blk.sg_b;
            let gate = self.g_bank * sigmoid(sgv);
            for si in 0..nbank {
                let w = gate * sc[si];
                axpy(w, &bank[si * d..si * d + d], &mut x[i * d..i * d + d]);
            }
        }
    }

    pub(super) fn block_qkv(
        &mut self,
        li: usize,
        x: &[f32],
        n: usize,
        pos: &[usize],
        s: &mut Scratch,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        let cfg = self.cfg;
        let d = cfg.d;
        let h = cfg.heads;
        let hd = cfg.hd;
        let use_gemm = self.gemm;
        let dbg = self.debug;
        let half_h0 = hd / 2;
        let xn = sized(&mut s.xn, n * d);
        let qkv = sized(&mut s.qkv, n * 3 * d);
        let q = sized(&mut s.q, n * h * hd);
        let kk = sized(&mut s.kk, n * h * hd);
        let vv = sized(&mut s.vv, n * h * hd);
        let sin_t = sized(&mut s.sin_t, n * half_h0);
        let cos_t = sized(&mut s.cos_t, n * half_h0);
        let blk = &self.blocks[li];
        let xn_addr = xn.as_mut_ptr() as usize;
        let x_addr = x.as_ptr() as usize;
        par_rows(self.exec.as_ref(), n, |i| {
            // SAFETY: job i writes row i of xn and reads row i of x; the rows
            // are disjoint and both buffers outlive the dispatch.
            let xn = unsafe { std::slice::from_raw_parts_mut(xn_addr as *mut f32, n * d) };
            let x = unsafe { std::slice::from_raw_parts(x_addr as *const f32, n * d) };
            rmsnorm_row(&x[i * d..i * d + d], &blk.n1, &mut xn[i * d..i * d + d], d, RMS_EPS);
        });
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
            let sin_addr = sin_t.as_mut_ptr() as usize;
            let cos_addr = cos_t.as_mut_ptr() as usize;
            let rope_inv = &blk.rope_inv;
            let pos_addr = pos.as_ptr() as usize;
            par_rows(self.exec.as_ref(), n, |i| {
                // SAFETY: pos has n entries and job i reads only entry i.
                let pos_t = unsafe { std::slice::from_raw_parts(pos_addr as *const usize, n) };
                let pos = pos_t[i] as f64;
                // SAFETY: job i writes only row i of each table.
                let sin_t = unsafe { std::slice::from_raw_parts_mut(sin_addr as *mut f32, n * half_h) };
                let cos_t = unsafe { std::slice::from_raw_parts_mut(cos_addr as *mut f32, n * half_h) };
                for j in 0..half_h {
                    let f = pos * (rope_inv[j] as f64);
                    let (s, c) = f.sin_cos();
                    sin_t[i * half_h + j] = s as f32;
                    cos_t[i * half_h + j] = c as f32;
                }
            });
        }
        {
            let qkv_addr = qkv.as_ptr() as usize;
            let q_addr = q.as_mut_ptr() as usize;
            let kk_addr = kk.as_mut_ptr() as usize;
            let vv_addr = vv.as_mut_ptr() as usize;
            let sin_addr = sin_t.as_ptr() as usize;
            let cos_addr = cos_t.as_ptr() as usize;
            par_rows(self.exec.as_ref(), n, |i| {
                // SAFETY: job i owns row i of q/kk/vv and reads row i of the
                // qkv projection and of the rope tables; all outlive the
                // dispatch.
                let qkv = unsafe { std::slice::from_raw_parts(qkv_addr as *const f32, n * 3 * d) };
                let q = unsafe { std::slice::from_raw_parts_mut(q_addr as *mut f32, n * h * hd) };
                let kk = unsafe { std::slice::from_raw_parts_mut(kk_addr as *mut f32, n * h * hd) };
                let vv = unsafe { std::slice::from_raw_parts_mut(vv_addr as *mut f32, n * h * hd) };
                let sin_t = unsafe { std::slice::from_raw_parts(sin_addr as *const f32, n * half_h) };
                let cos_t = unsafe { std::slice::from_raw_parts(cos_addr as *const f32, n * half_h) };
                for hh in 0..h {
                    let base = i * 3 * d + hh * hd;
                    let qd = (i * h + hh) * hd;
                    rmsnorm_row(&qkv[base..base + hd], &blk.q_norm, &mut q[qd..qd + hd], hd, RMS_EPS);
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
            });
        }
        if dbg && li == 0 {
            trace.push(("l0.q0".to_string(), q[..hd].to_vec()));
            trace.push(("l0.k0".to_string(), kk[..hd].to_vec()));
        }
    }

    fn block_attend(
        &mut self,
        li: usize,
        n: usize,
        cut: usize,
        s: &mut Scratch,
        use_exp: bool,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        let cfg = self.cfg;
        let h = cfg.heads;
        let hd = cfg.hd;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let dbg = self.debug;
        let q = sized(&mut s.q, n * h * hd);
        let kk = sized(&mut s.kk, n * h * hd);
        let vv = sized(&mut s.vv, n * h * hd);
        let att = sized(&mut s.att, n * h * hd);
        let blk = &self.blocks[li];
        let acc = sized(&mut s.acc, hd);
        if n >= 16 && !self.bi_block {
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
                let nw = (pool.lanes() * 2).min(items).max(1);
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
                            if self.bi_block { n - 1 } else { i },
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
                        if self.bi_block { n - 1 } else { i },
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
    }

    pub(super) fn block_mlp(
        &mut self,
        li: usize,
        x: &mut [f32],
        n: usize,
        s: &mut Scratch,
        use_exp: bool,
        use_gemm: bool,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        let cfg = self.cfg;
        let d = cfg.d;
        let dbg = self.debug;
        let blk = &self.blocks[li];
        let ff = cfg.ffn;
        // skipped in place rather than duplicated behind an `if`: the mask is
        // only ever used to bisect a parity difference
        if self.skip & 2 == 0 {
            let xm_all = sized(&mut s.xm_all, n * d);
            let xm_addr = xm_all.as_mut_ptr() as usize;
            let x_addr = x.as_ptr() as usize;
            par_rows(self.exec.as_ref(), n, |i| {
                // SAFETY: job i writes row i of xm_all from row i of x.
                let xm_all = unsafe { std::slice::from_raw_parts_mut(xm_addr as *mut f32, n * d) };
                let x = unsafe { std::slice::from_raw_parts(x_addr as *const f32, n * d) };
                rmsnorm_row(
                    &x[i * d..i * d + d],
                    &blk.n2,
                    &mut xm_all[i * d..i * d + d],
                    d,
                    RMS_EPS,
                );
            });
            let h1_all = sized(&mut s.h1_all, n * ff);
            let h3_all = sized(&mut s.h3_all, n * ff);
            // w1 and w3 read the same input and are independent: one dispatch
            // for the pair when both are f32 and the gemm kernel is in use.
            let pair_batched = self.mlp_batch
                && use_gemm
                && blk.w1_h.is_none()
                && blk.w3_h.is_none()
                && self.exec.is_some();
            if n == 1 && self.exec.is_some() {
                // Decode: both projections over the same row, one dispatch.
                let mut b = MatvecBatch::new(self.exec.as_ref().unwrap());
                b.matvec(&xm_all[..], &blk.w1, blk.w1_h.as_deref(), ff, d, h1_all);
                b.matvec(&xm_all[..], &blk.w3, blk.w3_h.as_deref(), ff, d, h3_all);
                b.finish();
            } else if pair_batched {
                let mut b = GemmBatch::new(self.exec.as_ref().unwrap());
                b.gemm(&xm_all[..], n, &blk.w1, ff, d, h1_all);
                b.gemm(&xm_all[..], n, &blk.w3, ff, d, h3_all);
                b.finish();
            } else {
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
            }
            {
                let h1_addr = h1_all.as_mut_ptr() as usize;
                let h3_addr = h3_all.as_ptr() as usize;
                par_rows(self.exec.as_ref(), n, |i| {
                    // SAFETY: job i writes only row i of h1 and reads row i
                    // of h3; the gated product is per row.
                    let h1_all = unsafe { std::slice::from_raw_parts_mut(h1_addr as *mut f32, n * ff) };
                    let h3_all = unsafe { std::slice::from_raw_parts(h3_addr as *const f32, n * ff) };
                    silu_mul(&mut h1_all[i * ff..(i + 1) * ff], &h3_all[i * ff..(i + 1) * ff], use_exp);
                });
            }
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
            let o_addr = o_all.as_ptr() as usize;
            let x_addr = x.as_mut_ptr() as usize;
            par_rows(self.exec.as_ref(), n, |i| {
                // SAFETY: job i adds row i of o_all into row i of x.
                let o_all = unsafe { std::slice::from_raw_parts(o_addr as *const f32, n * d) };
                let x = unsafe { std::slice::from_raw_parts_mut(x_addr as *mut f32, n * d) };
                axpy(1.0, &o_all[i * d..i * d + d], &mut x[i * d..i * d + d]);
            });
        }

        if dbg && li == 0 {
            trace.push(("l0.mlp".to_string(), x[..d].to_vec()));
        }
    }

    pub(super) fn block_moe(
        &mut self,
        li: usize,
        x: &mut [f32],
        n: usize,
        s: &mut Scratch,
        trace: &mut Vec<(String, Vec<f32>)>,
    ) {
        let d = self.cfg.d;
        let dbg = self.debug;
        let use_exp = !self.noexp;
        let use_gemm = self.gemm;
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
                // One shared row space for every expert: token rows are
                // packed per expert, then each phase (w1, activation, w2)
                // walks them once. Keeping the space whole is what lets the
                // expert GEMMs share a single pool dispatch instead of one
                // barrier per expert per matrix.
                let groups = std::mem::take(&mut s.groups);
                s.offs.resize(e_n, 0);
                let offs = &mut s.offs[..e_n];
                let mut off = 0usize;
                for e in 0..e_n {
                    offs[e] = off;
                    off += groups[e].len();
                }
                if off > 0 {
                    let (xg_buf, h_buf, a_buf, o_buf) =
                        (&mut s.xg, &mut s.h_all, &mut s.a_all, &mut s.o_grp);
                    let xg_all = sized(xg_buf, off * d);
                    // Rows of the packed space are expert-major, so a row's
                    // source is the expert whose offset bracket holds it.
                    let xg_addr = xg_all.as_mut_ptr() as usize;
                    let x_addr = x.as_ptr() as usize;
                    let offs_addr = offs.as_ptr() as usize;
                    let grp = &groups;
                    par_rows(self.exec.as_ref(), off, |row| {
                        // SAFETY: job `row` writes only row `row` of xg_all and
                        // reads row `tok` of x, which it does not write.
                        let offs = unsafe { std::slice::from_raw_parts(offs_addr as *const usize, e_n) };
                        let e = offs.partition_point(|&o| o <= row) - 1;
                        let tok = grp[e][row - offs[e]].0;
                        let xg_all = unsafe { std::slice::from_raw_parts_mut(xg_addr as *mut f32, off * d) };
                        let x = unsafe { std::slice::from_raw_parts(x_addr as *const f32, n * d) };
                        xg_all[row * d..(row + 1) * d]
                            .copy_from_slice(&x[tok * d..(tok + 1) * d]);
                    });
                    let h_all = sized(h_buf, off * 2 * half);
                    // The batched path needs f32 weights and the gemm kernel;
                    // the f16 or hand-kernel path keeps its per-expert calls.
                    let batchable = self.moe_batch
                        && use_gemm
                        && pool.w1t_h.is_none()
                        && pool.w2t_h.is_none()
                        && self.exec.is_some();
                    if batchable {
                        let mut b = GemmBatch::new(self.exec.as_ref().unwrap());
                        for e in 0..e_n {
                            let m = groups[e].len();
                            if m == 0 {
                                continue;
                            }
                            let w1t = &pool.w1t[e * d * 2 * half..(e + 1) * d * 2 * half];
                            b.gemm(
                                &xg_all[offs[e] * d..],
                                m,
                                w1t,
                                2 * half,
                                d,
                                &mut h_all[offs[e] * 2 * half..],
                            );
                        }
                        b.finish();
                    } else {
                        for e in 0..e_n {
                            let m = groups[e].len();
                            if m == 0 {
                                continue;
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
                            matmat_rows(
                                &xg_all[offs[e] * d..],
                                m,
                                w1t,
                                w1t_h,
                                2 * half,
                                d,
                                &mut h_all[offs[e] * 2 * half..],
                                self.exec.as_ref(),
                                use_gemm,
                            );
                        }
                    }
                    let a_all = sized(a_buf, off * half);
                    let h_addr = h_all.as_ptr() as usize;
                    let a_addr = a_all.as_mut_ptr() as usize;
                    par_rows(self.exec.as_ref(), off, |row| {
                        // SAFETY: job `row` reads row `row` of h_all and writes
                        // row `row` of a_all; the rows are disjoint.
                        let h_all =
                            unsafe { std::slice::from_raw_parts(h_addr as *const f32, off * 2 * half) };
                        let a_all =
                            unsafe { std::slice::from_raw_parts_mut(a_addr as *mut f32, off * half) };
                        let hb = row * 2 * half;
                        let ab = row * half;
                        let (first, second) = h_all[hb..hb + 2 * half].split_at(half);
                        let act = &mut a_all[ab..ab + half];
                        act.copy_from_slice(first);
                        silu_mul(act, second, use_exp);
                    });
                    let o_all = sized(o_buf, off * d);
                    if batchable {
                        let mut b = GemmBatch::new(self.exec.as_ref().unwrap());
                        for e in 0..e_n {
                            let m = groups[e].len();
                            if m == 0 {
                                continue;
                            }
                            let w2t = &pool.w2t[e * half * d..(e + 1) * half * d];
                            b.gemm(
                                &a_all[offs[e] * half..],
                                m,
                                w2t,
                                d,
                                half,
                                &mut o_all[offs[e] * d..],
                            );
                        }
                        b.finish();
                    } else {
                        for e in 0..e_n {
                            let m = groups[e].len();
                            if m == 0 {
                                continue;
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
                            matmat_rows(
                                &a_all[offs[e] * half..],
                                m,
                                w2t,
                                w2t_h,
                                d,
                                half,
                                &mut o_all[offs[e] * d..],
                                self.exec.as_ref(),
                                use_gemm,
                            );
                        }
                    }
                    for e in 0..e_n {
                        for (r, &(tok, wgt)) in groups[e].iter().enumerate() {
                            let o = (offs[e] + r) * d;
                            axpy(g * wgt, &o_all[o..o + d], &mut x[tok * d..(tok + 1) * d]);
                        }
                    }
                }
                s.groups = groups;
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
                    // Both selected experts are independent: one dispatch
                    // for their w1 rows, one for their w2 rows. The last loop
                    // accumulates in ascending expert order, exactly as the
                    // sequential version did.
                    let nsel = (0..e_n).filter(|&e| wof[e] != 0.0).count();
                    let hh_all = sized(&mut s.h_all, nsel * 2 * half);
                    let act_all = sized(&mut s.a_all, nsel * half);
                    let oe_all = sized(&mut s.o_grp, nsel * d);
                    let out_i = sized(&mut s.out_i, d);
                    out_i.iter_mut().for_each(|v| *v = 0.0);
                    let xrow = &x[i * d..i * d + d];
                    if let Some(pool_th) = self.exec.as_ref() {
                        let mut b = MatvecBatch::new(pool_th);
                        let mut slot = 0usize;
                        for e in 0..e_n {
                            if wof[e] == 0.0 {
                                continue;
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
                            b.matvec(
                                xrow,
                                w1t,
                                w1t_h,
                                2 * half,
                                d,
                                &mut hh_all[slot * 2 * half..(slot + 1) * 2 * half],
                            );
                            slot += 1;
                        }
                        b.finish();
                    } else {
                        let mut slot = 0usize;
                        for e in 0..e_n {
                            if wof[e] == 0.0 {
                                continue;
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
                            matvec(
                                xrow,
                                w1t,
                                w1t_h,
                                2 * half,
                                d,
                                &mut hh_all[slot * 2 * half..(slot + 1) * 2 * half],
                            );
                            slot += 1;
                        }
                    }
                    // Same shape the grouped path uses: silu over the first
                    // half, gated by the second, eight lanes at a time.
                    let mut slot = 0usize;
                    for e in 0..e_n {
                        if wof[e] == 0.0 {
                            continue;
                        }
                        let hb = slot * 2 * half;
                        let ab = slot * half;
                        let (first, second) = hh_all[hb..hb + 2 * half].split_at(half);
                        let act = &mut act_all[ab..ab + half];
                        act.copy_from_slice(first);
                        silu_mul(act, second, use_exp);
                        if dbg && li == 0 {
                            trace.push((format!("l0.hh{e}"), first.to_vec()));
                            trace.push((format!("l0.act{e}"), act.to_vec()));
                        }
                        slot += 1;
                    }
                    if let Some(pool_th) = self.exec.as_ref() {
                        let mut b = MatvecBatch::new(pool_th);
                        let mut slot = 0usize;
                        for e in 0..e_n {
                            if wof[e] == 0.0 {
                                continue;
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
                            b.matvec(
                                &act_all[slot * half..(slot + 1) * half],
                                w2t,
                                w2t_h,
                                d,
                                half,
                                &mut oe_all[slot * d..(slot + 1) * d],
                            );
                            slot += 1;
                        }
                        b.finish();
                    } else {
                        let mut slot = 0usize;
                        for e in 0..e_n {
                            if wof[e] == 0.0 {
                                continue;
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
                            matvec(
                                &act_all[slot * half..(slot + 1) * half],
                                w2t,
                                w2t_h,
                                d,
                                half,
                                &mut oe_all[slot * d..(slot + 1) * d],
                            );
                            slot += 1;
                        }
                    }
                    let mut slot = 0usize;
                    for e in 0..e_n {
                        if wof[e] == 0.0 {
                            continue;
                        }
                        axpy(wof[e], &oe_all[slot * d..(slot + 1) * d], out_i);
                        slot += 1;
                    }
                    let g = self.g_moe;
                    axpy(g, out_i, &mut x[i * d..i * d + d]);
                }
            }
        }
    }

    /// Run every block once. `commit` writes this pass's k/v into the ring and
    /// adds its per-layer hidden states to the tile sums, which is what the
    /// reference returns from the final pass only.
    pub(super) fn run_stack(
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
    pub(super) fn commit_layer(&mut self, li: usize, x: &[f32], n: usize, kk: &[f32], vv: &[f32]) {
        let d = self.cfg.d;
        for i in 0..n {
            axpy(1.0, &x[i * d..(i + 1) * d], &mut self.st.tile_sums[li][..d]);
        }
        self.commit_kv(li, n, kk, vv);
    }

    pub(super) fn commit_kv(&mut self, li: usize, n: usize, kk: &[f32], vv: &[f32]) {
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

    pub(super) fn add_tile_sums(&mut self, li: usize, x: &[f32], n: usize) {
        let d = self.cfg.d;
        for i in 0..n {
            axpy(1.0, &x[i * d..(i + 1) * d], &mut self.st.tile_sums[li][..d]);
        }
    }
}
