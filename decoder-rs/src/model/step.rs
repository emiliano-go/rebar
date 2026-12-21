//! Decoder methods extracted from model.rs.
use super::*;

impl Decoder {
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
            let room =
                (self.cfg.band - pos % self.cfg.band).min(self.cfg.tile - pos % self.cfg.tile);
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

    pub(super) fn step_impl(&mut self, tokens: &[u16], all_logits: bool) -> Vec<f32> {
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
        // The ConvByte-Stem sits at the same byte boundary as the reference
        // graft: after the embedding, the slow read and the index, before
        // block 0. Its history is continuous across tiles and calls.
        if self.conv_stem_active() {
            let cin = sized(&mut s.conv_in, n * d);
            cin.copy_from_slice(&x);
            super::conv::conv_stem_apply(
                self.conv_stem.as_ref().unwrap(),
                &mut self.st.conv_buf,
                cin,
                &mut x,
                n,
                d,
            );
        }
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
}
