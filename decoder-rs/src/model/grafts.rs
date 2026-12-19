//! Decoder methods extracted from model.rs.
use super::*;

impl Decoder {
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
    pub(super) fn pointer_apply(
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
    pub(super) fn engram_apply(
        &mut self,
        tokens: &[u16],
        n: usize,
        all_logits: bool,
        out: &mut [f32],
    ) {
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
    pub(super) fn residual_engram_embed(&mut self, tokens: &[u16], n: usize, x: &mut [f32]) {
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
    pub(super) fn copy_apply(
        &mut self,
        tokens: &[u16],
        n: usize,
        all_logits: bool,
        out: &mut [f32],
    ) {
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
}
