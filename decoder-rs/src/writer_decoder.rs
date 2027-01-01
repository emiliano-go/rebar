//! Pure-Rust 350M GQA-4 KV-cache decoder scaffold (`WriterDecoder`, `KVCache`).
//!
//! Matches the append-only prefix invariant in `proofs/RebarWriter.lean`:
//! `KVCache::rewind(pos)` truncates the cache back to `pos`, preserving the
//! exact prefix KV states so speculative or reverted suffixes can be discarded
//! without recomputing earlier tokens.

/// Configuration for the GQA-4 Graph-Bound Writer decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriterConfig {
    pub n_layers: usize,
    pub d_model: usize,
    pub n_q: usize,
    pub n_kv: usize,
    pub d_ff: usize,
    pub v_fixed: usize,
    pub max_seq: usize,
}

impl WriterConfig {
    /// 350M configuration matching `training/writer/train_350m_writer.py`.
    pub const fn default_350m() -> Self {
        Self {
            n_layers: 24,
            d_model: 1024,
            n_q: 16,
            n_kv: 4,
            d_ff: 3584,
            v_fixed: 8192,
            max_seq: 2048,
        }
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_q
    }

    #[inline]
    pub const fn kv_dim(&self) -> usize {
        self.n_kv * self.head_dim()
    }
}

/// Per-layer KV cache with O(1) `rewind(pos)` for append-only prefix reuse.
#[derive(Debug, Clone)]
pub struct KVCache {
    pub n_layers: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub max_seq: usize,
    len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KVCache {
    pub fn new(n_layers: usize, n_kv: usize, head_dim: usize, max_seq: usize) -> Self {
        let cap = max_seq * n_kv * head_dim;
        Self {
            n_layers,
            n_kv,
            head_dim,
            max_seq,
            len: 0,
            k: (0..n_layers).map(|_| vec![0.0; cap]).collect(),
            v: (0..n_layers).map(|_| vec![0.0; cap]).collect(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Rewind the cache to `pos` tokens, preserving the exact prefix `[0..pos)`.
    /// Matches `RebarWriter.append_preserves_prefix` in `proofs/RebarWriter.lean`.
    #[inline]
    pub fn rewind(&mut self, pos: usize) {
        if pos < self.len {
            self.len = pos;
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Write K and V for `layer` at the current position `self.len`.
    pub fn write_layer(&mut self, layer: usize, k_vec: &[f32], v_vec: &[f32]) {
        let kv_dim = self.n_kv * self.head_dim;
        assert!(self.len < self.max_seq, "KVCache overflow");
        assert_eq!(k_vec.len(), kv_dim);
        assert_eq!(v_vec.len(), kv_dim);
        let off = self.len * kv_dim;
        self.k[layer][off..off + kv_dim].copy_from_slice(k_vec);
        self.v[layer][off..off + kv_dim].copy_from_slice(v_vec);
    }

    #[inline]
    pub fn advance(&mut self) {
        assert!(self.len < self.max_seq, "KVCache overflow");
        self.len += 1;
    }

    #[inline]
    pub fn layer_k(&self, layer: usize) -> &[f32] {
        let kv_dim = self.n_kv * self.head_dim;
        &self.k[layer][..self.len * kv_dim]
    }

    #[inline]
    pub fn layer_v(&self, layer: usize) -> &[f32] {
        let kv_dim = self.n_kv * self.head_dim;
        &self.v[layer][..self.len * kv_dim]
    }
}

#[inline]
fn rms_norm(x: &[f32], w: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / n as f32 + 1e-6).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

#[inline]
fn matvec_row_major(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Single GQA-4 transformer block.
#[derive(Debug, Clone)]
pub struct WriterBlock {
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub w_gate: Vec<f32>,
    pub w_up: Vec<f32>,
    pub w_down: Vec<f32>,
}

impl WriterBlock {
    pub fn zeros(cfg: &WriterConfig) -> Self {
        let d = cfg.d_model;
        let kv = cfg.kv_dim();
        let ff = cfg.d_ff;
        Self {
            norm1: vec![1.0; d],
            norm2: vec![1.0; d],
            wq: vec![0.0; d * d],
            wk: vec![0.0; kv * d],
            wv: vec![0.0; kv * d],
            wo: vec![0.0; d * d],
            w_gate: vec![0.0; ff * d],
            w_up: vec![0.0; ff * d],
            w_down: vec![0.0; d * ff],
        }
    }
}

/// A single decoded token emitted during autoregressive decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamToken {
    /// Decoded token ID: `[0, v_fixed)` for fixed vocabulary or
    /// `[v_fixed, v_total)` for graph-pointer tokens.
    pub token_id: usize,
    /// `true` when `token_id >= v_fixed` (graph-pointer token).
    pub is_graph_pointer: bool,
}

/// Pure-Rust GQA-4 KV-cache decoder.
#[derive(Debug, Clone)]
pub struct WriterDecoder {
    pub cfg: WriterConfig,
    pub blocks: Vec<WriterBlock>,
    pub norm_f: Vec<f32>,
}

impl WriterDecoder {
    pub fn new(cfg: WriterConfig) -> Self {
        let blocks = (0..cfg.n_layers).map(|_| WriterBlock::zeros(&cfg)).collect();
        Self {
            cfg,
            blocks,
            norm_f: vec![1.0; cfg.d_model],
        }
    }

    /// Run one autoregressive step for embedding `emb` (len `d_model`) using `cache`.
    /// Appends the new KV state at `cache.len()` and advances `cache` by 1.
    /// Returns the final normalized hidden state `h` (len `d_model`).
    pub fn step(&self, emb: &[f32], cache: &mut KVCache) -> Vec<f32> {
        let d = self.cfg.d_model;
        let n_q = self.cfg.n_q;
        let n_kv = self.cfg.n_kv;
        let hd = self.cfg.head_dim();
        let kv_dim = self.cfg.kv_dim();
        let ff = self.cfg.d_ff;
        let q_per_kv = n_q / n_kv;
        let scale = 1.0 / (hd as f32).sqrt();

        assert_eq!(emb.len(), d);
        let mut x = emb.to_vec();
        let mut h = vec![0.0f32; d];
        let mut q = vec![0.0f32; d];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; d];
        let mut proj = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut mlp_out = vec![0.0f32; d];

        let pos = cache.len();

        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            rms_norm(&x, &blk.norm1, &mut h);
            matvec_row_major(&blk.wq, d, d, &h, &mut q);
            matvec_row_major(&blk.wk, kv_dim, d, &h, &mut k);
            matvec_row_major(&blk.wv, kv_dim, d, &h, &mut v);

            cache.write_layer(layer_idx, &k, &v);

            let k_hist = cache.layer_k(layer_idx);
            let v_hist = cache.layer_v(layer_idx);
            let seq_len = pos + 1;

            attn_out.fill(0.0);
            for qh in 0..n_q {
                let kvh = qh / q_per_kv;
                let q_slice = &q[qh * hd..(qh + 1) * hd];
                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let k_off = t * kv_dim + kvh * hd;
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        dot += q_slice[i] * if t == pos { k[kvh * hd + i] } else { k_hist[k_off + i] };
                    }
                    let s = dot * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp;
                let out_slice = &mut attn_out[qh * hd..(qh + 1) * hd];
                for t in 0..seq_len {
                    let w = scores[t] * inv_sum;
                    let v_off = t * kv_dim + kvh * hd;
                    for i in 0..hd {
                        let vv = if t == pos { v[kvh * hd + i] } else { v_hist[v_off + i] };
                        out_slice[i] += w * vv;
                    }
                }
            }

            matvec_row_major(&blk.wo, d, d, &attn_out, &mut proj);
            for i in 0..d {
                x[i] += proj[i];
            }

            rms_norm(&x, &blk.norm2, &mut h);
            matvec_row_major(&blk.w_gate, ff, d, &h, &mut gate);
            matvec_row_major(&blk.w_up, ff, d, &h, &mut up);
            for i in 0..ff {
                gate[i] = silu(gate[i]) * up[i];
            }
            matvec_row_major(&blk.w_down, d, ff, &gate, &mut mlp_out);
            for i in 0..d {
                x[i] += mlp_out[i];
            }
        }

        cache.advance();
        rms_norm(&x, &self.norm_f, &mut h);
        h
    }

    /// Autoregressive greedy streaming decode.
    ///
    /// Starting from `start_token`, runs one transformer step at a time using
    /// `emb_table` (`[v_total, d_model]`, row-major) and `lm_head`
    /// (`[v_total, d_model]`, row-major), emitting each decoded [`StreamToken`]
    /// immediately to `on_token` as soon as its step finishes.
    ///
    /// Decoding stops immediately when:
    /// - `eos_token` is decoded (not emitted),
    /// - `on_token` returns `false`,
    /// - `max_new_tokens` tokens have been generated, or
    /// - `cache` reaches `cache.max_seq`.
    pub fn decode_stream<F>(
        &self,
        cache: &mut KVCache,
        emb_table: &[f32],
        lm_head: &[f32],
        start_token: usize,
        eos_token: usize,
        max_new_tokens: usize,
        mut on_token: F,
    ) where
        F: FnMut(StreamToken) -> bool,
    {
        let d = self.cfg.d_model;
        assert!(d > 0, "d_model must be > 0");
        assert_eq!(emb_table.len() % d, 0, "emb_table length must be a multiple of d_model");
        assert_eq!(lm_head.len(), emb_table.len(), "lm_head and emb_table must have the same shape");
        let v_total = emb_table.len() / d;
        assert!(v_total > 0, "vocabulary must be non-empty");
        assert!(start_token < v_total, "start_token out of range");

        let mut logits = vec![0.0f32; v_total];
        let mut cur_token = start_token;

        for _ in 0..max_new_tokens {
            if cache.len() >= cache.max_seq {
                break;
            }
            let emb = &emb_table[cur_token * d..(cur_token + 1) * d];
            let h = self.step(emb, cache);
            matvec_row_major(lm_head, v_total, d, &h, &mut logits);

            let mut best_id = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i;
                }
            }

            if best_id == eos_token {
                break;
            }

            let tok = StreamToken {
                token_id: best_id,
                is_graph_pointer: best_id >= self.cfg.v_fixed,
            };
            if !on_token(tok) {
                break;
            }
            cur_token = best_id;
        }
    }

    /// Autoregressive greedy batch decode returning all generated tokens up to
    /// `max_new_tokens` or `eos_token` (exclusive).
    pub fn decode_batch(
        &self,
        cache: &mut KVCache,
        emb_table: &[f32],
        lm_head: &[f32],
        start_token: usize,
        eos_token: usize,
        max_new_tokens: usize,
    ) -> Vec<StreamToken> {
        let mut out = Vec::new();
        self.decode_stream(
            cache,
            emb_table,
            lm_head,
            start_token,
            eos_token,
            max_new_tokens,
            |tok| {
                out.push(tok);
                true
            },
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewind_restores_exact_prefix_cache_and_step_output() {
        let cfg = WriterConfig {
            n_layers: 2,
            d_model: 16,
            n_q: 4,
            n_kv: 2,
            d_ff: 32,
            v_fixed: 64,
            max_seq: 16,
        };
        let mut dec = WriterDecoder::new(cfg);
        // Populate deterministic non-zero weights so attention + MLP are exercised.
        for (li, blk) in dec.blocks.iter_mut().enumerate() {
            for (i, w) in blk.wq.iter_mut().enumerate() {
                *w = ((i + li * 7) % 11) as f32 * 0.05 - 0.25;
            }
            for (i, w) in blk.wk.iter_mut().enumerate() {
                *w = ((i + li * 5) % 9) as f32 * 0.05 - 0.2;
            }
            for (i, w) in blk.wv.iter_mut().enumerate() {
                *w = ((i + li * 3) % 7) as f32 * 0.05 - 0.15;
            }
            for (i, w) in blk.wo.iter_mut().enumerate() {
                *w = ((i + li * 13) % 10) as f32 * 0.04 - 0.18;
            }
            for (i, w) in blk.w_gate.iter_mut().enumerate() {
                *w = ((i + li) % 13) as f32 * 0.03 - 0.18;
            }
            for (i, w) in blk.w_up.iter_mut().enumerate() {
                *w = ((i + li * 2) % 11) as f32 * 0.03 - 0.15;
            }
            for (i, w) in blk.w_down.iter_mut().enumerate() {
                *w = ((i + li * 4) % 9) as f32 * 0.03 - 0.12;
            }
        }

        let mut cache = KVCache::new(cfg.n_layers, cfg.n_kv, cfg.head_dim(), cfg.max_seq);
        let mk_emb = |seed: usize| -> Vec<f32> {
            (0..cfg.d_model).map(|i| ((i + seed * 3) % 7) as f32 * 0.1 - 0.3).collect()
        };

        // 1. Run 3 prefix steps (pos 0, 1, 2).
        for p in 0..3 {
            let _ = dec.step(&mk_emb(p), &mut cache);
        }
        assert_eq!(cache.len(), 3);

        // 2. Run step at pos=3 and record its exact output, plus one more speculative step.
        let emb3 = mk_emb(3);
        let out_before = dec.step(&emb3, &mut cache);
        let _ = dec.step(&mk_emb(4), &mut cache);
        assert_eq!(cache.len(), 5);

        // 3. Rewind to pos=3 and re-run step at pos=3.
        cache.rewind(3);
        assert_eq!(cache.len(), 3);
        let out_after = dec.step(&emb3, &mut cache);
        assert_eq!(cache.len(), 4);
        assert_eq!(out_before, out_after);
    }

    fn make_test_decoder_and_tables(
        v_fixed: usize,
        v_total: usize,
    ) -> (WriterConfig, WriterDecoder, Vec<f32>, Vec<f32>) {
        let cfg = WriterConfig {
            n_layers: 2,
            d_model: 16,
            n_q: 4,
            n_kv: 2,
            d_ff: 32,
            v_fixed,
            max_seq: 16,
        };
        let mut dec = WriterDecoder::new(cfg);
        for (li, blk) in dec.blocks.iter_mut().enumerate() {
            for (i, w) in blk.wq.iter_mut().enumerate() {
                *w = ((i + li * 7) % 11) as f32 * 0.05 - 0.25;
            }
            for (i, w) in blk.wk.iter_mut().enumerate() {
                *w = ((i + li * 5) % 9) as f32 * 0.05 - 0.2;
            }
            for (i, w) in blk.wv.iter_mut().enumerate() {
                *w = ((i + li * 3) % 7) as f32 * 0.05 - 0.15;
            }
            for (i, w) in blk.wo.iter_mut().enumerate() {
                *w = ((i + li * 13) % 10) as f32 * 0.04 - 0.18;
            }
            for (i, w) in blk.w_gate.iter_mut().enumerate() {
                *w = ((i + li) % 13) as f32 * 0.03 - 0.18;
            }
            for (i, w) in blk.w_up.iter_mut().enumerate() {
                *w = ((i + li * 2) % 11) as f32 * 0.03 - 0.15;
            }
            for (i, w) in blk.w_down.iter_mut().enumerate() {
                *w = ((i + li * 4) % 9) as f32 * 0.03 - 0.12;
            }
        }
        let d = cfg.d_model;
        let emb_table: Vec<f32> = (0..v_total * d)
            .map(|i| ((i * 7 + 3) % 13) as f32 * 0.08 - 0.48)
            .collect();
        let lm_head: Vec<f32> = (0..v_total * d)
            .map(|i| ((i * 11 + 5) % 17) as f32 * 0.06 - 0.45)
            .collect();
        (cfg, dec, emb_table, lm_head)
    }

    #[test]
    fn decode_stream_matches_batch_token_for_token() {
        let (cfg, dec, emb_table, lm_head) = make_test_decoder_and_tables(8, 12);
        let mut cache_batch = KVCache::new(cfg.n_layers, cfg.n_kv, cfg.head_dim(), cfg.max_seq);
        let mut cache_stream = KVCache::new(cfg.n_layers, cfg.n_kv, cfg.head_dim(), cfg.max_seq);

        let batch = dec.decode_batch(&mut cache_batch, &emb_table, &lm_head, 0, usize::MAX, 6);
        let mut streamed = Vec::new();
        dec.decode_stream(
            &mut cache_stream,
            &emb_table,
            &lm_head,
            0,
            usize::MAX,
            6,
            |tok| {
                assert_eq!(tok.is_graph_pointer, tok.token_id >= cfg.v_fixed);
                streamed.push(tok);
                true
            },
        );

        assert_eq!(streamed.len(), 6);
        assert_eq!(streamed, batch);
        assert_eq!(cache_stream.len(), 6);
        assert_eq!(cache_batch.len(), 6);
    }

    #[test]
    fn decode_stream_stops_immediately_on_early_callback_false() {
        let (cfg, dec, emb_table, lm_head) = make_test_decoder_and_tables(8, 12);
        let mut cache_batch = KVCache::new(cfg.n_layers, cfg.n_kv, cfg.head_dim(), cfg.max_seq);
        let mut cache_stream = KVCache::new(cfg.n_layers, cfg.n_kv, cfg.head_dim(), cfg.max_seq);

        let full = dec.decode_batch(&mut cache_batch, &emb_table, &lm_head, 0, usize::MAX, 6);
        let mut streamed = Vec::new();
        dec.decode_stream(
            &mut cache_stream,
            &emb_table,
            &lm_head,
            0,
            usize::MAX,
            6,
            |tok| {
                streamed.push(tok);
                streamed.len() < 2
            },
        );

        assert_eq!(streamed.len(), 2);
        assert_eq!(streamed, full[..2]);
        // Only 2 autoregressive steps were executed — did not wait for full sequence.
        assert_eq!(cache_stream.len(), 2);
    }

    #[test]
    fn decode_stream_stops_immediately_on_eos() {
        let (cfg, dec, emb_table, lm_head) = make_test_decoder_and_tables(8, 12);
        let mut cache_probe = KVCache::new(cfg.n_layers, cfg.n_kv, cfg.head_dim(), cfg.max_seq);
        let full = dec.decode_batch(&mut cache_probe, &emb_table, &lm_head, 0, usize::MAX, 6);
        // Use the 3rd generated token (index 2) as EOS if distinct from indices 0..2;
        // otherwise pick the first index where full[i].token_id first appears.
        let eos_idx = (1..full.len())
            .find(|&i| !full[..i].iter().any(|t| t.token_id == full[i].token_id))
            .unwrap_or(0);
        let eos_token = full[eos_idx].token_id;

        let mut cache_stream = KVCache::new(cfg.n_layers, cfg.n_kv, cfg.head_dim(), cfg.max_seq);
        let mut streamed = Vec::new();
        dec.decode_stream(
            &mut cache_stream,
            &emb_table,
            &lm_head,
            0,
            eos_token,
            6,
            |tok| {
                streamed.push(tok);
                true
            },
        );

        assert_eq!(streamed.len(), eos_idx);
        assert_eq!(streamed, full[..eos_idx]);
        assert!(!streamed.iter().any(|t| t.token_id == eos_token));
        // Exactly eos_idx + 1 steps ran (including the step that produced EOS).
        assert_eq!(cache_stream.len(), eos_idx + 1);
    }
}
