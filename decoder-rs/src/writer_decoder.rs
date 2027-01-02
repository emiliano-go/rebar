//! Pure-Rust 350M GQA-4 KV-cache decoder (`WriterDecoder`, `CqWriterDecoder`, `KVCache`).
//!
//! Matches the append-only prefix invariant in `proofs/RebarWriter.lean`:
//! `KVCache::rewind(pos)` truncates the cache back to `pos`, preserving the
//! exact prefix KV states so speculative or reverted suffixes can be discarded
//! without recomputing earlier tokens.

use std::collections::HashMap;
use std::path::Path;

use crate::cq::{f16_to_f32, CqMatrix};
use crate::rbcq::{load_rbcq_v1, RbcqTensor, RbcqV1Bundle};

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

/// Single GQA-4 transformer block backed by Cactus CQ quantized matrices.
#[derive(Debug, Clone)]
pub struct CqWriterBlock {
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub wq: CqMatrix,
    pub wk: CqMatrix,
    pub wv: CqMatrix,
    pub wo: CqMatrix,
    pub w_gate: CqMatrix,
    pub w_up: CqMatrix,
    pub w_down: CqMatrix,
}

/// Reusable scratch buffers for [`CqWriterDecoder`] to avoid per-token heap allocations.
#[derive(Debug, Clone)]
pub struct CqWriterScratch {
    pub emb: Vec<f32>,
    pub x: Vec<f32>,
    pub h: Vec<f32>,
    pub x_rot: Vec<f32>,
    pub gate_rot: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub scores: Vec<f32>,
}

impl CqWriterScratch {
    pub fn new(cfg: &WriterConfig) -> Self {
        let d = cfg.d_model;
        let kv_dim = cfg.kv_dim();
        let ff = cfg.d_ff;
        Self {
            emb: vec![0.0f32; d],
            x: vec![0.0f32; d],
            h: vec![0.0f32; d],
            x_rot: Vec::with_capacity(d.next_multiple_of(crate::cq::CQ_GROUP_SIZE)),
            gate_rot: Vec::with_capacity(ff.next_multiple_of(crate::cq::CQ_GROUP_SIZE)),
            q: vec![0.0f32; d],
            k: vec![0.0f32; kv_dim],
            v: vec![0.0f32; kv_dim],
            attn_out: vec![0.0f32; d],
            proj: vec![0.0f32; d],
            gate: vec![0.0f32; ff],
            up: vec![0.0f32; ff],
            mlp_out: vec![0.0f32; d],
            scores: Vec::with_capacity(cfg.max_seq),
        }
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f32);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

impl SyncMutPtr {
    #[inline]
    unsafe fn slice_mut<'a>(self, offset: usize, len: usize) -> &'a mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(offset), len)
    }
}

/// Fused Q/K/V projection over a shared prerotated input `x_rot` in a single thread-pool barrier.
fn matvec_qkv_fused(
    wq: &CqMatrix,
    wk: &CqMatrix,
    wv: &CqMatrix,
    x_rot: &[f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
) {
    let rq = wq.rows;
    let rk = wk.rows;
    let rv = wv.rows;
    let total_rows = rq + rk + rv;
    if total_rows < 128 || crate::cq_encoder::ThreadPool::in_worker() {
        wq.matvec_prerotated_range(x_rot, q, 0);
        wk.matvec_prerotated_range(x_rot, k, 0);
        wv.matvec_prerotated_range(x_rot, v, 0);
        return;
    }
    let pool = crate::cq_encoder::global_pool();
    let n_threads = pool.num_threads().max(1);
    let chunk = ((total_rows + n_threads - 1) / n_threads).max(32);
    let n_chunks = (total_rows + chunk - 1) / chunk;
    if n_chunks <= 1 {
        wq.matvec_prerotated_range(x_rot, q, 0);
        wk.matvec_prerotated_range(x_rot, k, 0);
        wv.matvec_prerotated_range(x_rot, v, 0);
        return;
    }
    let q_ptr = SyncMutPtr(q.as_mut_ptr());
    let k_ptr = SyncMutPtr(k.as_mut_ptr());
    let v_ptr = SyncMutPtr(v.as_mut_ptr());
    let qk_end = rq + rk;
    pool.parallel_for(n_chunks, move |ci| {
        let start = ci * chunk;
        let end = (start + chunk).min(total_rows);
        if start < rq {
            let s = start;
            let e = end.min(rq);
            // SAFETY: disjoint row slices across chunks.
            let out = unsafe { q_ptr.slice_mut(s, e - s) };
            wq.matvec_prerotated_range(x_rot, out, s);
        }
        if end > rq && start < qk_end {
            let s = start.saturating_sub(rq);
            let e = end.min(qk_end) - rq;
            let out = unsafe { k_ptr.slice_mut(s, e - s) };
            wk.matvec_prerotated_range(x_rot, out, s);
        }
        if end > qk_end {
            let s = start.saturating_sub(qk_end);
            let e = end - qk_end;
            let out = unsafe { v_ptr.slice_mut(s, e - s) };
            wv.matvec_prerotated_range(x_rot, out, s);
        }
    });
}

/// Fused SwiGLU `gate = silu(w_gate @ x) * (w_up @ x)` in a single thread-pool barrier.
fn matvec_swiglu_fused(
    w_gate: &CqMatrix,
    w_up: &CqMatrix,
    x_rot: &[f32],
    gate: &mut [f32],
    up: &mut [f32],
) {
    let ff = w_gate.rows;
    if ff < 128 || crate::cq_encoder::ThreadPool::in_worker() {
        w_gate.matvec_prerotated_range(x_rot, gate, 0);
        w_up.matvec_prerotated_range(x_rot, up, 0);
        for i in 0..ff {
            gate[i] = silu(gate[i]) * up[i];
        }
        return;
    }
    let pool = crate::cq_encoder::global_pool();
    let n_threads = pool.num_threads().max(1);
    let chunk = ((ff + n_threads - 1) / n_threads).max(32);
    let n_chunks = (ff + chunk - 1) / chunk;
    if n_chunks <= 1 {
        w_gate.matvec_prerotated_range(x_rot, gate, 0);
        w_up.matvec_prerotated_range(x_rot, up, 0);
        for i in 0..ff {
            gate[i] = silu(gate[i]) * up[i];
        }
        return;
    }
    let gate_ptr = SyncMutPtr(gate.as_mut_ptr());
    let up_ptr = SyncMutPtr(up.as_mut_ptr());
    pool.parallel_for(n_chunks, move |ci| {
        let start = ci * chunk;
        let count = chunk.min(ff - start);
        // SAFETY: disjoint row slices across chunks.
        let g_out = unsafe { gate_ptr.slice_mut(start, count) };
        let u_out = unsafe { up_ptr.slice_mut(start, count) };
        w_gate.matvec_prerotated_range(x_rot, g_out, start);
        w_up.matvec_prerotated_range(x_rot, u_out, start);
        for i in 0..count {
            g_out[i] = silu(g_out[i]) * u_out[i];
        }
    });
}

/// Pure-Rust CQ-quantized GQA-4 KV-cache decoder loaded from an `rbcq-v1` bundle.
#[derive(Debug, Clone)]
pub struct CqWriterDecoder {
    pub cfg: WriterConfig,
    pub tok_emb: CqMatrix,
    pub blocks: Vec<CqWriterBlock>,
    pub norm_f: Vec<f32>,
    pub ptr_proj: Option<CqMatrix>,
}

fn take_cq(tensors: &mut HashMap<String, RbcqTensor>, name: &str) -> Result<CqMatrix, String> {
    match tensors.remove(name) {
        Some(RbcqTensor::Cq(m)) => Ok(m),
        Some(_) => Err(format!("expected CQ tensor for {name:?}, got F16")),
        None => Err(format!("missing required CQ tensor {name:?}")),
    }
}

fn take_f16_as_f32(
    tensors: &mut HashMap<String, RbcqTensor>,
    name: &str,
) -> Result<Vec<f32>, String> {
    match tensors.remove(name) {
        Some(RbcqTensor::F16 { data, .. }) => Ok(data.into_iter().map(f16_to_f32).collect()),
        Some(_) => Err(format!("expected F16 tensor for {name:?}, got CQ")),
        None => Err(format!("missing required F16 tensor {name:?}")),
    }
}

impl CqWriterDecoder {
    /// Load a quantized writer decoder directly from an `rbcq-v1` binary + manifest pair.
    pub fn from_rbcq_v1<P1: AsRef<Path>, P2: AsRef<Path>>(
        bin_path: P1,
        manifest_path: P2,
    ) -> Result<Self, String> {
        let bundle = load_rbcq_v1(bin_path, manifest_path)?;
        Self::from_bundle(bundle)
    }

    /// Construct a `CqWriterDecoder` from an already-loaded [`RbcqV1Bundle`].
    pub fn from_bundle(mut bundle: RbcqV1Bundle) -> Result<Self, String> {
        let tok_emb = take_cq(&mut bundle.tensors, "writer.tok_emb.weight")?;
        let norm_f = take_f16_as_f32(&mut bundle.tensors, "writer.norm_f.weight")?;
        let ptr_proj = if bundle.tensors.contains_key("writer.ptr_proj.weight") {
            Some(take_cq(&mut bundle.tensors, "writer.ptr_proj.weight")?)
        } else {
            None
        };

        let mut blocks = Vec::new();
        let mut layer = 0usize;
        loop {
            let norm1_name = format!("writer.blocks.{layer}.norm1.weight");
            if !bundle.tensors.contains_key(&norm1_name) {
                break;
            }
            let norm1 = take_f16_as_f32(&mut bundle.tensors, &norm1_name)?;
            let norm2 = take_f16_as_f32(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.norm2.weight"),
            )?;
            let wq = take_cq(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.q_proj.weight"),
            )?;
            let wk = take_cq(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.k_proj.weight"),
            )?;
            let wv = take_cq(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.v_proj.weight"),
            )?;
            let wo = take_cq(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.o_proj.weight"),
            )?;
            let w_gate = take_cq(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.w_gate.weight"),
            )?;
            let w_up = take_cq(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.w_up.weight"),
            )?;
            let w_down = take_cq(
                &mut bundle.tensors,
                &format!("writer.blocks.{layer}.w_down.weight"),
            )?;
            blocks.push(CqWriterBlock {
                norm1,
                norm2,
                wq,
                wk,
                wv,
                wo,
                w_gate,
                w_up,
                w_down,
            });
            layer += 1;
        }

        if blocks.is_empty() {
            return Err("rbcq-v1 bundle contains no writer.blocks.* layers".into());
        }

        let d_model = tok_emb.cols;
        let v_fixed = tok_emb.rows;
        let d_ff = blocks[0].w_gate.rows;
        let kv_dim = blocks[0].wk.rows;
        let head_dim = if d_model % 64 == 0 && kv_dim % 64 == 0 {
            64
        } else {
            kv_dim.min(d_model)
        };
        let n_q = d_model / head_dim;
        let n_kv = kv_dim / head_dim;

        let cfg = WriterConfig {
            n_layers: blocks.len(),
            d_model,
            n_q,
            n_kv,
            d_ff,
            v_fixed,
            max_seq: 2048,
        };

        Ok(Self {
            cfg,
            tok_emb,
            blocks,
            norm_f,
            ptr_proj,
        })
    }

    /// Allocate reusable scratch buffers sized for this decoder.
    pub fn new_scratch(&self) -> CqWriterScratch {
        CqWriterScratch::new(&self.cfg)
    }

    /// Run one autoregressive transformer step for `emb` (len `d_model`) using
    /// pre-allocated `scratch` buffers (zero per-step heap allocations).
    /// The final normalized hidden state is written into `scratch.h`.
    pub fn step_with_scratch(
        &self,
        emb: &[f32],
        cache: &mut KVCache,
        scratch: &mut CqWriterScratch,
    ) {
        let d = self.cfg.d_model;
        let n_q = self.cfg.n_q;
        let n_kv = self.cfg.n_kv;
        let hd = self.cfg.head_dim();
        let kv_dim = self.cfg.kv_dim();
        let q_per_kv = n_q / n_kv;
        let scale = 1.0 / (hd as f32).sqrt();

        assert_eq!(emb.len(), d);
        scratch.x.copy_from_slice(emb);

        let pos = cache.len();
        let seq_len = pos + 1;
        scratch.scores.resize(seq_len, 0.0);

        for (layer_idx, blk) in self.blocks.iter().enumerate() {
            rms_norm(&scratch.x, &blk.norm1, &mut scratch.h);
            blk.wq.rotate_input(&scratch.h, &mut scratch.x_rot);
            matvec_qkv_fused(
                &blk.wq,
                &blk.wk,
                &blk.wv,
                &scratch.x_rot,
                &mut scratch.q,
                &mut scratch.k,
                &mut scratch.v,
            );

            cache.write_layer(layer_idx, &scratch.k, &scratch.v);

            let k_hist = cache.layer_k(layer_idx);
            let v_hist = cache.layer_v(layer_idx);

            scratch.attn_out.fill(0.0);
            for qh in 0..n_q {
                let kvh = qh / q_per_kv;
                let q_slice = &scratch.q[qh * hd..(qh + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let k_off = t * kv_dim + kvh * hd;
                    let mut dot = 0.0f32;
                    for i in 0..hd {
                        let kk = if t == pos {
                            scratch.k[kvh * hd + i]
                        } else {
                            k_hist[k_off + i]
                        };
                        dot += q_slice[i] * kk;
                    }
                    let s = dot * scale;
                    scratch.scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for s in &mut scratch.scores[..seq_len] {
                    *s = (*s - max_s).exp();
                    sum_exp += *s;
                }
                let inv_sum = 1.0 / sum_exp;
                let out_slice = &mut scratch.attn_out[qh * hd..(qh + 1) * hd];
                for t in 0..seq_len {
                    let w = scratch.scores[t] * inv_sum;
                    let v_off = t * kv_dim + kvh * hd;
                    for i in 0..hd {
                        let vv = if t == pos {
                            scratch.v[kvh * hd + i]
                        } else {
                            v_hist[v_off + i]
                        };
                        out_slice[i] += w * vv;
                    }
                }
            }

            blk.wo.rotate_input(&scratch.attn_out, &mut scratch.x_rot);
            blk.wo.matvec_prerotated(&scratch.x_rot, &mut scratch.proj);
            for i in 0..d {
                scratch.x[i] += scratch.proj[i];
            }

            rms_norm(&scratch.x, &blk.norm2, &mut scratch.h);
            blk.w_gate.rotate_input(&scratch.h, &mut scratch.x_rot);
            matvec_swiglu_fused(
                &blk.w_gate,
                &blk.w_up,
                &scratch.x_rot,
                &mut scratch.gate,
                &mut scratch.up,
            );
            blk.w_down.rotate_input(&scratch.gate, &mut scratch.gate_rot);
            blk.w_down
                .matvec_prerotated(&scratch.gate_rot, &mut scratch.mlp_out);
            for i in 0..d {
                scratch.x[i] += scratch.mlp_out[i];
            }
        }

        cache.advance();
        rms_norm(&scratch.x, &self.norm_f, &mut scratch.h);
    }

    /// Run one autoregressive transformer step for `emb` (len `d_model`) using
    /// the multi-threaded AVX2 `CqMatrix::matvec_prerotated` kernel.
    pub fn step(&self, emb: &[f32], cache: &mut KVCache) -> Vec<f32> {
        let mut scratch = self.new_scratch();
        self.step_with_scratch(emb, cache, &mut scratch);
        scratch.h
    }

    /// Run one end-to-end autoregressive decode step with reusable `scratch` buffers
    /// (zero per-step heap allocations).
    pub fn decode_step_with_scratch(
        &self,
        token_id: usize,
        cache: &mut KVCache,
        scratch: &mut CqWriterScratch,
        logits_out: &mut [f32],
    ) -> usize {
        assert!(token_id < self.cfg.v_fixed, "token_id out of range");
        assert_eq!(logits_out.len(), self.cfg.v_fixed, "logits_out length mismatch");

        self.tok_emb.dequantize_row(token_id, &mut scratch.emb);
        // Copy emb into x inside step_with_scratch without borrowing scratch twice.
        let d = self.cfg.d_model;
        let mut emb_tmp = [0.0f32; 2048];
        if d <= emb_tmp.len() {
            emb_tmp[..d].copy_from_slice(&scratch.emb);
            self.step_with_scratch(&emb_tmp[..d], cache, scratch);
        } else {
            let emb_vec = scratch.emb.clone();
            self.step_with_scratch(&emb_vec, cache, scratch);
        }

        self.tok_emb.rotate_input(&scratch.h, &mut scratch.x_rot);
        self.tok_emb.matvec_prerotated(&scratch.x_rot, logits_out);

        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits_out.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i;
            }
        }
        best_id
    }

    /// Run one end-to-end autoregressive decode step over a grammar-masked shortlist
    /// of allowed token IDs, skipping all masked-out LM-head rows.
    pub fn decode_step_shortlist(
        &self,
        token_id: usize,
        allowed_ids: &[usize],
        cache: &mut KVCache,
        scratch: &mut CqWriterScratch,
    ) -> usize {
        assert!(token_id < self.cfg.v_fixed, "token_id out of range");
        assert!(!allowed_ids.is_empty(), "allowed_ids cannot be empty");

        self.tok_emb.dequantize_row(token_id, &mut scratch.emb);
        let d = self.cfg.d_model;
        let mut emb_tmp = [0.0f32; 2048];
        if d <= emb_tmp.len() {
            emb_tmp[..d].copy_from_slice(&scratch.emb);
            self.step_with_scratch(&emb_tmp[..d], cache, scratch);
        } else {
            let emb_vec = scratch.emb.clone();
            self.step_with_scratch(&emb_vec, cache, scratch);
        }

        self.tok_emb.rotate_input(&scratch.h, &mut scratch.x_rot);
        let mut best_id = allowed_ids[0];
        let mut best_val = f32::NEG_INFINITY;
        let mut one = [0.0f32; 1];
        for &row_id in allowed_ids {
            if row_id >= self.cfg.v_fixed {
                continue;
            }
            self.tok_emb.matvec_prerotated_range(&scratch.x_rot, &mut one, row_id);
            if one[0] > best_val {
                best_val = one[0];
                best_id = row_id;
            }
        }
        best_id
    }

    /// Run one end-to-end autoregressive decode step (embedding lookup ->
    /// transformer blocks -> tied `tok_emb` LM head projection -> greedy argmax).
    pub fn decode_step(
        &self,
        token_id: usize,
        cache: &mut KVCache,
        logits_out: &mut [f32],
    ) -> usize {
        let mut scratch = self.new_scratch();
        self.decode_step_with_scratch(token_id, cache, &mut scratch, logits_out)
    }

    /// Autoregressive greedy streaming decode over the tied `tok_emb` vocabulary.
    pub fn decode_stream<F>(
        &self,
        cache: &mut KVCache,
        start_token: usize,
        eos_token: usize,
        max_new_tokens: usize,
        mut on_token: F,
    ) where
        F: FnMut(StreamToken) -> bool,
    {
        assert!(start_token < self.cfg.v_fixed, "start_token out of range");
        let mut logits = vec![0.0f32; self.cfg.v_fixed];
        let mut scratch = self.new_scratch();
        let mut cur_token = start_token;

        for _ in 0..max_new_tokens {
            if cache.len() >= cache.max_seq {
                break;
            }
            let next_id = self.decode_step_with_scratch(cur_token, cache, &mut scratch, &mut logits);
            if next_id == eos_token {
                break;
            }
            let tok = StreamToken {
                token_id: next_id,
                is_graph_pointer: next_id >= self.cfg.v_fixed,
            };
            if !on_token(tok) {
                break;
            }
            cur_token = next_id;
        }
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

    #[test]
    fn cq_writer_350m_end_to_end_decode_bench() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("models/writer_350m");
        let bin_path = root.join("writer_350m_cq3.rbcq");
        let man_path = root.join("writer_350m_cq3.manifest.json");
        if !bin_path.exists() || !man_path.exists() {
            return;
        }

        let t_load = std::time::Instant::now();
        let dec = CqWriterDecoder::from_rbcq_v1(&bin_path, &man_path)
            .expect("failed to load CqWriterDecoder from rbcq-v1");
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(dec.cfg.n_layers, 24);
        assert_eq!(dec.cfg.d_model, 1024);
        assert_eq!(dec.cfg.n_q, 16);
        assert_eq!(dec.cfg.n_kv, 4);
        assert_eq!(dec.cfg.d_ff, 3584);

        let mut cache = KVCache::new(
            dec.cfg.n_layers,
            dec.cfg.n_kv,
            dec.cfg.head_dim(),
            64,
        );

        // Warmup 1 step so thread pool + caches are warm, then rewind to 0.
        let mut warmup_logits = vec![0.0f32; dec.cfg.v_fixed];
        let _ = dec.decode_step(1, &mut cache, &mut warmup_logits);
        cache.rewind(0);

        let n_steps = 8usize;
        let mut tokens = Vec::with_capacity(n_steps);
        let t0 = std::time::Instant::now();
        dec.decode_stream(&mut cache, 1, usize::MAX, n_steps, |tok| {
            tokens.push(tok.token_id);
            true
        });
        let elapsed_s = t0.elapsed().as_secs_f64();
        let ms_per_tok = (elapsed_s * 1000.0) / (n_steps as f64);
        let tok_per_s = (n_steps as f64) / elapsed_s;

        println!(
            "[cq_writer_350m_cq3] load={load_ms:.1}ms | {n_steps} steps in {:.1}ms | {ms_per_tok:.2} ms/token | {tok_per_s:.2} tok/s | tokens={tokens:?}",
            elapsed_s * 1000.0
        );

        assert_eq!(tokens.len(), n_steps);
        assert_eq!(cache.len(), n_steps);

        // Grammar-masked shortlist (256 allowed tokens) benchmark.
        cache.rewind(0);
        let shortlist: Vec<usize> = (0..256).collect();
        let mut scratch = dec.new_scratch();
        let mut cur = 1usize;
        let t_sl = std::time::Instant::now();
        for _ in 0..n_steps {
            cur = dec.decode_step_shortlist(cur, &shortlist, &mut cache, &mut scratch);
        }
        let sl_s = t_sl.elapsed().as_secs_f64();
        println!(
            "[cq_writer_350m_cq3_shortlist_256] {n_steps} steps in {:.1}ms | {:.2} ms/token | {:.2} tok/s",
            sl_s * 1000.0,
            (sl_s * 1000.0) / (n_steps as f64),
            (n_steps as f64) / sl_s
        );
    }
}
