//! Pure-Rust bidirectional 4-head DiscriminativeCore runtime backed by Cactus CQ.
//!
//! Loads `RBCQ1` files exported by `training/export_cq_core.py` and executes
//! all 4 non-generative heads (rerank, extractive span pointer, tool embedding,
//! calibrated NLI verifier) with zero PyTorch dependency.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::cq::{CqBits, CqMatrix, CQ_GROUP_SIZE};

const RBCQ_MAGIC: &[u8; 8] = b"RBCQ1\0\0\0";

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

struct PoolInner {
    epoch: u64,
    active_workers: usize,
    completed: usize,
    // Type-erased `&(dyn Fn(usize) + Sync)` valid only while `parallel_for` blocks on `done_cv`.
    job: Option<*const (dyn Fn(usize) + Sync)>,
}

// SAFETY: `job` points to a `Sync` closure on the caller's stack and is only dereferenced
// while `parallel_for` is blocked waiting for all active workers to finish.
unsafe impl Send for PoolInner {}

struct PoolState {
    mutex: Mutex<PoolInner>,
    work_cv: Condvar,
    done_cv: Condvar,
}

pub(crate) struct ThreadPool {
    n_threads: usize,
    n_workers: usize,
    run_lock: Mutex<()>,
    state: Arc<PoolState>,
}

impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let n_threads = n_threads.max(1);
        let n_workers = n_threads - 1;
        let state = Arc::new(PoolState {
            mutex: Mutex::new(PoolInner {
                epoch: 0,
                active_workers: 0,
                completed: 0,
                job: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        for worker_id in 0..n_workers {
            let st = Arc::clone(&state);
            std::thread::Builder::new()
                .name(format!("rebar-cq-{worker_id}"))
                .spawn(move || {
                    let mut seen_epoch = 0u64;
                    loop {
                        let job_ptr = {
                            let mut inner = st.mutex.lock().unwrap();
                            while inner.epoch == seen_epoch {
                                inner = st.work_cv.wait(inner).unwrap();
                            }
                            seen_epoch = inner.epoch;
                            if worker_id < inner.active_workers {
                                inner.job
                            } else {
                                None
                            }
                        };
                        if let Some(ptr) = job_ptr {
                            // SAFETY: Caller blocks on `done_cv` until `completed == active_workers`.
                            let f: &(dyn Fn(usize) + Sync) = unsafe { &*ptr };
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                f(worker_id + 1);
                            }));
                            let mut inner = st.mutex.lock().unwrap();
                            inner.completed += 1;
                            if inner.completed == inner.active_workers {
                                st.done_cv.notify_one();
                            }
                        }
                    }
                })
                .expect("failed to spawn rebar-cq worker thread");
        }

        Self {
            n_threads,
            n_workers,
            run_lock: Mutex::new(()),
            state,
        }
    }

    #[inline]
    pub(crate) fn num_threads(&self) -> usize {
        self.n_threads
    }

    /// Execute `f(task_idx)` for `task_idx in 0..n_tasks` across the persistent pool.
    /// The calling thread executes task `0` while up to `n_workers` pool threads execute `1..n_tasks`.
    pub(crate) fn parallel_for<F>(&self, n_tasks: usize, f: F)
    where
        F: Fn(usize) + Sync,
    {
        if n_tasks == 0 {
            return;
        }
        if n_tasks == 1 || self.n_workers == 0 {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }

        let _run_guard = self.run_lock.lock().unwrap();
        let active_workers = (n_tasks - 1).min(self.n_workers);

        let f_ref: &(dyn Fn(usize) + Sync) = &f;
        // SAFETY: Lifetime is erased only for the duration of this function;
        // we wait on `done_cv` until all `active_workers` finish and clear `job` before returning.
        let f_ptr: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute(f_ref) };

        {
            let mut inner = self.state.mutex.lock().unwrap();
            inner.job = Some(f_ptr);
            inner.active_workers = active_workers;
            inner.completed = 0;
            inner.epoch = inner.epoch.wrapping_add(1);
            self.state.work_cv.notify_all();
        }

        // Caller thread executes task 0 (and any overflow tasks if n_tasks > n_threads).
        f(0);
        for extra in (active_workers + 1)..n_tasks {
            f(extra);
        }

        let mut inner = self.state.mutex.lock().unwrap();
        while inner.completed < active_workers {
            inner = self.state.done_cv.wait(inner).unwrap();
        }
        inner.job = None;
    }
}

pub(crate) fn global_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let default_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .min(8);
        let n_threads = std::env::var("RB_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(default_threads)
            .clamp(1, 16);
        ThreadPool::new(n_threads)
    })
}

/// Total tokens per internal batch group; bounds peak memory for huge batches.
fn batch_token_cap() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("RB_CQ_BATCH_TOKENS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8192)
            .max(1)
    })
}

#[derive(Debug, Clone)]
pub struct CqEncoderConfig {
    pub arch_modernbert: bool,
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub hidden_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub local_rope_theta: f32,
    pub local_window: usize,
    pub global_every: usize,
    pub nli_temperature: f32,
    pub abstain_temperature: f32,
    pub abstain_threshold: f32,
    pub tool_logit_scale: f32,
}

struct EncoderLayer {
    norm1: Vec<f32>,
    qkv: CqMatrix,
    out: CqMatrix,
    norm2: Vec<f32>,
    gate_up: CqMatrix,
    down: CqMatrix,
}

struct LinearF32 {
    rows: usize,
    cols: usize,
    w: Vec<f32>,
    b: Option<Vec<f32>>,
}

impl LinearF32 {
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        for r in 0..self.rows {
            let row = &self.w[r * self.cols..(r + 1) * self.cols];
            let mut acc = self.b.as_ref().map_or(0.0, |b| b[r]);
            for c in 0..self.cols {
                acc += row[c] * x[c];
            }
            out[r] = acc;
        }
    }
}

pub struct CqEncoder {
    pub cfg: CqEncoderConfig,
    embed: CqMatrix,
    embed_norm: Option<Vec<f32>>,
    layers: Vec<EncoderLayer>,
    norm: Vec<f32>,
    pool_gate: Vec<f32>,
    rerank_0: LinearF32,
    rerank_2: LinearF32,
    span_se: LinearF32,
    span_ans: LinearF32,
    tool_proj: LinearF32,
    nli_0: LinearF32,
    nli_2: LinearF32,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| format!("io: {e}"))?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| format!("io: {e}"))?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_tensor<R: Read>(r: &mut R) -> Result<(usize, usize, Vec<f32>), String> {
    let kind = read_u8(r)?;
    if kind != 0 {
        return Err(format!("expected F32 tensor (kind=0), got kind={kind}"));
    }
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let n = rows * cols;
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw).map_err(|e| format!("io f32: {e}"))?;
    let mut out = Vec::with_capacity(n);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok((rows, cols, out))
}

fn read_cq_tensor<R: Read>(r: &mut R) -> Result<CqMatrix, String> {
    let kind = read_u8(r)?;
    let bits = match kind {
        1 => CqBits::Two,
        2 => CqBits::Three,
        3 => CqBits::Four,
        _ => return Err(format!("expected CQ tensor (kind 1..=3), got kind={kind}")),
    };
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let groups_per_row = cols.div_ceil(CQ_GROUP_SIZE);
    let n_groups = rows * groups_per_row;

    let mut norm_bytes = vec![0u8; n_groups * 2];
    r.read_exact(&mut norm_bytes)
        .map_err(|e| format!("io cq norms: {e}"))?;
    let mut norms = Vec::with_capacity(n_groups);
    for c in norm_bytes.chunks_exact(2) {
        norms.push(u16::from_le_bytes([c[0], c[1]]));
    }

    let mut packed = vec![0u8; n_groups * bits.packed_group_bytes()];
    r.read_exact(&mut packed)
        .map_err(|e| format!("io cq packed: {e}"))?;

    Ok(CqMatrix {
        rows,
        cols,
        groups_per_row,
        bits,
        norms,
        packed,
    })
}

fn parse_json_num(json: &str, key: &str) -> Result<f64, String> {
    let needle = format!("\"{key}\":");
    let pos = json
        .find(&needle)
        .ok_or_else(|| format!("missing header key {key}"))?;
    let rest = json[pos + needle.len()..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == 'e' || c == 'E' || c == '+'))
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<f64>()
        .map_err(|e| format!("bad numeric header key {key}: {e}"))
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn gelu_exact(x: f32) -> f32 {
    // Fast accurate tanh-approximation matching PyTorch/ModernBERT GELU.
    let c = 0.7978845608f32; // sqrt(2 / pi)
    0.5 * x * (1.0 + (c * (x + 0.044715 * x * x * x)).tanh())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn rms_norm_row(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len();
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let scale = 1.0 / (sq / (d as f32) + 1e-6).sqrt();
    for i in 0..d {
        out[i] = x[i] * scale * w[i];
    }
}

fn layer_norm_no_bias_row(x: &[f32], w: &[f32], out: &mut [f32]) {
    let d = x.len() as f32;
    let mut mean = 0.0f32;
    for &v in x {
        mean += v;
    }
    mean /= d;
    let mut var = 0.0f32;
    for &v in x {
        let diff = v - mean;
        var += diff * diff;
    }
    let inv = 1.0 / (var / d + 1e-5).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i];
    }
}

#[inline]
fn apply_norm(x: &[f32], w: &[f32], out: &mut [f32], modernbert: bool) {
    if modernbert {
        layer_norm_no_bias_row(x, w, out);
    } else {
        rms_norm_row(x, w, out);
    }
}

fn apply_rope_inplace(vec: &mut [f32], pos: usize, head_dim: usize, theta: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for i in 0..half {
        let freq = p / theta.powf((2 * i) as f32 / (head_dim as f32));
        let (sin, cos) = freq.sin_cos();
        let a = vec[i];
        let b = vec[i + half];
        vec[i] = a * cos - b * sin;
        vec[i + half] = b * cos + a * sin;
    }
}

impl CqEncoder {
    /// Load a quantized 4-head encoder from an `RBCQ1` file.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let f = File::open(path.as_ref())
            .map_err(|e| format!("{}: {e}", path.as_ref().display()))?;
        let mut r = BufReader::new(f);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| format!("magic: {e}"))?;
        if &magic != RBCQ_MAGIC {
            return Err("not an RBCQ1 file".to_string());
        }
        let hlen = read_u32(&mut r)? as usize;
        let mut hbytes = vec![0u8; hlen];
        r.read_exact(&mut hbytes)
            .map_err(|e| format!("header: {e}"))?;
        let hstr = String::from_utf8(hbytes).map_err(|e| format!("utf8 header: {e}"))?;

        let arch_modernbert = parse_json_num(&hstr, "arch_modernbert").unwrap_or(0.0) >= 0.5;
        let rope_theta = parse_json_num(&hstr, "rope_theta")? as f32;
        let cfg = CqEncoderConfig {
            arch_modernbert,
            vocab_size: parse_json_num(&hstr, "vocab_size")? as usize,
            d_model: parse_json_num(&hstr, "d_model")? as usize,
            n_layers: parse_json_num(&hstr, "n_layers")? as usize,
            n_heads: parse_json_num(&hstr, "n_heads")? as usize,
            hidden_dim: parse_json_num(&hstr, "hidden_dim")? as usize,
            max_seq_len: parse_json_num(&hstr, "max_seq_len")? as usize,
            rope_theta,
            local_rope_theta: parse_json_num(&hstr, "local_rope_theta").unwrap_or(rope_theta as f64) as f32,
            local_window: parse_json_num(&hstr, "local_window").unwrap_or(0.0) as usize,
            global_every: parse_json_num(&hstr, "global_every").unwrap_or(1.0) as usize,
            nli_temperature: parse_json_num(&hstr, "nli_temperature")? as f32,
            abstain_temperature: parse_json_num(&hstr, "abstain_temperature")? as f32,
            abstain_threshold: parse_json_num(&hstr, "abstain_threshold")? as f32,
            tool_logit_scale: parse_json_num(&hstr, "tool_logit_scale")? as f32,
        };

        let embed = read_cq_tensor(&mut r)?;
        let embed_norm = if arch_modernbert {
            Some(read_f32_tensor(&mut r)?.2)
        } else {
            None
        };
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let (_, _, norm1) = read_f32_tensor(&mut r)?;
            let qkv = read_cq_tensor(&mut r)?;
            let out = read_cq_tensor(&mut r)?;
            let (_, _, norm2) = read_f32_tensor(&mut r)?;
            let gate_up = read_cq_tensor(&mut r)?;
            let down = read_cq_tensor(&mut r)?;
            layers.push(EncoderLayer {
                norm1,
                qkv,
                out,
                norm2,
                gate_up,
                down,
            });
        }

        let (_, _, norm) = read_f32_tensor(&mut r)?;
        let (_, _, pool_gate) = read_f32_tensor(&mut r)?;

        let (r0_r, r0_c, r0_w) = read_f32_tensor(&mut r)?;
        let (_, _, r0_b) = read_f32_tensor(&mut r)?;
        let (r2_r, r2_c, r2_w) = read_f32_tensor(&mut r)?;
        let (_, _, r2_b) = read_f32_tensor(&mut r)?;

        let (se_r, se_c, se_w) = read_f32_tensor(&mut r)?;
        let (_, _, se_b) = read_f32_tensor(&mut r)?;
        let (sa_r, sa_c, sa_w) = read_f32_tensor(&mut r)?;
        let (_, _, sa_b) = read_f32_tensor(&mut r)?;

        let (tp_r, tp_c, tp_w) = read_f32_tensor(&mut r)?;

        let (n0_r, n0_c, n0_w) = read_f32_tensor(&mut r)?;
        let (_, _, n0_b) = read_f32_tensor(&mut r)?;
        let (n2_r, n2_c, n2_w) = read_f32_tensor(&mut r)?;
        let (_, _, n2_b) = read_f32_tensor(&mut r)?;

        Ok(Self {
            cfg,
            embed,
            embed_norm,
            layers,
            norm,
            pool_gate,
            rerank_0: LinearF32 { rows: r0_r, cols: r0_c, w: r0_w, b: Some(r0_b) },
            rerank_2: LinearF32 { rows: r2_r, cols: r2_c, w: r2_w, b: Some(r2_b) },
            span_se: LinearF32 { rows: se_r, cols: se_c, w: se_w, b: Some(se_b) },
            span_ans: LinearF32 { rows: sa_r, cols: sa_c, w: sa_w, b: Some(sa_b) },
            tool_proj: LinearF32 { rows: tp_r, cols: tp_c, w: tp_w, b: None },
            nli_0: LinearF32 { rows: n0_r, cols: n0_c, w: n0_w, b: Some(n0_b) },
            nli_2: LinearF32 { rows: n2_r, cols: n2_c, w: n2_w, b: Some(n2_b) },
        })
    }

    /// Encode `ids` (`len <= max_seq_len`) into `(token_states [T * D], pooled [D])`.
    /// Parallelizes token projections and attention heads across physical cores
    /// (`RB_THREADS` env var, default 8).
    pub fn encode(&self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let seqs: [&[u32]; 1] = [ids];
        let mut out = self.encode_batch(&seqs)?;
        Ok(out.pop().expect("one sequence"))
    }

    /// Token states before the final LayerNorm.
    ///
    /// This is **not** HuggingFace `last_hidden_state`: ModernBERT applies its
    /// final LayerNorm before returning that tensor, so [`Self::encode`] is the
    /// HF-parity path.
    pub fn encode_unorm_states(&self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let seqs: [&[u32]; 1] = [ids];
        let mut out = self.encode_batch_impl(&seqs, false)?;
        Ok(out.pop().expect("one sequence"))
    }

    /// Encode several sequences in one call.
    ///
    /// The sequences are concatenated into one token stream and attention is
    /// restricted to each sequence's own segment, so one pool dispatch covers
    /// the whole batch instead of three per layer per sequence. Results are
    /// bit-identical to calling [`Self::encode`] on each sequence. Large
    /// batches are split into groups of `RB_CQ_BATCH_TOKENS` (default 8192)
    /// tokens to bound peak memory.
    pub fn encode_batch(&self, seqs: &[&[u32]]) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        self.encode_batch_impl(seqs, true)
    }

    fn encode_batch_impl(
        &self,
        seqs: &[&[u32]],
        final_norm: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        for ids in seqs {
            let t = ids.len();
            if t == 0 || t > self.cfg.max_seq_len {
                return Err(format!("invalid sequence length {t}"));
            }
        }
        if seqs.is_empty() {
            return Ok(Vec::new());
        }
        let cap = batch_token_cap();
        let mut out = Vec::with_capacity(seqs.len());
        let mut start = 0usize;
        while start < seqs.len() {
            let mut end = start;
            let mut total = 0usize;
            while end < seqs.len() {
                let n = seqs[end].len();
                if end > start && total + n > cap {
                    break;
                }
                total += n;
                end += 1;
            }
            let mut flat = Vec::with_capacity(total);
            let mut seg_starts = Vec::with_capacity(end - start);
            for ids in &seqs[start..end] {
                seg_starts.push(flat.len());
                flat.extend_from_slice(ids);
            }
            out.extend(self.encode_flat(&flat, &seg_starts, final_norm)?);
            start = end;
        }
        Ok(out)
    }

    /// Encode a concatenated token stream whose segments start at `seg_starts`.
    fn encode_flat(
        &self,
        tokens: &[u32],
        seg_starts: &[usize],
        final_norm: bool,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>, String> {
        let n_tok = tokens.len();
        if n_tok == 0 || seg_starts.is_empty() || seg_starts[0] != 0 {
            return Err("encode_flat needs a non-empty stream starting at 0".to_string());
        }
        let n_seg = seg_starts.len();
        let mut seg_end = Vec::with_capacity(n_seg);
        for si in 0..n_seg {
            let end = seg_starts.get(si + 1).copied().unwrap_or(n_tok);
            if end <= seg_starts[si] {
                return Err("encode_flat got an empty segment".to_string());
            }
            seg_end.push(end);
        }
        let mut seg_of = vec![0u32; n_tok];
        for si in 0..n_seg {
            for slot in &mut seg_of[seg_starts[si]..seg_end[si]] {
                *slot = si as u32;
            }
        }

        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let hid = self.cfg.hidden_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let pool = global_pool();
        let n_threads = pool.num_threads();

        let mut x = vec![0.0f32; n_tok * d];
        let mut tmp_emb = vec![0.0f32; d];
        for (pos, &tid) in tokens.iter().enumerate() {
            let idx = (tid as usize).min(self.cfg.vocab_size - 1);
            if let Some(enorm) = &self.embed_norm {
                self.embed.dequantize_row(idx, &mut tmp_emb);
                layer_norm_no_bias_row(&tmp_emb, enorm, &mut x[pos * d..(pos + 1) * d]);
            } else {
                self.embed.dequantize_row(idx, &mut x[pos * d..(pos + 1) * d]);
            }
        }

        let mut q = vec![0.0f32; n_tok * d];
        let mut k = vec![0.0f32; n_tok * d];
        let mut v = vec![0.0f32; n_tok * d];
        let mut attn_out = vec![0.0f32; n_tok * d];

        let modernbert = self.cfg.arch_modernbert;
        let global_every = self.cfg.global_every.max(1);
        let half_win = self.cfg.local_window / 2;
        let chunk_toks = n_tok.div_ceil(n_threads).max(1);
        let n_chunks = n_tok.div_ceil(chunk_toks);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let is_global = !modernbert || (layer_idx % global_every == 0) || half_win == 0;
            let layer_theta = if is_global { self.cfg.rope_theta } else { self.cfg.local_rope_theta };
            let skip_attn_norm = modernbert && layer_idx == 0;

            // 1. Parallel QKV projection + RoPE across token chunks
            {
                let x_ref: &[f32] = &x;
                let seg_ref: &[u32] = &seg_of;
                let starts_ref: &[usize] = seg_starts;
                let q_ptr = SyncMutPtr(q.as_mut_ptr());
                let k_ptr = SyncMutPtr(k.as_mut_ptr());
                let v_ptr = SyncMutPtr(v.as_mut_ptr());
                pool.parallel_for(n_chunks, |ci| {
                    let start_pos = ci * chunk_toks;
                    let count = chunk_toks.min(n_tok - start_pos);
                    let elem = count * d;
                    // SAFETY: Chunks `[start_pos..start_pos + count]` are strictly disjoint across `ci`.
                    let q_chunk = unsafe { q_ptr.slice_mut(start_pos * d, elem) };
                    let k_chunk = unsafe { k_ptr.slice_mut(start_pos * d, elem) };
                    let v_chunk = unsafe { v_ptr.slice_mut(start_pos * d, elem) };
                    let mut norm_buf = vec![0.0f32; d];
                    let mut x_rot = Vec::new();
                    let mut qkv_row = vec![0.0f32; 3 * d];
                    for local in 0..count {
                        let pos = start_pos + local;
                        // RoPE is relative to each sequence, not to the
                        // concatenated batch stream.
                        let rel_pos = pos - starts_ref[seg_ref[pos] as usize];
                        let x_row = &x_ref[pos * d..(pos + 1) * d];
                        if skip_attn_norm {
                            norm_buf.copy_from_slice(x_row);
                        } else {
                            apply_norm(x_row, &layer.norm1, &mut norm_buf, modernbert);
                        }
                        layer.qkv.rotate_input(&norm_buf, &mut x_rot);
                        layer.qkv.matvec_prerotated(&x_rot, &mut qkv_row);
                        q_chunk[local * d..(local + 1) * d].copy_from_slice(&qkv_row[0..d]);
                        k_chunk[local * d..(local + 1) * d].copy_from_slice(&qkv_row[d..2 * d]);
                        v_chunk[local * d..(local + 1) * d].copy_from_slice(&qkv_row[2 * d..3 * d]);
                        for h in 0..nh {
                            let s = local * d + h * hd;
                            apply_rope_inplace(&mut q_chunk[s..s + hd], rel_pos, hd, layer_theta);
                            apply_rope_inplace(&mut k_chunk[s..s + hd], rel_pos, hd, layer_theta);
                        }
                    }
                });
            }

            // 2. Parallel bidirectional (global or local sliding-window) attention + output projection
            {
                let q_ref: &[f32] = &q;
                let k_ref: &[f32] = &k;
                let v_ref: &[f32] = &v;
                let seg_ref: &[u32] = &seg_of;
                let starts_ref: &[usize] = seg_starts;
                let ends_ref: &[usize] = &seg_end;
                let x_ptr = SyncMutPtr(x.as_mut_ptr());
                let ao_ptr = SyncMutPtr(attn_out.as_mut_ptr());
                pool.parallel_for(n_chunks, |ci| {
                    let start_pos = ci * chunk_toks;
                    let count = chunk_toks.min(n_tok - start_pos);
                    let elem = count * d;
                    // SAFETY: Chunks `[start_pos..start_pos + count]` are strictly disjoint across `ci`.
                    let x_chunk = unsafe { x_ptr.slice_mut(start_pos * d, elem) };
                    let ao_chunk = unsafe { ao_ptr.slice_mut(start_pos * d, elem) };
                    let mut scores = vec![0.0f32; n_tok];
                    let mut proj_buf = vec![0.0f32; d];
                    for local in 0..count {
                        let i = start_pos + local;
                        let si = seg_ref[i] as usize;
                        let seg_lo = starts_ref[si];
                        let seg_hi = ends_ref[si];
                        let j_lo = if is_global {
                            seg_lo
                        } else {
                            i.saturating_sub(half_win).max(seg_lo)
                        };
                        let j_hi = if is_global {
                            seg_hi
                        } else {
                            (i + half_win + 1).min(seg_hi)
                        };
                        let oi_row = &mut ao_chunk[local * d..(local + 1) * d];
                        for val in oi_row.iter_mut() {
                            *val = 0.0;
                        }
                        for h in 0..nh {
                            let hoff = h * hd;
                            let qi = &q_ref[i * d + hoff..i * d + hoff + hd];
                            let mut max_s = f32::NEG_INFINITY;
                            for j in j_lo..j_hi {
                                let kj = &k_ref[j * d + hoff..j * d + hoff + hd];
                                let mut dot = 0.0f32;
                                for m in 0..hd {
                                    dot += qi[m] * kj[m];
                                }
                                let sc_val = dot * scale;
                                scores[j] = sc_val;
                                if sc_val > max_s {
                                    max_s = sc_val;
                                }
                            }
                            let mut denom = 0.0f32;
                            for j in j_lo..j_hi {
                                let e = (scores[j] - max_s).exp();
                                scores[j] = e;
                                denom += e;
                            }
                            let inv = 1.0 / denom;
                            let oi = &mut oi_row[hoff..hoff + hd];
                            for j in j_lo..j_hi {
                                let w = scores[j] * inv;
                                let vj = &v_ref[j * d + hoff..j * d + hoff + hd];
                                for m in 0..hd {
                                    oi[m] += w * vj[m];
                                }
                            }
                        }
                        layer.out.matvec(oi_row, &mut proj_buf);
                        let x_row = &mut x_chunk[local * d..(local + 1) * d];
                        for m in 0..d {
                            x_row[m] += proj_buf[m];
                        }
                    }
                });
            }

            // 3. Parallel SwiGLU / GeGLU MLP across token chunks
            {
                let x_ptr = SyncMutPtr(x.as_mut_ptr());
                pool.parallel_for(n_chunks, |ci| {
                    let start_pos = ci * chunk_toks;
                    let count = chunk_toks.min(n_tok - start_pos);
                    let elem = count * d;
                    // SAFETY: Chunks `[start_pos..start_pos + count]` are strictly disjoint across `ci`.
                    let x_chunk = unsafe { x_ptr.slice_mut(start_pos * d, elem) };
                    let mut norm_buf = vec![0.0f32; d];
                    let mut x_rot = Vec::new();
                    let mut gate_up_buf = vec![0.0f32; 2 * hid];
                    let mut swi_buf = vec![0.0f32; hid];
                    let mut proj_buf = vec![0.0f32; d];
                    for local in 0..count {
                        let row = &mut x_chunk[local * d..(local + 1) * d];
                        apply_norm(row, &layer.norm2, &mut norm_buf, modernbert);
                        layer.gate_up.rotate_input(&norm_buf, &mut x_rot);
                        layer.gate_up.matvec_prerotated(&x_rot, &mut gate_up_buf);
                        if modernbert {
                            for m in 0..hid {
                                swi_buf[m] = gelu_exact(gate_up_buf[m]) * gate_up_buf[hid + m];
                            }
                        } else {
                            for m in 0..hid {
                                swi_buf[m] = silu(gate_up_buf[m]) * gate_up_buf[hid + m];
                            }
                        }
                        layer.down.matvec(&swi_buf, &mut proj_buf);
                        for m in 0..d {
                            row[m] += proj_buf[m];
                        }
                    }
                });
            }
        }

        // Final Norm + per-segment attention pooling
        let mut h = vec![0.0f32; n_tok * d];
        for pos in 0..n_tok {
            if final_norm {
                apply_norm(
                    &x[pos * d..(pos + 1) * d],
                    &self.norm,
                    &mut h[pos * d..(pos + 1) * d],
                    modernbert,
                );
            } else {
                h[pos * d..(pos + 1) * d].copy_from_slice(&x[pos * d..(pos + 1) * d]);
            }
        }
        let mut pooled_all = vec![0.0f32; n_seg * d];
        let mut gate_logits = vec![0.0f32; n_tok];
        for si in 0..n_seg {
            let (lo, hi) = (seg_starts[si], seg_end[si]);
            let mut max_g = f32::NEG_INFINITY;
            for pos in lo..hi {
                let mut g = 0.0f32;
                for m in 0..d {
                    g += h[pos * d + m] * self.pool_gate[m];
                }
                gate_logits[pos] = g;
                if g > max_g {
                    max_g = g;
                }
            }
            let mut denom = 0.0f32;
            for pos in lo..hi {
                gate_logits[pos] = (gate_logits[pos] - max_g).exp();
                denom += gate_logits[pos];
            }
            let inv = 1.0 / denom;
            let pooled = &mut pooled_all[si * d..(si + 1) * d];
            for pos in lo..hi {
                let w = gate_logits[pos] * inv;
                let row = &h[pos * d..(pos + 1) * d];
                for m in 0..d {
                    pooled[m] += w * row[m];
                }
            }
        }

        let mut out = Vec::with_capacity(n_seg);
        for si in 0..n_seg {
            let states = h[seg_starts[si] * d..seg_end[si] * d].to_vec();
            let pooled = pooled_all[si * d..(si + 1) * d].to_vec();
            out.push((states, pooled));
        }
        Ok(out)
    }

    /// Head 1: Cross-encoder rerank logit.
    pub fn forward_rerank(&self, ids: &[u32]) -> Result<f32, String> {
        let (_, pooled) = self.encode(ids)?;
        Ok(self.rerank_head(&pooled))
    }

    fn rerank_head(&self, pooled: &[f32]) -> f32 {
        let mut mid = vec![0.0f32; self.rerank_0.rows];
        self.rerank_0.matvec(pooled, &mut mid);
        for v in &mut mid {
            *v = silu(*v);
        }
        let mut out = [0.0f32; 1];
        self.rerank_2.matvec(&mid, &mut out);
        out[0]
    }

    /// Batched rerank logits, bit-identical to one `forward_rerank` per sequence.
    pub fn forward_rerank_batch(&self, seqs: &[&[u32]]) -> Result<Vec<f32>, String> {
        let encoded = self.encode_batch(seqs)?;
        Ok(encoded.iter().map(|(_, pooled)| self.rerank_head(pooled)).collect())
    }

    /// Head 2: Extractive span pointer `(start_logits, end_logits, answerable_prob)`.
    pub fn forward_span(&self, ids: &[u32]) -> Result<(Vec<f32>, Vec<f32>, f32), String> {
        let (h, pooled) = self.encode(ids)?;
        Ok(self.span_head(&h, &pooled, ids.len()))
    }

    fn span_head(&self, h: &[f32], pooled: &[f32], t: usize) -> (Vec<f32>, Vec<f32>, f32) {
        let d = self.cfg.d_model;
        let mut start = vec![0.0f32; t];
        let mut end = vec![0.0f32; t];
        let mut se = [0.0f32; 2];
        for pos in 0..t {
            self.span_se.matvec(&h[pos * d..(pos + 1) * d], &mut se);
            start[pos] = se[0];
            end[pos] = se[1];
        }
        let mut ans_logit = [0.0f32; 1];
        self.span_ans.matvec(pooled, &mut ans_logit);
        let temp = self.cfg.abstain_temperature.max(0.05);
        (start, end, sigmoid(ans_logit[0] / temp))
    }

    /// Batched span logits, bit-identical to one `forward_span` per sequence.
    pub fn forward_span_batch(
        &self,
        seqs: &[&[u32]],
    ) -> Result<Vec<(Vec<f32>, Vec<f32>, f32)>, String> {
        let encoded = self.encode_batch(seqs)?;
        Ok(encoded.iter().zip(seqs.iter())
            .map(|((h, pooled), ids)| self.span_head(h, pooled, ids.len()))
            .collect())
    }

    /// Head 1 + Head 2 fused: single encoder pass returning
    /// `(rerank_logit, start_logits, end_logits, answerable_prob)`.
    pub fn forward_rerank_and_span(&self, ids: &[u32]) -> Result<(f32, Vec<f32>, Vec<f32>, f32), String> {
        let (h, pooled) = self.encode(ids)?;
        let (start, end, prob) = self.span_head(&h, &pooled, ids.len());
        Ok((self.rerank_head(&pooled), start, end, prob))
    }

    /// Batched fused rerank + span, bit-identical to one call per sequence.
    pub fn forward_rerank_and_span_batch(
        &self,
        seqs: &[&[u32]],
    ) -> Result<Vec<(f32, Vec<f32>, Vec<f32>, f32)>, String> {
        let encoded = self.encode_batch(seqs)?;
        Ok(encoded.iter().zip(seqs.iter())
            .map(|((h, pooled), ids)| {
                let (start, end, prob) = self.span_head(h, pooled, ids.len());
                (self.rerank_head(pooled), start, end, prob)
            })
            .collect())
    }

    /// Head 3: L2-normalized embedding for description-conditioned tool routing.
    pub fn encode_for_tool(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let (_, pooled) = self.encode(ids)?;
        let mut emb = vec![0.0f32; self.tool_proj.rows];
        self.tool_proj.matvec(&pooled, &mut emb);
        let norm = emb.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
        for v in &mut emb {
            *v /= norm;
        }
        Ok(emb)
    }

    /// Head 4: Calibrated NLI probabilities `[entails, contradicts, insufficient]`.
    pub fn forward_nli(&self, ids: &[u32]) -> Result<[f32; 3], String> {
        let (_, pooled) = self.encode(ids)?;
        Ok(self.nli_head(&pooled))
    }

    fn nli_head(&self, pooled: &[f32]) -> [f32; 3] {
        let mut mid = vec![0.0f32; self.nli_0.rows];
        self.nli_0.matvec(pooled, &mut mid);
        for v in &mut mid {
            *v = silu(*v);
        }
        let mut logits = [0.0f32; 3];
        self.nli_2.matvec(&mid, &mut logits);
        let temp = self.cfg.nli_temperature.max(0.05);
        let mut max_l = f32::NEG_INFINITY;
        for v in &mut logits {
            *v /= temp;
            if *v > max_l {
                max_l = *v;
            }
        }
        let mut denom = 0.0f32;
        for v in &mut logits {
            *v = (*v - max_l).exp();
            denom += *v;
        }
        for v in &mut logits {
            *v /= denom;
        }
        logits
    }

    /// Batched NLI probabilities, bit-identical to one `forward_nli` per sequence.
    pub fn forward_nli_batch(&self, seqs: &[&[u32]]) -> Result<Vec<[f32; 3]>, String> {
        let encoded = self.encode_batch(seqs)?;
        Ok(encoded.iter().map(|(_, pooled)| self.nli_head(pooled)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cq::CqBits;

    fn det(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.37).sin() * 0.2)
            .collect()
    }

    fn cq(rows: usize, cols: usize, seed: f32) -> CqMatrix {
        CqMatrix::quantize(&det(rows * cols, seed), rows, cols, CqBits::Two)
    }

    fn lin(rows: usize, cols: usize, seed: f32) -> LinearF32 {
        LinearF32 {
            rows,
            cols,
            w: det(rows * cols, seed),
            b: Some(det(rows, seed + 0.5)),
        }
    }

    fn tiny_encoder() -> CqEncoder {
        let (vocab, d, nh, hid, n_layers) = (32usize, 16usize, 2usize, 32usize, 2usize);
        let cfg = CqEncoderConfig {
            arch_modernbert: true,
            vocab_size: vocab,
            d_model: d,
            n_layers,
            n_heads: nh,
            hidden_dim: hid,
            max_seq_len: 64,
            rope_theta: 10_000.0,
            local_rope_theta: 10_000.0,
            local_window: 0,
            global_every: 1,
            nli_temperature: 1.0,
            abstain_temperature: 1.0,
            abstain_threshold: 0.5,
            tool_logit_scale: 1.0,
        };
        let mut layers = Vec::new();
        for li in 0..n_layers {
            let s = li as f32 * 3.0;
            layers.push(EncoderLayer {
                norm1: vec![1.0; d],
                qkv: cq(3 * d, d, s),
                out: cq(d, d, s + 1.0),
                norm2: vec![1.0; d],
                gate_up: cq(2 * hid, d, s + 2.0),
                down: cq(d, hid, s + 3.0),
            });
        }
        CqEncoder {
            cfg,
            embed: cq(vocab, d, 0.25),
            embed_norm: Some(vec![1.0; d]),
            layers,
            norm: (0..d).map(|i| 0.5 + 0.05 * i as f32).collect(),
            pool_gate: det(d, 7.0),
            rerank_0: lin(8, d, 10.0),
            rerank_2: lin(1, 8, 11.0),
            span_se: lin(2, d, 12.0),
            span_ans: lin(1, d, 13.0),
            tool_proj: lin(8, d, 14.0),
            nli_0: lin(8, d, 15.0),
            nli_2: lin(3, 8, 16.0),
        }
    }

    #[test]
    fn batch_matches_single_exactly() {
        let enc = tiny_encoder();
        let a: Vec<u32> = vec![1, 5, 7, 2, 9];
        let b: Vec<u32> = vec![3, 4, 4, 8, 1, 0, 6, 2, 7];
        let c: Vec<u32> = vec![11];
        let singles = [&a[..], &b[..], &c[..]]
            .iter()
            .map(|ids| enc.encode(ids).unwrap())
            .collect::<Vec<_>>();
        let batched = enc.encode_batch(&[&a, &b, &c]).unwrap();
        assert_eq!(batched.len(), singles.len());
        for (got, want) in batched.iter().zip(singles.iter()) {
            assert_eq!(got.0, want.0, "token states drift under batching");
            assert_eq!(got.1, want.1, "pooled states drift under batching");
        }
    }

    #[test]
    fn unorm_states_are_not_hf_last_hidden_state() {
        let enc = tiny_encoder();
        let ids: Vec<u32> = vec![1, 5, 7, 2, 9];
        let (post, _) = enc.encode(&ids).unwrap();
        let (pre, _) = enc.encode_unorm_states(&ids).unwrap();
        assert_ne!(post, pre, "encode must apply the final norm");
        let d = enc.cfg.d_model;
        let mut expected = vec![0.0f32; ids.len() * d];
        for pos in 0..ids.len() {
            layer_norm_no_bias_row(
                &pre[pos * d..(pos + 1) * d],
                &enc.norm,
                &mut expected[pos * d..(pos + 1) * d],
            );
        }
        assert_eq!(post, expected);
    }

    #[test]
    fn batch_rejects_empty_and_overlong_sequences() {
        let enc = tiny_encoder();
        assert!(enc.encode_batch(&[&[]]).is_err());
        let too_long = vec![1u32; enc.cfg.max_seq_len + 1];
        assert!(enc.encode_batch(&[&too_long]).is_err());
        assert!(enc.encode_batch(&[]).unwrap().is_empty());
    }

    #[test]
    fn head_batches_match_single_exactly() {
        let enc = tiny_encoder();
        let a: Vec<u32> = vec![1, 5, 7, 2, 9];
        let b: Vec<u32> = vec![3, 4, 4, 8, 1, 0, 6, 2, 7];
        let c: Vec<u32> = vec![11];
        let seqs = [&a[..], &b[..], &c[..]];

        let rerank: Vec<f32> = seqs.iter().map(|ids| enc.forward_rerank(ids).unwrap()).collect();
        assert_eq!(enc.forward_rerank_batch(&seqs).unwrap(), rerank);

        let span: Vec<(Vec<f32>, Vec<f32>, f32)> =
            seqs.iter().map(|ids| enc.forward_span(ids).unwrap()).collect();
        assert_eq!(enc.forward_span_batch(&seqs).unwrap(), span);

        let fused: Vec<(f32, Vec<f32>, Vec<f32>, f32)> = seqs
            .iter()
            .map(|ids| enc.forward_rerank_and_span(ids).unwrap())
            .collect();
        assert_eq!(enc.forward_rerank_and_span_batch(&seqs).unwrap(), fused);

        let nli: Vec<[f32; 3]> = seqs.iter().map(|ids| enc.forward_nli(ids).unwrap()).collect();
        assert_eq!(enc.forward_nli_batch(&seqs).unwrap(), nli);
    }
}
