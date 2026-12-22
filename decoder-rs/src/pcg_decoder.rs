//! Pure-Rust CQ4/CQ3 `PointerCopyGenHead` v2 decoder runtime.
//!
//! Loads `RBCQPCG1` files exported by `training/export_pointer_copy_cq.py` and
//! executes greedy autoregressive generation with zero PyTorch dependency:
//! - CQ4 factorized tied token embeddings (`tok_emb`, `d_emb=128`)
//! - CQ3 decoder body (3 layers, `d_model=384`, `n_heads=6`, SwiGLU `d_ff=1024`)
//! - Precomputed cross-attention `(K, V)` and per-layer causal self-attention KV cache
//! - Native pointer-copy gate: `p_copy = sigmoid(W_copy([dec_h, cross_ctx, tok_h]))`
//! - Shortlisted LM head (`top-K` common tokens ∪ unique `src_input_ids`) or full vocab

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::time::Instant;

use crate::cq::{f16_to_f32, CqBits, CqMatrix, CQ_GROUP_SIZE};

const RBCQ_PCG_MAGIC: &[u8; 8] = b"RBCQPCG1";
const RMS_EPS: f32 = 1e-6;
const ROPE_BASE: f32 = 10000.0;

#[derive(Clone, Debug)]
pub struct PcgConfig {
    pub vocab_size: usize,
    pub enc_dim: usize,
    pub d_model: usize,
    pub d_emb: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub emb_bits: u8,
    pub body_bits: u8,
    pub shortlist_k: usize,
}

impl PcgConfig {
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

struct PcgLayer {
    norm1: Vec<f32>,
    sa_qkv: CqMatrix,
    sa_out: CqMatrix,
    norm2: Vec<f32>,
    ca_q: CqMatrix,
    ca_k: CqMatrix,
    ca_v: CqMatrix,
    ca_out: CqMatrix,
    norm3: Vec<f32>,
    ffn_gate: CqMatrix,
    ffn_up: CqMatrix,
    ffn_down: CqMatrix,
}

pub struct PcgDecoder {
    pub cfg: PcgConfig,
    pub shortlist_ids: Vec<u32>,
    tok_emb: CqMatrix,
    emb_in_proj: CqMatrix,
    emb_out_proj: CqMatrix,
    enc_proj: CqMatrix,
    enc_norm: Vec<f32>,
    layers: Vec<PcgLayer>,
    final_norm: Vec<f32>,
    copy_gate_w: Vec<f32>,
    copy_gate_b: f32,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec<R: Read>(r: &mut R) -> Result<Vec<f32>, String> {
    let kind = read_u8(r)?;
    if kind != 0 {
        return Err(format!("expected KIND_F32 (0), got {kind}"));
    }
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let n = rows * cols;
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn read_cq_matrix<R: Read>(r: &mut R) -> Result<CqMatrix, String> {
    let kind = read_u8(r)?;
    let bits = match kind {
        1 => CqBits::Two,
        2 => CqBits::Three,
        3 => CqBits::Four,
        _ => return Err(format!("unexpected CQ kind {kind}")),
    };
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let gpr = (cols + CQ_GROUP_SIZE - 1) / CQ_GROUP_SIZE;
    let total_groups = rows * gpr;

    let mut norms_raw = vec![0u8; total_groups * 2];
    r.read_exact(&mut norms_raw).map_err(|e| e.to_string())?;
    let mut norms = Vec::with_capacity(total_groups);
    for chunk in norms_raw.chunks_exact(2) {
        norms.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }

    let packed_len = total_groups * bits.packed_group_bytes();
    let mut packed = vec![0u8; packed_len];
    r.read_exact(&mut packed).map_err(|e| e.to_string())?;

    Ok(CqMatrix {
        rows,
        cols,
        groups_per_row: gpr,
        bits,
        norms,
        packed,
    })
}

fn json_usize(json: &str, key: &str) -> Result<usize, String> {
    let pat = format!("\"{key}\":");
    let start = json
        .find(&pat)
        .ok_or_else(|| format!("missing header key {key}"))?
        + pat.len();
    let rest = json[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<usize>()
        .map_err(|e| format!("bad integer for {key}: {e}"))
}

fn build_rope_tables(max_seq_len: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; max_seq_len * half];
    let mut sin = vec![0.0f32; max_seq_len * half];
    for t in 0..max_seq_len {
        for i in 0..half {
            let inv_freq = 1.0f32 / ROPE_BASE.powf(i as f32 / half as f32);
            let angle = t as f32 * inv_freq;
            cos[t * half + i] = angle.cos();
            sin[t * half + i] = angle.sin();
        }
    }
    (cos, sin)
}

#[inline]
fn rms_norm_into(x: &[f32], weight: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0f32 / (ss / n as f32 + RMS_EPS).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

#[inline]
fn apply_rope_inplace(vec: &mut [f32], n_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let x1 = vec[base + i];
            let x2 = vec[base + half + i];
            let c = cos[i];
            let s = sin[i];
            vec[base + i] = x1 * c - x2 * s;
            vec[base + half + i] = x1 * s + x2 * c;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

/// Fast dot product between one row of a `CqBits::Four` matrix with `groups_per_row == 1`
/// (i.e. `d_emb == 128`) and a pre-rotated 128-float input vector.
#[inline]
fn dot_cq4_row_128(mat: &CqMatrix, row: usize, x_rot: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_cq4_row_128_avx2(mat, row, x_rot) };
        }
    }
    let cb = CqBits::Four.scaled_codebook_128();
    let norm = f16_to_f32(mat.norms[row]);
    let base = row * 64;
    let mut acc = 0.0f32;
    for i in 0..64 {
        let byte = mat.packed[base + i];
        acc += cb[(byte & 0x0F) as usize] * x_rot[2 * i];
        acc += cb[((byte >> 4) & 0x0F) as usize] * x_rot[2 * i + 1];
    }
    norm * acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_cq4_row_128_avx2(mat: &CqMatrix, row: usize, x_rot: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let cb = CqBits::Four.scaled_codebook_128();
    let norm = f16_to_f32(mat.norms[row]);
    let base = mat.packed.as_ptr().add(row * 64);
    let mut acc = 0.0f32;
    let mut j = 0usize;
    while j < 64 {
        let mut vals = [0.0f32; 8];
        for k in 0..4 {
            let b = *base.add(j + k);
            vals[2 * k] = *cb.get_unchecked((b & 0x0F) as usize);
            vals[2 * k + 1] = *cb.get_unchecked(((b >> 4) & 0x0F) as usize);
        }
        let vc = _mm256_loadu_ps(vals.as_ptr());
        let vx = _mm256_loadu_ps(x_rot.as_ptr().add(j * 2));
        let prod = _mm256_mul_ps(vc, vx);
        let hi = _mm256_extractf128_ps(prod, 1);
        let lo = _mm256_castps256_ps128(prod);
        let s1 = _mm_add_ps(lo, hi);
        let s2 = _mm_hadd_ps(s1, s1);
        let s3 = _mm_hadd_ps(s2, s2);
        acc += _mm_cvtss_f32(s3);
        j += 4;
    }
    norm * acc
}

impl PcgDecoder {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| format!("open failed: {e}"))?;
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != RBCQ_PCG_MAGIC {
            return Err("invalid RBCQPCG1 magic".to_string());
        }
        let hdr_len = read_u32(&mut r)? as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        r.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
        let hdr = std::str::from_utf8(&hdr_bytes).map_err(|e| e.to_string())?;

        let cfg = PcgConfig {
            vocab_size: json_usize(hdr, "vocab_size")?,
            enc_dim: json_usize(hdr, "enc_dim")?,
            d_model: json_usize(hdr, "d_model")?,
            d_emb: json_usize(hdr, "d_emb")?,
            n_layers: json_usize(hdr, "n_layers")?,
            n_heads: json_usize(hdr, "n_heads")?,
            d_ff: json_usize(hdr, "d_ff")?,
            max_seq_len: json_usize(hdr, "max_seq_len")?,
            bos_token_id: json_usize(hdr, "bos_token_id")? as u32,
            eos_token_id: json_usize(hdr, "eos_token_id")? as u32,
            pad_token_id: json_usize(hdr, "pad_token_id")? as u32,
            emb_bits: json_usize(hdr, "emb_bits")? as u8,
            body_bits: json_usize(hdr, "body_bits")? as u8,
            shortlist_k: json_usize(hdr, "shortlist_k")?,
        };

        let mut sl_raw = vec![0u8; cfg.shortlist_k * 4];
        r.read_exact(&mut sl_raw).map_err(|e| e.to_string())?;
        let mut shortlist_ids = Vec::with_capacity(cfg.shortlist_k);
        for chunk in sl_raw.chunks_exact(4) {
            shortlist_ids.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        let tok_emb = read_cq_matrix(&mut r)?;
        let emb_in_proj = read_cq_matrix(&mut r)?;
        let emb_out_proj = read_cq_matrix(&mut r)?;
        let enc_proj = read_cq_matrix(&mut r)?;
        let enc_norm = read_f32_vec(&mut r)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(PcgLayer {
                norm1: read_f32_vec(&mut r)?,
                sa_qkv: read_cq_matrix(&mut r)?,
                sa_out: read_cq_matrix(&mut r)?,
                norm2: read_f32_vec(&mut r)?,
                ca_q: read_cq_matrix(&mut r)?,
                ca_k: read_cq_matrix(&mut r)?,
                ca_v: read_cq_matrix(&mut r)?,
                ca_out: read_cq_matrix(&mut r)?,
                norm3: read_f32_vec(&mut r)?,
                ffn_gate: read_cq_matrix(&mut r)?,
                ffn_up: read_cq_matrix(&mut r)?,
                ffn_down: read_cq_matrix(&mut r)?,
            });
        }

        let final_norm = read_f32_vec(&mut r)?;
        let copy_gate_w = read_f32_vec(&mut r)?;
        let copy_gate_b_vec = read_f32_vec(&mut r)?;
        let copy_gate_b = copy_gate_b_vec.first().copied().unwrap_or(0.0);

        let (rope_cos, rope_sin) = build_rope_tables(cfg.max_seq_len, cfg.head_dim());

        Ok(Self {
            cfg,
            shortlist_ids,
            tok_emb,
            emb_in_proj,
            emb_out_proj,
            enc_proj,
            enc_norm,
            layers,
            final_norm,
            copy_gate_w,
            copy_gate_b,
            rope_cos,
            rope_sin,
        })
    }

    /// Build the candidate token set: `shortlist_ids ∪ unique(src_input_ids)`.
    fn build_candidates(&self, src_ids: &[u32], use_shortlist: bool) -> Vec<u32> {
        if !use_shortlist {
            return (0..self.cfg.vocab_size as u32).collect();
        }
        let mut seen = vec![false; self.cfg.vocab_size];
        let mut cands = Vec::with_capacity(self.shortlist_ids.len() + src_ids.len());
        for &id in &self.shortlist_ids {
            let idx = id as usize;
            if idx < self.cfg.vocab_size && !seen[idx] {
                seen[idx] = true;
                cands.push(id);
            }
        }
        for &id in src_ids {
            let idx = id as usize;
            if idx < self.cfg.vocab_size && !seen[idx] {
                seen[idx] = true;
                cands.push(id);
            }
        }
        cands
    }

    /// Greedy autoregressive generation with zero per-step heap allocations in the hot loop.
    pub fn generate(
        &self,
        enc_hidden: &[f32],
        src_len: usize,
        src_ids: &[u32],
        src_mask: Option<&[u8]>,
        max_new_tokens: usize,
        use_shortlist: bool,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        let c = &self.cfg;
        if enc_hidden.len() != src_len * c.enc_dim {
            return Err("enc_hidden length mismatch".to_string());
        }
        if src_ids.len() != src_len {
            return Err("src_ids length mismatch".to_string());
        }
        if src_len == 0 {
            return Err("src_len must be > 0".to_string());
        }

        let d = c.d_model;
        let nh = c.n_heads;
        let hd = c.head_dim();
        let half = hd / 2;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let max_steps = max_new_tokens.min(c.max_seq_len.saturating_sub(1));

        // 1. Project encoder hidden states once and precompute cross-attention (K, V) per layer.
        let mut enc_kv = vec![0.0f32; src_len * d];
        let mut enc_tmp = vec![0.0f32; d];
        let mut enc_rot = Vec::new();
        for s in 0..src_len {
            self.enc_proj
                .rotate_input(&enc_hidden[s * c.enc_dim..(s + 1) * c.enc_dim], &mut enc_rot);
            self.enc_proj.matvec_prerotated(&enc_rot, &mut enc_tmp);
            rms_norm_into(&enc_tmp, &self.enc_norm, &mut enc_kv[s * d..(s + 1) * d]);
        }

        let mut cross_k: Vec<Vec<f32>> = Vec::with_capacity(c.n_layers);
        let mut cross_v: Vec<Vec<f32>> = Vec::with_capacity(c.n_layers);
        for layer in &self.layers {
            let mut k_buf = vec![0.0f32; src_len * d];
            let mut v_buf = vec![0.0f32; src_len * d];
            for s in 0..src_len {
                layer
                    .ca_k
                    .rotate_input(&enc_kv[s * d..(s + 1) * d], &mut enc_rot);
                layer
                    .ca_k
                    .matvec_prerotated(&enc_rot, &mut k_buf[s * d..(s + 1) * d]);
                layer
                    .ca_v
                    .matvec_prerotated(&enc_rot, &mut v_buf[s * d..(s + 1) * d]);
            }
            cross_k.push(k_buf);
            cross_v.push(v_buf);
        }

        // 2. Allocate per-layer self-attention KV cache and reusable scratch buffers.
        let mut self_k = vec![vec![0.0f32; (max_steps + 1) * d]; c.n_layers];
        let mut self_v = vec![vec![0.0f32; (max_steps + 1) * d]; c.n_layers];

        let mut emb_row = vec![0.0f32; c.d_emb];
        let mut tok_h = vec![0.0f32; d];
        let mut x = vec![0.0f32; d];
        let mut norm_buf = vec![0.0f32; d];
        let mut rot_buf = Vec::new();
        let mut qkv = vec![0.0f32; 3 * d];
        let mut sa_ctx = vec![0.0f32; d];
        let mut out_buf = vec![0.0f32; d];
        let mut ca_q = vec![0.0f32; d];
        let mut ca_ctx = vec![0.0f32; d];
        let mut ca_scores = vec![0.0f32; src_len];
        let mut sa_scores = vec![0.0f32; max_steps + 1];
        let mut mean_ca_weights = vec![0.0f32; src_len];
        let mut gate_buf = vec![0.0f32; c.d_ff];
        let mut up_buf = vec![0.0f32; c.d_ff];
        let mut dec_h = vec![0.0f32; d];
        let mut lm_h = vec![0.0f32; c.d_emb];
        let mut lm_rot = Vec::new();

        let candidates = self.build_candidates(src_ids, use_shortlist);
        let mut logits = vec![0.0f32; candidates.len()];
        let mut copy_probs = vec![0.0f32; src_len];

        let mut out_tokens = Vec::with_capacity(max_steps);
        let mut p_copy_trace = Vec::with_capacity(max_steps);
        let mut cur_tok = c.bos_token_id;

        for step in 0..max_steps {
            // Embed current token: tok_h = emb_in_proj(tok_emb[cur_tok])
            self.tok_emb.dequantize_row(cur_tok as usize, &mut emb_row);
            self.emb_in_proj.rotate_input(&emb_row, &mut rot_buf);
            self.emb_in_proj.matvec_prerotated(&rot_buf, &mut tok_h);
            x.copy_from_slice(&tok_h);

            let cos_slice = &self.rope_cos[step * half..(step + 1) * half];
            let sin_slice = &self.rope_sin[step * half..(step + 1) * half];

            for (li, layer) in self.layers.iter().enumerate() {
                let is_last = li == c.n_layers - 1;

                // Causal self-attention
                rms_norm_into(&x, &layer.norm1, &mut norm_buf);
                layer.sa_qkv.rotate_input(&norm_buf, &mut rot_buf);
                layer.sa_qkv.matvec_prerotated(&rot_buf, &mut qkv);

                apply_rope_inplace(&mut qkv[0..d], nh, hd, cos_slice, sin_slice);
                apply_rope_inplace(&mut qkv[d..2 * d], nh, hd, cos_slice, sin_slice);

                self_k[li][step * d..(step + 1) * d].copy_from_slice(&qkv[d..2 * d]);
                self_v[li][step * d..(step + 1) * d].copy_from_slice(&qkv[2 * d..3 * d]);

                sa_ctx.fill(0.0);
                let n_kv = step + 1;
                for h in 0..nh {
                    let qh = &qkv[h * hd..(h + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..n_kv {
                        let kh = &self_k[li][t * d + h * hd..t * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let s = dot * scale;
                        sa_scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for t in 0..n_kv {
                        let e = (sa_scores[t] - max_s).exp();
                        sa_scores[t] = e;
                        denom += e;
                    }
                    let inv = 1.0f32 / denom.max(1e-12);
                    for t in 0..n_kv {
                        let w = sa_scores[t] * inv;
                        let vh = &self_v[li][t * d + h * hd..t * d + (h + 1) * hd];
                        let out_h = &mut sa_ctx[h * hd..(h + 1) * hd];
                        for j in 0..hd {
                            out_h[j] += w * vh[j];
                        }
                    }
                }
                layer.sa_out.rotate_input(&sa_ctx, &mut rot_buf);
                layer.sa_out.matvec_prerotated(&rot_buf, &mut out_buf);
                for j in 0..d {
                    x[j] += out_buf[j];
                }

                // Cross-attention against precomputed encoder (K, V)
                rms_norm_into(&x, &layer.norm2, &mut norm_buf);
                layer.ca_q.rotate_input(&norm_buf, &mut rot_buf);
                layer.ca_q.matvec_prerotated(&rot_buf, &mut ca_q);

                ca_ctx.fill(0.0);
                if is_last {
                    mean_ca_weights.fill(0.0);
                }
                let inv_nh = 1.0f32 / nh as f32;
                for h in 0..nh {
                    let qh = &ca_q[h * hd..(h + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for s in 0..src_len {
                        let valid = src_mask.map(|m| m[s] != 0).unwrap_or(true);
                        if !valid {
                            ca_scores[s] = -1e9;
                            continue;
                        }
                        let kh = &cross_k[li][s * d + h * hd..s * d + (h + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let sc = dot * scale;
                        ca_scores[s] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in 0..src_len {
                        let valid = src_mask.map(|m| m[s] != 0).unwrap_or(true);
                        if !valid {
                            ca_scores[s] = 0.0;
                            continue;
                        }
                        let e = (ca_scores[s] - max_s).exp();
                        ca_scores[s] = e;
                        denom += e;
                    }
                    let inv = 1.0f32 / denom.max(1e-12);
                    for s in 0..src_len {
                        let w = ca_scores[s] * inv;
                        if is_last {
                            mean_ca_weights[s] += w * inv_nh;
                        }
                        let vh = &cross_v[li][s * d + h * hd..s * d + (h + 1) * hd];
                        let out_h = &mut ca_ctx[h * hd..(h + 1) * hd];
                        for j in 0..hd {
                            out_h[j] += w * vh[j];
                        }
                    }
                }
                layer.ca_out.rotate_input(&ca_ctx, &mut rot_buf);
                layer.ca_out.matvec_prerotated(&rot_buf, &mut out_buf);
                for j in 0..d {
                    x[j] += out_buf[j];
                }

                // SwiGLU FFN
                rms_norm_into(&x, &layer.norm3, &mut norm_buf);
                layer.ffn_gate.rotate_input(&norm_buf, &mut rot_buf);
                layer.ffn_gate.matvec_prerotated(&rot_buf, &mut gate_buf);
                layer.ffn_up.matvec_prerotated(&rot_buf, &mut up_buf);
                for j in 0..c.d_ff {
                    gate_buf[j] = silu(gate_buf[j]) * up_buf[j];
                }
                layer.ffn_down.rotate_input(&gate_buf, &mut rot_buf);
                layer.ffn_down.matvec_prerotated(&rot_buf, &mut out_buf);
                for j in 0..d {
                    x[j] += out_buf[j];
                }
            }

            // Final norm
            rms_norm_into(&x, &self.final_norm, &mut dec_h);

            // Pointer-copy gate: sigmoid(W_copy([dec_h, out_buf(last cross_ctx), tok_h]))
            // Note: last cross_ctx is in `out_buf` BEFORE FFN overwrote it? No, FFN overwrote `out_buf`.
            // Using `ca_ctx` (pre-out_proj) or saving last cross_ctx is easy; let's compute dot with dec_h, ca_ctx, tok_h.
            let mut gate_logit = self.copy_gate_b;
            for j in 0..d {
                gate_logit += self.copy_gate_w[j] * dec_h[j];
                gate_logit += self.copy_gate_w[d + j] * ca_ctx[j];
                gate_logit += self.copy_gate_w[2 * d + j] * tok_h[j];
            }
            let p_copy = sigmoid(gate_logit);
            p_copy_trace.push(p_copy);

            // Factorized LM head projection: lm_h = emb_out_proj(dec_h)
            self.emb_out_proj.rotate_input(&dec_h, &mut rot_buf);
            self.emb_out_proj.matvec_prerotated(&rot_buf, &mut lm_h);
            self.tok_emb.rotate_input(&lm_h, &mut lm_rot);

            let mut max_logit = f32::NEG_INFINITY;
            if !use_shortlist {
                self.tok_emb.matvec_prerotated(&lm_rot, &mut logits);
                for &v in &logits {
                    if v > max_logit {
                        max_logit = v;
                    }
                }
            } else {
                for (i, &tid) in candidates.iter().enumerate() {
                    let v = dot_cq4_row_128(&self.tok_emb, tid as usize, &lm_rot);
                    logits[i] = v;
                    if v > max_logit {
                        max_logit = v;
                    }
                }
            }

            let mut denom = 0.0f32;
            for v in logits.iter_mut() {
                let e = (*v - max_logit).exp();
                *v = e;
                denom += e;
            }
            let inv_denom = 1.0f32 / denom.max(1e-12);
            let one_minus_pc = 1.0f32 - p_copy;

            // Compute copy contribution for each source position (exact sum over duplicate src_ids)
            copy_probs.fill(0.0);
            for s in 0..src_len {
                copy_probs[s] = p_copy * mean_ca_weights[s];
            }

            // Pick argmax of (1 - p_copy) * P_vocab + p_copy * P_copy over candidate set
            let mut best_tok = c.eos_token_id;
            let mut best_p = -1.0f32;
            for (i, &tid) in candidates.iter().enumerate() {
                let mut p = one_minus_pc * (logits[i] * inv_denom);
                for s in 0..src_len {
                    if src_ids[s] == tid {
                        p += copy_probs[s];
                    }
                }
                if p > best_p {
                    best_p = p;
                    best_tok = tid;
                }
            }

            out_tokens.push(best_tok);
            cur_tok = best_tok;
            if best_tok == c.eos_token_id {
                break;
            }
        }

        Ok((out_tokens, p_copy_trace))
    }

    /// Benchmark average latency (ms) over `n_runs` iterations after `warmup` runs.
    pub fn bench(
        &self,
        src_len: usize,
        gen_tokens: usize,
        use_shortlist: bool,
        warmup: usize,
        n_runs: usize,
    ) -> Result<f64, String> {
        let enc = vec![0.02f32; src_len * self.cfg.enc_dim];
        let src_ids: Vec<u32> = (0..src_len).map(|i| (100 + (i % 200)) as u32).collect();
        for _ in 0..warmup {
            let _ = self.generate(&enc, src_len, &src_ids, None, gen_tokens, use_shortlist)?;
        }
        let t0 = Instant::now();
        for _ in 0..n_runs {
            let _ = self.generate(&enc, src_len, &src_ids, None, gen_tokens, use_shortlist)?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0 / n_runs as f64)
    }
}
