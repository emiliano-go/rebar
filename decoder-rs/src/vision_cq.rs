//! Pure-Rust SigLIP 2 vision encoder over `RBCQ1` CQ2/CQ3 weights.
//!
//! Mirrors `SiglipVisionModel` (patch embedding, 12-layer ViT, MAP pooling
//! head).  Text prompts remain in the existing visual-organ path; image
//! embeddings no longer need PyTorch.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::cq::{CqBits, CqMatrix, CQ_GROUP_SIZE};
use crate::pcg_decoder::{
    axpy_f32_avx2, dot_f32_avx2, exp_ps_avx2, softmax_inplace_avx2, PcgMatrix,
};

const VISION_MAGIC: &[u8; 8] = b"RBCQ1\0\0\0";
const LN_EPS: f32 = 1e-6;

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
        return Err(format!("expected F32 block, got {kind}"));
    }
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let n = rows * cols;
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(n);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

fn read_cq_after_kind<R: Read>(r: &mut R, bits: CqBits) -> Result<CqMatrix, String> {
    let rows = read_u32(r)? as usize;
    let cols = read_u32(r)? as usize;
    let gpr = (cols + CQ_GROUP_SIZE - 1) / CQ_GROUP_SIZE;
    let total_groups = rows * gpr;
    let mut norms_raw = vec![0u8; total_groups * 2];
    r.read_exact(&mut norms_raw).map_err(|e| e.to_string())?;
    let mut norms = Vec::with_capacity(total_groups);
    for c in norms_raw.chunks_exact(2) {
        norms.push(u16::from_le_bytes([c[0], c[1]]));
    }
    let packed_len = total_groups * bits.packed_group_bytes();
    let mut packed = vec![0u8; packed_len];
    r.read_exact(&mut packed).map_err(|e| e.to_string())?;
    Ok(CqMatrix { rows, cols, groups_per_row: gpr, bits, norms, packed })
}

/// A weight matrix in either the compressed CQ format or plain F32.
///
/// The CQ file is the production format; F32 exists so the Rust tower can be
/// run on the exact torch weights and compared with the Python reference
/// without quantization in the way.
enum VisionMat {
    Cq(PcgMatrix),
    Dense { data: Vec<f32>, rows: usize, cols: usize },
}

impl VisionMat {
    fn matmul_batch(&self, x: &[f32], n: usize, out: &mut [f32]) {
        match self {
            VisionMat::Cq(m) => m.matmul_batch(x, n, out),
            VisionMat::Dense { data, rows, cols } => {
                for t in 0..n {
                    let xr = &x[t * cols..(t + 1) * cols];
                    let out_row = &mut out[t * rows..(t + 1) * rows];
                    for r in 0..*rows {
                        let wr = &data[r * cols..(r + 1) * cols];
                        out_row[r] = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                    }
                }
            }
        }
    }

    fn row(&self, i: usize, out: &mut [f32]) {
        match self {
            VisionMat::Cq(m) => m.dequantize_row(i, out),
            VisionMat::Dense { data, cols, .. } => {
                out[..*cols].copy_from_slice(&data[i * cols..(i + 1) * cols]);
            }
        }
    }

    fn cols(&self) -> usize {
        match self {
            VisionMat::Cq(m) => m.cols,
            VisionMat::Dense { cols, .. } => *cols,
        }
    }
}

fn read_mat<R: Read>(r: &mut R) -> Result<VisionMat, String> {
    let kind = read_u8(r)?;
    if kind == 0 {
        let rows = read_u32(r)? as usize;
        let cols = read_u32(r)? as usize;
        let n = rows * cols;
        let mut raw = vec![0u8; n * 4];
        r.read_exact(&mut raw).map_err(|e| e.to_string())?;
        let mut data = Vec::with_capacity(n);
        for c in raw.chunks_exact(4) {
            data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        return Ok(VisionMat::Dense { data, rows, cols });
    }
    let bits = match kind {
        1 => CqBits::Two,
        2 => CqBits::Three,
        3 => CqBits::Four,
        _ => return Err(format!("unexpected CQ kind {kind}")),
    };
    Ok(VisionMat::Cq(PcgMatrix::from_cq(&read_cq_after_kind(r, bits)?)))
}

fn json_usize(json: &str, key: &str) -> Result<usize, String> {
    let pat = format!("\"{key}\":");
    let start = json.find(&pat).ok_or_else(|| format!("missing header key {key}"))?
        + pat.len();
    let rest = json[start..].trim_start();
    let end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse::<usize>().map_err(|e| format!("bad {key}: {e}"))
}

struct VisionLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q: VisionMat,
    k: VisionMat,
    v: VisionMat,
    o: VisionMat,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    o_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc1: VisionMat,
    fc1_b: Vec<f32>,
    fc2: VisionMat,
    fc2_b: Vec<f32>,
}

struct VisionHead {
    probe: Vec<f32>,
    in_proj: VisionMat,
    in_bias: Vec<f32>,
    out_proj: VisionMat,
    out_bias: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    fc1: VisionMat,
    fc1_b: Vec<f32>,
    fc2: VisionMat,
    fc2_b: Vec<f32>,
}

pub struct VisionCq {
    hidden: usize,
    intermediate: usize,
    heads: usize,
    patch: usize,
    image: usize,
    patch_w: VisionMat,
    patch_b: Vec<f32>,
    pos: VisionMat,
    layers: Vec<VisionLayer>,
    post_ln_w: Vec<f32>,
    post_ln_b: Vec<f32>,
    head: VisionHead,
}

impl VisionCq {
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref()).map_err(|e| e.to_string())?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != VISION_MAGIC {
            return Err("not an RBCQ1 vision file".into());
        }
        let hlen = read_u32(&mut r)? as usize;
        let mut hbuf = vec![0u8; hlen];
        r.read_exact(&mut hbuf).map_err(|e| e.to_string())?;
        let hdr = std::str::from_utf8(&hbuf).map_err(|e| e.to_string())?;
        if json_usize(hdr, "arch_siglip_vision").unwrap_or(0) != 1 {
            return Err("not a SigLIP vision file".into());
        }
        let hidden = json_usize(hdr, "hidden_size")?;
        let intermediate = json_usize(hdr, "intermediate_size")?;
        let layers_n = json_usize(hdr, "num_hidden_layers")?;
        let heads = json_usize(hdr, "num_attention_heads")?;
        let patch = json_usize(hdr, "patch_size")?;
        let image = json_usize(hdr, "image_size")?;

        let patch_w = read_mat(&mut r)?;
        let patch_b = read_f32_vec(&mut r)?;
        let pos = read_mat(&mut r)?;

        let mut layers = Vec::with_capacity(layers_n);
        for _ in 0..layers_n {
            let ln1_w = read_f32_vec(&mut r)?;
            let ln1_b = read_f32_vec(&mut r)?;
            let q = read_mat(&mut r)?;
            let q_b = read_f32_vec(&mut r)?;
            let k = read_mat(&mut r)?;
            let k_b = read_f32_vec(&mut r)?;
            let v = read_mat(&mut r)?;
            let v_b = read_f32_vec(&mut r)?;
            let o = read_mat(&mut r)?;
            let o_b = read_f32_vec(&mut r)?;
            let ln2_w = read_f32_vec(&mut r)?;
            let ln2_b = read_f32_vec(&mut r)?;
            let fc1 = read_mat(&mut r)?;
            let fc1_b = read_f32_vec(&mut r)?;
            let fc2 = read_mat(&mut r)?;
            let fc2_b = read_f32_vec(&mut r)?;
            layers.push(VisionLayer {
                ln1_w, ln1_b, q, k, v, o, q_b, k_b, v_b, o_b,
                ln2_w, ln2_b, fc1, fc1_b, fc2, fc2_b,
            });
        }
        let post_ln_w = read_f32_vec(&mut r)?;
        let post_ln_b = read_f32_vec(&mut r)?;

        let probe = read_f32_vec(&mut r)?;
        let in_proj = read_mat(&mut r)?;
        let in_bias = read_f32_vec(&mut r)?;
        let out_proj = read_mat(&mut r)?;
        let out_bias = read_f32_vec(&mut r)?;
        let ln_w = read_f32_vec(&mut r)?;
        let ln_b = read_f32_vec(&mut r)?;
        let fc1 = read_mat(&mut r)?;
        let fc1_b = read_f32_vec(&mut r)?;
        let fc2 = read_mat(&mut r)?;
        let fc2_b = read_f32_vec(&mut r)?;
        let head = VisionHead {
            probe, in_proj, in_bias, out_proj, out_bias, ln_w, ln_b,
            fc1, fc1_b, fc2, fc2_b,
        };
        Ok(Self {
            hidden, intermediate, heads, patch, image,
            patch_w, patch_b, pos, layers, post_ln_w, post_ln_b, head,
        })
    }

    pub fn dim(&self) -> usize {
        self.hidden
    }

    fn layer_norm(&self, x: &[f32], rows: usize, w: &[f32], b: &[f32], out: &mut [f32]) {
        let d = self.hidden;
        for r in 0..rows {
            let src = &x[r * d..(r + 1) * d];
            let mean = src.iter().sum::<f32>() / d as f32;
            let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = 1.0 / (var + LN_EPS).sqrt();
            let dst = &mut out[r * d..(r + 1) * d];
            for i in 0..d {
                dst[i] = (src[i] - mean) * inv * w[i] + b[i];
            }
        }
    }

    fn gelu_inplace(&self, x: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe { self.gelu_avx2(x) };
            return;
        }
        for v in x.iter_mut() {
            let x0 = *v;
            *v = 0.5 * x0 * (1.0 + (0.7978845608 * (x0 + 0.044715 * x0 * x0 * x0)).tanh());
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gelu_avx2(&self, x: &mut [f32]) {
        use std::arch::x86_64::*;
        let c0 = _mm256_set1_ps(0.7978845608);
        let c1 = _mm256_set1_ps(0.044715);
        let half = _mm256_set1_ps(0.5);
        let one = _mm256_set1_ps(1.0);
        let lo = _mm256_set1_ps(-40.0);
        let hi = _mm256_set1_ps(40.0);
        let mut i = 0usize;
        while i + 8 <= x.len() {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            let v3 = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
            let z = _mm256_mul_ps(c0, _mm256_fmadd_ps(c1, v3, v));
            let z = _mm256_min_ps(_mm256_max_ps(z, lo), hi);
            let e = exp_ps_avx2(_mm256_mul_ps(_mm256_set1_ps(2.0), z));
            let t = _mm256_div_ps(_mm256_sub_ps(e, one), _mm256_add_ps(e, one));
            let y = _mm256_mul_ps(_mm256_mul_ps(half, v), _mm256_add_ps(one, t));
            _mm256_storeu_ps(x.as_mut_ptr().add(i), y);
            i += 8;
        }
        while i < x.len() {
            let x0 = x[i];
            x[i] = 0.5 * x0 * (1.0 + (0.7978845608 * (x0 + 0.044715 * x0 * x0 * x0)).tanh());
            i += 1;
        }
    }

    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        queries: usize,
        keys: usize,
        out: &mut [f32],
    ) {
        let d = self.hidden;
        let hd = d / self.heads;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut scores = vec![0.0f32; keys];
        #[cfg(target_arch = "x86_64")]
        let avx = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(target_arch = "x86_64"))]
        let avx = false;
        out.fill(0.0);
        for t in 0..queries {
            for h in 0..self.heads {
                let qh = &q[t * d + h * hd..t * d + (h + 1) * hd];
                let mut maxs = f32::NEG_INFINITY;
                for s in 0..keys {
                    let kh = &k[s * d + h * hd..s * d + (h + 1) * hd];
                    let dot = if avx {
                        #[cfg(target_arch = "x86_64")]
                        { unsafe { dot_f32_avx2(qh, kh) } }
                        #[cfg(not(target_arch = "x86_64"))]
                        { 0.0 }
                    } else {
                        qh.iter().zip(kh).map(|(a, b)| a * b).sum()
                    };
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > maxs { maxs = sc; }
                }
                let denom = if avx {
                    #[cfg(target_arch = "x86_64")]
                    { unsafe { softmax_inplace_avx2(&mut scores, maxs) } }
                    #[cfg(not(target_arch = "x86_64"))]
                    { 1.0 }
                } else {
                    let mut d0 = 0.0f32;
                    for sc in scores.iter_mut() {
                        let e = (*sc - maxs).exp();
                        *sc = e;
                        d0 += e;
                    }
                    d0
                };
                let inv = 1.0 / denom.max(1e-12);
                let dst = &mut out[t * d + h * hd..t * d + (h + 1) * hd];
                for s in 0..keys {
                    let w = scores[s] * inv;
                    let vh = &v[s * d + h * hd..s * d + (h + 1) * hd];
                    if avx {
                        #[cfg(target_arch = "x86_64")]
                        unsafe { axpy_f32_avx2(dst, vh, w); }
                    } else {
                        for j in 0..hd { dst[j] += w * vh[j]; }
                    }
                }
            }
        }
    }

    fn add_bias_rows(x: &mut [f32], rows: usize, bias: &[f32]) {
        let d = x.len() / rows;
        for r in 0..rows {
            let row = &mut x[r * d..(r + 1) * d];
            for i in 0..d { row[i] += bias[i]; }
        }
    }

    pub fn encode(&self, pixels: &[f32]) -> Result<Vec<f32>, String> {
        let d = self.hidden;
        let p = self.patch;
        let side = self.image / p;
        let tokens = side * side;
        let patch_dim = 3 * p * p;
        if pixels.len() != 3 * self.image * self.image {
            return Err(format!("pixel length {} != {}", pixels.len(), 3 * self.image * self.image));
        }
        if patch_dim != self.patch_w.cols() {
            return Err("patch dimension mismatch".into());
        }
        let mut px_batch = vec![0.0f32; tokens * patch_dim];
        for py in 0..side {
            for px in 0..side {
                let tok = py * side + px;
                let dst = &mut px_batch[tok * patch_dim..(tok + 1) * patch_dim];
                let mut o = 0usize;
                for c in 0..3 {
                    for ky in 0..p {
                        for kx in 0..p {
                            let y = py * p + ky;
                            let x = px * p + kx;
                            dst[o] = pixels[(c * self.image + y) * self.image + x];
                            o += 1;
                        }
                    }
                }
            }
        }
        let mut h = vec![0.0f32; tokens * d];
        self.patch_w.matmul_batch(&px_batch, tokens, &mut h);
        Self::add_bias_rows(&mut h, tokens, &self.patch_b);
        let mut pos_row = vec![0.0f32; d];
        for t in 0..tokens {
            self.pos.row(t, &mut pos_row);
            for i in 0..d { h[t * d + i] += pos_row[i]; }
        }
        let mut ln = vec![0.0f32; tokens * d];
        let mut q = vec![0.0f32; tokens * d];
        let mut k = vec![0.0f32; tokens * d];
        let mut v = vec![0.0f32; tokens * d];
        let mut attn = vec![0.0f32; tokens * d];
        let mut proj = vec![0.0f32; tokens * d];
        let mut mlp = vec![0.0f32; tokens * self.intermediate];
        for layer in &self.layers {
            self.layer_norm(&h, tokens, &layer.ln1_w, &layer.ln1_b, &mut ln);
            layer.q.matmul_batch(&ln, tokens, &mut q);
            layer.k.matmul_batch(&ln, tokens, &mut k);
            layer.v.matmul_batch(&ln, tokens, &mut v);
            Self::add_bias_rows(&mut q, tokens, &layer.q_b);
            Self::add_bias_rows(&mut k, tokens, &layer.k_b);
            Self::add_bias_rows(&mut v, tokens, &layer.v_b);
            self.attention(&q, &k, &v, tokens, tokens, &mut attn);
            layer.o.matmul_batch(&attn, tokens, &mut proj);
            Self::add_bias_rows(&mut proj, tokens, &layer.o_b);
            for i in 0..h.len() { h[i] += proj[i]; }

            self.layer_norm(&h, tokens, &layer.ln2_w, &layer.ln2_b, &mut ln);
            layer.fc1.matmul_batch(&ln, tokens, &mut mlp);
            Self::add_bias_rows(&mut mlp, tokens, &layer.fc1_b);
            self.gelu_inplace(&mut mlp);
            layer.fc2.matmul_batch(&mlp, tokens, &mut proj);
            Self::add_bias_rows(&mut proj, tokens, &layer.fc2_b);
            for i in 0..h.len() { h[i] += proj[i]; }
        }
        self.layer_norm(&h, tokens, &self.post_ln_w, &self.post_ln_b, &mut proj);
        // Head: MAP attention with one probe over the token states.
        let head = &self.head;
        let mut x = vec![0.0f32; (tokens + 1) * d];
        x[..d].copy_from_slice(&head.probe[..d]);
        x[d..].copy_from_slice(&proj);
        let mut in_out = vec![0.0f32; (tokens + 1) * 3 * d];
        head.in_proj.matmul_batch(&x, tokens + 1, &mut in_out);
        Self::add_bias_rows(&mut in_out, tokens + 1, &head.in_bias);
        let q_probe = &in_out[..d];
        let mut kk = vec![0.0f32; tokens * d];
        let mut vv = vec![0.0f32; tokens * d];
        for t in 0..tokens {
            let src = &in_out[(t + 1) * 3 * d..(t + 2) * 3 * d];
            kk[t * d..(t + 1) * d].copy_from_slice(&src[d..2 * d]);
            vv[t * d..(t + 1) * d].copy_from_slice(&src[2 * d..3 * d]);
        }
        let mut ha = vec![0.0f32; d];
        self.attention(q_probe, &kk, &vv, 1, tokens, &mut ha);
        let mut ho = vec![0.0f32; d];
        head.out_proj.matmul_batch(&ha, 1, &mut ho);
        for i in 0..d { ho[i] += head.out_bias[i] + head.probe[i]; }
        let mut hln = vec![0.0f32; d];
        self.layer_norm(&ho, 1, &head.ln_w, &head.ln_b, &mut hln);
        let mut hmlp = vec![0.0f32; self.intermediate];
        head.fc1.matmul_batch(&hln, 1, &mut hmlp);
        for i in 0..hmlp.len() { hmlp[i] += head.fc1_b[i]; }
        self.gelu_inplace(&mut hmlp);
        let mut hout = vec![0.0f32; d];
        head.fc2.matmul_batch(&hmlp, 1, &mut hout);
        for i in 0..d { ho[i] += hout[i] + head.fc2_b[i]; }
        Ok(ho)
    }
}
