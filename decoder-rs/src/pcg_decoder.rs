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
use std::collections::HashSet;
use std::sync::OnceLock;

use crate::cq::{f16_to_f32, f32_to_f16, CqBits, CqMatrix, CQ_GROUP_SIZE};

const RBCQ_PCG_MAGIC: &[u8; 8] = b"RBCQPCG1";
const RMS_EPS: f32 = 1e-6;
const ROPE_BASE: f32 = 10000.0;

#[inline]
fn mv(mat: &PcgMatrix, x_rot: &[f32], out: &mut [f32]) {
    mat.matvec_prerotated(x_rot, out);
}

fn par_min_rows() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("RB_PCG_PAR_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10_000)
    })
}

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

/// PCG matrix cached as dequantized f16 after load.
///
/// The on-disk model stays CQ4/CQ3 (~6 MiB); the hot working set is 2 bytes per
/// weight, which fits this CPU's L3 and removes codebook unpacking from the
/// per-token path.  CQ remains the source of truth and the export format.
pub(crate) struct PcgMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    data: Vec<u16>,
    data32: Option<Vec<f32>>,
    q8: Option<Vec<i8>>,
    q8_scale: Option<Vec<f32>>,
    q8_sum: Option<Vec<i32>>,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn f16_dot_avx2(row: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 32 <= x.len() {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(j) as *const __m128i));
        let x0 = _mm256_loadu_ps(x.as_ptr().add(j));
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(j + 8) as *const __m128i));
        let x1 = _mm256_loadu_ps(x.as_ptr().add(j + 8));
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
        let w2 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(j + 16) as *const __m128i));
        let x2 = _mm256_loadu_ps(x.as_ptr().add(j + 16));
        acc2 = _mm256_fmadd_ps(w2, x2, acc2);
        let w3 = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(j + 24) as *const __m128i));
        let x3 = _mm256_loadu_ps(x.as_ptr().add(j + 24));
        acc3 = _mm256_fmadd_ps(w3, x3, acc3);
        j += 32;
    }
    while j + 8 <= x.len() {
        let w = _mm256_cvtph_ps(_mm_loadu_si128(row.as_ptr().add(j) as *const __m128i));
        let xv = _mm256_loadu_ps(x.as_ptr().add(j));
        acc0 = _mm256_fmadd_ps(w, xv, acc0);
        j += 8;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let hi = _mm256_extractf128_ps(acc, 1);
    let lo = _mm256_castps256_ps128(acc);
    let s = _mm_add_ps(lo, hi);
    let sh = _mm_hadd_ps(s, s);
    let sh2 = _mm_hadd_ps(sh, sh);
    let mut out = _mm_cvtss_f32(sh2);
    while j < x.len() {
        out += f16_to_f32(row[j]) * x[j];
        j += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn f32_dot_avx2(row: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 32 <= x.len() {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row.as_ptr().add(j)), _mm256_loadu_ps(x.as_ptr().add(j)), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(row.as_ptr().add(j + 8)), _mm256_loadu_ps(x.as_ptr().add(j + 8)), a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(row.as_ptr().add(j + 16)), _mm256_loadu_ps(x.as_ptr().add(j + 16)), a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(row.as_ptr().add(j + 24)), _mm256_loadu_ps(x.as_ptr().add(j + 24)), a3);
        j += 32;
    }
    while j + 8 <= x.len() {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(row.as_ptr().add(j)), _mm256_loadu_ps(x.as_ptr().add(j)), a0);
        j += 8;
    }
    let acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut out = _mm_cvtss_f32(s);
    while j < x.len() {
        out += row[j] * x[j];
        j += 1;
    }
    out
}

#[inline]
fn f16_dot(row: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            return unsafe { f16_dot_avx2(row, x) };
        }
    }
    let mut acc = 0.0f32;
    for (w, v) in row.iter().zip(x.iter()) {
        acc += f16_to_f32(*w) * *v;
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_avx2(row: &[i8], xq: &[u8]) -> i32 {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut j = 0usize;
    while j + 32 <= row.len() {
        let xv = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
        let wv = _mm256_loadu_si256(row.as_ptr().add(j) as *const __m256i);
        let prod = _mm256_maddubs_epi16(xv, wv);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod, ones));
        j += 32;
    }
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256(acc, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    let mut out = _mm_cvtsi128_si32(s);
    while j < row.len() {
        out += (xq[j] as i32) * (row[j] as i32);
        j += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_2rows_avx2(r0: &[i8], r1: &[i8], xq: &[u8]) -> [i32; 2] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_si256();
    let mut b0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut b1 = _mm256_setzero_si256();
    let mut j = 0usize;
    while j + 64 <= xq.len() {
        let x0 = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq.as_ptr().add(j + 32) as *const __m256i);
        let w00 = _mm256_loadu_si256(r0.as_ptr().add(j) as *const __m256i);
        let w01 = _mm256_loadu_si256(r0.as_ptr().add(j + 32) as *const __m256i);
        let w10 = _mm256_loadu_si256(r1.as_ptr().add(j) as *const __m256i);
        let w11 = _mm256_loadu_si256(r1.as_ptr().add(j + 32) as *const __m256i);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w00), ones));
        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w01), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w10), ones));
        b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w11), ones));
        j += 64;
    }
    while j + 32 <= xq.len() {
        let x = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
        let w0 = _mm256_loadu_si256(r0.as_ptr().add(j) as *const __m256i);
        let w1 = _mm256_loadu_si256(r1.as_ptr().add(j) as *const __m256i);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), ones));
        j += 32;
    }
    let hsum = |v: __m256i| -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_hadd_epi32(s, s);
        let s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(s)
    };
    let mut out0 = hsum(_mm256_add_epi32(a0, b0));
    let mut out1 = hsum(_mm256_add_epi32(a1, b1));
    while j < xq.len() {
        out0 += (xq[j] as i32) * (r0[j] as i32);
        out1 += (xq[j] as i32) * (r1[j] as i32);
        j += 1;
    }
    [out0, out1]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_u8_i8_4rows_avx2(
    r0: &[i8], r1: &[i8], r2: &[i8], r3: &[i8], xq: &[u8],
) -> [i32; 4] {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_si256();
    let mut a1 = _mm256_setzero_si256();
    let mut a2 = _mm256_setzero_si256();
    let mut a3 = _mm256_setzero_si256();
    let mut b0 = _mm256_setzero_si256();
    let mut b1 = _mm256_setzero_si256();
    let mut b2 = _mm256_setzero_si256();
    let mut b3 = _mm256_setzero_si256();
    let mut j = 0usize;
    while j + 64 <= xq.len() {
        let x0 = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
        let x1 = _mm256_loadu_si256(xq.as_ptr().add(j + 32) as *const __m256i);
        let w00 = _mm256_loadu_si256(r0.as_ptr().add(j) as *const __m256i);
        let w01 = _mm256_loadu_si256(r0.as_ptr().add(j + 32) as *const __m256i);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w00), ones));
        b0 = _mm256_add_epi32(b0, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w01), ones));
        let w10 = _mm256_loadu_si256(r1.as_ptr().add(j) as *const __m256i);
        let w11 = _mm256_loadu_si256(r1.as_ptr().add(j + 32) as *const __m256i);
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w10), ones));
        b1 = _mm256_add_epi32(b1, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w11), ones));
        let w20 = _mm256_loadu_si256(r2.as_ptr().add(j) as *const __m256i);
        let w21 = _mm256_loadu_si256(r2.as_ptr().add(j + 32) as *const __m256i);
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w20), ones));
        b2 = _mm256_add_epi32(b2, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w21), ones));
        let w30 = _mm256_loadu_si256(r3.as_ptr().add(j) as *const __m256i);
        let w31 = _mm256_loadu_si256(r3.as_ptr().add(j + 32) as *const __m256i);
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x0, w30), ones));
        b3 = _mm256_add_epi32(b3, _mm256_madd_epi16(_mm256_maddubs_epi16(x1, w31), ones));
        j += 64;
    }
    while j + 32 <= xq.len() {
        let x = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
        let w0 = _mm256_loadu_si256(r0.as_ptr().add(j) as *const __m256i);
        let w1 = _mm256_loadu_si256(r1.as_ptr().add(j) as *const __m256i);
        let w2 = _mm256_loadu_si256(r2.as_ptr().add(j) as *const __m256i);
        let w3 = _mm256_loadu_si256(r3.as_ptr().add(j) as *const __m256i);
        a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w0), ones));
        a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w1), ones));
        a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w2), ones));
        a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(x, w3), ones));
        j += 32;
    }
    let hsum = |v: __m256i| -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_hadd_epi32(s, s);
        let s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(s)
    };
    let mut out = [
        hsum(_mm256_add_epi32(a0, b0)),
        hsum(_mm256_add_epi32(a1, b1)),
        hsum(_mm256_add_epi32(a2, b2)),
        hsum(_mm256_add_epi32(a3, b3)),
    ];
    while j < xq.len() {
        let x = xq[j] as i32;
        out[0] += x * (r0[j] as i32);
        out[1] += x * (r1[j] as i32);
        out[2] += x * (r2[j] as i32);
        out[3] += x * (r3[j] as i32);
        j += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(dead_code)]
unsafe fn matvec_int8_avx2(
    data: &[i8],
    cols: usize,
    xq: &[u8],
    scales: &[f32],
    sums: &[i32],
    row_offset: usize,
    out: &mut [f32],
    xscale: f32,
) {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi16(1);
    for (rr, o) in out.iter_mut().enumerate() {
        let r = row_offset + rr;
        let row = &data[r * cols..(r + 1) * cols];
        let mut acc = _mm256_setzero_si256();
        let mut j = 0usize;
        while j + 32 <= cols {
            let xv = _mm256_loadu_si256(xq.as_ptr().add(j) as *const __m256i);
            let wv = _mm256_loadu_si256(row.as_ptr().add(j) as *const __m256i);
            let prod = _mm256_maddubs_epi16(xv, wv);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod, ones));
            j += 32;
        }
        let lo = _mm256_castsi256_si128(acc);
        let hi = _mm256_extracti128_si256(acc, 1);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_hadd_epi32(s, s);
        let s = _mm_hadd_epi32(s, s);
        let mut dot = _mm_cvtsi128_si32(s);
        while j < cols {
            dot += (xq[j] as i32) * (row[j] as i32);
            j += 1;
        }
        let corr = dot - 128 * sums[r];
        *o = xscale * scales[r] * corr as f32;
    }
}

#[inline]
fn quantize_activation(x: &[f32]) -> (Vec<u8>, f32) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { quantize_activation_avx2(x) };
    }
    let max_abs = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let mut q = Vec::with_capacity(x.len());
    for &v in x {
        q.push(((v / scale).round() + 128.0).clamp(0.0, 255.0) as u8);
    }
    (q, scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn quantize_activation_avx2(x: &[f32]) -> (Vec<u8>, f32) {
    use std::arch::x86_64::*;
    let mut maxv = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= x.len() {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        maxv = _mm256_max_ps(maxv, _mm256_andnot_ps(_mm256_set1_ps(-0.0), v));
        i += 8;
    }
    let mut vals = [0.0f32; 8];
    _mm256_storeu_ps(vals.as_mut_ptr(), maxv);
    let mut max_abs = vals.iter().fold(0.0f32, |m, v| m.max(*v));
    while i < x.len() {
        max_abs = max_abs.max(x[i].abs());
        i += 1;
    }
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let inv = 1.0 / scale;
    let mut q = Vec::with_capacity(x.len());
    let zero = _mm256_setzero_si256();
    let maxu = _mm256_set1_epi32(255);
    i = 0;
    while i + 8 <= x.len() {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let scaled = _mm256_fmadd_ps(v, _mm256_set1_ps(inv), _mm256_set1_ps(128.0));
        let iv = _mm256_cvtps_epi32(scaled);
        let iv = _mm256_max_epi32(zero, _mm256_min_epi32(maxu, iv));
        let lo = _mm256_castsi256_si128(iv);
        let hi = _mm256_extracti128_si256(iv, 1);
        let p16 = _mm_packs_epi32(lo, hi);
        let p8 = _mm_packus_epi16(p16, p16);
        let mut bytes = [0u8; 16];
        _mm_storeu_si128(bytes.as_mut_ptr() as *mut __m128i, p8);
        q.extend_from_slice(&bytes[..8]);
        i += 8;
    }
    while i < x.len() {
        q.push(((x[i] / scale).round() + 128.0).clamp(0.0, 255.0) as u8);
        i += 1;
    }
    (q, scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    // Clamp below -80 so the bit-built scale stays a normal float; exp(-80)
    // is far below the softmax noise floor for this model.
    let x = _mm256_max_ps(x, _mm256_set1_ps(-80.0));
    let log2e = _mm256_set1_ps(1.4426950408889634);
    let ln2_hi = _mm256_set1_ps(0.693145751953125);
    let ln2_lo = _mm256_set1_ps(1.428606765330187e-6);
    let n_i = _mm256_cvtps_epi32(_mm256_mul_ps(x, log2e));
    let n = _mm256_cvtepi32_ps(n_i);
    let r = _mm256_sub_ps(_mm256_sub_ps(x, _mm256_mul_ps(n, ln2_hi)),
                          _mm256_mul_ps(n, ln2_lo));
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 720.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let scale = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(n_i, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn softmax_inplace_avx2(logits: &mut [f32], max_logit: f32) -> f32 {
    use std::arch::x86_64::*;
    let mut sumv = _mm256_setzero_ps();
    let maxv = _mm256_set1_ps(max_logit);
    for chunk in logits.chunks_exact_mut(8) {
        let xv = _mm256_loadu_ps(chunk.as_ptr());
        let e = exp_ps_avx2(_mm256_sub_ps(xv, maxv));
        _mm256_storeu_ps(chunk.as_mut_ptr(), e);
        sumv = _mm256_add_ps(sumv, e);
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(sumv),
                       _mm256_extractf128_ps(sumv, 1));
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut denom = _mm_cvtss_f32(s);
    for v in logits.chunks_exact_mut(8).into_remainder() {
        let e = (*v - max_logit).exp();
        *v = e;
        denom += e;
    }
    denom
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= a.len() {
        acc = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            acc,
        );
        i += 8;
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut out = _mm_cvtss_f32(s);
    while i < a.len() {
        out += a[i] * b[i];
        i += 1;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let wv = _mm256_set1_ps(w);
    let mut i = 0usize;
    while i + 8 <= dst.len() {
        let d = _mm256_loadu_ps(dst.as_ptr().add(i));
        let s = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(wv, s, d));
        i += 8;
    }
    while i < dst.len() {
        dst[i] += w * src[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn argmax_mix_avx2(logits: &[f32], copy_mass: &[f32], a: f32) -> (usize, f32) {
    use std::arch::x86_64::*;
    let n = logits.len();
    let mut i = 0usize;
    let mut best_v = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut best_i = _mm256_setzero_si256();
    let av = _mm256_set1_ps(a);
    while i + 8 <= n {
        let lv = _mm256_loadu_ps(logits.as_ptr().add(i));
        let cv = _mm256_loadu_ps(copy_mass.as_ptr().add(i));
        let pv = _mm256_fmadd_ps(lv, av, cv);
        let mask = _mm256_cmp_ps(pv, best_v, _CMP_GT_OQ);
        best_v = _mm256_blendv_ps(best_v, pv, mask);
        let idx = _mm256_setr_epi32(i as i32, (i + 1) as i32, (i + 2) as i32,
                                    (i + 3) as i32, (i + 4) as i32, (i + 5) as i32,
                                    (i + 6) as i32, (i + 7) as i32);
        best_i = _mm256_blendv_epi8(best_i, idx, _mm256_castps_si256(mask));
        i += 8;
    }
    let mut vals = [0.0f32; 8];
    let mut idxs = [0i32; 8];
    _mm256_storeu_ps(vals.as_mut_ptr(), best_v);
    _mm256_storeu_si256(idxs.as_mut_ptr() as *mut __m256i, best_i);
    let mut bi = idxs[0] as usize;
    let mut bv = vals[0];
    for lane in 1..8 {
        if vals[lane] > bv {
            bv = vals[lane];
            bi = idxs[lane] as usize;
        }
    }
    while i < n {
        let pv = logits[i] * a + copy_mass[i];
        if pv > bv {
            bv = pv;
            bi = i;
        }
        i += 1;
    }
    (bi, bv)
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_f16c() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(dead_code)]
unsafe fn f16_dot4_avx2(
    r0: &[u16],
    r1: &[u16],
    r2: &[u16],
    r3: &[u16],
    x: &[f32],
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut j = 0usize;
    while j + 8 <= x.len() {
        let xv = _mm256_loadu_ps(x.as_ptr().add(j));
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(r0.as_ptr().add(j) as *const __m128i));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(r1.as_ptr().add(j) as *const __m128i));
        let w2 = _mm256_cvtph_ps(_mm_loadu_si128(r2.as_ptr().add(j) as *const __m128i));
        let w3 = _mm256_cvtph_ps(_mm_loadu_si128(r3.as_ptr().add(j) as *const __m128i));
        a0 = _mm256_fmadd_ps(w0, xv, a0);
        a1 = _mm256_fmadd_ps(w1, xv, a1);
        a2 = _mm256_fmadd_ps(w2, xv, a2);
        a3 = _mm256_fmadd_ps(w3, xv, a3);
        j += 8;
    }
    let hsum = |v: __m256| -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    };
    let mut res = [hsum(a0), hsum(a1), hsum(a2), hsum(a3)];
    while j < x.len() {
        let xv = x[j];
        res[0] += f16_to_f32(r0[j]) * xv;
        res[1] += f16_to_f32(r1[j]) * xv;
        res[2] += f16_to_f32(r2[j]) * xv;
        res[3] += f16_to_f32(r3[j]) * xv;
        j += 1;
    }
    res
}

impl PcgMatrix {
    pub(crate) fn from_cq(cq: &CqMatrix) -> Self {
        let mut row = vec![0.0f32; cq.cols];
        let mut data = Vec::with_capacity(cq.rows * cq.cols);
        let data32 = None;
        let want_q8 = std::env::var("RB_PCG_INT8")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let mut q8 = want_q8.then(|| Vec::with_capacity(cq.rows * cq.cols));
        let mut q8_scale = want_q8.then(|| Vec::with_capacity(cq.rows));
        let mut q8_sum = want_q8.then(|| Vec::with_capacity(cq.rows));
        for r in 0..cq.rows {
            cq.dequantize_row(r, &mut row);
            for &v in &row {
                data.push(f32_to_f16(v));
            }
            if let Some(q) = q8.as_mut() {
                let max_abs = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
                let mut sum = 0i32;
                for &v in &row {
                    let qi = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    q.push(qi);
                    sum += qi as i32;
                }
                q8_scale.as_mut().unwrap().push(scale);
                q8_sum.as_mut().unwrap().push(sum);
            }
        }
        Self {
            rows: cq.rows,
            cols: cq.cols,
            data,
            data32,
            q8,
            q8_scale,
            q8_sum,
        }
    }

    /// Identity for the f16 path; the call sites already share one rotation
    /// buffer across projections of the same activation.
    pub(crate) fn rotate_input(&self, x: &[f32], out: &mut Vec<f32>) {
        out.clear();
        out.extend_from_slice(x);
    }

    pub(crate) fn matvec_prerotated(&self, x: &[f32], out: &mut [f32]) {
        self.matvec(x, out);
    }

    pub(crate) fn matvec(&self, x: &[f32], out: &mut [f32]) {
        assert_eq!(out.len(), self.rows);
        if self.rows >= par_min_rows() {
            self.matvec_parallel(x, out);
        } else {
            self.matvec_rows(x, out, 0);
        }
    }

    fn matvec_rows(&self, x: &[f32], out: &mut [f32], row_offset: usize) {
        if let (Some(q8), Some(scales), Some(sums)) = (&self.q8, &self.q8_scale, &self.q8_sum) {
            let (xq, xscale) = quantize_activation(x);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let mut rr = 0usize;
                while rr + 4 <= out.len() {
                    let r0 = row_offset + rr;
                    let r1 = r0 + 1;
                    let r2 = r0 + 2;
                    let r3 = r0 + 3;
                    let row0 = &q8[r0 * self.cols..(r0 + 1) * self.cols];
                    let row1 = &q8[r1 * self.cols..(r1 + 1) * self.cols];
                    let row2 = &q8[r2 * self.cols..(r2 + 1) * self.cols];
                    let row3 = &q8[r3 * self.cols..(r3 + 1) * self.cols];
                    let d = unsafe { dot_u8_i8_4rows_avx2(row0, row1, row2, row3, &xq) };
                    out[rr] = xscale * scales[r0] * (d[0] - 128 * sums[r0]) as f32;
                    out[rr + 1] = xscale * scales[r1] * (d[1] - 128 * sums[r1]) as f32;
                    out[rr + 2] = xscale * scales[r2] * (d[2] - 128 * sums[r2]) as f32;
                    out[rr + 3] = xscale * scales[r3] * (d[3] - 128 * sums[r3]) as f32;
                    rr += 4;
                }
                while rr + 2 <= out.len() {
                    let r0 = row_offset + rr;
                    let r1 = r0 + 1;
                    let row0 = &q8[r0 * self.cols..(r0 + 1) * self.cols];
                    let row1 = &q8[r1 * self.cols..(r1 + 1) * self.cols];
                    let d = unsafe { dot_u8_i8_2rows_avx2(row0, row1, &xq) };
                    out[rr] = xscale * scales[r0] * (d[0] - 128 * sums[r0]) as f32;
                    out[rr + 1] = xscale * scales[r1] * (d[1] - 128 * sums[r1]) as f32;
                    rr += 2;
                }
                if rr < out.len() {
                    let r = row_offset + rr;
                    let row = &q8[r * self.cols..(r + 1) * self.cols];
                    let dot = unsafe { dot_u8_i8_avx2(row, &xq) };
                    out[rr] = xscale * scales[r] * (dot - 128 * sums[r]) as f32;
                }
                return;
            }
            for (rr, o) in out.iter_mut().enumerate() {
                let r = row_offset + rr;
                let row = &q8[r * self.cols..(r + 1) * self.cols];
                let mut dot = 0i32;
                for (a, b) in row.iter().zip(xq.iter()) {
                    dot += (*a as i32) * (*b as i32);
                }
                *o = xscale * scales[r] * (dot - 128 * sums[r]) as f32;
            }
            return;
        }
        if let Some(data32) = &self.data32 {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                for (rr, o) in out.iter_mut().enumerate() {
                    let r = row_offset + rr;
                    let row = &data32[r * self.cols..(r + 1) * self.cols];
                    *o = unsafe { f32_dot_avx2(row, x) };
                }
                return;
            }
            for (rr, o) in out.iter_mut().enumerate() {
                let r = row_offset + rr;
                let row = &data32[r * self.cols..(r + 1) * self.cols];
                *o = row.iter().zip(x).map(|(a, b)| a * b).sum();
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_f16c() {
            for (rr, o) in out.iter_mut().enumerate() {
                let r = row_offset + rr;
                let row = &self.data[r * self.cols..(r + 1) * self.cols];
                *o = unsafe { f16_dot_avx2(row, x) };
            }
            return;
        }
        for (rr, o) in out.iter_mut().enumerate() {
            let r = row_offset + rr;
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            *o = f16_dot(row, x);
        }
    }

    pub(crate) fn matvec_parallel(&self, x: &[f32], out: &mut [f32]) {
        let pool = crate::cq_encoder::global_pool();
        let n_threads = pool.num_threads().max(1);
        let chunk = ((self.rows + n_threads - 1) / n_threads).max(64);
        let n_chunks = (self.rows + chunk - 1) / chunk;
        if std::env::var_os("RB_PCG_DEBUG").is_some() {
            eprintln!("PCG_DEBUG rows={} threads={} chunk={} chunks={}",
                      self.rows, n_threads, chunk, n_chunks);
        }
        if n_chunks <= 1 {
            self.matvec_rows(x, out, 0);
            return;
        }
        struct OutPtr(*mut f32);
        unsafe impl Send for OutPtr {}
        unsafe impl Sync for OutPtr {}
        impl OutPtr {
            #[inline]
            fn get(&self) -> *mut f32 {
                self.0
            }
        }
        let ptr = OutPtr(out.as_mut_ptr());
        let ptr_ref = &ptr;
        pool.parallel_for(n_chunks, move |ci| {
            let start = ci * chunk;
            let count = chunk.min(self.rows - start);
            let chunk_out = unsafe {
                std::slice::from_raw_parts_mut(ptr_ref.get().add(start), count)
            };
            self.matvec_rows(x, chunk_out, start);
        });
    }

    /// Batched projection: `x_batch` is `[batch, cols]`, `out` is `[batch, rows]`.
    pub(crate) fn matmul_batch(
        &self,
        x_batch: &[f32],
        batch: usize,
        out: &mut [f32],
    ) {
        assert_eq!(x_batch.len(), batch * self.cols);
        assert_eq!(out.len(), batch * self.rows);
        if let (Some(q8), Some(scales), Some(sums)) =
            (&self.q8, &self.q8_scale, &self.q8_sum)
        {
            let xs: Vec<(Vec<u8>, f32)> = (0..batch)
                .map(|b| quantize_activation(&x_batch[b * self.cols..(b + 1) * self.cols]))
                .collect();
            let pool = crate::cq_encoder::global_pool();
            let n_threads = pool.num_threads().max(1);
            let chunk = ((self.rows + n_threads - 1) / n_threads).max(32);
            let n_chunks = (self.rows + chunk - 1) / chunk;
            struct OutPtr(*mut f32);
            unsafe impl Send for OutPtr {}
            unsafe impl Sync for OutPtr {}
            impl OutPtr {
                #[inline]
                fn get(&self) -> *mut f32 {
                    self.0
                }
            }
            let ptr = OutPtr(out.as_mut_ptr());
            let ptr_ref = &ptr;
            pool.parallel_for(n_chunks, move |ci| {
                let start = ci * chunk;
                let count = chunk.min(self.rows - start);
                for r in start..start + count {
                    let row = &q8[r * self.cols..(r + 1) * self.cols];
                    for (b, (xq, xscale)) in xs.iter().enumerate() {
                        let dot = unsafe { dot_u8_i8_avx2(row, xq) };
                        let v = xscale * scales[r] * (dot - 128 * sums[r]) as f32;
                        unsafe {
                            *ptr_ref.get().add(b * self.rows + r) = v;
                        }
                    }
                }
            });
            return;
        }
        for b in 0..batch {
            self.matvec(
                &x_batch[b * self.cols..(b + 1) * self.cols],
                &mut out[b * self.rows..(b + 1) * self.rows],
            );
        }
    }

    pub(crate) fn dequantize_row(&self, row: usize, out: &mut [f32]) {
        let src = &self.data[row * self.cols..(row + 1) * self.cols];
        for (o, &v) in out.iter_mut().zip(src.iter()) {
            *o = f16_to_f32(v);
        }
    }

    fn dot_row(&self, row: usize, x: &[f32]) -> f32 {
        if let (Some(q8), Some(scales), Some(sums)) = (&self.q8, &self.q8_scale, &self.q8_sum) {
            let (xq, xscale) = quantize_activation(x);
            let r = &q8[row * self.cols..(row + 1) * self.cols];
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                let dot = unsafe { dot_u8_i8_avx2(r, &xq) };
                return xscale * scales[row] * (dot - 128 * sums[row]) as f32;
            }
            let mut dot = 0i32;
            for (a, b) in r.iter().zip(xq.iter()) {
                dot += (*a as i32) * (*b as i32);
            }
            return xscale * scales[row] * (dot - 128 * sums[row]) as f32;
        }
        f16_dot(&self.data[row * self.cols..(row + 1) * self.cols], x)
    }

    fn dot_rows(&self, rows: &[u32], x: &[f32], out: &mut [f32]) {
        if let (Some(q8), Some(scales), Some(sums)) = (&self.q8, &self.q8_scale, &self.q8_sum) {
            let (xq, xscale) = quantize_activation(x);
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                for (o, &tid) in out.iter_mut().zip(rows.iter()) {
                    let r = tid as usize;
                    let row = &q8[r * self.cols..(r + 1) * self.cols];
                    let dot = unsafe { dot_u8_i8_avx2(row, &xq) };
                    *o = xscale * scales[r] * (dot - 128 * sums[r]) as f32;
                }
                return;
            }
            for (o, &tid) in out.iter_mut().zip(rows.iter()) {
                let r = tid as usize;
                let row = &q8[r * self.cols..(r + 1) * self.cols];
                let mut dot = 0i32;
                for (a, b) in row.iter().zip(xq.iter()) {
                    dot += (*a as i32) * (*b as i32);
                }
                *o = xscale * scales[r] * (dot - 128 * sums[r]) as f32;
            }
            return;
        }
        for (o, &tid) in out.iter_mut().zip(rows.iter()) {
            *o = self.dot_row(tid as usize, x);
        }
    }

    fn concat(a: &PcgMatrix, b: &PcgMatrix) -> PcgMatrix {
        assert_eq!(a.cols, b.cols);
        let cat = |x: &Option<Vec<u16>>, y: &Option<Vec<u16>>| -> Option<Vec<u16>> {
            match (x, y) {
                (Some(a), Some(b)) => {
                    let mut v = Vec::with_capacity(a.len() + b.len());
                    v.extend_from_slice(a);
                    v.extend_from_slice(b);
                    Some(v)
                }
                _ => None,
            }
        };
        let catf = |x: &Option<Vec<f32>>, y: &Option<Vec<f32>>| -> Option<Vec<f32>> {
            match (x, y) {
                (Some(a), Some(b)) => {
                    let mut v = Vec::with_capacity(a.len() + b.len());
                    v.extend_from_slice(a);
                    v.extend_from_slice(b);
                    Some(v)
                }
                _ => None,
            }
        };
        let cati = |x: &Option<Vec<i8>>, y: &Option<Vec<i8>>| -> Option<Vec<i8>> {
            match (x, y) {
                (Some(a), Some(b)) => {
                    let mut v = Vec::with_capacity(a.len() + b.len());
                    v.extend_from_slice(a);
                    v.extend_from_slice(b);
                    Some(v)
                }
                _ => None,
            }
        };
        let cati32 = |x: &Option<Vec<i32>>, y: &Option<Vec<i32>>| -> Option<Vec<i32>> {
            match (x, y) {
                (Some(a), Some(b)) => {
                    let mut v = Vec::with_capacity(a.len() + b.len());
                    v.extend_from_slice(a);
                    v.extend_from_slice(b);
                    Some(v)
                }
                _ => None,
            }
        };
        let _ = cat;
        PcgMatrix {
            rows: a.rows + b.rows,
            cols: a.cols,
            data: {
                let mut v = Vec::with_capacity(a.data.len() + b.data.len());
                v.extend_from_slice(&a.data);
                v.extend_from_slice(&b.data);
                v
            },
            data32: catf(&a.data32, &b.data32),
            q8: cati(&a.q8, &b.q8),
            q8_scale: catf(&a.q8_scale, &b.q8_scale),
            q8_sum: cati32(&a.q8_sum, &b.q8_sum),
        }
    }
}

struct PcgLayer {
    norm1: Vec<f32>,
    sa_qkv: PcgMatrix,
    sa_out: PcgMatrix,
    norm2: Vec<f32>,
    ca_q: PcgMatrix,
    ca_k: PcgMatrix,
    ca_v: PcgMatrix,
    ca_out: PcgMatrix,
    norm3: Vec<f32>,
    ffn_gate_up: PcgMatrix,
    ffn_down: PcgMatrix,
}

/// Token-level contiguous numeric-span guard, mirroring Python `AllowedNumTrie`.
pub struct NumericMask {
    allowed: HashSet<String>,
    prefixes: HashSet<String>,
    pieces: Vec<Option<String>>,
    states: Vec<String>,
}

impl NumericMask {
    pub fn new(vocab_size: usize, pieces: Vec<(u32, String)>, allowed: Vec<String>) -> Self {
        let mut map: Vec<Option<String>> = vec![None; vocab_size];
        for (tid, piece) in pieces {
            if (tid as usize) < vocab_size {
                map[tid as usize] = Some(piece);
            }
        }
        let allowed_set: HashSet<String> = allowed.iter().cloned().collect();
        let mut prefixes = HashSet::new();
        for n in &allowed {
            for i in 1..=n.len() {
                prefixes.insert(n[..i].to_string());
            }
        }
        Self {
            allowed: allowed_set,
            prefixes,
            pieces: map,
            states: vec![String::new()],
        }
    }

    fn transition(&self, states: &[String], piece: &str) -> Vec<String> {
        let mut cur: Vec<String> = states.to_vec();
        for ch in piece.chars() {
            let mut nxt: Vec<String> = Vec::new();
            if ch.is_ascii_digit() {
                for st in &cur {
                    let cand = format!("{st}{ch}");
                    if self.prefixes.contains(&cand) && !nxt.contains(&cand) {
                        nxt.push(cand);
                    }
                }
            } else if ch == '.' || ch == ',' {
                for st in &cur {
                    if st.chars().last().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                        let cand = format!("{st}{ch}");
                        if self.prefixes.contains(&cand) && !nxt.contains(&cand) {
                            nxt.push(cand.clone());
                        }
                        if self.allowed.contains(st) && !nxt.iter().any(|s| s.is_empty()) {
                            nxt.push(String::new());
                        }
                    } else if st.is_empty() || self.allowed.contains(st) {
                        if !nxt.iter().any(|s| s.is_empty()) {
                            nxt.push(String::new());
                        }
                    }
                }
            } else {
                for st in &cur {
                    if (st.is_empty() || self.allowed.contains(st))
                        && !nxt.iter().any(|s| s.is_empty())
                    {
                        nxt.push(String::new());
                    }
                }
            }
            cur = nxt;
            if cur.is_empty() {
                break;
            }
        }
        cur
    }

    fn can_finish(&self) -> bool {
        self.states.iter().any(|st| st.is_empty() || self.allowed.contains(st))
    }

    fn piece_for(&self, tid: u32) -> &str {
        match self.pieces.get(tid as usize).and_then(|p| p.as_deref()) {
            Some(piece) => piece,
            // A non-digit, non-punctuation token.  It is a hard boundary for an
            // in-progress number; the Python code uses the same transition.
            None => "x",
        }
    }

    fn token_allowed(&self, tid: u32, eos: u32) -> bool {
        if tid == eos {
            return self.can_finish();
        }
        !self.transition(&self.states, self.piece_for(tid)).is_empty()
    }

    fn advance(&mut self, tid: u32) {
        let piece = self.piece_for(tid);
        let nxt = self.transition(&self.states, piece);
        if !nxt.is_empty() {
            self.states = nxt;
        }
    }
}

pub struct PcgDecoder {
    pub cfg: PcgConfig,
    pub shortlist_ids: Vec<u32>,
    tok_emb: PcgMatrix,
    emb_in_proj: PcgMatrix,
    emb_out_proj: PcgMatrix,
    enc_proj: PcgMatrix,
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
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe { rms_norm_into_avx2(x, weight, out) };
        return;
    }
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rms_norm_into_avx2(x: &[f32], weight: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        acc = _mm256_fmadd_ps(v, v, acc);
        i += 8;
    }
    let s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    let s = _mm_hadd_ps(s, s);
    let s = _mm_hadd_ps(s, s);
    let mut ss = _mm_cvtss_f32(s);
    while i < n {
        ss += x[i] * x[i];
        i += 1;
    }
    let inv = 1.0f32 / (ss / n as f32 + RMS_EPS).sqrt();
    let invv = _mm256_set1_ps(inv);
    i = 0;
    while i + 8 <= n {
        let v = _mm256_loadu_ps(x.as_ptr().add(i));
        let w = _mm256_loadu_ps(weight.as_ptr().add(i));
        _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_mul_ps(v, invv), w));
        i += 8;
    }
    while i < n {
        out[i] = x[i] * inv * weight[i];
        i += 1;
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
#[allow(dead_code)]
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

        let tok_emb = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
        let emb_in_proj = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
        let emb_out_proj = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
        let enc_proj = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
        let enc_norm = read_f32_vec(&mut r)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let norm1 = read_f32_vec(&mut r)?;
            let sa_qkv = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let sa_out = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let norm2 = read_f32_vec(&mut r)?;
            let ca_q = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let ca_k = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let ca_v = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let ca_out = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let norm3 = read_f32_vec(&mut r)?;
            let gate = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let up = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            let ffn_gate_up = PcgMatrix::concat(&gate, &up);
            let ffn_down = PcgMatrix::from_cq(&read_cq_matrix(&mut r)?);
            layers.push(PcgLayer {
                norm1, sa_qkv, sa_out, norm2, ca_q, ca_k, ca_v, ca_out,
                norm3, ffn_gate_up, ffn_down,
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
        self.generate_impl(
            enc_hidden, src_len, src_ids, src_mask, max_new_tokens,
            use_shortlist, None,
        )
    }

    pub fn generate_masked(
        &self,
        enc_hidden: &[f32],
        src_len: usize,
        src_ids: &[u32],
        src_mask: Option<&[u8]>,
        max_new_tokens: usize,
        use_shortlist: bool,
        numeric: &mut NumericMask,
    ) -> Result<(Vec<u32>, Vec<f32>), String> {
        self.generate_impl(
            enc_hidden, src_len, src_ids, src_mask, max_new_tokens,
            use_shortlist, Some(numeric),
        )
    }

    fn generate_impl(
        &self,
        enc_hidden: &[f32],
        src_len: usize,
        src_ids: &[u32],
        src_mask: Option<&[u8]>,
        max_new_tokens: usize,
        use_shortlist: bool,
        mut numeric: Option<&mut NumericMask>,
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
        #[cfg(target_arch = "x86_64")]
        let avx_attn = has_avx2_f16c();
        #[cfg(not(target_arch = "x86_64"))]
        let avx_attn = false;
        let max_steps = max_new_tokens.min(c.max_seq_len.saturating_sub(1));

        // 1. Project encoder hidden states once and precompute cross-attention (K, V) per layer.
        let mut enc_kv = vec![0.0f32; src_len * d];
        let mut enc_tmp = vec![0.0f32; d];
        let mut enc_rot = Vec::new();
        for s in 0..src_len {
            self.enc_proj
                .rotate_input(&enc_hidden[s * c.enc_dim..(s + 1) * c.enc_dim], &mut enc_rot);
            mv(&self.enc_proj, &enc_rot, &mut enc_tmp);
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
                mv(&layer.ca_k, &enc_rot, &mut k_buf[s * d..(s + 1) * d]);
                mv(&layer.ca_v, &enc_rot, &mut v_buf[s * d..(s + 1) * d]);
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
        let mut last_cross_ctx = vec![0.0f32; d];
        let mut ca_q = vec![0.0f32; d];
        let mut ca_ctx = vec![0.0f32; d];
        let mut ca_scores = vec![0.0f32; src_len];
        let mut sa_scores = vec![0.0f32; max_steps + 1];
        let mut mean_ca_weights = vec![0.0f32; src_len];
        let mut gate_buf = vec![0.0f32; c.d_ff];
        let mut gate_up_buf = vec![0.0f32; 2 * c.d_ff];
        let mut dec_h = vec![0.0f32; d];
        let mut lm_h = vec![0.0f32; c.d_emb];
        let mut lm_rot = Vec::new();

        let candidates = self.build_candidates(src_ids, use_shortlist);
        let mut logits = vec![0.0f32; candidates.len()];
        let mut copy_mass = vec![0.0f32; c.vocab_size];

        let mut out_tokens = Vec::with_capacity(max_steps);
        let mut p_copy_trace = Vec::with_capacity(max_steps);
        let mut cur_tok = c.bos_token_id;
        let profile = std::env::var_os("RB_PCG_PROFILE").is_some();
        let mut prof_body_us = 0u128;
        let mut prof_lm_us = 0u128;
        let mut prof_lm_mat_us = 0u128;
        let mut prof_lm_post_us = 0u128;
        let mut prof_sa_us = 0u128;
        let mut prof_ca_us = 0u128;
        let mut prof_ffn_us = 0u128;

        for step in 0..max_steps {
            // Embed current token: tok_h = emb_in_proj(tok_emb[cur_tok])
            self.tok_emb.dequantize_row(cur_tok as usize, &mut emb_row);
            self.emb_in_proj.rotate_input(&emb_row, &mut rot_buf);
            mv(&self.emb_in_proj, &rot_buf, &mut tok_h);
            x.copy_from_slice(&tok_h);

            let cos_slice = &self.rope_cos[step * half..(step + 1) * half];
            let sin_slice = &self.rope_sin[step * half..(step + 1) * half];
            let body_t = if profile { Some(Instant::now()) } else { None };

            for (li, layer) in self.layers.iter().enumerate() {
                let is_last = li == c.n_layers - 1;

                // Causal self-attention
                let sa_t = if profile { Some(Instant::now()) } else { None };
                rms_norm_into(&x, &layer.norm1, &mut norm_buf);
                layer.sa_qkv.rotate_input(&norm_buf, &mut rot_buf);
                mv(&layer.sa_qkv, &rot_buf, &mut qkv);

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
                        let dot = if avx_attn {
                            #[cfg(target_arch = "x86_64")]
                            {
                                unsafe { dot_f32_avx2(qh, kh) }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                0.0
                            }
                        } else {
                            let mut d0 = 0.0f32;
                            for j in 0..hd {
                                d0 += qh[j] * kh[j];
                            }
                            d0
                        };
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
                        if avx_attn {
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                axpy_f32_avx2(out_h, vh, w);
                            }
                        } else {
                            for j in 0..hd {
                                out_h[j] += w * vh[j];
                            }
                        }
                    }
                }
                layer.sa_out.rotate_input(&sa_ctx, &mut rot_buf);
                mv(&layer.sa_out, &rot_buf, &mut out_buf);
                for j in 0..d {
                    x[j] += out_buf[j];
                }
                if let Some(t) = sa_t {
                    prof_sa_us += t.elapsed().as_micros();
                }

                // Cross-attention against precomputed encoder (K, V)
                let ca_t = if profile { Some(Instant::now()) } else { None };
                rms_norm_into(&x, &layer.norm2, &mut norm_buf);
                layer.ca_q.rotate_input(&norm_buf, &mut rot_buf);
                mv(&layer.ca_q, &rot_buf, &mut ca_q);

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
                        let dot = if avx_attn {
                            #[cfg(target_arch = "x86_64")]
                            {
                                unsafe { dot_f32_avx2(qh, kh) }
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                0.0
                            }
                        } else {
                            let mut d0 = 0.0f32;
                            for j in 0..hd {
                                d0 += qh[j] * kh[j];
                            }
                            d0
                        };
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
                        if avx_attn {
                            #[cfg(target_arch = "x86_64")]
                            unsafe {
                                axpy_f32_avx2(out_h, vh, w);
                            }
                        } else {
                            for j in 0..hd {
                                out_h[j] += w * vh[j];
                            }
                        }
                    }
                }
                layer.ca_out.rotate_input(&ca_ctx, &mut rot_buf);
                mv(&layer.ca_out, &rot_buf, &mut out_buf);
                for j in 0..d {
                    x[j] += out_buf[j];
                }
                if is_last {
                    last_cross_ctx.copy_from_slice(&out_buf);
                }
                if let Some(t) = ca_t {
                    prof_ca_us += t.elapsed().as_micros();
                }

                // SwiGLU FFN
                let ffn_t = if profile { Some(Instant::now()) } else { None };
                rms_norm_into(&x, &layer.norm3, &mut norm_buf);
                layer.ffn_gate_up.rotate_input(&norm_buf, &mut rot_buf);
                mv(&layer.ffn_gate_up, &rot_buf, &mut gate_up_buf);
                for j in 0..c.d_ff {
                    gate_buf[j] = silu(gate_up_buf[j]) * gate_up_buf[c.d_ff + j];
                }
                layer.ffn_down.rotate_input(&gate_buf, &mut rot_buf);
                mv(&layer.ffn_down, &rot_buf, &mut out_buf);
                for j in 0..d {
                    x[j] += out_buf[j];
                }
                if let Some(t) = ffn_t {
                    prof_ffn_us += t.elapsed().as_micros();
                }
            }
            if let Some(t) = body_t {
                prof_body_us += t.elapsed().as_micros();
            }

            // Final norm
            rms_norm_into(&x, &self.final_norm, &mut dec_h);

            // Pointer-copy gate: sigmoid(W_copy([dec_h, cross_ctx, tok_h]))
            // cross_ctx is the last layer's post-projection cross-attention output,
            // matching the Python reference exactly (not the pre-projection ca_ctx).
            let mut gate_logit = self.copy_gate_b;
            for j in 0..d {
                gate_logit += self.copy_gate_w[j] * dec_h[j];
                gate_logit += self.copy_gate_w[d + j] * last_cross_ctx[j];
                gate_logit += self.copy_gate_w[2 * d + j] * tok_h[j];
            }
            let p_copy = sigmoid(gate_logit);
            p_copy_trace.push(p_copy);

            // Factorized LM head projection: lm_h = emb_out_proj(dec_h)
            let lm_t = if profile { Some(Instant::now()) } else { None };
            let lm_mat_t = if profile { Some(Instant::now()) } else { None };
            self.emb_out_proj.rotate_input(&dec_h, &mut rot_buf);
            mv(&self.emb_out_proj, &rot_buf, &mut lm_h);
            self.tok_emb.rotate_input(&lm_h, &mut lm_rot);

            let mut max_logit = f32::NEG_INFINITY;
            if !use_shortlist {
                mv(&self.tok_emb, &lm_rot, &mut logits);
                for &v in &logits {
                    if v > max_logit {
                        max_logit = v;
                    }
                }
            } else {
                self.tok_emb.dot_rows(&candidates, &lm_rot, &mut logits);
                for &v in &logits {
                    if v > max_logit {
                        max_logit = v;
                    }
                }
            }
            if let Some(t) = lm_mat_t {
                prof_lm_mat_us += t.elapsed().as_micros();
            }
            let lm_post_t = if profile { Some(Instant::now()) } else { None };

            let denom: f32;
            #[cfg(target_arch = "x86_64")]
            if has_avx2_f16c() {
                denom = unsafe { softmax_inplace_avx2(&mut logits, max_logit) };
            } else {
                let mut d = 0.0f32;
                for v in logits.iter_mut() {
                    let e = (*v - max_logit).exp();
                    *v = e;
                    d += e;
                }
                denom = d;
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let mut d = 0.0f32;
                for v in logits.iter_mut() {
                    let e = (*v - max_logit).exp();
                    *v = e;
                    d += e;
                }
                denom = d;
            }
            let inv_denom = 1.0f32 / denom.max(1e-12);
            let one_minus_pc = 1.0f32 - p_copy;

            // Scatter the copy mass once per unique source token instead of
            // rescanning the source for every vocab candidate (O(V*S) -> O(V+S)).
            copy_mass.fill(0.0);
            for s in 0..src_len {
                let tid = src_ids[s] as usize;
                if tid < copy_mass.len() {
                    copy_mass[tid] += p_copy * mean_ca_weights[s];
                }
            }

            // Pick argmax of (1 - p_copy) * P_vocab + p_copy * P_copy over candidate set
            let mut best_tok = c.eos_token_id;
            let mut best_p = -1.0f32;
            let fast_full = !use_shortlist && numeric.is_none();
            if fast_full {
                #[cfg(target_arch = "x86_64")]
                if has_avx2_f16c() {
                    let (idx, p) = unsafe {
                        argmax_mix_avx2(
                            &logits,
                            &copy_mass,
                            one_minus_pc * inv_denom,
                        )
                    };
                    best_tok = idx as u32;
                    best_p = p;
                }
            }
            if !fast_full || best_p < 0.0 {
                for (i, &tid) in candidates.iter().enumerate() {
                    if let Some(mask) = numeric.as_deref() {
                        if !mask.token_allowed(tid, c.eos_token_id) {
                            continue;
                        }
                    }
                    let p = one_minus_pc * (logits[i] * inv_denom)
                        + copy_mass[tid as usize];
                    if p > best_p {
                        best_p = p;
                        best_tok = tid;
                    }
                }
            }
            if best_p < 0.0 {
                // No allowed token is a valid continuation; stop rather than
                // emitting an unattested number.
                best_tok = c.eos_token_id;
            }

            out_tokens.push(best_tok);
            cur_tok = best_tok;
            if let Some(mask) = numeric.as_mut() {
                mask.advance(best_tok);
            }
            if best_tok == c.eos_token_id {
                break;
            }
            if let Some(t) = lm_post_t {
                prof_lm_post_us += t.elapsed().as_micros();
            }
            if let Some(t) = lm_t {
                prof_lm_us += t.elapsed().as_micros();
            }
        }
        if profile {
            eprintln!(
                "PCG_PROFILE tokens={} body_us={} sa_us={} ca_us={} ffn_us={} lm_us={} lm_mat_us={} lm_post_us={}",
                out_tokens.len(),
                prof_body_us,
                prof_sa_us,
                prof_ca_us,
                prof_ffn_us,
                prof_lm_us,
                prof_lm_mat_us,
                prof_lm_post_us
            );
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

#[cfg(test)]
mod simd_parity_tests {
    use super::*;

    #[test]
    fn exp_simd_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_f16c() {
            use std::arch::x86_64::*;
            for base in [-20.0f32, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0] {
                let vals: Vec<f32> = (0..8).map(|i| base + i as f32 * 0.1).collect();
                let mut out = [0.0f32; 8];
                unsafe {
                    let v = _mm256_loadu_ps(vals.as_ptr());
                    _mm256_storeu_ps(out.as_mut_ptr(), exp_ps_avx2(v));
                }
                for (x, y) in vals.iter().zip(out.iter()) {
                    let want = x.exp();
                    assert!(
                        (y - want).abs() <= 1e-4 * want.max(1.0),
                        "exp({x}) got {y}, want {want}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod shortlist_tests {
    use super::*;

    fn dummy_matrix() -> PcgMatrix {
        PcgMatrix {
            rows: 1,
            cols: 1,
            data: vec![0u16],
            data32: None,
            q8: None,
            q8_scale: None,
            q8_sum: None,
        }
    }

    fn decoder(shortlist_ids: Vec<u32>, vocab_size: usize) -> PcgDecoder {
        PcgDecoder {
            cfg: PcgConfig {
                vocab_size,
                enc_dim: 1,
                d_model: 1,
                d_emb: 1,
                n_layers: 0,
                n_heads: 1,
                d_ff: 1,
                max_seq_len: 8,
                bos_token_id: 1,
                eos_token_id: 2,
                pad_token_id: 0,
                emb_bits: 2,
                body_bits: 2,
                shortlist_k: shortlist_ids.len(),
            },
            shortlist_ids,
            tok_emb: dummy_matrix(),
            emb_in_proj: dummy_matrix(),
            emb_out_proj: dummy_matrix(),
            enc_proj: dummy_matrix(),
            enc_norm: vec![1.0],
            layers: Vec::new(),
            final_norm: vec![1.0],
            copy_gate_w: vec![0.0; 3],
            copy_gate_b: 0.0,
            rope_cos: Vec::new(),
            rope_sin: Vec::new(),
        }
    }

    #[test]
    fn candidates_are_unique_in_order_and_drop_out_of_range_ids() {
        let dec = decoder(vec![3, 1, 3, 9, 99], 16);
        assert_eq!(dec.build_candidates(&[5, 1, 7], true), vec![3, 1, 9, 5, 7]);
        assert_eq!(
            dec.build_candidates(&[5], false),
            (0..16).collect::<Vec<u32>>()
        );
    }
}
