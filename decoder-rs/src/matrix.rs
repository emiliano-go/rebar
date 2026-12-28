//! Weight matrices for the CQ serving path: a CQ matrix dequantized once to f16 (with optional
//! f32 and int8 copies), matvec over rows with the AVX2 kernels; the f32 vector kernels (exp,
//! softmax, dot, axpy) serve the vision CQ encoder.

use crate::cq::{f16_to_f32, f32_to_f16, CqMatrix};
use std::sync::OnceLock;

fn par_min_rows() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("RB_MATRIX_PAR_MIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(10_000)
    })
}

/// per-token path.  CQ remains the source of truth and the export format.
pub(crate) struct WeightMatrix {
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
#[inline]
fn has_avx2_f16c() -> bool {
    is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
}

impl WeightMatrix {
    pub(crate) fn from_cq(cq: &CqMatrix) -> Self {
        let mut row = vec![0.0f32; cq.cols];
        let mut data = Vec::with_capacity(cq.rows * cq.cols);
        let data32 = None;
        let want_q8 = std::env::var("RB_MATRIX_INT8")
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
        if std::env::var_os("RB_MATRIX_DEBUG").is_some() {
            eprintln!("MATRIX_DEBUG rows={} threads={} chunk={} chunks={}",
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

}
