//! Extracted from model.rs: kernel implementation.
use super::*;

pub(crate) fn rmsnorm_row(x: &[f32], w: &[f32], out: &mut [f32], n: usize, eps: f32) {
    let mut ss = 0f64;
    for i in 0..n {
        ss += (x[i] as f64) * (x[i] as f64);
    }
    let mean = (ss / n as f64) as f32;
    let r = 1.0f32 / (mean + eps).sqrt();
    for i in 0..n {
        out[i] = w[i] * x[i] * r;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
pub(crate) unsafe fn exp256_ps(x_in: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(x_in, _mm256_set1_ps(-87.0));
    let k = _mm256_floor_ps(_mm256_add_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634)),
        _mm256_set1_ps(0.5),
    ));
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.6931471805599453), x);
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 720.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let ki = _mm256_cvtps_epi32(k);
    let bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
pub(crate) unsafe fn softmax_exp_avx2(s: &mut [f32], m: f32) {
    use std::arch::x86_64::*;
    let mv = _mm256_set1_ps(m);
    let mut i = 0usize;
    while i + 8 <= s.len() {
        let v = _mm256_loadu_ps(s.as_ptr().add(i));
        let e = exp256_ps(_mm256_sub_ps(v, mv));
        _mm256_storeu_ps(s.as_mut_ptr().add(i), e);
        i += 8;
    }
    while i < s.len() {
        s[i] = (s[i] - m).exp();
        i += 1;
    }
}

/// a[i] = silu(a[i]) * y[i] in place. Scalar libm exp per element
/// dominated the expert/FFN sections (~100M calls at 8K tokens);
/// the AVX2 path reuses the softmax polynomial exp.
pub(crate) fn silu_mul(a: &mut [f32], y: &[f32], use_exp: bool) {
    #[cfg(target_arch = "x86_64")]
    if lanes() && use_exp {
        unsafe { silu_mul_avx2(a, y) };
        return;
    }
    for i in 0..a.len() {
        a[i] = silu(a[i]) * y[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
pub(crate) unsafe fn silu_mul_avx2(a: &mut [f32], y: &[f32]) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(87.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= a.len() {
        let xv = _mm256_loadu_ps(a.as_ptr().add(i));
        let neg = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(zero, xv), lo), hi);
        let e = exp256_ps(neg);
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        let r = _mm256_mul_ps(_mm256_mul_ps(xv, sig), _mm256_loadu_ps(y.as_ptr().add(i)));
        _mm256_storeu_ps(a.as_mut_ptr().add(i), r);
        i += 8;
    }
    while i < a.len() {
        a[i] = silu(a[i]) * y[i];
        i += 1;
    }
}

pub(crate) fn softmax_inplace(s: &mut [f32], use_exp: bool) {
    let mut m = f32::NEG_INFINITY;
    for &v in s.iter() {
        if v > m {
            m = v;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if lanes() && use_exp {
        unsafe { softmax_exp_avx2(s, m) };
        let sum: f64 = s.iter().map(|&v| v as f64).sum();
        for v in s.iter_mut() {
            *v = (*v as f64 / sum) as f32;
        }
        return;
    }
    let mut sum = 0f64;
    for v in s.iter_mut() {
        let e = ((*v - m) as f64).exp();
        *v = e as f32;
        sum += e;
    }
    for v in s.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    (1.0f64 / (1.0 + (-(x as f64)).exp())) as f32
}
