//! Prototype: f32 vs f16 weight matvec on a realistic 12.4 MB weight set.
//!
//! Measures the two kernels on the same shapes the decoder uses (128-wide
//! rows), reports GB/s and the relative error the narrower format introduces.
//! Nothing here is wired into the decoder; it exists to decide whether the
//! f16 path is worth integrating before touching `model.rs`.

use std::arch::x86_64::*;
use std::time::Instant;

const IN_N: usize = 128; // row width, floats
const ROWS: usize = 24_064; // 24_064 * 128 * 4 B ~= 12.3 MB, the real weight set

#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_f32(x: &[f32], w: &[f32], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add(j * in_n + k)), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 1) * in_n + k)), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 2) * in_n + k)), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 3) * in_n + k)), a3);
            k += 8;
        }
        out[j] = hsum(a0);
        out[j + 1] = hsum(a1);
        out[j + 2] = hsum(a2);
        out[j + 3] = hsum(a3);
        j += 4;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_f16(x: &[f32], w: &[u16], out_n: usize, in_n: usize, out: &mut [f32]) {
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            let h0 = _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(j * in_n + k) as *const __m128i));
            let h1 = _mm256_cvtph_ps(_mm_loadu_si128(
                w.as_ptr().add((j + 1) * in_n + k) as *const __m128i,
            ));
            let h2 = _mm256_cvtph_ps(_mm_loadu_si128(
                w.as_ptr().add((j + 2) * in_n + k) as *const __m128i,
            ));
            let h3 = _mm256_cvtph_ps(_mm_loadu_si128(
                w.as_ptr().add((j + 3) * in_n + k) as *const __m128i,
            ));
            a0 = _mm256_fmadd_ps(xv, h0, a0);
            a1 = _mm256_fmadd_ps(xv, h1, a1);
            a2 = _mm256_fmadd_ps(xv, h2, a2);
            a3 = _mm256_fmadd_ps(xv, h3, a3);
            k += 8;
        }
        out[j] = hsum(a0);
        out[j + 1] = hsum(a1);
        out[j + 2] = hsum(a2);
        out[j + 3] = hsum(a3);
        j += 4;
    }
}

#[inline]
unsafe fn hsum(a: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(a, 1);
    let lo = _mm256_castps256_ps128(a);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    _mm_cvtss_f32(q)
}

fn to_f16(v: &[f32]) -> Vec<u16> {
    let mut out = vec![0u16; v.len()];
    let mut i = 0;
    while i + 8 <= v.len() {
        unsafe {
            let s = _mm256_loadu_ps(v.as_ptr().add(i));
            let h = _mm256_cvtps_ph::<{ _MM_FROUND_TO_NEAREST_INT }>(s);
            _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, h);
        }
        i += 8;
    }
    while i < v.len() {
        out[i] = f32_to_f16_bits(v[i]);
        i += 1;
    }
    out
}

fn f32_to_f16_bits(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mut man = b & 0x7f_ffff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7c00;
    }
    man = (man + 0x1000) >> 13;
    if man == 0x400 {
        man = 0;
        exp += 1;
        if exp >= 31 {
            return sign | 0x7c00;
        }
    }
    sign | ((exp as u16) << 10) | man as u16
}

fn main() {
    let mut s = 0x1234_5678u32;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s as f32 / u32::MAX as f32 - 0.5) * 0.08
    };
    let w32: Vec<f32> = (0..ROWS * IN_N).map(|_| rnd()).collect();
    let w16 = to_f16(&w32);
    let x: Vec<f32> = (0..IN_N).map(|_| rnd()).collect();
    let mut o32 = vec![0f32; ROWS];
    let mut o16 = vec![0f32; ROWS];

    unsafe {
        matvec_f32(&x, &w32, ROWS, IN_N, &mut o32);
        matvec_f16(&x, &w16, ROWS, IN_N, &mut o16);
    }
    let mut worst = 0f32;
    let mut worst_rel = 0f32;
    for i in 0..ROWS {
        let d = (o32[i] - o16[i]).abs();
        worst = worst.max(d);
        let den = o32[i].abs().max(1e-6);
        worst_rel = worst_rel.max(d / den);
    }

    let reps = 60;
    let t0 = Instant::now();
    for _ in 0..reps {
        unsafe { matvec_f32(&x, &w32, ROWS, IN_N, &mut o32) };
    }
    let d32 = t0.elapsed().as_secs_f64() / reps as f64;
    let t1 = Instant::now();
    for _ in 0..reps {
        unsafe { matvec_f16(&x, &w16, ROWS, IN_N, &mut o16) };
    }
    let d16 = t1.elapsed().as_secs_f64() / reps as f64;

    let mb32 = (ROWS * IN_N * 4) as f64 / 1e6;
    let mb16 = (ROWS * IN_N * 2) as f64 / 1e6;
    println!("weights           {:.2} MB f32, {:.2} MB f16", mb32, mb16);
    println!("f32   {:.3} ms  {:.1} GB/s", d32 * 1e3, mb32 / 1e3 / d32);
    println!("f16   {:.3} ms  {:.1} GB/s", d16 * 1e3, mb16 / 1e3 / d16);
    println!("speedup           {:.2}x", d32 / d16);
    println!("max |abs err|     {:.3e}", worst);
    println!("max |rel err|     {:.3e}", worst_rel);
}
