//! Cost of one `silu_mul_avx2` burst as shipped (vdivps) against the same
//! polynomial with a Newton-refined reciprocal instead of the divide.
//! Report is cycles per 8 lanes and per 512-element call.
use std::arch::x86_64::*;
use std::time::Instant;

#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn exp256_ps(x_in: __m256) -> __m256 {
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

#[inline(never)]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn silu_div(a: &mut [f32], y: &[f32]) {
    let one = _mm256_set1_ps(1.0);
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(87.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= a.len() {
        let xv = _mm256_loadu_ps(a.as_ptr().add(i));
        let neg = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(zero, xv), lo), hi);
        let e = exp256_ps(neg);
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        let r = _mm256_mul_ps(_mm256_mul_ps(xv, sig), _mm256_loadu_ps(y.as_ptr().add(i)));
        _mm256_storeu_ps(a.as_mut_ptr().add(i), r);
        i += 8;
    }
}

#[inline(never)]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn silu_rcp(a: &mut [f32], y: &[f32]) {
    let one = _mm256_set1_ps(1.0);
    let two = _mm256_set1_ps(2.0);
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(87.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= a.len() {
        let xv = _mm256_loadu_ps(a.as_ptr().add(i));
        let neg = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(zero, xv), lo), hi);
        let e = exp256_ps(neg);
        let d = _mm256_add_ps(one, e);
        let r0 = _mm256_rcp_ps(d);
        let r1 = _mm256_mul_ps(r0, _mm256_sub_ps(two, _mm256_mul_ps(d, r0)));
        let sig = _mm256_mul_ps(r1, one);
        let r = _mm256_mul_ps(_mm256_mul_ps(xv, sig), _mm256_loadu_ps(y.as_ptr().add(i)));
        _mm256_storeu_ps(a.as_mut_ptr().add(i), r);
        i += 8;
    }
}

fn main() {
    let n = 512;
    let mut a: Vec<f32> = (0..n).map(|i| (i as f32 - 256.0) / 128.0).collect();
    let y: Vec<f32> = (0..n).map(|i| 1.0 + (i as f32) * 0.001).collect();
    let reps = 200_000usize;
    let a0 = a.clone();
    let mut t = Instant::now();
    for _ in 0..reps {
        a.copy_from_slice(&a0);
        unsafe { silu_div(&mut a, &y) };
        std::hint::black_box(&a);
    }
    let div_ns = t.elapsed().as_secs_f64() / reps as f64 * 1e9;
    let mut a2 = a0.clone();
    let mut t = Instant::now();
    for _ in 0..reps {
        a2.copy_from_slice(&a0);
        unsafe { silu_rcp(&mut a2, &y) };
        std::hint::black_box(&a2);
    }
    let rcp_ns = t.elapsed().as_secs_f64() / reps as f64 * 1e9;
    // correctness of the rcp variant against div
    let mut b1 = a0.clone();
    let mut b2 = a0.clone();
    unsafe { silu_div(&mut b1, &y); silu_rcp(&mut b2, &y); }
    let worst = b1.iter().zip(&b2).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
    println!("512 elements, per call:");
    println!("  div    {:7.1} ns  ({:.2} ns/8-lane)", div_ns, div_ns / (n / 8) as f64);
    println!("  rcp+NR {:7.1} ns  ({:.2} ns/8-lane)", rcp_ns, rcp_ns / (n / 8) as f64);
    println!("  ratio  {:.2}x   worst |diff| {:.2e}", div_ns / rcp_ns, worst);
}
