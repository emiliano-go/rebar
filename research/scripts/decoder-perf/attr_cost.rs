//! Micro-benchmark for the attention block: what the per-key `dot_avx2` and
//! `axpy_avx2` call pair costs when called per key (as `attend_one` does)
//! against the same arithmetic with the score and accumulation kept in
//! registers for a 64-key block. Same layout as the model: keys and values
//! strided by `h*hd`, head width 32.

use std::arch::x86_64::*;
use std::hint::black_box;
use std::time::Instant;

const HD: usize = 32;
const KEYS: usize = 64;
const STRIDE: usize = 128; // h * hd

#[inline(never)]
unsafe fn dot32(q: *const f32, k: *const f32) -> f32 {
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    for i in 0..4 {
        let qv = _mm256_loadu_ps(q.add(i * 8));
        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k.add(i * 8)), a0);
    }
    let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    _mm_cvtss_f32(q)
}

#[inline(never)]
unsafe fn axpy32(a: f32, b: *const f32, out: *mut f32) {
    let av = _mm256_set1_ps(a);
    for i in 0..4 {
        let bv = _mm256_loadu_ps(b.add(i * 8));
        let ov = _mm256_loadu_ps(out.add(i * 8));
        _mm256_storeu_ps(out.add(i * 8), _mm256_fmadd_ps(av, bv, ov));
    }
}

#[inline(always)]
unsafe fn dot32_inline(q: &[*const f32; 4], k: *const f32) -> f32 {
    let mut a = _mm256_loadu_ps(q[0]);
    a = _mm256_fmadd_ps(a, _mm256_loadu_ps(k), _mm256_setzero_ps());
    a = _mm256_fmadd_ps(_mm256_loadu_ps(q[1]), _mm256_loadu_ps(k.add(8)), a);
    a = _mm256_fmadd_ps(_mm256_loadu_ps(q[2]), _mm256_loadu_ps(k.add(16)), a);
    a = _mm256_fmadd_ps(_mm256_loadu_ps(q[3]), _mm256_loadu_ps(k.add(24)), a);
    let hi = _mm256_extractf128_ps(a, 1);
    let lo = _mm256_castps256_ps128(a);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    _mm_cvtss_f32(q)
}

#[inline(always)]
unsafe fn axpy32_inline(av: __m256, b: *const f32, acc: &mut [__m256; 4]) {
    for i in 0..4 {
        acc[i] = _mm256_fmadd_ps(av, _mm256_loadu_ps(b.add(i * 8)), acc[i]);
    }
}

fn main() {
    let mut k = vec![0f32; KEYS * STRIDE];
    let mut v = vec![0f32; KEYS * STRIDE];
    let mut q = vec![0f32; HD];
    let mut acc = vec![0f32; HD];
    let mut s = 0x1234_5679u32;
    let mut rnd = || {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        (s as f32 / u32::MAX as f32) - 0.5
    };
    for x in k.iter_mut() { *x = rnd(); }
    for x in v.iter_mut() { *x = rnd(); }
    for x in q.iter_mut() { *x = rnd(); }

    let blocks = 200_000usize;
    let qp = q.as_ptr();

    // A: per-key dot + axpy through calls
    let t0 = Instant::now();
    for _ in 0..blocks {
        let mut scores = [0f32; KEYS];
        for j in 0..KEYS {
            unsafe {
                scores[j] = dot32(black_box(qp), k.as_ptr().add(j * STRIDE)) * 0.176_776_7;
            }
        }
        let mut a = [0f32; HD];
        for j in 0..KEYS {
            unsafe {
                axpy32(black_box(scores[j]), v.as_ptr().add(j * STRIDE), a.as_mut_ptr());
            }
        }
        acc.copy_from_slice(&a);
        black_box(&acc);
    }
    let call_dt = t0.elapsed().as_secs_f64() / blocks as f64;

    // B: same arithmetic, 64 keys a block, q and acc in registers, no calls
    let t1 = Instant::now();
    for _ in 0..blocks {
        unsafe {
            let q0 = _mm256_loadu_ps(qp);
            let q1 = _mm256_loadu_ps(qp.add(8));
            let q2 = _mm256_loadu_ps(qp.add(16));
            let q3 = _mm256_loadu_ps(qp.add(24));
            let mut scores = [0f32; KEYS];
            for j in 0..KEYS {
                let kp = k.as_ptr().add(j * STRIDE);
                let mut a = _mm256_mul_ps(q0, _mm256_loadu_ps(kp));
                a = _mm256_fmadd_ps(q1, _mm256_loadu_ps(kp.add(8)), a);
                a = _mm256_fmadd_ps(q2, _mm256_loadu_ps(kp.add(16)), a);
                a = _mm256_fmadd_ps(q3, _mm256_loadu_ps(kp.add(24)), a);
                let hi = _mm256_extractf128_ps(a, 1);
                let lo = _mm256_castps256_ps128(a);
                let s = _mm_add_ps(lo, hi);
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
                scores[j] = _mm_cvtss_f32(s) * 0.176_776_7;
            }
            let mut accv = [
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
                _mm256_setzero_ps(),
            ];
            for j in 0..KEYS {
                let av = _mm256_set1_ps(scores[j]);
                let vp = v.as_ptr().add(j * STRIDE);
                axpy32_inline(av, vp, &mut accv);
            }
            for i in 0..4 {
                _mm256_storeu_ps(acc.as_mut_ptr().add(i * 8), accv[i]);
            }
            black_box(&acc);
        }
    }
    let fused_dt = t1.elapsed().as_secs_f64() / blocks as f64;

    // split the pair: dot-only and axpy-only through calls
    let reps2 = 400_000usize;
    let t = Instant::now();
    for _ in 0..reps2 {
        let mut e = 0f32;
        for j in 0..KEYS { unsafe { e += dot32(black_box(qp), k.as_ptr().add(j * STRIDE)); } }
        black_box(e);
    }
    let dot_ns = t.elapsed().as_secs_f64() / reps2 as f64 * 1e9 / KEYS as f64;
    let t = Instant::now();
    for _ in 0..reps2 {
        let mut a = [0f32; HD];
        for j in 0..KEYS { unsafe { axpy32(black_box(0.01f32), v.as_ptr().add(j * STRIDE), a.as_mut_ptr()); } }
        black_box(&a);
    }
    let axpy_ns = t.elapsed().as_secs_f64() / reps2 as f64 * 1e9 / KEYS as f64;
    println!("  dot call  {:.2} ns/key   axpy call {:.2} ns/key", dot_ns, axpy_ns);
    println!("per 64-key block (hd=32, strided):");
    println!("  per-key calls  {:8.1} ns   ({:.2} ns/key)", call_dt * 1e9, call_dt * 1e9 / KEYS as f64);
    println!("  fused registers {:8.1} ns   ({:.2} ns/key)", fused_dt * 1e9, fused_dt * 1e9 / KEYS as f64);
    println!("  speedup         {:.2}x", call_dt / fused_dt);
}
