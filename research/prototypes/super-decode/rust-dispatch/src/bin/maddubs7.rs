//! YMM8 7-bit maddubs probe: exactness of the fast path vs an exact integer
//! reference, and speed vs the scalar exact loop. |w| <= 63, u8 activations.
use std::arch::x86_64::*;
use std::time::Instant;

const N: usize = 128;

#[target_feature(enable = "avx2")]
unsafe fn dot7(w: *const i8, x: *const u8) -> i32 {
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= N {
        let wv = _mm256_loadu_si256(w.add(i) as *const __m256i);
        let xv = _mm256_loadu_si256(x.add(i) as *const __m256i);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones));
        i += 32;
    }
    let mut t = [0i32; 8];
    _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, acc);
    let mut s: i32 = t.iter().sum();
    while i < N { s += (*w.add(i) as i32) * (*x.add(i) as i32); i += 1; }
    s
}

fn main() {
    let rows = 4096usize;
    let mut state = 0x12345678u32;
    let mut rnd = || { state ^= state << 13; state ^= state >> 17; state ^= state << 5; state };
    let w: Vec<i8> = (0..N).map(|_| ((rnd() % 127) as i32 - 63) as i8).collect();
    let xs: Vec<u8> = (0..rows * N).map(|_| (rnd() % 256) as u8).collect();
    let sum_w: i32 = w.iter().map(|&v| v as i32).sum();
    // exact integer reference: sum (x - 128) * w
    let mut ok = 0usize; let mut maxd = 0i32;
    for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N];
        let mut exact = 0i32;
        for i in 0..N { exact += ((x[i] as i32) - 128) * (w[i] as i32); }
        let fast = unsafe { dot7(w.as_ptr(), x.as_ptr()) } - 128 * sum_w;
        if fast == exact { ok += 1; } else { maxd = maxd.max((fast - exact).abs()); }
    }
    println!("{{\"exact_rows\":{}/{},\"max_abs_diff\":{},\"sum_w\":{}}}", ok, rows, maxd, sum_w);
    let reps = 200usize;
    let t = Instant::now();
    let mut sink = 0i64;
    for _ in 0..reps { for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N];
        let mut exact = 0i32;
        for i in 0..N { exact += ((x[i] as i32) - 128) * (w[i] as i32); }
        sink += exact as i64; } }
    let scalar_ms = t.elapsed().as_secs_f64() * 1e3 / (reps * rows) as f64;
    let t = Instant::now();
    for _ in 0..reps { for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N];
        sink += (unsafe { dot7(w.as_ptr(), x.as_ptr()) } - 128 * sum_w) as i64; } }
    let fast_ms = t.elapsed().as_secs_f64() * 1e3 / (reps * rows) as f64;
    println!("{{\"scalar_ms_per_row\":{:.6},\"fast_ms_per_row\":{:.6},\"speedup\":{:.2},\"sink\":{}}}",
             scalar_ms, fast_ms, scalar_ms / fast_ms, sink);
}
