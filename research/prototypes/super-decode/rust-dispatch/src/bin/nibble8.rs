//! Nibble-split exact 8-bit maddubs: parity vs exact integer reference and
//! speed vs the scalar exact loop and the single-pass fast path.
use std::arch::x86_64::*;
use std::time::Instant;
const N: usize = 128;

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum(v: __m256i) -> i32 {
    let mut t = [0i32; 8];
    _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, v);
    t.iter().sum()
}

#[target_feature(enable = "avx2")]
unsafe fn maddubs(w: *const i8, x: *const u8) -> i32 {
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= N {
        let wv = _mm256_loadu_si256(w.add(i) as *const __m256i);
        let xv = _mm256_loadu_si256(x.add(i) as *const __m256i);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(xv, wv), ones));
        i += 32;
    }
    let mut s = hsum(acc);
    while i < N { s += (*w.add(i) as i32) * (*x.add(i) as i32); i += 1; }
    s
}

#[target_feature(enable = "avx2")]
unsafe fn nibble(w: *const i8, x: *const u8) -> i32 {
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi8(0x0f);
    let mut ah = _mm256_setzero_si256();
    let mut al = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= N {
        let wv = _mm256_loadu_si256(w.add(i) as *const __m256i);
        let xv = _mm256_loadu_si256(x.add(i) as *const __m256i);
        let hi = _mm256_and_si256(_mm256_srli_epi16(xv, 4), mask);
        let lo = _mm256_and_si256(xv, mask);
        ah = _mm256_add_epi32(ah, _mm256_madd_epi16(_mm256_maddubs_epi16(hi, wv), ones));
        al = _mm256_add_epi32(al, _mm256_madd_epi16(_mm256_maddubs_epi16(lo, wv), ones));
        i += 32;
    }
    let mut s = 16 * hsum(ah) + hsum(al);
    while i < N {
        let b = *x.add(i);
        s += (16 * ((b >> 4) as i32) + ((b & 15) as i32)) * (*w.add(i) as i32);
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2")]
unsafe fn unpack16(w: *const i8, x: *const u8) -> i32 {
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= N {
        let xv = _mm_loadu_si128(x.add(i) as *const __m128i);
        let wv = _mm_loadu_si128(w.add(i) as *const __m128i);
        let x16 = _mm256_cvtepu8_epi16(xv);
        let w16 = _mm256_cvtepi8_epi16(wv);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(x16, w16));
        i += 16;
    }
    let mut s = hsum(acc);
    while i < N { s += (*w.add(i) as i32) * (*x.add(i) as i32); i += 1; }
    s
}

#[target_feature(enable = "avx2")]
unsafe fn unpack16_xmm(w: *const i8, x: *const u8) -> i32 {
    let mut acc = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 8 <= N {
        let xv = _mm_loadl_epi64(x.add(i) as *const __m128i);
        let wv = _mm_loadl_epi64(w.add(i) as *const __m128i);
        acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_cvtepu8_epi16(xv), _mm_cvtepi8_epi16(wv)));
        i += 8;
    }
    let mut t = [0i32; 4];
    _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, acc);
    let mut s: i32 = t.iter().sum();
    while i < N { s += (*w.add(i) as i32) * (*x.add(i) as i32); i += 1; }
    s
}

fn main() {
    let rows = 4096usize;
    let mut state = 0x9e3779b9u32;
    let mut rnd = || { state ^= state << 13; state ^= state >> 17; state ^= state << 5; state };
    let w: Vec<i8> = (0..N).map(|_| ((rnd() % 255) as i32 - 127) as i8).collect();
    let xs: Vec<u8> = (0..rows * N).map(|_| (rnd() % 256) as u8).collect();
    let sum_w: i32 = w.iter().map(|&v| v as i32).sum();
    let (mut ok_fast, mut ok_nib, mut max_fast, mut max_nib) = (0usize, 0usize, 0i32, 0i32);
    let (mut ok16, mut max16) = (0usize, 0i32);
    let (mut okx, mut maxx) = (0usize, 0i32);
    for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N];
        let mut exact = 0i32;
        for i in 0..N { exact += ((x[i] as i32) - 128) * (w[i] as i32); }
        let fast = unsafe { maddubs(w.as_ptr(), x.as_ptr()) } - 128 * sum_w;
        let nib = unsafe { nibble(w.as_ptr(), x.as_ptr()) } - 128 * sum_w;
        if fast == exact { ok_fast += 1 } else { max_fast = max_fast.max((fast - exact).abs()) }
        if nib == exact { ok_nib += 1 } else { max_nib = max_nib.max((nib - exact).abs()) }
        let s16 = unsafe { unpack16(w.as_ptr(), x.as_ptr()) } - 128 * sum_w;
        if s16 == exact { ok16 += 1 } else { max16 = max16.max((s16 - exact).abs()) }
        let sx = unsafe { unpack16_xmm(w.as_ptr(), x.as_ptr()) } - 128 * sum_w;
        if sx == exact { okx += 1 } else { maxx = maxx.max((sx - exact).abs()) }
    }
    println!("{{\"fast_exact\":{}/{},\"fast_max_diff\":{},\"nibble_exact\":{}/{},\"nibble_max_diff\":{},\"i16_exact\":{}/{},\"i16_max_diff\":{},\"xmm_exact\":{}/{},\"xmm_max_diff\":{}}}",
             ok_fast, rows, max_fast, ok_nib, rows, max_nib, ok16, rows, max16, okx, rows, maxx);
    let reps = 100usize;
    let time = |f: &dyn Fn() -> i64| {
        let t = Instant::now(); let mut s = 0i64;
        for _ in 0..reps { s += f(); }
        (t.elapsed().as_secs_f64() * 1e3 / (reps * rows) as f64, s)
    };
    let (scalar_ms, s1) = time(&|| { let mut s = 0i64; for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N]; let mut e = 0i32;
        for i in 0..N { e += ((x[i] as i32) - 128) * (w[i] as i32); } s += e as i64; } s });
    let (fast_ms, s2) = time(&|| { let mut s = 0i64; for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N]; s += unsafe { maddubs(w.as_ptr(), x.as_ptr()) } as i64; } s });
    let (nib_ms, s3) = time(&|| { let mut s = 0i64; for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N]; s += unsafe { nibble(w.as_ptr(), x.as_ptr()) } as i64; } s });
    let (xmm_ms, s5) = time(&|| { let mut s = 0i64; for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N]; s += unsafe { unpack16_xmm(w.as_ptr(), x.as_ptr()) } as i64; } s });
    let (i16_ms, s4) = time(&|| { let mut s = 0i64; for r in 0..rows {
        let x = &xs[r * N..(r + 1) * N]; s += unsafe { unpack16(w.as_ptr(), x.as_ptr()) } as i64; } s });
    println!("{{\"scalar_ms\":{:.6},\"fast_ms\":{:.6},\"nibble_ms\":{:.6},\"i16_ms\":{:.6},\"nibble_vs_scalar\":{:.2},\"nibble_vs_fast\":{:.2},\"i16_vs_scalar\":{:.2},\"i16_vs_fast\":{:.2},\"i16_vs_nibble\":{:.2},\"xmm_ms\":{:.6},\"xmm_vs_i16\":{:.2}}}",
             scalar_ms, fast_ms, nib_ms, i16_ms, scalar_ms / nib_ms, fast_ms / nib_ms, scalar_ms / i16_ms, fast_ms / i16_ms, nib_ms / i16_ms, xmm_ms, i16_ms / xmm_ms);
    println!("sinks {} {} {} {} {}", s1, s2, s3, s4, s5);
    println!("sinks {} {} {}", s1, s2, s3);
}
