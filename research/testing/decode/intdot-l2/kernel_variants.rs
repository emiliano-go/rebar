//! Register-tile comparison for the integer-dot kernel (finding 31/32 larger test).
//!
//! Kernels over the same 1024x128 matrix and the same quantized data:
//!   f32_ymm8      AVX2 FMA, 8 output rows share one activation load (baseline)
//!   i8_xmm4       SSE integer dot (vpmaddubsw+vpmaddwd on xmm), 4-row tile
//!   i8_ymm8       AVX2 integer dot, 8-row tile
//!   i8_ymm16      AVX2 integer dot, 16-row tile (register pressure probe)
//!
//! Every integer variant uses the same activations (u8, zero point 128) and
//! weights (s8), so the only difference is the register tile. The scalar
//! reference checks each variant's integer accumulator exactly.
//!
//! Build: rustc -O -C target-feature=+avx2,+fma kernel_variants.rs -o kernel_variants
//! Run:   ./kernel_variants [rows...]

use std::arch::x86_64::*;
use std::time::Instant;

const OUT: usize = 1024;
const IN: usize = 128;

fn data() -> (Vec<f32>, Vec<f32>) {
    // Deterministic, non-degenerate weights and activations.
    let w: Vec<f32> = (0..OUT * IN)
        .map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) / 125.0)
        .collect();
    let x: Vec<f32> = (0..128 * IN)
        .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) / 48.0)
        .collect();
    (w, x)
}

fn quant_w(w: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut q = vec![0i8; w.len()];
    let mut s = vec![0f32; OUT];
    for o in 0..OUT {
        let row = &w[o * IN..(o + 1) * IN];
        let mx = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        let sc = if mx > 0.0 { mx / 127.0 } else { 1.0 };
        s[o] = sc;
        for k in 0..IN {
            q[o * IN + k] = (row[k] / sc).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (q, s)
}

fn quant_x(x: &[f32], r: usize) -> (Vec<u8>, Vec<f32>) {
    let mut q = vec![64u8; r * IN];
    let mut s = vec![0f32; r];
    for i in 0..r {
        let row = &x[i * IN..(i + 1) * IN];
        let mx = row.iter().fold(0f32, |m, v| m.max(v.abs()));
        if mx == 0.0 {
            continue;
        }
        // 7-bit activations: keeps vpmaddubsw's pairwise i16 sum in range
        // (127*127*2 = 32258 < 32767) so the register-tile comparison is not
        // confounded by saturation.
        s[i] = mx / 63.0;
        for k in 0..IN {
            q[i * IN + k] = ((row[k] / s[i]).round() + 64.0).clamp(0.0, 255.0) as u8;
        }
    }
    (q, s)
}

fn reference(q: &[i8], xq: &[u8], r: usize, o: usize) -> i32 {
    let mut acc = 0i32;
    for k in 0..IN {
        acc += (xq[r * IN + k] as i32 - 64) * q[o * IN + k] as i32;
    }
    acc
}

#[target_feature(enable = "avx2,fma")]
unsafe fn f32_ymm8(w: &[f32], x: &[f32], r: usize, out: &mut [f32]) {
    let mut o = 0usize;
    while o + 8 <= OUT {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        let mut a4 = a0;
        let mut a5 = a0;
        let mut a6 = a0;
        let mut a7 = a0;
        let mut k = 0usize;
        while k + 8 <= IN {
            let xv = _mm256_loadu_ps(x.as_ptr().add(r * IN + k));
            let p = w.as_ptr().add(o * IN + k);
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(IN)), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(2 * IN)), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(3 * IN)), a3);
            a4 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(4 * IN)), a4);
            a5 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(5 * IN)), a5);
            a6 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(6 * IN)), a6);
            a7 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(p.add(7 * IN)), a7);
            k += 8;
        }
        out[o] = hsum_ps(a0);
        out[o + 1] = hsum_ps(a1);
        out[o + 2] = hsum_ps(a2);
        out[o + 3] = hsum_ps(a3);
        out[o + 4] = hsum_ps(a4);
        out[o + 5] = hsum_ps(a5);
        out[o + 6] = hsum_ps(a6);
        out[o + 7] = hsum_ps(a7);
        o += 8;
    }
}

#[inline]
unsafe fn hsum_ps(a: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(a, 1);
    let lo = _mm256_castps256_ps128(a);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    _mm_cvtss_f32(q)
}

#[inline]
unsafe fn hsum_epi32(a: __m256i) -> i32 {
    let mut t = [0i32; 8];
    _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, a);
    t.iter().sum()
}

#[target_feature(enable = "avx2")]
unsafe fn i8_ymm8(q: &[i8], xq: &[u8], r: usize, out: &mut [i32]) {
    let ones = _mm256_set1_epi16(1);
    let mut o = 0usize;
    while o + 8 <= OUT {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        let mut a4 = a0;
        let mut a5 = a0;
        let mut a6 = a0;
        let mut a7 = a0;
        let mut k = 0usize;
        while k + 32 <= IN {
            let xv = _mm256_loadu_si256(xq.as_ptr().add(r * IN + k) as *const __m256i);
            let p = q.as_ptr().add(o * IN + k);
            macro_rules! row {
                ($a:ident, $j:expr) => {{
                    let wv = _mm256_loadu_si256(p.add($j * IN) as *const __m256i);
                    let m = _mm256_maddubs_epi16(xv, wv);
                    $a = _mm256_add_epi32($a, _mm256_madd_epi16(m, ones));
                }};
            }
            row!(a0, 0);
            row!(a1, 1);
            row!(a2, 2);
            row!(a3, 3);
            row!(a4, 4);
            row!(a5, 5);
            row!(a6, 6);
            row!(a7, 7);
            k += 32;
        }
        out[o] = hsum_epi32(a0);
        out[o + 1] = hsum_epi32(a1);
        out[o + 2] = hsum_epi32(a2);
        out[o + 3] = hsum_epi32(a3);
        out[o + 4] = hsum_epi32(a4);
        out[o + 5] = hsum_epi32(a5);
        out[o + 6] = hsum_epi32(a6);
        out[o + 7] = hsum_epi32(a7);
        o += 8;
    }
}

/// Exact 8-bit: widen u8 activations and s8 weights to i16, then
/// `vpmaddwd`. No `vpmaddubsw` saturation; two 16-wide halves per 32 bytes.
/// Exact 8-bit by nibble split: x = 16*x_hi + x_lo, both nibbles <= 15, so
/// each `vpmaddubsw` pair sum is bounded by 2*15*127 = 3810 < 32767.
/// result = 16*acc_hi + acc_lo - zero_point*sum(w). Four-row tile keeps the
/// eight accumulators (hi+lo for four rows) in registers.
#[target_feature(enable = "avx2")]
unsafe fn i8_nibble_ymm4(q: &[i8], xq: &[u8], r: usize, out: &mut [i32]) {
    let ones = _mm256_set1_epi16(1);
    let mask = _mm256_set1_epi8(0x0f);
    let mut o = 0usize;
    while o + 4 <= OUT {
        let mut h0 = _mm256_setzero_si256();
        let mut h1 = h0;
        let mut h2 = h0;
        let mut h3 = h0;
        let mut l0 = h0;
        let mut l1 = h0;
        let mut l2 = h0;
        let mut l3 = h0;
        let mut k = 0usize;
        while k + 32 <= IN {
            let xv = _mm256_loadu_si256(xq.as_ptr().add(r * IN + k) as *const __m256i);
            let xlo = _mm256_and_si256(xv, mask);
            let xhi = _mm256_and_si256(_mm256_srli_epi16(xv, 4), mask);
            macro_rules! row {
                ($h:ident, $l:ident, $j:expr) => {{
                    let wv = _mm256_loadu_si256(
                        q.as_ptr().add(o * IN + ($j) * IN + k) as *const __m256i,
                    );
                    $h = _mm256_add_epi32(
                        $h,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(xhi, wv), ones),
                    );
                    $l = _mm256_add_epi32(
                        $l,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(xlo, wv), ones),
                    );
                }};
            }
            row!(h0, l0, 0);
            row!(h1, l1, 1);
            row!(h2, l2, 2);
            row!(h3, l3, 3);
            k += 32;
        }
        out[o] = 16 * hsum_epi32(h0) + hsum_epi32(l0);
        out[o + 1] = 16 * hsum_epi32(h1) + hsum_epi32(l1);
        out[o + 2] = 16 * hsum_epi32(h2) + hsum_epi32(l2);
        out[o + 3] = 16 * hsum_epi32(h3) + hsum_epi32(l3);
        o += 4;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn i8_exact_ymm8(q: &[i8], xq: &[u8], r: usize, out: &mut [i32]) {
    // matches the probe's 7-bit activation offset; the decoder path uses 128.
    let zp = _mm256_set1_epi16(64);
    let mut o = 0usize;
    while o + 8 <= OUT {
        let mut a0 = _mm256_setzero_si256();
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        let mut a4 = a0;
        let mut a5 = a0;
        let mut a6 = a0;
        let mut a7 = a0;
        let mut k = 0usize;
        while k + 32 <= IN {
            let xv = _mm256_loadu_si256(xq.as_ptr().add(r * IN + k) as *const __m256i);
            let xlo = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm256_castsi256_si128(xv)),
                zp,
            );
            let xhi = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256(xv, 1)),
                zp,
            );
            macro_rules! row {
                ($a:ident, $j:expr) => {{
                    let wv = _mm256_loadu_si256(q.as_ptr().add(o * IN + ($j) * IN + k) as *const __m256i);
                    let wlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(wv));
                    let whi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(wv, 1));
                    $a = _mm256_add_epi32($a, _mm256_madd_epi16(xlo, wlo));
                    $a = _mm256_add_epi32($a, _mm256_madd_epi16(xhi, whi));
                }};
            }
            row!(a0, 0);
            row!(a1, 1);
            row!(a2, 2);
            row!(a3, 3);
            row!(a4, 4);
            row!(a5, 5);
            row!(a6, 6);
            row!(a7, 7);
            k += 32;
        }
        out[o] = hsum_epi32(a0);
        out[o + 1] = hsum_epi32(a1);
        out[o + 2] = hsum_epi32(a2);
        out[o + 3] = hsum_epi32(a3);
        out[o + 4] = hsum_epi32(a4);
        out[o + 5] = hsum_epi32(a5);
        out[o + 6] = hsum_epi32(a6);
        out[o + 7] = hsum_epi32(a7);
        o += 8;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn i8_ymm16(q: &[i8], xq: &[u8], r: usize, out: &mut [i32]) {
    let ones = _mm256_set1_epi16(1);
    let mut o = 0usize;
    while o + 16 <= OUT {
        let mut a = [_mm256_setzero_si256(); 16];
        let mut k = 0usize;
        while k + 32 <= IN {
            let xv = _mm256_loadu_si256(xq.as_ptr().add(r * IN + k) as *const __m256i);
            for j in 0..16 {
                let wv = _mm256_loadu_si256(q.as_ptr().add((o + j) * IN + k) as *const __m256i);
                let m = _mm256_maddubs_epi16(xv, wv);
                a[j] = _mm256_add_epi32(a[j], _mm256_madd_epi16(m, ones));
            }
            k += 32;
        }
        for j in 0..16 {
            out[o + j] = hsum_epi32(a[j]);
        }
        o += 16;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn i8_xmm4(q: &[i8], xq: &[u8], r: usize, out: &mut [i32]) {
    let ones = _mm_set1_epi16(1);
    let mut o = 0usize;
    while o + 4 <= OUT {
        let mut a0 = _mm_setzero_si128();
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        let mut k = 0usize;
        while k + 16 <= IN {
            let xv = _mm_loadu_si128(xq.as_ptr().add(r * IN + k) as *const __m128i);
            let p = q.as_ptr().add(o * IN + k);
            macro_rules! row {
                ($a:ident, $j:expr) => {{
                    let wv = _mm_loadu_si128(p.add($j * IN) as *const __m128i);
                    let m = _mm_maddubs_epi16(xv, wv);
                    $a = _mm_add_epi32($a, _mm_madd_epi16(m, ones));
                }};
            }
            row!(a0, 0);
            row!(a1, 1);
            row!(a2, 2);
            row!(a3, 3);
            k += 16;
        }
        let mut t = [0i32; 4];
        _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, a0);
        out[o] = t.iter().sum();
        _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, a1);
        out[o + 1] = t.iter().sum();
        _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, a2);
        out[o + 2] = t.iter().sum();
        _mm_storeu_si128(t.as_mut_ptr() as *mut __m128i, a3);
        out[o + 3] = t.iter().sum();
        o += 4;
    }
}

fn check() {
    let (w, x) = data();
    let (q, _) = quant_w(&w);
    let (xq, _) = quant_x(&x, 1);
    let mut out = vec![0i32; OUT];
    let sw: Vec<i32> = (0..OUT)
        .map(|o| (0..IN).map(|k| q[o * IN + k] as i32).sum())
        .collect();
    unsafe {
        i8_ymm8(&q, &xq, 0, &mut out);
        for o in 0..OUT {
            assert_eq!(out[o] - 64 * sw[o], reference(&q, &xq, 0, o), "ymm8 row {o}");
        }
        i8_ymm16(&q, &xq, 0, &mut out);
        for o in 0..OUT {
            assert_eq!(out[o] - 64 * sw[o], reference(&q, &xq, 0, o), "ymm16 row {o}");
        }
        i8_xmm4(&q, &xq, 0, &mut out);
        for o in 0..OUT {
            assert_eq!(out[o] - 64 * sw[o], reference(&q, &xq, 0, o), "xmm4 row {o}");
        }
        i8_exact_ymm8(&q, &xq, 0, &mut out);
        for o in 0..OUT {
            assert_eq!(out[o], reference(&q, &xq, 0, o), "exact8 row {o}");
        }
        i8_nibble_ymm4(&q, &xq, 0, &mut out);
        for o in 0..OUT {
            assert_eq!(out[o] - 64 * sw[o], reference(&q, &xq, 0, o), "nibble row {o}");
        }
    }
    println!("# correctness: all integer variants equal the scalar reference");
}

fn bench(rows: usize, threads: usize) -> Vec<(&'static str, f64)> {
    let (w, x) = data();
    let (q, _) = quant_w(&w);
    let (xq, _) = quant_x(&x, rows);
    let mut res = Vec::new();
    for name in ["f32_ymm8", "i8_xmm4", "i8_ymm8", "i8_ymm16", "i8_exact8", "i8_nibble4"] {
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t = Instant::now();
            if threads == 1 {
                let mut out_f = vec![0f32; OUT];
                let mut out_i = vec![0i32; OUT];
                for r in 0..rows {
                    match name {
                        "f32_ymm8" => unsafe { f32_ymm8(&w, &x, r, &mut out_f) },
                        "i8_xmm4" => unsafe { i8_xmm4(&q, &xq, r, &mut out_i) },
                        "i8_ymm8" => unsafe { i8_ymm8(&q, &xq, r, &mut out_i) },
                        "i8_exact8" => unsafe { i8_exact_ymm8(&q, &xq, r, &mut out_i) },
                        "i8_nibble4" => unsafe { i8_nibble_ymm4(&q, &xq, r, &mut out_i) },
                        _ => unsafe { i8_ymm16(&q, &xq, r, &mut out_i) },
                    }
                }
                std::hint::black_box((out_f[0], out_i[0]));
            } else {
                // Row shards: each worker takes rows [th*r, (th+1)*r).
                let per = rows.div_ceil(threads);
                std::thread::scope(|sc| {
                    for th in 0..threads {
                        let (w, x, q, xq) = (&w, &x, &q, &xq);
                        sc.spawn(move || {
                            let lo = (th * per).min(rows);
                            let hi = ((th + 1) * per).min(rows);
                            let mut out_f = vec![0f32; OUT];
                            let mut out_i = vec![0i32; OUT];
                            for r in lo..hi {
                                match name {
                                    "f32_ymm8" => unsafe { f32_ymm8(w, x, r, &mut out_f) },
                                    "i8_xmm4" => unsafe { i8_xmm4(q, xq, r, &mut out_i) },
                                    "i8_ymm8" => unsafe { i8_ymm8(q, xq, r, &mut out_i) },
                                    _ => unsafe { i8_ymm16(q, xq, r, &mut out_i) },
                                }
                            }
                            std::hint::black_box((out_f[0], out_i[0]));
                        });
                    }
                });
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        res.push((name, rows as f64 / best));
    }
    res
}

fn main() {
    check();
    for &threads in &[1usize, 8] {
        for &rows in &[16usize, 32, 64, 128] {
            let r = bench(rows, threads);
            let base = r[0].1;
            println!("# rows={rows} threads={threads} (columns: rows/s, x vs f32_ymm8)");
            for (n, v) in &r {
                println!("{n} {v:.0} {:.2}x", v / base);
            }
        }
    }
}
