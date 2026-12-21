//! Integer-dot vs scalar i8/f32 on per-core L2-sized shards (probe for finding 31).
//! 8 threads, each owns N_OUT/8 output rows of a 3.08M-weight matrix.
use std::arch::x86_64::*;
use std::thread;
use std::time::Instant;

const N_OUT: usize = 24064;
const N_IN: usize = 128;
const THREADS: usize = 8;

#[target_feature(enable = "avx2")]
unsafe fn dot_i8u8(w: *const i8, x: *const u8) -> i32 {
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= N_IN {
        let wv = _mm256_loadu_si256(w.add(i) as *const __m256i);
        let xv = _mm256_loadu_si256(x.add(i) as *const __m256i);
        let p16 = _mm256_maddubs_epi16(xv, wv);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
        i += 32;
    }
    let mut tmp = [0i32; 8];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc);
    let mut s: i32 = tmp.iter().sum();
    while i < N_IN {
        s += (*w.add(i) as i32) * (*x.add(i) as i32);
        i += 1;
    }
    s
}

fn quant_row(x: &[f32]) -> ([u8; N_IN], u8) {
    let m = x.iter().fold(0f32, |a, b| a.max(b.abs()));
    let scale = if m > 0.0 { 127.0 / m } else { 0.0 };
    let mut q = [0u8; N_IN];
    for i in 0..N_IN { q[i] = (x[i] * scale).round().clamp(-127.0, 127.0) as i32 as u8; }
    (q, scale as u8)
}

fn main() {
    let rows: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(128);
    let w8: Vec<i8> = (0..N_OUT * N_IN).map(|i| ((i % 251) as i32 - 125) as i8).collect();
    let w32: Vec<f32> = w8.iter().map(|&v| v as f32).collect();
    let x: Vec<f32> = (0..rows * N_IN).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect();
    for mode in ["f32", "i8", "intdot"] {
        let t = Instant::now();
        thread::scope(|sc| {
            for s in 0..THREADS {
                let (w8, w32, x) = (&w8, &w32, &x);
                sc.spawn(move || {
                    let per = N_OUT / THREADS;
                    let lo = s * per;
                    let mut acc = 0f64;
                    for r in 0..rows {
                        let xr = &x[r * N_IN..(r + 1) * N_IN];
                        if mode == "intdot" {
                            let (q, _) = quant_row(xr);
                            for o in lo..lo + per {
                                acc += unsafe { dot_i8u8(w8.as_ptr().add(o * N_IN), q.as_ptr()) } as f64;
                            }
                        } else {
                            for o in lo..lo + per {
                                let base = o * N_IN;
                                let mut v = 0f32;
                                for i in 0..N_IN {
                                    v += if mode == "f32" { w32[base + i] * xr[i] } else { (w8[base + i] as f32) * xr[i] };
                                }
                                acc += v as f64;
                            }
                        }
                    }
                    acc
                });
            }
        });
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("{{\"mode\":\"{}\",\"rows\":{},\"ms\":{:.2},\"rows_per_s\":{:.0}}}", mode, rows, ms, rows as f64 / (ms / 1e3));
    }
}
