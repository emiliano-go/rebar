//! Weight-reuse prototype: per-row matvec vs register-blocked multi-row matmat
//! over the same weight matrix. Mimics a 3.08M-param band (2048x1536 f32,
//! 12.6 MB) with 128 concurrent rows.
use std::time::Instant;
use std::arch::x86_64::*;

fn matvec(w: &[f32], x: &[f32], out: &mut [f32], n_out: usize, n_in: usize) {
    for o in 0..n_out {
        let row = &w[o * n_in..(o + 1) * n_in];
        let mut s = 0.0f32;
        for i in 0..n_in { s += row[i] * x[i]; }
        out[o] = s;
    }
}

fn matmat_block<const R: usize>(w: &[f32], x: &[f32], out: &mut [f32], n_out: usize, n_in: usize, n_rows: usize) {
    for r0 in (0..n_rows).step_by(R) {
        let r1 = (r0 + R).min(n_rows);
        for o in 0..n_out {
            let row = &w[o * n_in..(o + 1) * n_in];
            let mut acc = [0.0f32; R];
            for i in 0..n_in {
                let wi = row[i];
                for j in 0..(r1 - r0) { acc[j] += wi * x[(r0 + j) * n_in + i]; }
            }
            for j in 0..(r1 - r0) { out[(r0 + j) * n_out + o] = acc[j]; }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn matmat8_avx2(w: &[f32], xt: &[f32], outt: &mut [f32], n_out: usize, n_in: usize, rows: usize) {
    for r0 in (0..rows).step_by(8) {
        for o in 0..n_out {
            let row = w.as_ptr().add(o * n_in);
            let mut acc = _mm256_setzero_ps();
            for i in 0..n_in {
                let wi = _mm256_set1_ps(*row.add(i));
                let xv = _mm256_loadu_ps(xt.as_ptr().add(i * rows + r0));
                acc = _mm256_fmadd_ps(wi, xv, acc);
            }
            _mm256_storeu_ps(outt.as_mut_ptr().add(o * rows + r0), acc);
        }
    }
}

fn main() {
    let n_out = 2048usize; let n_in = 1536usize;
    let rows: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(128);
    let w: Vec<f32> = (0..n_out * n_in).map(|i| ((i % 251) as f32 - 125.0) / 251.0).collect();
    let x: Vec<f32> = (0..rows * n_in).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect();
    let mut out = vec![0f32; rows * n_out];
    let wbytes = (n_out * n_in * 4) as f64;
    for (name, f) in [
        ("per_row_matvec", 0u8),
        ("block2", 2), ("block4", 4), ("block8", 8), ("block16", 16),
    ] {
        let t = Instant::now();
        let reps = 5;
        for _ in 0..reps {
            match f {
                0 => for r in 0..rows { matvec(&w, &x[r * n_in..(r + 1) * n_in], &mut out[r * n_out..(r + 1) * n_out], n_out, n_in); },
                2 => matmat_block::<2>(&w, &x, &mut out, n_out, n_in, rows),
                4 => matmat_block::<4>(&w, &x, &mut out, n_out, n_in, rows),
                8 => {
                    let padded = rows.div_ceil(8) * 8;
                    let mut xp = vec![0f32; padded * n_in];
                    xp[..rows * n_in].copy_from_slice(&x[..rows * n_in]);
                    let mut op = vec![0f32; padded * n_out];
                    matmat_block::<8>(&w, &xp, &mut op, n_out, n_in, padded);
                    out.copy_from_slice(&op[..rows * n_out]);
                }
                _ => matmat_block::<16>(&w, &x, &mut out, n_out, n_in, rows),
            }
        }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        // effective weight traffic: per-row re-reads vs once per block
        let blocks = if f == 0 { rows as f64 } else { (rows as f64 / f as f64).ceil() };
        println!("{{\"variant\":\"{}\",\"rows\":{},\"ms\":{:.3},\"gflops\":{:.1},\"weight_gb_s\":{:.1},\"weight_passes\":{:.0}}}",
            name, rows, ms,
            (2.0 * rows as f64 * n_out as f64 * n_in as f64) / (ms * 1e6),
            blocks * wbytes / (ms * 1e6),
            blocks);
    }
    // AVX2 8-row kernel over transposed inputs (row tail is not masked; run multiples of 8)
    if rows % 8 == 0 {
        let mut xt = vec![0f32; n_in * rows];
        for r in 0..rows { for i in 0..n_in { xt[i * rows + r] = x[r * n_in + i]; } }
        let mut outt = vec![0f32; n_out * rows];
        let reps = 5; let t = Instant::now();
        for _ in 0..reps { unsafe { matmat8_avx2(&w, &xt, &mut outt, n_out, n_in, rows) }; }
        let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        println!("{{\"variant\":\"block8_avx2\",\"rows\":{},\"ms\":{:.3},\"gflops\":{:.1},\"weight_gb_s\":{:.1},\"weight_passes\":{}}}",
            rows, ms, (2.0 * rows as f64 * n_out as f64 * n_in as f64) / (ms * 1e6), (rows as f64 / 8.0).ceil() * wbytes / (ms * 1e6), rows / 8);
        let mut back = vec![0f32; rows * n_out];
        for o in 0..n_out { for r in 0..rows { back[r * n_out + o] = outt[o * rows + r]; } }
        let mut ref_out = vec![0f32; rows * n_out];
        for r in 0..rows { matvec(&w, &x[r * n_in..(r + 1) * n_in], &mut ref_out[r * n_out..(r + 1) * n_out], n_out, n_in); }
        let maxd = ref_out.iter().zip(&back).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
        println!("{{\"avx2_parity_max_abs_diff\":{:.3e}}}", maxd);
    }
    // determinism check between variants
    let mut a = vec![0f32; rows * n_out]; let mut b = vec![0f32; rows * n_out];
    for r in 0..rows { matvec(&w, &x[r * n_in..(r + 1) * n_in], &mut a[r * n_out..(r + 1) * n_out], n_out, n_in); }
    matmat_block::<8>(&w, &x, &mut b, n_out, n_in, rows);
    let maxd = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
    println!("{{\"parity_max_abs_diff\":{:.3e}}}", maxd);
}
