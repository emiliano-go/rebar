//! L2-resident weight shards: does sizing each core's int8 shard to private L2
//! change the row scaling? 8 threads, each owns n_out/8 output rows and sweeps
//! them for R activation rows. i8 shard = 385 KiB (fits 512 KiB L2); f32 shard
//! = 1.54 MiB (does not). std only, pinned with taskset.
use std::thread;
use std::time::Instant;

const N_OUT: usize = 24064; // 24064 x 128 = 3,080,192 weights
const N_IN: usize = 128;
const THREADS: usize = 8;

fn worker(shard: usize, w8: &[i8], w32: &[f32], x: &[f32], rows: usize, use_i8: bool) -> f64 {
    let per = N_OUT / THREADS;
    let lo = shard * per;
    let mut acc = 0.0f64;
    for r in 0..rows {
        let xr = &x[r * N_IN..(r + 1) * N_IN];
        for o in lo..lo + per {
            let base = o * N_IN;
            let mut s = 0.0f32;
            if use_i8 {
                for i in 0..N_IN { s += (w8[base + i] as f32) * xr[i]; }
            } else {
                for i in 0..N_IN { s += w32[base + i] * xr[i]; }
            }
            acc += s as f64;
        }
    }
    acc
}

fn main() {
    let rows: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(128);
    let w8: Vec<i8> = (0..N_OUT * N_IN).map(|i| ((i % 251) as i32 - 125) as i8).collect();
    let w32: Vec<f32> = w8.iter().map(|&v| v as f32).collect();
    let x: Vec<f32> = (0..rows * N_IN).map(|i| ((i % 97) as f32 - 48.0) / 97.0).collect();
    for use_i8 in [false, true] {
        let t = Instant::now();
        let mut sum = 0.0f64;
        thread::scope(|sc| {
            let mut hs = Vec::new();
            for s in 0..THREADS {
                let (w8, w32, x) = (&w8, &w32, &x);
                hs.push(sc.spawn(move || worker(s, w8, w32, x, rows, use_i8)));
            }
            for h in hs { sum += h.join().unwrap(); }
        });
        let ms = t.elapsed().as_secs_f64() * 1e3;
        println!("{{\"variant\":\"{}\",\"rows\":{},\"ms\":{:.2},\"rows_per_s\":{:.0},\"checksum\":{:.1}}}",
                 if use_i8 { "int8_shard_l2" } else { "f32_shard_l3" }, rows, ms, rows as f64 / (ms / 1e3), sum);
    }
}
