//! Micro-benchmark for Cactus CQ (`decoder-rs/src/cq.rs`) on realistic
//! 50M-110M encoder projection shapes (768x768, 2048x768).
use std::time::Instant;

use rebar_decoder::cq::{CqBits, CqMatrix};

fn synth(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((s >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        })
        .collect()
}

fn main() {
    let shapes = [(768usize, 768usize, "attn 768x768"), (2048, 768, "mlp 2048x768")];
    let iters = 200usize;

    for (rows, cols, label) in shapes {
        let w = synth(rows * cols, 42);
        let x = synth(cols, 7);
        let mut out = vec![0.0f32; rows];
        let fp32_mb = (rows * cols * 4) as f64 / (1024.0 * 1024.0);

        println!("=== {label} (fp32={fp32_mb:.2} MiB) ===");
        for bits in [CqBits::Two, CqBits::Three, CqBits::Four] {
            let cq = CqMatrix::quantize(&w, rows, cols, bits);
            // Warmup
            for _ in 0..10 {
                cq.matvec(&x, &mut out);
            }
            let t0 = Instant::now();
            let mut sink = 0.0f32;
            for _ in 0..iters {
                cq.matvec(&x, &mut out);
                sink += out[0];
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let mb = cq.byte_size() as f64 / (1024.0 * 1024.0);
            let gflops = (2.0 * (rows * cols) as f64) / (us * 1e3);
            let proj_350m_tok_s = gflops / 0.70; // ~0.70 GFLOP/token for 350M dense matvecs
            println!(
                "  CQ{}: {:6.3} MiB ({:.3} bpw) | {:7.1} us/matvec | {:5.2} GFLOP/s | ~{:5.1} tok/s (350M) | sink={:.3}",
                bits.bits(),
                mb,
                cq.effective_bpw(),
                us,
                gflops,
                proj_350m_tok_s,
                sink
            );
        }
    }
}
