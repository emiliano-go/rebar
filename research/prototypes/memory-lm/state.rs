//! Mamba-2 state vs attention KV: footprint and serving cost at Rebar geometry.
//!
//! Geometry read from the shipped decoder: d=128, layers=8, heads=4, hd=32,
//! window=128, cap=264. Attention here is windowed, so its KV is bounded by the
//! ring; the table also reports the unwindowed per-token cost for comparison
//! with long-context hybrid models.
//!
//! Build/run: rustc -O --edition 2021 state.rs -o state && ./state [tokens]

use std::hint::black_box;
use std::time::Instant;

const D: usize = 128;
const LAYERS: usize = 8;
const HEADS: usize = 4;
const HD: usize = 32;
const WINDOW: usize = 128;
const D_STATE: usize = 16; // Mamba-2 default-ish; 64/128 reported analytically too
const D_CONV: usize = 4;

fn med(v: &mut [u64]) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}
fn pct(v: &mut [u64], p: f64) -> u64 {
    v.sort_unstable();
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// One attention step: for every layer, score the window and mix its values.
/// K/V ring is `WINDOW` rows of `HEADS * HD`.
fn attention_step(kv: &mut [f32], q: &[f32], out: &mut [f32]) {
    let row = HEADS * HD;
    let mut scores = [0f32; WINDOW];
    for l in 0..LAYERS {
        let base = l * WINDOW * row;
        for h in 0..HEADS {
            let qh = &q[h * HD..(h + 1) * HD];
            let mut best = f32::NEG_INFINITY;
            for w in 0..WINDOW {
                let kb = base + w * row + h * HD;
                let mut a = 0f32;
                for j in 0..HD {
                    a += qh[j] * kv[kb + j];
                }
                scores[w] = a;
                if a > best {
                    best = a;
                }
            }
            let mut sum = 0f32;
            for w in 0..WINDOW {
                let e = (scores[w] - best).exp();
                scores[w] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for j in 0..HD {
                let mut a = 0f32;
                for w in 0..WINDOW {
                    a += scores[w] * kv[base + w * row + h * HD + j];
                }
                out[h * HD + j] = a * inv;
            }
        }
    }
}

/// One Mamba-2 step per layer: decay the state, write the current token, read
/// it back. State is `HEADS * HD * D_STATE` floats plus a conv window.
fn mamba_step(state: &mut [f32], conv: &mut [f32], x: &[f32], out: &mut [f32], a: f32) {
    let inner = HEADS * HD;
    for l in 0..LAYERS {
        let base = l * inner * D_STATE;
        let cb = l * inner * D_CONV;
        // conv over the last D_CONV inputs (shift window)
        for i in 0..inner {
            let c = &mut conv[cb + i * D_CONV..cb + (i + 1) * D_CONV];
            for j in 0..D_CONV - 1 {
                c[j] = c[j + 1];
            }
            c[D_CONV - 1] = x[i % D];
        }
        for h in 0..HEADS {
            for j in 0..HD {
                let s = &mut state[base + (h * HD + j) * D_STATE..base + (h * HD + j + 1) * D_STATE];
                let xv = x[(h * HD + j) % D];
                let mut acc = 0f32;
                for i in 0..D_STATE {
                    s[i] = a * s[i] + xv; // selective update (one scalar decay here)
                    acc += s[i];
                }
                out[h * HD + j] = acc;
            }
        }
    }
}

fn main() {
    let tokens: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(2000);
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        ((s >> 40) as f32 / 16_777_216.0) - 0.5
    };
    let row = HEADS * HD;
    let mut kv = vec![0f32; LAYERS * WINDOW * row];
    for v in kv.iter_mut() {
        *v = rnd();
    }
    let q: Vec<f32> = (0..row).map(|_| rnd()).collect();
    let mut x: Vec<f32> = (0..D).map(|_| rnd()).collect();
    let mut out_a = vec![0f32; row];
    let mut out_m = vec![0f32; row];
    let mut state = vec![0f32; LAYERS * row * D_STATE];
    let mut conv = vec![0f32; LAYERS * row * D_CONV];

    // Warm both paths so the first-touch page faults are not in the samples.
    attention_step(&mut kv, &q, &mut out_a);
    mamba_step(&mut state, &mut conv, &x, &mut out_m, 0.99);

    let mut ta = Vec::with_capacity(tokens);
    let mut tm = Vec::with_capacity(tokens);
    for t in 0..tokens {
        let t0 = Instant::now();
        attention_step(&mut kv, &q, &mut out_a);
        ta.push(t0.elapsed().as_nanos() as u64);
        let t0 = Instant::now();
        mamba_step(&mut state, &mut conv, &x, &mut out_m, 0.99);
        tm.push(t0.elapsed().as_nanos() as u64);
        // drift the inputs like a decode loop
        let ki = t % kv.len();
        kv[ki] = out_a[t % row];
        x[t % D] = out_m[t % row];
    }
    black_box(&out_a);
    black_box(&out_m);
    let attn_kv_f32 = LAYERS * 2 * HEADS * HD * 4;
    let mamba_state_f32 = LAYERS * (HEADS * HD * D_STATE + HEADS * HD * D_CONV) * 4;
    println!("# Rebar geometry d={D} layers={LAYERS} heads={HEADS} hd={HD} window={WINDOW}");
    println!("attention_step_ns p50={} p99={} tokens_per_s={:.0}",
        med(&mut ta), pct(&mut ta, 0.99), 1e9 / med(&mut ta) as f64);
    println!("mamba2_step_ns   p50={} p99={} tokens_per_s={:.0}",
        med(&mut tm), pct(&mut tm, 0.99), 1e9 / med(&mut tm) as f64);
    println!("speedup_p50={:.2}x", med(&mut ta) as f64 / med(&mut tm) as f64);
    println!();
    println!("# footprint (f32 bytes unless noted)");
    println!("attention KV per token per layer: {} B (f32), {} B (bf16)",
        2 * HEADS * HD * 4, 2 * HEADS * HD * 2);
    println!("attention KV per token, {LAYERS} layers: {} B (f32), {} B (bf16)",
        attn_kv_f32, attn_kv_f32 / 2);
    println!("attention KV live, window {WINDOW}: {} KiB per session (f32)",
        (attn_kv_f32 * WINDOW) as f64 / 1024.0);
    println!("mamba-2 state, d_state={D_STATE}: {} KiB per session, O(1) in context (f32)",
        mamba_state_f32 as f64 / 1024.0);
    for ds in [64usize, 128] {
        let b = LAYERS * (HEADS * HD * ds + HEADS * HD * D_CONV) * 4;
        println!("mamba-2 state, d_state={ds}: {} KiB per session (f32)", b as f64 / 1024.0);
    }
    println!();
    println!("# bytes/token carried at context L (attention unwindowed vs Rebar windowed vs mamba)");
    println!("L          attn_unwindowed  attn_windowed   mamba_state_amortized");
    for l in [128usize, 1024, 32768, 1_048_576] {
        let a = attn_kv_f32 as f64 * l as f64;
        let aw = attn_kv_f32 as f64 * (WINDOW.min(l)) as f64;
        println!("{l:<10} {:>15.0}  {:>13.0}  {:>21.1}",
            a, aw, mamba_state_f32 as f64 / l as f64);
    }
}
