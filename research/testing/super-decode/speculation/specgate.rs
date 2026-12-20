//! Regime-gated speculative decoding probe for finding 03.
//!
//! Everything here runs on the real Rebar decoder and the real checkpoint
//! dump. Three modes:
//!
//!   cost   - step time for n band-major rows (one weight pass) vs n
//!            token-major rows (n weight passes), n = 1..64. The per-row
//!            curve shows where weight traffic stops being the limit: flat
//!            per-row cost is the bandwidth regime, a linear tail is the
//!            compute regime.
//!   accept - prompt-lookup drafting + batched verification on several real
//!            prompts, for K = 2/4/8, with exact parity against greedy.
//!   gate   - the same loop with the finding's gate: enable speculation only
//!            while the measured cost curve says the verify rows are cheaper
//!            than the tokens they are expected to accept, and the
//!            acceptance EMA is >= 0.4. Also projects the gate to serving
//!            row counts (R rows per step) to test the "substitutes, not
//!            multipliers" prediction.
//!
//! Usage:
//!   specgate <dump.rs.bin> cost [reps]
//!   specgate <dump.rs.bin> accept [gen] [reps]
//!   specgate <dump.rs.bin> gate [k] [gen]
//!
//! REBAR_RS_F16=1 and RB_THREADS are honoured by the decoder load, so the
//! bandwidth test can be repeated on the half-weight and thread-count axes
//! without a rebuild.

use rebar_decoder::model::{Decoder, VOCAB};
use std::time::Instant;

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

extern "C" {
    fn clock_gettime(clk: i32, tp: *mut Timespec) -> i32;
}

/// Process CPU time (all threads), in seconds. Wall time on a shared host is
/// dominated by whoever else is running; CPU time is the work the decoder
/// actually did, so the regime curve uses it and keeps wall time as a
/// reported cross-check.
fn cpu_time() -> f64 {
    const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut ts);
    }
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

fn timed<F: FnOnce()>(f: F) -> (f64, f64) {
    let w0 = Instant::now();
    let c0 = cpu_time();
    f();
    (w0.elapsed().as_secs_f64(), cpu_time() - c0)
}

fn argmax(v: &[f32]) -> u16 {
    let mut best = 0usize;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best as u16
}

/// Prompt-lookup draft: longest suffix match in history, copy what
/// followed it (clamped to max_k). Zero parameters.
fn lookup_draft(history: &[u16], max_k: usize) -> Vec<u16> {
    let h = history.len();
    let max_m = 10usize.min(h.saturating_sub(1));
    for m in (2..=max_m).rev() {
        if h < 2 * m {
            continue;
        }
        let suffix = &history[h - m..];
        let mut found: Option<usize> = None;
        let mut i = 0usize;
        while i + m <= h - m {
            if &history[i..i + m] == suffix {
                found = Some(i);
            }
            i += 1;
        }
        if let Some(pos) = found {
            let src = pos + m;
            let end = (src + max_k).min(h);
            if src < end {
                return history[src..end].to_vec();
            }
        }
    }
    Vec::new()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if v.is_empty() {
        return 0.0;
    }
    v[v.len() / 2]
}

fn prompt_bytes(which: usize) -> Vec<u16> {
    let text: &[u8] = match which {
        0 => b"how many contacts do i have\ntool> ",
        1 => b"{\"tool\": \"contacts_search\", \"args\": {\"name\": \"alice\", \"",
        2 => b"def add(a, b):\n    return ",
        3 => b"the quick brown fox jumps over the lazy dog. the quick brown ",
        _ => b"abcabcabcabcabcabcabcabcabcabcabcabc",
    };
    let mut p = vec![256u16];
    p.extend(text.iter().map(|&b| b as u16));
    p
}

/// A 64-byte prompt, so the probe starts exactly on a band/tile edge and has
/// a full band of room for the batched call.
fn band_prompt() -> Vec<u16> {
    (0..64u32).map(|i| ((i * 37 + 11) % 251) as u16).collect()
}

fn band_tokens() -> Vec<u16> {
    (0..64u32).map(|i| ((i * 101 + 7) % 251) as u16).collect()
}

struct Cost {
    /// t(n), band-major, n = 0..=64 (index n).
    band: Vec<f64>,
    /// Process CPU time for the same calls.
    band_cpu: Vec<f64>,
    /// (n, min wall, median CPU) for token-major runs.
    token: Vec<(usize, f64, f64)>,
}

fn measure_cost(path: &str, reps: usize) -> Cost {
    let prompt = band_prompt();
    let toks = band_tokens();
    // One decoder: below n=64 the starting position (64) is on a tile edge,
    // so the chunk cannot close a tile and the snapshot only copies the slots
    // the chunk will touch. reset() would zero the whole KV ring instead.
    let mut d = Decoder::load(path).expect("load");
    let _ = d.prefill(&prompt);
    assert_eq!(d.position(), 64);
    for _ in 0..2 {
        let snap = d.snapshot(8);
        let _ = d.step_all(&toks[..8]);
        d.restore(snap);
    }
    let mut band = vec![0f64; 65];
    let mut band_cpu = vec![0f64; 65];
    for n in 1..=63usize {
        let mut wall = Vec::with_capacity(reps);
        let mut cpu = Vec::with_capacity(reps);
        for _ in 0..reps {
            let snap = d.snapshot(n);
            let (w, c) = timed(|| {
                let _ = d.step_all(&toks[..n]);
            });
            wall.push(w);
            cpu.push(c);
            d.restore(snap);
        }
        band[n] = wall.iter().cloned().fold(f64::INFINITY, f64::min);
        band_cpu[n] = median(&mut cpu);
    }
    // n=64 closes the tile, where a snapshot saves the whole carry: measure
    // it on a fresh decoder instead, once per rep.
    {
        let n = 64usize;
        let mut wall = Vec::with_capacity(reps);
        let mut cpu = Vec::with_capacity(reps);
        for _ in 0..reps {
            let mut d = Decoder::load(path).expect("load");
            let _ = d.prefill(&prompt);
            let (w, c) = timed(|| {
                let _ = d.step_all(&toks[..n]);
            });
            wall.push(w);
            cpu.push(c);
        }
        band[n] = wall.iter().cloned().fold(f64::INFINITY, f64::min);
        band_cpu[n] = median(&mut cpu);
    }
    let mut token = Vec::new();
    for &n in &[1usize, 2, 4, 8, 16, 32, 64] {
        let mut wall = Vec::with_capacity(reps);
        let mut cpu = Vec::with_capacity(reps);
        for _ in 0..reps {
            let mut d = Decoder::load(path).expect("load");
            let _ = d.prefill(&prompt);
            let (w, c) = timed(|| {
                for i in 0..n {
                    let _ = d.step(&toks[i..i + 1]);
                }
            });
            wall.push(w);
            cpu.push(c);
        }
        token.push((
            n,
            wall.iter().cloned().fold(f64::INFINITY, f64::min),
            median(&mut cpu),
        ));
    }
    Cost {
        band,
        band_cpu,
        token,
    }
}

fn mode_cost(path: &str, reps: usize) {
    let c = measure_cost(path, reps);
    let f16 = std::env::var("REBAR_RS_F16").unwrap_or_default();
    let threads = std::env::var("RB_THREADS").unwrap_or_else(|_| "auto".into());
    println!("# f16={f16:?} threads={threads} reps={reps}");
    println!("# n band_wall_ms band_cpu_ms band_cpu_per_row token_wall_ms token_cpu_ms token_cpu_per_row band_over_token marginal_cpu_over_cpu1");
    let c1 = c.band_cpu[1];
    for n in 1..=64usize {
        let tok = c
            .token
            .iter()
            .find(|(k, _, _)| *k == n)
            .map(|(_, w, c)| (*w, *c))
            .unwrap_or((f64::NAN, f64::NAN));
        let marg = if n >= 2 {
            (c.band_cpu[n] - c.band_cpu[n - 1]) / c1
        } else {
            f64::NAN
        };
        println!(
            "{n} {:.4} {:.4} {:.5} {:.4} {:.4} {:.5} {:.3} {:.3}",
            c.band[n] * 1e3,
            c.band_cpu[n] * 1e3,
            c.band_cpu[n] * 1e3 / n as f64,
            tok.0 * 1e3,
            tok.1 * 1e3,
            tok.1 * 1e3 / n as f64,
            if tok.1.is_finite() { tok.1 / c.band_cpu[n] } else { f64::NAN },
            marg
        );
    }
    // Ridge: first n whose marginal row costs more than half / all of a
    // standalone row.
    let first_over = |frac: f64| {
        (2..=64)
            .find(|&n| (c.band_cpu[n] - c.band_cpu[n - 1]) / c1 >= frac)
            .unwrap_or(64)
    };
    println!(
        "# ridge: marginal CPU >= 0.5*cpu1 at n={} ; >= 0.9*cpu1 at n={}",
        first_over(0.5),
        first_over(0.9)
    );
    println!(
        "# cpu: t1={:.4} ms  t8={:.4} ms  t16={:.4} ms  t64={:.4} ms  t8/t1={:.2}  t64/t1={:.2}  t64/64/t1={:.3}",
        c1 * 1e3,
        c.band_cpu[8] * 1e3,
        c.band_cpu[16] * 1e3,
        c.band_cpu[64] * 1e3,
        c.band_cpu[8] / c1,
        c.band_cpu[64] / c1,
        c.band_cpu[64] / 64.0 / c1
    );
}

/// One speculative generation run: prompt-lookup draft, batched verify,
/// longest-accepted-prefix commit. Returns (stream, drafted, accepted,
/// iterations, seconds, parity against `greedy`).
fn spec_run(
    d: &mut Decoder,
    prompt: &[u16],
    greedy: &[u16],
    gen: usize,
    k: usize,
    gate: Option<&[f64]>,
) -> (Vec<u16>, usize, usize, usize, f64, bool, usize) {
    let tile = d.tile();
    d.reset();
    let mut history: Vec<u16> = prompt.to_vec();
    let mut cur = d.step(prompt);
    let mut generated = 0usize;
    let mut drafted = 0usize;
    let mut accepted = 0usize;
    let mut iters = 0usize;
    let mut gated_on = 0usize;
    let mut alpha_ema = 0.5f64;
    let t0 = Instant::now();
    while generated < gen {
        iters += 1;
        let pos = history.len();
        let room = tile - (pos % tile);
        if room < 2 {
            let nxt = argmax(&cur);
            cur = d.step(&[nxt]);
            history.push(nxt);
            generated += 1;
            continue;
        }
        let kmax = k.min(room).min(gen - generated + 1);
        let mut draft = lookup_draft(&history, kmax);
        draft.truncate(kmax);
        if draft.is_empty() {
            let nxt = argmax(&cur);
            cur = d.step(&[nxt]);
            history.push(nxt);
            generated += 1;
            continue;
        }
        let mut enable = true;
        if let Some(cost) = gate {
            // Expected accepted tokens for this draft length at the current
            // acceptance estimate.
            let kk = draft.len();
            let e = if alpha_ema < 1.0 {
                (1.0 - alpha_ema.powi(kk as i32 + 1)) / (1.0 - alpha_ema)
            } else {
                (kk + 1) as f64
            };
            let verify = cost[(kk + 1).min(cost.len() - 1)];
            let draft_cost = 0.05 * kk as f64 * cost[1];
            enable = e * cost[1] > verify + draft_cost && alpha_ema >= 0.4;
        }
        if !enable {
            let nxt = argmax(&cur);
            cur = d.step(&[nxt]);
            history.push(nxt);
            generated += 1;
            continue;
        }
        gated_on += 1;
        let snap = d.snapshot(draft.len());
        let vrows = d.step_all(&draft);
        let pred = |i: usize, cur: &[f32], vrows: &[f32]| -> u16 {
            if i == 0 {
                argmax(cur)
            } else {
                argmax(&vrows[(i - 1) * VOCAB..i * VOCAB])
            }
        };
        let mut a = 0usize;
        while a < draft.len() && pred(a, &cur, &vrows) == draft[a] {
            a += 1;
        }
        drafted += draft.len();
        accepted += a;
        alpha_ema = 0.8 * alpha_ema + 0.2 * (a as f64 / draft.len() as f64);
        if a < draft.len() {
            let corrected = pred(a, &cur, &vrows);
            d.restore(snap);
            let mut feed: Vec<u16> = draft[..a].to_vec();
            feed.push(corrected);
            let rows = d.step_all(&feed);
            cur = rows[(feed.len() - 1) * VOCAB..feed.len() * VOCAB].to_vec();
            history.extend(feed.iter().copied());
            generated += feed.len();
        } else {
            let bonus = argmax(&vrows[(draft.len() - 1) * VOCAB..draft.len() * VOCAB]);
            let rows = d.step_all(&[bonus]);
            cur = rows[..VOCAB].to_vec();
            history.extend(draft.iter().copied());
            history.push(bonus);
            generated += draft.len() + 1;
        }
    }
    let secs = t0.elapsed().as_secs_f64();
    let parity = history.len() >= greedy.len() && history[..greedy.len()] == greedy[..];
    (history, drafted, accepted, iters, secs, parity, gated_on)
}

fn greedy_run(d: &mut Decoder, prompt: &[u16], gen: usize) -> Vec<u16> {
    d.reset();
    let mut history = prompt.to_vec();
    let mut cur = d.step(prompt);
    for _ in 0..gen {
        let nxt = argmax(&cur);
        history.push(nxt);
        cur = d.step(&[nxt]);
    }
    history
}

fn mode_accept(d: &mut Decoder, gen: usize, reps: usize) {
    println!("# prompt k gen drafted accepted alpha tokens_per_iter tok_s parity");
    for which in 0..5usize {
        let prompt = prompt_bytes(which);
        let greedy = greedy_run(d, &prompt, gen);
        for &k in &[2usize, 4, 8] {
            let mut best: Option<(f64, usize, usize, usize, bool, usize)> = None;
            for _ in 0..reps {
                let (_h, drafted, accepted, iters, secs, parity, _g) =
                    spec_run(d, &prompt, &greedy, gen, k, None);
                if best.is_none() || secs < best.unwrap().0 {
                    best = Some((secs, drafted, accepted, iters, parity, 0));
                }
            }
            let (secs, drafted, accepted, iters, parity, _) = best.unwrap();
            let alpha = accepted as f64 / drafted.max(1) as f64;
            let n = gen.min(if iters > 0 { gen } else { 0 });
            println!(
                "{} {} {} {} {} {:.3} {:.2} {:.0} {}",
                which,
                k,
                gen,
                drafted,
                accepted,
                alpha,
                (accepted + iters) as f64 / iters.max(1) as f64,
                n as f64 / secs,
                parity
            );
        }
    }
}

fn mode_gate(d: &mut Decoder, path: &str, k: usize, gen: usize) {
    let reps = 5usize;
    let c = measure_cost(path, reps);
    let t1 = c.band_cpu[1];
    let band = |n: usize| -> f64 {
        if n <= 64 {
            c.band_cpu[n]
        } else {
            ((n + 63) / 64) as f64 * c.band_cpu[64]
        }
    };
    let mut marg = vec![f64::NAN; 65];
    for n in 2..=64 {
        marg[n] = (c.band_cpu[n] - c.band_cpu[n - 1]) / t1;
    }
    println!("# t1={:.4} ms t2={:.4} t4={:.4} t8={:.4} t16={:.4} t64={:.4}", t1 * 1e3, c.band_cpu[2] * 1e3, c.band_cpu[4] * 1e3, c.band_cpu[8] * 1e3, c.band_cpu[16] * 1e3, c.band_cpu[64] * 1e3);
    println!("# ridge (marginal >= 0.5 t1) n={}", (2..=64).find(|&n| marg[n] >= 0.5).unwrap_or(64));

    let prompt = prompt_bytes(1);
    let greedy = greedy_run(d, &prompt, gen);
    // Live gate: the decision each iteration uses the measured curve.
    let (_h, dr, ac, iters, secs, parity, on) = spec_run(d, &prompt, &greedy, gen, k, Some(&c.band_cpu));
    let alpha = ac as f64 / dr.max(1) as f64;
    println!(
        "# live prompt=1 k={k} gen={gen} gate=regime drafted={dr} accepted={ac} alpha={alpha:.3} iters={iters} gated_on={on} tok_s={:.0} parity={parity}",
        gen as f64 / secs
    );
    // Ungated speculation and plain decode for the same prompt.
    let (_h, dr, ac, iters, secs, parity, _on) = spec_run(d, &prompt, &greedy, gen, k, None);
    println!(
        "# live prompt=1 k={k} gen={gen} gate=always drafted={dr} accepted={ac} alpha={:.3} iters={iters} tok_s={:.0} parity={parity}",
        ac as f64 / dr.max(1) as f64,
        gen as f64 / secs
    );
    let t0 = Instant::now();
    let _ = greedy_run(d, &prompt, gen);
    println!(
        "# live prompt=1 k={k} gen={gen} gate=off tok_s={:.0}",
        gen as f64 / t0.elapsed().as_secs_f64()
    );

    // Projection to serving row counts: baseline and verify both measured.
    println!("# proj alpha rows k E before_band after_band before_tok after_tok gate_regime");
    for &alpha in &[0.5f64, 0.8] {
        for &rows in &[1usize, 4, 8, 16, 32, 64, 128] {
            for &kk in &[2usize, 4, 8] {
                let e = (1.0 - alpha.powi(kk as i32 + 1)) / (1.0 - alpha);
                let base_before = rows as f64 * t1;
                let base_after = band(rows);
                let verify = band(rows * (kk + 1));
                let verify_tok_before = (kk + 1) as f64 * rows as f64 * t1;
                let verify_tok_after = (kk + 1) as f64 * band(rows);
                let draft = 0.05 * kk as f64 * t1;
                let sp_before = e * base_before / (verify + draft);
                let sp_after = e * base_after / (verify + draft);
                let sp_before_tok = e * base_before / (verify_tok_before + draft);
                let sp_after_tok = e * base_after / (verify_tok_after + draft);
                let gate = sp_after > 1.0;
                println!(
                    "{alpha} {rows} {kk} {e:.3} {sp_before:.2} {sp_after:.2} {sp_before_tok:.2} {sp_after_tok:.2} {gate}"
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: specgate <dump.rs.bin> cost|accept|gate [k/gen] [reps]");
        std::process::exit(2);
    }
    let mut d = match Decoder::load(&args[1]) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("specgate: {e}");
            std::process::exit(1);
        }
    };
    match args[2].as_str() {
        "cost" => {
            let reps = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(7);
            mode_cost(&args[1], reps);
        }
        "accept" => {
            let gen = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
            let reps = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(2);
            mode_accept(&mut d, gen, reps);
        }
        "gate" => {
            let k = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);
            let gen = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(128);
            mode_gate(&mut d, &args[1], k, gen);
        }
        other => {
            eprintln!("specgate: unknown mode {other}");
            std::process::exit(2);
        }
    }
}
