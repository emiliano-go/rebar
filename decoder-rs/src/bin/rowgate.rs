//! Row-count sweep for the precision policy: one multi-row step at a cap,
//! timed, with the rows it produced.
//!
//! A serving step is one call for `rows` tokens, so the cost that matters is
//! the whole call, not the per-row amortisation: at small caps the fixed
//! dispatch cost dominates, at large caps the weight stream does. Running one
//! configuration per process keeps the caches, the pool and the RSS of one
//! measurement out of the next.
//!
//! Usage: rowgate <dump.rs.bin> <rows> <reps> [logits-out.f32]
//!
//! Prints one JSON object: TTFT (the first call after load), the warm
//! p50/p99, rows/s from the median, RSS and the top-1 margin of the last row.
//! `logits-out` writes every row's logits as little-endian f32 for a parity
//! comparison against another configuration.

use rebar_decoder::model::{Decoder, VOCAB};
use std::io::Write;
use std::time::Instant;

/// Process CPU time, all threads included: on a shared box wall time mostly
/// measures the neighbours, while the work this decoder does is the CPU time
/// it actually gets. Linux `CLOCK_PROCESS_CPUTIME_ID` is 2 and `timespec` is
/// two 64-bit fields on this target.
#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

extern "C" {
    fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
}

fn cpu_ms() -> f64 {
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: ts is a live timespec and the clock id is a valid POSIX clock.
    let rc = unsafe { clock_gettime(2, &mut ts) };
    assert_eq!(rc, 0, "clock_gettime failed");
    ts.tv_sec as f64 * 1e3 + ts.tv_nsec as f64 / 1e6
}

fn status_mb(field: &str) -> f64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            if let Some(kb) = rest.split_whitespace().next() {
                return kb.parse::<f64>().unwrap_or(0.0) / 1024.0;
            }
        }
    }
    0.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: rowgate <dump.rs.bin> <rows> <reps> [logits-out.f32]");
        std::process::exit(2);
    }
    let rows: usize = args[2].parse().expect("rows");
    let reps: usize = args[3].parse().expect("reps");
    let mut d = match Decoder::load(&args[1]) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("load: {e}");
            std::process::exit(3);
        }
    };
    // Deterministic, non-repeating token ids inside the vocabulary.
    let mut x: u32 = 0x9e37_79b9 ^ (rows as u32);
    let tokens: Vec<u16> = (0..rows)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 200) as u16
        })
        .collect();

    // TTFT: the first call after load pays the cold pages and the pool's
    // first dispatch, which is what a first request pays.
    let t0 = Instant::now();
    let first = d.step_all(&tokens);
    let ttft_ms = t0.elapsed().as_secs_f64() * 1e3;

    // Warm: same rows, repeated. Each rep starts from a reset position so the
    // call is identical (the tile/band clocks would otherwise move it).
    let mut times = Vec::with_capacity(reps);
    let mut cpus = Vec::with_capacity(reps);
    let mut last = first;
    for _ in 0..reps {
        d.reset();
        let c0 = cpu_ms();
        let t = Instant::now();
        last = d.step_all(&tokens);
        cpus.push(cpu_ms() - c0);
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    cpus.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p = |v: &[f64], q: f64| v[((v.len() - 1) as f64 * q) as usize];
    let p50 = p(&times, 0.50);
    let p99 = p(&times, 0.99);
    let cpu_p50 = p(&cpus, 0.50);
    let cpu_p99 = p(&cpus, 0.99);

    // Margin of the last row: the smallest top1-top2 gap over the rows is the
    // distance a precision change has to move an argmax.
    let mut min_margin = f64::INFINITY;
    for row in last.chunks(VOCAB) {
        let mut best = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &v in row {
            if v > best.0 {
                best = (v, best.0);
            } else if v > best.1 {
                best.1 = v;
            }
        }
        min_margin = min_margin.min((best.0 - best.1) as f64);
    }

    if let Some(path) = args.get(4) {
        let mut raw = Vec::with_capacity(last.len() * 4);
        for v in &last {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::File::create(path)
            .and_then(|mut f| f.write_all(&raw))
            .expect("write logits");
    }

    println!(
        "{{\"rows\":{rows},\"reps\":{reps},\"ttft_ms\":{ttft_ms:.4},\"p50_ms\":{p50:.4},\
         \"p99_ms\":{p99:.4},\"cpu_p50_ms\":{cpu_p50:.4},\"cpu_p99_ms\":{cpu_p99:.4},\
         \"rows_per_s\":{:.2},\"cpu_rows_per_s\":{:.2},\"rss_mb\":{:.2},\"hwm_mb\":{:.2},\
         \"min_margin\":{min_margin:.6}}}",
        rows as f64 * 1e3 / p50,
        rows as f64 * 1e3 / cpu_p50,
        status_mb("VmRSS:"),
        status_mb("VmHWM:"),
    );
}
