//! Concurrent-session scaling: what happens to aggregate decode throughput
//! when several independent decoders run at once, each with its own pool.
//!
//! One decoder can either split a token across cores (latency mode) or run
//! beside other decoders (throughput mode). This measures the second: every
//! session is an independent `Decoder` on its own thread, so `RB_THREADS=1`
//! gives one core per session and larger values give each session a pool.
//!
//! Usage:
//!   scaling <dump.rs.bin> [sessions] [decode_tokens] [prefill_bytes]
//!
//! Prints per-session and aggregate numbers to stderr, the aggregate line to
//! stdout. CPU time is the process's own user+sys, so the last column is the
//! share of one core the whole run used per session.

use rebar_decoder::model::Decoder;
use std::sync::mpsc;
use std::time::Instant;

fn clock_ticks() -> u64 {
    // utime + stime of this process, in clock ticks (USER_HZ = 100 on Linux).
    let text = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let Some(rest) = text.rsplit_once(')').map(|(_, r)| r) else {
        return 0;
    };
    let f: Vec<&str> = rest.split_whitespace().collect();
    // After the comm field: state is f[0], so utime is f[11] and stime f[12].
    let utime: u64 = f.get(11).and_then(|v| v.parse().ok()).unwrap_or(0);
    let stime: u64 = f.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
    utime + stime
}

fn resident_mb() -> f64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next() {
                if let Ok(v) = kb.parse::<f64>() {
                    return v / 1024.0;
                }
            }
        }
    }
    0.0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: scaling <dump.rs.bin> [sessions] [decode_tokens] [prefill_bytes]");
        std::process::exit(2);
    }
    let path = args[1].clone();
    let sessions: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let decode: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(128);
    let prefill: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(64);

    // A stream that is not constant, so no session can be short-circuited by
    // repetition in the tokens.
    let mut x: u32 = 0x9e37_79b9;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x % 260) as u16
    };
    let prompt: Vec<u16> = (0..prefill).map(|_| next()).collect();
    let feed: Vec<u16> = (0..decode).map(|_| next()).collect();

    let t_cpu0 = clock_ticks();
    let t0 = Instant::now();
    let (tx, rx) = mpsc::channel::<Vec<f64>>();
    for sid in 0..sessions {
        let path = path.clone();
        let prompt = prompt.clone();
        let feed = feed.clone();
        let tx = tx.clone();
        std::thread::Builder::new()
            .name(format!("session-{sid}"))
            .spawn(move || {
                let mut d = match Decoder::load(&path) {
                    Ok(d) => d,
                    Err(e) => {
                        eprintln!("scaling: {e}");
                        let _ = tx.send(Vec::new());
                        return;
                    }
                };
                let warm = 8usize.min(feed.len());
                let _ = d.prefill(&prompt);
                for &t in &feed[..warm] {
                    let _ = d.step(&[t]);
                }
                d.reset();
                let _ = d.prefill(&prompt);
                let mut per = Vec::with_capacity(feed.len() - warm);
                for &t in &feed[warm..] {
                    let s = Instant::now();
                    let _ = d.step(&[t]);
                    per.push(s.elapsed().as_secs_f64() * 1000.0);
                }
                let _ = tx.send(per);
            })
            .expect("spawn");
    }
    drop(tx);
    let mut all: Vec<f64> = Vec::new();
    let mut per_session: Vec<f64> = Vec::new();
    for per in rx.iter() {
        if per.is_empty() {
            continue;
        }
        let mut sorted = per.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        per_session.push(sorted[sorted.len() / 2]);
        all.extend(per);
    }
    let wall = t0.elapsed().as_secs_f64();
    let cpu = (clock_ticks() - t_cpu0) as f64 / 100.0;
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = all.len();
    if n == 0 {
        eprintln!("scaling: no session produced tokens");
        std::process::exit(1);
    }
    let p50 = all[n / 2];
    let p95 = all[((n as f64 * 0.95) as usize).min(n - 1)];
    let tokens = n as f64;
    let agg = tokens / wall;
    println!(
        "sessions={sessions} threads={} tokens={n} wall={wall:.3}s aggregate={agg:.0} tok/s \
         p50={p50:.3}ms p95={p95:.3}ms cpu={cpu:.2}s util={:.1} cores rss={:.1}MB",
        std::env::var("RB_THREADS").unwrap_or_else(|_| "auto".into()),
        cpu / wall,
        resident_mb()
    );
    let mut ps = per_session.clone();
    ps.sort_by(|a, b| a.partial_cmp(b).unwrap());
    eprintln!(
        "per-session median of medians {:.3} ms/token, min {:.3}, max {:.3}",
        ps[ps.len() / 2],
        ps.first().copied().unwrap_or(0.0),
        ps.last().copied().unwrap_or(0.0)
    );
}
