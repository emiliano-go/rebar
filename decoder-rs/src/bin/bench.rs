//! Time one window setting end to end, so a longer reach has a price instead of
//! an opinion.
//!
//! The served loop pays for the window twice: attention reads every carried key,
//! and the carry shifts all of them at each tile edge. Both scale with the
//! window, and neither is visible in a short prompt, which is why the published
//! figure has to come from running the real model with a context that actually
//! fills the window.
//!
//! Usage:
//!   bench <dump.rs.bin> [prefill_bytes] [decode_bytes]
//!
//! RB_WINDOW picks the window (default 128, as the port had it). The prefill
//! must exceed it, or the mask never binds and every setting looks the same.

use rebar_decoder::model::Decoder;
use std::time::Instant;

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
        eprintln!("usage: bench <dump.rs.bin> [prefill_bytes] [decode_bytes]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prefill: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2048);
    let decode: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);

    let mut d = match Decoder::load(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("bench: {e}");
            std::process::exit(1);
        }
    };
    let window = d.window();

    // A stream that is not constant, so nothing can be short-circuited by
    // repetition in the tokens.
    let mut x: u32 = 0x9e37_79b9;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x % 260) as u16
    };

    let t0 = Instant::now();
    for _ in 0..prefill {
        let tok = [next()];
        let _ = d.step(&tok);
    }
    let prefill_s = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    for _ in 0..decode {
        let tok = [next()];
        let _ = d.step(&tok);
    }
    let decode_s = t1.elapsed().as_secs_f64();

    let per = |s: f64, n: usize| if n == 0 { 0.0 } else { s * 1000.0 / n as f64 };
    println!("window           {window}");
    println!(
        "prefill          {prefill} bytes  {:.1} ms  = {:.3} ms/byte",
        prefill_s * 1000.0,
        per(prefill_s, prefill)
    );
    println!(
        "decode           {decode} bytes  {:.1} ms  = {:.3} ms/byte  ({:.0} tok/s)",
        decode_s * 1000.0,
        per(decode_s, decode),
        if decode_s > 0.0 {
            decode as f64 / decode_s
        } else {
            0.0
        }
    );
    println!("resident         {:.1} MB (VmHWM)", resident_mb());
    if prefill < window {
        println!(
            "note             the prefill is shorter than the window, so the mask never filled"
        );
    }
}
