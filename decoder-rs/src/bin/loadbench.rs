//! Time the load alone, so the fixed cost of opening a dump is a number
//! instead of an opinion.
//!
//! Usage:
//!   loadbench <dump.rs.bin> [runs] [--step]
//!
//! Prints one line per run to stderr and the median to stdout. `--step` also
//! times the first decode after the load, which is where any lazy work the
//! loader deferred would show up.

use rebar_decoder::model::Decoder;
use std::time::Instant;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: loadbench <dump.rs.bin> [runs] [--step]");
        std::process::exit(2);
    }
    let path = &args[1];
    let runs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let step = args.iter().any(|a| a == "--step");

    let t_start = Instant::now();
    let _ = t_start;

    let mut loads = Vec::with_capacity(runs);
    let mut firsts = Vec::with_capacity(runs);
    for i in 0..runs {
        let t0 = Instant::now();
        let mut d = match Decoder::load(path) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("loadbench: {e}");
                std::process::exit(1);
            }
        };
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut first_ms = 0.0;
        if step {
            let t1 = Instant::now();
            let _ = d.step(&[65u16]);
            first_ms = t1.elapsed().as_secs_f64() * 1000.0;
        }
        eprintln!("run {i}: load {load_ms:.1} ms  first-step {first_ms:.1} ms");
        loads.push(load_ms);
        firsts.push(first_ms);
    }
    println!("load median      {:.1} ms", median(loads));
    if step {
        println!("first-step median {:.1} ms", median(firsts));
    }
}
