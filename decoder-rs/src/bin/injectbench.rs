//! Cost of the general per-session injection: latency, resident bytes and
//! payload size for each delta kind, against the baseline on the same handle.
//!
//! Usage: injectbench <dump.rs.bin> [prefill_tokens] [decode_tokens] [runs]
//!
//! The host is shared, so the numbers are ratios and bounds, not absolutes.
//! Every configuration runs in the same process on a freshly reset handle;
//! the medians are over `runs` repetitions after one warmup.

use rebar_decoder::injection::{InjectKind, InjectTarget, ModuleInjection};
use rebar_decoder::model::{Decoder, FEATURE_INJECTION};
use std::time::Instant;

fn resident_mb(field: &str) -> f64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            if let Some(kb) = rest.split_whitespace().next() {
                if let Ok(v) = kb.parse::<f64>() {
                    return v / 1024.0;
                }
            }
        }
    }
    0.0
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn stream(n: usize) -> Vec<u16> {
    let mut x: u32 = 0x9e37_79b9;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 200) as u16
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: injectbench <dump.rs.bin> [prefill] [decode] [runs]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prefill: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(256);
    let decode: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let runs: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);

    let load0 = Instant::now();
    let mut d = match Decoder::load(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("injectbench: {e}");
            std::process::exit(1);
        }
    };
    let load_s = load0.elapsed().as_secs_f64();
    let dim = d.cfg.d;
    let ffn = d.cfg.ffn;
    let layers = d.cfg.layers;
    if d.features() & FEATURE_INJECTION == 0 {
        eprintln!("injectbench: this build does not report FEATURE_INJECTION");
        std::process::exit(1);
    }
    d.set_features(d.features());
    let prompt = stream(prefill);
    let warm = [1u16, 2, 3];

    let measure = |d: &mut Decoder| -> f64 {
        let mut times = Vec::with_capacity(runs);
        for _ in 0..runs {
            d.reset();
            let t0 = Instant::now();
            let _ = d.prefill(&prompt);
            for i in 0..decode {
                let _ = d.step(&[warm[i % warm.len()]]);
            }
            times.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        median(times)
    };

    // Warm the kernels and the allocator once.
    let _ = d.step(&warm);

    let base_rss = resident_mb("VmRSS:");
    let base_ms = measure(&mut d);
    let hwm_base = resident_mb("VmHWM:");

    println!(
        "load_s={load_s:.3} dim={dim} ffn={ffn} layers={layers} prefill={prefill} decode={decode} runs={runs}"
    );
    println!("baseline ms={base_ms:.3} rss_mb={base_rss:.1} hwm_mb={hwm_base:.1}");

    let cases: [(&str, InjectKind, InjectTarget, usize, usize); 6] = [
        ("bias", InjectKind::Bias, InjectTarget::Out, 1, dim),
        ("film", InjectKind::Film, InjectTarget::Out, 1, 2 * dim),
        ("steer", InjectKind::Steer, InjectTarget::Qkv, 1, 3 * dim),
        (
            "lowrank-r8",
            InjectKind::LowRank,
            InjectTarget::W1,
            8,
            8 * dim + ffn * 8,
        ),
        (
            "lowrank-r32",
            InjectKind::LowRank,
            InjectTarget::W1,
            32,
            32 * dim + ffn * 32,
        ),
        (
            "lowrank-r64",
            InjectKind::LowRank,
            InjectTarget::W2,
            64,
            64 * ffn + dim * 64,
        ),
    ];
    for (name, kind, target, rank, len) in cases {
        let (in_dim, out_dim) = match target {
            InjectTarget::Qkv => (dim, 3 * dim),
            InjectTarget::Out => (dim, dim),
            InjectTarget::W1 => (dim, ffn),
            InjectTarget::W2 => (ffn, dim),
        };
        let data: Vec<f32> = (0..len).map(|i| ((i % 13) as f32 - 6.0) * 0.002).collect();
        let (rows, cols) = match kind {
            InjectKind::Bias | InjectKind::Steer => (1, out_dim),
            InjectKind::Film => (2, out_dim),
            InjectKind::LowRank => (out_dim, in_dim),
        };
        let module = match ModuleInjection::new(kind, 1.0, &data, rows, rank, cols, in_dim, out_dim)
        {
            Ok(m) => m,
            Err(e) => {
                eprintln!("injectbench: {name}: {e:?}");
                continue;
            }
        };
        let rss0 = resident_mb("VmRSS:");
        d.injection
            .set(layers, 0, target, module)
            .expect("payload fits the bound");
        let rss1 = resident_mb("VmRSS:");
        let ms = measure(&mut d);
        let encode0 = Instant::now();
        let bytes = d.injection.encode().len();
        let encode_ms = encode0.elapsed().as_secs_f64() * 1e3;
        let mut out = vec![0f32; in_dim * out_dim + out_dim];
        let mat0 = Instant::now();
        let need = d.materialize_injection(0, target, &mut out);
        let mat_ms = mat0.elapsed().as_secs_f64() * 1e3;
        println!(
            "{name:<12} payload_floats={len:<8} rss_delta_mb={:+.1} ms={ms:.3} delta_pct={:+.2} encode_us={:.1} encode_bytes={bytes} materialize_us={:.1} materialize_floats={need}",
            rss1 - rss0,
            (ms - base_ms) / base_ms * 100.0,
            encode_ms * 1e3,
            mat_ms * 1e3
        );
        d.injection.clear();
        let _ = d.step(&warm);
    }
}
