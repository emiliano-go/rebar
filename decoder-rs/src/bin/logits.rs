//! Feed a token stream through the port and write the logits the way the torch
//! stepper would have produced them, so a gate can compare the two.
//!
//!     logits <weights.bin> <chunk> < tokens.u16 > logits.f32
//!
//! stdin is little-endian u16 token ids (0..=259, where 256 is EOT), `chunk`
//! mimics the decode loop: 64 for a prefill chunk, 1 for one generated token.
//! The split never crosses a tile edge, which is what the stepper guarantees
//! and what `step` asserts.

use std::io::{Read, Write};

use rebar_decoder::model::{Decoder, VOCAB};

fn read_tokens() -> Vec<u16> {
    let mut raw = Vec::new();
    std::io::stdin().read_to_end(&mut raw).expect("stdin");
    raw.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: logits <weights.bin> <chunk> [--bench N]");
        std::process::exit(2);
    }
    let mut dec = match Decoder::load(&args[1]) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("load: {e}");
            std::process::exit(3);
        }
    };
    let chunk: usize = args[2].parse().expect("chunk must be a number");

    if args.len() > 3 && args[3] == "--bench" {
        let reps: usize = args[4].parse().unwrap_or(200);
        let tokens: Vec<u16> = (0..reps).map(|i| 32 + (i % 90) as u16).collect();
        let t0 = std::time::Instant::now();
        for t in tokens.iter() {
            dec.step(&[*t]);
        }
        let el = t0.elapsed();
        println!(
            "{} tokens in {:.3} s: {:.3} ms/token, {:.0} tokens/s",
            tokens.len(),
            el.as_secs_f32(),
            el.as_secs_f64() * 1000.0 / tokens.len() as f64,
            tokens.len() as f64 / el.as_secs_f64()
        );
        return;
    }

    if args.len() > 3 && args[3] == "--dump" {
        let input = read_tokens();
        dec.step(&input[..1]);
        for (name, v) in dec.trace.iter() {
            let mut line = String::from(name.as_str());
            for x in v {
                line.push(' ');
                line.push_str(&format!("{:.7}", x));
            }
            println!("{line}");
        }
        return;
    }

    let input = read_tokens();
    let stdout = std::io::stdout();
    let mut sink = stdout.lock();
    let mut i = 0usize;
    while i < input.len() {
        let t = dec.position();
        let room = 64 - (t % 64);
        let j = (i + chunk.min(room)).min(input.len());
        let logits = dec.step(&input[i..j]);
        let mut raw = Vec::with_capacity(VOCAB * 4);
        for v in logits.iter() {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        sink.write_all(&raw).expect("write");
        i = j;
    }
}
