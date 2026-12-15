//! Speculative-decode probe: prompt-lookup drafting + batched
//! verification against the target decoder, vs plain sequential greedy.
//!
//! Verdict (measured, RB_WINDOW=128, rebar8_intent): mechanism correct
//! (generated streams byte-identical), but not a win for this model -
//! AMD Ryzen 7 5800X 0.72x (k=8) / 0.92x (k=32), Intel Core i5-4210U 1.18x
//! (k=8) / 0.89x (k=32), i.e. breakeven within run-to-run load noise.
//! Draft acceptance is ~52%/token (~2.8 tok/iter at k=8) and verify
//! chunks of 4-9 tokens pay full gemm packing per chunk, which only
//! amortizes at chunk>=64 (9644 vs 2370 tok/s single-step on the Ryzen 7 5800X).
//! A learned draft with >80% acceptance at len>=16 could revisit
//! this; prompt lookup cannot. step_all/snapshot/restore are kept
//! as the reusable verification substrate for such a draft.
//!
//! Usage: specbench <dump.rs.bin> [gen_tokens] [draft_k]

use rebar_decoder::model::Decoder;
use std::time::Instant;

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
/// followed it (clamped to max_k).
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

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: specbench <dump.rs.bin> [gen_tokens] [draft_k]");
        std::process::exit(2);
    }
    let gen_len: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
    let draft_k: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let mut d = Decoder::load(&args[1]).expect("load");
    let tile = d.tile();
    let vocab = 260usize;

    let text = "how many contacts do i have";
    let mut prompt: Vec<u16> = vec![256];
    prompt.extend(text.bytes().map(|b| b as u16));
    prompt.extend(b"\ntool> ".iter().map(|&b| b as u16));

    // --- sequential greedy baseline (timed, stream recorded)
    d.reset();
    let mut stream: Vec<u16> = prompt.clone();
    let t0 = Instant::now();
    let mut logits = d.step(&prompt);
    for _ in 0..gen_len {
        let nxt = argmax(&logits);
        stream.push(nxt);
        logits = d.step(&[nxt]);
    }
    let seq_s = t0.elapsed().as_secs_f64();
    println!(
        "sequential: {} tok in {:.3} s = {:.0} tok/s",
        gen_len,
        seq_s,
        gen_len as f64 / seq_s
    );

    // --- speculative loop (prompt-lookup draft, batched verify)
    d.reset();
    let mut history: Vec<u16> = prompt.clone();
    let mut cur = d.step(&prompt); // predicts history's next token
    let t0 = Instant::now();
    let mut iters = 0usize;
    let mut generated = 0usize;
    let mut accepted_total = 0usize;
    while generated < gen_len {
        iters += 1;
        let pos = history.len();
        let room_tile = tile - (pos % tile);
        let room_band = 64usize;
        let budget = gen_len - generated;
        let kmax = draft_k.min(room_tile).min(room_band).min(budget);
        let mut draft = lookup_draft(&history, kmax);
        draft.truncate(kmax);
        if draft.is_empty() {
            let nxt = argmax(&cur);
            cur = d.step(&[nxt]);
            history.push(nxt);
            generated += 1;
            continue;
        }
        let snap = d.snapshot(draft.len());
        let vrows = d.step_all(&draft);
        // predictions for draft[i]: cur for i=0, vrows[i-1] for i>=1
        let pred = |i: usize, cur: &[f32], vrows: &[f32]| -> u16 {
            if i == 0 {
                argmax(cur)
            } else {
                argmax(&vrows[(i - 1) * vocab..i * vocab])
            }
        };
        let mut a = 0usize;
        while a < draft.len() && pred(a, &cur, &vrows) == draft[a] {
            a += 1;
        }
        if a < draft.len() {
            let corrected = pred(a, &cur, &vrows);
            d.restore(snap);
            let mut feed: Vec<u16> = draft[..a].to_vec();
            feed.push(corrected);
            let rows = d.step_all(&feed);
            cur = rows[(feed.len() - 1) * vocab..feed.len() * vocab].to_vec();
            history.extend(feed.iter().copied());
            generated += feed.len();
            accepted_total += a;
        } else {
            let bonus = argmax(&vrows[(draft.len() - 1) * vocab..draft.len() * vocab]);
            let rows = d.step_all(&[bonus]);
            cur = rows[..vocab].to_vec();
            history.extend(draft.iter().copied());
            history.push(bonus);
            generated += draft.len() + 1;
            accepted_total += draft.len();
        }
    }
    let spec_s = t0.elapsed().as_secs_f64();
    let same = history.len() >= stream.len() && history[..stream.len()] == stream[..];
    println!(
        "speculative: {} tok in {:.3} s = {:.0} tok/s (iters={} accepted={} stream_match={})",
        generated,
        spec_s,
        generated as f64 / spec_s,
        iters,
        accepted_total,
        same
    );
    println!("speedup: {:.2}x", seq_s / spec_s);
    if !same {
        let n = stream.len();
        let div = (0..n.min(history.len())).find(|&i| history[i] != stream[i]);
        println!("DIVERGE at {:?}", div);
        std::process::exit(1);
    }
}
