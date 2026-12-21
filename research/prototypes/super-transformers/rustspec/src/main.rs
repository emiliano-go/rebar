//! Block-verified copy speculation with the Rust decoder's exact rollback.
//!
//! AR baseline: one `step` per byte. Speculative arm: draft up to `k` bytes
//! from an exact multi-order n-gram index over the history, verify with one
//! `step_all`, and roll back the rejected suffix with `restore(snapshot)`
//! (the parity-tested path). Measures bytes/s, parity of the emitted stream,
//! and accepted bytes per round.
//!
//! Usage: rustspec <dump.rs.bin> <prompts.txt> [max_new] [k]
//! Each prompt line is raw text; the prompt is [EOT 256] + text + "\ntool> ".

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

/// Exact multi-order draft: longest suffix match in history, copying what
/// followed its most recent occurrence.
fn copy_draft(history: &[u16], max_k: usize, orders: &[usize]) -> Vec<u16> {
    for &m in orders {
        if history.len() < 2 * m || max_k == 0 {
            continue;
        }
        let suffix = &history[history.len() - m..];
        let mut found: Option<usize> = None;
        let mut i = 0usize;
        while i + m <= history.len() - m {
            if &history[i..i + m] == suffix {
                found = Some(i);
            }
            i += 1;
        }
        if let Some(pos) = found {
            let src = pos + m;
            let end = (src + max_k).min(history.len());
            if src < end {
                return history[src..end].to_vec();
            }
        }
    }
    Vec::new()
}

/// Feed a prompt in band-sized chunks; returns the logits for the next byte.
fn prefill(d: &mut Decoder, prompt: &[u16]) -> Vec<f32> {
    let mut i = 0usize;
    let mut logits = Vec::new();
    while i < prompt.len() {
        let room = 64 - (i % 64);
        let n = room.min(prompt.len() - i);
        logits = d.step(&prompt[i..i + n]);
        i += n;
    }
    logits
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: rustspec <dump.rs.bin> <prompts.txt> [max_new] [k]");
        std::process::exit(2);
    }
    let max_new: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let draft_k: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);
    let prompts = std::fs::read_to_string(&args[2]).expect("prompts");
    let mut d = Decoder::load(&args[1]).expect("load");
    let tile = d.tile();
    let vocab = 260usize;

    let (mut ar_bytes, mut ar_time) = (0usize, 0f64);
    let (mut sp_bytes, mut sp_time) = (0usize, 0f64);
    let (mut rounds, mut accepted_total, mut parity) = (0usize, 0usize, 0usize);
    let mut rows = 0usize;

    for line in prompts.lines() {
        if line.is_empty() {
            continue;
        }
        rows += 1;
        let mut prompt: Vec<u16> = vec![256];
        prompt.extend(line.bytes().map(|b| b as u16));
        prompt.extend(b"\ntool> ".iter().map(|&b| b as u16));

        // AR baseline
        d.reset();
        let t0 = Instant::now();
        let mut logits = prefill(&mut d, &prompt);
        let mut ar_stream: Vec<u16> = Vec::new();
        for _ in 0..max_new {
            let nxt = argmax(&logits);
            if nxt == 10 || nxt == 256 {
                break;
            }
            ar_stream.push(nxt);
            logits = d.step(&[nxt]);
        }
        let dt = t0.elapsed().as_secs_f64();
        ar_time += dt;
        ar_bytes += ar_stream.len();

        // speculative arm
        d.reset();
        let mut history: Vec<u16> = prompt.clone();
        let mut cur = prefill(&mut d, &prompt);
        let t0 = Instant::now();
        let mut sp_stream: Vec<u16> = Vec::new();
        while sp_stream.len() < max_new {
            let pos = history.len();
            let room_tile = tile - (pos % tile);
            let room_band = 64 - (pos % 64);
            let budget = max_new - sp_stream.len();
            let kmax = draft_k.min(room_tile).min(room_band).min(budget);
            let mut draft = copy_draft(&history, kmax, &[6, 5, 4, 3, 2]);
            draft.truncate(kmax);
            if draft.is_empty() {
                let nxt = argmax(&cur);
                if nxt == 10 || nxt == 256 {
                    break;
                }
                cur = d.step(&[nxt]);
                history.push(nxt);
                sp_stream.push(nxt);
                continue;
            }
            let snap = d.snapshot(draft.len());
            let vrows = d.step_all(&draft);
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
            rounds += 1;
            accepted_total += a;
            if a < draft.len() {
                let corrected = pred(a, &cur, &vrows);
                d.restore(snap);
                let mut feed: Vec<u16> = draft[..a].to_vec();
                feed.push(corrected);
                let rows_out = d.step_all(&feed);
                cur = rows_out[(feed.len() - 1) * vocab..feed.len() * vocab].to_vec();
                history.extend(feed.iter().copied());
                let mut stop = false;
                for &b in feed.iter() {
                    if b == 10 || b == 256 {
                        stop = true;
                        break;
                    }
                    sp_stream.push(b);
                }
                if stop {
                    break;
                }
            } else {
                let bonus = argmax(&vrows[(draft.len() - 1) * vocab..draft.len() * vocab]);
                let rows_out = d.step_all(&[bonus]);
                cur = rows_out[..vocab].to_vec();
                history.extend(draft.iter().copied());
                history.push(bonus);
                if let Some(i) = draft.iter().position(|&b| b == 10 || b == 256) {
                    sp_stream.extend(draft[..i].iter().copied());
                    break;
                }
                sp_stream.extend(draft.iter().copied());
                if bonus == 10 || bonus == 256 {
                    break;
                }
                sp_stream.push(bonus);
            }
        }
        if let Some(i) = sp_stream.iter().position(|&b| b == 10 || b == 256) {
            sp_stream.truncate(i);
        }
        sp_stream.truncate(max_new);
        sp_time += t0.elapsed().as_secs_f64();
        sp_bytes += sp_stream.len();
        if ar_stream == sp_stream {
            parity += 1;
        } else if std::env::var("RUSTSPEC_DEBUG").is_ok() {
            let n = ar_stream.len().min(sp_stream.len());
            let div = (0..n).find(|&i| ar_stream[i] != sp_stream[i]);
            eprintln!("row {} ar_len {} sp_len {} first_div {:?}",
                      rows, ar_stream.len(), sp_stream.len(), div);
            if let Some(i) = div {
                let lo = i.saturating_sub(3);
                eprintln!("  ar {:?}", &ar_stream[lo..(i + 3).min(ar_stream.len())]);
                eprintln!("  sp {:?}", &sp_stream[lo..(i + 3).min(sp_stream.len())]);
            }
        }
    }

    println!(
        "rows {} | ar {} B / {:.3} s = {:.1} B/s | spec {} B / {:.3} s = {:.1} B/s | speedup {:.3}x",
        rows, ar_bytes, ar_time, ar_bytes as f64 / ar_time, sp_bytes, sp_time,
        sp_bytes as f64 / sp_time, (sp_bytes as f64 / sp_time) / (ar_bytes as f64 / ar_time)
    );
    println!(
        "parity {}/{} | rounds {} | mean accepted {:.3}",
        parity, rows, rounds,
        accepted_total as f64 / rounds.max(1) as f64
    );
}
