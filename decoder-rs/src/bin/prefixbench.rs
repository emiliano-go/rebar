//! Prefix-cache and forced-run benchmark: what a restore buys over a
//! prefill, and what batching forced grammar runs buys over per-byte decode.
//!
//! Usage: prefixbench <dump.rs.bin> [runs]
//!
//! Prints medians over `runs` (default 5) repetitions, plus peak RSS and the
//! disk the cache used. The host is shared, so treat the numbers as ratios,
//! not as absolutes.

use rebar_decoder::model::Decoder;
use rebar_decoder::prefix_cache::{PrefixCache, TenantTag, DEFAULT_PAGE_SIZE};
use std::collections::HashMap;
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

/// A determinized byte grammar over literal templates, small enough to build
/// here: a state is the set of (template, position) pairs still alive.
struct Grammar {
    term: Vec<u8>,
    allowed: Vec<u8>,
    trans: Vec<u32>,
    start: usize,
    n: usize,
}

impl Grammar {
    fn literals(templates: &[&[u8]]) -> Grammar {
        let mut ids: HashMap<Vec<(usize, usize)>, usize> = HashMap::new();
        let mut states: Vec<Vec<(usize, usize)>> = Vec::new();
        let start: Vec<(usize, usize)> = (0..templates.len()).map(|ti| (ti, 0)).collect();
        states.push(start.clone());
        ids.insert(start, 0);
        let mut term = Vec::new();
        let mut allowed = Vec::new();
        let mut trans = Vec::new();
        let mut i = 0;
        while i < states.len() {
            let set = states[i].clone();
            let mut bits = [0u8; 32];
            let mut is_term = false;
            for &(ti, p) in &set {
                if p == templates[ti].len() {
                    is_term = true;
                } else {
                    let b = templates[ti][p] as usize;
                    bits[b / 8] |= 1 << (b % 8);
                }
            }
            term.push(is_term as u8);
            allowed.extend_from_slice(&bits);
            let mut row = vec![u32::MAX; 256];
            for b in 0..256 {
                if bits[b / 8] & (1 << (b % 8)) == 0 {
                    continue;
                }
                let mut next: Vec<(usize, usize)> = set
                    .iter()
                    .filter(|&&(ti, p)| p < templates[ti].len() && templates[ti][p] as usize == b)
                    .map(|&(ti, p)| (ti, p + 1))
                    .collect();
                next.sort_unstable();
                next.dedup();
                let id = match ids.get(&next) {
                    Some(&id) => id,
                    None => {
                        let id = states.len();
                        states.push(next.clone());
                        ids.insert(next, id);
                        id
                    }
                };
                row[b] = id as u32;
            }
            trans.extend_from_slice(&row);
            i += 1;
        }
        let n = states.len();
        Grammar {
            term,
            allowed,
            trans,
            start: 0,
            n,
        }
    }

    fn table(&self) -> rebar_decoder::RbMaskDfa {
        rebar_decoder::RbMaskDfa {
            n_states: self.n,
            start: self.start,
            term: self.term.as_ptr(),
            allowed: self.allowed.as_ptr(),
            trans: self.trans.as_ptr(),
        }
    }

    /// The forced head: how many bytes from the start state are the only
    /// legal choice (the same rule the batched loop uses), and how many
    /// states of the grammar are forced at all.
    fn forced_stats(&self) -> (usize, usize) {
        let mut forced_states = 0usize;
        for s in 0..self.n {
            if self.term[s] != 0 {
                continue;
            }
            let count = (0..256)
                .filter(|&b| self.allowed[s * 32 + b / 8] & (1 << (b % 8)) != 0)
                .count();
            if count == 1 {
                forced_states += 1;
            }
        }
        let mut cur = self.start;
        let mut head_run = 0usize;
        loop {
            if self.term[cur] != 0 {
                break;
            }
            let allowed: Vec<usize> = (0..256)
                .filter(|&b| self.allowed[cur * 32 + b / 8] & (1 << (b % 8)) != 0)
                .collect();
            if allowed.len() != 1 {
                break;
            }
            head_run += 1;
            let next = self.trans[cur * 256 + allowed[0]];
            if next == u32::MAX {
                break;
            }
            cur = next as usize;
        }
        (forced_states, head_run)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: prefixbench <dump.rs.bin> [runs]");
        std::process::exit(2);
    }
    let runs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let mut dec = Decoder::load(&args[1]).unwrap();
    let window = dec.window();

    // Warm up the worker pool and the page faults the first call pays.
    let warm = stream(64);
    dec.prefill(&warm);
    dec.reset();

    let tenant = TenantTag::of("bench-org", "bench-owner", "decode");
    let cache = PrefixCache::open(
        None,
        "prefixbench",
        64 << 20,
        0,
        DEFAULT_PAGE_SIZE,
    )
    .unwrap();
    let disk_root = std::env::temp_dir().join(format!(
        "rebar-prefix-bench-{}",
        std::process::id()
    ));
    let disk = PrefixCache::open(
        Some(&disk_root),
        "prefixbench",
        64 << 20,
        512 << 20,
        DEFAULT_PAGE_SIZE,
    )
    .unwrap();

    println!(
        "window {window}, page {} bytes, runs {runs}",
        DEFAULT_PAGE_SIZE
    );
    println!(
        "{:>8} {:>12} {:>12} {:>12} {:>10} {:>6} {:>10}",
        "prefix", "prefill ms", "restore ms", "disk ms", "speedup", "raw", "pages"
    );
    for &len in &[1024usize, 2048] {
        let toks = stream(len);
        let mut prefill = Vec::new();
        for _ in 0..runs {
            dec.reset();
            let t = Instant::now();
            dec.prefill(&toks);
            prefill.push(t.elapsed().as_secs_f64() * 1e3);
        }
        // One snapshot serves every timed restore.
        dec.reset();
        dec.prefill(&toks);
        cache.put(&dec, tenant, &toks).unwrap();
        disk.put(&dec, tenant, &toks).unwrap();
        let mut restore = Vec::new();
        let mut from_disk = Vec::new();
        let mut raw = Vec::new();
        let snap = dec.snapshot_full();
        for _ in 0..runs {
            dec.reset();
            let t = Instant::now();
            assert_eq!(cache.get(&mut dec, tenant, &toks), rebar_decoder::prefix_cache::GetOutcome::Hit);
            restore.push(t.elapsed().as_secs_f64() * 1e3);
            dec.reset();
            let t = Instant::now();
            assert_eq!(disk.get(&mut dec, tenant, &toks), rebar_decoder::prefix_cache::GetOutcome::Hit);
            from_disk.push(t.elapsed().as_secs_f64() * 1e3);
            dec.reset();
            let t = Instant::now();
            dec.restore(snap.clone());
            raw.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let p = median(prefill);
        let r = median(restore);
        let d = median(from_disk);
        let w = median(raw);
        println!(
            "{:>8} {:>12.2} {:>12.3} {:>12.3} {:>9.0}x {:>6.3} {:>10}",
            len,
            p,
            r,
            d,
            p / r,
            w,
            disk.stats().pages
        );
    }

    let s = disk.stats();
    println!(
        "cache: {} pages, {:.1} MiB in memory, {:.1} MiB on disk, {} entries",
        s.pages,
        s.bytes as f64 / (1 << 20) as f64,
        s.disk_bytes as f64 / (1 << 20) as f64,
        s.entries
    );

    // Constrained decode: a grammar with a forced head and a value stretch.
    let grammar = Grammar::literals(&[
        b"add milk to my shopping list",
        b"add eggs to my shopping list",
    ]);
    let (forced_states, head_run) = grammar.forced_stats();
    let t = grammar.table();
    let prompt = stream(16);
    let opts = rebar_decoder::RbSampleOpts {
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        max_new: 64,
    };
    let mut out = [0u16; 64];
    let mut per_byte = Vec::new();
    let mut batched = Vec::new();
    for _ in 0..runs {
        dec.reset();
        let mut len = 0usize;
        let t0 = Instant::now();
        let rc = rebar_decoder::rb_sample_masked(
            &mut dec as *mut Decoder,
            prompt.as_ptr(),
            prompt.len(),
            &opts,
            &t,
            out.as_mut_ptr(),
            &mut len,
        );
        per_byte.push(t0.elapsed().as_secs_f64() * 1e3);
        assert_eq!(rc, 0);
        let first = out[..len].to_vec();
        dec.reset();
        let mut len2 = 0usize;
        let t0 = Instant::now();
        let rc = rebar_decoder::rb_sample_masked_ex(
            &mut dec as *mut Decoder,
            prompt.as_ptr(),
            prompt.len(),
            &opts,
            &t,
            rebar_decoder::RB_MASKED_BATCH_FORCED,
            out.as_mut_ptr(),
            &mut len2,
        );
        batched.push(t0.elapsed().as_secs_f64() * 1e3);
        assert_eq!(rc, 0);
        assert_eq!(first, out[..len2].to_vec(), "batched sequence differs");
    }
    let p = median(per_byte);
    let b = median(batched);
    println!(
        "\nconstrained decode 64 bytes: per-byte {p:.3} ms, batched {b:.3} ms, \
         {:.2}x (forced states {forced_states}, head run {head_run})",
        p / b
    );

    drop(cache);
    drop(disk);
    let _ = std::fs::remove_dir_all(&disk_root);
    println!(
        "peak RSS {:.1} MiB (current {:.1} MiB)",
        resident_mb("VmHWM:"),
        resident_mb("VmRSS:")
    );
}
