//! Memory census for the Rust decoder.
//!
//! Links the crate and installs a counting global allocator, so every
//! allocation the decoder makes - weights, scratch, KV ring - passes through
//! here. Reports live/peak bytes per phase, the large allocations with the
//! phase they were born in, and the kernel's own RSS/HWM from /proc.
//!
//! Usage: mem_census <dump.rs.bin> [prefill] [decode]
//! REBAR_RS_F16=1 and RB_POOL=0 change what is measured.

use rebar_decoder::model::Decoder;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const MAXLOG: usize = 16384;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static PHASE: AtomicUsize = AtomicUsize::new(0);
static LOG_IDX: AtomicUsize = AtomicUsize::new(0);
static LOG_SIZE: [AtomicUsize; MAXLOG] = [const { AtomicUsize::new(0) }; MAXLOG];
static LOG_PHASE: [AtomicUsize; MAXLOG] = [const { AtomicUsize::new(0) }; MAXLOG];
static PH_BYTES: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
static PH_COUNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

struct Counting;

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = System.alloc(layout);
        if !p.is_null() {
            let n = layout.size();
            let live = LIVE.fetch_add(n, Ordering::Relaxed) + n;
            let mut peak = PEAK.load(Ordering::Relaxed);
            while live > peak {
                match PEAK.compare_exchange_weak(peak, live, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => break,
                    Err(v) => peak = v,
                }
            }
            let ph = PHASE.load(Ordering::Relaxed);
            if ph < 8 {
                PH_BYTES[ph].fetch_add(n, Ordering::Relaxed);
                PH_COUNT[ph].fetch_add(1, Ordering::Relaxed);
            }
            if n >= 1024 {
                let i = LOG_IDX.fetch_add(1, Ordering::Relaxed);
                if i < MAXLOG {
                    LOG_SIZE[i].store(n, Ordering::Relaxed);
                    LOG_PHASE[i].store(ph, Ordering::Relaxed);
                }
            }
            ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        System.dealloc(ptr, layout);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = System.realloc(ptr, layout, new_size);
        if !p.is_null() {
            let old = layout.size();
            if new_size >= old {
                let n = new_size - old;
                let live = LIVE.fetch_add(n, Ordering::Relaxed) + n;
                let mut peak = PEAK.load(Ordering::Relaxed);
                while live > peak {
                    match PEAK.compare_exchange_weak(
                        peak,
                        live,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => break,
                        Err(v) => peak = v,
                    }
                }
                let ph = PHASE.load(Ordering::Relaxed);
                if ph < 8 {
                    PH_BYTES[ph].fetch_add(n, Ordering::Relaxed);
                    PH_COUNT[ph].fetch_add(1, Ordering::Relaxed);
                }
            } else {
                LIVE.fetch_sub(old - new_size, Ordering::Relaxed);
            }
            if new_size >= 1024 {
                let i = LOG_IDX.fetch_add(1, Ordering::Relaxed);
                if i < MAXLOG {
                    LOG_SIZE[i].store(new_size, Ordering::Relaxed);
                    LOG_PHASE[i].store(PHASE.load(Ordering::Relaxed), Ordering::Relaxed);
                }
            }
        }
        p
    }
}

#[global_allocator]
static A: Counting = Counting;

fn status(label: &str) {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut rss: f64 = 0.0;
    let mut hwm: f64 = 0.0;
    for line in text.lines() {
        if let Some(r) = line.strip_prefix("VmRSS:") {
            rss = r
                .split_whitespace()
                .next()
                .unwrap_or("0")
                .parse::<f64>()
                .unwrap_or(0.0);
        }
        if let Some(r) = line.strip_prefix("VmHWM:") {
            hwm = r
                .split_whitespace()
                .next()
                .unwrap_or("0")
                .parse::<f64>()
                .unwrap_or(0.0);
        }
    }
    let roll = std::fs::read_to_string("/proc/self/smaps_rollup").unwrap_or_default();
    let mut anon = 0.0;
    let mut pclean = 0.0;
    let mut pdirty = 0.0;
    let mut sh = 0.0;
    for line in roll.lines() {
        let mut it = line.split_whitespace();
        let key = it.next().unwrap_or("");
        let val: f64 = it.next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
        match key {
            "Anonymous:" => anon = val,
            "Private_Clean:" => pclean = val,
            "Private_Dirty:" => pdirty = val,
            "Shared_Clean:" | "Shared_Dirty:" => sh += val,
            _ => {}
        }
    }
    println!(
        "{label:14} live {:9.3} MB  peak {:9.3} MB  RSS {:6.1} MB  HWM {:6.1} MB  [anon {:5.1} pdir {:5.1} pcln {:4.1} shared {:4.1}] MB",
        LIVE.load(Ordering::Relaxed) as f64 / 1e6,
        PEAK.load(Ordering::Relaxed) as f64 / 1e6,
        rss / 1024.0,
        hwm / 1024.0,
        anon / 1024.0,
        pdirty / 1024.0,
        pclean / 1024.0,
        sh / 1024.0
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: mem_census <dump.rs.bin> [prefill] [decode]");
        std::process::exit(2);
    }
    let path = &args[1];
    let prefill: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let decode: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(256);
    let chunk: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1);
    println!(
        "REBAR_RS_F16={} RB_POOL={}",
        std::env::var("REBAR_RS_F16").unwrap_or_default(),
        std::env::var("RB_POOL").unwrap_or_default()
    );

    status("baseline");

    PHASE.store(1, Ordering::Relaxed);
    let mut d = match Decoder::load(path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("load: {e}");
            std::process::exit(1);
        }
    };
    PHASE.store(2, Ordering::Relaxed);
    status("after-load");

    let mut x: u32 = 0x9e37_79b9;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x % 260) as u16
    };

    PHASE.store(3, Ordering::Relaxed);
    let mut done = 0usize;
    while done < prefill {
        let n = chunk.min(prefill - done);
        let toks: Vec<u16> = (0..n).map(|_| next()).collect();
        let _ = d.step(&toks);
        done += n;
    }
    status("after-prefill");

    PHASE.store(4, Ordering::Relaxed);
    for _ in 0..decode {
        let tok = [next()];
        let _ = d.step(&tok);
    }
    PHASE.store(5, Ordering::Relaxed);
    status("after-decode");

    println!("\nphase totals (allocations >= 0 bytes, live may drop via frees):");
    let names = [
        "pre",
        "load",
        "post-load",
        "prefill",
        "decode",
        "end",
        "x",
        "y",
    ];
    for p in 0..6 {
        println!(
            "  {:<10} allocs {:>8}  bytes {:>10.3} MB",
            names[p],
            PH_COUNT[p].load(Ordering::Relaxed),
            PH_BYTES[p].load(Ordering::Relaxed) as f64 / 1e6
        );
    }

    // Large allocations grouped by (phase, size).
    let n = (LOG_IDX.load(Ordering::Relaxed)).min(MAXLOG);
    let mut v: Vec<(usize, usize)> = (0..n)
        .map(|i| {
            (
                LOG_PHASE[i].load(Ordering::Relaxed),
                LOG_SIZE[i].load(Ordering::Relaxed),
            )
        })
        .collect();
    v.sort();
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    for (ph, sz) in v.iter().copied() {
        if let Some(last) = out.last_mut() {
            if last.0 == ph && last.1 == sz {
                last.2 += 1;
                continue;
            }
        }
        out.push((ph, sz, 1));
    }
    out.sort_by(|a, b| (b.1 * b.2).cmp(&(a.1 * a.2)));
    println!("\nallocations >= 1 KB, grouped by (phase, size), top 40 by bytes:");
    println!(
        "  {:>10} {:>6} {:>8} {:>10}",
        "size", "count", "phase", "total MB"
    );
    for (ph, sz, c) in out.iter().take(40) {
        println!(
            "  {:>10} {:>6} {:>8} {:>10.4}",
            sz,
            c,
            names[*ph],
            (*sz * *c) as f64 / 1e6
        );
    }

    // Churn: allocations during the decode phase by size.
    let mut dec: Vec<usize> = v
        .iter()
        .filter(|(ph, _)| *ph == 4)
        .map(|(_, sz)| *sz)
        .collect();
    dec.sort();
    println!(
        "\ndecode-phase allocations >= 1 KB: {} (total {} B)",
        dec.len(),
        dec.iter().sum::<usize>()
    );
    let mut j = 0;
    while j < dec.len() {
        let mut k = j;
        while k < dec.len() && dec[k] == dec[j] {
            k += 1;
        }
        println!("  size {:<8} count {}", dec[j], k - j);
        j = k;
    }
}
