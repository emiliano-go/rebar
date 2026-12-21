//! Exact n-gram pointer-copy memory: store and lookup cost on CPU.
//!
//! One slot is one u64, one cache line:
//!
//! ```text
//!   bits 32..64  the n-gram key itself (orders 2-4 over byte ids < 256)
//!   bits 16..32  memory version (a bumped version makes every old slot stale)
//!   bits  8..16  count
//!   bits  0..8   the byte to copy
//! ```
//!
//! A lookup is a hit only when BOTH the key and the version match, so a hash
//! collision is a miss and never a wrong copy, and a stale entry is never
//! served. `slot = (key * ODD) >> (64 - bits)` - deterministic addressing,
//! `(key * ODD) mod 2^k` injective for odd ODD (see `Addressing.lean`).
//!
//! Build/run: rustc -O --edition 2021 copystore.rs -o copystore && ./copystore [--quick]

use std::arch::x86_64::_mm_prefetch;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

const ODD: u64 = 0x9E37_79B9_7F4A_7C15;
const HINT_T0: i32 = 3;

fn med(v: &mut [u64]) -> u64 {
    v.sort_unstable();
    v[v.len() / 2]
}

fn pct(v: &mut [u64], p: f64) -> u64 {
    v.sort_unstable();
    v[((v.len() - 1) as f64 * p).round() as usize]
}

#[inline(always)]
fn slot(key: u32, bits: u32) -> usize {
    ((key as u64).wrapping_mul(ODD) >> (64 - bits)) as usize
}

#[inline(always)]
fn pack(key: u32, ver: u16, count: u8, tok: u8) -> u64 {
    ((key as u64) << 32) | ((ver as u64) << 16) | ((count as u64) << 8) | tok as u64
}

#[inline(always)]
fn unpack(e: u64) -> (u32, u16, u8, u8) {
    ((e >> 32) as u32, (e >> 16) as u16, ((e >> 8) & 0xff) as u8, (e & 0xff) as u8)
}

struct Store {
    bits: u32,
    slots: Vec<u64>,
    ver: u16,
    /// A small sample of installed keys, so the query stream can ask n-grams
    /// that are really in the store (a random 32-bit key almost never is).
    sample: Vec<u32>,
}

impl Store {
    fn new(bits: u32) -> Store {
        Store { bits, slots: vec![0u64; 1usize << bits], ver: 1, sample: Vec::new() }
    }

    fn bytes(&self) -> usize {
        self.slots.len() * 8
    }

    /// Install `frac` of the slots with exact keys and a Zipf-ish count.
    fn fill(&mut self, seed: u64, frac: f64) {
        let mut s = seed | 1;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let n = self.slots.len();
        let want = (n as f64 * frac) as usize;
        for i in 0..want {
            let key = (rnd() & 0xffff_ffff) as u32;
            let r = rnd() % 100;
            let c = if r < 80 { 1 } else if r < 95 { 2 + (rnd() % 6) as u8 } else { 8 + (rnd() % 248) as u8 };
            let tok = (rnd() % 260) as u8;
            let sl = slot(key, self.bits);
            // later installs win, like a store rebuilt from a memory set
            self.slots[sl] = pack(key, self.ver, c, tok);
            if i % (want / 1_000_000).max(1) == 0 && self.sample.len() < 1_000_000 {
                self.sample.push(key);
            }
        }
    }

    #[inline(always)]
    fn prefetch(&self, sl: usize) {
        unsafe { _mm_prefetch(self.slots.as_ptr().add(sl) as *const i8, HINT_T0) }
    }

    /// Exact copy lookup: Some(byte) only when the key and version match.
    #[inline(always)]
    fn lookup(&self, key: u32, ver: u16) -> Option<u8> {
        let e = self.slots[slot(key, self.bits)];
        let (k, v, _c, t) = unpack(e);
        if k == key && v == ver {
            Some(t)
        } else {
            None
        }
    }
}

/// One pass over `keys`: returns (ns, lookups, hits, copied bytes).
fn run(store: &Store, keys: &[u32], prefetch: bool, ver: u16) -> (u64, u64, u64, u64) {
    let mut hits = 0u64;
    let mut sum = 0u64;
    let t0 = Instant::now();
    if prefetch {
        for chunk in keys.chunks(8) {
            for &k in chunk {
                store.prefetch(slot(k, store.bits));
            }
            for &k in chunk {
                if let Some(b) = store.lookup(k, ver) {
                    hits += 1;
                    sum += b as u64;
                }
            }
        }
    } else {
        for &k in keys {
            if let Some(b) = store.lookup(k, ver) {
                hits += 1;
                sum += b as u64;
            }
        }
    }
    let ns = t0.elapsed().as_nanos() as u64;
    black_box(sum);
    (ns, keys.len() as u64, hits, hits * 8)
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let mult = if quick { 1 } else { 4 };
    let n = 2_000_000 * mult;
    println!("# exact copy store: 8 B per slot, one cache line per lookup");
    println!("bits  table_MB  mode              ns_per_lookup  Mlookup_per_s  hit_frac");

    for &bits in &[23u32, 26, 28] {
        let mut st = Store::new(bits);
        st.fill(0xabc + bits as u64, 0.5);
        let mb = st.bytes() as f64 / 1e6;
        // Key stream: half the keys are installed (sampled from the store),
        // half are not, so both the hit and the miss path are timed.
        let keys: Vec<u32> = (0..n)
            .map(|i| {
                if i % 2 == 0 {
                    st.sample[(i / 2) % st.sample.len()]
                } else {
                    (i as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) as u32
                }
            })
            .collect();
        for (name, pf, ver) in [
            ("hit+miss", false, st.ver),
            ("hit+miss+pf", true, st.ver),
            ("stale", true, st.ver.wrapping_add(1)),
        ] {
            let (ns, cnt, hits, _) = run(&st, &keys, pf, ver);
            println!(
                "{bits:4}  {mb:8.1}  {name:16}  {:12.2}  {:12.1}  {:.3}",
                ns as f64 / cnt as f64,
                cnt as f64 / (ns as f64 / 1e9) / 1e6,
                hits as f64 / cnt as f64
            );
        }
        // Memory-injection version bump: every old slot is invalidated at
        // once, no walk over the table.
        let t0 = Instant::now();
        st.ver = st.ver.wrapping_add(1);
        let bump_ns = t0.elapsed().as_nanos();
        let (_, cnt, hits, _) = run(&st, &keys, true, st.ver);
        println!(
            "{bits:4}  {mb:8.1}  version_bump      {bump_ns:12} ns total, hits after bump {}/{}",
            hits, cnt
        );
    }

    // Shared read-only store across serving threads (every session reads it).
    {
        let mut st = Store::new(26);
        st.fill(0x77, 0.5);
        let st = Arc::new(st);
        for &threads in &[1usize, 2, 4, 8] {
            let per = 500_000;
            let t0 = Instant::now();
            let hs: Vec<_> = (0..threads)
                .map(|th| {
                    let st = st.clone();
                    std::thread::spawn(move || {
                        let mut h = 0u64;
                        for i in 0..per {
                            let k = ((th * per + i) as u64).wrapping_mul(0x2545_F491_4F6C_DD1D) as u32;
                            if st.lookup(k, st.ver).is_some() {
                                h += 1;
                            }
                        }
                        h
                    })
                })
                .collect();
            let mut h = 0u64;
            for x in hs {
                h += x.join().unwrap();
            }
            let secs = t0.elapsed().as_secs_f64();
            println!(
                "# shared copy store threads={threads}: {:.1} Mlookup/s aggregate, hits={h}",
                (threads * per) as f64 / secs / 1e6
            );
        }
    }

    // Stale/parity contract: a slot installed under one version is never
    // served under another, and a colliding key is a miss, not a wrong copy.
    {
        let mut st = Store::new(16);
        st.fill(9, 0.9);
        let installed = st.slots.iter().filter(|&&e| e != 0).count();
        let wrong: usize = st
            .slots
            .iter()
            .enumerate()
            .filter(|&(i, &e)| {
                if e == 0 {
                    return false;
                }
                let (k, _v, _c, _t) = unpack(e);
                slot(k, st.bits) != i
            })
            .count();
        let stale_served = st
            .slots
            .iter()
            .filter(|&&e| e != 0)
            .filter(|&&e| st.lookup(unpack(e).0, st.ver.wrapping_add(1)).is_some())
            .count();
        println!(
            "# contract: installed={installed} wrongly_addressed={wrong} stale_served={stale_served}"
        );
    }

    // Bytes per active parameter, reported separately.
    println!("\n# table bytes vs active parameter bytes");
    println!("active_params  active_MB_f32  copy_table_GB  table_over_active");
    for &(ap, gb) in &[(10usize, 1usize), (10, 4), (20, 8), (100, 16), (100, 64)] {
        let amb = ap as f64 * 4.0;
        println!(
            "{ap:>13}  {amb:12.0}  {gb:13}  {:16.0}x",
            gb as f64 * 1024.0 / amb
        );
    }

    // ---- the Rebar-Memory-100M serving design ------------------------------
    // 12L d768 hybrid (2 attn + 10 Mamba-2) + per-layer scalar n-gram reads;
    // 400 B of embedding-row reads per token, plus pointer-copy lookups.
    // One token's table traffic is issued as one prefetch bundle, the layout
    // the report recommends.
    {
        let mut big = Store::new(28); // 2 GB resident; the curve is flat to here
        big.fill(0x4242, 0.5);
        let lines_400b = 400 / 64 + 1; // 7 cache lines
        let copy_lookups = 3;
        let ntok = 200_000;
        let mut per_tok = Vec::with_capacity(ntok);
        let mut acc = 0u64;
        for t in 0..ntok {
            let base = (t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let t0 = Instant::now();
            // issue the whole token's addresses first
            for i in 0..lines_400b {
                let k = (base ^ (i as u64).wrapping_mul(0x1000_0001)) as u32;
                big.prefetch(slot(k, big.bits));
            }
            for i in 0..copy_lookups {
                let k = (base ^ (i as u64).wrapping_mul(0x2000_0003)) as u32;
                big.prefetch(slot(k, big.bits));
            }
            for i in 0..lines_400b {
                let k = (base ^ (i as u64).wrapping_mul(0x1000_0001)) as u32;
                if let Some(b) = big.lookup(k, big.ver) {
                    acc += b as u64;
                }
            }
            for i in 0..copy_lookups {
                let k = (base ^ (i as u64).wrapping_mul(0x2000_0003)) as u32;
                if let Some(b) = big.lookup(k, big.ver) {
                    acc += b as u64;
                }
            }
            per_tok.push(t0.elapsed().as_nanos() as u64);
        }
        black_box(acc);
        let p50 = med(&mut per_tok);
        let p99 = pct(&mut per_tok, 0.99);
        let bytes = 400.0 + copy_lookups as f64 * 8.0;
        println!("\n# design token bundle: 400 B embedding rows + {copy_lookups} copy lookups");
        println!("ns_per_token p50={p50} p99={p99}  table_tokens_per_s={:.0}  effective_GB_s={:.2}",
            1e9 / p50 as f64, bytes / p50 as f64);
    }
}
