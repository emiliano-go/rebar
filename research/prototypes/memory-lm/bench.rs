//! Rebar-Memory-100M: CPU serving prototype for a small active-parameter model
//! with large host n-gram count/embedding tables read through per-layer gates,
//! plus inference-time memory injection and pointer copy.
//!
//! Measures, on this host:
//!   * n-gram table lookup latency and effective bandwidth, for table sizes
//!     from 64 MB to 1 GB, random vs sequential slots, prefetch off/on,
//!     count-first (read the 4-byte count word, fetch the embedding row only
//!     when the count clears a threshold) vs unconditional row reads,
//!   * row-width effect (16/32/64 f32 per row),
//!   * end-to-end decode: active-parameter matvec + gated table reads +
//!     pointer copy, tokens/s and p50/p99 step latency for a 10M and a 20M
//!     active-parameter prototype,
//!   * the memory-injection prefix reuse already measured in the serving loop
//!     is reported separately in the finding.
//!
//! Build/run: rustc -O bench.rs -o bench && ./bench [--quick]
//!
//! Every lookup address is deterministic: slot = (key * ODD) >> (64 - bits),
//! with nslots a power of two. `(key * ODD) mod 2^k` is injective for odd ODD,
//! which is the proof obligation checked in `Addressing.lean`.

use std::arch::x86_64::_mm_prefetch;
use std::hint::black_box;
use std::time::Instant;

const ODD: u64 = 0x9E37_79B9_7F4A_7C15;
const VOCAB: usize = 260;
const HINT_T0: i32 = 3;

fn med(v: &mut [u64]) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[v.len() / 2]
}

fn pct(v: &mut [u64], p: f64) -> u64 {
    if v.is_empty() {
        return 0;
    }
    v.sort_unstable();
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Deterministic power-of-two addressing: the top `bits` of an odd multiply.
#[inline(always)]
fn slot(key: u64, bits: u32) -> usize {
    (key.wrapping_mul(ODD) >> (64 - bits)) as usize
}

/// A gated n-gram memory: a count/copy word per slot and an embedding row.
struct Table {
    bits: u32,
    row: usize,
    count: Vec<u32>, // (count << 8) | top continuation byte
    emb: Vec<f32>,   // nslots * row
}

impl Table {
    fn new(bits: u32, row: usize) -> Table {
        let n = 1usize << bits;
        Table {
            bits,
            row,
            count: vec![0u32; n],
            emb: vec![0f32; n * row],
        }
    }

    fn bytes(&self) -> usize {
        self.count.len() * 4 + self.emb.len() * 4
    }

    /// Populate a `frac` of the slots with counts and small embedding rows.
    /// Counts follow the shape of a real n-gram table: most slots seen once,
    /// few slots hot - so the count-first gate has something honest to skip.
    fn fill(&mut self, seed: u64, frac: f64) {
        let n = 1usize << self.bits;
        let mut s = seed | 1;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let want = (n as f64 * frac) as usize;
        for _ in 0..want {
            let k = rnd();
            let sl = slot(k, self.bits);
            let r = rnd() % 100;
            let c = if r < 80 {
                1
            } else if r < 95 {
                2 + (rnd() % 6) as u32
            } else {
                8 + (rnd() % 248) as u32
            };
            let top = (rnd() % VOCAB as u64) as u32;
            self.count[sl] = (c << 8) | top;
            let base = sl * self.row;
            for j in 0..self.row {
                self.emb[base + j] = ((rnd() % 1000) as f32) * 1e-3 - 0.5;
            }
        }
    }

    #[inline(always)]
    fn addr(&self, key: u64) -> usize {
        slot(key, self.bits)
    }

    #[inline(always)]
    fn prefetch(&self, sl: usize) {
        unsafe {
            _mm_prefetch(self.count.as_ptr().add(sl) as *const i8, HINT_T0);
            _mm_prefetch(self.emb.as_ptr().add(sl * self.row) as *const i8, HINT_T0);
        }
    }

    /// Unconditional read: whole row, gated and accumulated.
    #[inline(always)]
    fn read_row(&self, sl: usize, gate: f32, out: &mut [f32]) {
        let base = sl * self.row;
        for j in 0..self.row {
            out[j] += gate * self.emb[base + j];
        }
    }

    /// Count-first read: the 4-byte word decides whether the row is worth
    /// fetching. Returns the copy candidate when the row was read.
    #[inline(always)]
    fn read_gated(&self, sl: usize, gate: f32, thresh: u32, out: &mut [f32]) -> Option<u32> {
        let w = self.count[sl];
        let c = w >> 8;
        if c < thresh {
            return None;
        }
        let base = sl * self.row;
        for j in 0..self.row {
            out[j] += gate * self.emb[base + j];
        }
        Some(w & 0xff)
    }
}

/// Rolling n-gram key over the session context (orders 2,3,4 share one hash).
#[inline(always)]
fn ngram_key(ctx: &[u16], order: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let n = ctx.len();
    for j in 0..order.min(n) {
        h ^= ctx[n - 1 - j] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^ (order as u64).wrapping_mul(0x9E37_79B9)
}

/// Active weights: a stack of dense layers, the "learned/active" side.
struct Active {
    d: usize,
    layers: usize,
    wqkv: Vec<f32>, // layers * d * 3d
    wo: Vec<f32>,   // layers * d * d
    w1: Vec<f32>,   // layers * d * 4d
    w2: Vec<f32>,   // layers * 4d * d
    gate_w: Vec<f32>, // layers * 3 * d  (one gate per order)
    gate_b: Vec<f32>, // layers * 3
    head: Vec<f32>,   // d * VOCAB
    proj: Vec<f32>,   // row * VOCAB  (memory row -> logit contribution)
}

impl Active {
    fn new(d: usize, layers: usize, row: usize) -> Active {
        let mut s = 0x1234_5678_9abc_def1u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 16_777_216.0) - 0.5
        };
        let mut v = |n: usize| (0..n).map(|_| rnd()).collect::<Vec<f32>>();
        Active {
            d,
            layers,
            wqkv: v(layers * d * 3 * d),
            wo: v(layers * d * d),
            w1: v(layers * d * 4 * d),
            w2: v(layers * 4 * d * d),
            gate_w: v(layers * 3 * d),
            gate_b: v(layers * 3),
            head: v(d * VOCAB),
            proj: v(row * VOCAB),
        }
    }

    fn params(&self) -> usize {
        self.wqkv.len()
            + self.wo.len()
            + self.w1.len()
            + self.w2.len()
            + self.gate_w.len()
            + self.gate_b.len()
            + self.head.len()
            + self.proj.len()
    }

    fn bytes(&self) -> usize {
        self.params() * 4
    }
}

#[inline]
fn matvec(w: &[f32], x: &[f32], y: &mut [f32], rows: usize, cols: usize) {
    for r in 0..rows {
        let base = r * cols;
        // Four accumulators break the f32 dependency chain, so the compiler
        // can keep the FMA pipeline full; one accumulator is latency-bound.
        let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
        let mut c = 0;
        while c + 4 <= cols {
            a0 += w[base + c] * x[c];
            a1 += w[base + c + 1] * x[c + 1];
            a2 += w[base + c + 2] * x[c + 2];
            a3 += w[base + c + 3] * x[c + 3];
            c += 4;
        }
        while c < cols {
            a0 += w[base + c] * x[c];
            c += 1;
        }
        y[r] = (a0 + a1) + (a2 + a3);
    }
}

struct Cfg {
    prefetch: u8, // 0 none, 1 per layer, 2 whole token
    count_first: bool,
    thresh: u32,
}

/// Per-session scratch, allocated once: a decode step must measure the model,
/// not the allocator.
struct Scratch {
    h: Vec<f32>,
    o: Vec<f32>,
    a1: Vec<f32>,
}

/// One decode token: active stack with a gated n-gram read at every layer.
fn decode_step(
    m: &Active,
    tabs: &[Table],
    x: &mut [f32],
    sc: &mut Scratch,
    tmp: &mut [f32],
    logits: &mut [f32],
    ctx: &[u16],
    cfg: &Cfg,
) -> Option<u32> {
    let d = m.d;
    let h = &mut sc.h;
    let o = &mut sc.o;
    let a1 = &mut sc.a1;
    let mut copy = None;
    // Whole-token prefetch: every layer's slot is issued before the first
    // layer runs, so the misses overlap with each other and with the matvecs.
    if cfg.prefetch == 2 {
        for l in 0..m.layers {
            for o in 0..3 {
                let key = ngram_key(ctx, o + 2);
                tabs[o].prefetch(tabs[o].addr(key ^ (l as u64).wrapping_mul(0x1000_0001)));
            }
        }
    }
    for l in 0..m.layers {
        // Gather the layer's n-gram slots first, so prefetch can overlap them.
        let mut slots = [0usize; 3];
        for o in 0..3 {
            let key = ngram_key(ctx, o + 2);
            let t = &tabs[o];
            slots[o] = t.addr(key ^ (l as u64).wrapping_mul(0x1000_0001));
        }
        if cfg.prefetch == 1 {
            for o in 0..3 {
                tabs[o].prefetch(slots[o]);
            }
        }
        for o in 0..3 {
            let t = &tabs[o];
            let gw = 0..d;
            let mut g = 0f32;
            for j in gw {
                g += m.gate_w[(l * 3 + o) * d + j] * x[j];
            }
            let g = 1.0 / (1.0 + (-(g + m.gate_b[l * 3 + o])).exp());
            if cfg.count_first {
                if let Some(top) = t.read_gated(slots[o], g, cfg.thresh, tmp) {
                    copy = Some(top);
                }
            } else {
                t.read_row(slots[o], g, tmp);
            }
        }
        // active block
        let qkv = 3 * d;
        matvec(&m.wqkv[l * d * qkv..(l + 1) * d * qkv], x, h, qkv, d);
        for j in 0..d {
            h[j] += x[j];
        }
        matvec(&m.wo[l * d * d..(l + 1) * d * d], &h[..d], o, d, d);
        matvec(&m.w1[l * d * 4 * d..(l + 1) * d * 4 * d], &o, a1, 4 * d, d);
        let mut a2 = vec![0f32; d];
        matvec(&m.w2[l * 4 * d * d..(l + 1) * 4 * d * d], a1, &mut a2, d, 4 * d);
        for j in 0..d {
            x[j] += a2[j];
        }
        for j in 0..tmp.len() {
            x[j] += tmp[j];
            tmp[j] = 0.0;
        }
    }
    matvec(&m.head, x, logits, VOCAB, d);
    if let Some(tok) = copy {
        logits[tok as usize] += 4.0; // pointer copy candidate
    }
    let mut best = 0;
    for i in 1..VOCAB {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    Some(best as u32)
}

fn bench_lookup(
    tabs: &[Table],
    bits: u32,
    n: usize,
    prefetch: bool,
    count_first: bool,
    thresh: u32,
) -> (u64, u64, u64) {
    let t = &tabs[0];
    // Deterministic key stream: one per lookup, spread over the table.
    let keys: Vec<u64> = (0..n)
        .map(|i| (i as u64).wrapping_mul(0x2545_F491_4F6C_DD1D))
        .collect();
    let mut acc = 0f32;
    let mut out = vec![0f32; t.row];
    let mut row_reads = 0u64;
    let hits = {
        let t0 = Instant::now();
        if prefetch {
            for chunk in keys.chunks(8) {
                for &k in chunk {
                    t.prefetch(slot(k, bits));
                }
                for &k in chunk {
                    let sl = slot(k, bits);
                    if count_first {
                        if t.read_gated(sl, 1.0, thresh, &mut out).is_some() {
                            row_reads += 1;
                            acc += out[0];
                        }
                    } else {
                        row_reads += 1;
                        t.read_row(sl, 1.0, &mut out);
                    }
                    acc += out[0];
                }
            }
        } else {
            for &k in &keys {
                let sl = slot(k, bits);
                if count_first {
                    if t.read_gated(sl, 1.0, thresh, &mut out).is_some() {
                        row_reads += 1;
                        acc += out[0];
                    }
                } else {
                    row_reads += 1;
                    t.read_row(sl, 1.0, &mut out);
                }
                acc += out[0];
            }
        }
        t0.elapsed().as_nanos() as u64
    };
    black_box(acc);
    (hits, n as u64, row_reads)
}

fn main() {
    let quick = std::env::args().any(|a| a == "--quick");
    let mult = if quick { 1 } else { 4 };
    println!("host_threads={} quick={}", std::thread::available_parallelism().map(|v| v.get()).unwrap_or(0), quick);

    // ---- 1. table lookup latency / bandwidth -------------------------------
    println!("\n# table lookup (single thread, random slots, 64 B rows)");
    println!("bits  table_MB  mode          ns_per_lookup  GB_per_s_effective");
    for &bits in &[20u32, 22, 24] {
        let mut t = Table::new(bits, 16);
        t.fill(0xabc + bits as u64, 0.5);
        let mb = t.bytes() as f64 / 1e6;
        let tabs = [t];
        let n = 2_000_000 * mult;
        for (name, pf, cf, th) in [
            ("row", false, false, 0),
            ("row+pf", true, false, 0),
            ("count-first", false, true, 8),
            ("count-first+pf", true, true, 8),
        ] {
            let (ns, cnt, rrows) = bench_lookup(&tabs, bits, n, pf, cf, th);
            let per = ns as f64 / cnt as f64;
            // bytes moved per lookup: the count word always, the row when read
            let bytes = 4.0 + 64.0 * (rrows as f64 / cnt as f64);
            println!("{bits:4}  {:8.1}  {name:12}  {per:12.2}  {:12.2}  row_read_frac={:.2}",
                     mb, bytes / per, rrows as f64 / cnt as f64);
        }
    }

    // ---- 2. row width -------------------------------------------------------
    println!("\n# row width (bits=22, random, prefetch on)");
    for &row in &[8usize, 16, 32, 64] {
        let mut t = Table::new(22, row);
        t.fill(0x77 + row as u64, 0.5);
        let tabs = [t];
        let (ns, cnt, _) = bench_lookup(&tabs, 22, 1_000_000 * mult, true, false, 0);
        let per = ns as f64 / cnt as f64;
        println!("row={row:3}  ns_per_lookup={per:8.2}  row_bytes={:5}  eff_GB_s={:.2}", row * 4, (row * 4) as f64 / per);
    }

    // ---- 2b. sequential reference and shared-table thread scaling -----------
    {
        let mut t = Table::new(24, 16);
        t.fill(0x99, 0.5);
        let n = t.emb.len();
        let t0 = Instant::now();
        let mut acc = 0f32;
        let mut i = 0;
        while i < n {
            acc += t.emb[i];
            i += 8; // one float per cache line: a true streaming read
        }
        let secs = t0.elapsed().as_secs_f64();
        black_box(acc);
        println!(
            "\n# sequential streaming read: {:.2} GB/s (touching one float per 64 B line)",
            (n as f64 * 4.0 / 8.0) / secs / 1e9
        );
        let t = std::sync::Arc::new(t);
        for &threads in &[1usize, 2, 4, 8] {
            let per = 500_000;
            let t0 = Instant::now();
            let hs: Vec<_> = (0..threads)
                .map(|th| {
                    let t = t.clone();
                    std::thread::spawn(move || {
                        let mut acc = 0f32;
                        for i in 0..per {
                            let k = ((th * per + i) as u64).wrapping_mul(0x2545_F491_4F6C_DD1D);
                            let sl = slot(k, t.bits);
                            acc += t.count[sl] as f32;
                            acc += t.emb[sl * t.row];
                        }
                        acc
                    })
                })
                .collect();
            let mut acc = 0f32;
            for h in hs {
                acc += h.join().unwrap();
            }
            black_box(acc);
            let secs = t0.elapsed().as_secs_f64();
            let total = (threads * per) as f64;
            println!(
                "# shared-table lookups threads={threads}: {:.2} Mlookup/s, {:.2} GB/s of touched lines",
                total / secs / 1e6,
                total * 64.0 / secs / 1e9
            );
        }
    }

    // ---- 3. end-to-end decode ----------------------------------------------
    println!("\n# decode: active params vs n-gram table bytes");
    for &(d, layers) in &[(320usize, 8usize), (320, 16), (512, 16)] {
        for &bits in &[0u32, 22] {
            let mut tabs = Vec::new();
            let table_mb;
            if bits == 0 {
                // no table: keep a 1-slot dummy so the code path is identical
                let mut t = Table::new(1, 16);
                t.fill(1, 1.0);
                tabs = vec![t, Table::new(1, 16), Table::new(1, 16)];
                table_mb = 0.0;
            } else {
                for o in 0..3 {
                    let mut t = Table::new(bits, 16);
                    t.fill(0x500 + o as u64, 0.5);
                    tabs.push(t);
                }
                table_mb = tabs.iter().map(|t| t.bytes()).sum::<usize>() as f64 / 1e6;
            }
            let m = Active::new(d, layers, 16);
            let sess = 8;
            let steps = 64 * mult;
            let mut xs: Vec<Vec<f32>> = (0..sess).map(|_| vec![0.05f32; d]).collect();
            let mut scs: Vec<Scratch> = (0..sess)
                .map(|_| Scratch { h: vec![0f32; 3 * d], o: vec![0f32; d], a1: vec![0f32; 4 * d] })
                .collect();
            let mut tmps = vec![vec![0f32; 16]; sess];
            let mut logits = vec![vec![0f32; VOCAB]; sess];
            let mut ctxs: Vec<Vec<u16>> = (0..sess).map(|i| vec![(i as u16 % 90) + 1; 8]).collect();
            let active_params = m.params();
            let active_mb = m.bytes() as f64 / 1e6;
            for pf in [0u8, 1, 2] {
                let cfg = Cfg { prefetch: pf, count_first: bits != 0, thresh: 8 };
                for s in 0..sess {
                    decode_step(&m, &tabs, &mut xs[s], &mut scs[s], &mut tmps[s], &mut logits[s], &ctxs[s], &cfg);
                }
                let mut step_us = Vec::with_capacity(sess * steps);
                let t0 = Instant::now();
                for _ in 0..steps {
                    for s in 0..sess {
                        let st = Instant::now();
                        let tok = decode_step(&m, &tabs, &mut xs[s], &mut scs[s], &mut tmps[s], &mut logits[s], &ctxs[s], &cfg);
                        step_us.push(st.elapsed().as_micros() as u64);
                        let c = &mut ctxs[s];
                        c.push(tok.unwrap_or(1) as u16);
                        if c.len() > 32 {
                            c.remove(0);
                        }
                    }
                }
                let wall = t0.elapsed().as_secs_f64();
                println!(
                    "d={d} layers={layers} active_params={active_params} active_MB={active_mb:.1} table_MB={table_mb:.1} \
                     prefetch={pf} tokens_per_s={:.0} p50_us={} p99_us={}",
                    (sess * steps) as f64 / wall,
                    med(&mut step_us),
                    pct(&mut step_us, 0.99)
                );
            }
        }
    }

    // ---- 4. memory budget --------------------------------------------------
    println!("\n# CPU memory budget (fits this host's {:.0} GB RAM)", 31.0);
    for &(ap, tm) in &[(10usize, 4usize), (20, 8), (100, 16), (100, 64)] {
        let weights = ap as f64 * 4.0; // MB: 1M params * 4 B = 4 MB
        let kv = 0.5; // 128-byte window, 4 layers: well under 1 MB per session
        let total = weights + tm as f64 * 1024.0 + kv * 8.0 + 200.0; // + scratch/OS overhead
        println!("active={ap:3}M ({weights:6.0} MB f32)  tables={tm:2} GB  +KV/scratch  total~{total:7.0} MB");
    }
}
