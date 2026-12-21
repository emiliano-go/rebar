//! Serving-loop benchmark on the real decoder and the real checkpoint.
//!
//! It drives the two paths the finding compares through the same request set:
//! the serialized path (`ServeCfg::serial`, one row of forward per step, what
//! `_DECODE_LOCK` gives concurrent requests today) and the unified row stream
//! (decode + prefill rows in one band pass). Everything is measured from
//! actual rows run, not from a `max_new` upper bound.
//!
//! Usage:
//!   servebench <dump> cost [reps]
//!   servebench <dump> run <sessions> <cap> <max_new> [serial|batch] [floor] [fill]
//!   servebench <dump> parity <sessions> <cap> <max_new>
//!   servebench <dump> mixed <int> <bg> <cap> <max_new> [serial|batch]
//!   servebench <dump> idle
//!   servebench <dump> sweep <max_new>
//!   servebench <dump> fill <cap> <max_new>
//!
//! Env: RB_THREADS, REBAR_RS_F16 go through the decoder load as usual.

use rebar_decoder::model::serving_sched::{ServeCfg, ServeStats, ServingDecoder};
use rebar_decoder::model::{Decoder, State};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

extern "C" {
    fn clock_gettime(clk: i32, tp: *mut Timespec) -> i32;
}

fn cpu_time() -> Duration {
    const CLOCK_PROCESS_CPUTIME_ID: i32 = 2;
    let mut ts = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &mut ts);
    }
    Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
}

fn rss_kb() -> (u64, u64) {
    let text = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let mut cur = 0;
    let mut peak = 0;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("VmRSS:") {
            cur = v.trim().trim_end_matches(" kB").trim().parse().unwrap_or(0);
        }
        if let Some(v) = line.strip_prefix("VmHWM:") {
            peak = v.trim().trim_end_matches(" kB").trim().parse().unwrap_or(0);
        }
    }
    (cur, peak)
}

fn median(v: &mut [u64]) -> u64 {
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
    let i = ((v.len() - 1) as f64 * p).round() as usize;
    v[i]
}

fn argmax(row: &[f32]) -> u16 {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best as u16
}

/// A deterministic request stream: `n` requests, prompt lengths spread over
/// a plausible agent range, every prompt a distinct byte sequence.
fn workload(sessions: usize, max_new: usize) -> Vec<(Vec<u16>, usize)> {
    (0..sessions)
        .map(|i| {
            let len = 24 + (i * 13) % 48;
            let prompt: Vec<u16> = (0..len)
                .map(|j| ((i * 31 + j * 7) % 250 + 1) as u16)
                .collect();
            (prompt, max_new)
        })
        .collect()
}

/// Memory-injected request stream: every request carries the SAME injected
/// memory block (the shared prefix) followed by a distinct tail, the shape a
/// retrieval/engram context produces when many questions are asked against
/// one recalled memory.
fn workload_mem(sessions: usize, max_new: usize, prefix_len: usize) -> Vec<(Vec<u16>, usize)> {
    let prefix: Vec<u16> = (0..prefix_len)
        .map(|j| ((j * 37 + 11) % 250 + 1) as u16)
        .collect();
    (0..sessions)
        .map(|i| {
            let tail_len = 16 + (i * 13) % 24;
            let mut p = prefix.clone();
            p.extend((0..tail_len).map(|j| ((i * 31 + j * 7 + 200) % 250 + 1) as u16));
            (p, max_new)
        })
        .collect()
}

fn open_all(sd: &mut ServingDecoder, work: &[(Vec<u16>, usize)]) -> Vec<u64> {
    work.iter()
        .map(|(p, m)| sd.open(p.clone(), *m, false))
        .collect()
}

struct Run {
    gen: BTreeMap<u64, Vec<u16>>,
    logits: BTreeMap<u64, Vec<Vec<f32>>>,
    wall: Duration,
    cpu: Duration,
    stats: ServeStats,
}

/// Drive a decoder to completion, greedily sampling each returned row. The
/// same request set through either path produces the same answer if the
/// batch is faithful; `logits` keeps every sampled row for the comparison.
fn drive(sd: &mut ServingDecoder, stop: &[u16]) -> Run {
    let mut gen: BTreeMap<u64, Vec<u16>> = BTreeMap::new();
    let mut logits: BTreeMap<u64, Vec<Vec<f32>>> = BTreeMap::new();
    let w0 = Instant::now();
    let c0 = cpu_time();
    loop {
        let outs = sd.step();
        if outs.is_empty() && sd.in_flight() == 0 && sd.waiting() == 0 {
            break;
        }
        for o in outs {
            let tok = argmax(&o.logits);
            logits.entry(o.id).or_default().push(o.logits);
            gen.entry(o.id).or_default().push(tok);
            sd.feed(o.id, tok);
            let done = {
                let r = &sd.reqs[&o.id];
                stop.contains(&tok) || r.generated.len() >= r.max_new
            };
            if done {
                sd.finish(o.id);
            }
        }
    }
    Run {
        gen,
        logits,
        wall: w0.elapsed(),
        cpu: cpu_time() - c0,
        stats: std::mem::take(&mut sd.stats),
    }
}

fn percentiles(name: &str, v: &[u64]) {
    let mut a = v.to_vec();
    println!(
        "{name} n={} p50={} p90={} p99={} max={}",
        a.len(),
        pct(&mut a, 0.50),
        pct(&mut a, 0.90),
        pct(&mut a, 0.99),
        a.iter().copied().max().unwrap_or(0)
    );
}

fn print_run(tag: &str, r: &Run, reqs: usize) {
    let s = &r.stats;
    let wall = r.wall.as_secs_f64();
    println!("== {tag}");
    println!(
        "requests={reqs} steps={} rows={} decode_rows={} prefill_rows={} admitted={} finished={} emitted={}",
        s.steps, s.rows, s.decode_rows, s.prefill_rows, s.admitted, s.finished, s.emitted
    );
    println!(
        "rows_per_step={:.2} rows_per_s={:.0} decode_per_step={:.2} max_rows={}",
        s.rows as f64 / s.steps.max(1) as f64,
        s.rows as f64 / wall,
        s.decode_rows as f64 / s.steps.max(1) as f64,
        s.max_rows
    );
    println!(
        "wall_s={:.3} cpu_s={:.3} cores={:.2} tokens_per_s={:.1}",
        wall,
        r.cpu.as_secs_f64(),
        r.cpu.as_secs_f64() / wall.max(1e-9),
        s.emitted as f64 / wall
    );
    let hist: Vec<String> = s
        .rows_hist
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, c)| format!("{i}:{c}"))
        .collect();
    println!("rows_hist {}", hist.join(" "));
    let dhist: Vec<String> = s
        .decode_hist
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0)
        .map(|(i, c)| format!("{i}:{c}"))
        .collect();
    println!("decode_hist {}", dhist.join(" "));
    println!(
        "max_waiting={} steps_with_queue={} max_int_sessions={} max_bg_sessions={}",
        s.max_waiting, s.steps_with_queue, s.max_int_sessions, s.max_bg_sessions
    );
    percentiles("step_us", &s.step_us);
    percentiles("token_us", &s.tok_us);
    percentiles("token_int_us", &s.tok_int_us);
    percentiles("token_bg_us", &s.tok_bg_us);
    percentiles("ttft_us", &s.ttft_us);
    percentiles("e2e_us", &s.e2e_us);
    percentiles("ttft_int_us", &s.ttft_int_us);
    percentiles("e2e_int_us", &s.e2e_int_us);
    percentiles("ttft_bg_us", &s.ttft_bg_us);
    percentiles("e2e_bg_us", &s.e2e_bg_us);
}

fn cost(dump: &str, reps: usize) {
    let dec = Decoder::load(dump).unwrap();
    let cfg = dec.cfg;
    let mut sd = ServingDecoder::new(dec, ServeCfg::new(cfg.band));
    let ns = [1usize, 2, 4, 8, 16, 24, 32, 48, 64];
    let max = *ns.iter().max().unwrap();
    let mut sess: Vec<State> = (0..max).map(|_| State::fresh(&cfg)).collect();
    println!("n wall_ms cpu_ms ms_per_row rows_per_s_cpu");
    for &n in &ns {
        // Warm every session with a short prefill so the ring is not empty.
        if sess[n - 1].position() == 0 {
            let rows: Vec<(u32, u16)> = (0..n)
                .map(|i| (i as u32, (i as u16 % 90) + 1))
                .collect();
            sd.dec.step_rows(&mut sess, &rows);
        }
        let mut wall = Vec::new();
        let mut cpu = Vec::new();
        for _ in 0..reps {
            let rows: Vec<(u32, u16)> = (0..n).map(|i| (i as u32, ((i * 7) % 90 + 1) as u16)).collect();
            let w0 = Instant::now();
            let c0 = cpu_time();
            sd.dec.step_rows(&mut sess, &rows);
            wall.push(w0.elapsed().as_micros() as u64);
            cpu.push((cpu_time() - c0).as_micros() as u64);
        }
        let w = median(&mut wall) as f64 / 1000.0;
        let c = median(&mut cpu) as f64 / 1000.0;
        println!(
            "{n} {w:.2} {c:.2} {:.3} {:.0}",
            c / n as f64,
            n as f64 / (c / 1000.0)
        );
    }
    let (_, peak) = rss_kb();
    println!("rss_peak_kb {peak}");
}

fn run_one(
    dump: &str,
    sessions: usize,
    cap: usize,
    max_new: usize,
    serial: bool,
    floor: usize,
    fill: usize,
) {
    let dec = Decoder::load(dump).unwrap();
    let mut cfg = ServeCfg::new(cap);
    cfg.serial = serial;
    cfg.floor = floor;
    cfg.fill = fill;
    let mut sd = ServingDecoder::new(dec, cfg);
    let work = workload(sessions, max_new);
    open_all(&mut sd, &work);
    let stop = [256u16];
    let r = drive(&mut sd, &stop);
    print_run(
        &format!(
            "{} sessions={sessions} cap={cap} floor={floor} fill={fill}",
            if serial { "serial" } else { "batch" }
        ),
        &r,
        sessions,
    );
    let (_, peak) = rss_kb();
    println!("rss_peak_kb {peak}");
}

/// Memory-injected serving: `plain` re-prefills the shared memory block for
/// every request, `template` prefills it once and seeds each session from the
/// saved state. Same requests, same decoder, so the token digest must match.
fn run_mem(
    dump: &str,
    sessions: usize,
    cap: usize,
    max_new: usize,
    prefix_len: usize,
    template: bool,
) {
    let dec = Decoder::load(dump).unwrap();
    let mut cfg = ServeCfg::new(cap);
    cfg.memory_prefix = if template { prefix_len } else { 0 };
    let mut sd = ServingDecoder::new(dec, cfg);
    let work = workload_mem(sessions, max_new, prefix_len);
    open_all(&mut sd, &work);
    let stop = [256u16];
    let r = drive(&mut sd, &stop);
    print_run(
        &format!(
            "mem {} sessions={sessions} cap={cap} prefix={prefix_len}",
            if template { "template" } else { "plain" }
        ),
        &r,
        sessions,
    );
    let mut digest: u64 = 1469598103934665603;
    for (id, toks) in &r.gen {
        digest ^= *id;
        for &t in toks {
            digest = (digest ^ t as u64).wrapping_mul(1099511628211);
        }
    }
    println!(
        "digest={digest:016x} template_builds={} hits={} misses={} build_us={} clone_us={}",
        sd.template_builds,
        sd.template_hits,
        sd.template_misses,
        sd.template_build_us,
        sd.template_clone_us
    );
}

fn parity(dump: &str, sessions: usize, cap: usize, max_new: usize) {
    let work = workload(sessions, max_new);
    let stop = [256u16];
    let dec = Decoder::load(dump).unwrap();
    let mut cs = ServeCfg::new(cap);
    cs.serial = true;
    let mut sd_s = ServingDecoder::new(dec, cs);
    open_all(&mut sd_s, &work);
    let rs = drive(&mut sd_s, &stop);

    let dec = Decoder::load(dump).unwrap();
    let mut cb = ServeCfg::new(cap);
    cb.serial = false;
    let mut sd_b = ServingDecoder::new(dec, cb);
    open_all(&mut sd_b, &work);
    let rb = drive(&mut sd_b, &stop);

    let mut same = 0;
    let mut diff = Vec::new();
    for (id, g) in &rs.gen {
        if rb.gen.get(id) == Some(g) {
            same += 1;
        } else {
            diff.push(*id);
        }
    }
    let mut worst = 0f32;
    let mut flips = 0usize;
    let mut rows = 0usize;
    for (id, ls) in &rs.logits {
        let Some(lb) = rb.logits.get(id) else { continue };
        for (a, b) in ls.iter().zip(lb) {
            rows += 1;
            let mut m = 0f32;
            for (x, y) in a.iter().zip(b) {
                m = m.max((x - y).abs());
            }
            worst = worst.max(m);
            if argmax(a) != argmax(b) {
                flips += 1;
            }
        }
    }
    println!("== parity sessions={sessions} cap={cap} max_new={max_new}");
    println!("requests={sessions} rows={rows} exact_sequences={same} differing={}", diff.len());
    println!("max_logit_diff={worst:e} argmax_flips={flips}");
    println!(
        "serial_rows_per_s={:.0} batch_rows_per_s={:.0}",
        rs.stats.rows as f64 / rs.wall.as_secs_f64(),
        rb.stats.rows as f64 / rb.wall.as_secs_f64()
    );
}

fn mixed(dump: &str, int: usize, bg: usize, cap: usize, max_new: usize, serial: bool) {
    let dec = Decoder::load(dump).unwrap();
    let mut cfg = ServeCfg::new(cap);
    cfg.serial = serial;
    let mut sd = ServingDecoder::new(dec, cfg);
    for (i, (p, m)) in workload(int + bg, max_new).iter().enumerate() {
        sd.open(p.clone(), *m, i < int);
    }
    let stop = [256u16];
    let r = drive(&mut sd, &stop);
    print_run(
        &format!("mixed int={int} bg={bg} cap={cap} {}", if serial { "serial" } else { "batch" }),
        &r,
        int + bg,
    );
}

/// Attention-sweep cost with the row-parallel sweep off and on, alternated in
/// one process so host drift cannot be mistaken for the flag's effect.
fn attn(dump: &str, rows: usize, reps: usize) {
    let dec = Decoder::load(dump).unwrap();
    let cfg = dec.cfg;
    let mut sd = ServingDecoder::new(dec, ServeCfg::new(cfg.band));
    let mut sess: Vec<State> = (0..rows).map(|_| State::fresh(&cfg)).collect();
    // Warm to a full carried window: attention cost scales with the ring.
    for _ in 0..3 {
        let r: Vec<(u32, u16)> = (0..rows)
            .map(|i| (i as u32, ((i * 7) % 90 + 1) as u16))
            .collect();
        sd.dec.step_rows(&mut sess, &r);
    }
    for pooled in [false, true, false, true] {
        sd.dec.attn_rows = pooled;
        let mut wall = Vec::new();
        let mut cpu = Vec::new();
        for _ in 0..reps {
            let r: Vec<(u32, u16)> = (0..rows)
                .map(|i| (i as u32, ((i * 11) % 90 + 1) as u16))
                .collect();
            let w0 = Instant::now();
            let c0 = cpu_time();
            sd.dec.step_rows(&mut sess, &r);
            wall.push(w0.elapsed().as_micros() as u64);
            cpu.push((cpu_time() - c0).as_micros() as u64);
        }
        let w = median(&mut wall) as f64 / 1000.0;
        let c = median(&mut cpu) as f64 / 1000.0;
        println!(
            "attn_rows={pooled} n={rows} wall_ms={w:.2} cpu_ms={c:.2} rows_per_s_cpu={:.0}",
            rows as f64 / (c / 1000.0)
        );
    }
}

fn idle(dump: &str) {
    let dec = Decoder::load(dump).unwrap();
    let mut sd = ServingDecoder::new(dec, ServeCfg::new(64));
    let t0 = sd.sessions.len();
    let mut rows = 0;
    let w0 = Instant::now();
    for _ in 0..100 {
        rows += sd.step().len();
    }
    println!("== idle");
    println!("empty_steps=100 rows={rows} steps_counted={} sessions={t0}->{} wall_us={}",
        sd.stats.steps, sd.sessions.len(), w0.elapsed().as_micros());
}

fn sweep(dump: &str, max_new: usize) {
    for &cap in &[16usize, 32, 64] {
        for &sessions in &[8usize, 16, 24, 32, 64] {
            if sessions > cap {
                continue;
            }
            run_one(dump, sessions, cap, max_new, false, 8, 16);
        }
    }
}

fn fill(dump: &str, cap: usize, max_new: usize) {
    for &sessions in &[1usize, 4, 8, 12, 16, 24, 32] {
        if sessions > cap {
            continue;
        }
        run_one(dump, sessions, cap, max_new, false, 8, 16);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: servebench <dump> <cost|run|parity|mixed|idle|sweep|fill> ...");
        std::process::exit(2);
    }
    let dump = &args[1];
    let mode = args[2].as_str();
    match mode {
        "cost" => cost(dump, args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5)),
        "run" => {
            let sessions: usize = args[3].parse().unwrap();
            let cap: usize = args.get(4).map(|v| v.parse().unwrap()).unwrap_or(64);
            let max_new: usize = args.get(5).map(|v| v.parse().unwrap()).unwrap_or(16);
            let serial = args.get(6).map(|v| v == "serial").unwrap_or(false);
            let floor: usize = args.get(7).map(|v| v.parse().unwrap()).unwrap_or(8);
            let fill: usize = args.get(8).map(|v| v.parse().unwrap()).unwrap_or(16);
            run_one(dump, sessions, cap, max_new, serial, floor, fill);
        }
        "parity" => {
            let sessions: usize = args[3].parse().unwrap();
            let cap: usize = args.get(4).map(|v| v.parse().unwrap()).unwrap_or(64);
            let max_new: usize = args.get(5).map(|v| v.parse().unwrap()).unwrap_or(16);
            parity(dump, sessions, cap, max_new);
        }
        "mixed" => {
            let int: usize = args[3].parse().unwrap();
            let bg: usize = args[4].parse().unwrap();
            let cap: usize = args.get(5).map(|v| v.parse().unwrap()).unwrap_or(64);
            let max_new: usize = args.get(6).map(|v| v.parse().unwrap()).unwrap_or(16);
            let serial = args.get(7).map(|v| v == "serial").unwrap_or(false);
            mixed(dump, int, bg, cap, max_new, serial);
        }
        "idle" => idle(dump),
        "attn" => {
            let rows: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(64);
            let reps: usize = args.get(4).and_then(|v| v.parse().ok()).unwrap_or(5);
            attn(dump, rows, reps);
        }
        "sweep" => sweep(dump, args.get(3).and_then(|v| v.parse().ok()).unwrap_or(16)),
        "fill" => {
            let cap: usize = args.get(3).map(|v| v.parse().unwrap()).unwrap_or(64);
            let max_new: usize = args.get(4).map(|v| v.parse().unwrap()).unwrap_or(16);
            fill(dump, cap, max_new);
        }
        "cfg" => {
            let dec = Decoder::load(dump).unwrap();
            let c = dec.cfg;
            println!("d={} layers={} heads={} hd={} window={} band={} tile={} cap={} levels={}",
                c.d, c.layers, c.heads, c.hd, c.window, c.band, c.tile, c.cap, c.levels);
        }
        "memrun" => {
            let sessions: usize = args[3].parse().unwrap();
            let cap: usize = args.get(4).map(|v| v.parse().unwrap()).unwrap_or(64);
            let max_new: usize = args.get(5).map(|v| v.parse().unwrap()).unwrap_or(8);
            let prefix_len: usize = args.get(6).map(|v| v.parse().unwrap()).unwrap_or(48);
            let template = args.get(7).map(|v| v == "template").unwrap_or(false);
            run_mem(dump, sessions, cap, max_new, prefix_len, template);
        }
        other => {
            eprintln!("unknown mode {other}");
            std::process::exit(2);
        }
    }
}
