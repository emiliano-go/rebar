//! Dispatch/barrier microbenchmarks for a fork-join decoder pool.
//! Compares: (a) std Barrier, (b) generation+per-worker-ack spin barrier,
//! (c) ack words sharing one cache line, (d) atomic ticket claiming,
//! (e) batched claiming, (f) per-worker vs shared counters.
//! Std only; run pinned with taskset.
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::Instant;

#[repr(align(64))]
struct Pad<T>(T);

fn dot(buf: &[f32]) -> f32 {
    let mut s = 0.0f32;
    let mut i = 0;
    while i + 8 <= buf.len() {
        s += buf[i] * buf[i + 1]
            + buf[i + 2] * buf[i + 3]
            + buf[i + 4] * buf[i + 5]
            + buf[i + 6] * buf[i + 7];
        i += 8;
    }
    while i < buf.len() {
        s += buf[i];
        i += 1;
    }
    s
}

fn work(buf: &[f32]) -> f32 {
    black_box(dot(black_box(buf)))
}

fn main() {
    let nthreads: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let iters: usize = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(2000);
    let workers = nthreads - 1;
    let wf: usize = std::env::args().nth(3).and_then(|s| s.parse().ok()).unwrap_or(16384);
    let bufs: Vec<Vec<f32>> = (0..nthreads).map(|i| vec![1.0 + i as f32; wf]).collect();

    // (a) std Barrier, empty work
    {
        let b = Arc::new(Barrier::new(nthreads));
        let t = Instant::now();
        let hs: Vec<_> = (0..workers).map(|i| {
            let b = b.clone(); let buf = bufs[i].clone();
            thread::spawn(move || { for _ in 0..iters { b.wait(); black_box(work(&buf)); b.wait(); } })
        }).collect();
        for _ in 0..iters { b.wait(); black_box(work(&bufs[workers])); b.wait(); }
        for h in hs { h.join().unwrap(); }
        println!("{{\"bench\":\"std_barrier_16k\",\"threads\":{},\"ns_per_dispatch\":{:.1}}}", nthreads, t.elapsed().as_nanos() as f64 / iters as f64);
    }

    // (b)/(c) generation + ack spin barrier, padded or shared acks
    for padded in [true, false] {
        let gen = Arc::new(Pad(AtomicUsize::new(0)));
        let stop = Arc::new(Pad(AtomicUsize::new(0)));
        let acks: Arc<Vec<AtomicUsize>> = Arc::new((0..workers).map(|_| AtomicUsize::new(0)).collect());
        let hs: Vec<_> = (0..workers).map(|i| {
            let gen = gen.clone(); let stop = stop.clone(); let acks = acks.clone(); let buf = bufs[i].clone();
            thread::spawn(move || {
                let mut seen = 0usize;
                loop {
                    while gen.0.load(Acquire) == seen { std::hint::spin_loop(); }
                    seen = gen.0.load(Acquire);
                    if stop.0.load(Relaxed) != 0 { let _ = work(&buf); acks[i].store(seen, Release); break; }
                    black_box(work(&buf));
                    acks[i].store(seen, Release);
                }
            })
        }).collect();
        let t = Instant::now();
        let mut g = 0usize;
        for _ in 0..iters {
            g += 1;
            gen.0.store(g, Release);
            black_box(work(&bufs[workers]));
            for a in acks.iter() { while a.load(Acquire) != g { std::hint::spin_loop(); } }
        }
        let ns = t.elapsed().as_nanos() as f64 / iters as f64;
        stop.0.store(1, Release);
        gen.0.store(g + 1, Release);
        for h in hs { h.join().unwrap(); }
        println!("{{\"bench\":\"spin_ack_{}\",\"threads\":{},\"ns_per_dispatch\":{:.1}}}", if padded {"padded"} else {"shared_line"}, nthreads, ns);
    }

    // (d) unbounded ticket claiming, tiny task
    for ntasks in [2000usize, 20000] {
        let next = Arc::new(Pad(AtomicUsize::new(0)));
        let t = Instant::now();
        let hs: Vec<_> = (0..workers).map(|_| {
            let next = next.clone();
            thread::spawn(move || { loop { let i = next.0.fetch_add(1, Relaxed); if i >= ntasks { break; } black_box(i); } })
        }).collect();
        loop { let i = next.0.fetch_add(1, Relaxed); if i >= ntasks { break; } black_box(i); }
        for h in hs { h.join().unwrap(); }
        println!("{{\"bench\":\"ticket_tiny\",\"threads\":{},\"tasks\":{},\"ns_per_task\":{:.1}}}", nthreads, ntasks, t.elapsed().as_nanos() as f64 / ntasks as f64);
    }

    // (e) batched claiming: each claim takes a batch of 8 tasks
    for ntasks in [2000usize, 20000] {
        let next = Arc::new(Pad(AtomicUsize::new(0)));
        let t = Instant::now();
        let hs: Vec<_> = (0..workers).map(|_| {
            let next = next.clone();
            thread::spawn(move || { loop { let i = next.0.fetch_add(8, Relaxed); if i >= ntasks { break; } for j in 0..8 { black_box(i + j); } } })
        }).collect();
        loop { let i = next.0.fetch_add(8, Relaxed); if i >= ntasks { break; } for j in 0..8 { black_box(i + j); } }
        for h in hs { h.join().unwrap(); }
        println!("{{\"bench\":\"ticket_batch8\",\"threads\":{},\"tasks\":{},\"ns_per_task\":{:.1}}}", nthreads, ntasks, t.elapsed().as_nanos() as f64 / ntasks as f64);
    }

    // (f) counter contention: one shared line vs per-thread padded counters
    for shared in [true, false] {
        let shared_ctr = Arc::new(Pad(AtomicUsize::new(0)));
        let per: Arc<Vec<Pad<AtomicUsize>>> = Arc::new((0..workers + 1).map(|_| Pad(AtomicUsize::new(0))).collect());
        let n = 200_000usize;
        let t = Instant::now();
        let hs: Vec<_> = (0..workers).map(|i| {
            let s = shared_ctr.clone(); let p = per.clone();
            thread::spawn(move || { for _ in 0..n { if shared { s.0.fetch_add(1, Relaxed); } else { p[i].0.fetch_add(1, Relaxed); } } })
        }).collect();
        for _ in 0..n { if shared { shared_ctr.0.fetch_add(1, Relaxed); } else { per[workers].0.fetch_add(1, Relaxed); } }
        for h in hs { h.join().unwrap(); }
        println!("{{\"bench\":\"counter_{}\",\"threads\":{},\"ns_per_op\":{:.2}}}", if shared {"shared"} else {"per_thread"}, nthreads, t.elapsed().as_nanos() as f64 / n as f64);
    }
}
