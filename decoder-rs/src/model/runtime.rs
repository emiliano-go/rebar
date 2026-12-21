//! Fork-join worker pool.
//!
//! The pool exists so a batched prefill can split one matrix product, or one
//! attention sweep, across cores. It is dispatched many times per band (once
//! per independent kernel), so the cost that matters is the per-dispatch
//! handshake, not the work: a channel send plus a thread wakeup per worker
//! measured milliseconds per band on a busy machine, which ate every gain the
//! parallelism produced.
//!
//! The handshake is therefore a single release store of a generation counter,
//! and everything else is arranged so that no thread ever writes a counter
//! another thread is also writing:
//!
//! - Two job lists alternate by generation parity. The dispatcher writes the
//!   one two generations old, which every worker has already left because the
//!   previous dispatch waited for their acknowledgements - so there is no
//!   "may I rewrite the list" handshake at all.
//! - Threads claim *batches* of jobs from one counter (`n / nt` jobs per
//!   claim), so a dispatch touches it a handful of times instead of once per
//!   job (a fetch-add per job measured ~80 ns of pure cache-line transfer on
//!   eight cores) while a thread that is descheduled still does not hold up
//!   the dispatch: the others claim its batches. Pure static assignment is
//!   faster on a quiet machine and collapsed under load, the wrong trade for
//!   a pool that also runs on shared ones.
//! - Each worker acknowledges into its own cache line, so the join reads
//!   eight quiet lines instead of polling one line eight threads are writing.
//!
//! What remains shared is the generation counter (written once per dispatch,
//! read by everyone - a read-shared line stays in shared state) and the
//! `sleepers` count used to decide whether a dispatch must wake anybody.
//!
//! Workers that find nothing to do spin briefly and then sleep on a condition
//! variable, so an idle decoder costs no CPU.
//!
//! Threads: `RB_THREADS` is the total number of threads doing the work,
//! including the calling thread, which helps in `run_jobs`. When it is unset
//! the pool sizes itself to the *physical* cores, not the logical ones: two
//! hyperthreads on one core share its vector units and its cache, so a band
//! dispatched to 16 logical threads measured slower than the same band on 8
//! (each sibling's spin loop steals issue slots from the thread doing real
//! work).
use super::{attend_one, gemm_call, matmat_range, matmat_range_f16, matvec, Job};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

impl Job {
    fn run(self) {
        match self {
            Job::Matmat {
                xt,
                nt,
                w,
                out_n,
                in_n,
                out,
                lo,
                hi,
            } => {
                let xt = unsafe { std::slice::from_raw_parts(xt as *const f32, nt * in_n) };
                let w = unsafe { std::slice::from_raw_parts(w as *const f32, out_n * in_n) };
                unsafe { matmat_range(&xt, nt, &w, out_n, in_n, out as *mut f32, lo, hi) };
            }
            Job::MatmatF16 {
                xt,
                nt,
                wh,
                out_n,
                in_n,
                out,
                lo,
                hi,
            } => {
                let xt = unsafe { std::slice::from_raw_parts(xt as *const f32, nt * in_n) };
                let wh = unsafe { std::slice::from_raw_parts(wh as *const u16, out_n * in_n) };
                unsafe {
                    matmat_range_f16(&xt, nt, &wh, out_n, in_n, out as *mut f32, lo, hi)
                };
            }
            Job::Gemm {
                x,
                nt,
                w,
                out_n,
                in_n,
                out,
                lo,
                cn,
            } => {
                let x = unsafe { std::slice::from_raw_parts(x as *const f32, nt * in_n) };
                let w = unsafe { std::slice::from_raw_parts(w as *const f32, out_n * in_n) };
                unsafe { gemm_call(out as *mut f32, out_n, lo, cn, &x, nt, &w, in_n) };
            }
            Job::Matvec {
                x,
                w,
                wh,
                out_n,
                in_n,
                out,
                lo,
                hi,
            } => {
                let x = unsafe { std::slice::from_raw_parts(x as *const f32, in_n) };
                let w = unsafe { std::slice::from_raw_parts(w as *const f32, out_n * in_n) };
                let wh = if wh == 0 {
                    None
                } else {
                    Some(unsafe { std::slice::from_raw_parts(wh as *const u16, out_n * in_n) })
                };
                let out = unsafe { std::slice::from_raw_parts_mut(out as *mut f32, out_n) };
                // An f16-only matrix has an empty f32 copy: slicing it at a
                // row offset would panic, so keep it empty.
                let wrow = if w.is_empty() { w } else { &w[lo * in_n..] };
                matvec(
                    x,
                    wrow,
                    wh.map(|h| &h[lo * in_n..]),
                    hi - lo,
                    in_n,
                    &mut out[lo..hi],
                );
            }
            Job::Attend {
                q,
                kk,
                vv,
                sk,
                sv,
                bk,
                bv,
                out,
                acc,
                n,
                h,
                hd,
                sinks,
                cap,
                cut,
                nbank,
                ring0,
                scale,
                j0,
                nw,
                items,
                use_exp,
            } => {
                let q = unsafe { std::slice::from_raw_parts(q as *const f32, n * h * hd) };
                let kk = unsafe { std::slice::from_raw_parts(kk as *const f32, n * h * hd) };
                let vv = unsafe { std::slice::from_raw_parts(vv as *const f32, n * h * hd) };
                let sk = unsafe { std::slice::from_raw_parts(sk as *const f32, h * sinks * hd) };
                let sv = unsafe { std::slice::from_raw_parts(sv as *const f32, h * sinks * hd) };
                let bk = unsafe { std::slice::from_raw_parts(bk as *const f32, h * cap * hd) };
                let bv = unsafe { std::slice::from_raw_parts(bv as *const f32, h * cap * hd) };
                let out = unsafe { std::slice::from_raw_parts_mut(out as *mut f32, n * h * hd) };
                let accv = unsafe { std::slice::from_raw_parts_mut(acc as *mut f32, hd) };
                let mut idx = j0;
                while idx < items {
                    let i = idx / h;
                    let hh = idx % h;
                    let qd = (i * h + hh) * hd;
                    attend_one(
                        &q[qd..qd + hd],
                        &kk,
                        &vv,
                        &sk[hh * sinks * hd..(hh + 1) * sinks * hd],
                        &sv[hh * sinks * hd..(hh + 1) * sinks * hd],
                        &bk[hh * cap * hd..(hh + 1) * cap * hd],
                        &bv[hh * cap * hd..(hh + 1) * cap * hd],
                        cut,
                        nbank,
                        ring0,
                        cap,
                        sinks,
                        hd,
                        h,
                        hh,
                        i,
                        scale,
                        use_exp,
                        accv,
                        &mut out[qd..qd + hd],
                    );
                    idx += nw;
                }
            }
            Job::Call { data, call, idx } => call(data, idx),
        }
    }
}

/// How long a worker spins for the next dispatch before sleeping. `spin_loop`
/// is a pause, roughly 30-50 cycles on x86, so the default is a few tens of
/// microseconds: long enough to cover the gap between two kernels of a band,
/// short enough that an idle decoder is not a busy loop. `RB_POOL_SPIN`
/// overrides it for measurement.
const DEFAULT_SPIN: u32 = 4000;

/// One per-thread counter on its own cache line: acknowledging a generation
/// must not invalidate the line another thread is polling.
#[repr(align(64))]
struct Padded<T>(T);

impl<T> Padded<T> {
    fn new(v: T) -> Padded<T> {
        Padded(v)
    }
}

struct Inner {
    /// Job lists of the last two generations, indexed by generation parity.
    /// `Job` is `Copy` and each thread's effect on the current list is
    /// finished before it acknowledges the generation, and the dispatcher
    /// only rewrites a list every worker has left (see the module docs).
    jobs: [std::cell::UnsafeCell<Vec<Job>>; 2],
    /// Incremented once per non-empty dispatch. Written only by the
    /// dispatcher, read by every worker: a shared line stays read-shared.
    generation: Padded<AtomicUsize>,
    /// One acknowledgement slot per worker, each on its own line.
    done: Box<[Padded<AtomicUsize>]>,
    /// Claim counter: threads take batches of the current job list from it.
    next: Padded<AtomicUsize>,
    panicked: Padded<AtomicBool>,
    shutdown: Padded<AtomicBool>,
    /// Workers currently waiting on `wake`. The dispatcher only takes the
    /// mutex when this is non-zero, so a dispatch with everyone spinning
    /// pays no lock at all.
    sleepers: Padded<AtomicUsize>,
    spin: u32,
    workers: usize,
    sleep: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `jobs` is the only non-atomic field. The generation handshake makes
// every access to it ordered: the dispatcher is the only writer, and it
// writes only after every worker acknowledged the previous generation.
unsafe impl Sync for Inner {}
unsafe impl Send for Inner {}

pub struct WorkerPool {
    inner: Arc<Inner>,
    handles: Vec<std::thread::JoinHandle<()>>,
    workers: usize,
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// Distinct physical cores among the online CPUs, or `None` where the
/// topology is not readable. Hyperthreads report the same `core_id` in the
/// same package, so counting the distinct pairs counts cores, not threads.
fn physical_cores() -> Option<usize> {
    let text = std::fs::read_to_string("/sys/devices/system/cpu/online").ok()?;
    let mut cpus = Vec::new();
    for part in text.trim().split(',') {
        match part.split_once('-') {
            Some((a, b)) => {
                let a: usize = a.trim().parse().ok()?;
                let b: usize = b.trim().parse().ok()?;
                cpus.extend(a..=b);
            }
            None => cpus.push(part.trim().parse().ok()?),
        }
    }
    let mut cores = std::collections::HashSet::new();
    for c in cpus {
        let base = format!("/sys/devices/system/cpu/cpu{c}/topology");
        let core = std::fs::read_to_string(format!("{base}/core_id")).ok()?;
        let pkg = std::fs::read_to_string(format!("{base}/physical_package_id")).ok()?;
        cores.insert((pkg.trim().to_string(), core.trim().to_string()));
    }
    (!cores.is_empty()).then_some(cores.len())
}

/// Claim and run batches of the current job list until it is exhausted.
///
/// A batch is `n / nt` jobs, so each thread claims about twice per dispatch:
/// the claim counter is touched a handful of times instead of once per job,
/// but a thread that is descheduled (a hyperthread sibling, or another
/// process on a shared machine) does not hold up the dispatch - the others
/// claim its batches. Pure static assignment measured faster on a quiet
/// machine and collapsed under load, which is the wrong trade for a pool that
/// also runs on laptops.
fn run_share(inner: &Inner, list: &[Job], nt: usize) {
    let n = list.len();
    let batch = (n / nt).max(1);
    loop {
        let start = inner.next.0.fetch_add(batch, Ordering::Relaxed);
        if start >= n {
            return;
        }
        for idx in start..(start + batch).min(n) {
            // A panicking kernel must not kill the thread: the pool would
            // silently stop doing work for every later call. Record it and
            // let the dispatcher report it after the join.
            let ok =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| list[idx].run())).is_ok();
            if !ok {
                inner.panicked.0.store(true, Ordering::Relaxed);
            }
        }
    }
}

fn worker(inner: Arc<Inner>, w: usize) {
    let nt = inner.workers + 1;
    let mut seen = 0usize;
    let mut spins = 0u32;
    loop {
        let gen = inner.generation.0.load(Ordering::Acquire);
        if gen == seen {
            if inner.shutdown.0.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins < inner.spin {
                std::hint::spin_loop();
            } else {
                // Sleep until the next dispatch. The generation is rechecked
                // under the lock, so a dispatch between the check above and
                // the wait cannot be lost: the dispatcher notifies under the
                // same lock after publishing, and only when `sleepers` says
                // somebody is waiting. `sleepers` is bumped under the lock
                // and read with SeqCst on both sides, so the two cannot both
                // miss each other (a Dekker pair).
                let mut guard = inner.sleep.lock().unwrap();
                inner.sleepers.0.fetch_add(1, Ordering::SeqCst);
                while inner.generation.0.load(Ordering::SeqCst) == seen
                    && !inner.shutdown.0.load(Ordering::SeqCst)
                {
                    guard = inner.wake.wait(guard).unwrap();
                }
                inner.sleepers.0.fetch_sub(1, Ordering::SeqCst);
            }
            continue;
        }
        seen = gen;
        spins = 0;
        let list = unsafe { &*inner.jobs[gen & 1].get() };
        run_share(&inner, list, nt);
        inner.done[w].0.store(gen, Ordering::Release);
    }
}

impl WorkerPool {
    pub(super) fn new_capped() -> Option<WorkerPool> {
        if std::env::var("RB_POOL").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let n = env_usize("RB_THREADS")
            .unwrap_or_else(|| {
                // Physical cores first: on an SMT machine the logical count is
                // twice the cores, and oversubscribing this pool measured
                // slower than half the threads (see the module docs).
                physical_cores()
                    .or_else(|| std::thread::available_parallelism().map(|v| v.get()).ok())
                    .unwrap_or(1)
            })
            .clamp(1, 64);
        if n <= 1 {
            return None;
        }
        // Threads above the physical core count measured strictly slower
        // (prefill 330 ms vs 84 ms and decode 978 ms vs 30 ms at 16 threads
        // against 8 on a 5800X): two hyperthreads of one core share its
        // vector units and its L1/L2, and the parked/woken sibling costs a
        // futex round trip per dispatch. `RB_THREADS` is therefore a cap,
        // not a floor - the pool never uses more lanes than there are cores.
        let physical = physical_cores().unwrap_or(n);
        let n = n.min(physical);
        if n <= 1 {
            return None;
        }
        // `RB_THREADS` is the total number of threads doing the work: the
        // caller helps too, so spawn one fewer worker than the cap.
        let n = n - 1;
        let inner = Arc::new(Inner {
            jobs: [
                std::cell::UnsafeCell::new(Vec::new()),
                std::cell::UnsafeCell::new(Vec::new()),
            ],
            generation: Padded::new(AtomicUsize::new(0)),
            done: (0..n).map(|_| Padded::new(AtomicUsize::new(0))).collect(),
            next: Padded::new(AtomicUsize::new(0)),
            panicked: Padded::new(AtomicBool::new(false)),
            shutdown: Padded::new(AtomicBool::new(false)),
            sleepers: Padded::new(AtomicUsize::new(0)),
            spin: env_usize("RB_POOL_SPIN").unwrap_or(DEFAULT_SPIN as usize) as u32,
            workers: n,
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n);
        for i in 0..n {
            let child = inner.clone();
            let builder = std::thread::Builder::new().name(format!("rb-pool-{i}"));
            match builder.spawn(move || worker(child, i)) {
                Ok(h) => handles.push(h),
                Err(_) => {
                    // The pool is all-or-nothing: `workers` sizes the job
                    // split and the acknowledgement array, so a short pool
                    // would leave jobs unclaimed and the join waiting on a
                    // thread that was never spawned. Stop what did start.
                    inner.shutdown.0.store(true, Ordering::Release);
                    {
                        let _guard = inner.sleep.lock().unwrap();
                        inner.wake.notify_all();
                    }
                    for h in handles.drain(..) {
                        let _ = h.join();
                    }
                    return None;
                }
            }
        }
        Some(WorkerPool {
            inner,
            handles,
            workers: n,
        })
    }

    /// Send every job and wait for the pool to run them. The iterator is
    /// consumed on the calling thread, so no job list is ever allocated
    /// beyond the two reused buffers.
    pub(super) fn run_jobs<I: IntoIterator<Item = Job>>(&self, jobs: I) {
        let inner = &self.inner;
        // Only the dispatcher writes the generation, so it can read-modify it
        // without an atomic.
        let gen = inner.generation.0.load(Ordering::Relaxed) + 1;
        let slot = gen & 1;
        // Every worker acknowledged generation gen-1 before the previous
        // dispatch returned, so nobody can still be reading this slot's list.
        {
            let v = unsafe { &mut *inner.jobs[slot].get() };
            v.clear();
            v.extend(jobs);
        }
        let n = unsafe { (&*inner.jobs[slot].get()).len() };
        if n == 0 {
            return;
        }
        inner.panicked.0.store(false, Ordering::Relaxed);
        inner.next.0.store(0, Ordering::Relaxed);
        inner.generation.0.store(gen, Ordering::SeqCst);
        // Only a dispatch a sleeping worker could miss needs the wake.
        if inner.sleepers.0.load(Ordering::SeqCst) > 0 {
            let _guard = inner.sleep.lock().unwrap();
            inner.wake.notify_all();
        }
        // The caller is thread `workers` of `workers + 1`, and helps instead
        // of idling: the join below then usually completes with no waiting.
        let nt = inner.workers + 1;
        {
            let list = unsafe { &*inner.jobs[slot].get() };
            run_share(&inner, list, nt);
        }
        for w in 0..inner.workers {
            while inner.done[w].0.load(Ordering::Acquire) < gen {
                std::hint::spin_loop();
            }
        }
        assert!(
            !inner.panicked.0.load(Ordering::Relaxed),
            "a worker job panicked"
        );
    }

    /// Run `f(i)` for every `i` in `0..count` across the pool: one dispatch for
    /// a whole elementwise pass (a row of norms, a token's experts, a slice of
    /// a residual add) instead of leaving it serial on the caller.
    ///
    /// The closure is passed by reference into the job list as a raw address;
    /// `run_jobs` drains before returning, so it outlives every job that
    /// reads it. Indices are disjoint, so the result does not depend on which
    /// worker took which job.
    pub(super) fn run_scope<T: Fn(usize) + Sync>(&self, count: usize, f: T) {
        if count == 0 {
            return;
        }
        let data = &f as *const T as usize;
        self.run_jobs((0..count).map(move |idx| Job::Call {
            data,
            call: call_one::<T>,
            idx,
        }));
    }

    pub(super) fn workers(&self) -> usize {
        self.workers
    }

    /// Threads that do work: the spawned workers plus the helping caller.
    /// Job splits use this, not `workers`, or one thread gets no share.
    pub(super) fn lanes(&self) -> usize {
        self.workers + 1
    }
}

fn call_one<T: Fn(usize) + Sync>(data: usize, idx: usize) {
    // SAFETY: `run_scope` hands out the address of a closure it keeps on its
    // stack until `run_jobs` returns, and the pool has drained by then.
    let f = unsafe { &*(data as *const T) };
    f(idx);
}

/// Smallest row count worth one dispatch: below this the handshake costs more
/// than the rows it would spread.
const PAR_MIN_ROWS: usize = 8;

/// Run `f(i)` for every `i` in `0..n`, across the pool as one dispatch when a
/// pool exists and the loop is long enough to pay for it, inline otherwise.
///
/// Elementwise passes - a row of norms, a token's expert rows, a residual add -
/// used to run on the caller while every worker waited for the next kernel, so
/// they were the serial fraction that capped the band at ~2.3x. A pass with
/// disjoint rows per index is exactly the shape the job list already supports:
/// each index is one job, and the result cannot depend on which worker took
/// which index.
pub(crate) fn par_rows<F: Fn(usize) + Sync>(pool: Option<&WorkerPool>, n: usize, f: F) {
    if let Some(p) = pool {
        if n >= PAR_MIN_ROWS {
            p.run_scope(n, f);
            return;
        }
    }
    for i in 0..n {
        f(i);
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.inner.shutdown.0.store(true, Ordering::Release);
        {
            let _guard = self.inner.sleep.lock().unwrap();
            self.inner.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every index of a scoped pass runs exactly once, whatever the count:
    /// fewer indices than threads, exactly a thread each, and several
    /// batches. Also exercises the two job-list buffers across dispatches of
    /// different sizes.
    #[test]
    fn scope_runs_every_index_once() {
        let Some(pool) = WorkerPool::new_capped() else {
            return;
        };
        for count in [0usize, 1, 3, 7, 8, 9, 33, 64, 257] {
            let hits: Vec<AtomicUsize> = (0..count).map(|_| AtomicUsize::new(0)).collect();
            pool.run_scope(count, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            for h in &hits {
                assert_eq!(h.load(Ordering::Relaxed), 1);
            }
        }
    }

    /// A panicking job is reported by the dispatcher, and the pool keeps
    /// working afterwards instead of losing a thread.
    #[test]
    fn a_panicking_job_is_reported_and_the_pool_survives() {
        let Some(pool) = WorkerPool::new_capped() else {
            return;
        };
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run_scope(32, |i| {
                if i == 5 {
                    panic!("kernel panic");
                }
            });
        }));
        assert!(caught.is_err(), "the dispatcher must report the panic");
        let hits: Vec<AtomicUsize> = (0..32).map(|_| AtomicUsize::new(0)).collect();
        pool.run_scope(32, |i| {
            hits[i].fetch_add(1, Ordering::Relaxed);
        });
        for h in &hits {
            assert_eq!(h.load(Ordering::Relaxed), 1);
        }
    }
}
