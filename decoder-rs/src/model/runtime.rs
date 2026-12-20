//! Fork-join worker pool.
//!
//! The pool exists so a batched prefill can split one matrix product, or one
//! attention sweep, across cores. It is dispatched many times per band (once
//! per independent kernel), so the cost that matters is the per-dispatch
//! handshake, not the work: a channel send plus a thread wakeup per worker
//! measured milliseconds per band on a busy machine, which ate every gain the
//! parallelism produced.
//!
//! This pool keeps the handshake in atomics. The caller publishes a job list
//! with one release store, the workers pick jobs with one fetch-add each, and
//! the caller joins by spinning on a completed counter - helping with the
//! remaining jobs itself instead of idling. Workers that find nothing to do
//! spin briefly and then sleep on a condition variable, so an idle decoder
//! costs no CPU.
use super::{attend_one, gemm_call, matmat_range, matvec, Job};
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
        }
    }
}

/// How long a worker spins for the next dispatch before sleeping. `spin_loop`
/// is a pause, roughly 30-50 cycles on x86, so the default is a few tens of
/// microseconds: long enough to cover the gap between two kernels of a band,
/// short enough that an idle decoder is not a busy loop. `RB_POOL_SPIN`
/// overrides it for measurement.
const DEFAULT_SPIN: u32 = 4000;

struct Inner {
    /// Job list of the current generation. Written by the dispatcher before
    /// it publishes the generation with a release store, read by workers
    /// only after they observe that store with an acquire load. `Job` is
    /// `Copy` and every job's effect is finished (and counted in `done`)
    /// before the next generation is written.
    jobs: std::cell::UnsafeCell<Vec<Job>>,
    njobs: AtomicUsize,
    next: AtomicUsize,
    done: AtomicUsize,
    generation: AtomicUsize,
    /// Set while the dispatcher owns the job list. A worker that has not
    /// entered its drain yet backs off instead of reading a half-written
    /// list; workers already in drain are counted by `active` and joined
    /// before the dispatcher touches the list.
    closing: AtomicBool,
    active: AtomicUsize,
    panicked: AtomicBool,
    shutdown: AtomicBool,
    spin: u32,
    sleep: Mutex<()>,
    wake: Condvar,
}

// SAFETY: `jobs` is the only non-atomic field, and the generation handshake
// above makes every access to it ordered: the dispatcher is the only writer
// and it writes only between generations, after `done` reached `njobs`.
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

/// Run jobs from `inner` until the generation is exhausted. Shared by the
/// workers and by the dispatching thread, which helps instead of waiting.
fn drain(inner: &Inner) {
    loop {
        let i = inner.next.fetch_add(1, Ordering::Relaxed);
        if i >= inner.njobs.load(Ordering::Relaxed) {
            return;
        }
        let job = unsafe { (&*inner.jobs.get())[i] };
        // A panicking kernel must not kill the worker: the pool would
        // silently stop doing work for every later call. Record it and let
        // the waiter report it after the generation drains.
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.run())).is_ok();
        if !ok {
            inner.panicked.store(true, Ordering::Relaxed);
        }
        inner.done.fetch_add(1, Ordering::Release);
    }
}

fn worker(inner: Arc<Inner>) {
    let mut seen = 0usize;
    let mut spins = 0u32;
    loop {
        let gen = inner.generation.load(Ordering::Acquire);
        if gen == seen {
            if inner.shutdown.load(Ordering::Acquire) {
                return;
            }
            spins += 1;
            if spins < inner.spin {
                std::hint::spin_loop();
            } else {
                // Sleep until the next dispatch. The generation is rechecked
                // under the lock, so a dispatch between the check above and
                // the wait cannot be lost: the dispatcher notifies under the
                // same lock after publishing.
                let mut guard = inner.sleep.lock().unwrap();
                while inner.generation.load(Ordering::Acquire) == seen
                    && !inner.shutdown.load(Ordering::Acquire)
                {
                    guard = inner.wake.wait(guard).unwrap();
                }
            }
            continue;
        }
        // Claim this generation before touching the shared job list. A
        // closing dispatcher may already be rewriting it; in that case back
        // off and reload the generation instead of draining a torn list.
        inner.active.fetch_add(1, Ordering::SeqCst);
        if inner.closing.load(Ordering::SeqCst)
            || inner.generation.load(Ordering::Acquire) != gen
        {
            inner.active.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        seen = gen;
        spins = 0;
        drain(&inner);
        inner.active.fetch_sub(1, Ordering::SeqCst);
    }
}

impl WorkerPool {
    pub(super) fn new_capped() -> Option<WorkerPool> {
        if std::env::var("RB_POOL").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let n = env_usize("RB_THREADS")
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|v| v.get())
                    .unwrap_or(1)
            })
            .clamp(1, 64);
        if n <= 1 {
            return None;
        }
        // `RB_THREADS` is the total number of threads doing the work: the
        // caller helps too, so spawn one fewer worker than the cap.
        let n = n - 1;
        let inner = Arc::new(Inner {
            jobs: std::cell::UnsafeCell::new(Vec::new()),
            njobs: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            generation: AtomicUsize::new(0),
            closing: AtomicBool::new(false),
            active: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            shutdown: AtomicBool::new(false),
            spin: env_usize("RB_POOL_SPIN").unwrap_or(DEFAULT_SPIN as usize) as u32,
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(n);
        for i in 0..n {
            let inner = inner.clone();
            let builder = std::thread::Builder::new().name(format!("rb-pool-{i}"));
            match builder.spawn(move || worker(inner)) {
                Ok(h) => handles.push(h),
                Err(_) => break,
            }
        }
        let workers = handles.len();
        if workers == 0 {
            return None;
        }
        Some(WorkerPool {
            inner,
            handles,
            workers,
        })
    }

    /// Send every job and wait for the pool to drain them. The iterator is
    /// consumed on the calling thread, so no job list is ever allocated
    /// beyond the one reused buffer.
    pub(super) fn run_jobs<I: IntoIterator<Item = Job>>(&self, jobs: I) {
        let inner = &self.inner;
        // Close the previous generation before reusing its job list. Only
        // workers actually inside drain need to be joined; a worker that has
        // not entered yet sees `closing` and backs off, and a sleeper is
        // woken by the generation publish after the rewrite.
        inner.closing.store(true, Ordering::SeqCst);
        while inner.active.load(Ordering::SeqCst) != 0 {
            std::hint::spin_loop();
        }
        {
            let v = unsafe { &mut *inner.jobs.get() };
            v.clear();
            v.extend(jobs);
        }
        let n = unsafe { (&*inner.jobs.get()).len() };
        if n == 0 {
            inner.closing.store(false, Ordering::SeqCst);
            return;
        }
        inner.njobs.store(n, Ordering::Relaxed);
        inner.next.store(0, Ordering::Relaxed);
        inner.done.store(0, Ordering::Relaxed);
        inner.panicked.store(false, Ordering::Relaxed);
        inner.generation.fetch_add(1, Ordering::SeqCst);
        inner.closing.store(false, Ordering::SeqCst);
        {
            let _guard = inner.sleep.lock().unwrap();
            inner.wake.notify_all();
        }
        // Help with the work instead of idling: the caller is one more core,
        // and the join below then usually completes with no waiting at all.
        drain(inner);
        while inner.done.load(Ordering::Acquire) < n {
            std::hint::spin_loop();
        }
        assert!(
            !inner.panicked.load(Ordering::Relaxed),
            "a worker job panicked"
        );
    }

    pub(super) fn workers(&self) -> usize {
        self.workers
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.inner.shutdown.store(true, Ordering::Release);
        {
            let _guard = self.inner.sleep.lock().unwrap();
            self.inner.wake.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
