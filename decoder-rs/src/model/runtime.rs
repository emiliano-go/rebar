//! Tile-parallel job and worker-pool runtime.
use super::*;

impl Job {
    pub(super) fn run(self) {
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
impl WorkerPool {
    pub(super) fn new_capped() -> Option<WorkerPool> {
        if std::env::var("RB_POOL").map(|v| v == "0").unwrap_or(false) {
            return None;
        }
        let n = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(16);
        if n <= 1 {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Job, std::sync::mpsc::Sender<bool>)>(64);
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let mut handles = Vec::new();
        for _ in 0..n {
            let rx = rx.clone();
            handles.push(std::thread::spawn(move || loop {
                let job = {
                    let lock = rx.lock().unwrap();
                    lock.recv()
                };
                match job {
                    Ok((job, done)) => {
                        // A panicking kernel must not kill the worker: the
                        // pool would silently stop doing work for every
                        // later call. Report the panic to the waiter.
                        let ok =
                            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.run()))
                                .is_ok();
                        let _ = done.send(ok);
                    }
                    Err(_) => break,
                }
            }));
        }
        Some(WorkerPool {
            tx: Some(tx),
            handles,
            workers: n,
        })
    }

    /// Send every job and wait for the pool to drain them. The iterator is
    /// consumed on the calling thread, so no job list is ever allocated.
    pub(super) fn run_jobs<I: IntoIterator<Item = Job>>(&self, jobs: I) {
        let Some(tx) = &self.tx else { return };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<bool>();
        let mut n = 0usize;
        for job in jobs {
            if tx.send((job, done_tx.clone())).is_ok() {
                n += 1;
            }
        }
        drop(done_tx);
        let mut panicked = false;
        for _ in 0..n {
            match done_rx.recv() {
                Ok(ok) => panicked |= !ok,
                Err(_) => panicked = true,
            }
        }
        assert!(!panicked, "a worker job panicked");
    }

    pub(super) fn workers(&self) -> usize {
        self.workers
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.tx.take();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
