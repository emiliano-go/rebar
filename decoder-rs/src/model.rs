//! The intent decoder as arithmetic: bytes in, logits out.
//!
//! This is a port of the decode path in `model/v2.py` (block, pool, slow path),
//! `model/v5.py` (gated grafts) and `model/kvcache.py` (`SlowStepper`): one
//! block pass per byte over a window of 128 carried keys, four sink slots per
//! head, a tile-keyed bank on the blocks that declare `exact`, a 4-level delta
//! rule closed once per 64-byte tile, and `zp` mixing of the eight layers'
//! tile means. Geometry comes from the checkpoint's own tensor shapes, so a
//! model with different widths loads rather than silently reading the wrong
//! stride.
//!
//! Arithmetic is f32: eight lanes with fused multiply-add where the processor
//! has them, four accumulators in f64 where it does not, chosen at run time by
//! asking the processor. Neither is bit-identical to BLAS, which is why the port
//! ships with a parity gate rather than a claim: what must match is the proposed
//! bytes, and the gate compares those.

use crate::weight::Weights;

pub const VOCAB: usize = 260;
const RMS_EPS: f32 = 1e-6;

#[derive(Clone, Copy)]
pub struct Cfg {
    pub d: usize,
    pub layers: usize,
    pub heads: usize,
    pub hd: usize,
    pub sinks: usize,
    pub tile: usize,
    pub window: usize,
    pub band: usize,
    pub keep: usize,
    pub cap: usize,
    pub ffn: usize,
    pub experts: usize,
    pub top_k: usize,
    pub levels: usize,
    pub branch: usize,
}

pub struct Block {
    n1: Vec<f32>,
    qkv: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    rope_inv: Vec<f32>,
    sink_k: Vec<f32>,
    sink_v: Vec<f32>,
    out: Vec<f32>,
    n2: Vec<f32>,
    w1: Vec<f32>,
    w2: Vec<f32>,
    w3: Vec<f32>,
    sq: Option<Vec<f32>>,
    sg_w: Option<Vec<f32>>,
    sg_b: f32,
}

struct Pool {
    routers: Vec<Vec<f32>>,
    // transposes built at load for the grouped GEMM path:
    // w1t[e] is (2*half, d), w2t[e] is (d, half), row-major for matmat_rows.
    w1t: Vec<f32>,
    w2t: Vec<f32>,
    experts: usize,
    top_k: usize,
    half: usize,
}

struct Slow {
    gates: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    read_proj: Vec<f32>,
    erase_w: Vec<f32>,
    erase_b: Vec<f32>,
    write_w: Vec<f32>,
    write_b: Vec<f32>,
    branch: usize,
    levels: usize,
}

pub struct State {
    t: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    n: usize,
    k0: usize,
    ring0: usize,
    bank: Vec<f32>,
    mems: Vec<Vec<f32>>,
    read_vec: Vec<f32>,
    tile_sums: Vec<Vec<f32>>,
    tile_n: usize,
}

/// Persistent worker pool for tile-parallel kernels (prefill GEMM
/// and attention items). Workers block on a shared receiver; jobs
/// are fire-and-wait via a completion channel. One pool per Decoder;
/// dropped with it (closing the channel lets workers exit).
/// NOTE: a spin-wake replacement was tried and measured slower
/// (spinners steal cores during serial sections); do not retry
/// without parking idle workers.
pub struct WorkerPool {
    tx: Option<std::sync::mpsc::SyncSender<(Box<dyn FnOnce() + Send>, std::sync::mpsc::Sender<()>)>>,
    handles: Vec<std::thread::JoinHandle<()>>,
    workers: usize,
}

impl WorkerPool {
    fn new_capped() -> Option<WorkerPool> {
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
        let (tx, rx) = std::sync::mpsc::sync_channel::<(
            Box<dyn FnOnce() + Send>,
            std::sync::mpsc::Sender<()>,
        )>(64);
        let rx = std::sync::Arc::new(std::sync::Mutex::new(rx));
        let mut handles = Vec::new();
        for _ in 0..n {
            let rx = rx.clone();
            handles.push(std::thread::spawn(move || loop {
                let job = { let lock = rx.lock().unwrap(); lock.recv() };
                match job {
                    Ok((job, done)) => {
                        job();
                        let _ = done.send(());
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

    fn run(&self, jobs: Vec<Box<dyn FnOnce() + Send>>) {
        let Some(tx) = &self.tx else { return };
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let n = jobs.len();
        for job in jobs {
            let _ = tx.send((job, done_tx.clone()));
        }
        drop(done_tx);
        for _ in 0..n {
            let _ = done_rx.recv();
        }
    }

    fn workers(&self) -> usize {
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

pub struct SpecSnapshot {
    t: usize,
    n: usize,
    k0: usize,
    ring0: usize,
    tile_n: usize,
    tile_sums: Vec<Vec<f32>>,
    read_vec: Vec<f32>,
    bank_len: usize,
    mems: Option<Vec<Vec<f32>>>,
    kv: Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)>,
}

pub struct Decoder {
    pub cfg: Cfg,
    emb: Vec<f32>,
    norm: Vec<f32>,
    blocks: Vec<Block>,
    pool: Option<Pool>,
    slow: Option<Slow>,
    zp_w: Vec<f32>,
    g_bank: f32,
    g_moe: f32,
    g_slow: f32,
    g_zp: f32,
    /// Bit mask of components to skip, for bisecting a parity difference:
    /// 1 pool, 2 mlp, 4 bank, 8 slow. Zero in every real run.
    skip: u32,
    pub debug: bool,
    rope_shared: bool,
    pub trace: Vec<(String, Vec<f32>)>,
    pub st: State,
    exec: Option<WorkerPool>,
}

/// Whether this processor can do this arithmetic eight lanes at a time. Asked
/// once per process: `is_x86_feature_detected!` keeps its own cache, and the
/// answer cannot change under a running one.
#[cfg(target_arch = "x86_64")]
#[inline]
fn lanes() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static HAVE: AtomicU8 = AtomicU8::new(0);
    let seen = HAVE.load(Ordering::Relaxed);
    if seen != 0 {
        return seen == 1;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    HAVE.store(if ok { 1 } else { 2 }, Ordering::Relaxed);
    ok
}

#[inline]
fn dot(a: &[f32], b: &[f32], n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        // SAFETY: `lanes` asked this processor, and the answer is cached.
        return unsafe { dot_avx2(a, b, n) };
    }
    dot_scalar(a, b, n)
}

/// Σ a[i]·b[i] four wide in f64: the fallback for a processor without the wide
/// instructions, and the reference the wide path is checked against.
fn dot_scalar(a: &[f32], b: &[f32], n: usize) -> f32 {
    let mut acc = 0f64;
    let mut i = 0usize;
    while i + 4 <= n {
        acc += (a[i] as f64) * (b[i] as f64)
            + (a[i + 1] as f64) * (b[i + 1] as f64)
            + (a[i + 2] as f64) * (b[i + 2] as f64)
            + (a[i + 3] as f64) * (b[i + 3] as f64);
        i += 4;
    }
    while i < n {
        acc += (a[i] as f64) * (b[i] as f64);
        i += 1;
    }
    acc as f32
}

/// Σ a[i]·b[i] eight lanes at a time. Four accumulators because an FMA's result
/// is not readable for four cycles while the unit can start one every half
/// cycle, so a single chain spends most of its time waiting on itself.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_avx2(a: &[f32], b: &[f32], n: usize) -> f32 {
    use core::arch::x86_64::*;
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0usize;
    while i + 32 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
        a1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 8)),
            _mm256_loadu_ps(pb.add(i + 8)),
            a1,
        );
        a2 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 16)),
            _mm256_loadu_ps(pb.add(i + 16)),
            a2,
        );
        a3 = _mm256_fmadd_ps(
            _mm256_loadu_ps(pa.add(i + 24)),
            _mm256_loadu_ps(pb.add(i + 24)),
            a3,
        );
        i += 32;
    }
    while i + 8 <= n {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), a0);
        i += 8;
    }
    let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
    let mut acc = _mm_cvtss_f32(q);
    while i < n {
        acc += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    acc
}

/// out[i] += a·b[i], eight lanes at a time where the processor has them. The
/// accumulations this stands in for (a residual, an attention weighted sum, an
/// expert's weighted output) were the other half of the profile.
#[inline]
fn axpy(a: f32, b: &[f32], out: &mut [f32]) {
    let n = b.len().min(out.len());
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        // SAFETY: `lanes` asked this processor; the pointers are two distinct
        // buffers, `out` mutable for n elements.
        unsafe { axpy_avx2(a, b.as_ptr(), out.as_mut_ptr(), n) };
        return;
    }
    for i in 0..n {
        out[i] += a * b[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(a: f32, b: *const f32, out: *mut f32, n: usize) {
    use core::arch::x86_64::*;
    let va = _mm256_set1_ps(a);
    let mut i = 0usize;
    while i + 8 <= n {
        let bv = _mm256_loadu_ps(b.add(i));
        let ov = _mm256_loadu_ps(out.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(va, bv, ov));
        i += 8;
    }
    while i < n {
        *out.add(i) += a * *b.add(i);
        i += 1;
    }
}

/// out = x @ wᵀ for w laid out (out_n, in_n).
fn matvec(x: &[f32], w: &[f32], out_n: usize, in_n: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        // SAFETY: `lanes` asked this processor, and the answer is cached.
        unsafe { matvec_avx2(x, w, out_n, in_n, out) };
        return;
    }
    for j in 0..out_n {
        out[j] = dot_scalar(x, &w[j * in_n..j * in_n + in_n], in_n);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_avx2(x: &[f32], w: &[f32], out_n: usize, in_n: usize, out: &mut [f32]) {
    use std::arch::x86_64::*;
    // Four output rows share each x load: 4 accumulators over k, one
    // x ymm load per 8-wide k-chunk feeds all four rows.
    let mut j = 0usize;
    while j + 4 <= out_n {
        let (mut a0, mut a1, mut a2, mut a3) = (
            _mm256_setzero_ps(), _mm256_setzero_ps(),
            _mm256_setzero_ps(), _mm256_setzero_ps(),
        );
        let mut k = 0usize;
        while k + 8 <= in_n {
            let xv = _mm256_loadu_ps(x.as_ptr().add(k));
            a0 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add(j * in_n + k)), a0);
            a1 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 1) * in_n + k)), a1);
            a2 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 2) * in_n + k)), a2);
            a3 = _mm256_fmadd_ps(xv, _mm256_loadu_ps(w.as_ptr().add((j + 3) * in_n + k)), a3);
            k += 8;
        }
        let hsum = |a: std::arch::x86_64::__m256| -> f32 {
            let hi = _mm256_extractf128_ps(a, 1);
            let lo = _mm256_castps256_ps128(a);
            let q = _mm_add_ps(lo, hi);
            let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
            let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 0x55));
            _mm_cvtss_f32(q)
        };
        let k_tail = k;
        let mut finish = |acc: std::arch::x86_64::__m256, row: usize| -> f32 {
            let mut s = hsum(acc);
            let mut kk = k_tail;
            while kk < in_n { s += x[kk] * w[row * in_n + kk]; kk += 1; }
            s
        };
        out[j] = finish(a0, j);
        out[j + 1] = finish(a1, j + 1);
        out[j + 2] = finish(a2, j + 2);
        out[j + 3] = finish(a3, j + 3);
        j += 4;
    }
    while j < out_n {
        out[j] = dot_avx2(x, &w[j * in_n..j * in_n + in_n], in_n);
        j += 1;
    }
}

/// out[t * out_n + o] = sum_k x[t * in_n + k] * w[o * in_n + k] for a
/// tile of nt tokens. Weights stream once per tile (not per token):
/// activations transpose to (in_n, nt) so the inner loop runs over
/// tokens with a broadcast weight scalar. nt == 1 keeps the matvec
/// path (decode steps are single-token; the transpose would only
/// add overhead). nt >= 16 splits output rows across the pool.
fn matmat_rows(
    x: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out: &mut [f32],
    pool: Option<&WorkerPool>,
) {
    if nt == 1 {
        matvec(x, w, out_n, in_n, out);
        return;
    }
    if std::env::var("RB_GEMM").map(|v| v != "0").unwrap_or(true) {
        gemm_rows(x, nt, w, out_n, in_n, out, pool);
        return;
    }
    // Reused transpose scratch: allocating + zeroing per call cost more
    // than the transpose itself at these sizes.
    thread_local! {
        static XT_SCRATCH: std::cell::RefCell<Vec<f32>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }
    XT_SCRATCH.with(|c| {
        let mut buf = c.borrow_mut();
        buf.clear();
        buf.resize(in_n * nt, 0.0);
        for t in 0..nt {
            for k in 0..in_n {
                buf[k * nt + t] = x[t * in_n + k];
            }
        }
        if let Some(pool) = pool {
            if nt >= 16 && out_n >= 32 && pool.workers() > 1 {
                let xt = std::sync::Arc::new(std::mem::take(&mut *buf));
                let w_ptr = w.as_ptr() as usize;
                let w_len = w.len();
                let out_ptr = out.as_mut_ptr() as usize;
                let nw = pool.workers();
                let span = out_n.div_ceil(nw);
                let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
                let mut o = 0usize;
                while o < out_n {
                    let hi = (o + span).min(out_n);
                    let xtc = xt.clone();
                    jobs.push(Box::new(move || {
                        let w = unsafe {
                            std::slice::from_raw_parts(w_ptr as *const f32, w_len)
                        };
                        unsafe {
                            matmat_range(&xtc, nt, w, out_n, in_n,
                                         out_ptr as *mut f32, o, hi)
                        };
                    }));
                    o = hi;
                }
                pool.run(jobs);
                if let Ok(mut v) = std::sync::Arc::try_unwrap(xt) {
                    buf.append(&mut v);
                }
                return;
            }
        }
        unsafe {
            matmat_range(&buf, nt, w, out_n, in_n, out.as_mut_ptr(), 0, out_n)
        };
    });
}

/// GEMM-backed matmat via the `gemm` crate (packed, cache-blocked
/// kernels): C[t][o] = sum_k x[t*in_n+k] * w[o*in_n+k]. The hand
/// kernel below re-reads the transposed activations once per 4-row
/// block and measured bandwidth-bound (flat scaling 4->16 cores);
/// gemm packs panels under its own blocking. RB_GEMM=0 falls back.
fn gemm_rows(
    x: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out: &mut [f32],
    pool: Option<&WorkerPool>,
) {
    unsafe fn call(
        dst: *mut f32,
        out_n: usize,
        lo: usize,
        cn: usize,
        x: &[f32],
        nt: usize,
        w: &[f32],
        in_n: usize,
    ) {
        // dst (nt x out_n) row-major submatrix cols [lo, lo+cn): cs=1, rs=out_n
        // lhs A = x (nt x in_n) row-major: cs=1, rs=in_n
        // rhs B[k][o] = w[o][k]: row (k) stride 1, col (o) stride in_n
        gemm::gemm(
            nt,
            cn,
            in_n,
            dst.add(lo),
            1,
            out_n as isize,
            false,
            x.as_ptr(),
            1,
            in_n as isize,
            w.as_ptr().add(lo * in_n),
            in_n as isize,
            1,
            // gemm 0.19: alpha scales the old dst (zeroed when
            // read_dst=false), beta scales A*B. Not BLAS order.
            0.0,
            1.0,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
    if let Some(pool) = pool {
        if nt >= 16 && out_n >= 32 && pool.workers() > 1 {
            let x_ptr = x.as_ptr() as usize;
            let w_ptr = w.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            let nw = pool.workers();
            let span = out_n.div_ceil(nw);
            let mut jobs: Vec<Box<dyn FnOnce() + Send>> = Vec::new();
            let mut o = 0usize;
            while o < out_n {
                let hi = (o + span).min(out_n);
                jobs.push(Box::new(move || {
                    let x = unsafe {
                        std::slice::from_raw_parts(x_ptr as *const f32, nt * in_n)
                    };
                    let w = unsafe {
                        std::slice::from_raw_parts(w_ptr as *const f32, out_n * in_n)
                    };
                    unsafe {
                        call(out_ptr as *mut f32, out_n, o, hi - o, x, nt, w, in_n)
                    };
                }));
                o = hi;
            }
            pool.run(jobs);
            return;
        }
    }
    unsafe { call(out.as_mut_ptr(), out_n, 0, out_n, x, nt, w, in_n) };
}

unsafe fn matmat_range(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if lanes() {
        matmat_range_avx2(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi);
        return;
    }
    matmat_range_scalar(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi);
}

unsafe fn matmat_range_scalar(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    let mut acc = [0f32; 64];
    for o in o_lo..o_hi {
        acc[..nt].fill(0.0);
        let wrow = &w[o * in_n..o * in_n + in_n];
        for k in 0..in_n {
            let wv = wrow[k];
            let xcol = &xt[k * nt..k * nt + nt];
            for t in 0..nt {
                acc[t] += wv * xcol[t];
            }
        }
        for t in 0..nt {
            *out_ptr.add(t * out_n + o) = acc[t];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmat_row_tail(
    xt: &[f32],
    nt: usize,
    wrow: &[f32],
    out_n: usize,
    out_ptr: *mut f32,
    o: usize,
    t_lo: usize,
) {
    use std::arch::x86_64::*;
    let in_n = wrow.len();
    let mut acc = [0f32; 64];
    acc[t_lo..nt].fill(0.0);
    for k in 0..in_n {
        let wv = _mm256_set1_ps(wrow[k]);
        let xcol = xt.as_ptr().add(k * nt);
        let mut t = t_lo;
        while t + 8 <= nt {
            let xv = _mm256_loadu_ps(xcol.add(t));
            let av = _mm256_loadu_ps(acc.as_ptr().add(t));
            _mm256_storeu_ps(acc.as_mut_ptr().add(t), _mm256_fmadd_ps(wv, xv, av));
            t += 8;
        }
        while t < nt {
            acc[t] += wrow[k] * xt[k * nt + t];
            t += 1;
        }
    }
    for t in t_lo..nt {
        *out_ptr.add(t * out_n + o) = acc[t];
    }
}

/// Register-blocked kernel: 4 output rows x 16 tokens with eight ymm
/// accumulators held across the whole k loop (the memory-resident
/// accumulator version spent a load+store per FMA). Tails fall back
/// to the per-row loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matmat_range_avx2(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    use std::arch::x86_64::*;
    let mut o = o_lo;
    while o + 4 <= o_hi {
        let mut t = 0usize;
        while t + 16 <= nt {
            let mut a00 = _mm256_setzero_ps();
            let mut a01 = a00;
            let mut a10 = a00;
            let mut a11 = a00;
            let mut a20 = a00;
            let mut a21 = a00;
            let mut a30 = a00;
            let mut a31 = a00;
            for k in 0..in_n {
                let xp = xt.as_ptr().add(k * nt + t);
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let w0 = _mm256_set1_ps(*w.as_ptr().add(o * in_n + k));
                let w1 = _mm256_set1_ps(*w.as_ptr().add((o + 1) * in_n + k));
                let w2 = _mm256_set1_ps(*w.as_ptr().add((o + 2) * in_n + k));
                let w3 = _mm256_set1_ps(*w.as_ptr().add((o + 3) * in_n + k));
                a00 = _mm256_fmadd_ps(w0, x0, a00);
                a01 = _mm256_fmadd_ps(w0, x1, a01);
                a10 = _mm256_fmadd_ps(w1, x0, a10);
                a11 = _mm256_fmadd_ps(w1, x1, a11);
                a20 = _mm256_fmadd_ps(w2, x0, a20);
                a21 = _mm256_fmadd_ps(w2, x1, a21);
                a30 = _mm256_fmadd_ps(w3, x0, a30);
                a31 = _mm256_fmadd_ps(w3, x1, a31);
            }
            let mut tmp = [0f32; 16];
            for (r, accs) in [(a00, a01), (a10, a11), (a20, a21), (a30, a31)]
                .into_iter()
                .enumerate()
            {
                _mm256_storeu_ps(tmp.as_mut_ptr(), accs.0);
                _mm256_storeu_ps(tmp.as_mut_ptr().add(8), accs.1);
                for tt in 0..16 {
                    *out_ptr.add((t + tt) * out_n + o + r) = tmp[tt];
                }
            }
            t += 16;
        }
        for r in 0..4 {
            matmat_row_tail(
                xt, nt, &w[(o + r) * in_n..(o + r + 1) * in_n], out_n, out_ptr, o + r, t,
            );
        }
        o += 4;
    }
    while o < o_hi {
        matmat_row_tail(xt, nt, &w[o * in_n..(o + 1) * in_n], out_n, out_ptr, o, 0);
        o += 1;
    }
}

fn rmsnorm_row(x: &[f32], w: &[f32], out: &mut [f32], n: usize, eps: f32) {
    let mut ss = 0f64;
    for i in 0..n {
        ss += (x[i] as f64) * (x[i] as f64);
    }
    let mean = (ss / n as f64) as f32;
    let r = 1.0f32 / (mean + eps).sqrt();
    for i in 0..n {
        out[i] = w[i] * x[i] * r;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn exp256_ps(x_in: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_max_ps(x_in, _mm256_set1_ps(-87.0));
    let k = _mm256_floor_ps(_mm256_add_ps(
        _mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634)),
        _mm256_set1_ps(0.5),
    ));
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.6931471805599453), x);
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 720.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let ki = _mm256_cvtps_epi32(k);
    let bits = _mm256_slli_epi32(
        _mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(p, _mm256_castsi256_ps(bits))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn softmax_exp_avx2(s: &mut [f32], m: f32) {
    use std::arch::x86_64::*;
    let mv = _mm256_set1_ps(m);
    let mut i = 0usize;
    while i + 8 <= s.len() {
        let v = _mm256_loadu_ps(s.as_ptr().add(i));
        let e = exp256_ps(_mm256_sub_ps(v, mv));
        _mm256_storeu_ps(s.as_mut_ptr().add(i), e);
        i += 8;
    }
    while i < s.len() {
        s[i] = (s[i] - m).exp();
        i += 1;
    }
}

/// a[i] = silu(a[i]) * y[i] in place. Scalar libm exp per element
/// dominated the expert/FFN sections (~100M calls at 8K tokens);
/// the AVX2 path reuses the softmax polynomial exp.
fn silu_mul(a: &mut [f32], y: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if lanes() && !exp_disabled() {
        unsafe { silu_mul_avx2(a, y) };
        return;
    }
    for i in 0..a.len() {
        a[i] = silu(a[i]) * y[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,sse4.1")]
unsafe fn silu_mul_avx2(a: &mut [f32], y: &[f32]) {
    use std::arch::x86_64::*;
    let one = _mm256_set1_ps(1.0);
    let lo = _mm256_set1_ps(-87.0);
    let hi = _mm256_set1_ps(87.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= a.len() {
        let xv = _mm256_loadu_ps(a.as_ptr().add(i));
        let neg = _mm256_min_ps(
            _mm256_max_ps(_mm256_sub_ps(zero, xv), lo),
            hi,
        );
        let e = exp256_ps(neg);
        let sig = _mm256_div_ps(one, _mm256_add_ps(one, e));
        let r = _mm256_mul_ps(
            _mm256_mul_ps(xv, sig),
            _mm256_loadu_ps(y.as_ptr().add(i)),
        );
        _mm256_storeu_ps(a.as_mut_ptr().add(i), r);
        i += 8;
    }
    while i < a.len() {
        a[i] = silu(a[i]) * y[i];
        i += 1;
    }
}

fn exp_disabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static OFF: AtomicU8 = AtomicU8::new(0);
    let seen = OFF.load(Ordering::Relaxed);
    if seen != 0 {
        return seen == 1;
    }
    let off = std::env::var("RB_NOEXP").map(|v| v == "1").unwrap_or(false);
    OFF.store(if off { 1 } else { 2 }, Ordering::Relaxed);
    off
}

fn softmax_inplace(s: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &v in s.iter() {
        if v > m {
            m = v;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if lanes() && !exp_disabled() {
        unsafe { softmax_exp_avx2(s, m) };
        let sum: f64 = s.iter().map(|&v| v as f64).sum();
        for v in s.iter_mut() {
            *v = (*v as f64 / sum) as f32;
        }
        return;
    }
    let mut sum = 0f64;
    for v in s.iter_mut() {
        let e = ((*v - m) as f64).exp();
        *v = e as f32;
        sum += e;
    }
    for v in s.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    (1.0f64 / (1.0 + (-(x as f64)).exp())) as f32
}

#[inline]
fn silu(x: f32) -> f32 {
    (x as f64 / (1.0 + (-(x as f64)).exp())) as f32
}

fn rope_with(x: &mut [f32], sin: &[f32], cos: &[f32], hd: usize) {
    let half = hd / 2;
    let mut x1 = [0f32; 64];
    let mut x2 = [0f32; 64];
    x1[..half].copy_from_slice(&x[..half]);
    x2[..half].copy_from_slice(&x[half..hd]);
    for i in 0..half {
        let (s, c) = (sin[i], cos[i]);
        x[i] = x1[i] * c - x2[i] * s;
        x[half + i] = x2[i] * c + x1[i] * s;
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_one(
    q_row: &[f32],
    kk: &[f32],
    vv: &[f32],
    sink_k: &[f32],
    sink_v: &[f32],
    bank_k: &[f32],
    bank_v: &[f32],
    cut: usize,
    nbank: usize,
    ring0: usize,
    cap: usize,
    sinks: usize,
    hd: usize,
    h: usize,
    hh: usize,
    qi: usize,
    scale: f32,
    sc: &mut Vec<f32>,
    acc: &mut [f32],
    out: &mut [f32],
) {
    // Online softmax over KV blocks (sinks, carried bank in 64-key
    // blocks, causal tile): scores are never materialized beyond one
    // block, and exp runs vectorized per block. Mathematically the
    // same softmax as the materialized form.
    let _ = sc;
    let mut m = f32::NEG_INFINITY;
    let mut l = 0f32;
    acc.iter_mut().for_each(|v| *v = 0.0);
    let upd = |scores: &[f32], vs: &[f32], vstride: usize,
                   m: &mut f32, l: &mut f32, acc: &mut [f32]| {
        if scores.is_empty() {
            return;
        }
        let bmax = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        if bmax == f32::NEG_INFINITY {
            return;
        }
        let new_m = (*m).max(bmax);
        let corr = (*m - new_m).exp();
        #[cfg(target_arch = "x86_64")]
        if lanes() && !exp_disabled() {
            let mut tmp = [0f32; 64];
            tmp[..scores.len()].copy_from_slice(scores);
            unsafe { softmax_exp_avx2(&mut tmp[..scores.len()], new_m) };
            let mut bsum = 0f32;
            acc.iter_mut().for_each(|v| *v *= corr);
            for (j, &e) in tmp[..scores.len()].iter().enumerate() {
                bsum += e;
                axpy(e, &vs[j * vstride..j * vstride + hd], acc);
            }
            *l = *l * corr + bsum;
            *m = new_m;
            return;
        }
        #[allow(unreachable_code)]
        {
            let mut bsum = 0f32;
            let mut exps = [0f32; 64];
            for (j, &s) in scores.iter().enumerate() {
                exps[j] = (s - new_m).exp();
                bsum += exps[j];
            }
            acc.iter_mut().for_each(|v| *v *= corr);
            for (j, &e) in exps[..scores.len()].iter().enumerate() {
                axpy(e, &vs[j * vstride..j * vstride + hd], acc);
            }
            *l = *l * corr + bsum;
            *m = new_m;
        }
    };
    let mut buf = [0f32; 64];
    for s in 0..sinks {
        buf[s] = dot(q_row, &sink_k[s * hd..s * hd + hd], hd) * scale;
    }
    upd(&buf[..sinks], sink_v, hd, &mut m, &mut l, acc);
    let mut slot = cut;
    while slot < nbank {
        let phys = (ring0 + slot) % cap;
        let take = (nbank - slot).min(64).min(cap - phys);
        for (j, sl) in (slot..slot + take).enumerate() {
            let pp = phys + j;
            debug_assert_eq!(pp, (ring0 + sl) % cap);
            buf[j] = dot(q_row, &bank_k[pp * hd..pp * hd + hd], hd) * scale;
        }
        upd(&buf[..take], &bank_v[phys * hd..], hd, &mut m, &mut l, acc);
        slot += take;
    }
    let mut j0 = 0usize;
    while j0 <= qi {
        let end = (j0 + 64).min(qi + 1);
        for (t, j) in (j0..end).enumerate() {
            let base = (j * h + hh) * hd;
            buf[t] = dot(q_row, &kk[base..base + hd], hd) * scale;
        }
        upd(&buf[..end - j0], &vv[(j0 * h + hh) * hd..], h * hd,
            &mut m, &mut l, acc);
        j0 = end;
    }
    if l > 0.0 {
        let inv = 1.0 / l;
        acc.iter_mut().for_each(|v| *v *= inv);
    }
    out.copy_from_slice(acc);
}

impl Decoder {
    pub fn load(path: &str) -> Result<Decoder, String> {
        let w = Weights::load(path)?;
        let emb = w.need("emb.weight").to_vec();
        let d = w.find("emb.weight").map(|t| t.dims[1]).ok_or("no emb")?;
        let vocab = w.find("emb.weight").map(|t| t.dims[0]).ok_or("no emb")?;
        if vocab != VOCAB {
            return Err(format!("vocabulary is {vocab}, expected {VOCAB}"));
        }
        let mut blocks = Vec::new();
        let mut li = 0;
        while w.has(&format!("blocks.{li}.qkv.weight")) {
            let p = format!("blocks.{li}");
            let exact = w.has(&format!("{p}.sq.weight"));
            blocks.push(Block {
                n1: w.need(&format!("{p}.n1.weight")).to_vec(),
                qkv: w.need(&format!("{p}.qkv.weight")).to_vec(),
                q_norm: w.need(&format!("{p}.q_norm.weight")).to_vec(),
                k_norm: w.need(&format!("{p}.k_norm.weight")).to_vec(),
                rope_inv: w.need(&format!("{p}.rope.inv")).to_vec(),
                sink_k: w.need(&format!("{p}.sink_k")).to_vec(),
                sink_v: w.need(&format!("{p}.sink_v")).to_vec(),
                out: w.need(&format!("{p}.out.weight")).to_vec(),
                n2: w.need(&format!("{p}.n2.weight")).to_vec(),
                w1: w.need(&format!("{p}.mlp.w1.weight")).to_vec(),
                w2: w.need(&format!("{p}.mlp.w2.weight")).to_vec(),
                w3: w.need(&format!("{p}.mlp.w3.weight")).to_vec(),
                sq: if exact { Some(w.need(&format!("{p}.sq.weight")).to_vec()) } else { None },
                sg_w: if exact { Some(w.need(&format!("{p}.sg.weight")).to_vec()) } else { None },
                sg_b: if exact { w.need(&format!("{p}.sg.bias"))[0] } else { 0.0 },
            });
            li += 1;
        }
        if blocks.is_empty() {
            return Err("no blocks".into());
        }
        let layers = blocks.len();
        let sink_dims = w.find("blocks.0.sink_k").map(|t| t.dims.clone()).ok_or("no sink_k")?;
        let heads = sink_dims[0];
        let sinks = sink_dims[1];
        let hd = sink_dims[2];
        if heads * hd != d {
            return Err(format!("{heads} heads of {hd} do not make {d}"));
        }
        let ffn = w.find("blocks.0.mlp.w1.weight").map(|t| t.dims[0]).ok_or("no w1")?;

        let pool = if w.has("pool.w1") {
            let pw1 = w.find("pool.w1").unwrap();
            let pw2 = w.find("pool.w2").unwrap();
            let experts = pw1.dims[0];
            let half = pw1.dims[2] / 2;
            if pw2.dims[1] != half {
                return Err("pool halves disagree".into());
            }
            let mut routers = Vec::new();
            for l in 0..layers {
                routers.push(w.need(&format!("pool.routers.{l}.weight")).to_vec());
            }
            let d_in = pw1.dims[1];
            let mut w1t = vec![0f32; pw1.data.len()];
            for e in 0..experts {
                for k in 0..d_in {
                    for o in 0..2 * half {
                        w1t[e * d_in * 2 * half + o * d_in + k] =
                            pw1.data[e * d_in * 2 * half + k * 2 * half + o];
                    }
                }
            }
            let d_out = pw2.dims[2];
            let mut w2t = vec![0f32; pw2.data.len()];
            for e in 0..experts {
                for ii in 0..half {
                    for j in 0..d_out {
                        w2t[e * half * d_out + j * half + ii] =
                            pw2.data[e * half * d_out + ii * d_out + j];
                    }
                }
            }
            Some(Pool {
                routers,
                w1t,
                w2t,
                experts,
                top_k: 2,
                half,
            })
        } else {
            None
        };

        let slow = if w.has("slow.wq.weight") {
            Some(Slow {
                gates: w.need("slow.gates").to_vec(),
                wq: w.need("slow.wq.weight").to_vec(),
                wk: w.need("slow.wk.weight").to_vec(),
                wv: w.need("slow.wv.weight").to_vec(),
                read_proj: w.need("slow.read_proj.weight").to_vec(),
                erase_w: w.need("slow.erase_g.weight").to_vec(),
                erase_b: w.need("slow.erase_g.bias").to_vec(),
                write_w: w.need("slow.write_g.weight").to_vec(),
                write_b: w.need("slow.write_g.bias").to_vec(),
                branch: 4,
                levels: w.need("slow.gates").len(),
            })
        } else {
            None
        };

        let tile = 64usize;
        let band = 64usize;
        // The reach a checkpoint was trained for belongs to the checkpoint, but
        // the port served one number for every dump. It is worth being able to
        // widen it, because long reach is the one thing a small machine pays
        // for by the byte, and an override lets that price be measured instead
        // of argued about. Until a dump carries its own window, this is where
        // the setting lives.
        let window = match std::env::var("RB_WINDOW") {
            Ok(text) => match text.trim().parse::<usize>() {
                Ok(n) if n >= band => n,
                _ => {
                    eprintln!("RB_WINDOW {text:?} is not a window of at least {band}; using 128");
                    128
                }
            },
            Err(_) => 128,
        };
        let cfg = Cfg {
            d,
            layers,
            heads,
            hd,
            sinks,
            tile,
            window,
            band,
            keep: window + band + 8,
            cap: window + band + 8 + band,
            ffn,
            experts: pool.as_ref().map(|p| p.experts).unwrap_or(0),
            top_k: pool.as_ref().map(|p| p.top_k).unwrap_or(0),
            levels: slow.as_ref().map(|s| s.levels).unwrap_or(0),
            branch: 4,
        };

        let norm = w.need("norm.weight").to_vec();
        let zp_w = if w.has("zp_w") { w.need("zp_w").to_vec() } else { vec![1.0; layers] };
        let gate = |name: &str| if w.has(name) { w.scalar(name) } else { 1.0 };
        let g_bank = gate("gates.bank");
        let g_moe = gate("gates.moe");
        let g_slow = gate("gates.slow");
        let g_zp = gate("gates.zp");

        let rope_shared = blocks.windows(2).all(|w| w[0].rope_inv == w[1].rope_inv);
        let st = State {
            t: 0,
            k: vec![vec![0f32; cfg.cap * heads * hd]; layers],
            v: vec![vec![0f32; cfg.cap * heads * hd]; layers],
            n: 0,
            k0: 0,
            ring0: 0,
            bank: Vec::new(),
            mems: vec![vec![0f32; d * d]; cfg.levels],
            read_vec: vec![0f32; d],
            tile_sums: vec![vec![0f32; d]; layers],
            tile_n: 0,
        };

        let mut dec = Decoder {
            cfg,
            emb,
            norm,
            blocks,
            pool,
            slow,
            zp_w,
            g_bank,
            g_moe,
            g_slow,
            g_zp,
            skip: std::env::var("RB_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
            rope_shared,
            debug: std::env::var("RB_DEBUG").is_ok(),
            trace: Vec::new(),
            st,
            exec: WorkerPool::new_capped(),
        };
        dec.reset();
        Ok(dec)
    }

    pub fn reset(&mut self) {
        let d = self.cfg.d;
        self.st.t = 0;
        self.st.n = 0;
        self.st.k0 = 0;
        self.st.ring0 = 0;
        self.st.bank.clear();
        self.st.read_vec = vec![0f32; d];
        for l in 0..self.cfg.layers {
            self.st.k[l].iter_mut().for_each(|x| *x = 0.0);
            self.st.v[l].iter_mut().for_each(|x| *x = 0.0);
            self.st.tile_sums[l].iter_mut().for_each(|x| *x = 0.0);
        }
        for mem in self.st.mems.iter_mut() {
            mem.iter_mut().for_each(|x| *x = 0.0);
        }
        self.st.tile_n = 0;
    }

    fn visible_from(&self, t: usize) -> usize {
        let cfg = self.cfg;
        let t_off = (t / cfg.tile) * cfg.tile;
        let anchor = t_off + cfg.band * ((t - t_off) / cfg.band);
        anchor.saturating_sub(cfg.window)
    }

    pub fn position(&self) -> usize {
        self.st.t
    }

    /// The window this process is actually running, so a caller can compare it
    /// with what it believes it configured instead of assuming agreement.
    pub fn window(&self) -> usize {
        self.cfg.window
    }

    /// One call of at most `band` bytes. Returns the logits for the last one.
    pub fn step(&mut self, tokens: &[u16]) -> Vec<f32> { self.step_impl(tokens, false) }

    /// Like step, but returns logits for every position (flat
    /// `n * VOCAB`): the verification forward for speculative decoding.
    pub fn step_all(&mut self, tokens: &[u16]) -> Vec<f32> { self.step_impl(tokens, true) }

    pub fn tile(&self) -> usize { self.cfg.tile }

    fn step_impl(&mut self, tokens: &[u16], all_logits: bool) -> Vec<f32> {
        let cfg = self.cfg;
        let d = cfg.d;
        let h = cfg.heads;
        let hd = cfg.hd;
        let n = tokens.len();
        assert!(n >= 1 && n <= cfg.band, "a call must fit inside one band");
        let t0 = self.st.t;
        assert!(
            (t0 % cfg.tile) + n <= cfg.tile,
            "a call crossed a tile edge at {t0}"
        );
        let lo = self.visible_from(t0);
        let cut = if self.st.n == 0 {
            0
        } else {
            lo.saturating_sub(self.st.k0).min(self.st.n)
        };
        if self.st.n == 0 {
            self.st.k0 = t0;
        }

        let mut x = vec![0f32; n * d];
        for (i, &b) in tokens.iter().enumerate() {
            let bi = b as usize;
            assert!(bi < VOCAB, "byte {bi} is outside the vocabulary");
            x[i * d..i * d + d].copy_from_slice(&self.emb[bi * d..bi * d + d]);
        }
        if self.skip & 8 == 0 && self.slow.is_some() {
            let g = self.g_slow;
            for i in 0..n {
                axpy(g, &self.st.read_vec, &mut x[i * d..i * d + d]);
            }
        }
        let dbg = self.debug;
        let mut trace: Vec<(String, Vec<f32>)> = Vec::new();
        if dbg {
            trace.push(("emb".to_string(), x[..d].to_vec()));
        }

        let mut xn = vec![0f32; n * d];
        let mut qkv = vec![0f32; n * 3 * d];
        let mut q = vec![0f32; n * h * hd];
        let mut kk = vec![0f32; n * h * hd];
        let mut vv = vec![0f32; n * h * hd];
        let mut att = vec![0f32; n * h * hd];
        let scale = 1.0f32 / (hd as f32).sqrt();

        let prof_on = std::env::var_os("RB_PROFILE").is_some();
        let (mut p_pre, mut p_attn, mut p_out, mut p_bank, mut p_ffn, mut p_pool) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO,
             std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO);
        let mut tseg = std::time::Instant::now();

        let half_h0 = hd / 2;
        let mut sin_t = vec![0f32; n * half_h0];
        let mut cos_t = vec![0f32; n * half_h0];
        for li in 0..cfg.layers {
            let blk = &self.blocks[li];
            for i in 0..n {
                rmsnorm_row(&x[i * d..i * d + d], &blk.n1, &mut xn[i * d..i * d + d], d, RMS_EPS);
            }
            if dbg && li == 0 {
                trace.push(("l0.xn".to_string(), xn[..d].to_vec()));
            }
            matmat_rows(&xn, n, &blk.qkv, 3 * d, d, &mut qkv, self.exec.as_ref());
            let half_h = hd / 2;
            if li == 0 || !self.rope_shared {
                for i in 0..n {
                    let pos = (t0 + i) as f64;
                    for j in 0..half_h {
                        let f = pos * (blk.rope_inv[j] as f64);
                        let (s, c) = f.sin_cos();
                        sin_t[i * half_h + j] = s as f32;
                        cos_t[i * half_h + j] = c as f32;
                    }
                }
            }
            for i in 0..n {
                for hh in 0..h {
                    let base = i * 3 * d + hh * hd;
                    let qd = (i * h + hh) * hd;
                    rmsnorm_row(&qkv[base..base + hd], &blk.q_norm, &mut q[qd..qd + hd], hd, RMS_EPS);
                    rope_with(&mut q[qd..qd + hd], &sin_t[i * half_h..(i + 1) * half_h], &cos_t[i * half_h..(i + 1) * half_h], hd);
                    rmsnorm_row(
                        &qkv[base + d..base + d + hd],
                        &blk.k_norm,
                        &mut kk[qd..qd + hd],
                        hd,
                        RMS_EPS,
                    );
                    rope_with(&mut kk[qd..qd + hd], &sin_t[i * half_h..(i + 1) * half_h], &cos_t[i * half_h..(i + 1) * half_h], hd);
                    vv[qd..qd + hd].copy_from_slice(&qkv[base + 2 * d..base + 2 * d + hd]);
                }
            }
            if dbg && li == 0 {
                trace.push(("l0.q0".to_string(), q[..hd].to_vec()));
                trace.push(("l0.k0".to_string(), kk[..hd].to_vec()));
            }
            p_pre += tseg.elapsed(); tseg = std::time::Instant::now();
            let carried = self.st.n - cut;
            let mut sc: Vec<f32> = Vec::with_capacity(cfg.sinks + carried + n);
            let mut acc = vec![0f32; hd];
            if n >= 16 {
                if let Some(pool) = self.exec.as_ref() {
                    let q_ptr = q.as_ptr() as usize;
                    let kk_ptr = kk.as_ptr() as usize;
                    let vv_ptr = vv.as_ptr() as usize;
                    let sk_ptr = blk.sink_k.as_ptr() as usize;
                    let sv_ptr = blk.sink_v.as_ptr() as usize;
                    let bk_ptr = self.st.k[li].as_ptr() as usize;
                    let bv_ptr = self.st.v[li].as_ptr() as usize;
                    let att_ptr = att.as_mut_ptr() as usize;
                    let (sinks_, hd_, h_, cap_, cut_, nbank_, scale_, ring0_) =
                        (cfg.sinks, hd, h, cfg.cap, cut, self.st.n, scale, self.st.ring0);
                    let items = n * h_;
                    let nw = (pool.workers() * 2).min(items).max(1);
                    let mut jobs: Vec<Box<dyn FnOnce() + Send>> =
                        Vec::with_capacity(nw);
                    for j0 in 0..nw {
                        jobs.push(Box::new(move || {
                            let q = unsafe {
                                std::slice::from_raw_parts(
                                    q_ptr as *const f32, n * h_ * hd_)
                            };
                            let kk = unsafe {
                                std::slice::from_raw_parts(
                                    kk_ptr as *const f32, n * h_ * hd_)
                            };
                            let vv = unsafe {
                                std::slice::from_raw_parts(
                                    vv_ptr as *const f32, n * h_ * hd_)
                            };
                            let sk = unsafe {
                                std::slice::from_raw_parts(
                                    sk_ptr as *const f32, h_ * sinks_ * hd_)
                            };
                            let sv = unsafe {
                                std::slice::from_raw_parts(
                                    sv_ptr as *const f32, h_ * sinks_ * hd_)
                            };
                            let bk = unsafe {
                                std::slice::from_raw_parts(
                                    bk_ptr as *const f32, h_ * cap_ * hd_)
                            };
                            let bv = unsafe {
                                std::slice::from_raw_parts(
                                    bv_ptr as *const f32, h_ * cap_ * hd_)
                            };
                            let out = unsafe {
                                std::slice::from_raw_parts_mut(
                                    att_ptr as *mut f32, n * h_ * hd_)
                            };
                            let mut sc: Vec<f32> = Vec::new();
                            let mut accv = vec![0f32; hd_];
                            let mut idx = j0;
                            while idx < items {
                                let i = idx / h_;
                                let hh = idx % h_;
                                let qd = (i * h_ + hh) * hd_;
                                attend_one(
                                    &q[qd..qd + hd_], kk, vv,
                                    &sk[hh * sinks_ * hd_..(hh + 1) * sinks_ * hd_],
                                    &sv[hh * sinks_ * hd_..(hh + 1) * sinks_ * hd_],
                                    &bk[hh * cap_ * hd_..(hh + 1) * cap_ * hd_],
                                    &bv[hh * cap_ * hd_..(hh + 1) * cap_ * hd_],
                                    cut_, nbank_, ring0_, cap_, sinks_, hd_, h_, hh, i, scale_,
                                    &mut sc, &mut accv, &mut out[qd..qd + hd_],
                                );
                                idx += nw;
                            }
                        }));
                    }
                    pool.run(jobs);
                } else {
                    for i in 0..n {
                        for hh in 0..h {
                            let qd = (i * h + hh) * hd;
                            attend_one(
                                &q[qd..qd + hd], &kk, &vv,
                                &blk.sink_k[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                                &blk.sink_v[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                                &self.st.k[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                                &self.st.v[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                                cut, self.st.n, self.st.ring0, cfg.cap, cfg.sinks, hd, h, hh, i, scale,
                                &mut sc, &mut acc, &mut att[qd..qd + hd],
                            );
                        }
                    }
                }
            } else {
                for i in 0..n {
                    for hh in 0..h {
                        let qd = (i * h + hh) * hd;
                        attend_one(
                            &q[qd..qd + hd], &kk, &vv,
                            &blk.sink_k[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                            &blk.sink_v[hh * cfg.sinks * hd..(hh + 1) * cfg.sinks * hd],
                            &self.st.k[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                            &self.st.v[li][hh * cfg.cap * hd..(hh + 1) * cfg.cap * hd],
                            cut, self.st.n, self.st.ring0, cfg.cap, cfg.sinks, hd, h, hh, i, scale,
                            &mut sc, &mut acc, &mut att[qd..qd + hd],
                        );
                    }
                }
            }
            if dbg && li == 0 {
                trace.push(("l0.att0".to_string(), att[..hd].to_vec()));
            }
            p_attn += tseg.elapsed(); tseg = std::time::Instant::now();
            let mut oall = vec![0f32; n * d];
            matmat_rows(&att, n, &blk.out, d, h * hd, &mut oall, self.exec.as_ref());
            for i in 0..n {
                axpy(1.0, &oall[i * d..i * d + d], &mut x[i * d..i * d + d]);
            }

            if dbg && li == 0 {
                trace.push(("l0.out".to_string(), x[..d].to_vec()));
            }
            p_out += tseg.elapsed(); tseg = std::time::Instant::now();
            if let Some(sq) = if self.skip & 4 == 0 { blk.sq.as_ref() } else { None } {
                let nbank = self.st.bank.len() / d;
                if nbank > 0 {
                    let mut qs_all = vec![0f32; n * d];
                    matmat_rows(&x, n, sq, d, d, &mut qs_all, self.exec.as_ref());
                    for i in 0..n {
                        let qs = &qs_all[i * d..i * d + d];
                        let mut sc = vec![0f32; nbank];
                        for s in 0..nbank {
                            sc[s] = dot(qs, &self.st.bank[s * d..s * d + d], d);
                        }
                        softmax_inplace(&mut sc);
                        let sgv = dot(&x[i * d..i * d + d], blk.sg_w.as_ref().unwrap(), d) + blk.sg_b;
                        let gate = self.g_bank * sigmoid(sgv);
                        for s in 0..nbank {
                            let w = gate * sc[s];
                            axpy(
                                w,
                                &self.st.bank[s * d..s * d + d],
                                &mut x[i * d..i * d + d],
                            );
                        }
                    }
                }
            }

            p_bank += tseg.elapsed(); tseg = std::time::Instant::now();
            let ff = cfg.ffn;
            // skipped in place rather than duplicated behind an `if`: the mask is
            // only ever used to bisect a parity difference
            if self.skip & 2 == 0 {
                let mut xm_all = vec![0f32; n * d];
                for i in 0..n {
                    rmsnorm_row(&x[i * d..i * d + d], &blk.n2,
                                &mut xm_all[i * d..i * d + d], d, RMS_EPS);
                }
                let mut h1_all = vec![0f32; n * ff];
                let mut h3_all = vec![0f32; n * ff];
                matmat_rows(&xm_all, n, &blk.w1, ff, d, &mut h1_all, self.exec.as_ref());
                matmat_rows(&xm_all, n, &blk.w3, ff, d, &mut h3_all, self.exec.as_ref());
                silu_mul(&mut h1_all, &h3_all);
                let mut o_all = vec![0f32; n * d];
                matmat_rows(&h1_all, n, &blk.w2, d, ff, &mut o_all, self.exec.as_ref());
                for i in 0..n {
                    axpy(1.0, &o_all[i * d..i * d + d], &mut x[i * d..i * d + d]);
                }
            }

            if dbg && li == 0 {
                trace.push(("l0.mlp".to_string(), x[..d].to_vec()));
            }
            p_ffn += tseg.elapsed(); tseg = std::time::Instant::now();
            if let Some(pool) = if self.skip & 1 == 0 { self.pool.as_ref() } else { None } {
                let half = pool.half;
                let e_n = pool.experts;
                // Grouped path: router scores for all tokens in one GEMM,
                // then one GEMM per expert over its tokens (weights stream
                // once per group instead of once per token). The per-token
                // path remains for dbg traces and single-token steps.
                let grouped = !dbg && n > 1
                    && std::env::var("RB_POOL_GROUP").map(|v| v != "0").unwrap_or(true);
                if grouped {
                    let mut sc_all = vec![0f32; n * e_n];
                    matmat_rows(&x, n, &pool.routers[li], e_n, d, &mut sc_all, self.exec.as_ref());
                    let mut groups: Vec<Vec<(usize, f32)>> = vec![Vec::new(); e_n];
                    let mut probs = vec![0f32; e_n];
                    let mut order: Vec<usize> = (0..e_n).collect();
                    for i in 0..n {
                        probs.copy_from_slice(&sc_all[i * e_n..(i + 1) * e_n]);
                        softmax_inplace(&mut probs);
                        order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap());
                        let sel = &order[..pool.top_k.min(e_n)];
                        let tot: f32 = sel.iter().map(|e| probs[*e]).sum();
                        for e in sel {
                            groups[*e].push((i, probs[*e] / tot));
                        }
                    }
                    let g = self.g_moe;
                    let (mut xg, mut h_all, mut a_all, mut o_grp) =
                        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    for e in 0..e_n {
                        let grp = &groups[e];
                        if grp.is_empty() {
                            continue;
                        }
                        let m = grp.len();
                        xg.clear();
                        xg.resize(m * d, 0.0);
                        for (r, &(tok, _)) in grp.iter().enumerate() {
                            xg[r * d..(r + 1) * d].copy_from_slice(&x[tok * d..(tok + 1) * d]);
                        }
                        let w1t = &pool.w1t[e * d * 2 * half..(e + 1) * d * 2 * half];
                        h_all.clear();
                        h_all.resize(m * 2 * half, 0.0);
                        matmat_rows(&xg, m, w1t, 2 * half, d, &mut h_all, self.exec.as_ref());
                        a_all.clear();
                        a_all.resize(m * half, 0.0);
                        for r in 0..m {
                            let hh = &h_all[r * 2 * half..(r + 1) * 2 * half];
                            let act = &mut a_all[r * half..(r + 1) * half];
                            act.copy_from_slice(&hh[..half]);
                            silu_mul(act, &hh[half..]);
                        }
                        let w2t = &pool.w2t[e * half * d..(e + 1) * half * d];
                        o_grp.clear();
                        o_grp.resize(m * d, 0.0);
                        matmat_rows(&a_all, m, w2t, d, half, &mut o_grp, self.exec.as_ref());
                        for (r, &(tok, wgt)) in grp.iter().enumerate() {
                            let src = &o_grp[r * d..(r + 1) * d];
                            axpy(g * wgt, src, &mut x[tok * d..(tok + 1) * d]);
                        }
                    }
                } else {
                for i in 0..n {
                    let mut sc = vec![0f32; e_n];
                    matvec(&x[i * d..i * d + d], &pool.routers[li], e_n, d, &mut sc);
                    let probs = {
                        let mut p = sc.clone();
                        softmax_inplace(&mut p);
                        p
                    };
                    if dbg && li == 0 {
                        trace.push(("l0.probs".to_string(), probs.clone()));
                    }
                    let mut order: Vec<usize> = (0..e_n).collect();
                    order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap());
                    let sel = &order[..pool.top_k.min(e_n)];
                    let tot: f32 = sel.iter().map(|e| probs[*e]).sum();
                    let mut wof = vec![0f32; e_n];
                    for e in sel {
                        wof[*e] += probs[*e] / tot;
                    }
                    let mut hh = vec![0f32; 2 * half];
                    let mut act = vec![0f32; half];
                    let mut oe = vec![0f32; d];
                    // The experts read the same input: accumulate their outputs
                    // here and touch x once, at the end, the way the reference
                    // adds `g_moe * pool(x)` to a fresh tensor.
                    let mut out_i = vec![0f32; d];
                    for e in 0..e_n {
                        if wof[e] == 0.0 {
                            continue;
                        }
                        // dot formulation over the load-time transposes
                        // (w1t is (2h, d) row-major): each output is a
                        // contiguous dot AVX2 kernel, no hh re-reads.
                        let w1t = &pool.w1t[e * d * 2 * half..(e + 1) * d * 2 * half];
                        matvec(&x[i * d..i * d + d], w1t, 2 * half, d, &mut hh);
                        for j in 0..half {
                            act[j] = silu(hh[j]) * hh[half + j];
                        }
                        if dbg && li == 0 {
                            trace.push((format!("l0.hh{e}"), hh.clone()));
                            trace.push((format!("l0.act{e}"), act.clone()));
                        }
                        let w2t = &pool.w2t[e * half * d..(e + 1) * half * d];
                        matvec(&act, w2t, d, half, &mut oe);
                        let w = wof[e];
                        axpy(w, &oe, &mut out_i);
                    }
                    let g = self.g_moe;
                    axpy(g, &out_i, &mut x[i * d..i * d + d]);
                }
                }
            }

            p_pool += tseg.elapsed(); tseg = std::time::Instant::now();
            if dbg && li == 0 {
                trace.push(("l0.pool".to_string(), x[..d].to_vec()));
            }
            if dbg {
                trace.push((format!("x{li}"), x[..d].to_vec()));
            }

            for i in 0..n {
                axpy(1.0, &x[i * d..i * d + d], &mut self.st.tile_sums[li][..d]);
            }

            for hh in 0..h {
                for i in 0..n {
                    let phys = (self.st.ring0 + self.st.n + i) % cfg.cap;
                    let dst = (hh * cfg.cap + phys) * hd;
                    let src = (i * h + hh) * hd;
                    self.st.k[li][dst..dst + hd].copy_from_slice(&kk[src..src + hd]);
                    self.st.v[li][dst..dst + hd].copy_from_slice(&vv[src..src + hd]);
                }
            }
        }

        self.st.n += n;
        if self.st.n > cfg.keep {
            let drop = self.st.n - cfg.keep;
            self.st.ring0 = (self.st.ring0 + drop) % cfg.cap;
            self.st.n -= drop;
            self.st.k0 += drop;
        }

        let logits = if all_logits {
            let mut xn_all = vec![0f32; n * d];
            for i in 0..n {
                rmsnorm_row(&x[i * d..i * d + d], &self.norm, &mut xn_all[i * d..i * d + d], d, RMS_EPS);
            }
            let mut all = vec![0f32; n * VOCAB];
            matmat_rows(&xn_all, n, &self.emb, VOCAB, d, &mut all, self.exec.as_ref());
            all
        } else {
            let last = n - 1;
            let mut xl = vec![0f32; d];
            rmsnorm_row(&x[last * d..last * d + d], &self.norm, &mut xl, d, RMS_EPS);
            let mut logits = vec![0f32; VOCAB];
            matvec(&xl, &self.emb, VOCAB, d, &mut logits);
            logits
        };

        self.st.t = t0 + n;
        self.st.tile_n += n;
        if dbg {
            trace.push(("logits".to_string(), logits.clone()));
            self.trace = trace;
        }
        if self.st.tile_n >= cfg.tile {
            assert_eq!(self.st.tile_n, cfg.tile, "a call crossed a tile edge");
            self.close_tile();
        }
        if prof_on {
            eprintln!("PROFILE {} {} {} {} {} {} {} {} {}", t0, n,
                p_pre.as_micros(), p_attn.as_micros(), p_out.as_micros(),
                p_bank.as_micros(), p_ffn.as_micros(), p_pool.as_micros(),
                tseg.elapsed().as_micros());
        }
        logits
    }

    /// Snapshot the mutable state a following chunk of `chunk_len`
    /// tokens will touch, for speculative verification rollback.
    /// KV slots the chunk's appends will overwrite are copied;
    /// slow memories are cloned only when the chunk may close a tile.
    pub fn snapshot(&self, chunk_len: usize) -> SpecSnapshot {
        let cfg = &self.cfg;
        let hd = cfg.hd;
        let start = (self.st.ring0 + self.st.n) % cfg.cap;
        let segs: Vec<(usize, usize)> = if start + chunk_len <= cfg.cap {
            vec![(start, chunk_len)]
        } else {
            vec![(start, cfg.cap - start), (0, chunk_len - (cfg.cap - start))]
        };
        let mut kv: Vec<(usize, usize, usize, Vec<f32>, Vec<f32>)> = Vec::new();
        for li in 0..cfg.layers {
            for hh in 0..cfg.heads {
                for &(p0, len) in &segs {
                    let base = (hh * cfg.cap + p0) * hd;
                    kv.push((li, hh, p0,
                             self.st.k[li][base..base + len * hd].to_vec(),
                             self.st.v[li][base..base + len * hd].to_vec()));
                }
            }
        }
        let mems = if self.st.tile_n + chunk_len >= cfg.tile {
            Some(self.st.mems.clone())
        } else { None };
        SpecSnapshot {
            t: self.st.t, n: self.st.n, k0: self.st.k0, ring0: self.st.ring0,
            tile_n: self.st.tile_n,
            tile_sums: self.st.tile_sums.clone(),
            read_vec: self.st.read_vec.clone(),
            bank_len: self.st.bank.len(),
            mems, kv,
        }
    }

    pub fn restore(&mut self, snap: SpecSnapshot) {
        self.st.t = snap.t;
        self.st.n = snap.n;
        self.st.k0 = snap.k0;
        self.st.ring0 = snap.ring0;
        self.st.tile_n = snap.tile_n;
        self.st.tile_sums = snap.tile_sums;
        self.st.read_vec = snap.read_vec;
        self.st.bank.truncate(snap.bank_len);
        if let Some(m) = snap.mems { self.st.mems = m; }
        for (li, hh, p0, ks, vs) in snap.kv {
            let base = (hh * self.cfg.cap + p0) * self.cfg.hd;
            self.st.k[li][base..base + ks.len()].copy_from_slice(&ks);
            self.st.v[li][base..base + vs.len()].copy_from_slice(&vs);
        }
    }

    fn close_tile(&mut self) {
        let cfg = self.cfg;
        let d = cfg.d;
        let tn = self.st.tile_n as f32;
        let mut means: Vec<Vec<f32>> = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let mut mrow = vec![0f32; d];
            for j in 0..d {
                mrow[j] = self.st.tile_sums[l][j] / tn;
            }
            means.push(mrow);
        }
        let mut w = self.zp_w.clone();
        softmax_inplace(&mut w);
        let mut z = vec![0f32; d];
        let mut mix = vec![0f32; d];
        for l in 0..cfg.layers {
            for j in 0..d {
                mix[j] += w[l] * means[l][j];
            }
        }
        let g = self.g_zp;
        for j in 0..d {
            z[j] = ((1.0 - g) * means[cfg.layers - 1][j] + g * mix[j]).tanh();
        }
        self.st.bank.extend_from_slice(&z);

        let tile_idx = self.st.t / cfg.tile - 1;
        if let Some(slow) = &self.slow {
            let mems = &mut self.st.mems;
            let mut q = vec![0f32; d];
            let mut k = vec![0f32; d];
            let mut v = vec![0f32; d];
            matvec(&z, &slow.wq, d, d, &mut q);
            matvec(&z, &slow.wk, d, d, &mut k);
            matvec(&z, &slow.wv, d, d, &mut v);
            for j in 0..d {
                v[j] = v[j].tanh();
            }
            let mut kn = 0f64;
            for j in 0..d {
                kn += (k[j] as f64) * (k[j] as f64);
            }
            let kn = kn.sqrt() as f32 + 1e-6;
            for j in 0..d {
                k[j] /= kn;
            }
            let mut lvl = 0usize;
            for cand in (1..slow.levels).rev() {
                let mut step = 1usize;
                for _ in 0..cand {
                    step *= slow.branch;
                }
                if (tile_idx + 1) % step == 0 {
                    lvl = cand;
                    break;
                }
            }
            let m = &mems[lvl];
            let mut mk = vec![0f32; d];
            for i in 0..d {
                let mut acc = 0f64;
                for j in 0..d {
                    acc += (m[i * d + j] as f64) * (k[j] as f64);
                }
                mk[i] = acc as f32;
            }
            let mut erase = vec![0f32; d];
            let mut write = vec![0f32; d];
            for i in 0..d {
                let mut ae = slow.erase_b[i] as f64;
                let mut aw = slow.write_b[i] as f64;
                for j in 0..d {
                    ae += (slow.erase_w[i * d + j] as f64) * (z[j] as f64);
                    aw += (slow.write_w[i * d + j] as f64) * (z[j] as f64);
                }
                erase[i] = sigmoid(ae as f32);
                write[i] = sigmoid(aw as f32);
            }
            let mut upd = vec![0f32; d * d];
            for i in 0..d {
                let dv = v[i] - mk[i];
                for j in 0..d {
                    upd[i * d + j] = dv * k[j];
                }
            }
            let mem = &mut mems[lvl];
            for i in 0..d {
                for j in 0..d {
                    mem[i * d + j] = erase[i] * mem[i * d + j] + write[i] * upd[i * d + j];
                }
            }
            let mut read = vec![0f32; d];
            for l in 0..slow.levels {
                let g_l = slow.gates[l];
                let mem = &mems[l];
                for i in 0..d {
                    let mut acc = 0f64;
                    for j in 0..d {
                        acc += (mem[i * d + j] as f64) * (q[j] as f64);
                    }
                    read[i] += g_l * acc as f32;
                }
            }
            let mut rv = vec![0f32; d];
            matvec(&read, &slow.read_proj, d, d, &mut rv);
            for j in 0..d {
                rv[j] = rv[j].tanh();
            }
            self.st.read_vec = rv;
        }

        for l in 0..cfg.layers {
            for j in 0..d {
                self.st.tile_sums[l][j] = 0.0;
            }
        }
        self.st.tile_n = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp256_matches_scalar() {
        use std::arch::x86_64::*;
        if !lanes() {
            return;
        }
        let mut worst = 0f32;
        let mut worst_x = 0f32;
        for xi in -870i32..=0 {
            let x = xi as f32 / 10.0;
            let got = unsafe { exp256_ps(_mm256_set1_ps(x)) };
            let mut buf = [0f32; 8];
            unsafe { _mm256_storeu_ps(buf.as_mut_ptr(), got) };
            let want = x.exp();
            for &g in &buf {
                assert!(g.is_finite(), "exp({x}) = {g}");
                let rel = ((g - want) / want).abs();
                if rel > worst {
                    worst = rel;
                    worst_x = x;
                }
            }
        }
        assert!(worst < 1e-4, "worst rel err {worst} at x={worst_x}");
    }

    #[test]
    fn gemm_rows_matches_reference() {
        fn fill(n: usize, seed: u32) -> Vec<f32> {
            let mut s = seed;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((s >> 9) as f32) / 8388608.0 - 1.0
                })
                .collect()
        }
        for (nt, out_n, in_n) in [(64usize, 384usize, 128usize), (32, 1024, 128), (5, 37, 29), (16, 32, 32), (2, 3, 7)] {
            let x = fill(nt * in_n, 7);
            let w = fill(out_n * in_n, 13);
            let mut got = vec![0f32; nt * out_n];
            gemm_rows(&x, nt, &w, out_n, in_n, &mut got, None);
            for t in 0..nt {
                for o in 0..out_n {
                    let mut s = 0f32;
                    for k in 0..in_n {
                        s += x[t * in_n + k] * w[o * in_n + k];
                    }
                    let g = got[t * out_n + o];
                    assert!(
                        (s - g).abs() <= 1e-3 * (1.0 + s.abs()),
                        "shape {nt}x{out_n}x{in_n} at {t},{o}: ref {s} got {g}"
                    );
                }
            }
        }
    }
}
