//! Extracted from model.rs: kernel implementation.
use super::*;

/// out[t * out_n + o] = sum_k x[t * in_n + k] * w[o * in_n + k] for a
/// tile of nt tokens. Weights stream once per tile (not per token):
/// activations transpose to (in_n, nt) so the inner loop runs over
/// tokens with a broadcast weight scalar. nt == 1 keeps the matvec
/// path (decode steps are single-token; the transpose would only
/// add overhead). nt >= 16 splits output rows across the pool.
pub(crate) fn matmat_rows(
    x: &[f32],
    nt: usize,
    w: &[f32],
    wh: Option<&[u16]>,
    out_n: usize,
    in_n: usize,
    out: &mut [f32],
    pool: Option<&WorkerPool>,
    use_gemm: bool,
) {
    assert!(
        out_n == 0 || !w.is_empty() || wh.is_some(),
        "matmat_rows has neither f32 nor f16 weights"
    );
    if nt == 1 {
        // Decode: one token, so split the rows across the pool instead of
        // leaving seven cores idle. Small matrices stay inline.
        if let Some(pool) = pool {
            let mut b = MatvecBatch::new(pool);
            b.matvec(x, w, wh, out_n, in_n, out);
            b.finish();
            return;
        }
        matvec(x, w, wh, out_n, in_n, out);
        return;
    }
    // A decoder loaded with REBAR_RS_F16 may keep only the half copy, and some
    // matrices (the embedding, `sq`) keep both. The batched kernels below are
    // f32-only, so walk the rows through the same `matvec` decode uses: that
    // picks the half kernel whenever `wh` is present and the processor can
    // widen it, and it keeps a prefill row numerically identical to a
    // single-token row instead of silently reading an empty f32 slice.
    // About 1.5x slower than the gemm batch path, which is the price of the
    // 12.3 MB of resident memory the f32 copy would need.
    if let Some(h) = wh {
        for i in 0..nt {
            matvec(
                &x[i * in_n..(i + 1) * in_n],
                w,
                Some(h),
                out_n,
                in_n,
                &mut out[i * out_n..(i + 1) * out_n],
            );
        }
        return;
    }
    if use_gemm {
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
                // The jobs only read the transpose and write disjoint output
                // rows; the borrow stays here until the pool drains, so no
                // Arc or job boxes are needed.
                let xt_ptr = buf.as_ptr() as usize;
                let w_ptr = w.as_ptr() as usize;
                let out_ptr = out.as_mut_ptr() as usize;
                let nw = pool.workers();
                let span = out_n.div_ceil(nw);
                pool.run_jobs((0..nw).filter_map(move |j| {
                    let o = j * span;
                    if o >= out_n {
                        return None;
                    }
                    Some(Job::Matmat {
                        xt: xt_ptr,
                        nt,
                        w: w_ptr,
                        out_n,
                        in_n,
                        out: out_ptr,
                        lo: o,
                        hi: (o + span).min(out_n),
                    })
                }));
                return;
            }
        }
        unsafe { matmat_range(&buf, nt, w, out_n, in_n, out.as_mut_ptr(), 0, out_n) };
    });
}

/// GEMM-backed matmat via the `gemm` crate (packed, cache-blocked
/// kernels): C[t][o] = sum_k x[t*in_n+k] * w[o*in_n+k]. The hand
/// kernel below re-reads the transposed activations once per 4-row
/// block and measured bandwidth-bound (flat scaling 4->16 cores);
/// gemm packs panels under its own blocking. RB_GEMM=0 falls back.
pub(crate) fn gemm_rows(
    x: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out: &mut [f32],
    pool: Option<&WorkerPool>,
) {
    if let Some(pool) = pool {
        let mut b = GemmBatch::new(pool);
        b.gemm(x, nt, w, out_n, in_n, out);
        b.finish();
        return;
    }
    unsafe { gemm_call(out.as_mut_ptr(), out_n, 0, out_n, x, nt, w, in_n) };
}

/// Several independent GEMMs dispatched to the pool once.
///
/// Every dispatch is a barrier, so a layer that needs four expert products
/// should not pay four barriers: the jobs of all of them go into one batch
/// and the workers steal rows across the whole set. A GEMM too small to be
/// worth a share runs inline at the point it is added.
pub(crate) struct GemmBatch<'a> {
    pool: &'a WorkerPool,
    jobs: Vec<Job>,
}

impl<'a> GemmBatch<'a> {
    pub(crate) fn new(pool: &'a WorkerPool) -> GemmBatch<'a> {
        GemmBatch {
            pool,
            jobs: Vec::with_capacity(2 * pool.workers()),
        }
    }

    /// Add one GEMM, split into row chunks so the workers stay balanced.
    /// Returns whether it was queued (false: it ran inline).
    pub(crate) fn gemm(
        &mut self,
        x: &[f32],
        nt: usize,
        w: &[f32],
        out_n: usize,
        in_n: usize,
        out: &mut [f32],
    ) -> bool {
        if nt >= 16 && out_n >= 32 && self.pool.workers() > 1 {
            let x_ptr = x.as_ptr() as usize;
            let w_ptr = w.as_ptr() as usize;
            let out_ptr = out.as_mut_ptr() as usize;
            // One chunk per worker per matrix: the batch itself supplies
            // the balance across matrices, and small gemm calls pay packing
            // per call. Never fewer than 8 rows.
            let span = out_n
                .div_ceil(self.pool.workers())
                .max(8)
                .min(out_n);
            let mut o = 0usize;
            while o < out_n {
                let hi = (o + span).min(out_n);
                self.jobs.push(Job::Gemm {
                    x: x_ptr,
                    nt,
                    w: w_ptr,
                    out_n,
                    in_n,
                    out: out_ptr,
                    lo: o,
                    cn: hi - o,
                });
                o = hi;
            }
            return true;
        }
        unsafe { gemm_call(out.as_mut_ptr(), out_n, 0, out_n, x, nt, w, in_n) };
        false
    }

    /// Dispatch everything queued so far and wait for it.
    pub(crate) fn finish(&mut self) {
        if !self.jobs.is_empty() {
            self.pool.run_jobs(self.jobs.drain(..));
        }
    }
}

pub(crate) unsafe fn gemm_call(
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

pub(crate) unsafe fn matmat_range(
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

pub(crate) unsafe fn matmat_range_scalar(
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
pub(crate) unsafe fn matmat_row_tail(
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
pub(crate) unsafe fn matmat_range_avx2(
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
                xt,
                nt,
                &w[(o + r) * in_n..(o + r + 1) * in_n],
                out_n,
                out_ptr,
                o + r,
                t,
            );
        }
        o += 4;
    }
    while o < o_hi {
        matmat_row_tail(xt, nt, &w[o * in_n..(o + 1) * in_n], out_n, out_ptr, o, 0);
        o += 1;
    }
}
