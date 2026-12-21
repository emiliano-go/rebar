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
    // matrices (the embedding, `sq`) keep both. The batched f32 kernels cannot
    // read halves, so a half matrix takes the f16 tile kernel when it is
    // enabled: like the f32 path it streams the weights once per tile instead
    // of once per token. `RB_F16_MATMAT=0` restores the old per-token matvec,
    // which keeps a prefill row numerically identical to a single-token row
    // but re-reads the whole matrix for every row.
    if let Some(h) = wh {
        let limit = f16_row_limit();
        // Past the crossover the half path's steeper per-row cost loses, but
        // only a load that kept the f32 masters can go back to them.
        if w.is_empty() || limit == 0 || nt <= limit {
        let can_tile = !cfg!(target_arch = "x86_64") || {
            #[cfg(target_arch = "x86_64")]
            {
                lanes() && std::is_x86_feature_detected!("f16c")
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                true
            }
        };
        if f16_matmat_enabled() && can_tile {
            let mut xt = vec![0f32; in_n * nt];
            for t in 0..nt {
                for k in 0..in_n {
                    xt[k * nt + t] = x[t * in_n + k];
                }
            }
            if let Some(pool) = pool {
                if nt >= 16 && out_n >= 32 && pool.workers() > 1 {
                    let xt_ptr = xt.as_ptr() as usize;
                    let wh_ptr = h.as_ptr() as usize;
                    let out_ptr = out.as_mut_ptr() as usize;
                    let nw = pool.lanes();
                    let span = out_n.div_ceil(nw);
                    pool.run_jobs((0..nw).filter_map(move |j| {
                        let o = j * span;
                        if o >= out_n {
                            return None;
                        }
                        Some(Job::MatmatF16 {
                            xt: xt_ptr,
                            nt,
                            wh: wh_ptr,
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
            unsafe {
                matmat_range_f16(&xt, nt, h, out_n, in_n, out.as_mut_ptr(), 0, out_n);
            }
            return;
        }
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
                let nw = pool.lanes();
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
                .div_ceil(self.pool.lanes())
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

/// Portable f16 tile: no vector kernel on this target, so each token goes
/// through [`matvec`]'s scalar half path over the same row range.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) unsafe fn matmat_range_f16(
    xt: &[f32],
    nt: usize,
    wh: &[u16],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    let rows = o_hi - o_lo;
    let mut xrow = vec![0f32; in_n];
    for tt in 0..nt {
        for k in 0..in_n {
            xrow[k] = xt[k * nt + tt];
        }
        matvec(
            &xrow,
            &[],
            Some(&wh[o_lo * in_n..o_hi * in_n]),
            rows,
            in_n,
            &mut std::slice::from_raw_parts_mut(out_ptr.add(tt * out_n + o_lo), rows),
        );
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
        // Only when the 16-wide tile leaves a remainder: there the 4x16 kernel
        // finishes rows through the per-row memory accumulator, which the
        // register-held sweep beats (measured 4.7x-17x at nt=4..15 and 24 on
        // 128x128..128x1024 bands). Exact 16-row multiples keep the 4x16
        // kernel, which wins there by 1.3x-1.7x.
        if nt % 16 != 0
            && block8_enabled()
            && matmat_block8(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi)
        {
            return;
        }
        matmat_range_avx2(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi);
        return;
    }
    matmat_range_scalar(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi);
}

/// Whether the row-packed block sweep is asked for: on by default,
/// `RB_MATMAT_BLOCK8=0` keeps the 4x16 kernel everywhere. Read once per
/// process; the flag cannot change under a running decoder.
pub(crate) fn block8_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    // 0 unread, 1 on, 2 off. Two threads may both read the environment and
    // store; they can only agree, so the race is harmless.
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("RB_MATMAT_BLOCK8")
                .map(|v| v != "0")
                .unwrap_or(true);
            ON.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// Whether the f16 batched-tile kernel is asked for. On by default;
/// `RB_F16_MATMAT=0` keeps the per-token matvec path. Read once per process.
pub(crate) fn f16_matmat_enabled() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static ON: AtomicU8 = AtomicU8::new(0);
    match ON.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("RB_F16_MATMAT")
                .map(|v| v != "0")
                .unwrap_or(true);
            ON.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// Row count above which a half matrix yields to its f32 master, or 0 for no
/// limit.
///
/// `REBAR_RS_F16=auto` keeps every weight in halves and the masters alive,
/// and serves half rows only up to the measured crossover: at small row
/// counts the fixed dispatch cost dominates and halves win, at large ones the
/// half path's per-row cost is steeper and f32 wins. `RB_F16_MAX_ROWS`
/// overrides the switch point; on a load that did not ask for `auto` it is
/// ignored, so an ordinary f16 load keeps one arithmetic everywhere.
pub(crate) fn f16_row_limit() -> usize {
    use std::sync::atomic::{AtomicUsize, Ordering};
    // usize::MAX is "unread"; the stored value is the limit (0 = unlimited).
    static LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);
    let cached = LIMIT.load(Ordering::Relaxed);
    if cached != usize::MAX {
        return cached;
    }
    let auto = std::env::var("REBAR_RS_F16")
        .map(|v| {
            v.split(',').any(|p| {
                matches!(p.trim().to_ascii_lowercase().as_str(), "auto" | "adaptive")
            })
        })
        .unwrap_or(false);
    let limit = if auto {
        std::env::var("RB_F16_MAX_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            // The measured switch: one full 16-row tile is a consistent win,
            // the 16-row tiling's 8-row tails and the steeper large-n slope
            // are not (research/testing/impl/f16/REPORT.md).
            .unwrap_or(16)
    } else {
        0
    };
    LIMIT.store(limit, Ordering::Relaxed);
    limit
}

/// f16 weights, f32 arithmetic, four output rows by sixteen tokens: the same
/// register blocking as [`matmat_range_avx2`], but each weight is widened
/// once per k and reused by all sixteen token lanes. The per-token matvec it
/// replaces widened the same weight once per token, so the whole matrix was
/// re-read for every row of a prefill.
///
/// Rows and tokens outside the 4x16 tile are finished through [`matvec`] on
/// a gathered activation row, so the tail shares the decode kernel's
/// arithmetic instead of a second implementation.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
pub(crate) unsafe fn matmat_range_f16(
    xt: &[f32],
    nt: usize,
    wh: &[u16],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) {
    use std::arch::x86_64::*;
    // One widened panel per four-row block, reused by every token: the half
    // conversion is paid once per weight instead of once per weight and
    // token. 4 * in_n f32 is a few KiB for the real matrices.
    let mut wbuf = vec![0f32; 4 * in_n];
    let mut o = o_lo;
    while o + 4 <= o_hi {
        for r in 0..4 {
            half_to_f32(
                &wh[(o + r) * in_n..(o + r + 1) * in_n],
                &mut wbuf[r * in_n..(r + 1) * in_n],
            );
        }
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
                let w0 = _mm256_set1_ps(*wbuf.get_unchecked(k));
                let w1 = _mm256_set1_ps(*wbuf.get_unchecked(in_n + k));
                let w2 = _mm256_set1_ps(*wbuf.get_unchecked(2 * in_n + k));
                let w3 = _mm256_set1_ps(*wbuf.get_unchecked(3 * in_n + k));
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
        // Token remainder for these four rows, through the decode kernel.
        if t < nt {
            let rows = &wh[o * in_n..(o + 4) * in_n];
            let mut xrow = vec![0f32; in_n];
            for tt in t..nt {
                for k in 0..in_n {
                    xrow[k] = *xt.get_unchecked(k * nt + tt);
                }
                matvec(
                    &xrow,
                    &[],
                    Some(rows),
                    4,
                    in_n,
                    &mut std::slice::from_raw_parts_mut(out_ptr.add(tt * out_n + o), 4),
                );
            }
        }
        o += 4;
    }
    // Fewer than four rows left: decode kernel, one gathered row per token.
    if o < o_hi {
        let rows = o_hi - o;
        let mut xrow = vec![0f32; in_n];
        for tt in 0..nt {
            for k in 0..in_n {
                xrow[k] = *xt.get_unchecked(k * nt + tt);
            }
            matvec(
                &xrow,
                &[],
                Some(&wh[o * in_n..o_hi * in_n]),
                rows,
                in_n,
                &mut std::slice::from_raw_parts_mut(out_ptr.add(tt * out_n + o), rows),
            );
        }
    }
}

/// Row-packed sweep: eight tokens share one weight broadcast, so a weight
/// tile streams once per eight rows instead of once per four output rows.
///
/// It reproduces the reference kernel's arithmetic, not merely its value.
/// The 4x16 kernel covers rows in 8-row groups with fused multiply-add and
/// finishes the last `nt % 8` rows with a plain multiply-then-add; each
/// output's chain runs k ascending either way. So the packed sweep keeps FMA
/// for the full groups and a *separate* multiply-add kernel (no FMA target
/// feature, so the compiler cannot contract it) for the remainder. That is
/// why the flag can change the schedule and not one logit bit.
///
/// Returns false below four rows: the 1..3-row path stays the reference's.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn matmat_block8(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
) -> bool {
    use std::arch::x86_64::*;
    if nt < 4 {
        return false;
    }
    let full = nt & !7;
    let mut tmp = [0f32; 8];
    let mut r0 = 0usize;
    while r0 < full {
        let mut o = o_lo;
        while o + 4 <= o_hi {
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = a0;
            let mut a2 = a0;
            let mut a3 = a0;
            for k in 0..in_n {
                let xv = _mm256_loadu_ps(xt.as_ptr().add(k * nt + r0));
                let wp = w.as_ptr().add(o * in_n + k);
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(*wp), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(*wp.add(in_n)), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_set1_ps(*wp.add(2 * in_n)), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_set1_ps(*wp.add(3 * in_n)), xv, a3);
            }
            for (r, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
                _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
                for (j, v) in tmp.iter().enumerate() {
                    *out_ptr.add((r0 + j) * out_n + o + r) = *v;
                }
            }
            o += 4;
        }
        while o < o_hi {
            let mut a0 = _mm256_setzero_ps();
            for k in 0..in_n {
                let xv = _mm256_loadu_ps(xt.as_ptr().add(k * nt + r0));
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(*w.as_ptr().add(o * in_n + k)), xv, a0);
            }
            _mm256_storeu_ps(tmp.as_mut_ptr(), a0);
            for (j, v) in tmp.iter().enumerate() {
                *out_ptr.add((r0 + j) * out_n + o) = *v;
            }
            o += 1;
        }
        r0 += 8;
    }
    // The remainder rows: the reference rounds these with multiply-then-add.
    if nt > full {
        if nt >= 8 {
            // Load the last eight rows (in bounds) and store only the
            // remainder; the overlapping lanes are recomputed, not written.
            matmat_tail8(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi, nt - 8, full);
        } else {
            matmat_tail4(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi, 0, 0);
            if nt > 4 {
                matmat_tail4(xt, nt, w, out_n, in_n, out_ptr, o_lo, o_hi, nt - 4, 4);
            }
        }
    }
    true
}

/// Eight rows of plain multiply-then-add, four output rows at a time: the
/// rounding the reference's short-token tail defines. `start` is the first
/// row loaded and `write_from` the first row stored, so an overlapping block
/// can cover a remainder that is shorter than eight rows.
///
/// Deliberately without the `fma` target feature: with it LLVM may contract
/// the multiply and add into one rounding, which is exactly the difference
/// this kernel exists to avoid.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn matmat_tail8(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
    start: usize,
    write_from: usize,
) {
    use std::arch::x86_64::*;
    let first = write_from - start;
    let mut tmp = [0f32; 8];
    let mut o = o_lo;
    while o + 4 <= o_hi {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        for k in 0..in_n {
            let xv = _mm256_loadu_ps(xt.as_ptr().add(k * nt + start));
            let wp = w.as_ptr().add(o * in_n + k);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(*wp), xv));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_set1_ps(*wp.add(in_n)), xv));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_set1_ps(*wp.add(2 * in_n)), xv));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_set1_ps(*wp.add(3 * in_n)), xv));
        }
        for (r, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            for (j, v) in tmp.iter().enumerate().skip(first) {
                *out_ptr.add((start + j) * out_n + o + r) = *v;
            }
        }
        o += 4;
    }
    while o < o_hi {
        let mut a0 = _mm256_setzero_ps();
        for k in 0..in_n {
            let xv = _mm256_loadu_ps(xt.as_ptr().add(k * nt + start));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_set1_ps(*w.as_ptr().add(o * in_n + k)), xv));
        }
        _mm256_storeu_ps(tmp.as_mut_ptr(), a0);
        for (j, v) in tmp.iter().enumerate().skip(first) {
            *out_ptr.add((start + j) * out_n + o) = *v;
        }
        o += 1;
    }
}

/// Four rows of plain multiply-then-add: the 4..7-row case, where the
/// reference never reaches its eight-wide path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn matmat_tail4(
    xt: &[f32],
    nt: usize,
    w: &[f32],
    out_n: usize,
    in_n: usize,
    out_ptr: *mut f32,
    o_lo: usize,
    o_hi: usize,
    start: usize,
    write_from: usize,
) {
    use std::arch::x86_64::*;
    let first = write_from - start;
    let mut tmp = [0f32; 4];
    let mut o = o_lo;
    while o + 4 <= o_hi {
        let mut a0 = _mm_setzero_ps();
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;
        for k in 0..in_n {
            let xv = _mm_loadu_ps(xt.as_ptr().add(k * nt + start));
            let wp = w.as_ptr().add(o * in_n + k);
            a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(*wp), xv));
            a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_set1_ps(*wp.add(in_n)), xv));
            a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_set1_ps(*wp.add(2 * in_n)), xv));
            a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_set1_ps(*wp.add(3 * in_n)), xv));
        }
        for (r, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
            _mm_storeu_ps(tmp.as_mut_ptr(), acc);
            for (j, v) in tmp.iter().enumerate().skip(first) {
                *out_ptr.add((start + j) * out_n + o + r) = *v;
            }
        }
        o += 4;
    }
    while o < o_hi {
        let mut a0 = _mm_setzero_ps();
        for k in 0..in_n {
            let xv = _mm_loadu_ps(xt.as_ptr().add(k * nt + start));
            a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_set1_ps(*w.as_ptr().add(o * in_n + k)), xv));
        }
        _mm_storeu_ps(tmp.as_mut_ptr(), a0);
        for (j, v) in tmp.iter().enumerate().skip(first) {
            *out_ptr.add((start + j) * out_n + o) = *v;
        }
        o += 1;
    }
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
