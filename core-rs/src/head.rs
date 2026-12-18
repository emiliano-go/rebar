//! Linear-softmax routing-head training for the semantic autotrain pipeline
//! (`organ/semantic_autotrain.py` `_train_head_frozen`).
//!
//! The head is a single linear layer trained with full-batch Adam on
//! cross-entropy, optionally class-weighted, optionally with frozen class
//! rows (incremental add: old classes keep the rows the shipped artifact
//! already had, so their scores must not move).
//!
//! Two structural facts make this much cheaper than a generic autograd step:
//!
//! * the input X is constant, so backward never needs dX - only dW and db;
//! * frozen rows are reset after every step by the caller's contract, so
//!   their logits are constant across all steps. Only the frozen log-sum-exp
//!   per row is needed (the softmax denominator), computed once, and the
//!   frozen probabilities are never materialised.
//!
//! A step therefore costs one n*d*k forward and one k*n*d backward for the
//! k = C - |frozen| trainable rows, instead of torch's three n*d*C matmuls.
//!
//! Threads are a persistent pool (one barrier-synchronised pass per step)
//! rather than per-step spawns: 800 steps x 6 fits makes spawn cost rival
//! the arithmetic.

/// Upper bounds so a bad pointer/length pair cannot make the kernel walk off
/// the caller's buffers or allocate without limit.
const MAX_N: usize = 2_000_000;
const MAX_D: usize = 16_384;
const MAX_C: usize = 200_000;

/// Eight independent accumulators: enough ILP for LLVM to emit one vector
/// FMA per group without reassociating a float reduction on its own.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0f32; 8];
    let mut ac = a.chunks_exact(8);
    let mut bc = b.chunks_exact(8);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3])
        + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (x, y) in ac.remainder().iter().zip(bc.remainder()) {
        s += x * y;
    }
    s
}

#[inline]
fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    let mut yc = y.chunks_exact_mut(8);
    let mut xc = x.chunks_exact(8);
    for (yy, xx) in yc.by_ref().zip(xc.by_ref()) {
        for j in 0..8 {
            yy[j] += alpha * xx[j];
        }
    }
    for (yy, xx) in yc.into_remainder().iter_mut().zip(xc.remainder()) {
        *yy += alpha * *xx;
    }
}

/// log(sum(exp(v))) for a slice, stable and allocation-free.
#[inline]
fn logsumexp(v: &[f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &x in v {
        if x > m {
            m = x;
        }
    }
    if !m.is_finite() {
        return m;
    }
    let mut s = 0f32;
    for &x in v {
        s += (x - m).exp();
    }
    m + s.ln()
}

/// One row chunk's contribution: the k trainable logits, their softmax
/// gradient (scaled by the class weight and 1/n), and the partial dW/db.
#[allow(clippy::too_many_arguments)]
fn row_partial(
    xs: &[f32],
    d: usize,
    lo: usize,
    hi: usize,
    y: &[u32],
    lse_f: &[f32],
    has_frozen: bool,
    weights: Option<&[f32]>,
    train_rows: &[u32],
    k: usize,
    w: &[f32],
    b: &[f32],
    inv_n: f32,
    dw: &mut [f32],
    db: &mut [f32],
    logits: &mut [f32],
) {
    for i in lo..hi {
        let row = &xs[i * d..(i + 1) * d];
        let mut m = f32::NEG_INFINITY;
        for (ki, &cl) in train_rows.iter().enumerate() {
            let cl = cl as usize;
            let s = b[cl] + dot(row, &w[cl * d..(cl + 1) * d]);
            logits[ki] = s;
            if s > m {
                m = s;
            }
        }
        if has_frozen && lse_f[i] > m {
            m = lse_f[i];
        }
        let mut denom = 0f32;
        for &s in logits.iter() {
            denom += (s - m).exp();
        }
        if has_frozen {
            denom += (lse_f[i] - m).exp();
        }
        let scale = inv_n
            * match weights {
                Some(wt) => wt[y[i] as usize],
                None => 1.0,
            };
        let label = y[i];
        for ki in 0..k {
            let mut dl = (logits[ki] - m).exp() / denom;
            if train_rows[ki] == label {
                dl -= 1.0;
            }
            dl *= scale;
            db[ki] += dl;
            axpy(dl, row, &mut dw[ki * d..(ki + 1) * d]);
        }
    }
}

/// Adam on the trainable rows, in place, from the reduced gradient.
#[allow(clippy::too_many_arguments)]
fn adam_rows(
    train_rows: &[u32],
    d: usize,
    step: usize,
    lr: f32,
    wd: f32,
    dw: &[f32],
    db: &[f32],
    mw: &mut [f32],
    vw: &mut [f32],
    mb: &mut [f32],
    vb: &mut [f32],
    w: &mut [f32],
    b: &mut [f32],
) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let bc1 = 1.0 - b1.powi(step as i32 + 1);
    let bc2 = 1.0 - b2.powi(step as i32 + 1);
    for ki in 0..train_rows.len() {
        let cl = train_rows[ki] as usize;
        let wrow = &mut w[cl * d..(cl + 1) * d];
        let mrow = &mut mw[ki * d..(ki + 1) * d];
        let vrow = &mut vw[ki * d..(ki + 1) * d];
        for j in 0..d {
            let g = dw[ki * d + j] + wd * wrow[j];
            mrow[j] = b1 * mrow[j] + (1.0 - b1) * g;
            vrow[j] = b2 * vrow[j] + (1.0 - b2) * g * g;
            wrow[j] -= lr * (mrow[j] / bc1) / ((vrow[j] / bc2).sqrt() + eps);
        }
        let g = db[ki] + wd * b[cl];
        mb[ki] = b1 * mb[ki] + (1.0 - b1) * g;
        vb[ki] = b2 * vb[ki] + (1.0 - b2) * g * g;
        b[cl] -= lr * (mb[ki] / bc1) / ((vb[ki] / bc2).sqrt() + eps);
    }
}

#[allow(clippy::too_many_arguments)]
fn train(
    x: &[f32],
    n: usize,
    d: usize,
    y: &[u32],
    mu: &[f32],
    sd: &[f32],
    steps: usize,
    lr: f32,
    wd: f32,
    weights: Option<&[f32]>,
    frozen_idx: &[u32],
    frozen_w: &[f32],
    frozen_b: &[f32],
    w: &mut [f32],
    b: &mut [f32],
    threads: usize,
) -> Result<(), String> {
    let c = b.len();
    if w.len() != c * d {
        return Err("weight buffer is not C*d".into());
    }
    if lr <= 0.0 || !lr.is_finite() || wd < 0.0 || !wd.is_finite() {
        return Err("bad optimizer hyperparameters".into());
    }
    if y.iter().any(|&v| v as usize >= c) {
        return Err("label out of range".into());
    }
    if let Some(wt) = weights {
        if wt.len() != c {
            return Err("class weights are not C".into());
        }
    }
    let nf = frozen_idx.len();
    if nf > c {
        return Err("more frozen rows than classes".into());
    }
    if nf > 0 && (frozen_w.len() != nf * d || frozen_b.len() != nf) {
        return Err("frozen rows have the wrong shape".into());
    }
    let mut is_frozen = vec![false; c];
    for &f in frozen_idx {
        let f = f as usize;
        if f >= c || is_frozen[f] {
            return Err("bad frozen index".into());
        }
        is_frozen[f] = true;
    }
    let train_rows: Vec<u32> = (0..c as u32).filter(|&i| !is_frozen[i as usize]).collect();
    let k = train_rows.len();
    if k == 0 {
        return Ok(());
    }
    let has_frozen = nf > 0;
    let nthreads = threads.max(1).min(n.max(1)).min(64);
    let inv_n = 1.0f32 / n as f32;

    // Standardize once; every later pass reads this buffer.
    let mut xs = vec![0f32; n * d];
    {
        let rows_per = n.div_ceil(nthreads).max(1);
        std::thread::scope(|scope| {
            for (ci, chunk) in xs.chunks_mut(rows_per * d).enumerate() {
                let x = x;
                let mu = mu;
                let sd = sd;
                scope.spawn(move || {
                    let base = ci * rows_per;
                    for (ri, row) in chunk.chunks_mut(d).enumerate() {
                        let i = base + ri;
                        for j in 0..d {
                            row[j] = (x[i * d + j] - mu[j]) / sd[j];
                        }
                    }
                });
            }
        });
    }

    // Frozen log-sum-exp per row: constant for the whole run.
    let mut lse_f: Vec<f32> = vec![0.0; n];
    if has_frozen {
        let rows_per = n.div_ceil(nthreads).max(1);
        std::thread::scope(|scope| {
            for (ci, out) in lse_f.chunks_mut(rows_per).enumerate() {
                let xs = &xs;
                let w = &*w;
                let b = &*b;
                let frozen_idx = frozen_idx;
                scope.spawn(move || {
                    let base = ci * rows_per;
                    let mut logits = vec![0f32; nf];
                    for (ri, slot) in out.iter_mut().enumerate() {
                        let i = base + ri;
                        let row = &xs[i * d..(i + 1) * d];
                        for (fi, &f) in frozen_idx.iter().enumerate() {
                            let f = f as usize;
                            logits[fi] = b[f] + dot(row, &w[f * d..(f + 1) * d]);
                        }
                        *slot = logsumexp(&logits);
                    }
                });
            }
        });
    }

    let row_chunks: Vec<(usize, usize)> = {
        let rows_per = n.div_ceil(nthreads).max(1);
        (0..nthreads)
            .map(|t| (t * rows_per, ((t + 1) * rows_per).min(n)))
            .filter(|&(lo, hi)| lo < hi)
            .collect()
    };
    let nworkers = row_chunks.len().max(1);

    if nworkers == 1 {
        let mut mw = vec![0f32; k * d];
        let mut vw = vec![0f32; k * d];
        let mut mb = vec![0f32; k];
        let mut vb = vec![0f32; k];
        let mut dw = vec![0f32; k * d];
        let mut db = vec![0f32; k];
        let mut logits = vec![0f32; k];
        for step in 0..steps {
            dw.iter_mut().for_each(|v| *v = 0.0);
            db.iter_mut().for_each(|v| *v = 0.0);
            row_partial(&xs, d, 0, n, y, &lse_f, has_frozen, weights,
                        &train_rows, k, w, b, inv_n, &mut dw, &mut db, &mut logits);
            adam_rows(&train_rows, d, step, lr, wd, &dw, &db,
                      &mut mw, &mut vw, &mut mb, &mut vb, w, b);
        }
        return Ok(());
    }

    // Persistent pool: every worker keeps its own copy of the head (the
    // Adam update is deterministic, so all copies stay bit-identical) and
    // publishes its gradient partial for the others at a barrier.
    use std::sync::{Barrier, Mutex};
    let barrier = Barrier::new(nworkers);
    let slots: Vec<Mutex<(Vec<f32>, Vec<f32>)>> = (0..nworkers)
        .map(|_| Mutex::new((vec![0f32; k * d], vec![0f32; k])))
        .collect();
    let w0: Vec<f32> = w.to_vec();
    let b0: Vec<f32> = b.to_vec();
    let result = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(nworkers);
        for (tid, &(lo, hi)) in row_chunks.iter().enumerate() {
            let barrier = &barrier;
            let slots = &slots;
            let xs = &xs;
            let lse_f = &lse_f;
            let train_rows = &train_rows;
            let w0 = &w0;
            let b0 = &b0;
            handles.push(scope.spawn(move || {
                let mut w = w0.clone();
                let mut b = b0.clone();
                let mut mw = vec![0f32; k * d];
                let mut vw = vec![0f32; k * d];
                let mut mb = vec![0f32; k];
                let mut vb = vec![0f32; k];
                let mut logits = vec![0f32; k];
                let mut dw = vec![0f32; k * d];
                let mut db = vec![0f32; k];
                for step in 0..steps {
                    dw.iter_mut().for_each(|v| *v = 0.0);
                    db.iter_mut().for_each(|v| *v = 0.0);
                    row_partial(xs, d, lo, hi, y, lse_f, has_frozen, weights,
                                train_rows, k, &w, &b, inv_n, &mut dw, &mut db,
                                &mut logits);
                    {
                        let mut slot = slots[tid].lock().expect("head slot poisoned");
                        slot.0.copy_from_slice(&dw);
                        slot.1.copy_from_slice(&db);
                    }
                    barrier.wait();
                    // Reduce in slot order so every worker gets bit-identical sums.
                    dw.iter_mut().for_each(|v| *v = 0.0);
                    db.iter_mut().for_each(|v| *v = 0.0);
                    for slot in slots.iter() {
                        let slot = slot.lock().expect("head slot poisoned");
                        for (a, &v) in dw.iter_mut().zip(slot.0.iter()) {
                            *a += v;
                        }
                        for (a, &v) in db.iter_mut().zip(slot.1.iter()) {
                            *a += v;
                        }
                    }
                    adam_rows(train_rows, d, step, lr, wd, &dw, &db,
                              &mut mw, &mut vw, &mut mb, &mut vb, &mut w, &mut b);
                    barrier.wait();
                }
                (w, b)
            }));
        }
        handles
            .into_iter()
            .next()
            .map(|h| h.join().expect("head training worker panicked"))
            .expect("no worker")
    });
    w.copy_from_slice(&result.0);
    b.copy_from_slice(&result.1);
    Ok(())
}

/// Train a linear softmax head in place.
///
/// X is the raw feature matrix (n*d, row-major f32); mu/sd standardize it
/// exactly as the NumPy/torch callers do. `weights` is the per-class CE
/// weight vector (C entries, or null). `frozen_*` describe class rows that
/// must keep their values; `w_init`/`b_init` are the initial head and
/// `w_out`/`b_out` receive the result. `threads` 0 means one per core.
/// Returns 0 on success, negative on a rejected argument.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rb_train_head(
    x: *const f32,
    n: usize,
    d: usize,
    y: *const u32,
    mu: *const f32,
    sd: *const f32,
    steps: u32,
    lr: f32,
    wd: f32,
    weights: *const f32,
    frozen_idx: *const u32,
    n_frozen: usize,
    frozen_w: *const f32,
    frozen_b: *const f32,
    w_init: *const f32,
    b_init: *const f32,
    n_classes: usize,
    w_out: *mut f32,
    b_out: *mut f32,
    threads: u32,
) -> i32 {
    if x.is_null() || y.is_null() || mu.is_null() || sd.is_null()
        || w_init.is_null() || b_init.is_null() || w_out.is_null() || b_out.is_null()
    {
        return -1;
    }
    if n == 0 || d == 0 || n_classes == 0
        || n > MAX_N || d > MAX_D || n_classes > MAX_C
        || (n_frozen > 0 && (frozen_idx.is_null() || frozen_w.is_null() || frozen_b.is_null()))
    {
        return -2;
    }
    let x = unsafe { std::slice::from_raw_parts(x, n * d) };
    let y = unsafe { std::slice::from_raw_parts(y, n) };
    let mu = unsafe { std::slice::from_raw_parts(mu, d) };
    let sd = unsafe { std::slice::from_raw_parts(sd, d) };
    let weights = if weights.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(weights, n_classes) })
    };
    let frozen_idx = if n_frozen == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(frozen_idx, n_frozen) }
    };
    let frozen_w = if n_frozen == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(frozen_w, n_frozen * d) }
    };
    let frozen_b = if n_frozen == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(frozen_b, n_frozen) }
    };
    let w_init = unsafe { std::slice::from_raw_parts(w_init, n_classes * d) };
    let b_init = unsafe { std::slice::from_raw_parts(b_init, n_classes) };
    let w_out = unsafe { std::slice::from_raw_parts_mut(w_out, n_classes * d) };
    let b_out = unsafe { std::slice::from_raw_parts_mut(b_out, n_classes) };
    w_out.copy_from_slice(w_init);
    b_out.copy_from_slice(b_init);
    // Frozen rows are authoritative from the frozen buffers even if the
    // caller's init disagrees (the torch path overwrites them too).
    for (fi, &f) in frozen_idx.iter().enumerate() {
        let f = f as usize;
        if f >= n_classes {
            return -1;
        }
        w_out[f * d..(f + 1) * d].copy_from_slice(&frozen_w[fi * d..(fi + 1) * d]);
        b_out[f] = frozen_b[fi];
    }

    let threads = if threads == 0 {
        std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1)
    } else {
        threads as usize
    };
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        train(
            x, n, d, y, mu, sd, steps as usize, lr, wd, weights,
            frozen_idx, frozen_w, frozen_b, w_out, b_out, threads,
        )
    })) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) => -3,
        Err(_) => -4,
    }
}
