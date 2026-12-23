//! Vision heads over frozen encoder features.
//!
//! The encoder is never trained here: the caller hands in cached SigLIP2 /
//! DINOv2 / CLIP embeddings and this module owns the small heads that sit on
//! top - a linear or MLP probe, an image-text similarity / retrieval kernel,
//! a multi-concept bank, and a cross-attention head that attends over image
//! patch tokens and OCR tokens to answer visual questions.
//!
//! Everything is plain f32 arithmetic with deterministic seeds, so a fit on
//! the same input gives the same weights on every host. The C ABI at the
//! bottom is what the Python organ calls through ctypes; the pure functions
//! above it are covered by unit tests.

use std::f32::consts::PI;

// ---------------------------------------------------------------------------
// small numeric helpers
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(2862933555777941757).wrapping_add(3037000493))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }
    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
    /// Box-Muller standard normal.
    fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
    fn shuffle(&mut self, n: usize) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            idx.swap(i, j);
        }
        idx
    }
}

fn softmax_inplace(v: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &x in v.iter() {
        if x > max {
            max = x;
        }
    }
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
    for x in v.iter_mut() {
        *x *= inv;
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn l2_normalize_rows(m: &mut [f32], rows: usize, dim: usize) {
    for r in 0..rows {
        let row = &mut m[r * dim..(r + 1) * dim];
        let n = dot(row, row).sqrt();
        if n > 1e-8 {
            for x in row.iter_mut() {
                *x /= n;
            }
        }
    }
}

/// In-place Cholesky (lower) of a symmetric positive definite `n x n` matrix.
fn cholesky(a: &mut [f64], n: usize) -> bool {
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= a[i * n + k] * a[j * n + k];
            }
            if i == j {
                if sum <= 0.0 {
                    return false;
                }
                a[i * n + j] = sum.sqrt();
            } else {
                a[i * n + j] = sum / a[j * n + j];
            }
        }
        for j in (i + 1)..n {
            a[i * n + j] = 0.0;
        }
    }
    true
}

fn cholesky_solve(l: &[f64], n: usize, b: &[f64], out: &mut [f64]) {
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * n + k] * y[k];
        }
        y[i] = sum / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = y[i];
        for k in (i + 1)..n {
            sum -= l[k * n + i] * out[k];
        }
        out[i] = sum / l[i * n + i];
    }
}

// ---------------------------------------------------------------------------
// linear / MLP probe
// ---------------------------------------------------------------------------

pub const HEAD_LINEAR: u32 = 0;
pub const HEAD_MLP: u32 = 1;

/// A small classifier on frozen features.
///
/// Linear is fitted in closed form as ridge regression on one-hot targets
/// (deterministic, no learning rate). MLP is `dim -> hidden -> classes` with
/// ReLU and Adam on softmax cross-entropy.
pub struct ClassifierHead {
    pub kind: u32,
    pub dim: usize,
    pub classes: usize,
    pub hidden: usize,
    pub l2: f32,
    pub epochs: usize,
    pub lr: f32,
    pub seed: u64,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl ClassifierHead {
    pub fn new(
        kind: u32,
        dim: usize,
        classes: usize,
        hidden: usize,
        l2: f32,
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Self {
        let hidden = if kind == HEAD_MLP { hidden.max(1) } else { 0 };
        ClassifierHead {
            kind,
            dim,
            classes,
            hidden,
            l2,
            epochs,
            lr,
            seed,
            w1: Vec::new(),
            b1: Vec::new(),
            w2: Vec::new(),
            b2: Vec::new(),
        }
    }

    pub fn param_len(&self) -> usize {
        if self.kind == HEAD_MLP {
            self.dim * self.hidden + self.hidden + self.hidden * self.classes + self.classes
        } else {
            self.classes * self.dim + self.classes
        }
    }

    pub fn fit(&mut self, x: &[f32], y: &[u32], n: usize) {
        if n == 0 || x.len() < n * self.dim {
            return;
        }
        if self.kind == HEAD_MLP {
            self.fit_mlp(x, y, n);
        } else {
            self.fit_ridge(x, y, n);
        }
    }

    /// Ridge regression on the augmented design `[x, 1]`.
    fn fit_ridge(&mut self, x: &[f32], y: &[u32], n: usize) {
        let d = self.dim;
        let c = self.classes;
        let a_dim = d + 1;
        let mut ata = vec![0.0f64; a_dim * a_dim];
        let mut aty = vec![0.0f64; a_dim * c];
        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            for r in 0..d {
                let xr = row[r] as f64;
                if xr == 0.0 {
                    continue;
                }
                let base = r * a_dim;
                for s in 0..d {
                    ata[base + s] += xr * row[s] as f64;
                }
                ata[base + d] += xr;
            }
        }
        // Symmetrize the upper part from the lower one and finish the bias row.
        for r in 0..d {
            ata[d * a_dim + r] = ata[r * a_dim + d];
        }
        ata[d * a_dim + d] = n as f64;
        for i in 0..n {
            let row = &x[i * d..(i + 1) * d];
            let cls = y[i] as usize;
            if cls >= c {
                continue;
            }
            for r in 0..d {
                aty[r * c + cls] += row[r] as f64;
            }
            aty[d * c + cls] += 1.0;
        }
        let lam = self.l2.max(0.0) as f64;
        for r in 0..d {
            ata[r * a_dim + r] += lam;
        }
        ata[d * a_dim + d] += 1e-6;
        if !cholesky(&mut ata, a_dim) {
            // Degenerate features: fall back to a zero head, which predicts
            // the class prior instead of producing NaNs.
            self.w1 = vec![0.0; c * d];
            self.b1 = vec![0.0; c];
            return;
        }
        let mut w = vec![0.0f64; a_dim];
        self.w1 = vec![0.0; c * d];
        self.b1 = vec![0.0; c];
        for cls in 0..c {
            let b: Vec<f64> = (0..a_dim).map(|r| aty[r * c + cls]).collect();
            cholesky_solve(&ata, a_dim, &b, &mut w);
            for r in 0..d {
                self.w1[cls * d + r] = w[r] as f32;
            }
            self.b1[cls] = w[d] as f32;
        }
    }

    fn fit_mlp(&mut self, x: &[f32], y: &[u32], n: usize) {
        let d = self.dim;
        let h = self.hidden;
        let c = self.classes;
        let mut rng = Rng::new(self.seed);
        let s1 = (2.0 / d as f32).sqrt();
        let s2 = (2.0 / h as f32).sqrt();
        self.w1 = (0..h * d).map(|_| rng.normal() * s1).collect();
        self.b1 = vec![0.0; h];
        self.w2 = (0..c * h).map(|_| rng.normal() * s2).collect();
        self.b2 = vec![0.0; c];

        let mut m1 = vec![0.0f32; self.w1.len()];
        let mut v1 = vec![0.0f32; self.w1.len()];
        let mut mb1 = vec![0.0f32; h];
        let mut vb1 = vec![0.0f32; h];
        let mut m2 = vec![0.0f32; self.w2.len()];
        let mut v2 = vec![0.0f32; self.w2.len()];
        let mut mb2 = vec![0.0f32; c];
        let mut vb2 = vec![0.0f32; c];

        let batch = 64.min(n);
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let mut step = 0u64;
        let mut hid = vec![0.0f32; batch * h];
        let mut probs = vec![0.0f32; batch * c];
        let mut grad_w1 = vec![0.0f32; h * d];
        let mut grad_b1 = vec![0.0f32; h];
        let mut grad_w2 = vec![0.0f32; c * h];
        let mut grad_b2 = vec![0.0f32; c];

        for _epoch in 0..self.epochs {
            let order = rng.shuffle(n);
            let mut start = 0;
            while start < n {
                let end = (start + batch).min(n);
                let bs = end - start;
                grad_w1.iter_mut().for_each(|g| *g = 0.0);
                grad_b1.iter_mut().for_each(|g| *g = 0.0);
                grad_w2.iter_mut().for_each(|g| *g = 0.0);
                grad_b2.iter_mut().for_each(|g| *g = 0.0);
                for j in 0..bs {
                    let i = order[start + j];
                    let xr = &x[i * d..(i + 1) * d];
                    let hr = &mut hid[j * h..(j + 1) * h];
                    for k in 0..h {
                        let mut acc = self.b1[k];
                        let wrow = &self.w1[k * d..(k + 1) * d];
                        for t in 0..d {
                            acc += wrow[t] * xr[t];
                        }
                        hr[k] = acc.max(0.0);
                    }
                    let pr = &mut probs[j * c..(j + 1) * c];
                    for cls in 0..c {
                        let mut acc = self.b2[cls];
                        let wrow = &self.w2[cls * h..(cls + 1) * h];
                        for k in 0..h {
                            acc += wrow[k] * hr[k];
                        }
                        pr[cls] = acc;
                    }
                    softmax_inplace(pr);
                    let label = y[i] as usize;
                    let mut dlogits = vec![0.0f32; c];
                    for cls in 0..c {
                        dlogits[cls] = pr[cls] - if cls == label { 1.0 } else { 0.0 };
                    }
                    let mut dh = vec![0.0f32; h];
                    for cls in 0..c {
                        let g = dlogits[cls];
                        if g == 0.0 {
                            continue;
                        }
                        grad_b2[cls] += g;
                        let wrow = &self.w2[cls * h..(cls + 1) * h];
                        for k in 0..h {
                            grad_w2[cls * h + k] += g * hr[k];
                            dh[k] += g * wrow[k];
                        }
                    }
                    for k in 0..h {
                        if hr[k] <= 0.0 {
                            continue;
                        }
                        let g = dh[k];
                        grad_b1[k] += g;
                        for t in 0..d {
                            grad_w1[k * d + t] += g * xr[t];
                        }
                    }
                }
                let inv = 1.0 / bs as f32;
                step += 1;
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);
                let lr = self.lr;
                let decay = 1.0 - lr * self.l2;
                let adam = |p: &mut f32, g: f32, m: &mut f32, v: &mut f32| {
                    let g = g * inv;
                    *m = beta1 * *m + (1.0 - beta1) * g;
                    *v = beta2 * *v + (1.0 - beta2) * g * g;
                    let mh = *m / bc1;
                    let vh = *v / bc2;
                    *p = *p * decay - lr * mh / (vh.sqrt() + eps);
                };
                for i in 0..self.w1.len() {
                    adam(&mut self.w1[i], grad_w1[i], &mut m1[i], &mut v1[i]);
                }
                for i in 0..h {
                    adam(&mut self.b1[i], grad_b1[i], &mut mb1[i], &mut vb1[i]);
                }
                for i in 0..self.w2.len() {
                    adam(&mut self.w2[i], grad_w2[i], &mut m2[i], &mut v2[i]);
                }
                for i in 0..c {
                    adam(&mut self.b2[i], grad_b2[i], &mut mb2[i], &mut vb2[i]);
                }
                start = end;
            }
        }
    }

    pub fn predict(&self, x: &[f32], n: usize, out: &mut [f32]) {
        let d = self.dim;
        let c = self.classes;
        if self.kind == HEAD_MLP {
            let h = self.hidden;
            let mut hid = vec![0.0f32; h];
            for i in 0..n {
                let xr = &x[i * d..(i + 1) * d];
                for k in 0..h {
                    let mut acc = self.b1[k];
                    let wrow = &self.w1[k * d..(k + 1) * d];
                    for t in 0..d {
                        acc += wrow[t] * xr[t];
                    }
                    hid[k] = acc.max(0.0);
                }
                let pr = &mut out[i * c..(i + 1) * c];
                for cls in 0..c {
                    let mut acc = self.b2[cls];
                    let wrow = &self.w2[cls * h..(cls + 1) * h];
                    for k in 0..h {
                        acc += wrow[k] * hid[k];
                    }
                    pr[cls] = acc;
                }
                softmax_inplace(pr);
            }
        } else {
            for i in 0..n {
                let xr = &x[i * d..(i + 1) * d];
                let pr = &mut out[i * c..(i + 1) * c];
                for cls in 0..c {
                    let wrow = &self.w1[cls * d..(cls + 1) * d];
                    pr[cls] = self.b1[cls] + dot(wrow, xr);
                }
                softmax_inplace(pr);
            }
        }
    }

    pub fn export(&self, out: &mut [f32]) -> usize {
        let mut parts: Vec<&[f32]> = Vec::new();
        if self.kind == HEAD_MLP {
            parts.extend([&self.w1[..], &self.b1[..], &self.w2[..], &self.b2[..]]);
        } else {
            parts.extend([&self.w1[..], &self.b1[..]]);
        }
        let mut pos = 0;
        for p in parts {
            if pos + p.len() > out.len() {
                return pos;
            }
            out[pos..pos + p.len()].copy_from_slice(p);
            pos += p.len();
        }
        pos
    }

    pub fn import(&mut self, src: &[f32]) -> bool {
        if src.len() < self.param_len() {
            return false;
        }
        let mut pos = 0;
        let take = |n: usize, pos: &mut usize| -> Vec<f32> {
            let v = src[*pos..*pos + n].to_vec();
            *pos += n;
            v
        };
        if self.kind == HEAD_MLP {
            self.w1 = take(self.dim * self.hidden, &mut pos);
            self.b1 = take(self.hidden, &mut pos);
            self.w2 = take(self.hidden * self.classes, &mut pos);
            self.b2 = take(self.classes, &mut pos);
        } else {
            self.w1 = take(self.classes * self.dim, &mut pos);
            self.b1 = take(self.classes, &mut pos);
        }
        true
    }
}

// ---------------------------------------------------------------------------
// image-text similarity / retrieval and concept bank
// ---------------------------------------------------------------------------

/// Cosine similarity matrix `n_img x n_txt` for L2-normalized rows.
pub fn similarity_matrix(
    img: &[f32],
    n_img: usize,
    txt: &[f32],
    n_txt: usize,
    dim: usize,
    out: &mut [f32],
) {
    for i in 0..n_img {
        let row = &img[i * dim..(i + 1) * dim];
        for j in 0..n_txt {
            out[i * n_txt + j] = dot(row, &txt[j * dim..(j + 1) * dim]);
        }
    }
}

/// A bank of concept directions (class names, object nouns, attributes).
/// Scoring an image against the bank is one cosine pass.
pub struct ConceptBank {
    pub n: usize,
    pub dim: usize,
    pub concepts: Vec<f32>,
}

impl ConceptBank {
    pub fn new(mut concepts: Vec<f32>, n: usize, dim: usize) -> Self {
        l2_normalize_rows(&mut concepts, n, dim);
        ConceptBank { n, dim, concepts }
    }
    pub fn scores(&self, x: &[f32], n_x: usize, out: &mut [f32]) {
        similarity_matrix(x, n_x, &self.concepts, self.n, self.dim, out);
    }
}

// ---------------------------------------------------------------------------
// CCA image-text alignment
// ---------------------------------------------------------------------------

/// Fit the image-to-text CCA direction `Wx = Cxx^-1 Cxy`.
///
/// `Cxx` is the image covariance (regularized by `shrinkage * trace/d`)
/// and `Cxy` the cross-covariance. The text side is only centered, so a
/// pair scores as `cos((x - mx) Wx, y - my)`. Returns false for an empty or
/// degenerate input; the caller keeps the frozen alignment then.
pub fn fit_cca(
    x: &[f32],
    y: &[f32],
    n: usize,
    dx: usize,
    dy: usize,
    shrinkage: f32,
    wx: &mut [f32],
    mx: &mut [f32],
    my: &mut [f32],
) -> bool {
    if n == 0 || dx == 0 || dy == 0 || x.len() < n * dx || y.len() < n * dy
        || wx.len() < dx * dy || mx.len() < dx || my.len() < dy
    {
        return false;
    }
    for d in 0..dx {
        let mut s = 0.0f64;
        for i in 0..n {
            s += x[i * dx + d] as f64;
        }
        mx[d] = (s / n as f64) as f32;
    }
    for d in 0..dy {
        let mut s = 0.0f64;
        for i in 0..n {
            s += y[i * dy + d] as f64;
        }
        my[d] = (s / n as f64) as f32;
    }

    let mut cxx = vec![0.0f32; dx * dx];
    let mut cxy = vec![0.0f32; dx * dy];
    for i in 0..n {
        let xr = &x[i * dx..(i + 1) * dx];
        let yr = &y[i * dy..(i + 1) * dy];
        for a in 0..dx {
            let xa = xr[a] - mx[a];
            if xa == 0.0 {
                continue;
            }
            let row = &mut cxx[a * dx..(a + 1) * dx];
            for b in 0..=a {
                row[b] += xa * (xr[b] - mx[b]);
            }
            let crow = &mut cxy[a * dy..(a + 1) * dy];
            for b in 0..dy {
                crow[b] += xa * (yr[b] - my[b]);
            }
        }
    }
    let inv_n = 1.0 / n as f32;
    let mut a64 = vec![0.0f64; dx * dx];
    for r in 0..dx {
        for c in 0..=r {
            // Only the lower triangle was accumulated; the diagonal is one
            // entry, not the sum of two halves.
            let sum = if r == c {
                cxx[r * dx + c]
            } else {
                cxx[r * dx + c] + cxx[c * dx + r]
            };
            let v = (sum * inv_n) as f64;
            a64[r * dx + c] = v;
            a64[c * dx + r] = v;
        }
    }
    let trace: f64 = (0..dx).map(|i| a64[i * dx + i]).sum();
    let reg = if shrinkage > 0.0 { shrinkage as f64 } else { 1e-6 } * trace / dx as f64;
    for i in 0..dx {
        a64[i * dx + i] += reg;
    }
    if !cholesky(&mut a64, dx) {
        return false;
    }
    let mut b = vec![0.0f64; dx];
    let mut sol = vec![0.0f64; dx];
    for col in 0..dy {
        for r in 0..dx {
            b[r] = cxy[r * dy + col] as f64 * inv_n as f64;
        }
        cholesky_solve(&a64, dx, &b, &mut sol);
        for r in 0..dx {
            wx[r * dy + col] = sol[r] as f32;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// cross-attention head
// ---------------------------------------------------------------------------

/// Attends a question query over a variable-length memory of image patch
/// tokens and OCR tokens, then classifies the pooled context.
///
/// `q = Wq q_in + bq`; `k_t = Wk x_t + bk`, `v_t = Wv x_t + bv`;
/// `a = softmax(q k_t / sqrt(d))`; `pre = sum a_t v_t`;
/// `c = Wo pre + bo`; `logits = Wc [q; c] + bc`.
pub struct CrossAttentionHead {
    pub dq: usize,
    pub dk: usize,
    pub d: usize,
    pub classes: usize,
    pub l2: f32,
    pub epochs: usize,
    pub lr: f32,
    pub seed: u64,
    pub wq: Vec<f32>,
    pub bq: Vec<f32>,
    pub wk: Vec<f32>,
    pub bk: Vec<f32>,
    pub wv: Vec<f32>,
    pub bv: Vec<f32>,
    pub wo: Vec<f32>,
    pub bo: Vec<f32>,
    pub wc: Vec<f32>,
    pub bc: Vec<f32>,
}

struct XaCache {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    a: Vec<f32>,
    pre: Vec<f32>,
    z: Vec<f32>,
    probs: Vec<f32>,
}

impl CrossAttentionHead {
    pub fn new(
        dq: usize,
        dk: usize,
        d: usize,
        classes: usize,
        l2: f32,
        epochs: usize,
        lr: f32,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        let sd = (1.0 / d as f32).sqrt();
        let mk = |rng: &mut Rng, n: usize, s: f32| -> Vec<f32> {
            (0..n).map(|_| rng.normal() * s).collect()
        };
        let wq = mk(&mut rng, d * dq, sd);
        let bq = vec![0.0; d];
        let wk = mk(&mut rng, d * dk, sd);
        let bk = vec![0.0; d];
        let wv = mk(&mut rng, d * dk, sd);
        let bv = vec![0.0; d];
        let wo = {
            let mut v = vec![0.0f32; d * d];
            for i in 0..d {
                v[i * d + i] = 1.0;
            }
            v
        };
        let bo = vec![0.0; d];
        let wc = mk(&mut rng, classes * 2 * d, (1.0 / (2 * d) as f32).sqrt());
        let bc = vec![0.0; classes];
        CrossAttentionHead {
            dq, dk, d, classes, l2, epochs, lr, seed,
            wq, bq, wk, bk, wv, bv, wo, bo, wc, bc,
        }
    }

    pub fn param_len(&self) -> usize {
        self.d * self.dq + self.d
            + self.d * self.dk + self.d
            + self.d * self.dk + self.d
            + self.d * self.d + self.d
            + self.classes * 2 * self.d + self.classes
    }

    fn forward(&self, q_in: &[f32], tokens: &[f32], t: usize) -> XaCache {
        let d = self.d;
        let dk = self.dk;
        let mut q = vec![0.0f32; d];
        for r in 0..d {
            let wrow = &self.wq[r * self.dq..(r + 1) * self.dq];
            q[r] = self.bq[r] + dot(wrow, q_in);
        }
        let mut k = vec![0.0f32; t * d];
        let mut v = vec![0.0f32; t * d];
        for ti in 0..t {
            let x = &tokens[ti * dk..(ti + 1) * dk];
            for r in 0..d {
                let wkrow = &self.wk[r * dk..(r + 1) * dk];
                let wvrow = &self.wv[r * dk..(r + 1) * dk];
                k[ti * d + r] = self.bk[r] + dot(wkrow, x);
                v[ti * d + r] = self.bv[r] + dot(wvrow, x);
            }
        }
        let scale = 1.0 / (d as f32).sqrt();
        let mut a = vec![0.0f32; t.max(1)];
        for ti in 0..t {
            a[ti] = dot(&q, &k[ti * d..(ti + 1) * d]) * scale;
        }
        softmax_inplace(&mut a[..t.max(1)]);
        let mut pre = vec![0.0f32; d];
        for ti in 0..t {
            let w = a[ti];
            for j in 0..d {
                pre[j] += w * v[ti * d + j];
            }
        }
        let mut c = vec![0.0f32; d];
        for r in 0..d {
            let wrow = &self.wo[r * d..(r + 1) * d];
            c[r] = self.bo[r] + dot(wrow, &pre);
        }
        let mut z = vec![0.0f32; 2 * d];
        z[..d].copy_from_slice(&q);
        z[d..].copy_from_slice(&c);
        let mut probs = vec![0.0f32; self.classes];
        for cls in 0..self.classes {
            let wrow = &self.wc[cls * 2 * d..(cls + 1) * 2 * d];
            probs[cls] = self.bc[cls] + dot(wrow, &z);
        }
        softmax_inplace(&mut probs);
        XaCache { q, k, v, a, pre, z, probs }
    }

    pub fn fit(
        &mut self,
        q_in: &[f32],
        tokens: &[f32],
        counts: &[u32],
        labels: &[u32],
        n: usize,
        max_tokens: usize,
    ) {
        let d = self.d;
        let dq = self.dq;
        let dk = self.dk;
        let c = self.classes;
        let mut rng = Rng::new(self.seed ^ 0x9e3779b97f4a7c15);
        // Adam state per parameter tensor.
        let mut m_wq = vec![0.0f32; self.wq.len()];
        let mut v_wq = vec![0.0f32; self.wq.len()];
        let mut m_bq = vec![0.0f32; d];
        let mut v_bq = vec![0.0f32; d];
        let mut m_wk = vec![0.0f32; self.wk.len()];
        let mut v_wk = vec![0.0f32; self.wk.len()];
        let mut m_bk = vec![0.0f32; d];
        let mut v_bk = vec![0.0f32; d];
        let mut m_wv = vec![0.0f32; self.wv.len()];
        let mut v_wv = vec![0.0f32; self.wv.len()];
        let mut m_bv = vec![0.0f32; d];
        let mut v_bv = vec![0.0f32; d];
        let mut m_wo = vec![0.0f32; self.wo.len()];
        let mut v_wo = vec![0.0f32; self.wo.len()];
        let mut m_bo = vec![0.0f32; d];
        let mut v_bo = vec![0.0f32; d];
        let mut m_wc = vec![0.0f32; self.wc.len()];
        let mut v_wc = vec![0.0f32; self.wc.len()];
        let mut m_bc = vec![0.0f32; c];
        let mut v_bc = vec![0.0f32; c];

        let batch = 16.min(n).max(1);
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;
        let mut step = 0u64;
        let scale = 1.0 / (d as f32).sqrt();

        for _epoch in 0..self.epochs {
            let order = rng.shuffle(n);
            let mut start = 0;
            while start < n {
                let end = (start + batch).min(n);
                let bs = end - start;
                let mut gwq = vec![0.0f32; self.wq.len()];
                let mut gbq = vec![0.0f32; d];
                let mut gwk = vec![0.0f32; self.wk.len()];
                let mut gbk = vec![0.0f32; d];
                let mut gwv = vec![0.0f32; self.wv.len()];
                let mut gbv = vec![0.0f32; d];
                let mut gwo = vec![0.0f32; self.wo.len()];
                let mut gbo = vec![0.0f32; d];
                let mut gwc = vec![0.0f32; self.wc.len()];
                let mut gbc = vec![0.0f32; c];

                for j in 0..bs {
                    let i = order[start + j];
                    let t = counts[i] as usize;
                    if t == 0 || t > max_tokens {
                        continue;
                    }
                    let q_i = &q_in[i * dq..(i + 1) * dq];
                    let tok = &tokens[i * max_tokens * dk..(i * max_tokens + t) * dk];
                    let cache = self.forward(q_i, tok, t);

                    // backward
                    let mut dlogits = vec![0.0f32; c];
                    let label = labels[i] as usize;
                    for cls in 0..c {
                        dlogits[cls] = cache.probs[cls]
                            - if cls == label { 1.0 } else { 0.0 };
                    }
                    let mut dz = vec![0.0f32; 2 * d];
                    for cls in 0..c {
                        let g = dlogits[cls];
                        if g == 0.0 {
                            continue;
                        }
                        gbc[cls] += g;
                        let wrow = &self.wc[cls * 2 * d..(cls + 1) * 2 * d];
                        for k in 0..2 * d {
                            gwc[cls * 2 * d + k] += g * cache.z[k];
                            dz[k] += g * wrow[k];
                        }
                    }
                    let mut gq = dz[..d].to_vec();
                    let dc = dz[d..].to_vec();
                    // c = Wo pre + bo
                    let mut dpre = vec![0.0f32; d];
                    for r in 0..d {
                        let g = dc[r];
                        if g == 0.0 {
                            continue;
                        }
                        gbo[r] += g;
                        let wrow = &self.wo[r * d..(r + 1) * d];
                        for k in 0..d {
                            gwo[r * d + k] += g * cache.pre[k];
                            dpre[k] += g * wrow[k];
                        }
                    }
                    // pre = sum a_t v_t
                    let mut da = vec![0.0f32; t];
                    let mut dv = vec![0.0f32; t * d];
                    for ti in 0..t {
                        let a = cache.a[ti];
                        let vr = &cache.v[ti * d..(ti + 1) * d];
                        da[ti] = dot(&dpre, vr);
                        for k in 0..d {
                            dv[ti * d + k] += a * dpre[k];
                        }
                    }
                    let mut asum = 0.0f32;
                    for ti in 0..t {
                        asum += cache.a[ti] * da[ti];
                    }
                    let mut ds = vec![0.0f32; t];
                    for ti in 0..t {
                        ds[ti] = cache.a[ti] * (da[ti] - asum);
                    }
                    // s_t = q . k_t / sqrt(d)
                    let mut gk = vec![0.0f32; t * d];
                    for ti in 0..t {
                        let g = ds[ti] * scale;
                        for k in 0..d {
                            gq[k] += g * cache.k[ti * d + k];
                            gk[ti * d + k] += g * cache.q[k];
                        }
                    }
                    // q = Wq q_in + bq
                    for r in 0..d {
                        let g = gq[r];
                        if g == 0.0 {
                            continue;
                        }
                        gbq[r] += g;
                        for k in 0..dq {
                            gwq[r * dq + k] += g * q_i[k];
                        }
                    }
                    // k_t / v_t = W x_t + b
                    for ti in 0..t {
                        let x = &tok[ti * dk..(ti + 1) * dk];
                        for r in 0..d {
                            let gk_r = gk[ti * d + r];
                            if gk_r != 0.0 {
                                gbk[r] += gk_r;
                                for k in 0..dk {
                                    gwk[r * dk + k] += gk_r * x[k];
                                }
                            }
                            let gv = dv[ti * d + r];
                            if gv != 0.0 {
                                gbv[r] += gv;
                                for k in 0..dk {
                                    gwv[r * dk + k] += gv * x[k];
                                }
                            }
                        }
                    }
                }

                step += 1;
                let inv = 1.0 / bs as f32;
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);
                let lr = self.lr;
                let decay = 1.0 - lr * self.l2;
                let adam = |p: &mut f32, g: f32, m: &mut f32, v: &mut f32| {
                    let g = g * inv;
                    *m = beta1 * *m + (1.0 - beta1) * g;
                    *v = beta2 * *v + (1.0 - beta2) * g * g;
                    let mh = *m / bc1;
                    let vh = *v / bc2;
                    *p = *p * decay - lr * mh / (vh.sqrt() + eps);
                };
                for i in 0..self.wq.len() {
                    adam(&mut self.wq[i], gwq[i], &mut m_wq[i], &mut v_wq[i]);
                }
                for i in 0..d {
                    adam(&mut self.bq[i], gbq[i], &mut m_bq[i], &mut v_bq[i]);
                }
                for i in 0..self.wk.len() {
                    adam(&mut self.wk[i], gwk[i], &mut m_wk[i], &mut v_wk[i]);
                }
                for i in 0..d {
                    adam(&mut self.bk[i], gbk[i], &mut m_bk[i], &mut v_bk[i]);
                }
                for i in 0..self.wv.len() {
                    adam(&mut self.wv[i], gwv[i], &mut m_wv[i], &mut v_wv[i]);
                }
                for i in 0..d {
                    adam(&mut self.bv[i], gbv[i], &mut m_bv[i], &mut v_bv[i]);
                }
                for i in 0..self.wo.len() {
                    adam(&mut self.wo[i], gwo[i], &mut m_wo[i], &mut v_wo[i]);
                }
                for i in 0..d {
                    adam(&mut self.bo[i], gbo[i], &mut m_bo[i], &mut v_bo[i]);
                }
                for i in 0..self.wc.len() {
                    adam(&mut self.wc[i], gwc[i], &mut m_wc[i], &mut v_wc[i]);
                }
                for i in 0..c {
                    adam(&mut self.bc[i], gbc[i], &mut m_bc[i], &mut v_bc[i]);
                }
                start = end;
            }
        }
    }

    pub fn predict(
        &self,
        q_in: &[f32],
        tokens: &[f32],
        counts: &[u32],
        n: usize,
        max_tokens: usize,
        out: &mut [f32],
    ) {
        for i in 0..n {
            let t = counts[i] as usize;
            if t == 0 || t > max_tokens {
                for c in 0..self.classes {
                    out[i * self.classes + c] = 1.0 / self.classes as f32;
                }
                continue;
            }
            let q_i = &q_in[i * self.dq..(i + 1) * self.dq];
            let tok = &tokens[i * max_tokens * self.dk..(i * max_tokens + t) * self.dk];
            let cache = self.forward(q_i, tok, t);
            out[i * self.classes..(i + 1) * self.classes]
                .copy_from_slice(&cache.probs);
        }
    }

    pub fn export(&self, out: &mut [f32]) -> usize {
        let parts: [&[f32]; 10] = [
            &self.wq, &self.bq, &self.wk, &self.bk, &self.wv, &self.bv,
            &self.wo, &self.bo, &self.wc, &self.bc,
        ];
        let mut pos = 0;
        for p in parts {
            if pos + p.len() > out.len() {
                return pos;
            }
            out[pos..pos + p.len()].copy_from_slice(p);
            pos += p.len();
        }
        pos
    }

    pub fn import(&mut self, src: &[f32]) -> bool {
        if src.len() < self.param_len() {
            return false;
        }
        let mut pos = 0;
        for dst in [
            &mut self.wq, &mut self.bq, &mut self.wk, &mut self.bk,
            &mut self.wv, &mut self.bv, &mut self.wo, &mut self.bo,
            &mut self.wc, &mut self.bc,
        ] {
            let n = dst.len();
            dst.copy_from_slice(&src[pos..pos + n]);
            pos += n;
        }
        true
    }
}

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------

use std::os::raw::c_void;

unsafe fn as_slice<'a, T>(ptr: *const T, len: usize) -> &'a [T] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }
    }
}

unsafe fn as_mut_slice<'a, T>(ptr: *mut T, len: usize) -> &'a mut [T] {
    if ptr.is_null() || len == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(ptr, len) }
    }
}

#[no_mangle]
pub extern "C" fn rb_vision_classifier_new(
    kind: u32,
    dim: usize,
    classes: usize,
    hidden: usize,
    l2: f32,
    epochs: usize,
    lr: f32,
    seed: u64,
) -> *mut ClassifierHead {
    if dim == 0 || classes == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(ClassifierHead::new(
        kind, dim, classes, hidden, l2, epochs, lr, seed,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_classifier_fit(
    head: *mut ClassifierHead,
    x: *const f32,
    y: *const u32,
    n: usize,
) -> i32 {
    if head.is_null() || x.is_null() || y.is_null() {
        return -1;
    }
    let h = unsafe { &mut *head };
    if n == 0 {
        return -1;
    }
    let xs = unsafe { as_slice(x, n * h.dim) };
    let ys = unsafe { as_slice(y, n) };
    h.fit(xs, ys, n);
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_classifier_predict(
    head: *const ClassifierHead,
    x: *const f32,
    n: usize,
    out: *mut f32,
) -> i32 {
    if head.is_null() || x.is_null() || out.is_null() {
        return -1;
    }
    let h = unsafe { &*head };
    let xs = unsafe { as_slice(x, n * h.dim) };
    let os = unsafe { as_mut_slice(out, n * h.classes) };
    h.predict(xs, n, os);
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_classifier_export(
    head: *const ClassifierHead,
    out: *mut f32,
    cap: usize,
) -> usize {
    if head.is_null() || out.is_null() {
        return 0;
    }
    let h = unsafe { &*head };
    h.export(unsafe { as_mut_slice(out, cap) })
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_classifier_import(
    head: *mut ClassifierHead,
    src: *const f32,
    len: usize,
) -> i32 {
    if head.is_null() || src.is_null() {
        return -1;
    }
    let h = unsafe { &mut *head };
    let s = unsafe { as_slice(src, len) };
    if h.import(s) { 0 } else { -1 }
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_classifier_free(head: *mut ClassifierHead) {
    if !head.is_null() {
        drop(unsafe { Box::from_raw(head) });
    }
}

#[no_mangle]
pub extern "C" fn rb_vision_xattn_new(
    dq: usize,
    dk: usize,
    d: usize,
    classes: usize,
    l2: f32,
    epochs: usize,
    lr: f32,
    seed: u64,
) -> *mut CrossAttentionHead {
    if dq == 0 || dk == 0 || d == 0 || classes == 0 {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(CrossAttentionHead::new(
        dq, dk, d, classes, l2, epochs, lr, seed,
    )))
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_xattn_fit(
    head: *mut CrossAttentionHead,
    q: *const f32,
    tokens: *const f32,
    counts: *const u32,
    labels: *const u32,
    n: usize,
    max_tokens: usize,
) -> i32 {
    if head.is_null() || q.is_null() || tokens.is_null() || counts.is_null() || labels.is_null() {
        return -1;
    }
    if n == 0 || max_tokens == 0 {
        return -1;
    }
    let h = unsafe { &mut *head };
    h.fit(
        unsafe { as_slice(q, n * h.dq) },
        unsafe { as_slice(tokens, n * max_tokens * h.dk) },
        unsafe { as_slice(counts, n) },
        unsafe { as_slice(labels, n) },
        n,
        max_tokens,
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_xattn_predict(
    head: *const CrossAttentionHead,
    q: *const f32,
    tokens: *const f32,
    counts: *const u32,
    n: usize,
    max_tokens: usize,
    out: *mut f32,
) -> i32 {
    if head.is_null() || q.is_null() || tokens.is_null() || counts.is_null() || out.is_null() {
        return -1;
    }
    let h = unsafe { &*head };
    h.predict(
        unsafe { as_slice(q, n * h.dq) },
        unsafe { as_slice(tokens, n * max_tokens * h.dk) },
        unsafe { as_slice(counts, n) },
        n,
        max_tokens,
        unsafe { as_mut_slice(out, n * h.classes) },
    );
    0
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_xattn_export(
    head: *const CrossAttentionHead,
    out: *mut f32,
    cap: usize,
) -> usize {
    if head.is_null() || out.is_null() {
        return 0;
    }
    unsafe { &*head }.export(unsafe { as_mut_slice(out, cap) })
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_xattn_import(
    head: *mut CrossAttentionHead,
    src: *const f32,
    len: usize,
) -> i32 {
    if head.is_null() || src.is_null() {
        return -1;
    }
    let h = unsafe { &mut *head };
    if h.import(unsafe { as_slice(src, len) }) { 0 } else { -1 }
}

#[no_mangle]
pub unsafe extern "C" fn rb_vision_xattn_free(head: *mut CrossAttentionHead) {
    if !head.is_null() {
        drop(unsafe { Box::from_raw(head) });
    }
}

/// Cosine similarity matrix between two normalized banks.
#[no_mangle]
pub unsafe extern "C" fn rb_vision_similarity(
    img: *const f32,
    n_img: usize,
    txt: *const f32,
    n_txt: usize,
    dim: usize,
    out: *mut f32,
) -> i32 {
    if img.is_null() || txt.is_null() || out.is_null() || dim == 0 {
        return -1;
    }
    similarity_matrix(
        unsafe { as_slice(img, n_img * dim) },
        n_img,
        unsafe { as_slice(txt, n_txt * dim) },
        n_txt,
        dim,
        unsafe { as_mut_slice(out, n_img * n_txt) },
    );
    0
}

/// Multi-concept bank scoring: `out[i*n + j] = cos(x_i, concept_j)`.
#[no_mangle]
pub unsafe extern "C" fn rb_vision_concept_scores(
    x: *const f32,
    n_x: usize,
    concepts: *const f32,
    n_concepts: usize,
    dim: usize,
    out: *mut f32,
) -> i32 {
    if x.is_null() || concepts.is_null() || out.is_null() || dim == 0 {
        return -1;
    }
    let bank = ConceptBank::new(
        unsafe { as_slice(concepts, n_concepts * dim) }.to_vec(),
        n_concepts,
        dim,
    );
    bank.scores(
        unsafe { as_slice(x, n_x * dim) },
        n_x,
        unsafe { as_mut_slice(out, n_x * n_concepts) },
    );
    0
}

/// Fit an image-to-text CCA projection. Outputs are `wx[dx*dy]`, `mx[dx]`,
/// `my[dy]`; the caller scores `cos((x-mx) Wx, y-my)`.
#[no_mangle]
pub unsafe extern "C" fn rb_vision_cca_fit(
    x: *const f32,
    y: *const f32,
    n: usize,
    dx: usize,
    dy: usize,
    shrinkage: f32,
    wx: *mut f32,
    mx: *mut f32,
    my: *mut f32,
) -> i32 {
    if x.is_null() || y.is_null() || wx.is_null() || mx.is_null() || my.is_null() {
        return -1;
    }
    let ok = fit_cca(
        unsafe { as_slice(x, n * dx) },
        unsafe { as_slice(y, n * dy) },
        n, dx, dy, shrinkage,
        unsafe { as_mut_slice(wx, dx * dy) },
        unsafe { as_mut_slice(mx, dx) },
        unsafe { as_mut_slice(my, dy) },
    );
    if ok { 0 } else { -2 }
}

/// Opaque-handle size probe so a caller can allocate the export buffer.
#[no_mangle]
pub unsafe extern "C" fn rb_vision_param_len(head: *const c_void, kind: u32) -> usize {
    if head.is_null() {
        return 0;
    }
    if kind == 0 {
        unsafe { &*(head as *const ClassifierHead) }.param_len()
    } else {
        unsafe { &*(head as *const CrossAttentionHead) }.param_len()
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn blobs(n_per: usize, classes: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<u32>) {
        let mut rng = Rng::new(seed);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for c in 0..classes {
            for _ in 0..n_per {
                for d in 0..dim {
                    let center = if d == c % dim { 2.0 } else { 0.0 };
                    x.push(center + rng.normal() * 0.3);
                }
                y.push(c as u32);
            }
        }
        (x, y)
    }

    #[test]
    fn ridge_probe_separates_blobs() {
        let (x, y) = blobs(20, 4, 16, 7);
        let mut head = ClassifierHead::new(HEAD_LINEAR, 16, 4, 0, 1e-3, 0, 0.0, 1);
        head.fit(&x, &y, y.len());
        let mut probs = vec![0.0; y.len() * 4];
        head.predict(&x, y.len(), &mut probs);
        let correct = (0..y.len())
            .filter(|&i| {
                let row = &probs[i * 4..(i + 1) * 4];
                let arg = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0;
                arg == y[i] as usize
            })
            .count();
        assert!(correct >= y.len() * 95 / 100, "ridge acc {correct}/{}", y.len());
    }

    #[test]
    fn mlp_probe_learns_nonlinear() {
        // XOR in 2-D: no linear probe can separate it.
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (a, b) in [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)] {
            for _ in 0..50 {
                x.extend([a, b]);
                y.push(((a as i32) ^ (b as i32)) as u32);
            }
        }
        let mut head = ClassifierHead::new(HEAD_MLP, 2, 2, 8, 0.0, 200, 0.05, 3);
        head.fit(&x, &y, y.len());
        let mut probs = vec![0.0; y.len() * 2];
        head.predict(&x, y.len(), &mut probs);
        let correct = (0..y.len())
            .filter(|&i| (probs[i * 2 + 1] > 0.5) as u32 == y[i])
            .count();
        assert!(correct >= y.len() * 9 / 10, "mlp acc {correct}/{}", y.len());
    }

    #[test]
    fn concept_bank_ranks_matching_direction() {
        let concepts = vec![
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ];
        let bank = ConceptBank::new(concepts, 3, 3);
        let x = [0.9, 0.1, 0.0];
        let mut out = [0.0; 3];
        bank.scores(&x, 1, &mut out);
        assert_eq!(out.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0, 0);
    }

    #[test]
    fn similarity_matrix_matches_manual_dot() {
        let img = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let txt = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.7071, 0.7071, 0.0];
        let mut out = [0.0; 6];
        similarity_matrix(&img, 2, &txt, 3, 3, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!((out[5] - 0.7071).abs() < 1e-3);
    }

    #[test]
    fn xattn_learns_token_lookup() {
        // The answer is the index of the one high-valued memory token.
        let n = 60;
        let classes = 3;
        let dk = 1 + classes;
        let t = 5;
        let mut rng = Rng::new(11);
        let mut tokens = vec![0.0f32; n * t * dk];
        let mut labels = vec![0u32; n];
        for i in 0..n {
            let target = i % classes;
            labels[i] = target as u32;
            for ti in 0..t {
                tokens[(i * t + ti) * dk] = rng.normal() * 0.1;
            }
            let base = (i * t + (target + 1)) * dk;
            tokens[base] = 2.0;
            tokens[base + 1 + target] = 2.0;
        }
        let q = vec![0.0f32; n * 3];
        let counts = vec![t as u32; n];
        let mut head = CrossAttentionHead::new(3, dk, 8, classes, 1e-4, 60, 0.02, 5);
        head.fit(&q, &tokens, &counts, &labels, n, t);
        let mut probs = vec![0.0f32; n * classes];
        head.predict(&q, &tokens, &counts, n, t, &mut probs);
        let correct = (0..n)
            .filter(|&i| {
                let row = &probs[i * classes..(i + 1) * classes];
                let arg = row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
                arg == labels[i] as usize
            })
            .count();
        assert!(correct >= n * 8 / 10, "xattn acc {correct}/{n}");
    }

    #[test]
    fn export_import_roundtrip() {
        let mut head = ClassifierHead::new(HEAD_MLP, 4, 3, 5, 0.0, 1, 0.01, 2);
        let (x, y) = blobs(5, 3, 4, 9);
        head.fit(&x, &y, y.len());
        let mut buf = vec![0.0f32; head.param_len()];
        assert_eq!(head.export(&mut buf), head.param_len());
        let mut other = ClassifierHead::new(HEAD_MLP, 4, 3, 5, 0.0, 1, 0.01, 2);
        assert!(other.import(&buf));
        let mut p1 = vec![0.0; 15];
        let mut p2 = vec![0.0; 15];
        head.predict(&x, 5, &mut p1);
        other.predict(&x, 5, &mut p2);
        assert_eq!(p1, p2);
    }

    #[test]
    fn cca_aligns_shared_latent_pairs() {
        let n = 200;
        let (dx, dy, k) = (8, 6, 4);
        let mut rng = Rng::new(21);
        let a: Vec<f32> = (0..k * dx).map(|_| rng.normal()).collect();
        let b: Vec<f32> = (0..k * dy).map(|_| rng.normal()).collect();
        let mut x = vec![0.0f32; n * dx];
        let mut y = vec![0.0f32; n * dy];
        for i in 0..n {
            let z: Vec<f32> = (0..k).map(|_| rng.normal()).collect();
            for r in 0..dx {
                x[i * dx + r] = (0..k).map(|j| z[j] * a[j * dx + r]).sum::<f32>()
                    + rng.normal() * 0.1;
            }
            for r in 0..dy {
                y[i * dy + r] = (0..k).map(|j| z[j] * b[j * dy + r]).sum::<f32>()
                    + rng.normal() * 0.1;
            }
        }
        let mut wx = vec![0.0f32; dx * dy];
        let mut mx = vec![0.0f32; dx];
        let mut my = vec![0.0f32; dy];
        assert!(fit_cca(&x, &y, n, dx, dy, 1e-2, &mut wx, &mut mx, &mut my));
        let mut correct = 0;
        for i in 0..n {
            let zi: Vec<f32> = (0..dy)
                .map(|c| (0..dx).map(|r| (x[i * dx + r] - mx[r]) * wx[r * dy + c]).sum())
                .collect();
            let zi_n = zi.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
            let mut best = (f32::NEG_INFINITY, 0usize);
            for j in 0..n {
                let zt: Vec<f32> = (0..dy).map(|c| y[j * dy + c] - my[c]).collect();
                let zt_n = zt.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-8);
                let s: f32 = zi.iter().zip(&zt).map(|(p, q)| p * q).sum::<f32>()
                    / (zi_n * zt_n);
                if s > best.0 {
                    best = (s, j);
                }
            }
            if best.1 == i {
                correct += 1;
            }
        }
        assert!(correct >= n * 85 / 100, "cca nn acc {correct}/{n}");
    }
}
