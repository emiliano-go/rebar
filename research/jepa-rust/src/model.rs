//! Tiny byte encoder + JEPA predictor + AR head, with hand-written backprop.
//!
//! Shapes are explicit and every activation is cached for the backward pass.
//! Conventions: rows are (batch*length) positions, `d` is the model width,
//! `f` the MLP width.

use crate::rng::Rng;

pub const VOCAB: usize = 256;

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub d: usize,
    pub f: usize,
    pub blocks: usize,
    pub len_text: usize,
    pub len_target: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            d: 48,
            f: 96,
            blocks: 2,
            len_text: 96,
            len_target: 64,
        }
    }
}

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

pub fn rmsnorm_forward(x: &[f32], g: &[f32], n: usize, d: usize) -> Vec<f32> {
    let mut y = vec![0.0; n * d];
    for r in 0..n {
        let xr = &x[r * d..(r + 1) * d];
        let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6;
        let rms = ms.sqrt();
        for j in 0..d {
            y[r * d + j] = xr[j] / rms * g[j];
        }
    }
    y
}

pub fn rmsnorm_backward(
    x: &[f32],
    g: &[f32],
    dy: &[f32],
    n: usize,
    d: usize,
    dg: &mut [f32],
) -> Vec<f32> {
    let mut dx = vec![0.0; n * d];
    for r in 0..n {
        let xr = &x[r * d..(r + 1) * d];
        let ms = xr.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6;
        let rms = ms.sqrt();
        let mut gd = 0.0;
        for j in 0..d {
            gd += g[j] * dy[r * d + j] * xr[j];
        }
        for j in 0..d {
            dx[r * d + j] =
                g[j] * dy[r * d + j] / rms - gd * xr[j] / (d as f32 * rms * rms * rms);
            dg[j] += dy[r * d + j] * xr[j] / rms;
        }
    }
    dx
}

/// y[m,n] = x[m,k] @ w[k,n] + b[n]
pub fn linear_forward(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut y = vec![0.0; m * n];
    for i in 0..m {
        let xrow = &x[i * k..(i + 1) * k];
        let yrow = &mut y[i * n..(i + 1) * n];
        yrow.copy_from_slice(&b[..n]);
        for p in 0..k {
            let xv = xrow[p];
            if xv == 0.0 {
                continue;
            }
            let wrow = &w[p * n..(p + 1) * n];
            for j in 0..n {
                yrow[j] += xv * wrow[j];
            }
        }
    }
    y
}

/// Accumulates dx, dw, db for y = x @ w + b.
pub fn linear_backward(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    m: usize,
    k: usize,
    n: usize,
    dx: &mut [f32],
    dw: &mut [f32],
    db: &mut [f32],
) {
    for i in 0..m {
        let xrow = &x[i * k..(i + 1) * k];
        let dyrow = &dy[i * n..(i + 1) * n];
        for j in 0..n {
            db[j] += dyrow[j];
        }
        for p in 0..k {
            let xv = xrow[p];
            if xv != 0.0 {
                for j in 0..n {
                    dw[p * n + j] += xv * dyrow[j];
                }
            }
            let mut acc = 0.0;
            for j in 0..n {
                acc += dyrow[j] * w[p * n + j];
            }
            dx[i * k + p] += acc;
        }
    }
}

fn conv_forward(r: &[f32], cw: &[f32], cb: &[f32], b: usize, l: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0.0; b * l * d];
    for bi in 0..b {
        for li in 0..l {
            for j in 0..d {
                let mut acc = cb[j];
                for k in 0..3usize {
                    let p = li as isize - (2 - k) as isize;
                    if p >= 0 {
                        acc += cw[k * d + j] * r[(bi * l + p as usize) * d + j];
                    }
                }
                out[(bi * l + li) * d + j] = acc;
            }
        }
    }
    out
}

fn conv_backward(
    dc: &[f32],
    r: &[f32],
    cw: &[f32],
    b: usize,
    l: usize,
    d: usize,
    dr: &mut [f32],
    dcw: &mut [f32],
    dcb: &mut [f32],
) {
    for bi in 0..b {
        for li in 0..l {
            for j in 0..d {
                let g = dc[(bi * l + li) * d + j];
                if g == 0.0 {
                    continue;
                }
                dcb[j] += g;
                for k in 0..3usize {
                    let p = li as isize - (2 - k) as isize;
                    if p >= 0 {
                        let p = p as usize;
                        dcw[k * d + j] += g * r[(bi * l + p) * d + j];
                        dr[(bi * l + p) * d + j] += g * cw[k * d + j];
                    }
                }
            }
        }
    }
}

/// Pool the hidden row at the last valid position of each sequence.
pub fn pool_last(h: &[f32], b: usize, l: usize, d: usize, lens: &[usize]) -> Vec<f32> {
    let mut z = vec![0.0; b * d];
    for bi in 0..b {
        let pos = lens[bi].saturating_sub(1);
        z[bi * d..(bi + 1) * d].copy_from_slice(&h[(bi * l + pos) * d..(bi * l + pos + 1) * d]);
    }
    z
}

pub fn pool_last_backward(dz: &[f32], b: usize, l: usize, d: usize, lens: &[usize]) -> Vec<f32> {
    let mut dh = vec![0.0; b * l * d];
    for bi in 0..b {
        let pos = lens[bi].saturating_sub(1);
        for j in 0..d {
            dh[(bi * l + pos) * d + j] += dz[bi * d + j];
        }
    }
    dh
}

// ---------------------------------------------------------------------------
// encoder
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct Block {
    pub g1: Vec<f32>,
    pub cw: Vec<f32>,
    pub cb: Vec<f32>,
    pub g2: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

#[derive(Clone)]
pub struct Encoder {
    pub cfg: Config,
    pub emb: Vec<f32>,
    pub pos: Vec<f32>,
    pub blocks: Vec<Block>,
    pub gn: Vec<f32>,
}

pub struct BlockCache {
    pub h_in: Vec<f32>,
    pub r1: Vec<f32>,
    pub c: Vec<f32>,
    pub h_mid: Vec<f32>,
    pub r2: Vec<f32>,
    pub y1: Vec<f32>,
    pub a: Vec<f32>,
}

pub struct EncCache {
    pub b: usize,
    pub l: usize,
    pub ids: Vec<u16>,
    pub x0: Vec<f32>,
    pub blocks: Vec<BlockCache>,
    pub h_last: Vec<f32>,
}

#[derive(Clone)]
pub struct BlockGrads {
    pub g1: Vec<f32>,
    pub cw: Vec<f32>,
    pub cb: Vec<f32>,
    pub g2: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

#[derive(Clone)]
pub struct EncoderGrads {
    pub emb: Vec<f32>,
    pub pos: Vec<f32>,
    pub blocks: Vec<BlockGrads>,
    pub gn: Vec<f32>,
}

impl Encoder {
    pub fn new(cfg: Config, rng: &mut Rng) -> Self {
        let d = cfg.d;
        let f = cfg.f;
        let mut blocks = Vec::new();
        for _ in 0..cfg.blocks {
            blocks.push(Block {
                g1: vec![1.0; d],
                cw: (0..3 * d).map(|_| rng.normal() * 0.05).collect(),
                cb: vec![0.0; d],
                g2: vec![1.0; d],
                w1: (0..d * f).map(|_| rng.normal() / (d as f32).sqrt()).collect(),
                b1: vec![0.0; f],
                w2: (0..f * d).map(|_| rng.normal() / (f as f32).sqrt()).collect(),
                b2: vec![0.0; d],
            });
        }
        Encoder {
            cfg,
            emb: (0..VOCAB * d).map(|_| rng.normal() * 0.05).collect(),
            pos: (0..cfg.len_text * d).map(|_| rng.normal() * 0.01).collect(),
            blocks,
            gn: vec![1.0; d],
        }
    }

    pub fn num_params(&self) -> usize {
        self.emb.len()
            + self.pos.len()
            + self.gn.len()
            + self
                .blocks
                .iter()
                .map(|b| b.g1.len() + b.cw.len() + b.cb.len() + b.g2.len() + b.w1.len() + b.b1.len() + b.w2.len() + b.b2.len())
                .sum::<usize>()
    }

    pub fn param_slices(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = Vec::new();
        v.push(&mut self.emb);
        v.push(&mut self.pos);
        for b in self.blocks.iter_mut() {
            v.push(&mut b.g1);
            v.push(&mut b.cw);
            v.push(&mut b.cb);
            v.push(&mut b.g2);
            v.push(&mut b.w1);
            v.push(&mut b.b1);
            v.push(&mut b.w2);
            v.push(&mut b.b2);
        }
        v.push(&mut self.gn);
        v
    }

    pub fn forward(&self, ids: &[u16], b: usize, l: usize) -> (Vec<f32>, EncCache) {
        let d = self.cfg.d;
        let f = self.cfg.f;
        let n = b * l;
        let mut x0 = vec![0.0; n * d];
        for i in 0..n {
            let id = ids[i] as usize;
            let p = i % l;
            for j in 0..d {
                x0[i * d + j] = self.emb[id * d + j] + self.pos[p * d + j];
            }
        }
        let mut h = x0.clone();
        let mut caches = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            let h_in = h.clone();
            let r1 = rmsnorm_forward(&h, &blk.g1, n, d);
            let c = conv_forward(&r1, &blk.cw, &blk.cb, b, l, d);
            for i in 0..n * d {
                h[i] += c[i];
            }
            let h_mid = h.clone();
            let r2 = rmsnorm_forward(&h, &blk.g2, n, d);
            let y1 = linear_forward(&r2, &blk.w1, &blk.b1, n, d, f);
            let a: Vec<f32> = y1.iter().map(|v| v.max(0.0)).collect();
            let mout = linear_forward(&a, &blk.w2, &blk.b2, n, f, d);
            for i in 0..n * d {
                h[i] += mout[i];
            }
            caches.push(BlockCache { h_in, r1, c, h_mid, r2, y1, a });
        }
        let h_last = h.clone();
        let rn = rmsnorm_forward(&h, &self.gn, n, d);
        (
            rn,
            EncCache {
                b,
                l,
                ids: ids.to_vec(),
                x0,
                blocks: caches,
                h_last,
            },
        )
    }

    /// d_out is the gradient w.r.t. the final normalized hidden.
    pub fn backward(&self, cache: &EncCache, d_out: &[f32], g: &mut EncoderGrads) {
        let d = self.cfg.d;
        let f = self.cfg.f;
        let n = cache.b * cache.l;
        let mut dh = rmsnorm_backward(&cache.h_last, &self.gn, d_out, n, d, &mut g.gn);

        for bi in (0..self.blocks.len()).rev() {
            let blk = &self.blocks[bi];
            let bc = &cache.blocks[bi];
            let bg = &mut g.blocks[bi];

            // h_out = h_mid + mlp; residual carries dh straight to h_mid.
            let dm = dh.clone();
            let mut da = vec![0.0; n * f];
            linear_backward(&bc.a, &blk.w2, &dm, n, f, d, &mut da, &mut bg.w2, &mut bg.b2);
            let mut dy1 = vec![0.0; n * f];
            for i in 0..n * f {
                if bc.y1[i] > 0.0 {
                    dy1[i] = da[i];
                }
            }
            let mut dr2 = vec![0.0; n * d];
            linear_backward(&bc.r2, &blk.w1, &dy1, n, d, f, &mut dr2, &mut bg.w1, &mut bg.b1);
            let dx2 = rmsnorm_backward(&bc.h_mid, &blk.g2, &dr2, n, d, &mut bg.g2);
            for i in 0..n * d {
                dh[i] += dx2[i];
            }

            // h_mid = h_in + conv
            let dc = dh.clone();
            let mut dr1 = vec![0.0; n * d];
            conv_backward(&dc, &bc.r1, &blk.cw, cache.b, cache.l, d, &mut dr1, &mut bg.cw, &mut bg.cb);
            let dx1 = rmsnorm_backward(&bc.h_in, &blk.g1, &dr1, n, d, &mut bg.g1);
            for i in 0..n * d {
                dh[i] += dx1[i];
            }
        }

        // embeddings + positions
        for i in 0..n {
            let id = cache.ids[i] as usize;
            let p = i % cache.l;
            for j in 0..d {
                g.emb[id * d + j] += dh[i * d + j];
                g.pos[p * d + j] += dh[i * d + j];
            }
        }
        let _ = &cache.x0;
    }
}

impl EncoderGrads {
    pub fn zero_like(e: &Encoder) -> Self {
        EncoderGrads {
            emb: vec![0.0; e.emb.len()],
            pos: vec![0.0; e.pos.len()],
            blocks: e
                .blocks
                .iter()
                .map(|b| BlockGrads {
                    g1: vec![0.0; b.g1.len()],
                    cw: vec![0.0; b.cw.len()],
                    cb: vec![0.0; b.cb.len()],
                    g2: vec![0.0; b.g2.len()],
                    w1: vec![0.0; b.w1.len()],
                    b1: vec![0.0; b.b1.len()],
                    w2: vec![0.0; b.w2.len()],
                    b2: vec![0.0; b.b2.len()],
                })
                .collect(),
            gn: vec![0.0; e.gn.len()],
        }
    }

    pub fn param_slices(&mut self) -> Vec<&mut [f32]> {
        let mut v: Vec<&mut [f32]> = Vec::new();
        v.push(&mut self.emb);
        v.push(&mut self.pos);
        for b in self.blocks.iter_mut() {
            v.push(&mut b.g1);
            v.push(&mut b.cw);
            v.push(&mut b.cb);
            v.push(&mut b.g2);
            v.push(&mut b.w1);
            v.push(&mut b.b1);
            v.push(&mut b.w2);
            v.push(&mut b.b2);
        }
        v.push(&mut self.gn);
        v
    }
}

// ---------------------------------------------------------------------------
// predictor (JEPA)
// ---------------------------------------------------------------------------

pub struct Predictor {
    pub d: usize,
    pub f: usize,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

pub struct PredCache {
    pub h: Vec<f32>,
    pub a: Vec<f32>,
}

pub struct PredictorGrads {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

impl Predictor {
    pub fn new(d: usize, f: usize, rng: &mut Rng) -> Self {
        Predictor {
            d,
            f,
            w1: (0..d * f).map(|_| rng.normal() / (d as f32).sqrt()).collect(),
            b1: vec![0.0; f],
            w2: (0..f * d).map(|_| rng.normal() / (f as f32).sqrt()).collect(),
            b2: vec![0.0; d],
        }
    }

    pub fn num_params(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }

    pub fn param_slices(&mut self) -> Vec<&mut [f32]> {
        vec![&mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2]
    }

    pub fn forward(&self, h: &[f32], b: usize) -> (Vec<f32>, PredCache) {
        let y = linear_forward(h, &self.w1, &self.b1, b, self.d, self.f);
        let a: Vec<f32> = y.iter().map(|v| v.max(0.0)).collect();
        let out = linear_forward(&a, &self.w2, &self.b2, b, self.f, self.d);
        (out, PredCache { h: h.to_vec(), a })
    }

    pub fn backward(&self, cache: &PredCache, dy: &[f32], b: usize, g: &mut PredictorGrads) -> Vec<f32> {
        let mut da = vec![0.0; b * self.f];
        linear_backward(&cache.a, &self.w2, dy, b, self.f, self.d, &mut da, &mut g.w2, &mut g.b2);
        let mut dy1 = vec![0.0; b * self.f];
        for i in 0..b * self.f {
            if cache.a[i] > 0.0 {
                dy1[i] = da[i];
            }
        }
        let mut dh = vec![0.0; b * self.d];
        linear_backward(&cache.h, &self.w1, &dy1, b, self.d, self.f, &mut dh, &mut g.w1, &mut g.b1);
        dh
    }
}

impl PredictorGrads {
    pub fn zero_like(p: &Predictor) -> Self {
        PredictorGrads {
            w1: vec![0.0; p.w1.len()],
            b1: vec![0.0; p.b1.len()],
            w2: vec![0.0; p.w2.len()],
            b2: vec![0.0; p.b2.len()],
        }
    }

    pub fn param_slices(&mut self) -> Vec<&mut [f32]> {
        vec![&mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2]
    }
}

// ---------------------------------------------------------------------------
// AR byte head
// ---------------------------------------------------------------------------

pub struct ArHead {
    pub d: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

pub struct ArHeadGrads {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl ArHead {
    pub fn new(d: usize, rng: &mut Rng) -> Self {
        ArHead {
            d,
            w: (0..d * VOCAB).map(|_| rng.normal() / (d as f32).sqrt()).collect(),
            b: vec![0.0; VOCAB],
        }
    }

    pub fn num_params(&self) -> usize {
        self.w.len() + self.b.len()
    }

    pub fn param_slices(&mut self) -> Vec<&mut [f32]> {
        vec![&mut self.w, &mut self.b]
    }

    pub fn forward(&self, h: &[f32], m: usize) -> Vec<f32> {
        linear_forward(h, &self.w, &self.b, m, self.d, VOCAB)
    }

    pub fn backward(&self, h: &[f32], dlogits: &[f32], m: usize, g: &mut ArHeadGrads) -> Vec<f32> {
        let mut dh = vec![0.0; m * self.d];
        linear_backward(h, &self.w, dlogits, m, self.d, VOCAB, &mut dh, &mut g.w, &mut g.b);
        dh
    }
}

impl ArHeadGrads {
    pub fn zero_like(h: &ArHead) -> Self {
        ArHeadGrads {
            w: vec![0.0; h.w.len()],
            b: vec![0.0; h.b.len()],
        }
    }

    pub fn param_slices(&mut self) -> Vec<&mut [f32]> {
        vec![&mut self.w, &mut self.b]
    }
}

// ---------------------------------------------------------------------------
// losses
// ---------------------------------------------------------------------------

/// Mean cross-entropy over rows. Returns (sum nats, count, dlogits scaled by 1/count).
pub fn ce_loss(logits: &[f32], targets: &[u16], m: usize) -> (f32, usize, Vec<f32>) {
    let mut dlogits = vec![0.0; m * VOCAB];
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for i in 0..m {
        let row = &logits[i * VOCAB..(i + 1) * VOCAB];
        let maxv = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; VOCAB];
        let mut z = 0.0f32;
        for j in 0..VOCAB {
            let e = (row[j] - maxv).exp();
            exps[j] = e;
            z += e;
        }
        let t = targets[i] as usize;
        sum += (z.ln() + maxv) - row[t];
        count += 1;
        for j in 0..VOCAB {
            dlogits[i * VOCAB + j] = exps[j] / z;
        }
        dlogits[i * VOCAB + t] -= 1.0;
    }
    if count > 0 {
        let inv = 1.0 / count as f32;
        for v in dlogits.iter_mut() {
            *v *= inv;
        }
        sum /= count as f32;
    }
    (sum, count, dlogits)
}

pub fn mse_mean(pred: &[f32], target: &[f32]) -> (f32, Vec<f32>) {
    let n = pred.len().max(1);
    let mut loss = 0.0;
    for i in 0..pred.len() {
        let e = pred[i] - target[i];
        loss += e * e;
    }
    let inv = 1.0 / n as f32;
    let dpred = pred
        .iter()
        .zip(target)
        .map(|(p, t)| 2.0 * (p - t) * inv)
        .collect();
    (loss * inv, dpred)
}

// ---------------------------------------------------------------------------
// SIGReg (Epps-Pulley, sketched)
// ---------------------------------------------------------------------------

pub struct SigReg {
    pub k: usize,
    pub d: usize,
    pub dirs: Vec<f32>, // [k, d]
    pub t: Vec<f32>,   // [q]
    pub w: Vec<f32>,   // [q]
}

impl SigReg {
    pub fn new(k: usize, d: usize, q: usize, rng: &mut Rng) -> Self {
        let mut dirs = vec![0.0; k * d];
        for i in 0..k {
            let mut norm = 0.0;
            for j in 0..d {
                let v = rng.normal();
                dirs[i * d + j] = v;
                norm += v * v;
            }
            let inv = 1.0 / norm.sqrt().max(1e-8);
            for j in 0..d {
                dirs[i * d + j] *= inv;
            }
        }
        let t0 = 0.2f32;
        let t1 = 3.5f32;
        let dt = (t1 - t0) / (q as f32 - 1.0);
        let t: Vec<f32> = (0..q).map(|i| t0 + dt * i as f32).collect();
        let mut w: Vec<f32> = t.iter().map(|&ti| (-0.5 * ti * ti).exp() * dt).collect();
        w[0] *= 0.5;
        w[q - 1] *= 0.5;
        SigReg { k, d, dirs, t, w }
    }

    pub fn num_params(&self) -> usize {
        0
    }

    /// z: [n, d]. Returns (loss, dz).
    pub fn loss_grad(&self, z: &[f32], n: usize) -> (f32, Vec<f32>) {
        let d = self.d;
        let q = self.t.len();
        let mut dz = vec![0.0; n * d];
        let mut total = 0.0f32;
        for ki in 0..self.k {
            let u = &self.dirs[ki * d..(ki + 1) * d];
            let mut s = vec![0.0; n];
            let mut mean = 0.0;
            for i in 0..n {
                let mut acc = 0.0;
                for j in 0..d {
                    acc += z[i * d + j] * u[j];
                }
                s[i] = acc;
                mean += acc;
            }
            mean /= n as f32;
            let mut var = 0.0;
            for i in 0..n {
                let e = s[i] - mean;
                var += e * e;
            }
            var /= n as f32;
            let std = (var + 1e-8).sqrt();
            for i in 0..n {
                s[i] = (s[i] - mean) / std;
            }
            // Epps-Pulley statistic and its derivative wrt standardized projections.
            let mut gre = vec![0.0; q];
            let mut gim = vec![0.0; q];
            for qi in 0..q {
                let ti = self.t[qi];
                let mut re = 0.0;
                let mut im = 0.0;
                for i in 0..n {
                    let x = ti * s[i];
                    re += x.cos();
                    im += x.sin();
                }
                gre[qi] = re / n as f32;
                gim[qi] = im / n as f32;
                let phi0 = (-0.5 * ti * ti).exp();
                total += self.w[qi] * ((gre[qi] - phi0).powi(2) + gim[qi].powi(2));
            }
            // dL/ds_i for the standardized projection s_i.
            let mut gproj = vec![0.0; n];
            for qi in 0..q {
                let ti = self.t[qi];
                let phi0 = (-0.5 * ti * ti).exp();
                let w2 = 2.0 * self.w[qi] * ti / n as f32;
                let dre = gre[qi] - phi0;
                let dim = gim[qi];
                for i in 0..n {
                    let x = ti * s[i];
                    gproj[i] += w2 * (-dre * x.sin() + dim * x.cos());
                }
            }
            // Exact backprop through s_i = (u.z_i - mean)/std:
            // ds_i/dz_j = u/std * (delta_ij - 1/n - s_i*s_j/n).
            let mut gsum = 0.0f32;
            let mut gs = 0.0f32;
            for i in 0..n {
                gsum += gproj[i];
                gs += gproj[i] * s[i];
            }
            for i in 0..n {
                for j in 0..d {
                    dz[i * d + j] += u[j] / std
                        * (gproj[i] - gsum / n as f32 - gs * s[i] / n as f32);
                }
            }
        }
        (total, dz)
    }

    /// Forward statistic only (for collapse monitoring).
    pub fn value(&self, z: &[f32], n: usize) -> f32 {
        let (v, _) = self.loss_grad(z, n);
        v
    }
}

#[cfg(test)]
mod unit_grad_tests {
    use super::*;

    fn fd_check<F: Fn(&[f32]) -> f32>(
        x: &mut [f32],
        analytic: &[f32],
        f: F,
        eps: f32,
        tol: f32,
        name: &str,
    ) {
        for j in 0..x.len() {
            let orig = x[j];
            x[j] = orig + eps;
            let lp = f(x);
            x[j] = orig - eps;
            let lm = f(x);
            x[j] = orig;
            let num = (lp - lm) / (2.0 * eps);
            let ana = analytic[j];
            let rel = (num - ana).abs() / num.abs().max(ana.abs()).max(1e-2);
            assert!(rel < tol, "{} idx {} num {} ana {} rel {}", name, j, num, ana, rel);
        }
    }

    #[test]
    fn rmsnorm_gradient() {
        let n = 3;
        let d = 5;
        let mut x: Vec<f32> = (0..n * d).map(|i| ((i as f32) * 0.31).sin() + 0.5).collect();
        let g: Vec<f32> = (0..d).map(|i| 0.7 + i as f32 * 0.1).collect();
        let w: Vec<f32> = (0..n * d).map(|i| ((i as f32) * 0.13).cos()).collect();
        let y = rmsnorm_forward(&x, &g, n, d);
        let mut dg = vec![0.0; d];
        let dx = rmsnorm_backward(&x, &g, &w, n, d, &mut dg);
        let x0 = x.clone();
        fd_check(&mut x, &dx, |xx| {
            let yy = rmsnorm_forward(xx, &g, n, d);
            yy.iter().zip(w.iter()).map(|(a, b)| a * b).sum()
        }, 1e-2, 5e-2, "rmsnorm-x");
        let mut g2 = g.clone();
        fd_check(&mut g2, &dg, |gg| {
            let yy = rmsnorm_forward(&x0, gg, n, d);
            yy.iter().zip(w.iter()).map(|(a, b)| a * b).sum()
        }, 1e-2, 5e-2, "rmsnorm-g");
    }

    #[test]
    fn conv_gradient() {
        let b = 2;
        let l = 4;
        let d = 3;
        let mut r: Vec<f32> = (0..b * l * d).map(|i| ((i as f32) * 0.27).sin()).collect();
        let mut cw: Vec<f32> = (0..3 * d).map(|i| 0.3 + i as f32 * 0.05).collect();
        let mut cb: Vec<f32> = vec![0.1, -0.2, 0.05];
        let w: Vec<f32> = (0..b * l * d).map(|i| ((i as f32) * 0.11).cos()).collect();
        let c = conv_forward(&r, &cw, &cb, b, l, d);
        let mut dr = vec![0.0; r.len()];
        let mut dcw = vec![0.0; cw.len()];
        let mut dcb = vec![0.0; cb.len()];
        conv_backward(&w, &r, &cw, b, l, d, &mut dr, &mut dcw, &mut dcb);
        let r0 = r.clone();
        let cw0 = cw.clone();
        let cb0 = cb.clone();
        fd_check(&mut r, &dr, |rr| {
            let cc = conv_forward(rr, &cw0, &cb0, b, l, d);
            cc.iter().zip(w.iter()).map(|(a, b)| a * b).sum()
        }, 1e-3, 2e-2, "conv-r");
        fd_check(&mut cw, &dcw, |ww| {
            let cc = conv_forward(&r0, ww, &cb0, b, l, d);
            cc.iter().zip(w.iter()).map(|(a, b)| a * b).sum()
        }, 1e-3, 2e-2, "conv-w");
        fd_check(&mut cb, &dcb, |bb| {
            let cc = conv_forward(&r0, &cw0, bb, b, l, d);
            cc.iter().zip(w.iter()).map(|(a, b)| a * b).sum()
        }, 1e-3, 2e-2, "conv-b");
    }

    #[test]
    fn linear_gradient() {
        let m = 3;
        let k = 4;
        let n = 5;
        let mut x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.23).sin()).collect();
        let mut w: Vec<f32> = (0..k * n).map(|i| ((i as f32) * 0.19).cos()).collect();
        let mut b: Vec<f32> = vec![0.1; n];
        let wout: Vec<f32> = (0..m * n).map(|i| ((i as f32) * 0.07).sin()).collect();
        let y = linear_forward(&x, &w, &b, m, k, n);
        let dy: Vec<f32> = wout.clone();
        let mut dx = vec![0.0; x.len()];
        let mut dw = vec![0.0; w.len()];
        let mut db = vec![0.0; b.len()];
        linear_backward(&x, &w, &dy, m, k, n, &mut dx, &mut dw, &mut db);
        let x0 = x.clone();
        let w0 = w.clone();
        let b0 = b.clone();
        fd_check(&mut x, &dx, |xx| {
            let yy = linear_forward(xx, &w0, &b0, m, k, n);
            yy.iter().zip(wout.iter()).map(|(a, b)| a * b).sum()
        }, 1e-3, 2e-2, "linear-x");
        fd_check(&mut w, &dw, |ww| {
            let yy = linear_forward(&x0, ww, &b0, m, k, n);
            yy.iter().zip(wout.iter()).map(|(a, b)| a * b).sum()
        }, 1e-3, 2e-2, "linear-w");
        fd_check(&mut b, &db, |bb| {
            let yy = linear_forward(&x0, &w0, bb, m, k, n);
            yy.iter().zip(wout.iter()).map(|(a, b)| a * b).sum()
        }, 1e-3, 2e-2, "linear-b");
        let _ = y;
    }
}
