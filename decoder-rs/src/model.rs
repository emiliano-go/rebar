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
    w1: Vec<f32>,
    w2: Vec<f32>,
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
    bank: Vec<f32>,
    mems: Vec<Vec<f32>>,
    read_vec: Vec<f32>,
    tile_sums: Vec<Vec<f32>>,
    tile_n: usize,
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
    pub trace: Vec<(String, Vec<f32>)>,
    pub st: State,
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
    for j in 0..out_n {
        out[j] = dot_avx2(x, &w[j * in_n..j * in_n + in_n], in_n);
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

fn softmax_inplace(s: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &v in s.iter() {
        if v > m {
            m = v;
        }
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

fn rope(x: &mut [f32], pos: f32, inv: &[f32], hd: usize) {
    let half = hd / 2;
    let mut x1 = [0f32; 64];
    let mut x2 = [0f32; 64];
    x1[..half].copy_from_slice(&x[..half]);
    x2[..half].copy_from_slice(&x[half..hd]);
    for i in 0..half {
        let f = (pos as f64) * (inv[i] as f64);
        let (sin, cos) = (f.sin() as f32, f.cos() as f32);
        x[i] = x1[i] * cos - x2[i] * sin;
        x[half + i] = x1[i] * sin + x2[i] * cos;
    }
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
            Some(Pool {
                routers,
                w1: pw1.data.clone(),
                w2: pw2.data.clone(),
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

        let st = State {
            t: 0,
            k: vec![vec![0f32; cfg.cap * heads * hd]; layers],
            v: vec![vec![0f32; cfg.cap * heads * hd]; layers],
            n: 0,
            k0: 0,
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
            debug: std::env::var("RB_DEBUG").is_ok(),
            trace: Vec::new(),
            st,
        };
        dec.reset();
        Ok(dec)
    }

    pub fn reset(&mut self) {
        let d = self.cfg.d;
        self.st.t = 0;
        self.st.n = 0;
        self.st.k0 = 0;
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
    pub fn step(&mut self, tokens: &[u16]) -> Vec<f32> {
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
        let mut row = vec![0f32; 3 * d];
        let scale = 1.0f32 / (hd as f32).sqrt();

        for li in 0..cfg.layers {
            let blk = &self.blocks[li];
            for i in 0..n {
                rmsnorm_row(&x[i * d..i * d + d], &blk.n1, &mut xn[i * d..i * d + d], d, RMS_EPS);
            }
            if dbg && li == 0 {
                trace.push(("l0.xn".to_string(), xn[..d].to_vec()));
            }
            for i in 0..n {
                matvec(&xn[i * d..i * d + d], &blk.qkv, 3 * d, d, &mut row);
                qkv[i * 3 * d..i * 3 * d + 3 * d].copy_from_slice(&row);
            }
            for i in 0..n {
                let pos = (t0 + i) as f32;
                for hh in 0..h {
                    let base = i * 3 * d + hh * hd;
                    let qd = (i * h + hh) * hd;
                    rmsnorm_row(&qkv[base..base + hd], &blk.q_norm, &mut q[qd..qd + hd], hd, RMS_EPS);
                    rope(&mut q[qd..qd + hd], pos, &blk.rope_inv, hd);
                    rmsnorm_row(
                        &qkv[base + d..base + d + hd],
                        &blk.k_norm,
                        &mut kk[qd..qd + hd],
                        hd,
                        RMS_EPS,
                    );
                    rope(&mut kk[qd..qd + hd], pos, &blk.rope_inv, hd);
                    vv[qd..qd + hd].copy_from_slice(&qkv[base + 2 * d..base + 2 * d + hd]);
                }
            }
            if dbg && li == 0 {
                trace.push(("l0.q0".to_string(), q[..hd].to_vec()));
                trace.push(("l0.k0".to_string(), kk[..hd].to_vec()));
            }
            let carried = self.st.n - cut;
            for i in 0..n {
                for hh in 0..h {
                    let qd = (i * h + hh) * hd;
                    let mut sc: Vec<f32> = Vec::with_capacity(cfg.sinks + carried + i + 1);
                    for s in 0..cfg.sinks {
                        let base = (hh * cfg.sinks + s) * hd;
                        sc.push(dot(&q[qd..qd + hd], &blk.sink_k[base..base + hd], hd) * scale);
                    }
                    for slot in cut..self.st.n {
                        let base = (hh * cfg.cap + slot) * hd;
                        sc.push(dot(&q[qd..qd + hd], &self.st.k[li][base..base + hd], hd) * scale);
                    }
                    for j in 0..=i {
                        let base = (j * h + hh) * hd;
                        sc.push(dot(&q[qd..qd + hd], &kk[base..base + hd], hd) * scale);
                    }
                    softmax_inplace(&mut sc);
                    let mut acc = vec![0f32; hd];
                    let mut at = 0usize;
                    for s in 0..cfg.sinks {
                        let w = sc[at];
                        at += 1;
                        let base = (hh * cfg.sinks + s) * hd;
                        axpy(w, &blk.sink_v[base..base + hd], &mut acc);
                    }
                    for slot in cut..self.st.n {
                        let w = sc[at];
                        at += 1;
                        let base = (hh * cfg.cap + slot) * hd;
                        axpy(w, &self.st.v[li][base..base + hd], &mut acc);
                    }
                    for j in 0..=i {
                        let w = sc[at];
                        at += 1;
                        let base = (j * h + hh) * hd;
                        axpy(w, &vv[base..base + hd], &mut acc);
                    }
                    att[qd..qd + hd].copy_from_slice(&acc);
                }
            }
            if dbg && li == 0 {
                trace.push(("l0.att0".to_string(), att[..hd].to_vec()));
            }
            let mut o = vec![0f32; d];
            for i in 0..n {
                matvec(&att[i * h * hd..i * h * hd + h * hd], &blk.out, d, h * hd, &mut o);
                axpy(1.0, &o, &mut x[i * d..i * d + d]);
            }

            if dbg && li == 0 {
                trace.push(("l0.out".to_string(), x[..d].to_vec()));
            }
            if let Some(sq) = if self.skip & 4 == 0 { blk.sq.as_ref() } else { None } {
                let nbank = self.st.bank.len() / d;
                if nbank > 0 {
                    for i in 0..n {
                        let mut qs = vec![0f32; d];
                        matvec(&x[i * d..i * d + d], sq, d, d, &mut qs);
                        let mut sc = vec![0f32; nbank];
                        for s in 0..nbank {
                            sc[s] = dot(&qs, &self.st.bank[s * d..s * d + d], d);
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

            let ff = cfg.ffn;
            let mut h1 = vec![0f32; ff];
            let mut h3 = vec![0f32; ff];
            // skipped in place rather than duplicated behind an `if`: the mask is
            // only ever used to bisect a parity difference
            for i in 0..if self.skip & 2 == 0 { n } else { 0 } {
                let mut xm = vec![0f32; d];
                rmsnorm_row(&x[i * d..i * d + d], &blk.n2, &mut xm, d, RMS_EPS);
                matvec(&xm, &blk.w1, ff, d, &mut h1);
                matvec(&xm, &blk.w3, ff, d, &mut h3);
                for j in 0..ff {
                    h1[j] = silu(h1[j]) * h3[j];
                }
                matvec(&h1, &blk.w2, d, ff, &mut o);
                axpy(1.0, &o, &mut x[i * d..i * d + d]);
            }

            if dbg && li == 0 {
                trace.push(("l0.mlp".to_string(), x[..d].to_vec()));
            }
            if let Some(pool) = if self.skip & 1 == 0 { self.pool.as_ref() } else { None } {
                let half = pool.half;
                let e_n = pool.experts;
                for i in 0..n {
                    let mut sc = vec![0f32; e_n];
                    for e in 0..e_n {
                        sc[e] = dot(&x[i * d..i * d + d], &pool.routers[li][e * d..e * d + d], d);
                    }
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
                        // row-major on purpose: walking w1 column by column is a
                        // cache miss per multiply, and w1 is (d, 2h) so the row
                        // is the contiguous thing.
                        let w1 = &pool.w1[e * d * 2 * half..(e + 1) * d * 2 * half];
                        for v in hh.iter_mut() {
                            *v = 0.0;
                        }
                        for ii in 0..d {
                            let xi = x[i * d + ii];
                            let row = &w1[ii * 2 * half..ii * 2 * half + 2 * half];
                            axpy(xi, row, &mut hh);
                        }
                        for j in 0..half {
                            act[j] = silu(hh[j]) * hh[half + j];
                        }
                        if dbg && li == 0 {
                            trace.push((format!("l0.hh{e}"), hh.clone()));
                            trace.push((format!("l0.act{e}"), act.clone()));
                        }
                        let w2 = &pool.w2[e * half * d..(e + 1) * half * d];
                        for v in oe.iter_mut() {
                            *v = 0.0;
                        }
                        for ii in 0..half {
                            let a = act[ii];
                            let row = &w2[ii * d..ii * d + d];
                            axpy(a, row, &mut oe);
                        }
                        let w = wof[e];
                        axpy(w, &oe, &mut out_i);
                    }
                    let g = self.g_moe;
                    axpy(g, &out_i, &mut x[i * d..i * d + d]);
                }
            }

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
                    let dst = (hh * cfg.cap + self.st.n + i) * hd;
                    let src = (i * h + hh) * hd;
                    self.st.k[li][dst..dst + hd].copy_from_slice(&kk[src..src + hd]);
                    self.st.v[li][dst..dst + hd].copy_from_slice(&vv[src..src + hd]);
                }
            }
        }

        self.st.n += n;
        if self.st.n > cfg.keep {
            let drop = self.st.n - cfg.keep;
            for li in 0..cfg.layers {
                for hh in 0..h {
                    let base = hh * cfg.cap;
                    for slot in 0..cfg.keep {
                        let src = (base + slot + drop) * hd;
                        let dst = (base + slot) * hd;
                        for j in 0..hd {
                            self.st.k[li][dst + j] = self.st.k[li][src + j];
                            self.st.v[li][dst + j] = self.st.v[li][src + j];
                        }
                    }
                }
            }
            self.st.n -= drop;
            self.st.k0 += drop;
        }

        let last = n - 1;
        let mut xl = vec![0f32; d];
        rmsnorm_row(&x[last * d..last * d + d], &self.norm, &mut xl, d, RMS_EPS);
        let mut logits = vec![0f32; VOCAB];
        matvec(&xl, &self.emb, VOCAB, d, &mut logits);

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
        logits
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
