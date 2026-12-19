//! Reference port of one CrossFusion injector layer, no dependencies.
//!
//! Reads the plain-text tensor dump written by export_parity.py, computes
//!     y = x + tanh(gate) * (o( heads( softmax(q k^T / sqrt(hd)) v ) ))
//! and writes y. A Python comparer diffs it against the PyTorch forward.
//!
//! The point is portability evidence, not speed: every op here (dense
//! matmul, softmax, elementwise gate) already exists in decoder-rs; what
//! this checks is that the injector adds no op the Rust stack lacks.

use std::fs;
use std::io::{BufRead, BufReader, Write};

struct Tensors {
    t: usize,
    m: usize,
    d: usize,
    h: usize,
    x: Vec<f32>,
    mem: Vec<f32>,
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    gate: Vec<f32>,
    mask: Vec<u8>,
}

fn read_vec(r: &mut impl BufRead, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    let mut line = String::new();
    while out.len() < n {
        line.clear();
        r.read_line(&mut line).expect("read");
        for tok in line.split_whitespace() {
            if out.len() < n {
                out.push(tok.parse().expect("float"));
            }
        }
    }
    out
}

fn read_u8s(r: &mut impl BufRead, n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(n);
    let mut line = String::new();
    while out.len() < n {
        line.clear();
        r.read_line(&mut line).expect("read");
        for tok in line.split_whitespace() {
            if out.len() < n {
                out.push(tok.parse().expect("u8"));
            }
        }
    }
    out
}

fn load(path: &str) -> Tensors {
    let f = fs::File::open(path).expect("open");
    let mut r = BufReader::new(f);
    let mut head = String::new();
    r.read_line(&mut head).unwrap();
    let dims: Vec<usize> = head.split_whitespace().map(|s| s.parse().unwrap()).collect();
    let (t, m, d, h) = (dims[0], dims[1], dims[2], dims[3]);
    Tensors {
        t, m, d, h,
        x: read_vec(&mut r, t * d),
        mem: read_vec(&mut r, m * d),
        wq: read_vec(&mut r, d * d),
        wk: read_vec(&mut r, d * d),
        wv: read_vec(&mut r, d * d),
        wo: read_vec(&mut r, d * d),
        gate: read_vec(&mut r, d),
        mask: read_u8s(&mut r, m),
    }
}

/// y[n,out] = sum_i w[out,i] * x[n,i]
fn linear(x: &[f32], w: &[f32], n: usize, in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * out_dim];
    for row in 0..n {
        for o in 0..out_dim {
            let mut acc = 0.0f32;
            for i in 0..in_dim {
                acc += w[o * in_dim + i] * x[row * in_dim + i];
            }
            y[row * out_dim + o] = acc;
        }
    }
    y
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: fusion_parity DUMP OUT");
    let out_path = std::env::args().nth(2).expect("usage: fusion_parity DUMP OUT");
    let s = load(&path);
    let (t, m, d, h) = (s.t, s.m, s.d, s.h);
    let hd = d / h;
    let scale = 1.0 / (hd as f32).sqrt();

    let q = linear(&s.x, &s.wq, t, d, d);
    let k = linear(&s.mem, &s.wk, m, d, d);
    let v = linear(&s.mem, &s.wv, m, d, d);

    let mut attn = vec![0.0f32; t * d];
    let mut scores = vec![0.0f32; m];
    for ti in 0..t {
        for hi in 0..h {
            let base = hi * hd;
            for mi in 0..m {
                if s.mask[mi] == 0 {
                    scores[mi] = f32::NEG_INFINITY;
                    continue;
                }
                let mut acc = 0.0f32;
                for j in 0..hd {
                    acc += q[ti * d + base + j] * k[mi * d + base + j];
                }
                scores[mi] = acc * scale;
            }
            let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for sc in scores.iter_mut() {
                *sc = (*sc - mx).exp();
                sum += *sc;
            }
            for sc in scores.iter_mut() {
                *sc /= sum;
            }
            for j in 0..hd {
                let mut acc = 0.0f32;
                for mi in 0..m {
                    acc += scores[mi] * v[mi * d + base + j];
                }
                attn[ti * d + base + j] = acc;
            }
        }
    }
    let proj = linear(&attn, &s.wo, t, d, d);
    let mut y = vec![0.0f32; t * d];
    for ti in 0..t {
        for j in 0..d {
            y[ti * d + j] = s.x[ti * d + j] + s.gate[j].tanh() * proj[ti * d + j];
        }
    }
    let mut f = fs::File::create(out_path).unwrap();
    writeln!(f, "{} {}", t, d).unwrap();
    for chunk in y.chunks(d) {
        let line: Vec<String> = chunk.iter().map(|v| format!("{:.9}", v)).collect();
        writeln!(f, "{}", line.join(" ")).unwrap();
    }
}
