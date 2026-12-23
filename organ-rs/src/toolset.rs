//! Set-level tool selection: query-conditioned hyperedge scoring over a
//! tool co-invocation hypergraph.
//!
//! The unit of retrieval is a *set* of tools, not one tool: a request that
//! needs two tools is answered by the pair that was invoked together, not by
//! two independently good tools.  The graph is built from observed
//! co-invocation (a trajectory that called tools {a,b,c} contributes the
//! hyperedge {a,b,c}), and a candidate set is scored jointly:
//!
//! ```text
//! score(q, S) = sum_{t in S} unary(q, t)
//!             + pair_w[k]   * mean_{i<j}     pair(t_i, t_j)
//!             + triple_w[k] * mean_{i<j<l}   triple(t_i, t_j, t_l)
//!             + hyper_w[k]  * <q, set_repr(S)>
//!             + card_bias[k] + supp_w * ln(1 + support(S))
//! ```
//!
//! `k = |S|` and every interaction weight is cardinality-specific: a pair
//! is evidence of a different kind than a triple, and a five-tool workflow
//! is not a longer pair.  `unary` is a dot product between the query and the
//! tool in a fixed hashed token space, so a tool never seen in training is
//! still scored from its own name/description tokens (zero-shot transfer);
//! the learned tables only re-weight interactions.
//!
//! Everything here is std-only Rust.  The Python consumer marshals through
//! `ffi_toolset.rs`, and `organ/toolset_select.py` carries the parity
//! fallback that reads the same saved model.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};

pub const DEFAULT_DIM: usize = 24;
pub const DEFAULT_BUCKETS: usize = 2048;
pub const DEFAULT_MAX_SET: usize = 6;
const PAIR_DIM: usize = 16;
const TRI_BUCKETS: usize = 8192;
const MODEL_MAGIC: &[u8; 8] = b"RBSET1\0\0";

/// One tool: the token ids of its name, description, parameter names and
/// enum values.  The caller tokenises; this module only hashes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolEntry {
    pub tokens: Vec<u32>,
}

#[derive(Clone, Debug)]
struct Example {
    query: Vec<u32>,
    menu: Vec<u32>,
    gold: Vec<u32>,
}

/// A scored set with its components, kept for the backward pass.
struct Eval {
    score: f32,
    k: usize,
    unary: Vec<(u32, f32)>,
    lex: Vec<(u32, f32)>,
    pairs: Vec<(usize, usize, f32, f32)>, // (i, j, dot, cooc feature)
    pair_mean: f32,
    triples: Vec<u64>,
    triple_mean: f32,
    hyper_dot: f32,
    support_ln: f32,
}

/// Gradient buffers shaped like the parameters.
#[derive(Default)]
struct Grad {
    bias: Vec<f32>,
    pair_a: Vec<f32>,
    pair_b: Vec<f32>,
    tri: Vec<f32>,
    w_lex: f32,
    w_co: f32,
    w_supp: f32,
    w_hyper: Vec<f32>,
    pair_w: Vec<f32>,
    triple_w: Vec<f32>,
    card_bias: Vec<f32>,
}

/// What one training run did.
#[derive(Clone, Debug, Default)]
pub struct TrainReport {
    pub epochs: u32,
    pub examples: usize,
    pub first_loss: f32,
    pub last_loss: f32,
    pub updates: usize,
}

fn splitmix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn unit(x: u64) -> f32 {
    // Top 24 bits to [-0.5, 0.5): deterministic, no RNG state threaded.
    ((x >> 40) as f32 / 16_777_216.0) - 0.5
}

fn hash3(a: u32, b: u32, c: u32) -> u64 {
    splitmix(splitmix(splitmix(a as u64) ^ (b as u64)) ^ (c as u64)) as usize as u64
}

/// Support key: the set hash tagged by cardinality, so a pair and a triple
/// that happen to hash alike are still different evidence.
fn set_key(members: &[u32]) -> u64 {
    splitmix(hash_set(members) ^ (members.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

fn hash_set(members: &[u32]) -> u64 {
    let mut h = 0x51_7c_c1_b7_27_22_0a_95u64;
    for &m in members {
        h = splitmix(h ^ (m as u64).wrapping_add(1));
    }
    h
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(v: &mut [f32]) {
    let n = dot(v, v).sqrt();
    if n > 1e-9 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
}

/// Query-conditioned set selector over a tool co-invocation hypergraph.
pub struct ToolSetIndex {
    pub dim: usize,
    pub buckets: usize,
    pub max_set: usize,
    /// Fixed hashed token embedding, `buckets * dim`, row-normalised on use.
    emb: Vec<f32>,
    tools: Vec<ToolEntry>,
    tool_ids: HashMap<Vec<u32>, u32>,
    /// Cached L2-normalised tool vectors.
    tv: Vec<Vec<f32>>,
    bias: Vec<f32>,
    pair_a: Vec<f32>,
    pair_b: Vec<f32>,
    tri: Vec<f32>,
    w_lex: f32,
    w_co: f32,
    w_supp: f32,
    w_hyper: Vec<f32>,
    pair_w: Vec<f32>,
    triple_w: Vec<f32>,
    card_bias: Vec<f32>,
    cooc: HashMap<(u32, u32), u32>,
    deg: Vec<u32>,
    support: HashMap<u64, u32>,
    n_edges: u64,
    examples: Vec<Example>,
}

impl ToolSetIndex {
    pub fn new(dim: usize, buckets: usize, max_set: usize) -> Self {
        let dim = dim.max(4);
        let buckets = buckets.max(16);
        let max_set = max_set.max(1);
        let mut emb = vec![0f32; buckets * dim];
        for b in 0..buckets {
            for d in 0..dim {
                emb[b * dim + d] = unit(splitmix(
                    (b as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(d as u64),
                ));
            }
        }
        Self {
            dim,
            buckets,
            max_set,
            emb,
            tools: Vec::new(),
            tool_ids: HashMap::new(),
            tv: Vec::new(),
            bias: Vec::new(),
            pair_a: Vec::new(),
            pair_b: Vec::new(),
            tri: vec![0.0; TRI_BUCKETS],
            w_lex: 0.6,
            w_co: 0.6,
            w_supp: 0.2,
            w_hyper: vec![0.25; max_set + 1],
            pair_w: vec![0.5; max_set + 1],
            triple_w: vec![0.1; max_set + 1],
            card_bias: (0..=max_set).map(|k| -0.15 * k as f32).collect(),
            cooc: HashMap::new(),
            deg: Vec::new(),
            support: HashMap::new(),
            n_edges: 0,
            examples: Vec::new(),
        }
    }

    pub fn n_tools(&self) -> usize {
        self.tools.len()
    }

    pub fn n_hyperedges(&self) -> u64 {
        self.n_edges
    }

    fn token_vec(&self, tokens: &[u32]) -> Vec<f32> {
        let mut v = vec![0f32; self.dim];
        if tokens.is_empty() {
            return v;
        }
        for &t in tokens {
            let b = (t as usize) % self.buckets;
            for d in 0..self.dim {
                v[d] += self.emb[b * self.dim + d];
            }
        }
        let inv = 1.0 / tokens.len() as f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
        norm(&mut v);
        v
    }

    /// Intern a tool's token list; the same list returns the same id.
    pub fn intern_tool(&mut self, tokens: &[u32]) -> u32 {
        if let Some(&id) = self.tool_ids.get(tokens) {
            return id;
        }
        let id = self.tools.len() as u32;
        let tv = self.token_vec(tokens);
        self.tools.push(ToolEntry {
            tokens: tokens.to_vec(),
        });
        self.tool_ids.insert(tokens.to_vec(), id);
        self.tv.push(tv);
        self.bias.push(0.0);
        self.pair_a.extend((0..PAIR_DIM).map(|d| {
            unit(splitmix((id as u64) * 131 + d as u64)) * 0.1
        }));
        self.pair_b.extend((0..PAIR_DIM).map(|d| {
            unit(splitmix((id as u64) * 977 + d as u64)) * 0.1
        }));
        self.deg.push(0);
        id
    }

    pub fn tool_tokens(&self, id: u32) -> Option<&[u32]> {
        self.tools.get(id as usize).map(|t| t.tokens.as_slice())
    }

    /// Add one observed co-invocation hyperedge.  Every subset of size 2 and
    /// 3 is counted so a later query can ask "was {a,b} called together?".
    pub fn add_hyperedge(&mut self, tools: &[u32]) {
        let mut set: Vec<u32> = tools
            .iter()
            .copied()
            .filter(|&t| (t as usize) < self.tools.len())
            .collect();
        set.sort_unstable();
        set.dedup();
        if set.len() < 2 {
            return;
        }
        self.n_edges += 1;
        let n = set.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let key = (set[i].min(set[j]), set[i].max(set[j]));
                *self.cooc.entry(key).or_insert(0) += 1;
                self.deg[set[i] as usize] += 1;
                self.deg[set[j] as usize] += 1;
                *self.support.entry(set_key(&[set[i], set[j]])).or_insert(0) += 1;
                for l in (j + 1)..n {
                    *self.support.entry(set_key(&[set[i], set[j], set[l]])).or_insert(0) += 1;
                }
            }
        }
        // A pair or triple already counted itself as a subset; only a larger
        // edge needs the whole-set entry.
        if set.len() > 3 {
            *self.support.entry(set_key(&set)).or_insert(0) += 1;
        }
    }

    pub fn add_example(&mut self, query: &[u32], menu: &[u32], gold: &[u32]) {
        let mut menu_sorted: Vec<u32> = menu.to_vec();
        menu_sorted.sort_unstable();
        menu_sorted.dedup();
        let mut gold_sorted: Vec<u32> = gold.to_vec();
        gold_sorted.sort_unstable();
        gold_sorted.dedup();
        gold_sorted.retain(|t| menu_sorted.binary_search(t).is_ok());
        if gold_sorted.is_empty() {
            return;
        }
        self.examples.push(Example {
            query: query.to_vec(),
            menu: menu_sorted,
            gold: gold_sorted,
        });
    }

    pub fn n_examples(&self) -> usize {
        self.examples.len()
    }

    fn cooc_feature(&self, i: u32, j: u32) -> f32 {
        let key = (i.min(j), i.max(j));
        let c = *self.cooc.get(&key).unwrap_or(&0) as f32;
        if c == 0.0 {
            return 0.0;
        }
        let m = self.deg[i as usize].min(self.deg[j as usize]) as f32;
        (1.0 + c).ln() / (1.0 + (1.0 + m).ln())
    }

    fn support_count(&self, set: &[u32]) -> u32 {
        let mut key = set.to_vec();
        key.sort_unstable();
        key.dedup();
        *self.support.get(&set_key(&key)).unwrap_or(&0)
    }

    fn pair_score(&self, i: u32, j: u32) -> (f32, f32) {
        let (ii, jj) = (i as usize * PAIR_DIM, j as usize * PAIR_DIM);
        let a = &self.pair_a[ii..ii + PAIR_DIM];
        let b = &self.pair_b[ii..ii + PAIR_DIM];
        let c = &self.pair_a[jj..jj + PAIR_DIM];
        let d = &self.pair_b[jj..jj + PAIR_DIM];
        (dot(a, d) + dot(c, b), self.cooc_feature(i, j))
    }

    fn lex(&self, q: &[u32], t: &[u32]) -> f32 {
        if q.is_empty() || t.is_empty() {
            return 0.0;
        }
        let mut shared = 0usize;
        for tok in t {
            if q.contains(tok) {
                shared += 1;
            }
        }
        shared as f32 / ((q.len() as f32 * t.len() as f32).sqrt())
    }

    fn eval(&self, q: &[u32], set: &[u32]) -> Eval {
        let mut sorted: Vec<u32> = set
            .iter()
            .copied()
            .filter(|&t| (t as usize) < self.tools.len())
            .collect();
        sorted.sort_unstable();
        sorted.dedup();
        let k = sorted.len().min(self.max_set);
        let qv = self.token_vec(q);
        let mut unary = Vec::with_capacity(sorted.len());
        let mut lex = Vec::with_capacity(sorted.len());
        let mut sum_unary = 0f32;
        for &t in &sorted {
            let ti = t as usize;
            if ti >= self.tools.len() {
                continue;
            }
            let l = self.lex(q, &self.tools[ti].tokens);
            let u = dot(&qv, &self.tv[ti]) + self.bias[ti] + self.w_lex * l;
            unary.push((t, u));
            lex.push((t, l));
            sum_unary += u;
        }
        let mut pairs = Vec::new();
        let mut pair_sum = 0f32;
        for i in 0..sorted.len() {
            for j in (i + 1)..sorted.len() {
                let (s, c) = self.pair_score(sorted[i], sorted[j]);
                pairs.push((i, j, s, c));
                pair_sum += s + self.w_co * c;
            }
        }
        let n_pairs = pairs.len().max(1) as f32;
        let mut triples = Vec::new();
        for i in 0..sorted.len() {
            for j in (i + 1)..sorted.len() {
                for l in (j + 1)..sorted.len() {
                    triples.push(hash3(sorted[i], sorted[j], sorted[l]) % TRI_BUCKETS as u64);
                }
            }
        }
        let n_triples = triples.len().max(1) as f32;
        let triple_sum: f32 = triples.iter().map(|&h| self.tri[h as usize]).sum();
        let mut set_repr = vec![0f32; self.dim];
        for &t in &sorted {
            if (t as usize) < self.tv.len() {
                for d in 0..self.dim {
                    set_repr[d] += self.tv[t as usize][d] / sorted.len() as f32;
                }
            }
        }
        norm(&mut set_repr);
        let hyper_dot = dot(&qv, &set_repr);
        let support_ln = (1.0 + self.support_count(&sorted) as f32).ln();
        let score = sum_unary
            + self.pair_w[k] * (pair_sum / n_pairs)
            + self.triple_w[k] * (triple_sum / n_triples)
            + self.w_hyper[k] * hyper_dot
            + self.card_bias[k]
            + self.w_supp * support_ln;
        Eval {
            score,
            k,
            unary,
            lex,
            pairs,
            pair_mean: pair_sum / n_pairs,
            triples,
            triple_mean: triple_sum / n_triples,
            hyper_dot,
            support_ln,
        }
    }

    /// Joint score of one tool set for one query.
    pub fn score_set(&self, q: &[u32], set: &[u32]) -> f32 {
        if set.is_empty() {
            return 0.0;
        }
        self.eval(q, set).score
    }

    fn accumulate(&self, ev: &Eval, g: f32, grad: &mut Grad) {
        for &(t, _u) in &ev.unary {
            grad.bias[t as usize] += g;
        }
        for &(t, l) in &ev.lex {
            grad.w_lex += g * l;
            let _ = t;
        }
        grad.pair_w[ev.k] += g * ev.pair_mean;
        grad.triple_w[ev.k] += g * ev.triple_mean;
        grad.w_hyper[ev.k] += g * ev.hyper_dot;
        grad.card_bias[ev.k] += g;
        grad.w_supp += g * ev.support_ln;
        let n_pairs = ev.pairs.len().max(1) as f32;
        let n_triples = ev.triples.len().max(1) as f32;
        for &(i, j, _s, c) in &ev.pairs {
            let gp = g * self.pair_w[ev.k] / n_pairs;
            let ii = i * PAIR_DIM;
            let jj = j * PAIR_DIM;
            for d in 0..PAIR_DIM {
                grad.pair_a[ii + d] += gp * self.pair_b[jj + d];
                grad.pair_b[jj + d] += gp * self.pair_a[ii + d];
                grad.pair_a[jj + d] += gp * self.pair_b[ii + d];
                grad.pair_b[ii + d] += gp * self.pair_a[jj + d];
            }
            grad.w_co += gp * c;
        }
        for &h in &ev.triples {
            grad.tri[h as usize] += g * self.triple_w[ev.k] / n_triples;
        }
    }

    /// Train the interaction weights on the accumulated examples.
    ///
    /// Loss: a pairwise margin on gold vs. sampled sets, plus a multi-label
    /// BCE on the per-tool unary scores.  Negative sets are generated from
    /// the menu (corrupt one member, or draw a random set of the same size)
    /// so the model never sees a benchmark's own list of candidates.
    pub fn train(&mut self, epochs: u32, lr: f32, seed: u64, beta: f32, l2: f32) -> TrainReport {
        let mut report = TrainReport {
            epochs,
            examples: self.examples.len(),
            ..Default::default()
        };
        if self.examples.is_empty() {
            return report;
        }
        let mut rng = seed | 1;
        let mut order: Vec<usize> = (0..self.examples.len()).collect();
        let n_tools = self.tools.len();
        let mut first = 0f32;
        let mut last = 0f32;
        let mut counted = 0u64;
        for epoch in 0..epochs {
            let mut next = rng;
            for i in (1..order.len()).rev() {
                next = splitmix(next);
                let j = (next as usize) % (i + 1);
                order.swap(i, j);
            }
            rng = next;
            let cur_lr = lr / (1.0 + 0.05 * epoch as f32);
            for &ei in &order {
                let (query, menu, gold) = {
                    let e = &self.examples[ei];
                    (e.query.clone(), e.menu.clone(), e.gold.clone())
                };
                let pos = self.eval(&query, &gold);
                let mut negs: Vec<Vec<u32>> = Vec::new();
                let gold_set: Vec<u32> = gold.clone();
                // Corrupt one member.
                for _ in 0..3 {
                    let mut neg = gold_set.clone();
                    let slot = (splitmix(rng) as usize) % neg.len();
                    rng = splitmix(rng);
                    for _ in 0..8 {
                        let cand = menu[(splitmix(rng) as usize) % menu.len()];
                        rng = splitmix(rng);
                        if !neg.contains(&cand) {
                            neg[slot] = cand;
                            break;
                        }
                    }
                    neg.sort_unstable();
                    neg.dedup();
                    if neg.len() == gold_set.len() && neg != gold_set {
                        negs.push(neg);
                    }
                }
                // A random set of the same size.
                for _ in 0..2 {
                    let mut neg = Vec::new();
                    for _ in 0..gold_set.len() {
                        for _ in 0..8 {
                            let cand = menu[(splitmix(rng) as usize) % menu.len()];
                            rng = splitmix(rng);
                            if !neg.contains(&cand) && !gold_set.contains(&cand) {
                                neg.push(cand);
                                break;
                            }
                        }
                    }
                    if neg.len() == gold_set.len() {
                        neg.sort_unstable();
                        if neg != gold_set {
                            negs.push(neg);
                        }
                    }
                }
                let mut grad = Grad {
                    bias: vec![0.0; n_tools],
                    pair_a: vec![0.0; n_tools * PAIR_DIM],
                    pair_b: vec![0.0; n_tools * PAIR_DIM],
                    tri: vec![0.0; TRI_BUCKETS],
                    w_hyper: vec![0.0; self.max_set + 1],
                    pair_w: vec![0.0; self.max_set + 1],
                    triple_w: vec![0.0; self.max_set + 1],
                    card_bias: vec![0.0; self.max_set + 1],
                    ..Default::default()
                };
                let mut loss = 0f32;
                let mut touched = false;
                for neg in &negs {
                    let ev = self.eval(&query, neg);
                    let margin = pos.score - ev.score;
                    if margin < 1.0 {
                        loss += 1.0 - margin;
                        touched = true;
                        self.accumulate(&pos, -1.0, &mut grad);
                        self.accumulate(&ev, 1.0, &mut grad);
                    }
                }
                // Unary BCE over the menu.
                let qv = self.token_vec(&query);
                for &t in &menu {
                    let ti = t as usize;
                    if ti >= n_tools {
                        continue;
                    }
                    let l = self.lex(&query, &self.tools[ti].tokens);
                    let u = dot(&qv, &self.tv[ti]) + self.bias[ti] + self.w_lex * l;
                    let p = 1.0 / (1.0 + (-u).exp());
                    let y = if gold.contains(&t) { 1.0 } else { 0.0 };
                    let d = (p - y) * beta;
                    if d.abs() > 1e-6 {
                        loss += beta * -(y * (p + 1e-9).ln() + (1.0 - y) * (1.0 - p + 1e-9).ln());
                        grad.bias[ti] += d;
                        grad.w_lex += d * l;
                        touched = true;
                    }
                }
                if !touched {
                    continue;
                }
                report.updates += 1;
                // SGD with L2 on every touched parameter.
                for i in 0..n_tools {
                    self.bias[i] -= cur_lr * (grad.bias[i] + l2 * self.bias[i]);
                }
                for i in 0..n_tools * PAIR_DIM {
                    self.pair_a[i] -= cur_lr * (grad.pair_a[i] + l2 * self.pair_a[i]);
                    self.pair_b[i] -= cur_lr * (grad.pair_b[i] + l2 * self.pair_b[i]);
                }
                for i in 0..TRI_BUCKETS {
                    if grad.tri[i] != 0.0 {
                        self.tri[i] -= cur_lr * (grad.tri[i] + l2 * self.tri[i]);
                    }
                }
                self.w_lex -= cur_lr * (grad.w_lex + l2 * self.w_lex);
                self.w_co -= cur_lr * (grad.w_co + l2 * self.w_co);
                self.w_supp -= cur_lr * (grad.w_supp + l2 * self.w_supp);
                for k in 0..=self.max_set {
                    self.w_hyper[k] -= cur_lr * (grad.w_hyper[k] + l2 * self.w_hyper[k]);
                    self.pair_w[k] -= cur_lr * (grad.pair_w[k] + l2 * self.pair_w[k]);
                    self.triple_w[k] -= cur_lr * (grad.triple_w[k] + l2 * self.triple_w[k]);
                    self.card_bias[k] -= cur_lr * (grad.card_bias[k] + l2 * self.card_bias[k]);
                }
                if counted < 8 {
                    first += loss;
                }
                last = 0.9 * last + 0.1 * loss;
                counted += 1;
            }
        }
        report.first_loss = first / 8.0f32.min(counted as f32).max(1.0);
        report.last_loss = last;
        report
    }

    /// Rank the menu by the best joint set evidence each tool takes part in.
    ///
    /// The set is the unit of decision, so a tool's rank is the best score of
    /// a size-`k` set containing it: a tool that is only good alone does not
    /// outrank a slightly weaker tool that completes a strongly co-invoked
    /// pair.  Returns `(tool, score)` in menu order with scores filled.
    pub fn rank(&self, q: &[u32], menu: &[u32], k: usize, beam: usize) -> Vec<(u32, f32)> {
        let top = self.select(q, menu, k, beam.max(1));
        let mut best: HashMap<u32, f32> = menu.iter().map(|&t| (t, f32::NEG_INFINITY)).collect();
        for (set, score) in &top {
            for &t in set {
                let e = best.get_mut(&t).unwrap();
                if *score > *e {
                    *e = *score;
                }
            }
        }
        // Tools that never fit a scored set keep their unary score.
        let qv = self.token_vec(q);
        let mut out: Vec<(u32, f32)> = menu
            .iter()
            .map(|&t| {
                let s = best[&t];
                if s.is_finite() {
                    (t, s)
                } else {
                    let ti = t as usize;
                    if ti >= self.tools.len() {
                        (t, f32::NEG_INFINITY)
                    } else {
                        let l = self.lex(q, &self.tools[ti].tokens);
                        (t, dot(&qv, &self.tv[ti]) + self.bias[ti] + self.w_lex * l)
                    }
                }
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Best tool sets of size `k` from the menu, by beam search.
    pub fn select(&self, q: &[u32], menu: &[u32], k: usize, top_n: usize) -> Vec<(Vec<u32>, f32)> {
        let k = k.clamp(1, self.max_set);
        let mut menu_sorted: Vec<u32> = menu
            .iter()
            .copied()
            .filter(|&t| (t as usize) < self.tools.len())
            .collect();
        menu_sorted.sort_unstable();
        menu_sorted.dedup();
        if menu_sorted.is_empty() {
            return Vec::new();
        }
        let mut beam: Vec<(Vec<u32>, f32)> = vec![(Vec::new(), 0.0)];
        let width = top_n.max(8) * 2;
        for _size in 1..=k {
            let mut cand: Vec<(Vec<u32>, f32)> = Vec::new();
            for (set, _s) in &beam {
                let last = set.last().copied();
                for &t in &menu_sorted {
                    if let Some(l) = last {
                        if t <= l {
                            continue;
                        }
                    }
                    let mut next = set.clone();
                    next.push(t);
                    let score = self.score_set(q, &next);
                    cand.push((next, score));
                }
            }
            cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            cand.dedup_by(|a, b| a.0 == b.0);
            cand.truncate(width);
            beam = cand;
            if beam.is_empty() {
                break;
            }
        }
        beam.truncate(top_n);
        beam
    }

    // -- persistence ------------------------------------------------------

    pub fn save(&self, path: &str) -> io::Result<()> {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(MODEL_MAGIC);
        put_u32(&mut out, self.dim as u32);
        put_u32(&mut out, self.buckets as u32);
        put_u32(&mut out, self.max_set as u32);
        put_u32(&mut out, self.tools.len() as u32);
        put_u32(&mut out, self.cooc.len() as u32);
        put_u32(&mut out, self.support.len() as u32);
        out.extend_from_slice(&self.n_edges.to_le_bytes());
        for e in &self.emb {
            out.extend_from_slice(&e.to_le_bytes());
        }
        for t in &self.tools {
            put_u32(&mut out, t.tokens.len() as u32);
            for &tok in &t.tokens {
                put_u32(&mut out, tok);
            }
        }
        for &b in &self.bias {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for &v in self.pair_a.iter().chain(self.pair_b.iter()) {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.tri {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [self.w_lex, self.w_co, self.w_supp] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for k in 0..=self.max_set {
            for v in [self.w_hyper[k], self.pair_w[k], self.triple_w[k], self.card_bias[k]] {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &d in &self.deg {
            put_u32(&mut out, d);
        }
        for (&(a, b), &c) in &self.cooc {
            put_u32(&mut out, a);
            put_u32(&mut out, b);
            put_u32(&mut out, c);
        }
        for (&h, &c) in &self.support {
            out.extend_from_slice(&h.to_le_bytes());
            put_u32(&mut out, c);
        }
        let mut f = fs::File::create(path)?;
        f.write_all(&out)
    }

    pub fn load(path: &str) -> io::Result<Self> {
        let mut f = fs::File::open(path)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        let mut r = Cursor::new(&buf);
        let magic = r.take(8)?;
        if magic != MODEL_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad toolset magic"));
        }
        let dim = r.u32()? as usize;
        let buckets = r.u32()? as usize;
        let max_set = r.u32()? as usize;
        let n_tools = r.u32()? as usize;
        let n_cooc = r.u32()? as usize;
        let n_support = r.u32()? as usize;
        let n_edges = r.u64()?;
        let mut emb = Vec::with_capacity(buckets * dim);
        for _ in 0..buckets * dim {
            emb.push(r.f32()?);
        }
        let mut idx = Self::new(dim, buckets, max_set);
        idx.emb = emb;
        for _ in 0..n_tools {
            let n = r.u32()? as usize;
            let mut toks = Vec::with_capacity(n);
            for _ in 0..n {
                toks.push(r.u32()?);
            }
            idx.intern_tool(&toks);
        }
        for i in 0..n_tools {
            idx.bias[i] = r.f32()?;
        }
        for i in 0..n_tools * PAIR_DIM {
            idx.pair_a[i] = r.f32()?;
        }
        for i in 0..n_tools * PAIR_DIM {
            idx.pair_b[i] = r.f32()?;
        }
        for i in 0..TRI_BUCKETS {
            idx.tri[i] = r.f32()?;
        }
        idx.w_lex = r.f32()?;
        idx.w_co = r.f32()?;
        idx.w_supp = r.f32()?;
        for k in 0..=max_set {
            idx.w_hyper[k] = r.f32()?;
            idx.pair_w[k] = r.f32()?;
            idx.triple_w[k] = r.f32()?;
            idx.card_bias[k] = r.f32()?;
        }
        for i in 0..n_tools {
            idx.deg[i] = r.u32()?;
        }
        for _ in 0..n_cooc {
            let a = r.u32()?;
            let b = r.u32()?;
            let c = r.u32()?;
            idx.cooc.insert((a.min(b), a.max(b)), c);
        }
        for _ in 0..n_support {
            let h = r.u64()?;
            let c = r.u32()?;
            idx.support.insert(h, c);
        }
        idx.n_edges = n_edges;
        Ok(idx)
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short model"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
    fn f32(&mut self) -> io::Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool_toys(idx: &mut ToolSetIndex, name: &str) -> u32 {
        let toks: Vec<u32> = name.bytes().map(|b| b as u32).collect();
        idx.intern_tool(&toks)
    }

    #[test]
    fn hypergraph_counts_subsets_and_pairs() {
        let mut idx = ToolSetIndex::new(8, 64, 4);
        let a = tool_toys(&mut idx, "search");
        let b = tool_toys(&mut idx, "read");
        let c = tool_toys(&mut idx, "write");
        idx.add_hyperedge(&[a, b, c]);
        assert_eq!(idx.support_count(&[a, b]), 1);
        assert_eq!(idx.support_count(&[a, b, c]), 1);
        assert_eq!(idx.support_count(&[a, c]), 1);
        assert_eq!(idx.support_count(&[b, c]), 1);
        assert_eq!(idx.deg[a as usize], 2);
        idx.add_hyperedge(&[a, b]);
        assert_eq!(idx.support_count(&[a, b]), 2);
    }

    #[test]
    fn intern_is_stable_and_distinct() {
        let mut idx = ToolSetIndex::new(8, 64, 4);
        let a = tool_toys(&mut idx, "alpha");
        let b = tool_toys(&mut idx, "beta");
        assert_eq!(a, tool_toys(&mut idx, "alpha"));
        assert_ne!(a, b);
        assert_eq!(idx.n_tools(), 2);
    }

    #[test]
    fn pair_evidence_moves_the_joint_score() {
        let mut idx = ToolSetIndex::new(16, 128, 4);
        let a = tool_toys(&mut idx, "search web");
        let b = tool_toys(&mut idx, "fetch page");
        let c = tool_toys(&mut idx, "send mail");
        for _ in 0..5 {
            idx.add_hyperedge(&[a, b]);
        }
        let q: Vec<u32> = "search web fetch page".bytes().map(|x| x as u32).collect();
        let together = idx.score_set(&q, &[a, b]);
        let apart = idx.score_set(&q, &[a, c]);
        assert!(together > apart, "{together} vs {apart}");
    }

    #[test]
    fn training_beats_untrained_on_its_own_examples() {
        let mut idx = ToolSetIndex::new(16, 128, 4);
        let tools: Vec<u32> = (0..8)
            .map(|i| tool_toys(&mut idx, &format!("tool {i}")))
            .collect();
        // Gold pairs are (0,1), (2,3), (4,5), (6,7) on their own menus.
        let mut before = 0f32;
        let mut after = 0f32;
        for (i, &(a, b)) in [(0usize, 1usize), (2, 3), (4, 5), (6, 7)].iter().enumerate() {
            let menu: Vec<u32> = tools.clone();
            let q: Vec<u32> = format!("request {i}").bytes().map(|x| x as u32).collect();
            idx.add_example(&q, &menu, &[tools[a], tools[b]]);
            idx.add_hyperedge(&[tools[a], tools[b]]);
            let q_other: Vec<u32> = format!("other {i}").bytes().map(|x| x as u32).collect();
            before += idx.score_set(&q, &[tools[a], tools[b]])
                - idx.score_set(&q_other, &[tools[a], tools[b]]);
        }
        let report = idx.train(30, 0.2, 7, 0.3, 1e-4);
        assert!(report.updates > 0);
        for (i, &(a, b)) in [(0usize, 1usize), (2, 3), (4, 5), (6, 7)].iter().enumerate() {
            let q: Vec<u32> = format!("request {i}").bytes().map(|x| x as u32).collect();
            let q_other: Vec<u32> = format!("other {i}").bytes().map(|x| x as u32).collect();
            after += idx.score_set(&q, &[tools[a], tools[b]])
                - idx.score_set(&q_other, &[tools[a], tools[b]]);
        }
        assert!(after > before, "after {after} before {before}");
    }

    #[test]
    fn zero_shot_tool_scores_from_tokens_only() {
        let mut idx = ToolSetIndex::new(16, 128, 4);
        let a = tool_toys(&mut idx, "weather forecast");
        let b = tool_toys(&mut idx, "unseen calendar scheduling");
        let q: Vec<u32> = "schedule a meeting in my calendar".bytes().map(|x| x as u32).collect();
        let seen = idx.score_set(&q, &[a]);
        let unseen = idx.score_set(&q, &[b]);
        assert!(unseen > seen, "unseen {unseen} seen {seen}");
    }

    #[test]
    fn select_returns_sets_of_the_requested_size() {
        let mut idx = ToolSetIndex::new(8, 64, 4);
        let a = tool_toys(&mut idx, "alpha");
        let b = tool_toys(&mut idx, "beta");
        let c = tool_toys(&mut idx, "gamma");
        let q: Vec<u32> = "alpha beta".bytes().map(|x| x as u32).collect();
        let sets = idx.select(&q, &[a, b, c], 2, 3);
        assert!(!sets.is_empty());
        assert!(sets.iter().all(|(s, _)| s.len() == 2));
        let ranked = idx.rank(&q, &[a, b, c], 2, 4);
        assert_eq!(ranked.len(), 3);
        assert!(ranked[0].1 >= ranked[2].1);
    }

    #[test]
    fn save_load_roundtrip_scores_identically() {
        let mut idx = ToolSetIndex::new(16, 128, 4);
        let a = tool_toys(&mut idx, "alpha");
        let b = tool_toys(&mut idx, "beta");
        let c = tool_toys(&mut idx, "gamma");
        idx.add_hyperedge(&[a, b]);
        idx.add_hyperedge(&[a, b, c]);
        idx.add_example(&[1, 2, 3], &[a, b, c], &[a, b]);
        let _ = idx.train(3, 0.1, 1, 0.2, 0.0);
        let dir = std::env::temp_dir().join(format!("rbset-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("m.bin");
        let ps = path.to_str().unwrap();
        idx.save(ps).unwrap();
        let back = ToolSetIndex::load(ps).unwrap();
        let q: Vec<u32> = vec![1, 2, 3];
        for set in [vec![a], vec![a, b], vec![a, b, c]] {
            assert!((idx.score_set(&q, &set) - back.score_set(&q, &set)).abs() < 1e-5);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_and_unknown_inputs_are_safe() {
        let idx = ToolSetIndex::new(8, 64, 4);
        assert_eq!(idx.score_set(&[], &[]), 0.0);
        assert_eq!(idx.score_set(&[1], &[7]), 0.0);
        assert!(idx.select(&[1], &[], 2, 3).is_empty());
        let ranked = idx.rank(&[1], &[7], 2, 3);
        assert_eq!(ranked.len(), 1);
    }
}
