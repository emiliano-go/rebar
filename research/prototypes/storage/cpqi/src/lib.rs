//! CPQI: Certified Product-Quantization Index.
//!
//! A product quantizer splits a d-dimensional vector into M subspaces, each
//! with K centroids. A vector is stored as M codes (M*log2(K) bits). The
//! asymmetric distance to a query (ADC) is the sum of per-subspace table
//! lookups. Searching the K^M codes exhaustively is impossible, so we search
//! the implicit codebook trie best-first with an *admissible* lower bound:
//!
//!   lb(prefix at level L) = exact cost of levels < L
//!                          + sum over levels >= L of min_c table[level][c]
//!
//! For every full code extending the prefix, lb(prefix) <= adc(code), so a
//! prefix can be discarded as soon as lb > threshold. With a per-vector
//! quantization residual bound delta (max ||x - decode(code(x))||), a true
//! top-k vector has adc <= kth_adc + 2*delta, so stopping at
//! threshold^2 = (sqrt(kth^2) + 2*delta)^2 returns a *certified superset* of
//! the true top-k. No vector data is stored: codes and codebooks only.

use std::collections::{BinaryHeap, HashMap};

pub struct PqIndex {
    pub dim: usize,
    pub m: usize,
    pub dsub: usize,
    pub k: usize,
    pub bits: u32,
    pub codebooks: Vec<f32>, // m * k * dsub
    pub codes: Vec<u32>,     // n * m
    pub n: usize,
    pub residual_max: f32,
    /// Distinct occupied codes, ascending. Every leaf of the search trie is
    /// one of these, so the frontier never ranks an empty codebook cell.
    sorted_codes: Vec<u128>,
    postings: Vec<Vec<u32>>, // parallel to sorted_codes
    /// Max quantization residual per occupied code, and a sparse table for
    /// O(1) range maxima over a trie node's code range.
    residuals: Vec<f32>,
    res_sparse: Vec<Vec<f32>>,
}

#[inline]
fn dist2(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        s += d * d;
    }
    s
}

#[inline]
fn fbits(x: f32) -> u32 {
    // Non-negative floats order like their bit patterns.
    x.to_bits()
}

impl PqIndex {
    /// Train M subspace codebooks with deterministic k-means and encode data.
    /// `data` is row-major, n * dim.
    pub fn build(data: &[f32], n: usize, dim: usize, m: usize, k: usize) -> PqIndex {
        assert_eq!(dim % m, 0);
        let dsub = dim / m;
        let bits = (k as f32).log2() as u32;
        assert_eq!(1 << bits, k, "k must be a power of two");
        let mut codebooks = vec![0f32; m * k * dsub];
        let sample_n = n.min(2048);

        for s in 0..m {
            // Gather the subspace sample.
            let mut sample = Vec::with_capacity(sample_n * dsub);
            for i in 0..sample_n {
                let row = &data[i * dim + s * dsub..i * dim + (s + 1) * dsub];
                sample.extend_from_slice(row);
            }
            // Deterministic init: evenly spaced rows of the sample.
            let mut cent = vec![0f32; k * dsub];
            for c in 0..k {
                let idx = c * sample_n / k;
                cent[c * dsub..(c + 1) * dsub]
                    .copy_from_slice(&sample[idx * dsub..(idx + 1) * dsub]);
            }
            let mut assign = vec![0u16; sample_n];
            for _ in 0..10 {
                // assign
                for i in 0..sample_n {
                    let mut best = f32::INFINITY;
                    let mut bc = 0u16;
                    for c in 0..k {
                        let d = dist2(
                            &sample[i * dsub..(i + 1) * dsub],
                            &cent[c * dsub..(c + 1) * dsub],
                        );
                        if d < best {
                            best = d;
                            bc = c as u16;
                        }
                    }
                    assign[i] = bc;
                }
                // update
                let mut sums = vec![0f32; k * dsub];
                let mut counts = vec![0u32; k];
                for i in 0..sample_n {
                    let c = assign[i] as usize;
                    counts[c] += 1;
                    for j in 0..dsub {
                        sums[c * dsub + j] += sample[i * dsub + j];
                    }
                }
                for c in 0..k {
                    if counts[c] > 0 {
                        for j in 0..dsub {
                            cent[c * dsub + j] = sums[c * dsub + j] / counts[c] as f32;
                        }
                    }
                }
            }
            codebooks[s * k * dsub..(s + 1) * k * dsub].copy_from_slice(&cent);
        }

        // Encode and measure the residual bound.
        let mut codes = vec![0u32; n * m];
        let mut residual_max = 0f32;
        let mut per_id_res = vec![0f32; n];
        for i in 0..n {
            let mut err = 0f32;
            for s in 0..m {
                let v = &data[i * dim + s * dsub..i * dim + (s + 1) * dsub];
                let mut best = f32::INFINITY;
                let mut bc = 0u32;
                for c in 0..k {
                    let d = dist2(v, &codebooks[s * k * dsub + c * dsub..s * k * dsub + (c + 1) * dsub]);
                    if d < best {
                        best = d;
                        bc = c as u32;
                    }
                }
                codes[i * m + s] = bc;
                err += best;
            }
            per_id_res[i] = err.sqrt();
            residual_max = residual_max.max(err.sqrt());
        }

        let mut map: HashMap<u128, Vec<u32>> = HashMap::new();
        for i in 0..n {
            let mut code = 0u128;
            for s in 0..m {
                code |= (codes[i * m + s] as u128) << (s as u32 * bits);
            }
            map.entry(code).or_default().push(i as u32);
        }
        let mut sorted_codes: Vec<u128> = map.keys().copied().collect();
        sorted_codes.sort_unstable();
        let postings: Vec<Vec<u32>> = sorted_codes.iter().map(|c| map.remove(c).unwrap()).collect();
        let mut residuals = vec![0f32; sorted_codes.len()];
        for (pi, ids) in postings.iter().enumerate() {
            for &id in ids {
                residuals[pi] = residuals[pi].max(per_id_res[id as usize]);
            }
        }
        let mut res_sparse = vec![residuals.clone()];
        let mut span = 1usize;
        while span * 2 <= residuals.len() {
            let prev = res_sparse.last().unwrap();
            let next: Vec<f32> = (0..prev.len() - span)
                .map(|i| prev[i].max(prev[i + span]))
                .collect();
            res_sparse.push(next);
            span *= 2;
        }

        PqIndex {
            dim,
            m,
            dsub,
            k,
            bits,
            codebooks,
            codes,
            n,
            residual_max,
            sorted_codes,
            postings,
            residuals,
            res_sparse,
        }
    }

    fn table(&self, q: &[f32]) -> Vec<f32> {
        let mut t = vec![0f32; self.m * self.k];
        for s in 0..self.m {
            let qs = &q[s * self.dsub..(s + 1) * self.dsub];
            for c in 0..self.k {
                t[s * self.k + c] = dist2(
                    qs,
                    &self.codebooks[s * self.k * self.dsub + c * self.dsub
                        ..s * self.k * self.dsub + (c + 1) * self.dsub],
                );
            }
        }
        t
    }

    #[inline]
    fn adc_from(&self, t: &[f32], code: u128) -> f32 {
        let mut s = 0.0f32;
        for l in 0..self.m {
            let c = ((code >> (l as u32 * self.bits)) & ((1 << self.bits) - 1)) as usize;
            s += t[l * self.k + c];
        }
        s
    }

    /// Exhaustive ADC over stored vectors (the baseline).
    pub fn query_exhaustive(&self, q: &[f32], k: usize) -> Vec<(u32, f32)> {
        let t = self.table(q);
        let mut all: Vec<(u32, f32)> = (0..self.n)
            .map(|i| {
                let mut code = 0u128;
                for s in 0..self.m {
                    code |= (self.codes[i * self.m + s] as u128) << (s as u32 * self.bits);
                }
                (i as u32, self.adc_from(&t, code))
            })
            .collect();
        all.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all
    }

    /// Best-first certified search over the codebook trie.
    pub fn query(&self, q: &[f32], k: usize, certify: bool) -> QueryResult {
        self.query_bounded(q, k, certify, usize::MAX)
    }

    /// As `query`, but stops after `max_evals` full-code evaluations and
    /// reports `certified = false` if the bound was not exhausted.
    pub fn query_bounded(&self, q: &[f32], k: usize, certify: bool, max_evals: usize) -> QueryResult {
        let (topk, cand, code_evals, certified, exhausted, threshold_sq) =
            self.search_bounded(q, k, certify, max_evals);
        QueryResult {
            topk,
            candidate_ids: cand.len(),
            code_evals,
            certified,
            exhausted,
            threshold_sq,
        }
    }

    fn search(&self, q: &[f32], k: usize, certify: bool) -> (Vec<(u32, f32)>, Vec<(u32, f32)>, usize, bool, bool, f32) {
        self.search_bounded(q, k, certify, usize::MAX)
    }

    /// Max residual over sorted-code range [lo, hi), O(1) after O(n log n) build.
    fn range_max_residual(&self, lo: u32, hi: u32) -> f32 {
        if lo >= hi || self.residuals.is_empty() {
            return 0.0;
        }
        let len = (hi - lo) as usize;
        let j = (usize::BITS - 1 - len.leading_zeros()) as usize;
        let span = 1usize << j;
        self.res_sparse[j][lo as usize].max(self.res_sparse[j][hi as usize - span])
    }

    fn search_bounded(&self, q: &[f32], k: usize, certify: bool, max_evals: usize) -> (Vec<(u32, f32)>, Vec<(u32, f32)>, usize, bool, bool, f32) {
        let t = self.table(q);
        // tail[s] = sum of per-subspace minima for subspaces below s.
        let mut tail = vec![0f32; self.m + 1];
        for s in 1..=self.m {
            let mut mn = f32::INFINITY;
            for c in 0..self.k {
                mn = mn.min(t[(s - 1) * self.k + c]);
            }
            tail[s] = tail[s - 1] + mn;
        }
        struct Item {
            lb: f32,
            level: u8,
            lo: u32,
            hi: u32,
            prefix: u128,
            partial: f32,
        }
        let mut stack: Vec<Item> = vec![Item {
            lb: 0.0,
            level: 0,
            lo: 0,
            hi: self.sorted_codes.len() as u32,
            prefix: 0,
            partial: 0.0,
        }];
        let mut top: BinaryHeap<(u32, u128)> = BinaryHeap::new();
        let mut evaluated: Vec<(f32, u32)> = Vec::new();
        let mut code_evals = 0usize;
        let mut exhausted = true;
        let mut kids: [(f32, u32, u32); 256] = [(0.0, 0, 0); 256];

        while let Some(it) = stack.pop() {
            if code_evals >= max_evals {
                exhausted = false;
                break;
            }
            let kth_sq = if top.len() < k { f32::INFINITY } else { f32::from_bits(top.peek().unwrap().0) };
            let kth = kth_sq.sqrt();
            if top.len() >= k {
                let eps = if certify { self.range_max_residual(it.lo, it.hi) } else { 0.0 };
                let limit = if certify { (kth + eps + self.residual_max).powi(2) } else { kth_sq };
                if it.lb > limit {
                    continue;
                }
            }
            if it.level as usize == self.m {
                code_evals += 1;
                evaluated.push((it.partial, it.lo));
                if top.len() < k {
                    top.push((fbits(it.partial), it.prefix));
                } else if fbits(it.partial) < top.peek().unwrap().0 {
                    top.pop();
                    top.push((fbits(it.partial), it.prefix));
                }
                continue;
            }
            let l = it.level as usize;
            // Trie levels run from the most significant code digit down, so a
            // node's code range stays contiguous in the sorted code array.
            let s = self.m - 1 - l;
            let shift = s as u32 * self.bits;
            let mask = (1u128 << self.bits) - 1;
            let mut nc = 0usize;
            let mut i = it.lo;
            while i < it.hi {
                let digit = ((self.sorted_codes[i as usize] >> shift) & mask) as usize;
                let mut j = i + 1;
                while j < it.hi && ((self.sorted_codes[j as usize] >> shift) & mask) as usize == digit {
                    j += 1;
                }
                let cp = it.partial + t[s * self.k + digit];
                kids[nc] = (cp + tail[s], i, j);
                nc += 1;
                i = j;
            }
            // Push in descending cost so the cheapest child is popped first.
            kids[..nc].sort_by(|a, b| b.0.total_cmp(&a.0));
            for z in 0..nc {
                let (lb, lo, hi) = kids[z];
                let digit = ((self.sorted_codes[lo as usize] >> shift) & mask) as usize;
                stack.push(Item {
                    lb,
                    level: it.level + 1,
                    lo,
                    hi,
                    prefix: it.prefix | ((digit as u128) << shift),
                    partial: it.partial + t[s * self.k + digit],
                });
            }
        }

        let kth_sq = if top.len() < k { f32::INFINITY } else { f32::from_bits(top.peek().unwrap().0) };
        let kth = kth_sq.sqrt();
        let threshold_sq = if certify { (kth + 2.0 * self.residual_max).powi(2) } else { kth_sq };
        let certified = certify && exhausted && top.len() >= k;
        let mut cand: Vec<(u32, f32)> = Vec::new();
        for &(adc, pi) in &evaluated {
            let eps = self.residuals[pi as usize];
            let ok = if certify { adc <= (kth + eps + self.residual_max).powi(2) } else { adc <= threshold_sq };
            if ok {
                for &id in &self.postings[pi as usize] {
                    cand.push((id, adc));
                }
            }
        }
        cand.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let topk: Vec<(u32, f32)> = cand.iter().take(k).cloned().collect();
        (topk, cand, code_evals, certified, exhausted, threshold_sq)
    }

    /// Candidate ids in the certified superset (or the exact vicinity when
    /// `certify` is false).
    pub fn candidates(&self, q: &[f32], k: usize, certify: bool) -> Vec<u32> {
        self.search(q, k, certify).1.into_iter().map(|x| x.0).collect()
    }

    pub fn bytes_per_vector(&self) -> f32 {
        (self.m as u32 * self.bits) as f32 / 8.0
    }

    pub fn index_bytes(&self) -> usize {
        self.codes.len() * 4 + self.codebooks.len() * 4
    }
}

#[cfg(test)]
impl PqIndex {
    pub fn table_for_test(&self, q: &[f32]) -> Vec<f32> {
        self.table(q)
    }
    pub fn adc_for_test(&self, t: &[f32], code: u128) -> f32 {
        self.adc_from(t, code)
    }
    pub fn lb_for_test(&self, t: &[f32], prefix_len: usize, prefix: u128) -> f32 {
        let mut partial = 0.0f32;
        for l in 0..prefix_len {
            let c = ((prefix >> (l as u32 * self.bits)) & ((1 << self.bits) - 1)) as usize;
            partial += t[l * self.k + c];
        }
        let mut sm = 0.0f32;
        for l in prefix_len..self.m {
            let mut mn = f32::INFINITY;
            for c in 0..self.k {
                mn = mn.min(t[l * self.k + c]);
            }
            sm += mn;
        }
        partial + sm
    }
    pub fn candidates_for_test(&self, q: &[f32], k: usize) -> Vec<u32> {
        self.candidates(q, k, true)
    }
}

#[derive(Debug, Clone)]
pub struct QueryResult {
    pub topk: Vec<(u32, f32)>,
    pub candidate_ids: usize,
    pub code_evals: usize,
    pub certified: bool,
    pub exhausted: bool,
    pub threshold_sq: f32,
}

/// Greedy rate allocation under a bit budget: give the next bit to the
/// subspace whose k-means distortion drops most per added bit. Deterministic.
pub fn allocate_bits(data: &[f32], n: usize, dim: usize, m: usize, total_bits: u32) -> Vec<u32> {
    let sample_n = n.min(512);
    let mut bits = vec![1u32; m];
    let mut dist = vec![0f32; m];
    for s in 0..m {
        dist[s] = subspace_distortion(data, sample_n, dim, m, s, 1 << bits[s]);
    }
    for _ in 0..total_bits - m as u32 {
        let mut best = 0usize;
        let mut best_gain = f32::NEG_INFINITY;
        for s in 0..m {
            if bits[s] >= 8 {
                continue;
            }
            let nd = subspace_distortion(data, sample_n, dim, m, s, 1 << (bits[s] + 1));
            let gain = (dist[s] - nd) / (1u32 << bits[s]) as f32;
            if gain > best_gain {
                best_gain = gain;
                best = s;
            }
        }
        bits[best] += 1;
        dist[best] = subspace_distortion(data, sample_n, dim, m, best, 1 << bits[best]);
    }
    bits
}

fn subspace_distortion(
    data: &[f32],
    sample_n: usize,
    dim: usize,
    m: usize,
    s: usize,
    k: usize,
) -> f32 {
    let dsub = dim / m;
    let mut cent = vec![0f32; k * dsub];
    for c in 0..k {
        let idx = c * sample_n / k;
        cent[c * dsub..(c + 1) * dsub]
            .copy_from_slice(&data[idx * dim + s * dsub..idx * dim + (s + 1) * dsub]);
    }
    let mut assign = vec![0usize; sample_n];
    for _ in 0..6 {
        for i in 0..sample_n {
            let v = &data[i * dim + s * dsub..i * dim + (s + 1) * dsub];
            let mut best = f32::INFINITY;
            for c in 0..k {
                let d = dist2(v, &cent[c * dsub..(c + 1) * dsub]);
                if d < best {
                    best = d;
                    assign[i] = c;
                }
            }
        }
        let mut sums = vec![0f32; k * dsub];
        let mut counts = vec![0u32; k];
        for i in 0..sample_n {
            let c = assign[i];
            counts[c] += 1;
            for j in 0..dsub {
                sums[c * dsub + j] += data[i * dim + s * dsub + j];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                for j in 0..dsub {
                    cent[c * dsub + j] = sums[c * dsub + j] / counts[c] as f32;
                }
            }
        }
    }
    let mut tot = 0f32;
    for i in 0..sample_n {
        let v = &data[i * dim + s * dsub..i * dim + (s + 1) * dsub];
        tot += dist2(v, &cent[assign[i] * dsub..(assign[i] + 1) * dsub]);
    }
    tot
}

#[cfg(test)]
mod tests;
