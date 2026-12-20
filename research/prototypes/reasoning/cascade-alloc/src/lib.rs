//! cascade-alloc - obligation-typed certified allocation (OTCA) and verifier admission.
//!
//! Model
//! -----
//! A question induces `m` typed obligations. A *view* is a deterministic check (an organ,
//! a judge, a reader) that can testify about a subset of obligations. Running view `v`
//! costs `c_v` and, if it passes obligation `i`, multiplies the residual failure mass of
//! `i` by its false-accept rate `e[v][i]`.
//!
//! Under conditional independence of a view's errors given the obligation's true state,
//! the residual mass of obligation `i` after allocating the set `A` is
//! `r_i(A) = prod_{v in A} e[v][i]`, and the probability that every obligation is
//! discharged is at least `1 - sum_i r_i(A)` (union bound). The certified value
//! `f(A) = 1 - sum_i exp(-w_i(A))`, with `w_i(A) = sum_{v in A} ln(1/e[v][i])`, is
//! monotone submodular, which is what the allocation and stopping rules exploit.
//!
//! Admission: given a calibration table for two views over the same items,
//!   a = wrong and both accept, b = wrong and only view 1 accepts,
//!   c = correct and both accept, d = correct and only view 1 accepts,
//! gating on "both accept" improves precision over "view 1 accepts" iff `a*d < b*c`.
//!
//! Everything here is std-only and deterministic (fixed-seed splitmix64).

/// Deterministic RNG (splitmix64).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as usize
        }
    }
}

/// One check that can testify about some obligations.
#[derive(Clone, Debug)]
pub struct View {
    pub name: &'static str,
    pub cost: u64,
    /// `err[i]` is the false-accept rate of this view on obligation `i`; `None` = cannot testify.
    pub err: Vec<Option<f64>>,
}

/// An allocation instance: obligations plus available views.
#[derive(Clone, Debug)]
pub struct Instance {
    pub m: usize,
    pub views: Vec<View>,
}

/// Allocation = a set of view indices (each view at most once; repeating a deterministic
/// view adds no information).
pub type Alloc = Vec<usize>;

impl Instance {
    pub fn new(m: usize, views: Vec<View>) -> Self {
        for v in &views {
            assert_eq!(v.err.len(), m, "view {} has wrong arity", v.name);
            assert!(v.cost > 0);
            for e in v.err.iter().flatten() {
                assert!(*e > 0.0 && *e <= 1.0, "error must be in (0, 1]");
            }
        }
        Instance { m, views }
    }

    pub fn n(&self) -> usize {
        self.views.len()
    }

    pub fn cost(&self, alloc: &Alloc) -> u64 {
        alloc.iter().map(|&v| self.views[v].cost).sum()
    }

    /// Log-evidence accumulated for obligation `i`.
    pub fn log_evidence(&self, alloc: &Alloc, i: usize) -> f64 {
        alloc
            .iter()
            .filter_map(|&v| self.views[v].err[i])
            .map(|e| (1.0 / e).ln())
            .sum()
    }

    /// Residual failure mass of obligation `i` under the independence model.
    pub fn residual(&self, alloc: &Alloc, i: usize) -> f64 {
        let mut r = 1.0f64;
        for &v in alloc {
            if let Some(e) = self.views[v].err[i] {
                r *= e;
            }
        }
        r
    }

    /// Certified lower bound on the probability that all obligations are discharged.
    /// Not clipped: it is vacuously true when negative, and keeping the submodular
    /// function unclipped is what the allocation guarantees are stated about.
    pub fn success_bound(&self, alloc: &Alloc) -> f64 {
        let mut fail = 0.0;
        for i in 0..self.m {
            fail += self.residual(alloc, i);
        }
        1.0 - fail
    }

    /// Marginal certified gain of adding view `v` to `alloc`.
    pub fn marginal(&self, alloc: &Alloc, v: usize) -> f64 {
        let mut delta = 0.0;
        for i in 0..self.m {
            if self.views[v].err[i].is_some() {
                delta += self.residual(alloc, i) * (1.0 - self.views[v].err[i].unwrap());
            }
        }
        delta
    }

    /// Greedy by marginal gain per unit cost, stopping when nothing is affordable.
    pub fn greedy_density(&self, budget: u64) -> Alloc {
        self.greedy(budget, |inst, a, v| inst.marginal(a, v) / inst.views[v].cost as f64)
    }

    /// Greedy by raw marginal gain (cost-blind), stopping when nothing is affordable.
    pub fn greedy_gain(&self, budget: u64) -> Alloc {
        self.greedy(budget, |inst, a, v| inst.marginal(a, v))
    }

    fn greedy<F: Fn(&Instance, &Alloc, usize) -> f64>(&self, budget: u64, key: F) -> Alloc {
        let mut alloc: Alloc = Vec::new();
        let mut spent = 0u64;
        loop {
            let mut best: Option<(usize, f64)> = None;
            for v in 0..self.n() {
                if alloc.contains(&v) || spent + self.views[v].cost > budget {
                    continue;
                }
                let k = key(self, &alloc, v);
                if k <= 0.0 {
                    continue;
                }
                match best {
                    None => best = Some((v, k)),
                    Some((bv, bk)) if k > bk || (k == bk && v < bv) => best = Some((v, k)),
                    _ => {}
                }
            }
            match best {
                None => break,
                Some((v, _)) => {
                    spent += self.views[v].cost;
                    alloc.push(v);
                }
            }
        }
        alloc
    }

    /// Cheapest-first pass (a stand-in for "run everything you can afford, in index order").
    pub fn uniform(&self, budget: u64) -> Alloc {
        let mut alloc = Vec::new();
        let mut spent = 0;
        for v in 0..self.n() {
            if spent + self.views[v].cost <= budget {
                spent += self.views[v].cost;
                alloc.push(v);
            }
        }
        alloc
    }

    /// Best single view under the budget.
    pub fn best_single(&self, budget: u64) -> Alloc {
        let mut best: Option<(usize, f64)> = None;
        for v in 0..self.n() {
            if self.views[v].cost > budget {
                continue;
            }
            let s = self.success_bound(&vec![v]);
            match best {
                None => best = Some((v, s)),
                Some((bv, bs)) if s > bs || (s == bs && v < bv) => best = Some((v, s)),
                _ => {}
            }
        }
        best.map(|(v, _)| vec![v]).unwrap_or_default()
    }

    /// Exact optimum by subset enumeration (small instances only).
    pub fn dp_opt(&self, budget: u64) -> Alloc {
        assert!(self.n() <= 20, "dp_opt enumerates 2^n subsets");
        let mut best: Alloc = Vec::new();
        let mut best_val = self.success_bound(&best);
        for mask in 0u32..(1u32 << self.n()) {
            let alloc: Alloc = (0..self.n()).filter(|v| mask >> v & 1 == 1).collect();
            if self.cost(&alloc) > budget {
                continue;
            }
            let val = self.success_bound(&alloc);
            if val > best_val + 1e-12 {
                best_val = val;
                best = alloc;
            }
        }
        best
    }
}

/// 2x2 calibration table for two views over the same items.
/// a = wrong & both accept, b = wrong & only first accepts,
/// c = correct & both accept, d = correct & only first accepts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GateCounts {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
}

impl GateCounts {
    /// `a*d < b*c`: gating on the second view's acceptance improves precision.
    pub fn admit(&self) -> bool {
        (self.a as u128) * (self.d as u128) < (self.b as u128) * (self.c as u128)
    }
    /// Precision of the first view alone, as a fraction.
    pub fn p_wrong_first(&self) -> f64 {
        let n = self.a + self.b + self.c + self.d;
        if n == 0 {
            0.0
        } else {
            (self.a + self.b) as f64 / n as f64
        }
    }
    /// Precision of the gate "both accept", as a fraction.
    pub fn p_wrong_gate(&self) -> f64 {
        let n = self.a + self.c;
        if n == 0 {
            0.0
        } else {
            self.a as f64 / n as f64
        }
    }
    /// Error odds ratio (a/c) / (b/d); > 1 means the second view's rejections are enriched in errors.
    pub fn error_odds_ratio(&self) -> f64 {
        let num = self.a as f64 * self.d as f64;
        let den = self.b as f64 * self.c as f64;
        if den == 0.0 {
            f64::INFINITY
        } else {
            num / den
        }
    }
}

/// Deterministic bootstrap of `admit` over rows (wrong, accept1, accept2).
/// Returns the fraction of resamples with a*d < b*c.
pub fn bootstrap_admit(rows: &[(bool, bool, bool)], iters: usize, seed: u64) -> f64 {
    if rows.is_empty() {
        return 0.0;
    }
    let mut rng = Rng::new(seed);
    let mut hits = 0usize;
    for _ in 0..iters {
        let mut g = GateCounts::default();
        for _ in 0..rows.len() {
            let (wrong, a1, a2) = rows[rng.below(rows.len())];
            match (wrong, a1, a2) {
                (true, true, true) => g.a += 1,
                (true, true, false) => g.b += 1,
                (false, true, true) => g.c += 1,
                (false, true, false) => g.d += 1,
                _ => {}
            }
        }
        if g.admit() {
            hits += 1;
        }
    }
    hits as f64 / iters as f64
}

/// "N-hat is below N iff the capture table is positively dependent": the integer form.
/// For a two-view capture table over a universe of size N with overlap a, singles b and c,
/// and shared misses d, `a*d >= b*c` implies `a*N >= (a+b)*(a+c)`.
pub fn lp_underestimates(a: u64, b: u64, c: u64, d: u64) -> bool {
    let n = a + b + c + d;
    (a as u128) * (n as u128) >= ((a + b) as u128) * ((a + c) as u128)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_instance(rng: &mut Rng, m: usize, n: usize, unit_cost: bool) -> Instance {
        let mut views = Vec::new();
        for v in 0..n {
            let mut err = Vec::new();
            for _ in 0..m {
                // 80% chance of covering an obligation; errors in [0.05, 0.9]
                if rng.unit() < 0.8 {
                    err.push(Some(0.05 + 0.85 * rng.unit()));
                } else {
                    err.push(None);
                }
            }
            let name: &'static str = Box::leak(format!("v{v}").into_boxed_str());
            views.push(View { name, cost: if unit_cost { 1 } else { 1 + rng.below(3) as u64 }, err });
        }
        Instance::new(m, views)
    }

    fn rand_separable(rng: &mut Rng, m: usize, n: usize) -> Instance {
        let mut views = Vec::new();
        for v in 0..n {
            let target = rng.below(m);
            let mut err = vec![None; m];
            err[target] = Some(0.05 + 0.9 * rng.unit());
            let name: &'static str = Box::leak(format!("s{v}").into_boxed_str());
            views.push(View { name, cost: 1, err });
        }
        Instance::new(m, views)
    }

    #[test]
    fn greedy_matches_optimum_under_unit_costs_separable() {
        // Theorem shape proved in Lean: when each view testifies about one obligation and
        // costs are equal, per-obligation marginals are non-increasing, so greedy picks the
        // top-k marginals and is exactly optimal.
        let mut rng = Rng::new(7);
        for _ in 0..500 {
            let m = 1 + rng.below(4);
            let n = 1 + rng.below(9);
            let k = rng.below(n + 1) as u64;
            let inst = rand_separable(&mut rng, m, n);
            let g = inst.greedy_density(k);
            let o = inst.dp_opt(k);
            let (gv, ov) = (inst.success_bound(&g), inst.success_bound(&o));
            assert!(gv >= ov - 1e-12, "greedy {gv} < opt {ov} m={m} n={n} k={k}");
        }
    }

    #[test]
    fn admission_is_the_cross_product() {
        let mut rng = Rng::new(11);
        for _ in 0..500 {
            let g = GateCounts { a: rng.below(20) as u64, b: rng.below(20) as u64, c: rng.below(20) as u64, d: rng.below(20) as u64 };
            if g.c == 0 || g.d == 0 || g.a + g.c == 0 || g.a + g.b + g.c + g.d == 0 {
                continue;
            }
            // with positive denominators, the gate is better iff its precision is lower
            assert_eq!(g.admit(), g.p_wrong_gate() < g.p_wrong_first());
        }
    }

    #[test]
    fn lp_direction_matches_cross_product() {
        let mut rng = Rng::new(13);
        for _ in 0..1000 {
            let (a, b, c, d) = (rng.below(30) as u64, rng.below(30) as u64, rng.below(30) as u64, rng.below(30) as u64);
            if a == 0 {
                continue;
            }
            let pos_dep = a * d >= b * c;
            assert_eq!(pos_dep, lp_underestimates(a, b, c, d), "a={a} b={b} c={c} d={d}");
        }
    }

    #[test]
    fn success_bound_is_a_lower_bound_on_exact_independent_success() {
        // Exact success under independence between obligations:
        // prod_i (1 - r_i) >= 1 - sum_i r_i = success_bound.
        let mut rng = Rng::new(17);
        for _ in 0..200 {
            let m = 1 + rng.below(4);
            let n = 1 + rng.below(6);
            let inst = rand_instance(&mut rng, m, n, false);
            let alloc = inst.uniform(3);
            let mut exact = 1.0;
            for i in 0..m {
                exact *= 1.0 - inst.residual(&alloc, i);
            }
            assert!(inst.success_bound(&alloc) <= exact + 1e-12);
        }
    }

    #[test]
    fn budget_is_respected() {
        let mut rng = Rng::new(19);
        for _ in 0..100 {
            let inst = rand_instance(&mut rng, 3, 8, false);
            let b = rng.below(8) as u64;
            for a in [inst.greedy_density(b), inst.greedy_gain(b), inst.uniform(b), inst.best_single(b)] {
                assert!(inst.cost(&a) <= b);
            }
        }
    }
}
