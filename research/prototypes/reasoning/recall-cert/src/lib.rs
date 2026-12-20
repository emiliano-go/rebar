//! recall-cert - certifying candidate-pool recall with a dependence-aware
//! capture-recapture audit.
//!
//! Setup
//! -----
//! A candidate pool is the union of captures by `k` heterogeneous views over an
//! unknown set of gold items. Two-view capture tables give
//!
//! `a = captured by both, b = only view 1, c = only view 2, d = captured by neither`,
//!
//! with `N = a + b + c + d`. The Lincoln-Petersen estimate is `n1*n2/a`, which is
//! exactly `N` when the views are independent across items. The *sign* of the bias is
//! controlled by the determinant `a*d - b*c`:
//!
//! `a*d >= b*c  <=>  a*N >= n1*n2  <=>  Lincoln-Petersen underestimates N`.
//!
//! `d` is unobservable from the pool. A uniform audit of a fraction `q` of the
//! universe observes a binomial number `X` of the `d` shared misses, so
//! `d_hat = X/q` is design-unbiased, and only then is the sign test computable.
//!
//! Simulation model: each item has a latent detectability `u`; view `j` captures it
//! with probability `sigmoid(alpha*u + beta_j)`. `alpha = 0` is the independent,
//! homogeneous world; `alpha > 0` induces heterogeneity *and* positive dependence
//! with a single parameter.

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
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Capture table over a universe of size `N`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
}

impl Table {
    pub fn n(&self) -> u64 {
        self.a + self.b + self.c + self.d
    }
    pub fn n1(&self) -> u64 {
        self.a + self.b
    }
    pub fn n2(&self) -> u64 {
        self.a + self.c
    }
    pub fn captured(&self) -> u64 {
        self.a + self.b + self.c
    }
    /// Lincoln-Petersen estimate (infinity when the overlap is zero).
    pub fn lp(&self) -> f64 {
        if self.a == 0 {
            f64::INFINITY
        } else {
            self.n1() as f64 * self.n2() as f64 / self.a as f64
        }
    }
    /// Chapman's bias-corrected estimate.
    pub fn chapman(&self) -> f64 {
        ((self.n1() + 1) as f64 * (self.n2() + 1) as f64) / (self.a + 1) as f64 - 1.0
    }
    /// Determinant of the 2x2 table: positive means non-negative dependence.
    pub fn det(&self) -> i64 {
        self.a as i64 * self.d as i64 - self.b as i64 * self.c as i64
    }
    /// Does Lincoln-Petersen underestimate the true N, given the full table?
    pub fn lp_underestimates(&self) -> bool {
        self.det() >= 0
    }
    /// Recall of the union of views, given an estimate of N.
    pub fn recall_at(&self, n_est: f64) -> f64 {
        if n_est <= 0.0 {
            0.0
        } else {
            self.captured() as f64 / n_est
        }
    }
}

/// Sigmoid.
pub fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// One simulated pool: N items, two views, alpha = detectability dispersion.
pub fn simulate(rng: &mut Rng, n: usize, alpha: f64, beta1: f64, beta2: f64) -> Table {
    let mut t = Table::default();
    for _ in 0..n {
        // latent detectability, uniform(-1, 1)
        let u = 2.0 * rng.unit() - 1.0;
        let p1 = sigmoid(alpha * u + beta1);
        let p2 = sigmoid(alpha * u + beta2);
        let c1 = rng.unit() < p1;
        let c2 = rng.unit() < p2;
        match (c1, c2) {
            (true, true) => t.a += 1,
            (true, false) => t.b += 1,
            (false, true) => t.c += 1,
            (false, false) => t.d += 1,
        }
    }
    t
}

/// Audit a uniform fraction `q` of the universe: returns the number of shared misses seen.
pub fn audit_shared_misses(rng: &mut Rng, d: u64, q: f64) -> u64 {
    let mut seen = 0;
    for _ in 0..d {
        if rng.unit() < q {
            seen += 1;
        }
    }
    seen
}

/// Wilson-type two-sided interval for a binomial count `N` observed through a
/// sampling fraction `q` (duality with the Wilson score interval for the proportion).
/// Returns `(low, high)`.
pub fn count_interval(x: u64, q: f64, z: f64) -> (f64, f64) {
    let x = x as f64;
    let z2 = z * z;
    let center = x + z2 / 2.0;
    let half = z * (x * (1.0 - q) + z2 / 4.0).sqrt();
    ((center - half) / q, (center + half) / q)
}

/// A summary of one replication.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rep {
    pub n_true: f64,
    pub lp: f64,
    pub chapman: f64,
    pub d_hat: f64,
    pub audit_n: f64,
    pub audit_lo: f64,
    pub audit_hi: f64,
    /// Sign test with the audited d: does LP underestimate?
    pub sign_audited: bool,
    /// Sign test with the (unavailable) true d.
    pub sign_true: bool,
}

pub fn replicate(rng: &mut Rng, n: usize, alpha: f64, beta1: f64, beta2: f64, q: f64) -> Rep {
    let t = simulate(rng, n, alpha, beta1, beta2);
    let x = audit_shared_misses(rng, t.d, q);
    let d_hat = x as f64 / q;
    let (lo, hi) = count_interval(x, q, 1.96);
    let audit_n = t.captured() as f64 + d_hat;
    let sign_audited = {
        let det = t.a as f64 * d_hat - t.b as f64 * t.c as f64;
        det >= 0.0
    };
    Rep {
        n_true: t.n() as f64,
        lp: t.lp(),
        chapman: t.chapman(),
        d_hat,
        audit_n,
        audit_lo: t.captured() as f64 + lo,
        audit_hi: t.captured() as f64 + hi,
        sign_audited,
        sign_true: t.lp_underestimates(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lp_direction_is_the_determinant() {
        let mut rng = Rng::new(3);
        for _ in 0..2000 {
            let t = Table { a: rng.next_u64() % 40, b: rng.next_u64() % 40, c: rng.next_u64() % 40, d: rng.next_u64() % 40 };
            if t.a == 0 {
                continue;
            }
            // a*N >= n1*n2  <=>  a*d >= b*c
            let lhs = t.a as u128 * t.n() as u128;
            let rhs = t.n1() as u128 * t.n2() as u128;
            assert_eq!(lhs >= rhs, t.det() >= 0);
        }
    }

    #[test]
    fn audit_is_unbiased_for_d() {
        let mut rng = Rng::new(5);
        let (d, q, reps) = (200u64, 0.1, 4000);
        let mean: f64 = (0..reps).map(|_| audit_shared_misses(&mut rng, d, q) as f64 / q).sum::<f64>() / reps as f64;
        assert!((mean - d as f64).abs() < 5.0, "mean {mean} vs d {d}");
    }

    #[test]
    fn homogeneous_world_is_nearly_unbiased() {
        let mut rng = Rng::new(9);
        let mut sum = 0.0;
        let reps = 400;
        let n = 500;
        for _ in 0..reps {
            let t = simulate(&mut rng, n, 0.0, -0.4, -0.4);
            if t.a > 0 {
                sum += t.lp();
            }
        }
        let mean = sum / reps as f64;
        assert!((mean - n as f64).abs() < 0.12 * n as f64, "mean {mean} vs N {n}");
    }

    #[test]
    fn heterogeneity_biases_lp_down() {
        let mut rng = Rng::new(11);
        let mut sum = 0.0;
        let reps = 400;
        let n = 500;
        let mut hits = 0;
        for _ in 0..reps {
            let t = simulate(&mut rng, n, 3.0, -0.4, -0.4);
            if t.a > 0 {
                sum += t.lp();
                if t.lp_underestimates() {
                    hits += 1;
                }
            }
        }
        let mean = sum / reps as f64;
        assert!(mean < 0.9 * n as f64, "LP should be biased low, mean {mean}");
        assert!(hits as f64 / reps as f64 > 0.9, "sign should indicate underestimation, {hits}/{reps}");
    }

    #[test]
    fn audit_interval_covers() {
        let mut rng = Rng::new(13);
        let (n, q, reps) = (1000usize, 0.05, 600);
        let mut cover = 0;
        for _ in 0..reps {
            let r = replicate(&mut rng, n, 2.0, -0.3, -0.3, q);
            // The interval is for d; captured + d = N, so it covers N exactly when it covers d.
            if r.audit_lo <= r.n_true && r.n_true <= r.audit_hi {
                cover += 1;
            }
        }
        // With x ~ Bin(d, q) the interval covers d with ~95%; here we check N, which the
        // interval targets because captured is known exactly. Allow generous slack.
        assert!(cover as f64 / reps as f64 > 0.80, "coverage {cover}/{reps}");
    }
}
