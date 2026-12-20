//! RSPI: Reachability-Stratified Partial Identification.
//!
//! With `D` items possibly contaminated and `P` observed passes among `N`, the
//! clean-population accuracy is sharply identified by
//! [(P-D)/(N-D), P/(N-D)]. Strata with their own contamination bounds intersect
//! the identified set under a shared-clean-accuracy assumption.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval {
    pub lo: f64,
    pub hi: f64,
}

impl Interval {
    pub fn width(&self) -> f64 {
        self.hi - self.lo
    }
    pub fn contains(&self, x: f64) -> bool {
        self.lo - 1e-12 <= x && x <= self.hi + 1e-12
    }
    pub fn disjoint(&self, other: &Interval) -> bool {
        self.hi < other.lo || other.hi < self.lo
    }
}

pub fn identify(n: u64, passes: u64, contaminated_ub: u64) -> Interval {
    if n == 0 {
        return Interval { lo: 0.0, hi: 1.0 };
    }
    let d = contaminated_ub.min(n);
    let c = n - d;
    if c == 0 {
        return Interval { lo: 0.0, hi: 1.0 };
    }
    let lo = passes.saturating_sub(d) as f64 / c as f64;
    let hi = passes as f64 / c as f64;
    Interval { lo: lo.clamp(0.0, 1.0), hi: hi.clamp(0.0, 1.0) }
}

pub fn intersect(intervals: &[Interval]) -> Interval {
    let mut out = Interval { lo: 0.0, hi: 1.0 };
    for i in intervals {
        out.lo = out.lo.max(i.lo);
        out.hi = out.hi.min(i.hi);
    }
    if out.lo > out.hi {
        // Inconsistent strata: the shared-clean-accuracy assumption is false.
        return Interval { lo: out.lo, hi: out.hi };
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct Stratum {
    pub n: u64,
    pub passes: u64,
    pub contaminated_ub: u64,
}

pub fn identify_strata(strata: &[Stratum]) -> Interval {
    let ivs: Vec<Interval> = strata.iter().map(|s| identify(s.n, s.passes, s.contaminated_ub)).collect();
    intersect(&ivs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn interval_is_sharp_and_contains_truth() {
        let mut rng = Rng::new(3);
        for _ in 0..500 {
            let n = 50 + rng.range_usize(200) as u64;
            let d = rng.range_usize(n as usize / 3) as u64;
            let p_clean = rng.uniform();
            let p_dirty = rng.uniform();
            let passes_clean = (0..(n - d)).filter(|_| rng.bernoulli(p_clean)).count() as u64;
            let passes_dirty = (0..d).filter(|_| rng.bernoulli(p_dirty)).count() as u64;
            let iv = identify(n, passes_clean + passes_dirty, d);
            let realized = passes_clean as f64 / (n - d) as f64;
            assert!(iv.contains(realized), "{iv:?} {realized}");
        }
    }

    #[test]
    fn endpoints_are_attained() {
        // N=100, P=50, D=20: all 20 contaminated fail -> clean 50/80; all pass -> 30/80.
        let iv = identify(100, 50, 20);
        assert!((iv.lo - 30.0 / 80.0).abs() < 1e-12);
        assert!((iv.hi - 50.0 / 80.0).abs() < 1e-12);
    }
}
