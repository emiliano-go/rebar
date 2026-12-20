//! JEASR: Judge-Error-Aware Significance Regions.
//!
//! Given two systems' observed paired outcomes and a judge confusion table,
//! propagate a per-item label-error bound into the McNemar p-value and emit a
//! three-way verdict (Guaranteed / Undetermined / Impossible).

use crate::stats::{clopper_pearson, mcnemar_exact_p};

#[derive(Clone, Copy, Debug, Default)]
pub struct PairTable {
    pub n: u64,
    pub b: u64,
    pub c: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Confusion {
    pub tp: u64,
    pub fn_: u64,
    pub tn: u64,
    pub fp: u64,
}

impl Confusion {
    pub fn total(&self) -> u64 {
        self.tp + self.fn_ + self.tn + self.fp
    }
    /// Per-class error bound from one-sided Clopper-Pearson limits.
    pub fn error_bound(&self, alpha: f64) -> f64 {
        let e = self.tp + self.fn_;
        let neg = self.tn + self.fp;
        let se_lo = if e == 0 { 0.0 } else { clopper_pearson(self.tp, e, alpha).0 };
        let sp_lo = if neg == 0 { 0.0 } else { clopper_pearson(self.tn, neg, alpha).0 };
        (1.0 - se_lo).max(1.0 - sp_lo)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Guaranteed,
    Undetermined,
    Impossible,
}

#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub p_min: f64,
    pub p_max: f64,
    pub verdict: Verdict,
    pub b_lo: u64,
    pub b_hi: u64,
    pub c_lo: u64,
    pub c_hi: u64,
}

impl Region {
    pub fn is_judge_limited(&self, alpha: f64) -> bool {
        // Would the verdict be Guaranteed if labels were error-free?
        let _ = alpha;
        self.b_lo != self.b_hi || self.c_lo != self.c_hi
    }
}

/// Sharp p-value interval over all true tables compatible with `f` label flips.
pub fn region(t: PairTable, flips: u64, alpha: f64) -> Region {
    let n = t.n;
    let b_lo = t.b.saturating_sub(flips);
    let b_hi = (t.b + flips).min(n);
    let c_lo = t.c.saturating_sub(flips);
    let c_hi = (t.c + flips).min(n);
    let (mut p_min, mut p_max) = (1.0f64, 0.0f64);
    for b in b_lo..=b_hi {
        for c in c_lo..=c_hi {
            if b + c > n {
                continue;
            }
            let p = mcnemar_exact_p(b, c);
            p_min = p_min.min(p);
            p_max = p_max.max(p);
        }
    }
    let verdict = if p_max <= alpha {
        Verdict::Guaranteed
    } else if p_min > alpha {
        Verdict::Impossible
    } else {
        Verdict::Undetermined
    };
    Region { p_min, p_max, verdict, b_lo, b_hi, c_lo, c_hi }
}

/// Minimal net win count for a Guaranteed verdict at this observed discordance
/// total and flip budget. There is no n-free floor: six net wins is only a
/// *necessary* condition at .05, and the requirement grows with n.
pub fn min_net_wins(n: u64, flips: u64) -> u64 {
    let mut k = n % 2;
    while k <= n {
        let b = (n + k) / 2;
        let c = (n - k) / 2;
        if region(PairTable { n, b, c }, flips, 0.05).verdict == Verdict::Guaranteed {
            return k;
        }
        k += 2;
    }
    n
}

/// Generate one paired benchmark with true labels, then judge them.
pub fn synth_pair(
    n: u64,
    p1: f64,
    p2: f64,
    corr_gain: f64,
    se: f64,
    sp: f64,
    seed: u64,
) -> (PairTable, u64, u64) {
    use crate::rng::Rng;
    let mut rng = Rng::new(seed);
    let (mut b, mut c) = (0u64, 0u64);
    let (mut jb, mut jc) = (0u64, 0u64);
    for _ in 0..n {
        let y1 = rng.bernoulli(p1);
        let p2_i = if y1 { (p2 + corr_gain).min(1.0) } else { p2 };
        let y2 = rng.bernoulli(p2_i);
        if y2 && !y1 {
            b += 1;
        }
        if y1 && !y2 {
            c += 1;
        }
        let j1 = if y1 { rng.bernoulli(se) } else { rng.bernoulli(1.0 - sp) };
        let j2 = if y2 { rng.bernoulli(se) } else { rng.bernoulli(1.0 - sp) };
        if j2 && !j1 {
            jb += 1;
        }
        if j1 && !j2 {
            jc += 1;
        }
    }
    (PairTable { n, b: jb, c: jc }, b, c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_free_six_item_rule() {
        // Five net wins cannot be significant; that is the six-item rule.
        assert_eq!(region(PairTable { n: 100, b: 5, c: 0 }, 0, 0.05).verdict, Verdict::Impossible);
        assert_eq!(region(PairTable { n: 100, b: 6, c: 0 }, 0, 0.05).verdict, Verdict::Guaranteed);
        assert_eq!(region(PairTable { n: 100, b: 0, c: 0 }, 0, 0.05).verdict, Verdict::Impossible);
        // Six net wins is not sufficient in general.
        assert_eq!(region(PairTable { n: 100, b: 53, c: 47 }, 0, 0.05).verdict, Verdict::Impossible);
    }

    #[test]
    fn judge_error_can_downgrade() {
        let r = region(PairTable { n: 100, b: 10, c: 0 }, 8, 0.05);
        assert_eq!(r.verdict, Verdict::Undetermined, "{r:?}");
        assert!(r.p_min < 0.05 && r.p_max > 0.05);
    }

    #[test]
    fn true_p_is_inside_region() {
        for seed in 0..40u64 {
            let (t, b, c) = synth_pair(300, 0.5, 0.5, 0.1, 0.85, 0.9, seed + 1);
            let r = region(t, 20, 0.05);
            let truth = mcnemar_exact_p(b, c);
            assert!(r.p_min <= truth + 1e-12 && truth <= r.p_max + 1e-12, "seed {seed} {truth} {r:?}");
        }
    }

    #[test]
    fn net_win_floor_is_sufficient() {
        for f in [0u64, 3, 10] {
            let n = 400u64;
            let k = min_net_wins(n, f);
            let r = region(PairTable { n, b: (n + k) / 2, c: (n - k) / 2 }, f, 0.05);
            assert_eq!(r.verdict, Verdict::Guaranteed, "f={f} k={k} {r:?}");
        }
    }
}
