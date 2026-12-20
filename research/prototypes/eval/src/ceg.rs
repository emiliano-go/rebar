//! CEG: Conformalized Escalation Gain.
//!
//! A two-model cascade is routed by a one-sided conformal lower bound on the
//! signed gain G = quality(large) - quality(small). Exchangeability of
//! calibration and test requests gives P(G >= L) >= 1 - alpha; the prototypes
//! measure coverage and the realized gain of the induced policy.

use crate::rng::Rng;
use crate::stats::linreg;

#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub x: f64,
    pub small: bool,
    pub large: bool,
}

impl Row {
    pub fn gain(&self) -> f64 {
        self.large as i32 as f64 - self.small as i32 as f64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    /// Escalation is increasingly useful with x.
    Helpful,
    /// Escalation helps early and hurts late: E[G|x] crosses zero.
    HarmHeavy,
}

pub fn synth(n: usize, seed: u64, regime: Regime) -> Vec<Row> {
    let mut rng = Rng::new(seed);
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let x = rng.uniform();
        let (small, p_l) = match regime {
            Regime::Helpful => {
                let p_s = 0.35 + 0.10 * x;
                let small = rng.bernoulli(p_s);
                let p_l = if small { 0.70 + 0.20 * x } else { 0.20 + 0.50 * x };
                (small, p_l)
            }
            Regime::HarmHeavy => {
                let small = rng.bernoulli(0.5);
                let p_l = if small { 0.10 + 0.90 * x } else { 0.20 + 0.60 * x };
                (small, p_l)
            }
        };
        let large = rng.bernoulli(p_l);
        rows.push(Row { x, small, large });
    }
    rows
}

/// Analytic expected gain per x, for the oracle and for regret accounting.
pub fn oracle_gain(x: f64, regime: Regime) -> f64 {
    match regime {
        Regime::Helpful => {
            let p_s = 0.35 + 0.10 * x;
            let when_right = 0.70 + 0.20 * x;
            let when_wrong = 0.20 + 0.50 * x;
            p_s * (when_right - 1.0) + (1.0 - p_s) * when_wrong
        }
        Regime::HarmHeavy => {
            let when_right = 0.10 + 0.90 * x;
            let when_wrong = 0.20 + 0.60 * x;
            0.5 * (when_right - 1.0) + 0.5 * when_wrong
        }
    }
}

/// The conformal quantile: the ceil((n+1)(1-alpha))-th smallest score.
pub fn conformal_quantile(mut scores: Vec<f64>, alpha: f64) -> f64 {
    assert!(!scores.is_empty());
    scores.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = scores.len() as f64;
    let rank = ((n + 1.0) * (1.0 - alpha)).ceil() as usize;
    let idx = rank.saturating_sub(1).min(scores.len() - 1);
    scores[idx]
}

#[derive(Clone, Debug)]
pub struct Policy {
    pub a: f64,
    pub b: f64,
    pub q: f64,
    pub alpha: f64,
    pub margin: f64,
}

impl Policy {
    pub fn lower(&self, x: f64) -> f64 {
        self.a + self.b * x - self.q
    }
    pub fn escalate(&self, x: f64) -> bool {
        self.lower(x) > self.margin
    }
}

/// Fit on a calibration split and return the certified policy.
pub fn fit(cal: &[Row], alpha: f64, margin: f64) -> Policy {
    let xs: Vec<f64> = cal.iter().map(|r| r.x).collect();
    let gains: Vec<f64> = cal.iter().map(|r| r.gain()).collect();
    let (a, b) = linreg(&xs, &gains);
    let scores: Vec<f64> = cal
        .iter()
        .map(|r| (a + b * r.x - r.gain()).max(0.0))
        .collect();
    let q = conformal_quantile(scores, alpha);
    Policy { a, b, q, alpha, margin }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub escalation_rate: f64,
    pub mean_gain: f64,
    pub mean_gain_escalated: f64,
    pub negative_escalations: f64,
    pub coverage: f64,
    pub regret: f64,
}

/// Evaluate a router given by a predicate on test rows.
pub fn evaluate<F: Fn(&Row) -> bool>(
    test: &[Row],
    regime: Regime,
    escalate: F,
    lower: Option<&dyn Fn(&Row) -> f64>,
) -> Report {
    let n = test.len() as f64;
    let mut rep = Report::default();
    let mut escalated = 0.0;
    let mut gain_sum = 0.0;
    let mut gain_esc = 0.0;
    let mut neg = 0.0;
    let mut covered = 0.0;
    let mut regret = 0.0;
    for r in test {
        let g = r.gain();
        let eg = oracle_gain(r.x, regime);
        let e = escalate(r);
        if e {
            gain_sum += g;
            escalated += 1.0;
            gain_esc += g;
            if g < 0.0 {
                neg += 1.0;
            }
        }
        if let Some(l) = lower {
            if g >= l(r) {
                covered += 1.0;
            }
        }
        regret += eg.max(0.0) - if e { eg } else { 0.0 };
    }
    rep.escalation_rate = escalated / n;
    rep.mean_gain = gain_sum / n;
    rep.mean_gain_escalated = if escalated > 0.0 { gain_esc / escalated } else { 0.0 };
    rep.negative_escalations = if escalated > 0.0 { neg / escalated } else { 0.0 };
    rep.coverage = covered / n;
    rep.regret = regret / n;
    rep
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conformal_quantile_rank() {
        let s: Vec<f64> = (1..=99).map(|i| i as f64).collect();
        assert_eq!(conformal_quantile(s.clone(), 0.1), 90.0);
        assert_eq!(conformal_quantile(s, 0.5), 50.0);
    }

    #[test]
    fn coverage_is_at_least_nominal_across_seeds() {
        for seed in 0..8u64 {
            let rows = synth(1200, seed + 1, Regime::Helpful);
            let (cal, test) = rows.split_at(600);
            let pol = fit(cal, 0.1, 0.0);
            let rep = evaluate(
                test,
                Regime::Helpful,
                |r| pol.escalate(r.x),
                Some(&|r: &Row| pol.lower(r.x)),
            );
            assert!(rep.coverage >= 0.88, "seed {seed} coverage {}", rep.coverage);
        }
    }

    #[test]
    fn harm_heavy_ceg_beats_matched_random_escalation() {
        let rows = synth(4000, 42, Regime::HarmHeavy);
        let (cal, test) = rows.split_at(2000);
        let pol = fit(cal, 0.3, 0.0);
        let ceg = evaluate(&test, Regime::HarmHeavy, |r| pol.escalate(r.x), None);
        let mean_g = test.iter().map(|r| r.gain()).sum::<f64>() / test.len() as f64;
        let random_gain = ceg.escalation_rate * mean_g;
        // CEG escalates where the certified gain is positive; a matched-rate
        // random router inherits the (negative) population mean.
        assert!(
            ceg.mean_gain > random_gain,
            "ceg {} random {}",
            ceg.mean_gain,
            random_gain
        );
    }
}
