//! Small, dependency-free statistics used by the prototypes.
//! Everything here is deterministic except bootstrap, which takes an explicit seed.

use crate::rng::Rng;

pub fn ln_gamma(x: f64) -> f64 {
    // Lanczos approximation, g = 7, n = 9.
    const G: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * x).sin().ln() - ln_gamma(1.0 - x)
    } else {
        let x = x - 1.0;
        let mut a = G[0];
        let t = x + 7.5;
        for (i, g) in G.iter().enumerate().skip(1) {
            a += g / (x + i as f64);
        }
        0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
    }
}

pub fn ln_binom(n: u64, k: u64) -> f64 {
    ln_gamma((n + 1) as f64) - ln_gamma((k + 1) as f64) - ln_gamma((n - k + 1) as f64)
}

/// P(X <= k) for X ~ Binomial(n, p), summed in log space.
pub fn binom_cdf(n: u64, p: f64, k: u64) -> f64 {
    if k >= n {
        return 1.0;
    }
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return 0.0;
    }
    let logs: Vec<f64> = (0..=k)
        .map(|i| ln_binom(n, i) + (i as f64) * p.ln() + ((n - i) as f64) * (1.0 - p).ln())
        .collect();
    let max = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return 0.0;
    }
    let sum: f64 = logs.iter().map(|l| (l - max).exp()).sum();
    (max + sum.ln()).exp().min(1.0)
}

/// Exact two-sided McNemar p-value from discordant counts.
pub fn mcnemar_exact_p(b: u64, c: u64) -> f64 {
    let n = b + c;
    if n == 0 {
        return 1.0;
    }
    let lower = b.min(c);
    (2.0 * binom_cdf(n, 0.5, lower)).min(1.0)
}

/// Wilson score interval for a binomial proportion.
pub fn wilson(k: u64, n: u64, z: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n = n as f64;
    let p = k as f64 / n;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = z * ((p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt()) / denom;
    ((center - half).max(0.0), (center + half).min(1.0))
}

/// Clopper-Pearson exact interval by bisection on the binomial CDF.
pub fn clopper_pearson(k: u64, n: u64, alpha: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let lo = if k == 0 {
        0.0
    } else {
        let target = 1.0 - alpha / 2.0;
        let (mut a, mut b) = (0.0, 1.0);
        for _ in 0..100 {
            let m = 0.5 * (a + b);
            if binom_cdf(n, m, k - 1) > target {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    };
    let hi = if k == n {
        1.0
    } else {
        let target = alpha / 2.0;
        let (mut a, mut b) = (0.0, 1.0);
        for _ in 0..100 {
            let m = 0.5 * (a + b);
            if binom_cdf(n, m, k) > target {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    };
    (lo, hi)
}

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

pub fn variance(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return 0.0;
    }
    let m = mean(xs);
    xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (xs.len() - 1) as f64
}

/// Ordinary least squares for y = a + b x.
pub fn linreg(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    assert_eq!(xs.len(), ys.len());
    let mx = mean(xs);
    let my = mean(ys);
    let mut cov = 0.0;
    let mut var = 0.0;
    for (&x, &y) in xs.iter().zip(ys) {
        cov += (x - mx) * (y - my);
        var += (x - mx) * (x - mx);
    }
    let b = if var > 0.0 { cov / var } else { 0.0 };
    (my - b * mx, b)
}

/// Percentile bootstrap CI of a statistic. Deterministic for a given seed.
pub fn bootstrap_ci<F: Fn(&[f64]) -> f64>(
    data: &[f64],
    stat: F,
    reps: usize,
    seed: u64,
    alpha: f64,
) -> (f64, f64) {
    let mut rng = Rng::new(seed);
    let mut buf = Vec::with_capacity(data.len());
    let mut stats = Vec::with_capacity(reps);
    for _ in 0..reps {
        buf.clear();
        for _ in 0..data.len() {
            buf.push(data[rng.range_usize(data.len())]);
        }
        stats.push(stat(&buf));
    }
    stats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = stats[((alpha / 2.0) * reps as f64) as usize];
    let hi = stats[(((1.0 - alpha / 2.0) * reps as f64) as usize).min(reps - 1)];
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binomial_cdf_known_values() {
        assert!((binom_cdf(10, 0.5, 5) - 0.623_046_875).abs() < 1e-12);
        assert!((binom_cdf(10, 0.5, 9) - 0.999_023_437_5).abs() < 1e-12);
        assert_eq!(binom_cdf(10, 0.5, 10), 1.0);
        assert!((binom_cdf(4, 0.25, 0) - 0.316_406_25).abs() < 1e-12);
    }

    #[test]
    fn mcnemar_matches_exact_enumeration() {
        // b=5, c=0: 2 * (1/2)^5 = 1/16
        assert!((mcnemar_exact_p(5, 0) - 0.0625).abs() < 1e-12);
        assert!((mcnemar_exact_p(6, 0) - 0.03125).abs() < 1e-12);
        assert!((mcnemar_exact_p(0, 0) - 1.0).abs() < 1e-12);
        assert!((mcnemar_exact_p(10, 10) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn clopper_pearson_known_values() {
        let (lo, hi) = clopper_pearson(0, 10, 0.05);
        assert!(lo.abs() < 1e-12);
        assert!((hi - (1.0 - 0.025f64.powf(0.1))).abs() < 1e-9);
        let (lo, hi) = clopper_pearson(5, 10, 0.05);
        assert!((lo - 0.187_086).abs() < 1e-5, "{lo}");
        assert!((hi - 0.812_914).abs() < 1e-5, "{hi}");
    }

    #[test]
    fn wilson_known_values() {
        let (lo, hi) = wilson(50, 100, 1.959_964);
        assert!((lo - 0.403_831).abs() < 1e-5, "{lo}");
        assert!((hi - 0.596_169).abs() < 1e-5, "{hi}");
    }

    #[test]
    fn linreg_recovers_line() {
        let xs: Vec<f64> = (0..100).map(|i| i as f64 / 100.0).collect();
        let ys: Vec<f64> = xs.iter().map(|x| 2.0 + 3.0 * x).collect();
        let (a, b) = linreg(&xs, &ys);
        assert!((a - 2.0).abs() < 1e-9 && (b - 3.0).abs() < 1e-9);
    }
}
