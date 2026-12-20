//! Deterministic CPU benchmarks for CEG, ECC, JEASR and RSPI.
//! Run: cargo run --release --bin bench

use judge_eval_lab::ceg::{self, Regime};
use judge_eval_lab::ecc::{self, Tier};
use judge_eval_lab::jeasr::{self, Confusion, PairTable, Verdict};
use judge_eval_lab::rspi::{self, Stratum};

fn ceg_bench() {
    println!("== CEG: conformalized escalation gain ==");
    println!("regime      alpha  esc%   meanG   G|esc   neg|esc  cover  regret  |  point meanG  oracle meanG");
    for regime in [Regime::Helpful, Regime::HarmHeavy] {
        let rows = ceg::synth(4000, 7, regime);
        let (cal, test) = rows.split_at(2000);
        for alpha in [0.05, 0.1, 0.2, 0.3] {
            let pol = ceg::fit(cal, alpha, 0.0);
            let c = ceg::evaluate(test, regime, |r| pol.escalate(r.x), Some(&|r| pol.lower(r.x)));
            let pt = ceg::evaluate(test, regime, |r| pol.a + pol.b * r.x > 0.0, None);
            let or = ceg::evaluate(test, regime, |r| ceg::oracle_gain(r.x, regime) > 0.0, None);
            println!(
                "{regime:?}  {alpha:.2}  {:5.1}  {:+.3}  {:+.3}  {:5.1}  {:.3}  {:.3}  |  {:+.3}     {:+.3}",
                c.escalation_rate * 100.0,
                c.mean_gain,
                c.mean_gain_escalated,
                c.negative_escalations * 100.0,
                c.coverage,
                c.regret,
                pt.mean_gain,
                or.mean_gain
            );
        }
    }
    // Coverage across seeds at alpha=.1 (target >= .9).
    let mut cov = Vec::new();
    for seed in 0..20u64 {
        let rows = ceg::synth(1200, seed + 1, Regime::Helpful);
        let (cal, test) = rows.split_at(600);
        let pol = ceg::fit(cal, 0.1, 0.0);
        cov.push(ceg::evaluate(test, Regime::Helpful, |r| pol.escalate(r.x), Some(&|r| pol.lower(r.x))).coverage);
    }
    let mean = cov.iter().sum::<f64>() / cov.len() as f64;
    println!("coverage alpha=.1 over 20 seeds: mean {mean:.3} min {:.3} (nominal .900)", cov.iter().cloned().fold(1.0, f64::min));
}

fn ecc_bench() {
    println!("\n== ECC: equivalence-class certification ==");
    let rows = ecc::synth(1200, 5);
    let (audit_rows, deploy) = rows.split_at(500);
    for alpha in [0.05, 0.10] {
    let la = ecc::audit(audit_rows, alpha);
    println!("-- alpha {alpha:.2}");
    println!("tier             accepted  false  CP-UCB  certified");
    for t in &la.tiers {
        println!("{:16} {:8} {:6} {:7.3}  {}", t.tier.name(), t.accepted, t.false_accepts, t.ucb, t.certified);
    }
    println!("certified tiers: {}  residual: {}/{}", la.certified_upto, la.residual, la.total);

    let cert_upto = la.certified_upto;
    let mut covered = 0usize;
    let mut fa = 0usize;
    let mut residual = 0usize;
    for r in deploy {
        match ecc::certify(&r.gold, &r.pred) {
            Some(v) if (v.tier as usize) < cert_upto => {
                covered += 1;
                if !r.equivalent {
                    fa += 1;
                }
            }
            Some(_) => residual += 1,
            None => residual += 1,
        }
    }
    let (ja, jfa, jcalls) = ecc::judge_only(deploy, 0.8, 0.9, 3);
    println!(
        "deploy: certified {covered}/{} ({:.1}%) FA {fa} | judge-only accepted {ja} FA {jfa} calls {jcalls} | judge calls saved {:.1}%",
        deploy.len(),
        100.0 * covered as f64 / deploy.len() as f64,
        100.0 * (1.0 - covered as f64 / jcalls as f64)
    );
    println!("deploy residual (uncertified): {residual}");
    let _ = Tier::T0;
    }
}

fn jeasr_bench() {
    println!("\n== JEASR: judge-error-aware significance regions ==");
    println!("obs(b,c)  flips  p_min   p_max   verdict       truth   contains");
    for (b, c, f) in [(10u64, 2u64, 0u64), (10, 2, 8), (10, 2, 20), (30, 10, 10), (30, 10, 40), (6, 0, 5)] {
        let r = jeasr::region(PairTable { n: 300, b, c }, f, 0.05);
        let truth = judge_eval_lab::stats::mcnemar_exact_p(b, c);
        println!(
            "({b:3},{c:3})  {f:5}  {:.4}  {:.4}  {:12?}  {:.4}  {}",
            r.p_min, r.p_max, r.verdict, truth,
            r.p_min <= truth + 1e-12 && truth <= r.p_max + 1e-12
        );
    }
    println!("\nverdict shares over 200 synthetic benchmarks (n=300, true p1=p2=.5, gain corr .1, judge se .85 sp .90):");
    let conf = Confusion { tp: 170, fn_: 30, tn: 180, fp: 20 };
    let e = conf.error_bound(0.05);
    let flips = (2.0 * e * 300.0).ceil() as u64;
    let (mut g, mut u, mut i, mut down) = (0, 0, 0, 0);
    for seed in 0..200u64 {
        let (t, _b, _c) = jeasr::synth_pair(300, 0.5, 0.5, 0.1, 0.85, 0.9, seed + 1);
        let r0 = jeasr::region(t, 0, 0.05);
        let r1 = jeasr::region(t, flips, 0.05);
        match r1.verdict {
            Verdict::Guaranteed => g += 1,
            Verdict::Undetermined => u += 1,
            Verdict::Impossible => i += 1,
        }
        if r0.verdict == Verdict::Guaranteed && r1.verdict != Verdict::Guaranteed {
            down += 1;
        }
    }
    println!("judge error bound e={e:.3}, flips={flips}: Guaranteed {g}  Undetermined {u}  Impossible {i}  downgraded-from-Guaranteed {down}");
    let k = jeasr::min_net_wins(300, flips);
    println!("observed net wins needed for a Guaranteed verdict: {k} (error-free floor: 6)");

    println!("\ncrossover: a true per-item effect delta gains on judge error 2e; net effect = (delta - 2e) n");
    for delta in [0.02f64, 0.05, 0.10] {
        for e in [0.01f64, 0.02, 0.05] {
            let slope = delta - 2.0 * e;
            if slope > 0.0 {
                let n_star = (6.0 / slope).ceil();
                print!("delta={delta:.2} e={e:.2}: n*={n_star:5.0}   ");
            } else {
                print!("delta={delta:.2} e={e:.2}: unresolvable   ");
            }
        }
        println!();
    }
}

fn rspi_bench() {
    println!("\n== RSPI: reachability-stratified partial identification ==");
    let (n, p_clean, p_dirty) = (400u64, 0.55f64, 0.90f64);
    let d = 60u64;
    let passes = (p_clean * (n - d) as f64 + p_dirty * d as f64).round() as u64;
    let iv = rspi::identify(n, passes, d);
    println!("N={n} P={passes} D={d}: interval [{:.3}, {:.3}] width {:.3} (true clean {p_clean:.2})", iv.lo, iv.hi, iv.width());
    let candidate = rspi::identify(n, passes + 8, d);
    println!("candidate +8 passes: [{:.3}, {:.3}]; certified improvement? {}", candidate.lo, candidate.hi, candidate.lo > iv.hi);
    let baseline = rspi::identify(n, passes - 20, d);
    println!("baseline -20 passes: [{:.3}, {:.3}]; certified improvement? {}", baseline.lo, baseline.hi, iv.lo > baseline.hi);

    let detector_hits = 42u64; // recall .7 of 60
    let d_ucb = ((detector_hits as f64) * 1.3).ceil().min(n as f64) as u64;
    let iv_det = rspi::identify(n, passes, d_ucb);
    println!("detector hits {detector_hits} -> D<= {d_ucb}: [{:.3}, {:.3}] width {:.3}", iv_det.lo, iv_det.hi, iv_det.width());

    let strata = [
        Stratum { n: 200, passes: (0.55f64 * 190.0 + 0.9 * 10.0).round() as u64, contaminated_ub: 10 },
        Stratum { n: 150, passes: (0.55f64 * 120.0 + 0.9 * 30.0).round() as u64, contaminated_ub: 30 },
        Stratum { n: 50, passes: (0.55f64 * 25.0 + 0.9 * 25.0).round() as u64, contaminated_ub: 25 },
    ];
    let pooled = rspi::identify(strata.iter().map(|s| s.n).sum(), strata.iter().map(|s| s.passes).sum(), strata.iter().map(|s| s.contaminated_ub).sum());
    let strat = rspi::identify_strata(&strata);
    println!("pooled [{:.3}, {:.3}] w {:.3}  stratified [{:.3}, {:.3}] w {:.3}", pooled.lo, pooled.hi, pooled.width(), strat.lo, strat.hi, strat.width());
}

fn main() {
    ceg_bench();
    ecc_bench();
    jeasr_bench();
    rspi_bench();
}
