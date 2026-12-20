//! Deterministic CPU benchmarks for cascade-alloc.
//!
//! Run from the crate root: `cargo run --release`.
//! Writes `results/bench.json` and `results/bench.md`.

use cascade_alloc::*;
use std::fmt::Write as _;
use std::fs;

fn rand_instance(rng: &mut Rng, m: usize, n: usize, unit_cost: bool) -> Instance {
    let mut views = Vec::new();
    for v in 0..n {
        let mut err = Vec::new();
        for _ in 0..m {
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

struct Stats {
    mean_ratio: f64,
    min_ratio: f64,
    exact: usize,
    total: usize,
}

fn ratio_stats(ratios: &[f64]) -> Stats {
    let mean_ratio = ratios.iter().sum::<f64>() / ratios.len() as f64;
    let min_ratio = ratios.iter().cloned().fold(f64::INFINITY, f64::min);
    let exact = ratios.iter().filter(|r| **r >= 1.0 - 1e-12).count();
    Stats { mean_ratio, min_ratio, exact, total: ratios.len() }
}

fn main() {
    let mut rng = Rng::new(2026);
    let mut out = String::new();
    let mut json = String::new();
    json.push_str("{\n");

    // B1: allocation policies vs exact optimum, heterogeneous costs.
    let mut pol: Vec<(&str, Vec<f64>, Vec<f64>, usize)> = vec![
        ("greedy_density", Vec::new(), Vec::new(), 0),
        ("greedy_gain", Vec::new(), Vec::new(), 0),
        ("uniform", Vec::new(), Vec::new(), 0),
        ("best_single", Vec::new(), Vec::new(), 0),
    ];
    for _ in 0..300 {
        let m = 2 + rng.below(4);
        let n = 4 + rng.below(7);
        let budget = 1 + rng.below(6) as u64;
        let inst = rand_instance(&mut rng, m, n, false);
        let o = inst.success_bound(&inst.dp_opt(budget));
        let allocs = [inst.greedy_density(budget), inst.greedy_gain(budget), inst.uniform(budget), inst.best_single(budget)];
        for (p, val) in pol.iter_mut().zip(allocs.iter()) {
            let v = inst.success_bound(val);
            p.1.push(o - v); // absolute gap
            if o > 0.1 {
                p.2.push(if o <= 1e-12 { 1.0 } else { v / o });
            }
            if v >= o - 1e-12 {
                p.3 += 1;
            }
        }
    }
    writeln!(out, "B1 allocation policy vs exact DP (300 random instances, m=2-5, n=4-10, budget 1-6, heterogeneous costs)").unwrap();
    writeln!(out, "  policy          mean_gap   mean_ratio(opt>0.1)  exact/300").unwrap();
    json.push_str("  \"b1_policies\": {");
    for (j, (name, gaps, ratios, exact)) in pol.iter().enumerate() {
        let mg = gaps.iter().sum::<f64>() / gaps.len() as f64;
        let mr = ratios.iter().sum::<f64>() / ratios.len().max(1) as f64;
        writeln!(out, "  {:<15} {:>8.4}   {:>17.4}   {:>3}", name, mg, mr, exact).unwrap();
        if j > 0 { json.push_str(", "); }
        write!(json, "\"{}\" : {{\"mean_gap\": {:.6}, \"mean_ratio\": {:.6}, \"exact\": {}}}", name, mg, mr, exact).unwrap();
    }
    json.push_str("},\n");

    // B2: unit costs. Separable views: greedy is exactly optimal (Lean theorem).
    let mut ratios_sep = Vec::new();
    let mut ratios_gen = Vec::new();
    let mut vacuous = 0usize;
    for _ in 0..300 {
        let m = 2 + rng.below(4);
        let n = 4 + rng.below(7);
        let budget = rng.below(n + 1) as u64;
        let mut views = Vec::new();
        for v in 0..n {
            let target = rng.below(m);
            let mut err = vec![None; m];
            err[target] = Some(0.05 + 0.9 * rng.unit());
            let name: &'static str = Box::leak(format!("s{v}").into_boxed_str());
            views.push(View { name, cost: 1, err });
        }
        let inst = Instance::new(m, views);
        let g = inst.success_bound(&inst.greedy_density(budget));
        let o = inst.success_bound(&inst.dp_opt(budget));
        ratios_sep.push(if o <= 1e-12 { 1.0 } else { g / o });
        let inst = rand_instance(&mut rng, m, n, true);
        let g = inst.success_bound(&inst.greedy_density(budget));
        let o = inst.success_bound(&inst.dp_opt(budget));
        if o < 0.0 { vacuous += 1; }
        if o > 1e-9 {
            ratios_gen.push(g / o);
        }
    }
    let s2 = ratio_stats(&ratios_sep);
    let s2g = ratio_stats(&ratios_gen);
    writeln!(out, "B2a unit costs, separable (Lean theorem greedy_optimal_unit): mean {:.6} min {:.6} exact {}/{}", s2.mean_ratio, s2.min_ratio, s2.exact, s2.total).unwrap();
    writeln!(out, "B2b unit costs, general: mean ratio {:.4} min {:.4}; no allocatable certificate (optimal bound < 0) in {}/300 instances", s2g.mean_ratio, s2g.min_ratio, vacuous).unwrap();
    writeln!(json, "  \"b2a_unit_separable\": {{\"mean_ratio\": {:.6}, \"min_ratio\": {:.6}, \"exact\": {}, \"total\": {}}},", s2.mean_ratio, s2.min_ratio, s2.exact, s2.total).unwrap();
    writeln!(json, "  \"b2b_unit_general\": {{\"mean_ratio\": {:.6}, \"min_ratio\": {:.6}, \"vacuous_at_empty\": {}}},", s2g.mean_ratio, s2g.min_ratio, vacuous).unwrap();

    // B3: Lagrangian stop validity. Greedy with threshold lambda; brute force says no
    // extension of the returned set improves f - lambda*cost.
    let mut violations = 0usize;
    let mut checks = 0usize;
    for _ in 0..200 {
        let m = 2 + rng.below(3);
        let n = 4 + rng.below(5);
        let inst = rand_instance(&mut rng, m, n, false);
        let lambda = 0.01 + 0.1 * rng.unit();
        // thresholded greedy
        let mut alloc: Alloc = Vec::new();
        let mut spent = 0u64;
        loop {
            let mut best: Option<(usize, f64)> = None;
            for v in 0..inst.n() {
                if alloc.contains(&v) {
                    continue;
                }
                let score = inst.marginal(&alloc, v) - lambda * inst.views[v].cost as f64;
                if score > 0.0 && (best.is_none() || score > best.unwrap().1) {
                    best = Some((v, score));
                }
            }
            match best {
                None => break,
                Some((v, _)) => {
                    spent += inst.views[v].cost;
                    alloc.push(v);
                }
            }
        }
        let base = inst.success_bound(&alloc) - lambda * spent as f64;
        for mask in 0u32..(1u32 << inst.n()) {
            let ext: Alloc = (0..inst.n()).filter(|v| mask >> v & 1 == 1).collect();
            if let Some(missing) = ext.iter().find(|v| !alloc.contains(v)) {
                let _ = missing;
                let cand: Alloc = alloc.iter().chain(ext.iter()).cloned().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
                let val = inst.success_bound(&cand) - lambda * inst.cost(&cand) as f64;
                checks += 1;
                if val > base + 1e-9 {
                    violations += 1;
                }
            }
        }
    }
    writeln!(out, "B3 stop rule (submodularity): extensions checked {}, Lagrangian violations {}", checks, violations).unwrap();
    writeln!(json, "  \"b3_stop\": {{\"extensions_checked\": {}, \"violations\": {}}},", checks, violations).unwrap();

    // B4: certificate tightness - exact independent success minus union bound.
    let mut slack_by_m = Vec::new();
    for m in 1..=6 {
        let mut total = 0.0f64;
        let mut worst = 0.0f64;
        let mut nonvacuous = 0usize;
        let trials = 100;
        for _ in 0..trials {
            let inst = rand_instance(&mut rng, m, 5, false);
            let alloc = inst.uniform(4);
            let mut exact = 1.0;
            for i in 0..m {
                exact *= 1.0 - inst.residual(&alloc, i);
            }
            let bound = inst.success_bound(&alloc);
            if bound < 0.0 {
                continue;
            }
            nonvacuous += 1;
            let slack = exact - bound;
            total += slack;
            worst = worst.max(slack);
        }
        let mean = if nonvacuous == 0 { 0.0 } else { total / nonvacuous as f64 };
        slack_by_m.push((m, mean, worst, nonvacuous));
    }
    writeln!(out, "B4 union-bound slack (exact - certified), by m, non-vacuous trials only:").unwrap();
    for (m, mean, worst, nv) in &slack_by_m {
        writeln!(out, "  m={} mean {:.4} worst {:.4} non-vacuous {}/100", m, mean, worst, nv).unwrap();
    }
    json.push_str("  \"b4_slack_by_m\": [");
    for (i, (m, mean, worst, nv)) in slack_by_m.iter().enumerate() {
        if i > 0 { json.push_str(", "); }
        write!(json, "{{\"m\": {}, \"mean\": {:.6}, \"worst\": {:.6}, \"non_vacuous\": {}}}", m, mean, worst, nv).unwrap();
    }
    json.push_str("],\n");

    // B5: real saved LME rows - the two-view admission table.
    let mut json_tail = String::new();
    let path = std::env::args().nth(1).unwrap_or_else(|| "../../../lme_llm_judge/per_case_pass1.csv".to_string());
    match fs::read_to_string(&path) {
        Ok(csv) => {
            let mut rows_local: Vec<(bool, bool, bool)> = Vec::new(); // (wrong, local accept, indep accept)
            let mut rows_indep: Vec<(bool, bool, bool)> = Vec::new();
            let mut n = 0usize;
            for line in csv.lines().skip(1) {
                let f: Vec<&str> = line.split(',').collect();
                if f.len() < 6 {
                    continue;
                }
                let indep = f[3].trim();
                let local = f[4].trim();
                let em = f[5].trim();
                if !matches!(indep, "yes" | "no") || !matches!(local, "yes" | "no") || !matches!(em, "0" | "1") {
                    continue;
                }
                let wrong = em == "0";
                let l = local == "yes";
                let i = indep == "yes";
                rows_local.push((wrong, l, i));
                rows_indep.push((wrong, i, l));
                n += 1;
            }
            let mut g = GateCounts::default();
            let mut g_rev = GateCounts::default();
            for &(wrong, a1, a2) in &rows_local {
                match (wrong, a1, a2) {
                    (true, true, true) => g.a += 1,
                    (true, true, false) => g.b += 1,
                    (false, true, true) => g.c += 1,
                    (false, true, false) => g.d += 1,
                    _ => {}
                }
            }
            for &(wrong, a1, a2) in &rows_indep {
                match (wrong, a1, a2) {
                    (true, true, true) => g_rev.a += 1,
                    (true, true, false) => g_rev.b += 1,
                    (false, true, true) => g_rev.c += 1,
                    (false, true, false) => g_rev.d += 1,
                    _ => {}
                }
            }
            let p_local = bootstrap_admit(&rows_local, 2000, 99);
            let p_indep = bootstrap_admit(&rows_indep, 2000, 99);
            writeln!(out, "B5 saved LME rows ({} labelled cases, target = EM correctness)", n).unwrap();
            writeln!(out, "  first=local judge: a,b,c,d = {},{},{},{}  admit={}  OR={:.3}  P(admit)={:.3}", g.a, g.b, g.c, g.d, g.admit(), g.error_odds_ratio(), p_local).unwrap();
            writeln!(out, "  first=indep judge: a,b,c,d = {},{},{},{}  admit={}  OR={:.3}  P(admit)={:.3}", g_rev.a, g_rev.b, g_rev.c, g_rev.d, g_rev.admit(), g_rev.error_odds_ratio(), p_indep).unwrap();
            writeln!(out, "  ad-bc local = {}  (positive dependence => LP underestimates)", g.a as i128 * g.d as i128 - g.b as i128 * g.c as i128).unwrap();
            writeln!(out, "  ad-bc indep = {}", g_rev.a as i128 * g_rev.d as i128 - g_rev.b as i128 * g_rev.c as i128).unwrap();
            writeln!(json_tail, "  \"b5_lme_admission\": {{\"n\": {}, \"local_first\": {{\"a\": {}, \"b\": {}, \"c\": {}, \"d\": {}, \"admit\": {}, \"odds_ratio\": {:.4}, \"p_admit_bootstrap\": {:.4}}}, \"indep_first\": {{\"a\": {}, \"b\": {}, \"c\": {}, \"d\": {}, \"admit\": {}, \"odds_ratio\": {:.4}, \"p_admit_bootstrap\": {:.4}}}}},", n, g.a, g.b, g.c, g.d, g.admit(), g.error_odds_ratio(), p_local, g_rev.a, g_rev.b, g_rev.c, g_rev.d, g_rev.admit(), g_rev.error_odds_ratio(), p_indep).unwrap();
        }
        Err(e) => {
            writeln!(out, "B5 skipped: cannot read {} ({})", path, e).unwrap();
            json_tail.push_str("  \"b5_lme_admission\": null,\n");
        }
    }
    json.push_str(&json_tail);
    if json.ends_with(",\n") {
        json.pop();
        json.pop();
        json.push('\n');
    }
    json.push_str("}\n");

    fs::create_dir_all("results").unwrap();
    fs::write("results/bench.md", &out).unwrap();
    fs::write("results/bench.json", &json).unwrap();
    print!("{out}");
    println!("\nwrote results/bench.md and results/bench.json");
}
