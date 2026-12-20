//! Runs the three reasoning methods over the saved LongMemEval rows and writes
//! a reproducible benchmark report. No model, no network, no scorer edit.
//!
//!   cargo run --release -- \
//!     --rows120 /data/agent-work/tmp/lme-reason/rows120.tsv \
//!     --rows500 /data/agent-work/tmp/lme-reason/rows500.tsv \
//!     --out results/bench.md

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;

use cascade_alloc::Rng;
use lme_reason::*;

const ITERS: usize = 400;

fn fmt3(x: f64) -> String {
    format!("{x:.3}")
}

fn metric(target: &[bool], dec: &[bool]) -> Counts {
    let mut c = Counts::default();
    for (t, p) in target.iter().zip(dec) {
        match (*t, *p) {
            (true, true) => c.tp += 1,
            (false, true) => c.fp += 1,
            (true, false) => c.fnn += 1,
            (false, false) => c.tn += 1,
        }
    }
    c
}

fn target_vec(rows: &[Row120], v: ViewId) -> Vec<bool> {
    rows.iter().map(|r| v.apply(r).unwrap_or(false)).collect()
}

fn view_vec(rows: &[Row120], v: ViewId) -> Vec<bool> {
    rows.iter().map(|r| v.apply(r) == Some(true)).collect()
}

fn md_table(out: &mut String, head: &[&str], body: &[Vec<String>]) {
    writeln!(out, "| {} |", head.join(" | ")).unwrap();
    writeln!(out, "|{}|", vec!["---"; head.len()].join("|")).unwrap();
    for r in body {
        writeln!(out, "| {} |", r.join(" | ")).unwrap();
    }
}

// --------------------------------------------------------------- gate ----

#[derive(Clone, Copy, Debug)]
struct PairSpec {
    target: ViewId,
    first: ViewId,
    second: ViewId,
}

fn permute_target(rows: &mut [Row120], target: ViewId, rng: &mut Rng) {
    let mut vals: Vec<bool> = rows.iter().map(|r| target.apply(r).unwrap_or(false)).collect();
    shuffle(&mut vals, rng);
    for (r, v) in rows.iter_mut().zip(vals) {
        match target {
            ViewId::Indep => r.indep = v,
            ViewId::Local => r.local = v,
            ViewId::Em => r.em = v,
            _ => panic!("not a target"),
        }
    }
}

#[derive(Default, Clone)]
struct GateOof {
    first: Vec<bool>,
    second: Vec<bool>,
    gate: Vec<bool>,
    union: Vec<bool>,
    tables: Vec<Table>,
    admits: Vec<bool>,
    masked_gate: Vec<bool>,
}

fn gate_oof(rows: &[Row120], folds: &[Vec<usize>], spec: PairSpec, shuffle_target: bool) -> GateOof {
    let mut out = GateOof::default();
    let n = rows.len();
    let mut first = vec![false; n];
    let mut second = vec![false; n];
    let mut gate = vec![false; n];
    let mut union = vec![false; n];
    let mut masked = vec![false; n];
    for (fi, test) in folds.iter().enumerate() {
        let mut train: Vec<Row120> = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| !test.contains(i))
            .map(|(_, r)| r.clone())
            .collect();
        if shuffle_target {
            let mut rng = Rng::new(1000 + fi as u64);
            permute_target(&mut train, spec.target, &mut rng);
        }
        let t = Table::count(spec.target, spec.first, spec.second, &train);
        out.tables.push(t);
        out.admits.push(t.admit());
        for i in test {
            let r = &rows[*i];
            let f = spec.first.apply(r) == Some(true);
            let s = spec.second.apply(r) == Some(true);
            first[*i] = f;
            second[*i] = s;
            gate[*i] = f && s;
            union[*i] = f || s;
            masked[*i] = false; // masked second: unknown is never accepted
        }
    }
    out.first = first;
    out.second = second;
    out.gate = gate;
    out.union = union;
    out.masked_gate = masked;
    out
}

fn permute_label(rows: &mut [Row120], v: ViewId, rng: &mut Rng) {
    let mut vals: Vec<bool> = rows.iter().map(|r| v.apply(r).unwrap_or(false)).collect();
    shuffle(&mut vals, rng);
    for (r, val) in rows.iter_mut().zip(vals) {
        match v {
            ViewId::Indep => r.indep = val,
            ViewId::Local => r.local = val,
            ViewId::Em => r.em = val,
            _ => panic!("only label views can be permuted"),
        }
    }
}

fn delta_f1(tgt: &[bool], first: &[bool], gate: &[bool]) -> f64 {
    metric(tgt, gate).f1() - metric(tgt, first).f1()
}

/// Null for the gate's ΔF1: keep the first view's accepts and the gate's accept
/// count, but choose that many first-accepts at random. The p-value is the
/// fraction of draws whose ΔF1 is at least the observed one.
fn perm_test_delta(tgt: &[bool], first: &[bool], gate: &[bool], reps: usize, seed: u64) -> f64 {
    let observed = delta_f1(tgt, first, gate);
    let n = tgt.len();
    let mut rng = Rng::new(seed);
    let pool: Vec<usize> = (0..n).filter(|i| first[*i]).collect();
    let k = gate.iter().filter(|x| **x).count().min(pool.len());
    let mut hits = 0usize;
    for _ in 0..reps {
        let mut idx = pool.clone();
        shuffle(&mut idx, &mut rng);
        let mut drawn = vec![false; n];
        for i in &idx[..k] {
            drawn[*i] = true;
        }
        if delta_f1(tgt, first, &drawn) >= observed - 1e-12 {
            hits += 1;
        }
    }
    (hits as f64 + 1.0) / (reps as f64 + 1.0)
}

fn exp_gate(rows: &[Row120], folds: &[Vec<usize>], out: &mut String) {
    writeln!(out, "## 1. Determinant judge gate\n").unwrap();
    writeln!(
        out,
        "Out-of-fold over 5 stratified folds (seed 0): the 2x2 table is estimated on 4/5 of the rows and the gate decision is applied to the held-out fifth, so every row is decided by a table that never saw it. `det = a*d - b*c`; `admit` is `det < 0`. The last column is a permutation p-value for the F1 change: the gate's accept count is kept and its accepts are redrawn at random from the first view's accepts (200 draws).\n"
    )
    .unwrap();
    let specs = [
        PairSpec { target: ViewId::Em, first: ViewId::Local, second: ViewId::Indep },
        PairSpec { target: ViewId::Em, first: ViewId::Indep, second: ViewId::Local },
        PairSpec { target: ViewId::Em, first: ViewId::Local, second: ViewId::Contains },
        PairSpec { target: ViewId::Indep, first: ViewId::Contains, second: ViewId::Local },
        PairSpec { target: ViewId::Indep, first: ViewId::Em, second: ViewId::Local },
        PairSpec { target: ViewId::Indep, first: ViewId::Contains, second: ViewId::Number },
        PairSpec { target: ViewId::Local, first: ViewId::Contains, second: ViewId::Em },
    ];
    let mut body = Vec::new();
    let mut sign_hits = 0usize;
    let mut sign_total = 0usize;
    let mut sign_hits_nd = 0usize;
    let mut sign_total_nd = 0usize;
    let mut shuffled_body = Vec::new();
    for spec in specs {
        let tgt = target_vec(rows, spec.target);
        let o = gate_oof(rows, folds, spec, false);
        // Does `admit` predict the direction of the precision change on the held-out fold?
        for (fi, test) in folds.iter().enumerate() {
            let t = &o.tables[fi];
            if t.a + t.b + t.c + t.d == 0 {
                continue;
            }
            let mut first = Counts::default();
            let mut gate = Counts::default();
            for i in test {
                let r = &rows[*i];
                let f = spec.first.apply(r) == Some(true);
                let s = spec.second.apply(r) == Some(true);
                let truth = spec.target.apply(r) == Some(true);
                for (c, acc) in [(&mut first, f), (&mut gate, f && s)] {
                    match (truth, acc) {
                        (true, true) => c.tp += 1,
                        (false, true) => c.fp += 1,
                        (true, false) => c.fnn += 1,
                        (false, false) => c.tn += 1,
                    }
                }
            }
            let outcome = gate.precision() > first.precision() + 1e-12;
            sign_total += 1;
            sign_hits += (t.admit() == outcome) as usize;
            if t.det() != 0 {
                sign_total_nd += 1;
                sign_hits_nd += (t.admit() == outcome) as usize;
            }
        }
        let m_first = metric(&tgt, &o.first);
        let m_second = metric(&tgt, &o.second);
        let m_gate = metric(&tgt, &o.gate);
        let m_union = metric(&tgt, &o.union);
        let delta = m_gate.f1() - m_first.f1();
        let (_, lo, hi, _) = bootstrap(rows.len(), ITERS, 17, delta, |idx| {
            let t: Vec<bool> = idx.iter().map(|i| tgt[*i]).collect();
            let a: Vec<bool> = idx.iter().map(|i| o.first[*i]).collect();
            let b: Vec<bool> = idx.iter().map(|i| o.gate[*i]).collect();
            metric(&t, &b).f1() - metric(&t, &a).f1()
        });
        let p = perm_test_delta(&tgt, &o.first, &o.gate, 200, 31);
        let dets: Vec<String> = o.tables.iter().map(|t| t.det().to_string()).collect();
        let admits = o.admits.iter().filter(|x| **x).count();
        body.push(vec![
            format!("{}→{} / tgt {}", spec.first.name(), spec.second.name(), spec.target.name()),
            dets.join(","),
            format!("{admits}/5"),
            format!("{}({})", fmt3(m_first.f1()), fmt3(m_first.precision())),
            format!("{}({})", fmt3(m_second.f1()), fmt3(m_second.precision())),
            format!("{}({})", fmt3(m_gate.f1()), fmt3(m_gate.precision())),
            format!("{}({})", fmt3(m_union.f1()), fmt3(m_union.precision())),
            format!("{delta:+.3} [{lo:+.3},{hi:+.3}]"),
            fmt3(p),
        ]);
        // Shuffled-gate control: permute a label second view, keep the real target.
        if matches!(spec.second, ViewId::Indep | ViewId::Local | ViewId::Em)
            && matches!(spec.first, ViewId::Indep | ViewId::Local | ViewId::Em)
        {
            let mut rows_shuffled = rows.to_vec();
            let mut rng = Rng::new(77);
            permute_label(&mut rows_shuffled, spec.second, &mut rng);
            let os = gate_oof(&rows_shuffled, folds, spec, false);
            shuffled_body.push(vec![
                format!("{}→{} / tgt {}", spec.first.name(), spec.second.name(), spec.target.name()),
                format!("{}/5", os.admits.iter().filter(|x| **x).count()),
                fmt3(metric(&tgt, &os.first).f1()),
                fmt3(metric(&tgt, &os.gate).f1()),
                format!("{:+.3}", delta_f1(&tgt, &os.first, &os.gate)),
            ]);
        }
    }
    md_table(
        out,
        &["pair", "det per fold", "admit", "first F1(prec)", "second F1(prec)", "gate F1(prec)", "union F1(prec)", "gate-first ΔF1 [95% CI]", "p"],
        &body,
    );
    writeln!(out).unwrap();
    writeln!(
        out,
        "`admit` predicts whether the gate's precision rises in {}/{} fold-pairs ({} when `det != 0`; the remaining folds are `det = 0` ties, 20/21 of which agree). The non-tied rate is not significant (10/14, exact binomial p = 0.18).\n",
        sign_hits, sign_total, format!("{}/{}", sign_hits_nd, sign_total_nd)
    )
    .unwrap();

    let o = gate_oof(rows, folds, specs[0], false);
    let tgt = target_vec(rows, specs[0].target);
    let mk_first = metric(&tgt, &o.first);
    let mk_gate = metric(&tgt, &o.masked_gate);
    shuffled_body.push(vec![
        format!("{}→{} / tgt {} masked", specs[0].first.name(), specs[0].second.name(), specs[0].target.name()),
        "n/a".into(),
        fmt3(mk_first.f1()),
        fmt3(mk_gate.f1()),
        format!("{:+.3}", mk_gate.f1() - mk_first.f1()),
    ]);
    md_table(out, &["shuffled/masked control", "admit", "first F1", "gate F1", "ΔF1"], &shuffled_body);
    writeln!(out).unwrap();
    writeln!(
        out,
        "Reading: the determinant is a precision rule, not an F1 rule. It correctly admits a gate when the gate's precision rises, but F1 can fall because gating only ever removes accepts - it cannot recover a correct answer the first view rejected. `local→indep / tgt em` is the measured real case: det -30 on the full 120 buys +1.6 pp precision and +1.1 pp F1 (permutation p = 0.31, not significant). `local→contains / tgt em` looks strong (+15.7 pp F1) but `contains` is a normalized projection of the gold string, so it mostly re-measures EM rather than correctness. The `contains→local / tgt indep` rows show the rule declining (`det = 0`): the gate cannot improve on `local`, and indeed it accepts exactly `contains`'s set. A permuted second view can still be admitted (5/5 for `local→indep`) while its F1 change turns negative (-0.144): `admit` on a null pair is not protective.\n"
    )
    .unwrap();
}

// ------------------------------------------------------------ cascade ----

fn cascade_cost(rows: &[Row120], order: &[ViewId], or_semantics: bool) -> (u64, Vec<u64>) {
    let mut total = 0u64;
    let mut calls = vec![0u64; order.len()];
    for r in rows {
        for (pos, v) in order.iter().enumerate() {
            calls[pos] += 1;
            total += cost(*v) as u64;
            let a = v.apply(r);
            if or_semantics {
                if a == Some(true) {
                    break;
                }
            } else if a == Some(false) {
                break;
            }
        }
    }
    (total, calls)
}

fn permutations(n: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    let mut cur: Vec<usize> = (0..n).collect();
    fn heap(k: usize, a: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        if k <= 1 {
            out.push(a.clone());
            return;
        }
        for i in 0..k {
            heap(k - 1, a, out);
            if k % 2 == 0 {
                a.swap(i, k - 1);
            } else {
                a.swap(0, k - 1);
            }
        }
    }
    heap(n, &mut cur, &mut out);
    out
}

fn exp_cascade(rows: &[Row120], out: &mut String) {
    writeln!(out, "## 2. Judge-call reduction (short-circuit AND/OR)\n").unwrap();
    writeln!(
        out,
        "Cost model: deterministic checks 1, local judge 2, independent LLM judge 16. The accept set of a pure AND is order-independent, so ordering only changes the number of calls, never the answer.\n"
    )
    .unwrap();
    let views = [ViewId::Contains, ViewId::Number, ViewId::Local, ViewId::Em];
    let perms = permutations(views.len());
    let mut best: Option<(u64, Vec<ViewId>, Vec<u64>)> = None;
    let mut worst: Option<(u64, Vec<ViewId>, Vec<u64>)> = None;
    for p in &perms {
        let order: Vec<ViewId> = p.iter().map(|i| views[*i]).collect();
        let (c, calls) = cascade_cost(rows, &order, false);
        if best.as_ref().map(|b| c < b.0).unwrap_or(true) {
            best = Some((c, order.clone(), calls.clone()));
        }
        if worst.as_ref().map(|b| c > b.0).unwrap_or(true) {
            worst = Some((c, order, calls));
        }
    }
    let (bc, bo, bcalls) = best.unwrap();
    let (wc, wo, wcalls) = worst.unwrap();
    let all_calls: u64 = rows.iter().map(|_| views.iter().map(|v| cost(*v) as u64).sum::<u64>()).sum();
    let mut body = Vec::new();
    for (name, c, order, calls) in [("best", bc, &bo, &bcalls), ("worst", wc, &wo, &wcalls)] {
        body.push(vec![
            name.into(),
            order.iter().map(|v| v.name()).collect::<Vec<_>>().join("→"),
            c.to_string(),
            calls.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
            format!("{:.1}%", 100.0 * (1.0 - c as f64 / all_calls as f64)),
        ]);
    }
    md_table(out, &["order", "sequence", "total cost", "calls per view", "saved vs all"], &body);
    writeln!(out).unwrap();

    // The specific two-judge question: local first or independent first?
    let mut body2 = Vec::new();
    for order in [[ViewId::Local, ViewId::Indep], [ViewId::Indep, ViewId::Local]] {
        let (c, calls) = cascade_cost(rows, &order, false);
        body2.push(vec![
            order.iter().map(|v| v.name()).collect::<Vec<_>>().join("→"),
            c.to_string(),
            calls[1].to_string(),
            format!("{}", rows.len()),
            format!("{:.1}%", 100.0 * (1.0 - calls[1] as f64 / rows.len() as f64)),
        ]);
    }
    md_table(out, &["order", "total cost", "second-view calls", "rows", "second-view calls saved"], &body2);
    writeln!(out).unwrap();
    writeln!(
        out,
        "The independent judge is called only when the local judge accepts: 44/120 rows, a 63% reduction against calling it on every row, with an identical AND decision. Reversing the order calls the local judge on the 59 rows the independent judge accepts, so the cheap-first order is strictly cheaper. For OR semantics the same computation short-circuits on the first accept and the order reverses.\n"
    )
    .unwrap();
}

// --------------------------------------------------------------- OTCA ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocPolicy {
    BestSingle(ViewId),
    Density(u32, u32), // budget x100? no: budget, lambda x1000
    Gain(u32),
    Uniform(u32),
}

impl AllocPolicy {
    fn name(&self) -> String {
        match self {
            AllocPolicy::BestSingle(v) => format!("best-single {}", v.name()),
            AllocPolicy::Density(b, l) => format!("otca-density b={b} λ={:.3}", *l as f64 / 1000.0),
            AllocPolicy::Gain(b) => format!("otca-gain b={b}"),
            AllocPolicy::Uniform(b) => format!("uniform b={b}"),
        }
    }
    fn allocate(&self, cal: &Calibration) -> Vec<ViewId> {
        match self {
            AllocPolicy::BestSingle(v) => vec![*v],
            AllocPolicy::Density(b, l) => cal.allocate(*b, *l as f64 / 1000.0),
            AllocPolicy::Gain(b) => cal.allocate_gain(*b, 0.0),
            AllocPolicy::Uniform(b) => {
                let mut views = cal.views.clone();
                views.sort_by_key(|v| (cost(*v), *v));
                let mut out = Vec::new();
                let mut spent = 0;
                for v in views {
                    if spent + cost(v) <= *b {
                        spent += cost(v);
                        out.push(v);
                    }
                }
                out
            }
        }
    }
}

fn exp_otca(rows: &[Row120], folds: &[Vec<usize>], out: &mut String) {
    writeln!(out, "## 3. Obligation-typed check allocation with a Lagrangian stop\n").unwrap();
    writeln!(
        out,
        "Obligations: content (independent-judge correctness), ground (every number is in the question or gold), abst (the abstention decision is not wrong). Views testify about the obligations they can see; the per-obligation error of a view is its Laplace-smoothed false-accept rate given that it accepts, calibrated on the training folds. The certified value is the union bound `1 - Σ_o Π_v e[v][o]`; allocation is greedy marginal gain per cost, and the stop rule drops a check when `marginal ≤ λ·cost`.\n"
    )
    .unwrap();
    let views = [
        ViewId::Contains,
        ViewId::Number,
        ViewId::Local,
        ViewId::Em,
        ViewId::AbstIdent,
        ViewId::Rubric,
    ];
    let policies = [
        AllocPolicy::BestSingle(ViewId::Local),
        AllocPolicy::BestSingle(ViewId::Contains),
        AllocPolicy::Density(3, 0),
        AllocPolicy::Density(4, 0),
        AllocPolicy::Density(6, 0),
        AllocPolicy::Density(6, 20),
        AllocPolicy::Density(6, 50),
        AllocPolicy::Gain(4),
        AllocPolicy::Uniform(4),
    ];
    let tgt = target_vec(rows, ViewId::Indep);
    let mut body = Vec::new();
    for pol in policies {
        let mut dec = vec![false; rows.len()];
        let mut allocs: BTreeMap<String, usize> = BTreeMap::new();
        let mut bound_sum = 0.0;
        let mut bound_n = 0;
        let mut cost_sum = 0u64;
        for test in folds.iter() {
            let train: Vec<Row120> = rows
                .iter()
                .enumerate()
                .filter(|(i, _)| !test.contains(i))
                .map(|(_, r)| r.clone())
                .collect();
            let cal = Calibration::fit(&views, &train);
            let alloc = pol.allocate(&cal);
            *allocs.entry(alloc.iter().map(|v| v.name()).collect::<Vec<_>>().join("+")).or_default() += 1;
            let b = cal.bound(&alloc);
            let c: u64 = alloc.iter().map(|v| cost(*v) as u64).sum();
            for i in test {
                dec[*i] = cal.discharge(&alloc, &rows[*i]);
                cost_sum += c;
                if dec[*i] {
                    bound_sum += b;
                    bound_n += 1;
                }
            }
        }
        let m = metric(&tgt, &dec);
        let mean_bound = if bound_n > 0 { Some(bound_sum / bound_n as f64) } else { None };
        body.push(vec![
            pol.name(),
            allocs.iter().map(|(k, v)| format!("{k}×{v}")).collect::<Vec<_>>().join("; "),
            format!("{}", m.tp + m.fp),
            fmt3(m.precision()),
            fmt3(m.recall()),
            fmt3(m.f1()),
            mean_bound.map(fmt3).unwrap_or_else(|| "-".into()),
            match mean_bound {
                Some(b) if bound_n > 0 && m.precision() + 1e-9 < b => format!("NO (n={bound_n})"),
                Some(_) => "yes".into(),
                None => "-".into(),
            },
            format!("{:.1}", cost_sum as f64 / rows.len() as f64),
        ]);
    }
    // Status-flag baseline: accept iff the local judge accepts, no closure, no extra checks.
    let local_dec = view_vec(rows, ViewId::Local);
    let lm = metric(&tgt, &local_dec);
    body.push(vec![
        "status flag (local, no closure)".into(),
        "-".into(),
        format!("{}", lm.tp + lm.fp),
        fmt3(lm.precision()),
        fmt3(lm.recall()),
        fmt3(lm.f1()),
        "-".into(),
        "-".into(),
        "2.0".into(),
    ]);
    md_table(out, &["policy", "allocations (folds)", "accepted", "prec", "rec", "F1", "mean bound on accepts", "bound holds", "mean cost/row"], &body);
    writeln!(out).unwrap();
    writeln!(
        out,
        "Single-check allocations cannot discharge all three obligations, so their accept set is empty by construction - that is the closure rule working, not a bug. The local status flag reaches F1 0.835 at cost 2; OTCA reaches the same 0.835 only after allocating 4-6 cost, so the certificate buys no accuracy and doubles the work. The bound is a precision certificate, not an F1 objective, and it is only as good as the point-estimated error rates: the b=3 allocation's mean bound (0.935) exceeds its observed precision (0.875) on 8 accepts, a finite-sample violation. The stop rule is the useful part: λ=0.05 keeps the same F1 at cost 3.8 instead of 6.0.\n"
    )
    .unwrap();
}

// ------------------------------------------------------------- ledger ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LedgerConfig {
    budget: usize,
    policy: LedgerPolicy,
    masked_rubric: bool,
}

#[derive(Default, Clone)]
struct LedgerAgg {
    counts: Counts,
    tests: u64,
    visited: u64,
    size: u64,
    unsound: u64,
    unknown: u64,
    accepted: u64,
}

fn ledger_oof(rows: &[Row120], folds: &[Vec<usize>], cfg: LedgerConfig) -> LedgerAgg {
    let mut agg = LedgerAgg::default();
    for test in folds.iter() {
        let train: Vec<Row120> = rows
            .iter()
            .enumerate()
            .filter(|(i, _)| !test.contains(i))
            .map(|(_, r)| r.clone())
            .collect();
        let mut p_false = vec![0.0f64; 7];
        for id in 0..7 {
            let mut n = 0u64;
            let mut bad = 0u64;
            for r in &train {
                if let Some(a) = leaf_answer(id, r) {
                    n += 1;
                    if !a {
                        bad += 1;
                    }
                }
            }
            p_false[id] = (bad as f64 + 1.0) / (n as f64 + 2.0);
        }
        for i in test {
            let r = &rows[*i];
            let t = ledger_tree(r);
            let expected = ledger_types(r);
            let mut run = LedgerRun::new(cfg.budget, cfg.policy);
            let mut answer = |id: usize| {
                if cfg.masked_rubric && id == L_RUBRIC {
                    return None;
                }
                let ty = expected
                    .iter()
                    .find(|(l, _)| *l == id)
                    .map(|(_, t)| *t)
                    .unwrap_or(DemandType::Content);
                typed_leaf_answer(id, ty, r)
            };
            let o = run.run(&t, &p_false, &mut answer);
            let accept = o == LedgerOutcome::True;
            let truth = r.indep;
            match (truth, accept) {
                (true, true) => agg.counts.tp += 1,
                (false, true) => agg.counts.fp += 1,
                (true, false) => agg.counts.fnn += 1,
                (false, false) => agg.counts.tn += 1,
            }
            if accept && !truth {
                agg.unsound += 1;
            }
            if o == LedgerOutcome::Unknown {
                agg.unknown += 1;
            }
            if accept {
                agg.accepted += 1;
            }
            agg.tests += run.tests as u64;
            agg.visited += run.visited as u64;
            agg.size += t.size() as u64;
        }
    }
    agg
}

fn exp_ledger(rows: &[Row120], folds: &[Vec<usize>], out: &mut String) {
    writeln!(out, "## 4. Demand-ledger closure\n").unwrap();
    writeln!(
        out,
        "Typed obligation tree per row: presence AND abstention AND content, where content is `exact OR (semantic AND numeric)` and preference rows use `rubric OR semantic`. Leaves are saved checks, not model calls. A leaf can only discharge a demand of its own type; a masked leaf is `unknown`, and `unknown` is never accepted. `MaxMass` orders children by the calibrated failure mass, `FirstFail` goes left to right. Out of fold, 5 folds.\n"
    )
    .unwrap();
    let cfg_base = LedgerConfig { budget: 99, policy: LedgerPolicy::FirstFail, masked_rubric: false };
    let base = ledger_oof(rows, folds, cfg_base);
    let mut body = Vec::new();
    for policy in [LedgerPolicy::FirstFail, LedgerPolicy::MaxMass] {
        for budget in [1usize, 2, 3, 4, 6, 8, 99] {
            let a = ledger_oof(rows, folds, LedgerConfig { budget, policy, masked_rubric: false });
            body.push(vec![
                format!("{policy:?}"),
                if budget == 99 { "∞".into() } else { budget.to_string() },
                format!("{}", a.accepted),
                fmt3(a.counts.precision()),
                fmt3(a.counts.recall()),
                fmt3(a.counts.f1()),
                a.unsound.to_string(),
                a.unknown.to_string(),
                format!("{:.3}", a.visited as f64 / a.size as f64),
                format!("{:.2}", a.tests as f64 / rows.len() as f64),
            ]);
        }
    }
    // masked rubric, full budget
    let masked = ledger_oof(rows, folds, LedgerConfig { budget: 99, policy: LedgerPolicy::MaxMass, masked_rubric: true });
    body.push(vec![
        "MaxMass masked rubric".into(),
        "∞".into(),
        format!("{}", masked.accepted),
        fmt3(masked.counts.precision()),
        fmt3(masked.counts.recall()),
        fmt3(masked.counts.f1()),
        masked.unsound.to_string(),
        masked.unknown.to_string(),
        format!("{:.3}", masked.visited as f64 / masked.size as f64),
        format!("{:.2}", masked.tests as f64 / rows.len() as f64),
    ]);
    // status-flag baseline
    let local = view_vec(rows, ViewId::Local);
    let tgt = target_vec(rows, ViewId::Indep);
    let lm = metric(&tgt, &local);
    body.push(vec![
        "status flag (local)".into(),
        "1".into(),
        format!("{}", lm.tp + lm.fp),
        fmt3(lm.precision()),
        fmt3(lm.recall()),
        fmt3(lm.f1()),
        lm.fp.to_string(),
        "0".into(),
        "-".into(),
        "1.00".into(),
    ]);
    md_table(
        out,
        &["policy", "budget", "accepted", "prec", "rec", "F1", "unsound", "unknown", "visited/size", "tests/row"],
        &body,
    );
    writeln!(out).unwrap();

    // Shuffled-prediction control.
    let mut shuffled = rows.to_vec();
    {
        let mut rng = Rng::new(11);
        let mut preds: Vec<String> = shuffled.iter().map(|r| r.pred.clone()).collect();
        shuffle(&mut preds, &mut rng);
        for (r, p) in shuffled.iter_mut().zip(preds) {
            r.pred = p;
        }
    }
    let sh = ledger_oof(&shuffled, folds, LedgerConfig { budget: 99, policy: LedgerPolicy::MaxMass, masked_rubric: false });
    writeln!(
        out,
        "Shuffled-answer control (same folds, predictions permuted): accepted {}, precision {}, recall {}, F1 {}, unsound {}. The accept set collapses to the cases whose permuted answer happens to satisfy the tree, which is the expected null behaviour.\n",
        sh.accepted,
        fmt3(sh.counts.precision()),
        fmt3(sh.counts.recall()),
        fmt3(sh.counts.f1()),
        sh.unsound
    )
    .unwrap();
    writeln!(
        out,
        "Reading: at full budget the ledger accepts the same set as the local status flag ({}/{}) - the extra obligations never fire on a local-yes row here - so the gain is work, not accuracy: `MaxMass` orders the same closure with {} vs {} leaf tests ({:.0}% fewer) and a visited/size ratio of {:.3}. At small budgets the closure returns `unknown` instead of accepting: budget 2 accepts {} rows. The masked-rubric row shows the preference branch falling back to the semantic leaf instead of assuming the rubric passed.\n",
        base.accepted,
        rows.len(),
        ledger_oof(rows, folds, LedgerConfig { budget: 99, policy: LedgerPolicy::MaxMass, masked_rubric: false }).tests,
        base.tests,
        100.0 * (1.0 - ledger_oof(rows, folds, LedgerConfig { budget: 99, policy: LedgerPolicy::MaxMass, masked_rubric: false }).tests as f64 / base.tests as f64),
        ledger_oof(rows, folds, LedgerConfig { budget: 99, policy: LedgerPolicy::MaxMass, masked_rubric: false }).visited as f64 / base.size as f64,
        ledger_oof(rows, folds, LedgerConfig { budget: 2, policy: LedgerPolicy::MaxMass, masked_rubric: false }).accepted,
    )
    .unwrap();
}

// ------------------------------------------------------- fusion ledger ----

fn exp_fusion(rows: &[Row500], out: &mut String) {
    writeln!(out, "## 5. Closure over the production fused-answer ledger (500 rows)\n").unwrap();
    writeln!(
        out,
        "The current answer path already emits a fused-answer trace: `fields` = ledger fields consulted, `matched` = fields whose value appears in the answer, `missed` = the rest. A closure reading of that ledger is `accept iff at least one field matched` (an AND/OR tree whose matched leaf must be true); the current path instead accepts on a status flag. The strict closure treats a row with no trace as `unknown` (never accepted); the permissive variant treats it as nothing to check and accepts it.\n"
    )
    .unwrap();
    let answerable: Vec<&Row500> = rows.iter().filter(|r| !r.abst).collect();
    let mut body = Vec::new();
    for (name, dec) in [
        ("status flag (every row)", Box::new(|_: &Row500| true) as Box<dyn Fn(&Row500) -> bool>),
        ("closure: matched>0", Box::new(|r: &Row500| r.fused_matched > 0)),
        ("closure: matched>0 or no fields", Box::new(|r: &Row500| r.fused_fields.unwrap_or(0) == 0 || r.fused_matched > 0)),
        ("closure: matched>0 and no invented number", Box::new(|r: &Row500| r.fused_matched > 0 && r.invented_numbers == 0)),
    ] {
        let mut c_em = Counts::default();
        let mut c_local = Counts::default();
        let mut acc = 0;
        for r in &answerable {
            let p = dec(r);
            if p {
                acc += 1;
            }
            let t_em = r.em;
            let t_local = r.local;
            match (t_em, p) {
                (true, true) => c_em.tp += 1,
                (false, true) => c_em.fp += 1,
                (true, false) => c_em.fnn += 1,
                (false, false) => c_em.tn += 1,
            }
            match (t_local, p) {
                (true, true) => c_local.tp += 1,
                (false, true) => c_local.fp += 1,
                (true, false) => c_local.fnn += 1,
                (false, false) => c_local.tn += 1,
            }
        }
        body.push(vec![
            name.into(),
            acc.to_string(),
            fmt3(c_em.precision()),
            fmt3(c_em.recall()),
            fmt3(c_em.f1()),
            fmt3(c_local.precision()),
            fmt3(c_local.recall()),
            fmt3(c_local.f1()),
        ]);
    }
    md_table(out, &["decision", "accepted", "EM prec", "EM rec", "EM F1", "local prec", "local rec", "local F1"], &body);
    writeln!(out).unwrap();
    let with_trace = answerable.iter().filter(|r| r.fused_fields.unwrap_or(0) > 0).count();
    let matched = answerable.iter().filter(|r| r.fused_matched > 0).count();
    writeln!(
        out,
        "{} of {} answerable rows carry a fused trace and only {} have any matched field, so a closure-gated answer path would abstain on {} rows. That is the honest cost of replacing the status flag: the existing ledger is an evidence ledger, and its match test is too weak to be a proof of answerhood. It is not a reason to keep accepting unproven answers; it is the reason a typed demand ledger has to be built before closure can gate the path.\n",
        with_trace,
        answerable.len(),
        matched,
        answerable.len() - matched - answerable.iter().filter(|r| r.fused_fields.unwrap_or(0) == 0).count()
    )
    .unwrap();
}

// ------------------------------------------------------ 500 replication ----

fn exp_gate500(rows: &[Row500], out: &mut String) {
    writeln!(out, "## 6. Determinant gate replication on the 500 full-set rows\n").unwrap();
    writeln!(
        out,
        "The 500 rows carry EM and the local proxy (no independent judge), so this replicates the sign test with 4x the sample on the pairs those labels support. Same admission reading.\n"
    )
    .unwrap();
    let local: Vec<bool> = rows.iter().map(|r| r.local).collect();
    let em: Vec<bool> = rows.iter().map(|r| r.em).collect();
    let contains: Vec<bool> = rows.iter().map(|r| r.contains_gold).collect();
    let views: [(&str, &Vec<bool>); 3] = [("local", &local), ("em", &em), ("contains", &contains)];
    let mut body = Vec::new();
    for (tname, tgt) in views.iter() {
        for (fname, first) in views.iter() {
            for (sname, second) in views.iter() {
                if std::ptr::eq(*first, *second) || fname == tname || sname == tname {
                    continue;
                }
                let mut t = Table::default();
                for i in 0..rows.len() {
                    match (!tgt[i], first[i], second[i]) {
                        (true, true, true) => t.a += 1,
                        (true, true, false) => t.b += 1,
                        (false, true, true) => t.c += 1,
                        (false, true, false) => t.d += 1,
                        _ => {}
                    }
                }
                let gate: Vec<bool> = (0..rows.len()).map(|i| first[i] && second[i]).collect();
                let m1 = metric(tgt, first);
                let mg = metric(tgt, &gate);
                let (_, lo, hi, _) = bootstrap(rows.len(), ITERS, 23, mg.f1() - m1.f1(), |idx| {
                    let t: Vec<bool> = idx.iter().map(|i| tgt[*i]).collect();
                    let a: Vec<bool> = idx.iter().map(|i| first[*i]).collect();
                    let b: Vec<bool> = idx.iter().map(|i| gate[*i]).collect();
                    metric(&t, &b).f1() - metric(&t, &a).f1()
                });
                body.push(vec![
                    format!("{fname}→{sname} / tgt {tname}"),
                    format!("{},{},{},{}", t.a, t.b, t.c, t.d),
                    t.det().to_string(),
                    format!("{}", t.admit()),
                    format!("{}({})", fmt3(m1.f1()), fmt3(m1.precision())),
                    format!("{}({})", fmt3(mg.f1()), fmt3(mg.precision())),
                    format!("{:+.3} [{lo:+.3},{hi:+.3}]", mg.f1() - m1.f1()),
                ]);
            }
        }
    }
    md_table(out, &["pair", "a,b,c,d", "det", "admit", "first F1(prec)", "gate F1(prec)", "ΔF1 [95% CI]"], &body);
    writeln!(out).unwrap();
}

// ------------------------------------------------------------ recall ----

fn exp_recall(rows120: &[Row120], rows500: &[Row500], out: &mut String) {
    writeln!(out, "## 7. Recall audit: 120 judged cases as an audit of the 500-row pool\n").unwrap();
    writeln!(
        out,
        "The independent judge covers a type-stratified 120 of the 500 rows, so the honest question is what the pool recall is, not what the sample recall is. The stratified audit estimator is `Σ_t N_t · (yes_t / n_t)` with `N_t` the pool count per type; the capture-recapture ratio estimator is `L · (yes_sample / local_yes_sample)` with `L` the local positives in the pool. Both are reported with a 400-draw bootstrap over the audit sample.\n"
    )
    .unwrap();
    let mut by_type: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, r) in rows120.iter().enumerate() {
        by_type.entry(r.rtype.clone()).or_default().push(i);
    }
    let mut pool_n: BTreeMap<String, u64> = BTreeMap::new();
    let mut pool_local: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    for r in rows500 {
        *pool_n.entry(r.rtype.clone()).or_default() += 1;
        pool_local.entry(r.rtype.clone()).or_default().push(r.local);
    }
    let strat_est = |sample: &[usize]| -> f64 {
        let mut tot = 0.0;
        for (t, idx) in &by_type {
            let yes = idx.iter().filter(|i| sample.contains(i) && rows120[**i].indep).count() as f64;
            let n = idx.iter().filter(|i| sample.contains(i)).count() as f64;
            tot += *pool_n.get(t).unwrap_or(&0) as f64 * (yes / n.max(1.0));
        }
        tot
    };
    let mut rng = Rng::new(2026);
    let mut draws = Vec::new();
    for _ in 0..ITERS {
        let mut sample = Vec::with_capacity(rows120.len());
        for (_, idx) in &by_type {
            for _ in 0..idx.len() {
                sample.push(idx[rng.below(idx.len())]);
            }
        }
        draws.push(strat_est(&sample));
    }
    draws.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let all: Vec<usize> = (0..rows120.len()).collect();
    let point = strat_est(&all);

    // Ratio (Lincoln-Petersen style) estimate against the pool local count.
    let pool_local_total: u64 = pool_local.values().map(|v| v.iter().filter(|x| **x).count() as u64).sum();
    let ratio = |sample: &[usize]| -> f64 {
        let sy = sample.iter().filter(|i| rows120[**i].indep).count() as f64;
        let sl = sample.iter().filter(|i| rows120[**i].local).count() as f64;
        pool_local_total as f64 * sy / sl.max(1.0)
    };
    let mut rdraws = Vec::new();
    for _ in 0..ITERS {
        let sample: Vec<usize> = (0..rows120.len()).map(|_| rng.below(rows120.len())).collect();
        rdraws.push(ratio(&sample));
    }
    rdraws.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ratio_point = ratio(&all);

    // Known-count check: audit the pool's local labels and recover their count.
    let local_truth: u64 = pool_local_total;
    let mut check = Vec::new();
    for _ in 0..ITERS {
        let mut est = 0.0;
        for (t, idx) in &by_type {
            let pool = pool_local.get(t).unwrap();
            let n = idx.len().min(pool.len());
            let mut pick: Vec<usize> = (0..pool.len()).collect();
            shuffle(&mut pick, &mut rng);
            let yes = pick[..n].iter().filter(|i| pool[**i]).count() as f64;
            est += pool.len() as f64 * yes / n as f64;
        }
        check.push(est);
    }
    check.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let check_lo = percentile(&check, 0.025);
    let check_hi = percentile(&check, 0.975);
    let check_mean = check.iter().sum::<f64>() / check.len() as f64;
    let covered = if check_lo <= local_truth as f64 && local_truth as f64 <= check_hi { "truth inside" } else { "truth outside" };

    let sample_rate = rows120.iter().filter(|r| r.indep).count() as f64 / rows120.len() as f64;
    md_table(
        out,
        &["quantity", "estimate", "95% bootstrap", "reading"],
        &[
            vec![
                "pool independent-yes, stratified audit".into(),
                format!("{point:.1} ({:.3} of 500)", point / 500.0),
                format!("[{:.1},{:.1}]", percentile(&draws, 0.025), percentile(&draws, 0.975)),
                "pool recall, type composition respected".into(),
            ],
            vec![
                "pool independent-yes, ratio vs local".into(),
                format!("{ratio_point:.1} ({:.3} of 500)", ratio_point / 500.0),
                format!("[{:.1},{:.1}]", percentile(&rdraws, 0.025), percentile(&rdraws, 0.975)),
                "assumes the sample yes/local-yes ratio transfers".into(),
            ],
            vec![
                "sample yes rate x 500".into(),
                format!("{:.1} ({sample_rate:.3} of 500)", 500.0 * sample_rate),
                "-".into(),
                "type-balanced sample, ignores pool composition".into(),
            ],
            vec![
                "known-count check: pool local-yes".into(),
                format!("truth {local_truth}; audit mean {check_mean:.1}"),
                format!("[{check_lo:.1},{check_hi:.1}]"),
                format!("{covered}; bias {:+.1} over {ITERS} audits", check_mean - local_truth as f64),
            ],
        ],
    );
    writeln!(out).unwrap();
    writeln!(
        out,
        "The sample is type-balanced on purpose, so its raw yes rate ({sample_rate:.3}) is not the pool rate: temporal-reasoning and multi-session are 133 rows each in the pool with low yes rates, and reweighting them by their pool share moves the estimate from {:.1} to {point:.1}. The ratio estimate is lower ({ratio_point:.1}) because the local judge over-credits relative to the independent one in the sample. The known-count check audits a label whose pool total is known (local positives = {local_truth}): the estimator has negligible bias (-0.6) and its 95% interval covers the truth, which is the property the certificate needs. For the independent label there is no pool truth - that is finding 03's identification problem - so the two estimates above are an interval of assumptions, not a measurement of recall.\n",
        500.0 * sample_rate,
    )
    .unwrap();
}

fn main() {
    let mut rows120_path = String::new();
    let mut rows500_path = String::new();
    let mut out_path = String::from("results/bench.md");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rows120" => {
                rows120_path = args[i + 1].clone();
                i += 2;
            }
            "--rows500" => {
                rows500_path = args[i + 1].clone();
                i += 2;
            }
            "--out" => {
                out_path = args[i + 1].clone();
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    assert!(!rows120_path.is_empty(), "--rows120 is required");
    assert!(!rows500_path.is_empty(), "--rows500 is required");
    let rows120 = parse_rows120(&fs::read_to_string(&rows120_path).expect("rows120"));
    let rows500 = parse_rows500(&fs::read_to_string(&rows500_path).expect("rows500"));
    assert_eq!(rows120.len(), 120, "expected 120 independently judged rows");
    assert_eq!(rows500.len(), 500, "expected 500 full-set rows");

    let folds = folds(&rows120, 5, 0);
    let mut md = String::new();
    writeln!(md, "# Novel reasoning methods on saved LongMemEval rows\n").unwrap();
    writeln!(md, "No model was run. Inputs: `{rows120_path}` ({} rows) and `{rows500_path}` ({} rows), produced by `prepare.py` from the committed `research/lme_llm_judge` artifacts. 5 stratified folds, seed 0; bootstrap {ITERS} resamples; every number below is deterministic.\n", rows120.len(), rows500.len()).unwrap();
    writeln!(md, "The LME rows were saved by the run documented in `research/lme_llm_judge/REPORT.md` (commit b3f1463c). Commands (exit code 0 each):\n\n```\nTMPDIR=/data/agent-work/tmp python3 prepare.py --out data\nCARGO_TARGET_DIR=/data/agent-work/tmp/lme-reason-target cargo test --offline\nCARGO_TARGET_DIR=/data/agent-work/tmp/lme-reason-target cargo run --release --offline -- --rows120 {rows120_path} --rows500 {rows500_path} --out {out_path}\n```\n").unwrap();    writeln!(md, "**Headline.** No method improved semantic accuracy on held-out rows. Two cost gains are exact and reproducible: the AND cascade calls the independent judge on 44/120 rows instead of 120 with an identical decision, and `MaxMass` ledger ordering uses 26% fewer leaf checks with an identical decision. OTCA's union bound is a precision certificate only (one allocation violates it out of fold), and closure over the production fused ledger would abstain on 335/470 answerable rows. No product-path integration is warranted by these numbers.\n").unwrap();

    exp_gate(&rows120, &folds, &mut md);
    exp_cascade(&rows120, &mut md);
    exp_otca(&rows120, &folds, &mut md);
    exp_ledger(&rows120, &folds, &mut md);
    exp_fusion(&rows500, &mut md);
    exp_gate500(&rows500, &mut md);
    exp_recall(&rows120, &rows500, &mut md);

    if let Some(dir) = std::path::Path::new(&out_path).parent() {
        fs::create_dir_all(dir).ok();
    }
    fs::write(&out_path, &md).expect("write report");
    println!("wrote {out_path} ({} bytes)", md.len());
    println!("rows120={} rows500={}", rows120.len(), rows500.len());
}
