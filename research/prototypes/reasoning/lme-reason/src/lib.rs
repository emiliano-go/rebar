//! lme-reason - the three novel reasoning methods applied to saved LongMemEval rows.
//!
//! Nothing here runs a model. The rows are the saved answer/verification records
//! in `research/lme_llm_judge/` (120 independently judged cases, 500 full-set
//! answers with the local proxy and the fused-answer trace), joined into TSVs by
//! `prepare.py`.
//!
//! The three methods, each with the decision it actually optimizes:
//!
//! 1. **Determinant judge gate** (`Table`): for two views and a target label the
//!    2x2 table decides precision. `a*d < b*c` means gating on the second view
//!    improves precision over the first alone. It says nothing about recall, so
//!    every application here reports F1 too, out of fold.
//! 2. **Obligation-typed check allocation** (`Allocation`): allocate checks over
//!    typed obligations by certified marginal gain per cost, and stop when the
//!    marginal gain no longer pays for the check (Lagrangian stop). The
//!    certificate is the union bound, which is only as good as the calibrated
//!    per-obligation error rates.
//! 3. **Demand-ledger closure** (`run_ledger`): accept only when an AND/OR
//!    obligation tree returns `true`; `unknown` is never accepted, short-circuit
//!    ordering controls work, and masked leaves stay unknown instead of defaulting
//!    to false or true.
//!
//! Everything is deterministic: fixed seeds, splitmix64 from `cascade-alloc`.

use std::collections::BTreeSet;

use cascade_alloc::Rng;
use demand_ledger::{mass, Tree};

// ---------------------------------------------------------------- rows ----

/// One of the 120 independently judged LME cases.
#[derive(Clone, Debug, Default)]
pub struct Row120 {
    pub qid: String,
    pub rtype: String,
    pub abst: bool,
    pub indep: bool,
    pub local: bool,
    pub em: bool,
    pub f1: f64,
    pub rubric: Option<bool>,
    pub pred: String,
    pub gold: String,
    pub question: String,
}

/// One of the 500 full-set answer rows (local proxy + fused-answer trace).
#[derive(Clone, Debug, Default)]
pub struct Row500 {
    pub qid: String,
    pub rtype: String,
    pub abst: bool,
    pub em: bool,
    pub local: bool,
    pub contains_gold: bool,
    pub f1: f64,
    pub pred: String,
    pub gold: String,
    pub question: String,
    pub fused_fields: Option<usize>,
    pub fused_matched: usize,
    pub fused_missed: usize,
    pub fused_verified: Option<usize>,
    pub invented_numbers: usize,
}

fn header_index(header: &[&str], name: &str) -> usize {
    header
        .iter()
        .position(|h| *h == name)
        .unwrap_or_else(|| panic!("missing column {name}"))
}

fn field<'a>(fields: &[&'a str], header: &[&str], name: &str) -> &'a str {
    fields[header_index(header, name)]
}

fn flag(text: &str) -> bool {
    matches!(text.trim(), "1" | "true" | "True" | "yes")
}

fn opt_flag(text: &str) -> Option<bool> {
    match text.trim() {
        "" => None,
        "1" | "true" | "True" | "yes" => Some(true),
        "0" | "false" | "False" | "no" => Some(false),
        other => panic!("not a flag: {other:?}"),
    }
}

fn opt_usize(text: &str) -> Option<usize> {
    if text.trim().is_empty() {
        None
    } else {
        Some(text.trim().parse().expect("usize"))
    }
}

/// Parse the 120-row TSV written by `prepare.py`.
pub fn parse_rows120(text: &str) -> Vec<Row120> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("header").split('\t').collect();
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            Row120 {
                qid: field(&f, &header, "qid").to_string(),
                rtype: field(&f, &header, "type").to_string(),
                abst: flag(field(&f, &header, "abst")),
                indep: flag(field(&f, &header, "indep")),
                local: flag(field(&f, &header, "local")),
                em: flag(field(&f, &header, "em")),
                f1: field(&f, &header, "f1").parse().unwrap_or(0.0),
                rubric: opt_flag(field(&f, &header, "rubric")),
                pred: field(&f, &header, "pred").to_string(),
                gold: field(&f, &header, "gold").to_string(),
                question: field(&f, &header, "question").to_string(),
            }
        })
        .collect()
}

/// Parse the 500-row TSV written by `prepare.py`.
pub fn parse_rows500(text: &str) -> Vec<Row500> {
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("header").split('\t').collect();
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            Row500 {
                qid: field(&f, &header, "qid").to_string(),
                rtype: field(&f, &header, "type").to_string(),
                abst: flag(field(&f, &header, "abst")),
                em: flag(field(&f, &header, "em")),
                local: flag(field(&f, &header, "local")),
                contains_gold: flag(field(&f, &header, "contains_gold")),
                f1: field(&f, &header, "f1").parse().unwrap_or(0.0),
                pred: field(&f, &header, "pred").to_string(),
                gold: field(&f, &header, "gold").to_string(),
                question: field(&f, &header, "question").to_string(),
                fused_fields: opt_usize(field(&f, &header, "fused_fields")),
                fused_matched: opt_usize(field(&f, &header, "fused_matched")).unwrap_or(0),
                fused_missed: opt_usize(field(&f, &header, "fused_missed")).unwrap_or(0),
                fused_verified: opt_usize(field(&f, &header, "fused_verified")),
                invented_numbers: opt_usize(field(&f, &header, "invented_numbers")).unwrap_or(0),
            }
        })
        .collect()
}

// ---------------------------------------------------------------- text ----

/// The local judge's normalization: lowercase, drop a/an/the, punctuation to
/// space, collapse whitespace. Kept token-based so it is script-neutral for the
/// ASCII LME rows and has no regex dependency.
pub fn norm(text: &str) -> String {
    let mut words: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            words.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
        .into_iter()
        .filter(|w| !matches!(w.as_str(), "a" | "an" | "the"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn tokens(text: &str) -> Vec<String> {
    norm(text).split_whitespace().map(str::to_string).collect()
}

/// Normalized gold appears as a token subsequence of the response.
pub fn contains_gold(pred: &str, gold: &str) -> bool {
    let g = tokens(gold);
    let p = tokens(pred);
    if g.is_empty() || g.len() > p.len() {
        return false;
    }
    (0..=p.len() - g.len()).any(|i| p[i..i + g.len()] == g[..])
}

/// An explicit refusal, the same vocabulary the local judge uses.
pub fn is_refusal(pred: &str) -> bool {
    let raw = pred.trim();
    if raw.is_empty() {
        return false;
    }
    let n = norm(raw);
    const PHRASES: [&str; 14] = [
        "not enough information",
        "insufficient information",
        "no information",
        "unanswerable",
        "unknown",
        "i do not",
        "i don t",
        "i can t",
        "i cannot",
        "i am not",
        "i m not",
        "i have no",
        "do not have enough information",
        "don t know",
    ];
    let padded = format!(" {n} ");
    PHRASES.iter().any(|p| padded.contains(&format!(" {p} ")))
}

/// Maximal digit runs, with one optional decimal part.
pub fn numbers(text: &str) -> BTreeSet<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                i += 1;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            out.insert(chars[start..i].iter().collect());
        } else {
            i += 1;
        }
    }
    out
}

/// Every number the answer states is in the gold answer or the question.
pub fn number_grounded(pred: &str, gold: &str, question: &str) -> bool {
    let allowed: BTreeSet<String> = numbers(gold).union(&numbers(question)).cloned().collect();
    numbers(pred).is_subset(&allowed)
}

// --------------------------------------------------------------- views ----

/// A saved check/view over a row. `Indep`, `Em` and `Local` are also targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ViewId {
    Local,
    Indep,
    Em,
    Contains,
    Number,
    NonEmpty,
    NotRefuse,
    AbstIdent,
    Rubric,
}

impl ViewId {
    pub fn name(self) -> &'static str {
        match self {
            ViewId::Local => "local",
            ViewId::Indep => "indep",
            ViewId::Em => "em",
            ViewId::Contains => "contains",
            ViewId::Number => "number",
            ViewId::NonEmpty => "nonempty",
            ViewId::NotRefuse => "notrefuse",
            ViewId::AbstIdent => "abst_ident",
            ViewId::Rubric => "rubric",
        }
    }

    /// `None` means the check cannot testify about this row (not applicable or
    /// label absent); it is never read as `false`.
    pub fn apply(self, r: &Row120) -> Option<bool> {
        match self {
            ViewId::Local => Some(r.local),
            ViewId::Indep => Some(r.indep),
            ViewId::Em => Some(r.em),
            ViewId::Contains => Some(contains_gold(&r.pred, &r.gold)),
            ViewId::Number => Some(number_grounded(&r.pred, &r.gold, &r.question)),
            ViewId::NonEmpty => Some(!r.pred.trim().is_empty()),
            ViewId::NotRefuse => Some(!is_refusal(&r.pred)),
            ViewId::AbstIdent => Some(is_refusal(&r.pred)),
            ViewId::Rubric => {
                if r.rtype == "single-session-preference" {
                    r.rubric
                } else {
                    None
                }
            }
        }
    }

    pub fn is_target(self) -> bool {
        matches!(self, ViewId::Local | ViewId::Indep | ViewId::Em)
    }
}

// --------------------------------------------------------------- table ----

/// The 2x2 table of finding 02. Admission reading:
/// a = wrong and both accept, b = wrong and only the first accepts,
/// c = correct and both accept, d = correct and only the first accepts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Table {
    pub a: u64,
    pub b: u64,
    pub c: u64,
    pub d: u64,
}

impl Table {
    pub fn count(target: ViewId, first: ViewId, second: ViewId, rows: &[Row120]) -> Table {
        let mut t = Table::default();
        for r in rows {
            let (Some(tv), Some(x), Some(y)) = (target.apply(r), first.apply(r), second.apply(r)) else {
                continue;
            };
            match (!tv, x, y) {
                (true, true, true) => t.a += 1,
                (true, true, false) => t.b += 1,
                (false, true, true) => t.c += 1,
                (false, true, false) => t.d += 1,
                _ => {}
            }
        }
        t
    }

    pub fn det(&self) -> i128 {
        self.a as i128 * self.d as i128 - self.b as i128 * self.c as i128
    }

    /// Gating on "both accept" beats the first view on precision.
    pub fn admit(&self) -> bool {
        self.det() < 0
    }

    pub fn p_wrong_first(&self) -> f64 {
        let n = self.a + self.b + self.c + self.d;
        if n == 0 { 0.0 } else { (self.a + self.b) as f64 / n as f64 }
    }

    pub fn p_wrong_gate(&self) -> f64 {
        let n = self.a + self.c;
        if n == 0 { 0.0 } else { self.a as f64 / n as f64 }
    }

    pub fn error_odds_ratio(&self) -> f64 {
        let num = self.a as f64 * self.d as f64;
        let den = self.b as f64 * self.c as f64;
        if den == 0.0 { f64::INFINITY } else { num / den }
    }
}

// ------------------------------------------------------------- metrics ----

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub tp: u64,
    pub fp: u64,
    pub fnn: u64,
    pub tn: u64,
}

impl Counts {
    pub fn precision(&self) -> f64 {
        let n = self.tp + self.fp;
        if n == 0 { 0.0 } else { self.tp as f64 / n as f64 }
    }
    pub fn recall(&self) -> f64 {
        let n = self.tp + self.fnn;
        if n == 0 { 0.0 } else { self.tp as f64 / n as f64 }
    }
    pub fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r == 0.0 { 0.0 } else { 2.0 * p * r / (p + r) }
    }
    pub fn accuracy(&self) -> f64 {
        let n = self.tp + self.fp + self.fnn + self.tn;
        if n == 0 { 0.0 } else { (self.tp + self.tn) as f64 / n as f64 }
    }
    pub fn add(&mut self, other: Counts) {
        self.tp += other.tp;
        self.fp += other.fp;
        self.fnn += other.fnn;
        self.tn += other.tn;
    }
}

/// Decisions aligned to `rows`; `None` = no decision on that row (excluded).
pub fn counts(target: &[Option<bool>], decision: &[Option<bool>]) -> Counts {
    let mut c = Counts::default();
    for (t, p) in target.iter().zip(decision) {
        let (Some(t), Some(p)) = (t, p) else { continue };
        match (*t, *p) {
            (true, true) => c.tp += 1,
            (false, true) => c.fp += 1,
            (true, false) => c.fnn += 1,
            (false, false) => c.tn += 1,
        }
    }
    c
}

pub fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
    }
}

/// Paired bootstrap of a metric over rows: returns (point, lo, hi, p(<=0)).
pub fn bootstrap<F: Fn(&[usize]) -> f64>(
    n: usize,
    iters: usize,
    seed: u64,
    point: f64,
    metric: F,
) -> (f64, f64, f64, f64) {
    let mut rng = Rng::new(seed);
    let mut draw = vec![0usize; n];
    let mut values = Vec::with_capacity(iters);
    for _ in 0..iters {
        for slot in draw.iter_mut() {
            *slot = rng.below(n);
        }
        values.push(metric(&draw));
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let lo = percentile(&values, 0.025);
    let hi = percentile(&values, 0.975);
    let le0 = values.iter().filter(|v| **v <= 0.0).count() as f64 / values.len() as f64;
    (point, lo, hi, le0)
}

// --------------------------------------------------------------- folds ----

/// Stratified k-fold test index sets: every row is held out exactly once.
pub fn folds(rows: &[Row120], k: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = Rng::new(seed);
    let mut groups: std::collections::BTreeMap<String, Vec<usize>> = Default::default();
    for (i, r) in rows.iter().enumerate() {
        groups.entry(r.rtype.clone()).or_default().push(i);
    }
    let mut out = vec![Vec::new(); k];
    for (_, mut idx) in groups {
        // deterministic Fisher-Yates
        for i in (1..idx.len()).rev() {
            let j = rng.below(i + 1);
            idx.swap(i, j);
        }
        for (pos, row) in idx.into_iter().enumerate() {
            out[pos % k].push(row);
        }
    }
    for f in out.iter_mut() {
        f.sort_unstable();
    }
    out
}

/// Shuffle a slice deterministically.
pub fn shuffle<T>(items: &mut [T], rng: &mut Rng) {
    for i in (1..items.len()).rev() {
        let j = rng.below(i + 1);
        items.swap(i, j);
    }
}

// ----------------------------------------------------------------- OTCA ----

/// Obligations a correct LME answer has to discharge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Obligation {
    /// The response is semantically correct (the independent judge label).
    Content,
    /// Every stated number is grounded in the question or gold answer.
    Ground,
    /// The abstention decision is not wrong.
    Abst,
}

impl Obligation {
    pub const ALL: [Obligation; 3] = [Obligation::Content, Obligation::Ground, Obligation::Abst];
    pub fn name(self) -> &'static str {
        match self {
            Obligation::Content => "content",
            Obligation::Ground => "ground",
            Obligation::Abst => "abst",
        }
    }
    /// Exact truth where it is observable; the judge label for content.
    pub fn holds(self, r: &Row120) -> bool {
        match self {
            Obligation::Content => r.indep,
            Obligation::Ground => number_grounded(&r.pred, &r.gold, &r.question),
            Obligation::Abst => {
                if r.abst {
                    is_refusal(&r.pred)
                } else {
                    true
                }
            }
        }
    }
}

/// Which obligations a view can testify about.
pub fn coverage(v: ViewId) -> &'static [Obligation] {
    match v {
        ViewId::Contains | ViewId::Em => &[Obligation::Content],
        ViewId::Local => &[Obligation::Content, Obligation::Abst],
        ViewId::Number => &[Obligation::Ground],
        ViewId::AbstIdent => &[Obligation::Abst],
        ViewId::Rubric => &[Obligation::Content],
        ViewId::NonEmpty | ViewId::NotRefuse => &[],
        ViewId::Indep => &[Obligation::Content],
    }
}

pub fn cost(v: ViewId) -> u32 {
    match v {
        ViewId::Local => 2,
        ViewId::Indep => 16,
        ViewId::Rubric => 2,
        _ => 1,
    }
}

/// Posterior false rate of a view about an obligation given that it accepts:
/// (false accepts + 1) / (accepts + 2), Laplace-smoothed. This is the quantity
/// the union bound multiplies; it is calibrated, never oracle.
pub fn posterior_error(v: ViewId, o: Obligation, rows: &[Row120]) -> f64 {
    let mut accepts = 0u64;
    let mut bad = 0u64;
    for r in rows {
        if !coverage(v).contains(&o) {
            continue;
        }
        if v.apply(r) == Some(true) {
            accepts += 1;
            if !o.holds(r) {
                bad += 1;
            }
        }
    }
    (bad as f64 + 1.0) / (accepts as f64 + 2.0)
}

/// Calibrated error table indexed [view][obligation].
#[derive(Clone, Debug)]
pub struct Calibration {
    pub e: Vec<Vec<f64>>,
    pub views: Vec<ViewId>,
}

impl Calibration {
    pub fn fit(views: &[ViewId], rows: &[Row120]) -> Calibration {
        let e = views
            .iter()
            .map(|v| Obligation::ALL.iter().map(|o| posterior_error(*v, *o, rows)).collect())
            .collect();
        Calibration { e, views: views.to_vec() }
    }

    pub fn error(&self, v: ViewId, o: Obligation) -> f64 {
        let vi = self.views.iter().position(|x| *x == v).expect("view");
        let oi = Obligation::ALL.iter().position(|x| *x == o).expect("obligation");
        self.e[vi][oi]
    }

    /// Union-bound certified success of an allocation.
    pub fn bound(&self, alloc: &[ViewId]) -> f64 {
        let mut fail = 0.0;
        for o in Obligation::ALL {
            let mut p = 1.0;
            for v in alloc {
                if coverage(*v).contains(&o) {
                    p *= self.error(*v, o);
                }
            }
            fail += p;
        }
        1.0 - fail
    }

    pub fn marginal(&self, alloc: &[ViewId], v: ViewId) -> f64 {
        let mut before = alloc.to_vec();
        let b0 = self.bound(&before);
        before.push(v);
        self.bound(&before) - b0
    }

    /// Greedy by marginal gain per cost, stopping when the marginal gain no
    /// longer pays for the check: `marginal <= lambda * cost`.
    pub fn allocate(&self, budget: u32, lambda: f64) -> Vec<ViewId> {
        let mut alloc = Vec::new();
        let mut spent = 0;
        loop {
            let mut best: Option<(ViewId, f64)> = None;
            for v in &self.views {
                if alloc.contains(v) || spent + cost(*v) > budget {
                    continue;
                }
                let m = self.marginal(&alloc, *v);
                if m <= lambda * cost(*v) as f64 {
                    continue;
                }
                match best {
                    None => best = Some((*v, m / cost(*v) as f64)),
                    Some((bv, bk)) if m / cost(*v) as f64 > bk || (m / cost(*v) as f64 == bk && *v < bv) => {
                        best = Some((*v, m / cost(*v) as f64))
                    }
                    _ => {}
                }
            }
            match best {
                None => break,
                Some((v, _)) => {
                    spent += cost(v);
                    alloc.push(v);
                }
            }
        }
        alloc
    }

    /// Greedy by raw marginal gain (cost-blind).
    pub fn allocate_gain(&self, budget: u32, lambda: f64) -> Vec<ViewId> {
        let mut alloc = Vec::new();
        let mut spent = 0;
        loop {
            let mut best: Option<(ViewId, f64)> = None;
            for v in &self.views {
                if alloc.contains(v) || spent + cost(*v) > budget {
                    continue;
                }
                let m = self.marginal(&alloc, *v);
                if m <= lambda * cost(*v) as f64 {
                    continue;
                }
                if best.map(|(_, bm)| m > bm).unwrap_or(true) {
                    best = Some((*v, m));
                }
            }
            match best {
                None => break,
                Some((v, _)) => {
                    spent += cost(v);
                    alloc.push(v);
                }
            }
        }
        alloc
    }

    /// Obligation-typed closure of an allocation: every obligation the
    /// allocation covers must be discharged by some accepting allocated view.
    /// An uncovered obligation is `unknown`, never accepted.
    pub fn discharge(&self, alloc: &[ViewId], r: &Row120) -> bool {
        for o in Obligation::ALL {
            let covering: Vec<ViewId> = alloc.iter().filter(|v| coverage(**v).contains(&o)).cloned().collect();
            if covering.is_empty() {
                return false;
            }
            if !covering.iter().any(|v| v.apply(r) == Some(true)) {
                return false;
            }
        }
        true
    }
}

// ------------------------------------------------------- typed ledger -----

pub const L_NONEMPTY: usize = 0;
pub const L_NOTREFUSE: usize = 1;
pub const L_ABST_IDENT: usize = 2;
pub const L_EXACT: usize = 3;
pub const L_SEMANTIC: usize = 4;
pub const L_NUMERIC: usize = 5;
pub const L_RUBRIC: usize = 6;

/// Demand type of a leaf. The typed-ledger rule is that a leaf may only
/// discharge a demand of the same type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DemandType {
    Presence,
    Abstention,
    Content,
    Grounding,
    Preference,
}

pub fn leaf_type(id: usize) -> DemandType {
    match id {
        L_NONEMPTY => DemandType::Presence,
        L_NOTREFUSE | L_ABST_IDENT => DemandType::Abstention,
        L_EXACT | L_SEMANTIC => DemandType::Content,
        L_NUMERIC => DemandType::Grounding,
        L_RUBRIC => DemandType::Preference,
        _ => panic!("leaf {id}"),
    }
}

/// The leaf's answer on a row; `None` is unknown (masked or inapplicable).
pub fn leaf_answer(id: usize, r: &Row120) -> Option<bool> {
    match id {
        L_NONEMPTY => Some(!r.pred.trim().is_empty()),
        L_NOTREFUSE => Some(!is_refusal(&r.pred)),
        L_ABST_IDENT => Some(is_refusal(&r.pred)),
        L_EXACT => Some(contains_gold(&r.pred, &r.gold)),
        L_SEMANTIC => Some(r.local),
        L_NUMERIC => Some(number_grounded(&r.pred, &r.gold, &r.question)),
        L_RUBRIC => {
            if r.rtype == "single-session-preference" {
                r.rubric
            } else {
                None
            }
        }
        _ => panic!("leaf {id}"),
    }
}

fn leaf(id: usize) -> Tree {
    Tree::Leaf(id)
}

fn and2(l: Tree, r: Tree) -> Tree {
    Tree::And2(Box::new(l), Box::new(r))
}

fn or2(l: Tree, r: Tree) -> Tree {
    Tree::Or2(Box::new(l), Box::new(r))
}

/// The typed obligation tree for one row: presence AND abstention AND content,
/// where content is an OR of an exact check and a judged check, and the judged
/// branch carries a grounding obligation for numeric answers.
pub fn ledger_tree(r: &Row120) -> Tree {
    if r.abst {
        return and2(leaf(L_ABST_IDENT), leaf(L_NONEMPTY));
    }
    let content = if r.rtype == "single-session-preference" {
        or2(leaf(L_RUBRIC), leaf(L_SEMANTIC))
    } else {
        or2(leaf(L_EXACT), and2(leaf(L_SEMANTIC), leaf(L_NUMERIC)))
    };
    and2(leaf(L_NONEMPTY), and2(leaf(L_NOTREFUSE), content))
}

/// The demand type each leaf is supposed to discharge in this tree. A leaf
/// whose check type differs is a type error and answers unknown.
pub fn ledger_types(r: &Row120) -> Vec<(usize, DemandType)> {
    let mut out = Vec::new();
    if r.abst {
        out.push((L_ABST_IDENT, DemandType::Abstention));
        out.push((L_NONEMPTY, DemandType::Presence));
        return out;
    }
    out.push((L_NONEMPTY, DemandType::Presence));
    out.push((L_NOTREFUSE, DemandType::Abstention));
    if r.rtype == "single-session-preference" {
        out.push((L_RUBRIC, DemandType::Preference));
        out.push((L_SEMANTIC, DemandType::Content));
    } else {
        out.push((L_EXACT, DemandType::Content));
        out.push((L_SEMANTIC, DemandType::Content));
        out.push((L_NUMERIC, DemandType::Grounding));
    }
    out
}

/// Typed check: a leaf discharges only a demand of its own type.
pub fn typed_leaf_answer(id: usize, expected: DemandType, r: &Row120) -> Option<bool> {
    if leaf_type(id) != expected {
        return None;
    }
    leaf_answer(id, r)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerPolicy {
    FirstFail,
    MaxMass,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerOutcome {
    True,
    False,
    Unknown,
}

pub struct LedgerRun {
    pub budget: usize,
    pub tests: usize,
    pub visited: usize,
    pub policy: LedgerPolicy,
}

impl LedgerRun {
    pub fn new(budget: usize, policy: LedgerPolicy) -> Self {
        LedgerRun { budget, tests: 0, visited: 0, policy }
    }

    /// Closure check with a shared fuel budget, typed leaves, and short-circuit
    /// ordering. `p_false` calibrates the subtree masses the ordering uses.
    pub fn run<F>(&mut self, t: &Tree, p_false: &[f64], answer: &mut F) -> LedgerOutcome
    where
        F: FnMut(usize) -> Option<bool>,
    {
        self.visited += 1;
        match t {
            Tree::Leaf(i) => {
                if self.budget == 0 {
                    return LedgerOutcome::Unknown;
                }
                self.budget -= 1;
                self.tests += 1;
                match answer(*i) {
                    Some(true) => LedgerOutcome::True,
                    Some(false) => LedgerOutcome::False,
                    None => LedgerOutcome::Unknown,
                }
            }
            Tree::And2(l, r) | Tree::Or2(l, r) => {
                let is_and = matches!(t, Tree::And2(_, _));
                let mut order = [0usize, 1];
                if self.policy == LedgerPolicy::MaxMass {
                    let (ml, mr) = (mass(l, p_false), mass(r, p_false));
                    // AND fails fast on the likelier-false child; OR succeeds fast
                    // on the likelier-true one.
                    let left_first = if is_and { ml >= mr } else { ml <= mr };
                    if !left_first {
                        order = [1, 0];
                    }
                }
                let children = [l, r];
                let mut vals = [LedgerOutcome::Unknown; 2];
                for (pos, idx) in order.iter().enumerate() {
                    if pos == 1 {
                        let decisive = match (is_and, vals[order[0]]) {
                            (true, LedgerOutcome::False) => true,
                            (false, LedgerOutcome::True) => true,
                            _ => false,
                        };
                        if decisive {
                            break;
                        }
                    }
                    vals[*idx] = self.run(children[*idx], p_false, answer);
                }
                if is_and {
                    if vals.iter().any(|v| *v == LedgerOutcome::False) {
                        LedgerOutcome::False
                    } else if vals.iter().all(|v| *v == LedgerOutcome::True) {
                        LedgerOutcome::True
                    } else {
                        LedgerOutcome::Unknown
                    }
                } else if vals.iter().any(|v| *v == LedgerOutcome::True) {
                    LedgerOutcome::True
                } else if vals.iter().all(|v| *v == LedgerOutcome::False) {
                    LedgerOutcome::False
                } else {
                    LedgerOutcome::Unknown
                }
            }
        }
    }
}

/// Tree truth under a complete leaf assignment (used to audit accepts).
pub fn ledger_truth(t: &Tree, truth: &[Option<bool>]) -> Option<bool> {
    match t {
        Tree::Leaf(i) => truth[*i],
        Tree::And2(l, r) => match (ledger_truth(l, truth), ledger_truth(r, truth)) {
            (Some(false), _) | (_, Some(false)) => Some(false),
            (Some(true), Some(true)) => Some(true),
            _ => None,
        },
        Tree::Or2(l, r) => match (ledger_truth(l, truth), ledger_truth(r, truth)) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            (Some(false), Some(false)) => Some(false),
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(qid: &str, rtype: &str, abst: bool, indep: bool, local: bool, em: bool, pred: &str, gold: &str) -> Row120 {
        Row120 {
            qid: qid.into(),
            rtype: rtype.into(),
            abst,
            indep,
            local,
            em,
            f1: 0.0,
            rubric: None,
            pred: pred.into(),
            gold: gold.into(),
            question: "q".into(),
        }
    }

    #[test]
    fn normalization_and_containment() {
        assert_eq!(norm("The  GPS system!"), "gps system");
        assert!(contains_gold("yeah, the GPS", "GPS system not functioning correctly") == false);
        assert!(contains_gold("the gps system failed", "GPS system"));
        assert!(!contains_gold("2023", "23"));
        assert_eq!(numbers("$20 and 3.5 hours"), ["20".to_string(), "3.5".to_string()].into());
        assert!(number_grounded("2 hours", "2", "how long"));
        assert!(!number_grounded("2 hours", "3", "how long"));
    }

    #[test]
    fn refusal_vocabulary() {
        assert!(is_refusal("I don't have enough information about that."));
        assert!(is_refusal("There is not enough information to answer"));
        assert!(!is_refusal("Two hours"));
        assert!(!is_refusal(""));
    }

    #[test]
    fn determinant_is_the_precision_comparison() {
        let mut rng = Rng::new(7);
        for _ in 0..500 {
            let t = Table {
                a: rng.below(20) as u64,
                b: rng.below(20) as u64,
                c: rng.below(20) as u64,
                d: rng.below(20) as u64,
            };
            if t.a + t.c == 0 || t.a + t.b + t.c + t.d == 0 {
                continue;
            }
            assert_eq!(t.admit(), t.p_wrong_gate() < t.p_wrong_first());
        }
    }

    #[test]
    fn folds_partition_and_are_stratified() {
        let rows: Vec<Row120> = (0..120)
            .map(|i| row(&format!("q{i}"), ["t1", "t2", "t3"][i % 3], false, i % 2 == 0, i % 3 == 0, i % 5 == 0, "p", "g"))
            .collect();
        let fs = folds(&rows, 5, 0);
        let mut seen = vec![0; 120];
        for f in &fs {
            for i in f {
                seen[*i] += 1;
            }
        }
        assert!(seen.iter().all(|c| *c == 1));
        for f in &fs {
            let mut per: std::collections::BTreeMap<&str, usize> = Default::default();
            for i in f {
                *per.entry(rows[*i].rtype.as_str()).or_default() += 1;
            }
            assert_eq!(per.len(), 3);
            assert!(per.values().all(|c| *c == 8));
        }
    }

    #[test]
    fn ledger_is_sound_and_work_bounded() {
        let rows = [
            row("a", "temporal-reasoning", false, true, true, true, "gps system", "gps system"),
            row("b", "temporal-reasoning", false, false, true, false, "20 minutes", "19 minutes"),
            row("c", "single-session-preference", false, true, false, false, "netflix special", "standup"),
        ];
        let p_false = vec![0.5; 7];
        for r in &rows {
            let t = ledger_tree(r);
            let truth: Vec<Option<bool>> = (0..7).map(|i| leaf_answer(i, r)).collect();
            for policy in [LedgerPolicy::FirstFail, LedgerPolicy::MaxMass] {
                for budget in 0..8 {
                    let mut run = LedgerRun::new(budget, policy);
                    let expected = ledger_types(r);
                    let mut answer = |id: usize| {
                        let ty = expected.iter().find(|(l, _)| *l == id).map(|(_, t)| *t).unwrap_or(DemandType::Content);
                        typed_leaf_answer(id, ty, r)
                    };
                    let out = run.run(&t, &p_false, &mut answer);
                    if out == LedgerOutcome::True {
                        assert_eq!(ledger_truth(&t, &truth), Some(true), "unsound accept {:?}", r.qid);
                    }
                    assert!(run.visited <= t.size());
                    assert!(run.tests <= budget);
                }
            }
        }
    }

    #[test]
    fn masked_leaf_stays_unknown() {
        let r = row("p", "single-session-preference", false, true, true, false, "some answer", "some rubric");
        let t = ledger_tree(&r);
        let p_false = vec![0.5; 7];
        let mut run = LedgerRun::new(99, LedgerPolicy::FirstFail);
        let mut answer = |id: usize| if id == L_RUBRIC { None } else { leaf_answer(id, &r) };
        // semantic is true, so the OR can still accept
        assert_eq!(run.run(&t, &p_false, &mut answer), LedgerOutcome::True);
        let r2 = row("p2", "single-session-preference", false, true, false, false, "some answer", "rubric");
        let mut run = LedgerRun::new(99, LedgerPolicy::FirstFail);
        let mut answer = |id: usize| if id == L_RUBRIC { None } else { leaf_answer(id, &r2) };
        assert_eq!(run.run(&t, &p_false, &mut answer), LedgerOutcome::Unknown);
    }

    #[test]
    fn type_mismatch_cannot_discharge() {
        let r = row("x", "temporal-reasoning", false, true, true, true, "gps system", "gps system");
        assert_eq!(typed_leaf_answer(L_RUBRIC, DemandType::Grounding, &r), None);
        assert_eq!(typed_leaf_answer(L_NUMERIC, DemandType::Grounding, &r), Some(true));
    }

    #[test]
    fn otca_respects_budget_and_stops() {
        let rows: Vec<Row120> = (0..60)
            .map(|i| {
                let mut r = row(&format!("q{i}"), "t", false, i % 2 == 0, i % 3 != 0, i % 4 == 0, if i % 2 == 0 { "2 hours" } else { "no idea" }, "2 hours");
                r.question = "how long".into();
                r
            })
            .collect();
        let views = [ViewId::Contains, ViewId::Number, ViewId::Local, ViewId::AbstIdent, ViewId::Em];
        let cal = Calibration::fit(&views, &rows);
        for budget in 1..6 {
            let alloc = cal.allocate(budget, 0.0);
            assert!(alloc.iter().map(|v| cost(*v)).sum::<u32>() <= budget);
            let stopped = cal.allocate(budget, 10.0);
            assert!(stopped.is_empty(), "a huge lambda stops every check");
        }
    }

    #[test]
    fn discharge_requires_every_obligation_covered() {
        let mut r = row("d", "temporal-reasoning", false, true, true, true, "2 hours", "2 hours");
        r.question = "how long".into();
        let cal = Calibration::fit(&[ViewId::Contains, ViewId::Number, ViewId::Local], &[r.clone()]);
        assert!(!cal.discharge(&[ViewId::Contains], &r), "ground and abst are uncovered");
        assert!(cal.discharge(&[ViewId::Contains, ViewId::Number, ViewId::Local], &r));
    }

    #[test]
    fn bootstrap_is_deterministic() {
        let xs: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
        let a = bootstrap(4, 100, 3, 2.5, |idx| xs[idx[0]] + xs[idx[1]]);
        let b = bootstrap(4, 100, 3, 2.5, |idx| xs[idx[0]] + xs[idx[1]]);
        assert_eq!(a, b);
    }
}
