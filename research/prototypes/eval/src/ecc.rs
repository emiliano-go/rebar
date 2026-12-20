//! ECC: Equivalence-Class Certification.
//!
//! A deterministic ladder T0 exact -> T1 canonical -> T2 numeric/unit ->
//! T3 structured containment, each emitting a certificate or abstaining.
//! Tiers are audited in a fixed sequence; a tier is certified only if the
//! Clopper-Pearson upper bound on its false-accept rate is at most alpha.

use crate::rng::Rng;
use crate::stats::clopper_pearson;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    T0,
    T1,
    T2,
    T3,
}

impl Tier {
    pub fn all() -> [Tier; 4] {
        [Tier::T0, Tier::T1, Tier::T2, Tier::T3]
    }
    pub fn name(self) -> &'static str {
        match self {
            Tier::T0 => "T0-exact",
            Tier::T1 => "T1-canonical",
            Tier::T2 => "T2-numeric-unit",
            Tier::T3 => "T3-containment",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Verdict {
    pub tier: Tier,
    pub accept: bool,
    pub evidence: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    None,
    Meter,
    Gram,
    Liter,
    Second,
    Percent,
    Usd,
    Eur,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quantity {
    pub value: i128, // scaled by 1e6 in base unit
    pub unit: Unit,
}

const SCALE: i128 = 1_000_000;

fn parse_decimal(s: &str) -> Option<i128> {
    let s = s.replace(',', "");
    if s.is_empty() {
        return None;
    }
    let (int, frac) = match s.split_once('.') {
        Some((a, b)) => (a, b),
        None => (s.as_str(), ""),
    };
    if int.is_empty() && frac.is_empty() {
        return None;
    }
    if !int.chars().all(|c| c.is_ascii_digit()) || !frac.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let ip: i128 = if int.is_empty() { 0 } else { int.parse().ok()? };
    let mut fp: i128 = 0;
    for (i, ch) in frac.chars().take(6).enumerate() {
        fp += (ch as u8 - b'0') as i128 * 10i128.pow(5 - i as u32);
    }
    Some(ip * SCALE + fp)
}

fn unit_of(tok: &str) -> Option<(Unit, i128)> {
    let t = tok.trim_end_matches('.');
    let (u, f): (Unit, i128) = match t {
        "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => (Unit::Meter, 1_000 * SCALE),
        "m" | "meter" | "meters" | "metre" | "metres" => (Unit::Meter, SCALE),
        "cm" => (Unit::Meter, SCALE / 100),
        "mm" => (Unit::Meter, SCALE / 1000),
        "kg" | "kilogram" | "kilograms" => (Unit::Gram, 1_000 * SCALE),
        "g" | "gram" | "grams" => (Unit::Gram, SCALE),
        "mg" => (Unit::Gram, SCALE / 1000),
        "l" | "liter" | "liters" | "litre" | "litres" => (Unit::Liter, SCALE),
        "ml" => (Unit::Liter, SCALE / 1000),
        "h" | "hr" | "hour" | "hours" => (Unit::Second, 3_600 * SCALE),
        "min" | "minute" | "minutes" => (Unit::Second, 60 * SCALE),
        "s" | "sec" | "second" | "seconds" => (Unit::Second, SCALE),
        "%" | "percent" => (Unit::Percent, SCALE),
        "$" | "usd" | "dollar" | "dollars" => (Unit::Usd, SCALE),
        "eur" | "euro" | "euros" => (Unit::Eur, SCALE),
        _ => return None,
    };
    Some((u, f))
}

/// Parse a numeric token, possibly with an attached unit suffix ("3000m").
fn parse_quantity_token(tok: &str, next: Option<&str>) -> Option<Quantity> {
    let cut = tok
        .char_indices()
        .find(|(_, c)| c.is_ascii_alphabetic() || *c == '%')
        .map(|(i, _)| i)
        .unwrap_or(tok.len());
    let (num, suffix) = tok.split_at(cut);
    let value = parse_decimal(num)?;
    let (unit, factor) = if !suffix.is_empty() {
        unit_of(suffix)?
    } else if let Some(n) = next {
        match unit_of(n) {
            Some((u, f)) if !u_is_currency_word(n) => (u, f),
            _ => (Unit::None, SCALE),
        }
    } else {
        (Unit::None, SCALE)
    };
    Some(Quantity { value: value * factor / SCALE, unit })
}

fn u_is_currency_word(_s: &str) -> bool {
    false
}

fn quantities(text: &str) -> Vec<Quantity> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if let Some(q) = parse_quantity_token(toks[i], toks.get(i + 1).copied()) {
            out.push(q);
            // Consume a separate unit token.
            if q.unit != Unit::None
                && toks
                    .get(i + 1)
                    .map(|t| unit_of(t).is_some() && !t.chars().any(|c| c.is_ascii_digit()))
                    .unwrap_or(false)
            {
                i += 2;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn month(s: &str) -> Option<u32> {
    let m = [
        "january", "february", "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december",
    ];
    m.iter().position(|x| *x == s).map(|i| i as u32 + 1)
}

fn number_word(s: &str) -> Option<&'static str> {
    Some(match s {
        "zero" => "0", "one" => "1", "two" => "2", "three" => "3", "four" => "4",
        "five" => "5", "six" => "6", "seven" => "7", "eight" => "8", "nine" => "9",
        "ten" => "10", "eleven" => "11", "twelve" => "12", "thirteen" => "13",
        "fourteen" => "14", "fifteen" => "15", "sixteen" => "16", "seventeen" => "17",
        "eighteen" => "18", "nineteen" => "19", "twenty" => "20", "thirty" => "30",
        "forty" => "40", "fifty" => "50", "sixty" => "60", "seventy" => "70",
        "eighty" => "80", "ninety" => "90", "hundred" => "100", "thousand" => "1000",
        _ => return None,
    })
}

fn tokenize(s: &str) -> Vec<String> {
    let mut t = s.to_lowercase().replace('&', " and ");
    t = t.replace('%', " % ").replace('$', " $ ").replace('€', " € ");
    let mut out = Vec::new();
    for raw in t.split_whitespace() {
        let tok: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || matches!(c, '.' | '-' | '/' | ':' | '%'))
            .collect();
        let tok = tok.trim_matches(|c: char| c == '.' || c == '-' || c == '/' || c == ':').to_string();
        if tok.is_empty() {
            continue;
        }
        out.push(tok);
    }
    out
}

fn normalize(s: &str) -> String {
    let toks = tokenize(s);
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let t = &toks[i];
        // ISO date.
        if t.len() == 10 && t.as_bytes()[4] == b'-' && t.as_bytes()[7] == b'-' {
            out.push(format!("date:{t}"));
            i += 1;
            continue;
        }
        // Month day year / day month year.
        if let Some(m) = month(t) {
            if i + 2 < toks.len() {
                if let (Ok(d), Ok(y)) = (toks[i + 1].parse::<u32>(), toks[i + 2].parse::<u32>()) {
                    out.push(format!("date:{y:04}-{m:02}-{d:02}"));
                    i += 3;
                    continue;
                }
            }
        }
        if i + 2 < toks.len() && toks[i + 1] == "of" {
            if let Some(m) = month(&toks[i + 2]) {
                if let (Ok(d), Some(y)) = (t.parse::<u32>(), toks.get(i + 3).and_then(|y| y.parse::<u32>().ok())) {
                    out.push(format!("date:{y:04}-{m:02}-{d:02}"));
                    i += 4;
                    continue;
                }
            }
        }
        if let Ok(d) = t.parse::<u32>() {
            if i + 2 < toks.len() {
                if let Some(m) = month(&toks[i + 1]) {
                    if let Ok(y) = toks[i + 2].parse::<u32>() {
                        out.push(format!("date:{y:04}-{m:02}-{d:02}"));
                        i += 3;
                        continue;
                    }
                }
            }
            let _ = d;
        }
        if let Some(w) = number_word(t) {
            out.push(w.to_string());
        } else if t == "a" || t == "an" || t == "the" {
            // drop articles
        } else if t == "percent" {
            out.push("%".into());
        } else {
            out.push(t.clone());
        }
        i += 1;
    }
    out.join(" ")
}

fn numeric_equal(a: &[Quantity], b: &[Quantity]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut a = a.to_vec();
    let mut b = b.to_vec();
    a.sort_by_key(|q| (q.unit as u8, q.value));
    b.sort_by_key(|q| (q.unit as u8, q.value));
    a == b
}

fn contains_tokens(gold: &str, pred: &str) -> bool {
    let g: Vec<&str> = gold.split_whitespace().collect();
    let p: Vec<&str> = pred.split_whitespace().collect();
    let (short, long) = if g.len() <= p.len() { (&g, &p) } else { (&p, &g) };
    if short.is_empty() {
        return false;
    }
    if short.len() == 1 && short[0].len() < 4 {
        return false;
    }
    long.windows(short.len()).any(|w| w == short.as_slice())
}

/// One tier of the ladder. Accept/Reject are certified claims; the ladder
/// records the first non-abstaining verdict.
pub fn certify_tier(gold: &str, pred: &str, tier: Tier) -> Verdict {
    match tier {
        Tier::T0 => Verdict {
            tier,
            accept: gold == pred,
            evidence: if gold == pred { "byte equal".into() } else { "byte differ".into() },
        },
        Tier::T1 => {
            let (g, p) = (normalize(gold), normalize(pred));
            if g == p {
                Verdict { tier, accept: true, evidence: format!("canonical equal: '{g}'") }
            } else if quantities(&g).is_empty() && quantities(&p).is_empty() {
                let shared = g.split_whitespace().any(|t| p.split_whitespace().any(|u| u == t));
                if !shared {
                    Verdict { tier, accept: false, evidence: "no shared token".into() }
                } else {
                    Verdict { tier, accept: false, evidence: "abstain".into() }
                }
            } else {
                Verdict { tier, accept: false, evidence: "abstain".into() }
            }
        }
        Tier::T2 => {
            let qg = quantities(&normalize(gold));
            let qp = quantities(&normalize(pred));
            if qg.is_empty() || qp.is_empty() {
                Verdict { tier, accept: false, evidence: "abstain".into() }
            } else if numeric_equal(&qg, &qp) {
                Verdict { tier, accept: true, evidence: format!("{qg:?} == {qp:?}") }
            } else {
                Verdict { tier, accept: false, evidence: format!("{qg:?} != {qp:?}") }
            }
        }
        Tier::T3 => {
            let (g, p) = (normalize(gold), normalize(pred));
            if contains_tokens(&g, &p) {
                Verdict { tier, accept: true, evidence: "token containment".into() }
            } else {
                Verdict { tier, accept: false, evidence: "abstain".into() }
            }
        }
    }
}

/// First accepting tier, or None (residual to a judge).
pub fn certify(gold: &str, pred: &str) -> Option<Verdict> {
    for t in Tier::all() {
        let v = certify_tier(gold, pred, t);
        if v.accept {
            return Some(v);
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Category {
    Text,
    Numeric,
    Date,
    Partial,
    NearMiss,
}

#[derive(Clone, Debug)]
pub struct Item {
    pub gold: String,
    pub pred: String,
    pub equivalent: bool,
    pub category: Category,
}

fn pick<'a>(rng: &mut Rng, xs: &'a [&'a str]) -> &'a str {
    xs[rng.range_usize(xs.len())]
}

/// Synthetic rows with known equivalence. Deliberate traps: T3 containment
/// accepts partial answers that the strict label rejects.
pub fn synth(n: usize, seed: u64) -> Vec<Item> {
    let mut rng = Rng::new(seed);
    let text_gold = ["paris", "lyon", "yes", "no", "the eiffel tower", "42nd street"];
    let text_eq = ["Paris.", "paris", "LYON", "Yes", "no.", "Eiffel Tower", "42nd Street"];
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        match rng.range_usize(5) {
            0 => {
                let g = pick(&mut rng, &text_gold);
                let p = pick(&mut rng, &text_eq);
                let equivalent = normalize(g) == normalize(p);
                rows.push(Item { gold: g.into(), pred: p.into(), equivalent, category: Category::Text });
            }
            1 => {
                let km = 1 + rng.range_usize(5);
                let g = format!("{km} km");
                let p = if rng.bernoulli(0.6) {
                    format!("{} m", km * 1000)
                } else {
                    format!("{} km", km)
                };
                rows.push(Item { gold: g, pred: p, equivalent: true, category: Category::Numeric });
            }
            2 => {
                let km = 1 + rng.range_usize(5);
                let other = 1 + rng.range_usize(9);
                rows.push(Item {
                    gold: format!("{km} km"),
                    pred: format!("{other} km"),
                    equivalent: km == other,
                    category: Category::NearMiss,
                });
            }
            3 => {
                let y = 2019 + rng.range_usize(4);
                let m = 1 + rng.range_usize(12);
                let d = 1 + rng.range_usize(28);
                let months = ["january","february","march","april","may","june","july","august","september","october","november","december"];
                let g = format!("{y}-{m:02}-{d:02}");
                let p = if rng.bernoulli(0.5) {
                    format!("{} {}, {}", months[(m - 1) as usize], d, y)
                } else {
                    format!("{y}-{m:02}-{:02}", 1 + rng.range_usize(28))
                };
                let equivalent = normalize(&g) == normalize(&p);
                rows.push(Item { gold: g, pred: p, equivalent, category: Category::Date });
            }
            _ => {
                // Partial answer: T3 containment will accept, strict label rejects.
                rows.push(Item {
                    gold: "Paris, France".into(),
                    pred: "Paris".into(),
                    equivalent: false,
                    category: Category::Partial,
                });
            }
        }
    }
    rows
}

#[derive(Clone, Debug, Default)]
pub struct TierAudit {
    pub tier: Tier,
    pub accepted: usize,
    pub false_accepts: usize,
    pub ucb: f64,
    pub certified: bool,
}

#[derive(Clone, Debug, Default)]
pub struct LadderAudit {
    pub tiers: Vec<TierAudit>,
    pub certified_upto: usize,
    pub covered: usize,
    pub false_accepts: usize,
    pub residual: usize,
    pub total: usize,
}

impl Default for Tier {
    fn default() -> Self {
        Tier::T0
    }
}

/// Fixed-sequence gatekeeping: certify tiers in order while the CP upper bound
/// on false accepts stays at or below alpha; stop at the first failure.
pub fn audit(rows: &[Item], alpha: f64) -> LadderAudit {
    let mut la = LadderAudit { total: rows.len(), ..Default::default() };
    let mut stop = false;
    for t in Tier::all() {
        let mut accepted = 0usize;
        let mut fa = 0usize;
        for r in rows {
            if let Some(v) = certify(&r.gold, &r.pred) {
                if v.tier == t {
                    accepted += 1;
                    if !r.equivalent {
                        fa += 1;
                    }
                }
            }
        }
        let ucb = if accepted == 0 { 0.0 } else { clopper_pearson(fa as u64, accepted as u64, 0.05).1 };
        let certified = !stop && ucb <= alpha;
        if !certified {
            stop = true;
        }
        la.tiers.push(TierAudit { tier: t, accepted, false_accepts: fa, ucb, certified });
        if certified {
            la.certified_upto += 1;
            la.covered += accepted;
            la.false_accepts += fa;
        }
    }
    la.residual = rows.iter().filter(|r| certify(&r.gold, &r.pred).is_none()).count();
    la
}

/// Judge-only comparator: a noisy binary judge on every item.
pub fn judge_only(rows: &[Item], se: f64, sp: f64, seed: u64) -> (usize, usize, usize) {
    let mut rng = Rng::new(seed);
    let (mut accepted, mut fa, mut calls) = (0usize, 0usize, 0usize);
    for r in rows {
        calls += 1;
        let p_accept = if r.equivalent { se } else { 1.0 - sp };
        if rng.bernoulli(p_accept) {
            accepted += 1;
            if !r.equivalent {
                fa += 1;
            }
        }
    }
    (accepted, fa, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_tier_handles_surface_variants() {
        assert!(certify_tier("Paris", "paris.", Tier::T1).accept);
        assert!(certify_tier("the Eiffel Tower", "eiffel tower", Tier::T1).accept);
        assert_eq!(certify("Paris", "paris").unwrap().tier, Tier::T1);
    }

    #[test]
    fn numeric_tier_converts_units() {
        assert!(certify_tier("3 km", "3000 m", Tier::T2).accept);
        assert!(certify_tier("3 km", "3 kilometers", Tier::T2).accept);
        assert!(!certify_tier("3 km", "3 kg", Tier::T2).accept);
        assert!(certify("3 km", "3000 m").is_some());
    }

    #[test]
    fn date_normalization() {
        assert_eq!(normalize("January 5, 2020"), normalize("2020-01-05"));
        assert_ne!(normalize("January 5, 2020"), normalize("2020-05-01"));
    }

    #[test]
    fn containment_accepts_partial_answer() {
        let v = certify_tier("Paris, France", "Paris", Tier::T3);
        assert!(v.accept, "{v:?}");
    }

    #[test]
    fn gatekeeping_refuses_unsound_tier() {
        let rows = synth(600, 5);
        let la = audit(&rows, 0.05);
        assert!(!la.tiers.is_empty());
        // T3 is the deliberately over-eager tier: it must not be certified if
        // its CP upper bound exceeds alpha.
        let t3 = la.tiers.iter().find(|t| t.tier == Tier::T3).unwrap();
        if t3.accepted > 0 {
            assert!(t3.ucb > 0.05, "expected T3 unsound, ucb {}", t3.ucb);
            assert!(!t3.certified);
        }
    }

    #[test]
    fn certified_tiers_have_bounded_false_accepts() {
        let rows = synth(800, 9);
        let la = audit(&rows, 0.05);
        for t in la.tiers.iter().filter(|t| t.certified) {
            assert!(t.ucb <= 0.05);
        }
    }
}
