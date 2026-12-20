//! Deterministic benchmark: writer-tagged deletion vs claim-support revocation.
//!
//! 40 cases, each with two sources A and B and six claims. Revoking A is the
//! intervention. We count over-retention (revoked content still answerable),
//! over-redaction (content still supported but lost), wrong answers, and tokens.

use std::collections::BTreeMap;

use revoke_mem::{Answer, Store, Version};

#[derive(Default)]
struct Metrics {
    over_retention: usize,
    over_redaction: usize,
    wrong: usize,
    undetermined: usize,
    tokens: usize,
}

fn main() {
    let cases = 40u32;
    let mut base = Metrics::default();
    let mut support = Metrics::default();
    let mut support_undet_reasons: BTreeMap<&'static str, usize> = BTreeMap::new();

    for c in 0..cases {
        let a = 2 * c;
        let b = 2 * c + 1;
        let v0 = 100 + c as i64;
        let v1 = 200 + c as i64;
        let v2 = 300 + c as i64;
        let v3a = 400 + c as i64;
        let v3b = 500 + c as i64;
        let v4a = 600 + c as i64;
        let v4b = 700 + c as i64;
        let v5a = 800 + c as i64;
        let v5b = 900 + c as i64;

        // ---- Support-set store (the proposed design) ----
        let mut s = Store::new();
        s.write(Version::new(0, v0, a, 5, 1), false); // A only
        s.write(Version::new(1, v1, b, 5, 1), false); // B only
        s.write(Version::new(2, v2, a, 5, 1).with_support(&[a, b]), false); // shared
        s.write(Version::new(3, v3a, a, 5, 1), false); // B dominates: later, same authority
        s.write(Version::new(3, v3b, b, 5, 2), false);
        s.write(Version::new(4, v4a, a, 7, 1), false); // incomparable: higher authority earlier
        s.write(Version::new(4, v4b, b, 5, 2), false);
        s.write(Version::new(5, v5a, a, 5, 1).with_deps(&[(0, v0)]), false);
        s.write(Version::new(5, v5b, b, 5, 1), false);
        s.revoke(a);

        // live asserted values per key, for wrong-answer checks
        let mut live: BTreeMap<u32, Vec<i64>> = BTreeMap::new();
        for v in &s.versions {
            live.entry(v.key).or_default().push(v.value);
        }
        support.tokens += s.versions.len() * revoke_mem::TOKENS_PER_VERSION
            + s.repairs().len() * revoke_mem::TOKENS_PER_REPAIR;
        for key in 0..6u32 {
            match s.certain(key) {
                Answer::Certain(v) => {
                    if !live.get(&key).map_or(false, |vals| vals.contains(&v)) {
                        support.wrong += 1;
                    }
                }
                Answer::Undetermined { reason, .. } => {
                    support.undetermined += 1;
                    let name = match reason {
                        revoke_mem::Reason::Conflict => "conflict",
                        revoke_mem::Reason::NoConsistentRepair => "no_repair",
                        revoke_mem::Reason::Missing => "missing",
                    };
                    *support_undet_reasons.entry(name).or_default() += 1;
                }
                Answer::Withheld => {}
            }
        }
        // Over-retention: a key with no live supporter but answered.
        for key in 0..6u32 {
            let has_support = s.versions.iter().any(|v| v.key == key);
            if !has_support && matches!(s.certain(key), Answer::Certain(_)) {
                support.over_retention += 1;
            }
            if has_support && matches!(s.certain(key), Answer::Undetermined { reason: revoke_mem::Reason::Missing, .. }) {
                support.over_redaction += 1;
            }
        }

        // ---- Baseline: one record per claim, tagged with a single writer, ----
        // ---- plus a merged summary written by B. Delete by writer.        ----
        #[derive(Clone)]
        struct Rec {
            key: u32,
            value: i64,
            writer: u32,
        }
        let mut recs: Vec<Rec> = vec![
            Rec { key: 0, value: v0, writer: a },
            Rec { key: 1, value: v1, writer: b },
            Rec { key: 2, value: v2, writer: if c % 2 == 0 { b } else { a } },
            Rec { key: 3, value: v3b, writer: b },
            Rec { key: 4, value: v4b, writer: b },
            Rec { key: 5, value: v5b, writer: b },
            // merged summary: B's record contains A's exclusive content
            Rec { key: 0, value: v0, writer: b },
        ];
        recs.retain(|r| r.writer != a);
        let mut latest: BTreeMap<u32, i64> = BTreeMap::new();
        for r in &recs {
            latest.insert(r.key, r.value);
        }
        base.tokens += recs.len() * 8;
        for key in 0..6u32 {
            let live_vals: Vec<i64> = {
                let mut v = Vec::new();
                if key == 0 {
                    // no live source asserts key 0 after revocation
                }
                if key == 1 {
                    v.push(v1);
                }
                if key == 2 {
                    v.push(v2);
                }
                if key == 3 {
                    v.push(v3a); v.push(v3b);
                }
                if key == 4 {
                    v.push(v4a); v.push(v4b);
                }
                if key == 5 {
                    v.push(v5a); v.push(v5b);
                }
                v
            };
            match latest.get(&key) {
                Some(&v) => {
                    if !live_vals.contains(&v) {
                        base.wrong += 1;
                        if key == 0 {
                            base.over_retention += 1;
                        }
                    }
                }
                None => {
                    if !live_vals.is_empty() {
                        base.over_redaction += 1;
                    }
                }
            }
        }
    }

    let json = format!(
        "{{\n  \"cases\": {cases},\n  \"baseline_writer_delete\": {{\"over_retention\": {}, \"over_redaction\": {}, \"wrong_answers\": {}, \"tokens\": {}}},\n  \"support_revoke\": {{\"over_retention\": {}, \"over_redaction\": {}, \"wrong_answers\": {}, \"undetermined\": {}, \"tokens\": {}, \"undetermined_reasons\": {{{}}}}},\n  \"extra_tokens_per_case\": {:.1}\n}}\n",
        base.over_retention,
        base.over_redaction,
        base.wrong,
        base.tokens,
        support.over_retention,
        support.over_redaction,
        support.wrong,
        support.undetermined,
        support.tokens,
        support_undet_reasons
            .iter()
            .map(|(k, v)| format!("\"{k}\": {v}"))
            .collect::<Vec<_>>()
            .join(", "),
        (support.tokens as f64 - base.tokens as f64) / cases as f64,
    );
    std::fs::create_dir_all("results").ok();
    std::fs::write("results/bench.json", &json).expect("write results/bench.json");
    println!("{json}");
}
