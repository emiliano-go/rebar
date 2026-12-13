//! Typed context package (§9): a bounded working set with provenance,
//! computed values kept separate from evidence, and explicit verification.
//! Unverified computed values are labelled, never silently promoted to facts.

use crate::{Archive, Hit, SourceRef};

#[derive(Clone, Debug, PartialEq)]
pub enum EvidenceRole {
    Input,
    Output,
    Evidence,
}

#[derive(Clone, Debug)]
pub struct Task {
    pub intent: String,
    pub scope: String,
}

#[derive(Clone, Debug)]
pub struct EvidenceItem {
    pub source: SourceRef,
    pub excerpt: String,
    pub role: EvidenceRole,
    pub score: f64,
}

#[derive(Clone, Debug)]
pub struct ComputedValue {
    pub name: String,
    pub value: String,
    pub complete_population: bool,
    pub refs: Vec<SourceRef>,
    pub arithmetic_verified: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Verification {
    pub complete_population: bool,
    pub source_versions_valid: bool,
    pub arithmetic_reconciled: bool,
    pub conflicts: Vec<String>,
    pub abstained: bool,
    pub dropped_by_budget: usize,
}

#[derive(Clone, Debug)]
pub struct ContextPackage {
    pub task: Task,
    pub evidence: Vec<EvidenceItem>,
    pub computed: Vec<ComputedValue>,
    pub verification: Verification,
}

impl ContextPackage {
    pub fn build(arch: &Archive, intent: &str, scope: &str, hits: &[Hit],
                 budget_bytes: usize, computed: Vec<ComputedValue>) -> Result<Self, crate::Error> {
        let mut evidence: Vec<EvidenceItem> = Vec::new();
        let mut used = 0usize;
        let mut dropped = 0usize;
        let mut seen: Vec<(String, u32, u64, u64)> = Vec::new();
        for h in hits {
            let key = (h.source.doc_id.clone(), h.source.version, h.source.start, h.source.end);
            if seen.contains(&key) { continue; }
            seen.push(key);
            let bytes = arch.fetch(&h.source)?;
            if used + bytes.len() > budget_bytes && !evidence.is_empty() {
                dropped += 1;
                continue;
            }
            used += bytes.len();
            evidence.push(EvidenceItem {
                source: h.source.clone(),
                excerpt: String::from_utf8_lossy(&bytes).into_owned(),
                role: EvidenceRole::Evidence,
                score: h.score,
            });
        }
        // conflicts: same doc+section heading evidence from different versions
        let mut conflicts = Vec::new();
        for i in 0..evidence.len() {
            for j in i+1..evidence.len() {
                let (a, b) = (&evidence[i].source, &evidence[j].source);
                if a.doc_id == b.doc_id && !a.section.is_empty() && a.section == b.section
                    && a.version != b.version {
                    let msg = format!("{}#{} versions {} vs {}", a.doc_id, a.section, a.version, b.version);
                    if !conflicts.contains(&msg) { conflicts.push(msg); }
                }
            }
        }
        // verification
        let mut versions_valid = true;
        for ev in &evidence {
            if arch.verify_ref(&ev.source).is_err() { versions_valid = false; }
        }
        let mut complete = !computed.is_empty();
        let mut arith = true;
        for c in &computed {
            if !c.complete_population { complete = false; }
            if !c.arithmetic_verified { arith = false; }
            for r in &c.refs {
                if arch.verify_ref(r).is_err() { versions_valid = false; }
            }
        }
        if computed.is_empty() { complete = false; arith = true; }
        Ok(ContextPackage {
            task: Task { intent: intent.into(), scope: scope.into() },
            evidence,
            computed,
            verification: Verification {
                complete_population: complete,
                source_versions_valid: versions_valid,
                arithmetic_reconciled: arith,
                conflicts,
                abstained: false,
                dropped_by_budget: dropped,
            },
        })
    }

    pub fn abstain(intent: &str, scope: &str) -> Self {
        ContextPackage {
            task: Task { intent: intent.into(), scope: scope.into() },
            evidence: Vec::new(),
            computed: Vec::new(),
            verification: Verification {
                complete_population: false,
                source_versions_valid: true,
                arithmetic_reconciled: true,
                conflicts: Vec::new(),
                abstained: true,
                dropped_by_budget: 0,
            },
        }
    }

    pub fn to_json(&self) -> String {
        let mut o = String::new();
        o.push_str("{\"task\":{\"intent\":");
        o.push_str(&crate::json_str(&self.task.intent));
        o.push_str(",\"scope\":");
        o.push_str(&crate::json_str(&self.task.scope));
        o.push_str("},\"evidence\":[");
        for (i, ev) in self.evidence.iter().enumerate() {
            if i > 0 { o.push(','); }
            o.push_str(&format!(
                "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"role\":{},\"score\":{:.6},\"excerpt\":{}}}",
                crate::json_str(&ev.source.doc_id), ev.source.version, ev.source.start, ev.source.end,
                crate::json_str(&ev.source.section),
                crate::json_str(match ev.role { EvidenceRole::Input => "input", EvidenceRole::Output => "output", EvidenceRole::Evidence => "evidence" }),
                ev.score, crate::json_str(&ev.excerpt)));
        }
        o.push_str("],\"computed\":[");
        for (i, c) in self.computed.iter().enumerate() {
            if i > 0 { o.push(','); }
            o.push_str(&format!(
                "{{\"name\":{},\"value\":{},\"complete_population\":{},\"arithmetic_verified\":{},\"refs\":[",
                crate::json_str(&c.name), crate::json_str(&c.value),
                c.complete_population, c.arithmetic_verified));
            for (j, r) in c.refs.iter().enumerate() {
                if j > 0 { o.push(','); }
                o.push_str(&format!("{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{}}}",
                    crate::json_str(&r.doc_id), r.version, r.start, r.end, crate::json_str(&r.section)));
            }
            o.push_str("]}");
        }
        o.push_str(&format!(
            "],\"verification\":{{\"complete_population\":{},\"source_versions_valid\":{},\"arithmetic_reconciled\":{},\"abstained\":{},\"dropped_by_budget\":{},\"conflicts\":[{}]}}}}",
            self.verification.complete_population, self.verification.source_versions_valid,
            self.verification.arithmetic_reconciled, self.verification.abstained,
            self.verification.dropped_by_budget,
            self.verification.conflicts.iter().map(|c| crate::json_str(c)).collect::<Vec<_>>().join(",")));
        o.push('}');
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Archive as A;
    use std::path::PathBuf;
    fn setup() -> (A, PathBuf) {
        let base = std::env::temp_dir().join(format!("rebar-ctx-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        std::fs::write(src.join("d.md"), "# A\nfirst evidence span text\n# B\nsecond evidence span text padding padding padding\n").unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&src.join("d.md"), None).unwrap();
        (arch, base)
    }
    #[test]
    fn budget_dedup_and_json() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        assert!(!hits.is_empty());
        let dup = hits.clone();
        let mut all = hits.clone(); all.extend(dup.clone());
        let pkg = ContextPackage::build(&arch, "compare", "scope1", &all, 40, vec![]).unwrap();
        // deduped and at least first kept; extras dropped or deduped
        assert!(!pkg.evidence.is_empty());
        assert!(pkg.verification.source_versions_valid);
        let json = pkg.to_json();
        assert!(json.contains("\"intent\":\"compare\""));
        assert!(json.contains("\"evidence\""));
        assert!(json.contains("\"verification\""));
    }
    #[test]
    fn unverified_computed_not_promoted() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let comp = vec![ComputedValue { name: "total".into(), value: "999".into(),
            complete_population: false, refs: vec![hits[0].source.clone()], arithmetic_verified: false }];
        let pkg = ContextPackage::build(&arch, "sum", "", &hits, 100000, comp).unwrap();
        assert!(!pkg.verification.complete_population);
        assert!(!pkg.verification.arithmetic_reconciled);
        // computed stays in its own field, not in evidence
        assert_eq!(pkg.computed[0].value, "999");
        assert!(pkg.evidence.iter().all(|e| e.excerpt.contains("evidence")));
    }
    #[test]
    fn abstain_package() {
        let pkg = ContextPackage::abstain("q", "s");
        assert!(pkg.verification.abstained);
        assert!(pkg.evidence.is_empty());
    }
}
