//! Typed context package (§9): a bounded working set with provenance,
//! computed values kept separate from evidence, and explicit verification.
//! Unverified computed values are labelled, never silently promoted to facts.
//!
//! Assembly is Rust's job: it is a loop over retrieved hits with exact byte
//! fetches, identity dedup, a byte budget and version-conflict detection.
//! The excerpt keeps the archive's byte-per-character convention (latin-1,
//! one char per stored byte), so a consumer that slices the package by
//! character offsets gets the same characters it would get from the stored
//! document - a lossy UTF-8 decode would turn an accented byte into U+FFFD
//! and break the offset identity the package exists to preserve.

use crate::{Archive, Hit, Query, QueryScope, SourceRef};
use std::collections::{BTreeMap, HashSet};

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
    /// The excerpt is a prefix of the section (the section is longer than the
    /// per-item read cap). `source` still names the whole section, and
    /// `excerpt.len()` bytes were read.
    pub truncated: bool,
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

/// The archive's one-byte-per-character text form: byte 0xE9 is 'é', not a
/// UTF-8 replacement. Offsets stay character offsets, matching the consumer.
fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| b as char).collect()
}

impl ContextPackage {
    /// Assemble a package for one query under a scope, the same way the
    /// `context` CLI and daemon op do: search, then build over the hits.
    pub fn from_query(arch: &Archive, intent: &str, query: &str, k: usize,
                      budget_bytes: usize, scope: &QueryScope) -> Result<Self, crate::Error> {
        let q = Query { text: query.to_string(), scope: scope.clone() };
        let hits = arch.search_query(&q, k);
        if hits.is_empty() {
            return Ok(Self::abstain(intent, query));
        }
        Self::build(arch, intent, query, &hits, budget_bytes, Vec::new())
    }

    pub fn build(arch: &Archive, intent: &str, scope: &str, hits: &[Hit],
                 budget_bytes: usize, computed: Vec<ComputedValue>) -> Result<Self, crate::Error> {
        // Each item is read under the same cap as one whole document-context
        // budget (never unbounded): a 60 MB single-section document must not
        // become a 60 MB excerpt just because it is the first hit. The floor
        // keeps a useful prefix when the caller's budget is tiny.
        Self::build_capped(arch, intent, scope, hits, budget_bytes,
                          budget_bytes.max(4096) as u64, computed)
    }

    /// `build` with an explicit per-item read cap: at most `max_item_bytes` of
    /// each section are fetched, and the item is marked `truncated` when the
    /// section continues past it.
    pub fn build_capped(arch: &Archive, intent: &str, scope: &str, hits: &[Hit],
                        budget_bytes: usize, max_item_bytes: u64,
                        computed: Vec<ComputedValue>) -> Result<Self, crate::Error> {
        let mut evidence: Vec<EvidenceItem> = Vec::new();
        let mut used = 0usize;
        let mut dropped = 0usize;
        // Identity dedup in a set: the same span can arrive from two channels,
        // and a linear `seen.contains` turns a k-hit package quadratic.
        let mut seen: HashSet<(String, u32, u64, u64)> = HashSet::new();
        for h in hits {
            let key = (h.source.doc_id.clone(), h.source.version, h.source.start, h.source.end);
            if !seen.insert(key) { continue; }
            let mut read_ref = h.source.clone();
            read_ref.end = h.source.start
                + (h.source.end - h.source.start).min(max_item_bytes.max(1));
            let truncated = read_ref.end < h.source.end;
            let bytes = arch.fetch(&read_ref)?;
            // Budget with a floor: the first item is always admitted, so an
            // oversized only hit still yields a package whose drop is visible.
            if used + bytes.len() > budget_bytes && !evidence.is_empty() {
                dropped += 1;
                continue;
            }
            used += bytes.len();
            evidence.push(EvidenceItem {
                source: h.source.clone(),
                excerpt: latin1(&bytes),
                role: EvidenceRole::Evidence,
                score: h.score,
                truncated,
            });
        }
        // Conflicts: same document + same section heading from different
        // versions. Collected per section and reported in sorted order, so the
        // package's conflict list does not depend on retrieval order.
        let mut by_section: BTreeMap<(String, String), Vec<u32>> = BTreeMap::new();
        for ev in &evidence {
            if !ev.source.section.is_empty() {
                by_section
                    .entry((ev.source.doc_id.clone(), ev.source.section.clone()))
                    .or_default()
                    .push(ev.source.version);
            }
        }
        let mut conflicts = Vec::new();
        for ((doc_id, section), mut versions) in by_section {
            versions.sort_unstable();
            versions.dedup();
            for i in 0..versions.len() {
                for j in i + 1..versions.len() {
                    conflicts.push(format!("{}#{} versions {} vs {}",
                                           doc_id, section, versions[i], versions[j]));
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
                "{{\"doc_id\":{},\"version\":{},\"start\":{},\"end\":{},\"section\":{},\"role\":{},\"score\":{:.6},\"excerpt\":{},\"truncated\":{}}}",
                crate::json_str(&ev.source.doc_id), ev.source.version, ev.source.start, ev.source.end,
                crate::json_str(&ev.source.section),
                crate::json_str(match ev.role { EvidenceRole::Input => "input", EvidenceRole::Output => "output", EvidenceRole::Evidence => "evidence" }),
                ev.score, crate::json_str(&ev.excerpt), ev.truncated));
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

    /// The hand-rolled emitter must stay balanced JSON: the package is
    /// consumed by the Python adapter and the CLI, and an extra closing
    /// brace is invisible to `contains` assertions but fatal to a parser.
    #[test]
    fn to_json_is_balanced() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let comp = vec![ComputedValue { name: "n".into(), value: "1".into(),
            complete_population: true, refs: vec![hits[0].source.clone()],
            arithmetic_verified: true }];
        for pkg in [ContextPackage::abstain("q", "s"),
                    ContextPackage::build(&arch, "q", "s", &hits, 100000, comp).unwrap()] {
            let json = pkg.to_json();
            let mut depth = 0i32;
            let mut in_str = false;
            let mut escape = false;
            for c in json.chars() {
                if in_str {
                    if escape { escape = false; }
                    else if c == '\\' { escape = true; }
                    else if c == '"' { in_str = false; }
                    continue;
                }
                match c {
                    '"' => in_str = true,
                    '{' | '[' => depth += 1,
                    '}' | ']' => depth -= 1,
                    _ => {}
                }
                assert!(depth >= 0, "unbalanced at {c}: {json}");
            }
            assert_eq!(depth, 0, "unbalanced package: {json}");
            assert!(!in_str);
        }
    }

    fn versioned_setup() -> (A, PathBuf, SourceRef, SourceRef) {
        let base = std::env::temp_dir().join(format!("rebar-ctxv-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let path = src.join("ledger.md");
        std::fs::write(&path, "# Finance > Q3\nsales 30\n# Other\nunrelated\n").unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&path, None).unwrap();
        let v1 = arch.sections().into_iter().find(|s| s.section.contains("Q3")).unwrap();
        std::fs::write(&path, "# Finance > Q3\nsales 30 and 12\n# Other\nunrelated\n").unwrap();
        arch.ingest(&path, None).unwrap();
        let v2 = arch.sections().into_iter().find(|s| s.section.contains("Q3")).unwrap();
        assert_eq!(v1.doc_id, v2.doc_id);
        assert_eq!(v1.section, v2.section);
        assert_ne!(v1.version, v2.version);
        (arch, base, v1, v2)
    }

    fn hit(src: &SourceRef, score: f64) -> Hit {
        Hit { source: src.clone(), score, channels: vec!["bm25".into()] }
    }

    #[test]
    fn multi_version_conflict_is_reported_not_resolved() {
        let (arch, _b, v1, v2) = versioned_setup();
        let hits = vec![hit(&v1, 0.9), hit(&v2, 0.8)];
        let pkg = ContextPackage::build(&arch, "diff", "scope", &hits, 100000, vec![]).unwrap();
        assert_eq!(pkg.evidence.len(), 2);
        assert!(pkg.verification.source_versions_valid);
        assert_eq!(pkg.verification.conflicts.len(), 1);
        assert!(pkg.verification.conflicts[0].contains("versions 1 vs 2"),
                "{}", pkg.verification.conflicts[0]);
        // both versions stay in the package: nothing silently picks the newer one
        let vers: Vec<u32> = pkg.evidence.iter().map(|e| e.source.version).collect();
        assert!(vers.contains(&v1.version) && vers.contains(&v2.version));
    }

    #[test]
    fn distinct_documents_do_not_conflict() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let pkg = ContextPackage::build(&arch, "compare", "scope", &hits, 100000, vec![]).unwrap();
        assert!(pkg.verification.conflicts.is_empty());
        assert!(pkg.verification.source_versions_valid);
    }

    #[test]
    fn budget_drop_is_counted_and_floor_keeps_one() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        assert!(hits.len() >= 2);
        let pkg = ContextPackage::build(&arch, "q", "s", &hits, 1, vec![]).unwrap();
        assert_eq!(pkg.evidence.len(), 1);        // the floor admits one
        assert!(pkg.verification.dropped_by_budget >= 1);
    }

    #[test]
    fn per_item_cap_bounds_the_read_and_marks_truncation() {
        let (arch, _b) = setup();
        let hits = arch.search("evidence span", 5);
        let pkg = ContextPackage::build_capped(
            &arch, "q", "s", &hits, 100000, 8, vec![]).unwrap();
        assert_eq!(pkg.evidence[0].excerpt.len(), 8);   // latin-1: chars == bytes
        assert!(pkg.evidence[0].truncated);
        // provenance still names the whole section, not the prefix
        assert_eq!(pkg.evidence[0].source.end, hits[0].source.end);
        assert!(pkg.verification.source_versions_valid);
        // a section shorter than the cap is not marked truncated
        let pkg2 = ContextPackage::build(&arch, "q", "s", &hits, 1 << 20, vec![]).unwrap();
        assert!(pkg2.evidence.iter().all(|e| !e.truncated));
    }

    #[test]
    fn excerpt_preserves_latin1_bytes() {
        let base = std::env::temp_dir().join(format!("rebar-ctxl-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().subsec_nanos()));
        let src = base.join("src");
        std::fs::create_dir_all(&src).unwrap();
        let path = src.join("accent.md");
        // archive text is latin-1: 0xE9 is 'é'
        std::fs::write(&path, b"# Cafe\ncaf\xe9 note\n").unwrap();
        let mut arch = A::create(&base.join("arch")).unwrap();
        arch.ingest(&path, None).unwrap();
        let hits = arch.search("cafe", 3);
        let pkg = ContextPackage::build(&arch, "q", "s", &hits, 100000, vec![]).unwrap();
        assert!(pkg.evidence[0].excerpt.contains('é'),
                "{:?}", pkg.evidence[0].excerpt);
        assert!(!pkg.evidence[0].excerpt.contains('\u{fffd}'));
    }
}
