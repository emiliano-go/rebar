//! revoke-mem: claim-support memory with revocation, withholding and
//! incognito writes, plus certain answers over partially ordered versions.
//!
//! The central object is a claim *support set*: which sources assert a claim.
//! Revoking a source prunes it from every support set and drops only claims left
//! with no supporter. Deleting by writer instead loses claims that other sources
//! still support (over-redaction) or keeps merged summaries whose content came
//! from the revoked source (over-retention).

use std::collections::{BTreeMap, BTreeSet};

pub type Source = u32;
pub type Key = u32;

pub const TOKENS_PER_VERSION: usize = 8;
pub const TOKENS_PER_REPAIR: usize = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Version {
    pub key: Key,
    pub value: i64,
    pub source: Source,
    pub authority: u8,
    pub valid_from: i64,
    pub support: BTreeSet<Source>,
    /// This value is only admissible if `key` has `value`.
    pub deps: Vec<(Key, i64)>,
}

impl Version {
    pub fn new(key: Key, value: i64, source: Source, authority: u8, valid_from: i64) -> Self {
        Version {
            key,
            value,
            source,
            authority,
            valid_from,
            support: [source].into_iter().collect(),
            deps: Vec::new(),
        }
    }
    pub fn with_support(mut self, support: &[Source]) -> Self {
        self.support = support.iter().copied().collect();
        self
    }
    pub fn with_deps(mut self, deps: &[(Key, i64)]) -> Self {
        self.deps = deps.to_vec();
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    Conflict,
    NoConsistentRepair,
    Missing,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    Certain(i64),
    Undetermined { reason: Reason, candidates: Vec<i64> },
    Withheld,
}

#[derive(Clone, Debug, Default)]
pub struct Store {
    pub versions: Vec<Version>,
    pub withheld: BTreeSet<Key>,
    /// Writes made during an incognito session; never merged into `versions`.
    pub incognito: Vec<Version>,
}

impl Store {
    pub fn new() -> Self {
        Store::default()
    }

    pub fn write(&mut self, v: Version, incognito: bool) {
        if incognito {
            self.incognito.push(v);
        } else {
            self.versions.push(v);
        }
    }

    /// Correct revocation: prune the source from support sets, drop unsupported.
    pub fn revoke(&mut self, source: Source) -> usize {
        let before = self.versions.len();
        for v in &mut self.versions {
            v.support.remove(&source);
        }
        self.versions.retain(|v| !v.support.is_empty());
        before - self.versions.len()
    }

    /// What most systems do: delete records written by the source.
    pub fn delete_by_writer(&mut self, source: Source) -> usize {
        let before = self.versions.len();
        self.versions.retain(|v| v.source != source);
        before - self.versions.len()
    }

    pub fn withhold(&mut self, key: Key) {
        self.withheld.insert(key);
    }

    pub fn release(&mut self, key: Key) {
        self.withheld.remove(&key);
    }

    pub fn end_incognito(&mut self) {
        self.incognito.clear();
    }

    pub fn live_versions(&self, key: Key) -> Vec<&Version> {
        let mut v: Vec<&Version> = self.versions.iter().filter(|v| v.key == key).collect();
        v.sort_by_key(|v| (v.value, v.source, v.authority, v.valid_from));
        v
    }

    /// Product order on (authority, valid time): a dominates b when it is at
    /// least as authoritative and at least as recent, and strictly better in one.
    pub fn dominates(a: &Version, b: &Version) -> bool {
        let ge = a.authority >= b.authority && a.valid_from >= b.valid_from;
        let strict = a.authority > b.authority || a.valid_from > b.valid_from;
        ge && strict
    }

    fn maximal(&self, key: Key) -> Vec<&Version> {
        let vs = self.live_versions(key);
        vs.iter()
            .filter(|a| !vs.iter().any(|b| Store::dominates(b, a)))
            .copied()
            .collect()
    }

    /// All preferred repairs: one maximal version per populated key, consistent
    /// with dependency rules.
    pub fn repairs(&self) -> Vec<BTreeMap<Key, i64>> {
        let keys: Vec<Key> = {
            let mut ks: Vec<Key> = self.versions.iter().map(|v| v.key).collect();
            ks.sort_unstable();
            ks.dedup();
            ks
        };
        let mut out = Vec::new();
        let mut cur = BTreeMap::new();
        self.repair_rec(&keys, 0, &mut cur, &mut out);
        out
    }

    fn repair_rec(
        &self,
        keys: &[Key],
        i: usize,
        cur: &mut BTreeMap<Key, i64>,
        out: &mut Vec<BTreeMap<Key, i64>>,
    ) {
        if i == keys.len() {
            out.push(cur.clone());
            return;
        }
        let key = keys[i];
        let maximal = self.maximal(key);
        if maximal.is_empty() {
            self.repair_rec(keys, i + 1, cur, out);
            return;
        }
        for v in maximal {
            let ok = v.deps.iter().all(|(k, val)| cur.get(k) == Some(val));
            if !ok {
                continue;
            }
            cur.insert(key, v.value);
            self.repair_rec(keys, i + 1, cur, out);
            cur.remove(&key);
        }
    }

    /// Certain answer for a key: the value only if every repair agrees.
    pub fn certain(&self, key: Key) -> Answer {
        if self.withheld.contains(&key) {
            return Answer::Withheld;
        }
        if self.live_versions(key).is_empty() {
            return Answer::Undetermined { reason: Reason::Missing, candidates: vec![] };
        }
        let repairs = self.repairs();
        if repairs.is_empty() {
            return Answer::Undetermined { reason: Reason::NoConsistentRepair, candidates: vec![] };
        }
        let mut vals: Vec<i64> = repairs.iter().filter_map(|r| r.get(&key).copied()).collect();
        vals.sort_unstable();
        vals.dedup();
        if vals.len() == 1 && repairs.iter().all(|r| r.get(&key) == Some(&vals[0])) {
            Answer::Certain(vals[0])
        } else {
            Answer::Undetermined { reason: Reason::Conflict, candidates: vals }
        }
    }

    /// Token cost of answering `key`: versions read plus repairs enumerated.
    pub fn read_cost(&self, key: Key) -> usize {
        self.live_versions(key).len() * TOKENS_PER_VERSION
            + self.repairs().len() * TOKENS_PER_REPAIR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st() -> Store {
        let mut s = Store::new();
        s.write(Version::new(1, 10, 0, 5, 1).with_support(&[0, 1]), false);
        s.write(Version::new(1, 20, 1, 5, 2).with_support(&[1]), false);
        s.write(Version::new(2, 30, 0, 5, 1).with_support(&[0]), false);
        s.write(Version::new(3, 40, 0, 5, 1).with_support(&[0, 1]), false);
        s
    }

    #[test]
    fn revoke_keeps_shared_and_removes_exclusive() {
        let mut s = st();
        s.revoke(0);
        assert_eq!(s.live_versions(1).len(), 2, "both versions survive via B's support");
        assert_eq!(s.certain(1), Answer::Certain(20), "later same-authority version dominates");
        assert!(s.live_versions(2).is_empty());
        assert!(s.live_versions(3).len() == 1);
    }

    #[test]
    fn delete_by_writer_redacts_shared_claims() {
        let mut s = st();
        s.delete_by_writer(0);
        assert!(s.live_versions(3).is_empty(), "shared claim was over-redacted");
    }

    #[test]
    fn revoke_is_idempotent_and_commutative() {
        let mut a = st();
        a.revoke(0);
        let once = a.versions.clone();
        a.revoke(0);
        assert_eq!(once, a.versions);

        let mut b = st();
        b.revoke(0);
        b.revoke(1);
        let mut c = st();
        c.revoke(1);
        c.revoke(0);
        let mut bs = b.versions.clone();
        let mut cs = c.versions.clone();
        bs.sort_by_key(|v| (v.key, v.value, v.source));
        cs.sort_by_key(|v| (v.key, v.value, v.source));
        assert_eq!(bs, cs);
    }

    #[test]
    fn withhold_hides_then_release_restores() {
        let mut s = st();
        s.withhold(1);
        assert_eq!(s.certain(1), Answer::Withheld);
        s.release(1);
        assert_eq!(s.certain(1), Answer::Certain(20));
    }

    #[test]
    fn incognito_writes_are_not_persisted() {
        let mut s = st();
        s.write(Version::new(9, 99, 0, 5, 9), true);
        assert!(s.live_versions(9).is_empty());
        s.end_incognito();
        assert!(s.incognito.is_empty());
    }

    #[test]
    fn certain_answer_is_sound_over_all_repairs() {
        let s = st();
        if let Answer::Certain(v) = s.certain(1) {
            assert!(s.repairs().iter().all(|r| r.get(&1) == Some(&v)));
        } else {
            panic!("expected a certain answer");
        }
        // Incomparable versions: higher authority earlier vs lower authority later.
        let mut s2 = Store::new();
        s2.write(Version::new(1, 10, 0, 7, 1), false);
        s2.write(Version::new(1, 20, 1, 5, 2), false);
        assert!(matches!(s2.certain(1), Answer::Undetermined { reason: Reason::Conflict, .. }));
    }

    #[test]
    fn dependencies_can_leave_no_consistent_repair() {
        let mut s = Store::new();
        s.write(Version::new(1, 10, 0, 5, 1).with_deps(&[(2, 99)]), false);
        s.write(Version::new(2, 20, 0, 5, 1), false);
        assert_eq!(
            s.certain(1),
            Answer::Undetermined { reason: Reason::NoConsistentRepair, candidates: vec![] }
        );
    }
}
