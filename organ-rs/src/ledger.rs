//! Bi-temporal claim ledger: the shared in-memory truth mechanism.
//!
//! A claim is one assertion about the world with two clocks:
//!
//! * valid time - `valid_from`/`valid_to`, when the fact was true;
//! * observation time - `observed_at`, when Rebar learned it.
//!
//! A correction never deletes: a newer value for the same
//! `(owner, subject, relation)` closes the older claim at the newer claim's
//! `valid_from` and records `superseded_by`, so "what did I believe on day
//! D" is answerable after the fact. Two different values claiming the same
//! instant stay open and are reported as a CONFLICT - the read side refuses
//! to choose instead of silently picking the last one written.
//!
//! [`ValidityLedger`] is generic over key and value so the numeric event
//! ledger and a string claim log share one implementation. Owner scope is
//! part of the key, so a read or a revoke never crosses an owner boundary.
//!
//! Keys are normalized with [`normalize`]: Unicode case folding, punctuation
//! to space, whitespace collapsed, combining marks kept. The rule is
//! script-neutral on purpose - Cyrillic, Greek, Han and accented Latin keys
//! compare by their own letters rather than being transliterated into ASCII.

use std::collections::BTreeMap;

pub type Ts = i64;
pub type ClaimId = usize;

// ------------------------------------------------------------- normalize --

/// Script-neutral key normalization: lowercase, punctuation to space,
/// whitespace collapsed, combining marks kept.
///
/// `char::to_lowercase` is the full Unicode mapping, so Cyrillic and Greek
/// case-fold correctly; `is_alphanumeric` keeps Han, Kana, Hangul, Arabic
/// and Devanagari letters instead of reducing a key to its ASCII parts. A
/// combining mark (NFD accent) stays attached to its base letter instead of
/// becoming a space, so a decomposed and a precomposed spelling agree as far
/// as the input encoding does.
pub fn normalize(text: &str) -> String {
    fn is_mark(c: char) -> bool {
        matches!(c as u32,
            0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF |
            0x20D0..=0x20FF | 0xFE20..=0xFE2F)
    }
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for c in text.chars() {
        for lc in c.to_lowercase() {
            if lc.is_alphanumeric() || is_mark(lc) {
                if space && !out.is_empty() {
                    out.push(' ');
                }
                space = false;
                out.push(lc);
            } else if lc.is_whitespace() || !lc.is_alphanumeric() {
                space = true;
            }
        }
    }
    out
}

// ----------------------------------------------------------------- claim --

/// One assertion. `owner`/`subject`/`relation` form the identity key; the
/// value is what changed. `superseded_by` points forward along a chain and
/// `revoked` is a permanent withdrawal (the claim stays for history).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim<K, V> {
    pub owner: K,
    pub subject: K,
    pub relation: K,
    pub value: V,
    pub valid_from: Ts,
    pub valid_to: Option<Ts>,
    pub observed_at: Ts,
    pub superseded_by: Option<ClaimId>,
    pub revoked: bool,
    /// Provenance: the document/turn the claim came from.
    pub source: String,
    /// BCP-47-ish language of the surface text ("" when unknown).
    pub lang: String,
}

impl<K: Default, V: Default> Default for Claim<K, V> {
    fn default() -> Self {
        Claim {
            owner: K::default(),
            subject: K::default(),
            relation: K::default(),
            value: V::default(),
            valid_from: 0,
            valid_to: None,
            observed_at: 0,
            superseded_by: None,
            revoked: false,
            source: String::new(),
            lang: String::new(),
        }
    }
}

/// What one assertion did to the ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Asserted {
    /// First claim for this key.
    Added(ClaimId),
    /// Same value asserted again: provenance/observation refreshed, no close.
    Extended(ClaimId),
    /// A different value at a later instant closed the older claim(s).
    Superseded { new: ClaimId, closed: Vec<ClaimId> },
    /// Two different values claim the same instant: both stay open and the
    /// read side must refuse to choose.
    Conflict { new: ClaimId, open: Vec<ClaimId> },
    /// An older fact inserted after a newer one: kept for history but
    /// closed at the newer claim's start.
    Historical { new: ClaimId, closed_at: Ts },
}

/// Generic bi-temporal ledger. The prototype numeric ledger
/// (`TemporalLedger`) and the production string claim log are the same code.
#[derive(Clone, Debug)]
pub struct ValidityLedger<K, V> {
    claims: Vec<Claim<K, V>>,
    by_key: BTreeMap<(K, K, K), Vec<ClaimId>>,
}

impl<K, V> Default for ValidityLedger<K, V> {
    fn default() -> Self {
        ValidityLedger { claims: Vec::new(), by_key: BTreeMap::new() }
    }
}

impl<K: Ord + Clone, V: Clone + Eq + Ord> ValidityLedger<K, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.claims.len()
    }

    pub fn is_empty(&self) -> bool {
        self.claims.is_empty()
    }

    pub fn get(&self, id: ClaimId) -> Option<&Claim<K, V>> {
        self.claims.get(id)
    }

    fn push(&mut self, claim: Claim<K, V>) -> ClaimId {
        let id = self.claims.len();
        self.by_key
            .entry((claim.owner.clone(), claim.subject.clone(), claim.relation.clone()))
            .or_default()
            .push(id);
        self.claims.push(claim);
        id
    }

    /// Assert one claim. The ledger is append-only: invalidation writes
    /// `valid_to`/`superseded_by`, it never removes a claim.
    pub fn assert(&mut self, claim: Claim<K, V>) -> Asserted {
        let key = (claim.owner.clone(), claim.subject.clone(), claim.relation.clone());
        let existing: Vec<ClaimId> = self.by_key.get(&key).cloned().unwrap_or_default();
        let open: Vec<ClaimId> = existing
            .into_iter()
            .filter(|&i| self.claims[i].valid_to.is_none() && !self.claims[i].revoked)
            .collect();
        if open.is_empty() {
            let id = self.push(claim);
            return Asserted::Added(id);
        }
        // Same value, still open: extend rather than duplicate.
        if let Some(&i) = open.iter().find(|&&i| self.claims[i].value == claim.value) {
            if claim.observed_at >= self.claims[i].observed_at {
                self.claims[i].observed_at = claim.observed_at;
                if !claim.source.is_empty() {
                    self.claims[i].source = claim.source;
                }
                if !claim.lang.is_empty() {
                    self.claims[i].lang = claim.lang;
                }
            }
            return Asserted::Extended(i);
        }
        let newest_id = open
            .iter()
            .copied()
            .max_by_key(|&i| (self.claims[i].valid_from, self.claims[i].observed_at))
            .unwrap();
        let newest = self.claims[newest_id].valid_from;
        if claim.valid_from < newest {
            let from = claim.valid_from;
            let id = self.push(Claim { valid_to: Some(newest), ..claim });
            // The late fact is history: it is closed at the newer claim and
            // points at it, so a chain read walks the real order.
            self.claims[id].superseded_by = Some(newest_id);
            let _ = from;
            return Asserted::Historical { new: id, closed_at: newest };
        }
        if open.iter().any(|&i| self.claims[i].valid_from == claim.valid_from) {
            let id = self.push(claim);
            return Asserted::Conflict { new: id, open };
        }
        let from = claim.valid_from;
        let id = self.push(claim);
        let mut closed = Vec::new();
        for i in open {
            if self.claims[i].valid_from < from {
                self.claims[i].valid_to = Some(from);
                self.claims[i].superseded_by = Some(id);
                closed.push(i);
            }
        }
        Asserted::Superseded { new: id, closed }
    }

    /// Claims believed at `t`: `valid_from <= t < valid_to` (or still open).
    /// More than one distinct value means the caller must treat the key as a
    /// conflict rather than picking one.
    pub fn as_of(&self, owner: &K, subject: &K, relation: &K, t: Ts) -> Vec<&Claim<K, V>> {
        self.by_key
            .get(&(owner.clone(), subject.clone(), relation.clone()))
            .map(|ids| {
                ids.iter()
                    .map(|&i| &self.claims[i])
                    .filter(|c| !c.revoked
                        && c.valid_from <= t
                        && c.valid_to.map_or(true, |to| t < to))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Every key's claims believed at `t` for one owner (the as-of scope).
    pub fn as_of_owner(&self, owner: &K, t: Ts) -> Vec<&Claim<K, V>> {
        self.by_key
            .iter()
            .filter(|((o, _, _), _)| o == owner)
            .flat_map(|(_, ids)| ids.iter())
            .map(|&i| &self.claims[i])
            .filter(|c| !c.revoked
                && c.valid_from <= t
                && c.valid_to.map_or(true, |to| t < to))
            .collect()
    }

    /// The value in force at the latest observed instant, or every open claim
    /// when they disagree (never a silent pick).
    pub fn current(&self, owner: &K, subject: &K, relation: &K) -> Vec<&Claim<K, V>> {
        let now = self
            .by_key
            .get(&(owner.clone(), subject.clone(), relation.clone()))
            .map(|ids| ids.iter().map(|&i| self.claims[i].observed_at).max().unwrap_or(0))
            .unwrap_or(0);
        self.as_of(owner, subject, relation, now)
    }

    /// Full history for one key, oldest first; superseded values keep the
    /// window they were believed for.
    pub fn history(&self, owner: &K, subject: &K, relation: &K) -> Vec<&Claim<K, V>> {
        let mut out: Vec<&Claim<K, V>> = self
            .by_key
            .get(&(owner.clone(), subject.clone(), relation.clone()))
            .map(|ids| ids.iter().map(|&i| &self.claims[i]).collect())
            .unwrap_or_default();
        out.sort_by_key(|c| (c.valid_from, c.observed_at));
        out
    }

    /// The supersession chain containing `id`, oldest first.
    pub fn chain(&self, id: ClaimId) -> Vec<&Claim<K, V>> {
        let Some(c) = self.claims.get(id) else { return Vec::new() };
        let ids = self.by_key
            .get(&(c.owner.clone(), c.subject.clone(), c.relation.clone()))
            .cloned()
            .unwrap_or_default();
        let pointed: std::collections::BTreeSet<ClaimId> =
            ids.iter().filter_map(|&i| self.claims[i].superseded_by).collect();
        for root in ids.iter().copied().filter(|i| !pointed.contains(i)) {
            let mut run = vec![root];
            let mut cur = root;
            while let Some(next) = self.claims[cur].superseded_by {
                if run.contains(&next) {
                    break; // a corrupt cycle must not hang the read
                }
                run.push(next);
                cur = next;
            }
            if run.contains(&id) {
                return run.into_iter().map(|i| &self.claims[i]).collect();
            }
        }
        vec![c]
    }

    /// Certain answers at `t`: for each owner key, the live claims when the
    /// key has exactly one distinct value, and the undetermined groups when
    /// it has several. A conflict is reported, never resolved by a pick.
    pub fn certain_as_of(
        &self, owner: &K, t: Ts,
    ) -> (Vec<&Claim<K, V>>, Vec<(&K, &K, &K, Vec<&Claim<K, V>>)>) {
        let mut certain = Vec::new();
        let mut undetermined = Vec::new();
        for ((o, s, r), ids) in &self.by_key {
            if o != owner {
                continue;
            }
            let live: Vec<&Claim<K, V>> = ids.iter()
                .map(|&i| &self.claims[i])
                .filter(|c| !c.revoked && c.valid_from <= t
                    && c.valid_to.map_or(true, |to| t < to))
                .collect();
            let mut values: Vec<&V> = Vec::new();
            for c in &live {
                if !values.iter().any(|v| *v == &c.value) {
                    values.push(&c.value);
                }
            }
            match values.len() {
                0 => {}
                1 => certain.extend(live),
                _ => undetermined.push((o, s, r, live)),
            }
        }
        (certain, undetermined)
    }

    /// Key groups with at least two live claims of different value whose
    /// valid windows overlap: the read side must not choose between them.
    pub fn conflicts(&self, owner: &K) -> Vec<(&K, &K, &K, Vec<&Claim<K, V>>)> {
        let mut out = Vec::new();
        for ((o, s, r), ids) in &self.by_key {
            if o != owner {
                continue;
            }
            let live: Vec<&Claim<K, V>> = ids.iter()
                .map(|&i| &self.claims[i])
                .filter(|c| !c.revoked)
                .collect();
            let mut bad: Vec<&Claim<K, V>> = Vec::new();
            for (a_i, a) in live.iter().enumerate() {
                for b in live.iter().skip(a_i + 1) {
                    if a.value == b.value {
                        continue;
                    }
                    let a_to = a.valid_to.unwrap_or(Ts::MAX);
                    let b_to = b.valid_to.unwrap_or(Ts::MAX);
                    if a.valid_from < b_to && b.valid_from < a_to {
                        bad.push(a);
                        bad.push(b);
                    }
                }
            }
            if !bad.is_empty() {
                bad.sort_by_key(|c| (c.valid_from, c.observed_at));
                bad.dedup_by(|a, b| std::ptr::eq(*a, *b));
                out.push((o, s, r, bad));
            }
        }
        out
    }

    /// Withdraw a claim as of `t`: kept for history, invisible to as-of
    /// reads from `t` on. Returns false for an unknown id.
    pub fn revoke(&mut self, id: ClaimId, t: Ts) -> bool {
        let Some(c) = self.claims.get_mut(id) else { return false };
        c.revoked = true;
        c.valid_to = Some(c.valid_to.map_or(t, |to| to.min(t)));
        true
    }

    /// Rebuild the key index after claims were replaced (journal replay).
    pub fn rebuild(&mut self) {
        self.by_key.clear();
        for (i, c) in self.claims.iter().enumerate() {
            self.by_key
                .entry((c.owner.clone(), c.subject.clone(), c.relation.clone()))
                .or_default()
                .push(i);
        }
    }
}

/// The LME prototype's numeric ledger, migrated here so one mechanism backs
/// both it and the production store.
pub type TemporalLedger = ValidityLedger<u64, u64>;
/// One prototype edge.
pub type Edge = Claim<u64, u64>;

// ---------------------------------------------------------------- tests ---

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(value: u64, from: Ts, observed: Ts) -> Edge {
        Edge { owner: 1, subject: 7, relation: 3, value,
               valid_from: from, observed_at: observed, ..Default::default() }
    }

    // ---- generic ledger (migrated prototype tests) ----

    #[test]
    fn a_newer_value_closes_the_older_edge_without_deleting_it() {
        let mut l = TemporalLedger::new();
        assert!(matches!(l.assert(edge(10, 1, 1)), Asserted::Added(0)));
        assert!(matches!(l.assert(edge(20, 5, 5)), Asserted::Superseded { closed, .. } if closed == vec![0]));
        assert_eq!(l.len(), 2, "append-only: the old edge is still stored");
        assert_eq!(l.as_of(&1, &7, &3, 3)[0].value, 10);
        assert_eq!(l.as_of(&1, &7, &3, 6)[0].value, 20);
        assert_eq!(l.history(&1, &7, &3).len(), 2);
        let chain = l.chain(1);
        assert_eq!(chain.iter().map(|c| c.value).collect::<Vec<_>>(), vec![10, 20]);
    }

    #[test]
    fn repeating_the_same_value_extends_instead_of_duplicating() {
        let mut l = TemporalLedger::new();
        l.assert(edge(10, 1, 1));
        assert!(matches!(l.assert(edge(10, 3, 3)), Asserted::Extended(0)));
        assert_eq!(l.len(), 1);
        assert_eq!(l.as_of(&1, &7, &3, 4)[0].observed_at, 3);
    }

    #[test]
    fn same_instant_disagreement_is_a_conflict_not_a_coin_flip() {
        let mut l = TemporalLedger::new();
        l.assert(edge(10, 5, 5));
        assert!(matches!(l.assert(edge(20, 5, 5)), Asserted::Conflict { .. }));
        assert_eq!(l.current(&1, &7, &3).len(), 2, "both values stay readable");
        let groups = l.conflicts(&1);
        assert_eq!(groups.len(), 1);
        assert_eq!(groups[0].3.len(), 2);
        assert!(l.conflicts(&2).is_empty(), "owner scope");
    }

    #[test]
    fn an_older_fact_inserted_late_is_history_not_current() {
        let mut l = TemporalLedger::new();
        l.assert(edge(20, 10, 10));
        assert!(matches!(l.assert(edge(10, 4, 10)), Asserted::Historical { closed_at: 10, .. }));
        assert_eq!(l.as_of(&1, &7, &3, 5)[0].value, 10);
        assert_eq!(l.as_of(&1, &7, &3, 11)[0].value, 20);
    }

    #[test]
    fn reads_and_writes_never_cross_an_owner_boundary() {
        let mut l = TemporalLedger::new();
        l.assert(edge(10, 1, 1));
        let mut other = edge(99, 2, 2);
        other.owner = 2;
        l.assert(other);
        assert_eq!(l.as_of(&1, &7, &3, 5)[0].value, 10);
        assert_eq!(l.as_of(&2, &7, &3, 5)[0].value, 99);
        assert!(l.as_of(&3, &7, &3, 5).is_empty());
    }

    #[test]
    fn a_revoke_hides_a_claim_from_as_of_but_keeps_history() {
        let mut l = TemporalLedger::new();
        l.assert(edge(10, 1, 1));
        assert!(l.revoke(0, 2));
        assert!(l.as_of(&1, &7, &3, 3).is_empty());
        assert_eq!(l.history(&1, &7, &3).len(), 1);
        assert!(!l.revoke(99, 2));
    }

    // ---- normalization ----

    #[test]
    fn key_normalization_is_case_and_punctuation_folded() {
        assert_eq!(normalize("  My Sister,  Anna! "), "my sister anna");
        assert_eq!(normalize("Live-in-Porto"), "live in porto");
        // Script-neutral: non-Latin letters survive, case folds.
        assert_eq!(normalize("Москва"), "москва");
        assert_eq!(normalize("МОСКВА."), "москва");
        assert_eq!(normalize("ΑΘΗΝΑ"), "αθηνα");
        assert_eq!(normalize("東京、日本"), "東京 日本");
        assert_eq!(normalize("café"), "café");
        // A combining mark stays on its base letter instead of splitting.
        assert_eq!(normalize("cafe\u{301}"), "cafe\u{301}");
    }

}
