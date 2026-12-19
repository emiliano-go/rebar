//! Prototype memory organs for LongMemEval-style questions.
//!
//! Two mechanisms are prototyped here, both deterministic and CPU-only:
//!
//! * [`EntityPassageGraph`] - a section/entity bipartite index scored by
//!   personalized PageRank (HippoRAG's retrieval step) with HippoRAG's node
//!   specificity (`1 / degree`) folded into the seed vector. It is meant to
//!   become a seventh retrieval channel that can bridge two sessions which
//!   share an entity but no query term.
//! * [`TemporalLedger`] - an append-only, owner-scoped edge ledger with
//!   bi-temporal validity (`valid_from`/`valid_to` plus `observed_at`), the
//!   Zep/Graphiti invalidation rule: a newer edge for the same
//!   `(owner, subject, relation)` key closes the older one at its own
//!   `valid_from` instead of deleting it. Reads are as-of reads, so the value
//!   believed on a day is answerable after a correction.
//!
//! Nothing here is wired into the archive yet; this module is the isolated
//! prototype measured by its tests.

#![allow(dead_code)]

use std::collections::BTreeMap;

// ---------------------------------------------------------------- PPR ----

/// Section/entity bipartite graph in CSR form.
///
/// `sections[i]` is the entity list of section `i`. The graph stores both
/// directions so one PageRank iteration is two linear scans with no hash
/// lookups (deterministic order, cache-friendly, no per-query allocation
/// beyond the two score vectors).
#[derive(Clone, Debug)]
pub struct EntityPassageGraph {
    n_ent: usize,
    n_sec: usize,
    ent_off: Vec<u32>,
    ent_sec: Vec<u32>,
    sec_off: Vec<u32>,
    sec_ent: Vec<u32>,
    /// HippoRAG node specificity: `1 / number of sections holding the entity`.
    spec: Vec<f32>,
}

impl EntityPassageGraph {
    pub fn build(sections: &[Vec<u32>], n_ent: usize) -> Self {
        let n_sec = sections.len();
        let mut ent_deg = vec![0u32; n_ent];
        let mut sec_deg = vec![0u32; n_sec];
        let mut seen = vec![u32::MAX; n_ent];
        for (si, ents) in sections.iter().enumerate() {
            for &e in ents {
                let e = e as usize;
                assert!(e < n_ent, "entity id out of range");
                if seen[e] != si as u32 {
                    seen[e] = si as u32;
                    ent_deg[e] += 1;
                    sec_deg[si] += 1;
                }
            }
        }
        let mut ent_off = vec![0u32; n_ent + 1];
        for i in 0..n_ent {
            ent_off[i + 1] = ent_off[i] + ent_deg[i];
        }
        let mut sec_off = vec![0u32; n_sec + 1];
        for i in 0..n_sec {
            sec_off[i + 1] = sec_off[i] + sec_deg[i];
        }
        let mut ent_sec = vec![0u32; ent_off[n_ent] as usize];
        let mut sec_ent = vec![0u32; sec_off[n_sec] as usize];
        let mut ent_fill = ent_off.clone();
        let mut sec_fill = sec_off.clone();
        for i in 0..n_ent {
            seen[i] = u32::MAX;
        }
        for (si, ents) in sections.iter().enumerate() {
            for &e in ents {
                let e = e as usize;
                if seen[e] != si as u32 {
                    seen[e] = si as u32;
                    ent_sec[ent_fill[e] as usize] = si as u32;
                    ent_fill[e] += 1;
                    sec_ent[sec_fill[si] as usize] = e as u32;
                    sec_fill[si] += 1;
                }
            }
        }
        let spec = ent_deg
            .iter()
            .map(|&d| if d == 0 { 0.0 } else { 1.0 / d as f32 })
            .collect();
        EntityPassageGraph { n_ent, n_sec, ent_off, ent_sec, sec_off, sec_ent, spec }
    }

    pub fn n_entities(&self) -> usize {
        self.n_ent
    }
    pub fn n_sections(&self) -> usize {
        self.n_sec
    }
    pub fn n_edges(&self) -> usize {
        self.sec_ent.len()
    }

    /// Personalized PageRank over the bipartite graph, returning section mass.
    ///
    /// `seeds` are `(entity, weight)`; the weight is multiplied by node
    /// specificity before the seed vector is normalized, which is HippoRAG's
    /// query-node modulation. `damping` 0.85, 20 iterations and `tol` 1e-6 are
    /// the documented defaults at the call site, not constants here, so a
    /// caller can trade recall for latency.
    pub fn ppr(&self, seeds: &[(u32, f32)], damping: f32, iters: usize, tol: f32) -> Vec<f32> {
        let mut e_mass = vec![0.0f32; self.n_ent];
        let mut s_mass = vec![0.0f32; self.n_sec];
        let mut e_next = vec![0.0f32; self.n_ent];
        let mut s_next = vec![0.0f32; self.n_sec];
        let mut seed = vec![0.0f32; self.n_ent];
        for &(e, w) in seeds {
            let e = e as usize;
            if e < self.n_ent && w > 0.0 {
                seed[e] += w * self.spec[e];
            }
        }
        let total: f32 = seed.iter().sum();
        if total <= 0.0 {
            return s_mass;
        }
        for (e, &v) in seed.iter().enumerate() {
            e_mass[e] = v / total;
        }
        for _ in 0..iters {
            for v in s_next.iter_mut() {
                *v = 0.0;
            }
            for (e, &m) in e_mass.iter().enumerate() {
                if m == 0.0 {
                    continue;
                }
                let lo = self.ent_off[e] as usize;
                let hi = self.ent_off[e + 1] as usize;
                if hi == lo {
                    continue;
                }
                let share = damping * m / (hi - lo) as f32;
                for &s in &self.ent_sec[lo..hi] {
                    s_next[s as usize] += share;
                }
            }
            for v in e_next.iter_mut() {
                *v = 0.0;
            }
            let teleport = 1.0 - damping;
            for (e, &v) in seed.iter().enumerate() {
                e_next[e] = teleport * v / total;
            }
            for (s, &m) in s_mass.iter().enumerate() {
                if m == 0.0 {
                    continue;
                }
                let lo = self.sec_off[s] as usize;
                let hi = self.sec_off[s + 1] as usize;
                if hi == lo {
                    continue;
                }
                let share = damping * m / (hi - lo) as f32;
                for &e in &self.sec_ent[lo..hi] {
                    e_next[e as usize] += share;
                }
            }
            let mut delta = 0.0f32;
            for i in 0..self.n_ent {
                delta += (e_next[i] - e_mass[i]).abs();
                e_mass[i] = e_next[i];
            }
            for i in 0..self.n_sec {
                delta += (s_next[i] - s_mass[i]).abs();
                s_mass[i] = s_next[i];
            }
            if delta < tol {
                break;
            }
        }
        s_mass
    }
}

// -------------------------------------------------------- Temporal ledger --

pub type Ts = i64;
pub type OwnerId = u32;
pub type EntityId = u32;
pub type RelationId = u32;

/// One asserted edge. `value` is an interned value id (a hash of the surface
/// value in the real organ); the ledger never stores the text itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Edge {
    pub owner: OwnerId,
    pub subject: EntityId,
    pub relation: RelationId,
    pub value: u64,
    pub valid_from: Ts,
    pub valid_to: Option<Ts>,
    pub observed_at: Ts,
    pub section: u32,
}

/// What one assertion did to the ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Asserted {
    /// First edge for this key.
    Added(usize),
    /// Same value asserted again: provenance/observation refreshed, no close.
    Extended(usize),
    /// A different value at a later instant closed the older edge(s).
    Superseded { new: usize, closed: Vec<usize> },
    /// Two different values claim the same instant: both stay open and the
    /// read side must refuse to choose (Rebar's conflict rule).
    Conflict { new: usize, open: Vec<usize> },
    /// An older fact inserted after a newer one: it is kept for history but
    /// closed at the newer edge's start.
    Historical { new: usize, closed_at: Ts },
}

#[derive(Default)]
pub struct TemporalLedger {
    edges: Vec<Edge>,
    by_key: BTreeMap<(OwnerId, EntityId, RelationId), Vec<usize>>,
}

impl TemporalLedger {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.edges.len()
    }

    fn push(&mut self, edge: Edge) -> usize {
        let id = self.edges.len();
        self.by_key
            .entry((edge.owner, edge.subject, edge.relation))
            .or_default()
            .push(id);
        self.edges.push(edge);
        id
    }

    /// Assert one edge. The ledger is append-only: invalidation writes
    /// `valid_to`, it never removes an edge.
    pub fn assert(&mut self, edge: Edge) -> Asserted {
        let key = (edge.owner, edge.subject, edge.relation);
        let existing: Vec<usize> = self.by_key.get(&key).cloned().unwrap_or_default();
        let open: Vec<usize> = existing
            .into_iter()
            .filter(|&i| self.edges[i].valid_to.is_none())
            .collect();
        if open.is_empty() {
            let id = self.push(edge);
            return Asserted::Added(id);
        }
        // Same value, still open: extend rather than duplicate.
        if let Some(&i) = open.iter().find(|&&i| self.edges[i].value == edge.value) {
            if edge.observed_at >= self.edges[i].observed_at {
                self.edges[i].observed_at = edge.observed_at;
                self.edges[i].section = edge.section;
            }
            return Asserted::Extended(i);
        }
        let newest = open
            .iter()
            .map(|&i| self.edges[i].valid_from)
            .max()
            .unwrap_or(edge.valid_from);
        if edge.valid_from < newest {
            let id = self.push(Edge { valid_to: Some(newest), ..edge });
            return Asserted::Historical { new: id, closed_at: newest };
        }
        if open.iter().any(|&i| self.edges[i].valid_from == edge.valid_from) {
            let id = self.push(edge);
            return Asserted::Conflict { new: id, open };
        }
        let from = edge.valid_from;
        let id = self.push(edge);
        let mut closed = Vec::new();
        for i in open {
            if self.edges[i].valid_from < from {
                self.edges[i].valid_to = Some(from);
                closed.push(i);
            }
        }
        Asserted::Superseded { new: id, closed }
    }

    /// Edges believed at `t`: `valid_from <= t < valid_to` (or still open).
    /// More than one distinct value means the caller must treat the key as a
    /// conflict rather than picking one.
    pub fn as_of(&self, owner: OwnerId, subject: EntityId, relation: RelationId, t: Ts) -> Vec<&Edge> {
        self.by_key
            .get(&(owner, subject, relation))
            .map(|ids| {
                ids.iter()
                    .map(|&i| &self.edges[i])
                    .filter(|e| e.valid_from <= t && e.valid_to.map_or(true, |to| t < to))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The value in force at the latest observed instant, or every open edge
    /// when they disagree (never a silent pick).
    pub fn current(&self, owner: OwnerId, subject: EntityId, relation: RelationId) -> Vec<&Edge> {
        let now = self
            .by_key
            .get(&(owner, subject, relation))
            .map(|ids| ids.iter().map(|&i| self.edges[i].observed_at).max().unwrap_or(0))
            .unwrap_or(0);
        self.as_of(owner, subject, relation, now)
    }

    /// Full history for one key, oldest first; superseded values keep the
    /// window they were believed for.
    pub fn history(&self, owner: OwnerId, subject: EntityId, relation: RelationId) -> Vec<&Edge> {
        let mut out: Vec<&Edge> = self
            .by_key
            .get(&(owner, subject, relation))
            .map(|ids| ids.iter().map(|&i| &self.edges[i]).collect())
            .unwrap_or_default();
        out.sort_by_key(|e| (e.valid_from, e.observed_at));
        out
    }
}

// ---------------------------------------------------------------- tests --

#[cfg(test)]
mod tests {
    use super::*;

    fn edge(value: u64, from: Ts, observed: Ts, section: u32) -> Edge {
        Edge { owner: 1, subject: 7, relation: 3, value, valid_from: from,
               valid_to: None, observed_at: observed, section }
    }

    // ---- PPR ----

    #[test]
    fn ppr_bridges_sections_through_shared_entities() {
        // s0: q-bridge, s1: bridge-x, s2: x-answer, s3: unrelated
        let sections = vec![vec![0, 1], vec![1, 2], vec![2, 3], vec![9, 10]];
        let g = EntityPassageGraph::build(&sections, 11);
        let scores = g.ppr(&[(0, 1.0)], 0.85, 30, 1e-7);
        assert!(scores[0] > scores[1], "direct hit ranks first: {scores:?}");
        assert!(scores[1] > scores[2], "two hops beat three: {scores:?}");
        assert!(scores[2] > scores[3], "reached beats unrelated: {scores:?}");
        assert_eq!(scores[3], 0.0);
    }

    #[test]
    fn node_specificity_downweights_a_hub_entity() {
        // rare appears only in s0; hub appears in every section.
        let mut sections = vec![vec![0, 1]];
        for _ in 1..10 {
            sections.push(vec![1]);
        }
        let g = EntityPassageGraph::build(&sections, 2);
        // Equal seed weights: without specificity the hub would flood all
        // sections; with it the rare entity owns the ranking.
        let scores = g.ppr(&[(0, 1.0), (1, 1.0)], 0.85, 30, 1e-7);
        let best = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(best, 0, "section with the rare entity wins: {scores:?}");
    }

    #[test]
    fn ppr_is_deterministic_and_empty_seeds_are_zero() {
        let sections = vec![vec![0, 1], vec![1, 2], vec![2, 3]];
        let g = EntityPassageGraph::build(&sections, 4);
        let a = g.ppr(&[(0, 1.0), (2, 0.5)], 0.85, 20, 1e-8);
        let b = g.ppr(&[(0, 1.0), (2, 0.5)], 0.85, 20, 1e-8);
        assert_eq!(a, b);
        assert!(g.ppr(&[], 0.85, 20, 1e-8).iter().all(|&v| v == 0.0));
    }

    #[test]
    fn ppr_scales_to_a_large_synthetic_graph() {
        // 20k sections, 5k entities, 8 entities per section.
        let mut sections = Vec::with_capacity(20_000);
        let mut x: u64 = 12345;
        for _ in 0..20_000 {
            let mut ents = Vec::with_capacity(8);
            for _ in 0..8 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                ents.push(((x >> 33) % 5_000) as u32);
            }
            sections.push(ents);
        }
        let g = EntityPassageGraph::build(&sections, 5_000);
        assert_eq!(g.n_sections(), 20_000);
        let seeds: Vec<(u32, f32)> = (0..100).map(|i| (i, 1.0)).collect();
        let t = std::time::Instant::now();
        let scores = g.ppr(&seeds, 0.85, 20, 1e-6);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        assert_eq!(scores.len(), 20_000);
        println!("PPR 20k sections / {} edges / 100 seeds / 20 iters: {ms:.2} ms", g.n_edges());
        assert!(ms < 500.0, "PPR too slow: {ms:.2} ms");
    }

    // ---- temporal ledger ----

    #[test]
    fn a_newer_value_closes_the_older_edge_without_deleting_it() {
        let mut l = TemporalLedger::new();
        let a = l.assert(edge(10, 1, 1, 0));
        assert!(matches!(a, Asserted::Added(_)));
        let b = l.assert(edge(20, 5, 5, 1));
        assert!(matches!(b, Asserted::Superseded { closed, .. } if closed == vec![0]));
        assert_eq!(l.len(), 2, "append-only: the old edge is still stored");
        let old = l.as_of(1, 7, 3, 3);
        assert_eq!(old.len(), 1);
        assert_eq!(old[0].value, 10);
        let new = l.as_of(1, 7, 3, 6);
        assert_eq!(new.len(), 1);
        assert_eq!(new[0].value, 20);
        assert_eq!(l.history(1, 7, 3).len(), 2);
    }

    #[test]
    fn repeating_the_same_value_extends_instead_of_duplicating() {
        let mut l = TemporalLedger::new();
        l.assert(edge(10, 1, 1, 0));
        let r = l.assert(edge(10, 3, 3, 2));
        assert!(matches!(r, Asserted::Extended(0)));
        assert_eq!(l.len(), 1);
        assert_eq!(l.as_of(1, 7, 3, 4)[0].observed_at, 3);
    }

    #[test]
    fn same_instant_disagreement_is_a_conflict_not_a_coin_flip() {
        let mut l = TemporalLedger::new();
        l.assert(edge(10, 5, 5, 0));
        let r = l.assert(edge(20, 5, 5, 1));
        assert!(matches!(r, Asserted::Conflict { .. }));
        let now = l.current(1, 7, 3);
        assert_eq!(now.len(), 2, "both values stay readable");
        assert!(now.iter().any(|e| e.value == 10) && now.iter().any(|e| e.value == 20));
    }

    #[test]
    fn an_older_fact_inserted_late_is_history_not_current() {
        let mut l = TemporalLedger::new();
        l.assert(edge(20, 10, 10, 0));
        let r = l.assert(edge(10, 4, 10, 1));
        assert!(matches!(r, Asserted::Historical { closed_at: 10, .. }));
        assert_eq!(l.as_of(1, 7, 3, 5)[0].value, 10);
        assert_eq!(l.as_of(1, 7, 3, 11)[0].value, 20);
    }

    #[test]
    fn reads_and_writes_never_cross_an_owner_boundary() {
        let mut l = TemporalLedger::new();
        l.assert(edge(10, 1, 1, 0));
        let mut other = edge(99, 2, 2, 1);
        other.owner = 2;
        l.assert(other);
        assert_eq!(l.as_of(1, 7, 3, 5).len(), 1);
        assert_eq!(l.as_of(1, 7, 3, 5)[0].value, 10);
        assert_eq!(l.as_of(2, 7, 3, 5).len(), 1);
        assert_eq!(l.as_of(2, 7, 3, 5)[0].value, 99);
        assert!(l.as_of(3, 7, 3, 5).is_empty());
    }
}
