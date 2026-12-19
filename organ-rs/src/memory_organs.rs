//! Prototype memory organs for LongMemEval-style questions.
//!
//! Two mechanisms are prototyped here, both deterministic and CPU-only:
//!
//! * [`EntityPassageGraph`] - a section/entity bipartite index scored by
//!   personalized PageRank (HippoRAG's retrieval step) with HippoRAG's node
//!   specificity (`1 / degree`) folded into the seed vector. It is meant to
//!   become a seventh retrieval channel that can bridge two sessions which
//!   share an entity but no query term.
//! * the bi-temporal claim ledger - now a production organ in
//!   [`crate::validity`], re-exported here so the prototype's call sites keep
//!   working: an append-only, owner-scoped ledger with `valid_from`/
//!   `valid_to` valid time plus `observed_at`, where a newer value for the
//!   same key closes the older claim instead of deleting it.
//!
//! Nothing here is wired into the archive yet; this module is the isolated
//! prototype measured by its tests.

#![allow(dead_code)]

pub use crate::validity::{Asserted, Claim, Edge, TemporalLedger, Ts};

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

// ---------------------------------------------------------------- tests --

#[cfg(test)]
mod tests {
    use super::*;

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

}
