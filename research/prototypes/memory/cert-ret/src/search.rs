//! Certified branch-and-bound retrieval.
//!
//! Two modes:
//! - `certified_topk`: returns the exact top-k items and a certificate that
//!   every unscored item scores below the returned k-th score.
//! - `certified_threshold`: returns every item scoring at least `tau` and a
//!   certificate that every unscored item scores below `tau`.
//!
//! The certificate is a list of node upper bounds, all strictly below the final
//! threshold. Because each node bound is sound for all of its members, a valid
//! certificate proves that no excluded item can cross the threshold.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::shadow::exact_score;
use crate::tree::VectorStore;

#[derive(Clone, Debug, Default)]
pub struct SearchCert {
    /// Upper bounds of the nodes that were pruned.
    pub pruned_ub: Vec<i64>,
    /// Number of items scored exactly.
    pub exact_scored: usize,
    /// Number of tree nodes expanded.
    pub nodes_expanded: usize,
    /// Final threshold the certificate is against.
    pub threshold: i64,
}

impl SearchCert {
    /// A certificate is valid when every pruned bound is below the threshold.
    pub fn is_valid(&self) -> bool {
        self.pruned_ub.iter().all(|&ub| ub < self.threshold)
    }
}

/// Exact top-k with a certificate. Ties are broken by item id.
pub fn certified_topk(
    store: &VectorStore,
    q: &[i8],
    k: usize,
) -> (Vec<(i64, usize)>, SearchCert) {
    assert!(k > 0);
    let mut cert = SearchCert::default();
    // Min-heap of the current top-k: (score, id), worst on top.
    let mut best: BinaryHeap<Reverse<(i64, usize)>> = BinaryHeap::new();
    // Max-heap of frontier nodes by upper bound.
    let mut frontier: BinaryHeap<(i64, usize)> = BinaryHeap::new();
    frontier.push((store.node_upper_bound(q, &store.tree[store.root]), store.root));

    while let Some((ub, node_id)) = frontier.pop() {
        let tau = if best.len() >= k { best.peek().unwrap().0 .0 } else { i64::MIN };
        if best.len() >= k && ub < tau {
            cert.pruned_ub.push(ub);
            continue;
        }
        let node = &store.tree[node_id];
        cert.nodes_expanded += 1;
        match node.children {
            None => {
                for &id in &store.order[node.start..node.end] {
                    let s = exact_score(q, &store.keys[id]);
                    cert.exact_scored += 1;
                    if best.len() < k {
                        best.push(Reverse((s, id)));
                    } else if (s, id) > (best.peek().unwrap().0 .0, best.peek().unwrap().0 .1) {
                        best.pop();
                        best.push(Reverse((s, id)));
                    }
                }
            }
            Some((l, r)) => {
                for child in [l, r] {
                    frontier.push((store.node_upper_bound(q, &store.tree[child]), child));
                }
            }
        }
    }
    cert.threshold = if best.len() >= k { best.peek().unwrap().0 .0 } else { i64::MIN };
    let mut out: Vec<(i64, usize)> = best.into_iter().map(|Reverse(x)| x).collect();
    out.sort_unstable_by(|a, b| b.cmp(a));
    (out, cert)
}

/// Every item scoring at least `tau`, with a certificate against `tau`.
pub fn certified_threshold(
    store: &VectorStore,
    q: &[i8],
    tau: i64,
) -> (Vec<(i64, usize)>, SearchCert) {
    let mut cert = SearchCert { threshold: tau, ..Default::default() };
    let mut out = Vec::new();
    let mut frontier: BinaryHeap<(i64, usize)> = BinaryHeap::new();
    frontier.push((store.node_upper_bound(q, &store.tree[store.root]), store.root));
    while let Some((ub, node_id)) = frontier.pop() {
        if ub < tau {
            cert.pruned_ub.push(ub);
            continue;
        }
        let node = &store.tree[node_id];
        cert.nodes_expanded += 1;
        match node.children {
            None => {
                for &id in &store.order[node.start..node.end] {
                    let s = exact_score(q, &store.keys[id]);
                    cert.exact_scored += 1;
                    if s >= tau {
                        out.push((s, id));
                    }
                }
            }
            Some((l, r)) => {
                for child in [l, r] {
                    frontier.push((store.node_upper_bound(q, &store.tree[child]), child));
                }
            }
        }
    }
    out.sort_unstable_by(|a, b| b.cmp(a));
    (out, cert)
}

/// Brute-force top-k, used only to validate certificates in tests and benches.
pub fn brute_topk(store: &VectorStore, q: &[i8], k: usize) -> Vec<(i64, usize)> {
    let mut all: Vec<(i64, usize)> = store
        .keys
        .iter()
        .enumerate()
        .map(|(id, key)| (exact_score(q, key), id))
        .collect();
    all.sort_unstable_by(|a, b| b.cmp(a));
    all.truncate(k);
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_vec(seed: &mut u64, d: usize) -> Vec<i8> {
        (0..d)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((*seed >> 33) % 255) as i8 - 127
            })
            .collect()
    }

    #[test]
    fn topk_matches_brute_force_and_certificate_is_valid() {
        let mut seed = 42u64;
        let keys: Vec<Vec<i8>> = (0..2000).map(|_| lcg_vec(&mut seed, 32)).collect();
        let store = VectorStore::build(keys);
        for _ in 0..25 {
            let q = lcg_vec(&mut seed, 32);
            let (got, cert) = certified_topk(&store, &q, 10);
            let want = brute_topk(&store, &q, 10);
            assert_eq!(got, want);
            assert!(cert.is_valid(), "invalid certificate: {:?}", cert);
            assert!(cert.exact_scored <= store.keys.len());
        }
    }

    #[test]
    fn threshold_returns_all_above_and_certifies_the_rest() {
        let mut seed = 99u64;
        let keys: Vec<Vec<i8>> = (0..1500).map(|_| lcg_vec(&mut seed, 24)).collect();
        let store = VectorStore::build(keys);
        for _ in 0..25 {
            let q = lcg_vec(&mut seed, 24);
            let tau = 200i64;
            let (got, cert) = certified_threshold(&store, &q, tau);
            let mut want: Vec<(i64, usize)> = store
                .keys
                .iter()
                .enumerate()
                .map(|(id, k)| (exact_score(&q, k), id))
                .filter(|(s, _)| *s >= tau)
                .collect();
            want.sort_unstable_by(|a, b| b.cmp(a));
            assert_eq!(got, want);
            assert!(cert.is_valid());
        }
    }
}
