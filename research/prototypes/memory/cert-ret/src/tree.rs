//! A deterministic bounding-volume tree over memory items.
//!
//! Each node stores a centroid and a radius covering every key below it, so for
//! any query `q` and any item `i` in the node:
//!
//! ```text
//! <q, k_i> <= <q, c> + ||q|| * r
//! ```
//!
//! The bound is the branch-and-bound upper bound used by `search`; it is sound
//! for every query, including queries far from the data, because it follows
//! from Cauchy-Schwarz on `k_i - c`.

use crate::shadow::{isqrt, norm2};

pub const LEAF_SIZE: usize = 32;

#[derive(Clone, Debug)]
pub struct Node {
    pub start: usize,
    pub end: usize,
    pub centroid: Vec<i32>,
    pub radius2: u64,
    pub children: Option<(usize, usize)>,
}

impl Node {
    pub fn is_leaf(&self) -> bool {
        self.children.is_none()
    }
}

#[derive(Clone, Debug)]
pub struct VectorStore {
    pub keys: Vec<Vec<i8>>,
    /// Item ids in tree order; a leaf covers positions `start..end` here.
    pub order: Vec<usize>,
    pub tree: Vec<Node>,
    pub root: usize,
}

impl VectorStore {
    pub fn build(keys: Vec<Vec<i8>>) -> Self {
        assert!(!keys.is_empty());
        let d = keys[0].len();
        assert!(keys.iter().all(|k| k.len() == d));
        let mut tree = Vec::new();
        let mut ids: Vec<usize> = (0..keys.len()).collect();
        let n = ids.len();
        let root = build_node(&keys, &mut ids, 0, n, &mut tree);
        VectorStore { keys, order: ids, tree, root }
    }

    /// Sound upper bound on the score of any item in `node`.
    pub fn node_upper_bound(&self, q: &[i8], node: &Node) -> i64 {
        let mut lin = 0i64;
        for (&qi, &ci) in q.iter().zip(&node.centroid) {
            lin += qi as i64 * ci as i64;
        }
        lin + isqrt(norm2(q).saturating_mul(node.radius2)) as i64
    }
}

fn build_node(
    keys: &[Vec<i8>],
    ids: &mut [usize],
    lo: usize,
    hi: usize,
    nodes: &mut Vec<Node>,
) -> usize {
    let idx = nodes.len();
    let d = keys[0].len();
    let count = hi - lo;
    let mut centroid = vec![0i32; d];
    for &id in &ids[lo..hi] {
        for (c, &k) in centroid.iter_mut().zip(&keys[id]) {
            *c += k as i32;
        }
    }
    for c in centroid.iter_mut() {
        *c = (*c as f64 / count as f64).round() as i32;
    }
    let mut radius2 = 0u64;
    for &id in &ids[lo..hi] {
        let mut r2 = 0u64;
        for (j, &k) in keys[id].iter().enumerate() {
            let diff = k as i64 - centroid[j] as i64;
            r2 += (diff * diff) as u64;
        }
        radius2 = radius2.max(r2);
    }
    nodes.push(Node { start: lo, end: hi, centroid, radius2, children: None });
    if count <= LEAF_SIZE {
        return idx;
    }
    // Split on the dimension with the largest spread; median by coordinate.
    let mut best_dim = 0usize;
    let mut best_spread = -1i32;
    for j in 0..d {
        let mut mn = i32::MAX;
        let mut mx = i32::MIN;
        for &id in &ids[lo..hi] {
            let v = keys[id][j] as i32;
            mn = mn.min(v);
            mx = mx.max(v);
        }
        if mx - mn > best_spread {
            best_spread = mx - mn;
            best_dim = j;
        }
    }
    ids[lo..hi].sort_unstable_by_key(|&id| (keys[id][best_dim], id));
    let mid = lo + count / 2;
    let left = build_node(keys, ids, lo, mid, nodes);
    let right = build_node(keys, ids, mid, hi, nodes);
    nodes[idx].children = Some((left, right));
    idx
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
    fn node_bounds_cover_every_member() {
        let mut seed = 3u64;
        let keys: Vec<Vec<i8>> = (0..500).map(|_| lcg_vec(&mut seed, 16)).collect();
        let store = VectorStore::build(keys.clone());
        for _ in 0..20 {
            let q = lcg_vec(&mut seed, 16);
            for node in &store.tree {
                let ub = store.node_upper_bound(&q, node);
                for &id in &store.order[node.start..node.end] {
                    let s = crate::shadow::dot(&q, &store.keys[id]);
                    assert!(s <= ub, "item {id} score {s} exceeds node bound {ub}");
                }
            }
        }
    }

    #[test]
    fn leaves_partition_the_store() {
        let mut seed = 5u64;
        let keys: Vec<Vec<i8>> = (0..300).map(|_| lcg_vec(&mut seed, 8)).collect();
        let store = VectorStore::build(keys);
        let mut covered = vec![0usize; store.keys.len()];
        for node in store.tree.iter().filter(|n| n.is_leaf()) {
            assert!(node.end - node.start <= LEAF_SIZE);
            for &id in &store.order[node.start..node.end] {
                covered[id] += 1;
            }
        }
        assert!(covered.iter().all(|&c| c == 1));
    }
}
