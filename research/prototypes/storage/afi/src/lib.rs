//! AFI: Authority-Frontier Index.
//!
//! A temporal/provenance store for memory records. Each record version has a
//! validity interval, an authority rank, and an optional derivation parent.
//! Two operations matter:
//!
//!   * `query(t)`  - the authoritative version for every key at logical time t:
//!                   among versions whose interval contains t, untainted, the
//!                   highest authority, ties broken by the newest write.
//!   * `revoke(v)` - taint v and every derived record. Taint is monotone and
//!                   downward-closed, so each node is visited once over the whole
//!                   history: total propagation work is O(n), amortized O(1).
//!
//! The interval index is a treap keyed by (valid_from, seq) augmented with the
//! maximum `valid_to` and maximum authority in each subtree, which prunes the
//! stabbing search. All state is deterministic: no hashing of pointers, no
//! randomness beyond a fixed-seed treap priority.

use std::cmp::Ordering;

pub type Vid = u32;
const NIL: u32 = u32::MAX;
const OPEN: u64 = u64::MAX;

#[derive(Clone, Debug)]
pub struct Version {
    pub key: u64,
    pub seq: u64,
    pub valid_from: u64,
    pub valid_to: u64,
    pub authority: u32,
    pub parent: Option<Vid>,
    pub supersedes: Option<Vid>,
    pub tainted: bool,
    pub conflicted: bool,
    pub value: u64,
}

struct Node {
    left: u32,
    right: u32,
    prio: u64,
    from: u64,
    to: u64,
    seq: u64,
    vid: Vid,
    max_to: u64,
    max_auth: u32,
}

impl Node {
    fn leaf(prio: u64, v: &Version, vid: Vid) -> Node {
        Node {
            left: NIL,
            right: NIL,
            prio,
            from: v.valid_from,
            to: v.valid_to,
            seq: v.seq,
            vid,
            max_to: v.valid_to,
            max_auth: v.authority,
        }
    }
}

pub struct Afi {
    pub versions: Vec<Version>,
    nodes: Vec<Node>,
    root: u32,
    free: Vec<u32>,
    children: Vec<Vec<Vid>>,
    by_key: std::collections::BTreeMap<u64, Vec<Vid>>,
    rng: u64,
    pub stat_visits: u64,
    pub stat_queries: u64,
}

impl Default for Afi {
    fn default() -> Self {
        Self::new()
    }
}

impl Afi {
    pub fn new() -> Afi {
        Afi {
            versions: Vec::new(),
            nodes: Vec::new(),
            root: NIL,
            free: Vec::new(),
            children: Vec::new(),
            by_key: std::collections::BTreeMap::new(),
            rng: 0x9E37_79B9_7F4A_7C15,
            stat_visits: 0,
            stat_queries: 0,
        }
    }

    fn next_prio(&mut self) -> u64 {
        // xorshift64*: deterministic, fixed seed.
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn node(&self, n: u32) -> &Node {
        &self.nodes[n as usize]
    }

    fn node_mut(&mut self, n: u32) -> &mut Node {
        &mut self.nodes[n as usize]
    }

    fn max_to(&self, n: u32) -> u64 {
        if n == NIL { 0 } else { self.node(n).max_to }
    }

    fn max_auth(&self, n: u32) -> u32 {
        if n == NIL { 0 } else { self.node(n).max_auth }
    }

    fn pull(&mut self, n: u32) {
        if n == NIL {
            return;
        }
        let (l, r, to, auth) = {
            let nd = self.node(n);
            (nd.left, nd.right, nd.to, nd.max_auth)
        };
        let _ = auth;
        let own_auth = if self.versions[self.node(n).vid as usize].tainted {
            0
        } else {
            self.versions[self.node(n).vid as usize].authority
        };
        let m = self.max_to(l).max(self.max_to(r)).max(to);
        let a = self.max_auth(l).max(self.max_auth(r)).max(own_auth);
        let nd = self.node_mut(n);
        nd.max_to = m;
        nd.max_auth = a;
    }

    fn merge(&mut self, a: u32, b: u32) -> u32 {
        if a == NIL {
            return b;
        }
        if b == NIL {
            return a;
        }
        if self.node(a).prio > self.node(b).prio {
            let r = self.node(a).right;
            let nr = self.merge(r, b);
            self.node_mut(a).right = nr;
            self.pull(a);
            a
        } else {
            let l = self.node(b).left;
            let nl = self.merge(a, l);
            self.node_mut(b).left = nl;
            self.pull(b);
            b
        }
    }

    /// Split by key (from, seq): left keys < k, right keys >= k.
    fn split(&mut self, n: u32, from: u64, seq: u64) -> (u32, u32) {
        if n == NIL {
            return (NIL, NIL);
        }
        let (nf, ns, l, r) = {
            let nd = self.node(n);
            (nd.from, nd.seq, nd.left, nd.right)
        };
        let less = (nf, ns) < (from, seq);
        if less {
            let (a, b) = self.split(r, from, seq);
            self.node_mut(n).right = a;
            self.pull(n);
            (n, b)
        } else {
            let (a, b) = self.split(l, from, seq);
            self.node_mut(n).left = b;
            self.pull(n);
            (a, n)
        }
    }

    fn alloc_node(&mut self, v: &Version, vid: Vid) -> u32 {
        let prio = self.next_prio();
        let mut nd = Node::leaf(prio, v, vid);
        if v.tainted {
            nd.max_auth = 0;
        }
        if let Some(i) = self.free.pop() {
            self.nodes[i as usize] = nd;
            i
        } else {
            self.nodes.push(nd);
            (self.nodes.len() - 1) as u32
        }
    }

    fn insert_interval(&mut self, vid: Vid) {
        let v = self.versions[vid as usize].clone();
        let node = self.alloc_node(&v, vid);
        let (l, r) = self.split(self.root, v.valid_from, v.seq);
        let m = self.merge(l, node);
        self.root = self.merge(m, r);
    }

    fn remove_interval(&mut self, vid: Vid) -> Option<u32> {
        let v = &self.versions[vid as usize];
        let (from, seq) = (v.valid_from, v.seq);
        let (l, mid) = self.split(self.root, from, seq);
        let (m, r) = self.split(mid, from, seq.wrapping_add(1));
        // m is the node with exact key (there is at most one).
        let removed = if m == NIL {
            None
        } else {
            self.free.push(m);
            Some(m)
        };
        self.root = self.merge(l, r);
        removed
    }

    fn set_interval(&mut self, vid: Vid, new_to: u64) {
        self.remove_interval(vid);
        self.versions[vid as usize].valid_to = new_to;
        self.insert_interval(vid);
    }

    /// Write a new version and adjudicate it against overlapping versions of the
    /// same key. Returns the new version id.
    pub fn write(
        &mut self,
        key: u64,
        from: u64,
        to: u64,
        authority: u32,
        value: u64,
        parent: Option<Vid>,
    ) -> Vid {
        let seq = self.versions.len() as u64;
        let vid = self.versions.len() as Vid;
        let v = Version {
            key,
            seq,
            valid_from: from,
            valid_to: to,
            authority,
            parent,
            supersedes: None,
            tainted: parent.map(|p| self.versions[p as usize].tainted).unwrap_or(false),
            conflicted: false,
            value,
        };
        self.versions.push(v);
        self.children.push(Vec::new());
        if let Some(p) = parent {
            self.children[p as usize].push(vid);
        }
        self.by_key.entry(key).or_default().push(vid);
        self.insert_interval(vid);

        // Write-time adjudication against overlapping versions of the same key.
        let overlapping: Vec<Vid> = self
            .by_key
            .get(&key)
            .map(|v| v.clone())
            .unwrap_or_default()
            .into_iter()
            .filter(|&o| o != vid && self.overlaps(o, vid))
            .collect();
        for o in overlapping {
            if self.versions[o as usize].tainted {
                continue;
            }
            let (ao, an) = (
                self.versions[o as usize].authority,
                self.versions[vid as usize].authority,
            );
            match an.cmp(&ao) {
                Ordering::Greater => {
                    // New evidence outranks: close the old interval, link.
                    let cut = from.max(self.versions[o as usize].valid_from);
                    self.set_interval(o, cut);
                    self.versions[vid as usize].supersedes = Some(o);
                }
                Ordering::Less => {
                    // Old evidence outranks: the new record is kept but marked
                    // as conflicted, so it is stored and auditable yet loses.
                    self.versions[vid as usize].conflicted = true;
                    self.versions[o as usize].conflicted = true;
                }
                Ordering::Equal => {
                    if self.versions[o as usize].value == value {
                        // Same claim: keep the older record, mark duplicate.
                        self.versions[vid as usize].conflicted = true;
                    } else {
                        self.versions[vid as usize].conflicted = true;
                        self.versions[o as usize].conflicted = true;
                    }
                }
            }
        }
        vid
    }

    fn overlaps(&self, a: Vid, b: Vid) -> bool {
        let (x, y) = (&self.versions[a as usize], &self.versions[b as usize]);
        x.valid_from < x.valid_to
            && y.valid_from < y.valid_to
            && x.valid_from < y.valid_to
            && y.valid_from < x.valid_to
    }

    /// Taint this version and every derived version. Monotone, downward-closed:
    /// a tainted node's descendants are already tainted, so the walk stops at
    /// the first tainted child. Each node is finalized once, so total work over
    /// the lifetime of the store is O(number of versions).
    pub fn revoke(&mut self, vid: Vid) -> u64 {
        if self.versions[vid as usize].tainted {
            return 0;
        }
        let mut work = 0u64;
        let mut stack = vec![vid];
        while let Some(v) = stack.pop() {
            work += 1;
            if self.versions[v as usize].tainted {
                continue;
            }
            self.versions[v as usize].tainted = true;
            self.reindex_authority(v);
            for &c in &self.children[v as usize] {
                if !self.versions[c as usize].tainted {
                    stack.push(c);
                }
            }
        }
        work
    }

    fn reindex_authority(&mut self, vid: Vid) {
        // Remove and reinsert so the max-authority augmentation is refreshed.
        self.remove_interval(vid);
        self.insert_interval(vid);
    }

    /// All versions whose interval contains t (not filtered by taint).
    pub fn stab(&mut self, t: u64) -> Vec<Vid> {
        let mut out = Vec::new();
        let mut visits = 0;
        self.stab_rec(self.root, t, &mut out, &mut visits);
        self.stat_visits += visits;
        self.stat_queries += 1;
        out
    }

    fn stab_rec(&self, n: u32, t: u64, out: &mut Vec<Vid>, visits: &mut u64) {
        if n == NIL || self.max_to(n) <= t {
            return;
        }
        *visits += 1;
        let nd = self.node(n);
        let (l, r, from, to, vid) = (nd.left, nd.right, nd.from, nd.to, nd.vid);
        self.stab_rec(l, t, out, visits);
        if from <= t && t < to {
            out.push(vid);
        }
        if from <= t {
            self.stab_rec(r, t, out, visits);
        }
    }

    /// The authoritative version per key at time t: untainted, interval
    /// contains t, maximal (authority, seq). Conflicted versions are still
    /// eligible only if they are the best available; callers can inspect the
    /// flag. Returns (key, vid, authority, conflicted).
    pub fn query(&mut self, t: u64) -> Vec<(u64, Vid, u32, bool)> {
        let cands = self.stab(t);
        let mut best: std::collections::BTreeMap<u64, Vid> = std::collections::BTreeMap::new();
        for v in cands {
            let ver = &self.versions[v as usize];
            if ver.tainted {
                continue;
            }
            match best.get(&ver.key) {
                None => {
                    best.insert(ver.key, v);
                }
                Some(&b) => {
                    let bv = &self.versions[b as usize];
                    if (ver.authority, ver.seq) > (bv.authority, bv.seq) {
                        best.insert(ver.key, v);
                    }
                }
            }
        }
        best.into_iter()
            .map(|(k, v)| {
                let ver = &self.versions[v as usize];
                (k, v, ver.authority, ver.conflicted)
            })
            .collect()
    }

    /// Naive reference: linear scan. Used by tests and the benchmark baseline.
    pub fn query_naive(&self, t: u64) -> Vec<(u64, Vid, u32, bool)> {
        let mut best: std::collections::BTreeMap<u64, Vid> = std::collections::BTreeMap::new();
        for (i, ver) in self.versions.iter().enumerate() {
            if ver.tainted || !(ver.valid_from <= t && t < ver.valid_to) {
                continue;
            }
            let v = i as Vid;
            match best.get(&ver.key) {
                None => {
                    best.insert(ver.key, v);
                }
                Some(&b) => {
                    let bv = &self.versions[b as usize];
                    if (ver.authority, ver.seq) > (bv.authority, bv.seq) {
                        best.insert(ver.key, v);
                    }
                }
            }
        }
        best.into_iter()
            .map(|(k, v)| {
                let ver = &self.versions[v as usize];
                (k, v, ver.authority, ver.conflicted)
            })
            .collect()
    }

    /// Structural check of the treap augmentations and BST order.
    pub fn check_invariants(&self) -> Result<(), String> {
        fn walk(
            afi: &Afi,
            n: u32,
            lo: Option<(u64, u64)>,
            hi: Option<(u64, u64)>,
        ) -> Result<(u64, u32, u32), String> {
            if n == NIL {
                return Ok((0, 0, 0));
            }
            let nd = afi.node(n);
            let k = (nd.from, nd.seq);
            if let Some(l) = lo {
                if k < l {
                    return Err(format!("BST order violated at node {n}"));
                }
            }
            if let Some(h) = hi {
                if k >= h {
                    return Err(format!("BST order violated at node {n}"));
                }
            }
            if nd.left != NIL && afi.node(nd.left).prio > nd.prio {
                return Err("heap order (left)".into());
            }
            if nd.right != NIL && afi.node(nd.right).prio > nd.prio {
                return Err("heap order (right)".into());
            }
            let (lm, la, lh) = walk(afi, nd.left, lo, Some(k))?;
            let (rm, ra, rh) = walk(afi, nd.right, Some(k), hi)?;
            let own = if afi.versions[nd.vid as usize].tainted { 0 } else { afi.versions[nd.vid as usize].authority };
            let want_to = lm.max(rm).max(nd.to);
            let want_a = la.max(ra).max(own);
            if nd.max_to != want_to {
                return Err(format!("max_to wrong at node {n}: {} != {want_to}", nd.max_to));
            }
            if nd.max_auth != want_a {
                return Err(format!("max_auth wrong at node {n}: {} != {want_a}", nd.max_auth));
            }
            Ok((want_to, want_a, 1 + lh.max(rh)))
        }
        walk(self, self.root, None, None).map(|_| ())?;
        // Downward closure of taint.
        for (i, v) in self.versions.iter().enumerate() {
            if let Some(p) = v.parent {
                if self.versions[p as usize].tainted && !v.tainted {
                    return Err(format!("taint not downward closed at {i}"));
                }
            }
        }
        Ok(())
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len() - self.free.len()
    }
}

#[cfg(test)]
mod tests;
