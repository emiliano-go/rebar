//! Append-only turn graph view for Rebar's Graph-Bound Writer.
//!
//! Mirrors the invariants in `proofs/RebarWriter.lean`:
//! - Nodes and edges are append-only; indices `0..prefix_len` are never removed or reordered.
//! - Reverting a node sets `live = false` in place, blocking future references via `allowed(v_fixed, tok)`.
//! - Only live nodes within the fixed turn prefix `v_fixed` are addressable.

use std::collections::HashMap;
use std::mem::size_of;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    Entity,
    Claim,
    CodeSymbol,
    ToolOutput,
    Command,
    Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    Ref,
    DependsOn,
    Produces,
    Reverts,
    Contains,
}

pub type NodeId = u32;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphNode {
    pub id: NodeId,
    pub kind: NodeKind,
    pub turn_created: u32,
    pub live: bool,
    pub label: String,
    pub payload_hash: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphEdge {
    pub from: NodeId,
    pub to: NodeId,
    pub kind: EdgeKind,
    pub turn_created: u32,
}

#[derive(Debug, Clone, Default)]
pub struct TurnGraphView {
    nodes: Vec<GraphNode>,
    edges: Vec<GraphEdge>,
    prefix_len: usize,
}

impl TurnGraphView {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a new live node and returns its stable `NodeId`.
    pub fn append_node(
        &mut self,
        kind: NodeKind,
        turn_created: u32,
        label: impl Into<String>,
        payload_hash: u64,
    ) -> NodeId {
        let id = self.nodes.len() as NodeId;
        self.nodes.push(GraphNode {
            id,
            kind,
            turn_created,
            live: true,
            label: label.into(),
            payload_hash,
        });
        id
    }

    /// Appends an edge between two existing nodes.
    pub fn append_edge(
        &mut self,
        from: NodeId,
        to: NodeId,
        kind: EdgeKind,
        turn_created: u32,
    ) -> Result<(), &'static str> {
        if (from as usize) >= self.nodes.len() || (to as usize) >= self.nodes.len() {
            return Err("edge references out-of-bounds node");
        }
        self.edges.push(GraphEdge {
            from,
            to,
            kind,
            turn_created,
        });
        Ok(())
    }

    /// Marks a node as reverted (`live = false`) without removing it,
    /// preserving the append-only prefix.
    pub fn revert_node(&mut self, id: NodeId) -> bool {
        if let Some(node) = self.nodes.get_mut(id as usize) {
            node.live = false;
            true
        } else {
            false
        }
    }

    /// Advances the frozen append-only prefix to the current node count.
    pub fn checkpoint_prefix(&mut self) -> usize {
        self.prefix_len = self.nodes.len();
        self.prefix_len
    }

    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    pub fn nodes(&self) -> &[GraphNode] {
        &self.nodes
    }

    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    pub fn get_node(&self, id: NodeId) -> Option<&GraphNode> {
        self.nodes.get(id as usize)
    }

    pub fn is_live(&self, id: NodeId) -> bool {
        self.nodes.get(id as usize).is_some_and(|n| n.live)
    }

    /// Returns `true` iff node-reference token `tok` is within `v_fixed`,
    /// within `self.nodes`, and `live == true`.
    #[inline]
    pub fn allowed(&self, v_fixed: usize, tok: u32) -> bool {
        let idx = tok as usize;
        idx < v_fixed && idx < self.nodes.len() && self.nodes[idx].live
    }

    pub fn live_node_count(&self, v_fixed: usize) -> usize {
        let bound = v_fixed.min(self.nodes.len());
        self.nodes[..bound].iter().filter(|n| n.live).count()
    }
}

pub type StrId = u32;

/// Deduplicated string interner mapping repeated kinds, moves, and role tokens
/// to compact `u32` IDs.
#[derive(Debug, Clone, Default)]
pub struct StringPool {
    strings: Vec<String>,
    index: HashMap<String, StrId>,
}

impl StringPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn intern(&mut self, s: &str) -> StrId {
        if let Some(&id) = self.index.get(s) {
            return id;
        }
        let id = self.strings.len() as StrId;
        let owned = s.to_owned();
        self.strings.push(owned.clone());
        self.index.insert(owned, id);
        id
    }

    #[inline]
    pub fn get(&self, id: StrId) -> Option<&str> {
        self.strings.get(id as usize).map(String::as_str)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.strings.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }

    pub fn approx_heap_bytes(&self) -> usize {
        let vec_bytes = self.strings.capacity() * size_of::<String>()
            + self.strings.iter().map(String::capacity).sum::<usize>();
        let map_bytes = self.index.capacity() * (size_of::<String>() + size_of::<StrId>() + 1)
            + self.index.keys().map(String::capacity).sum::<usize>();
        vec_bytes + map_bytes
    }
}

/// Packed 64-bit live mask (8x smaller than `Vec<bool>`) with O(1) bit check
/// and O(1) in-place revert, aligned with `proofs/RebarWriter.lean` invariants.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveBitset {
    words: Vec<u64>,
    len: usize,
    live_count: usize,
}

impl LiveBitset {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(bits: usize) -> Self {
        let words = bits.div_ceil(64);
        Self {
            words: Vec::with_capacity(words),
            len: 0,
            live_count: 0,
        }
    }

    /// Appends a new live bit (`true`) and returns its index.
    #[inline]
    pub fn push_live(&mut self) -> usize {
        let idx = self.len;
        let word_idx = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if word_idx == self.words.len() {
            self.words.push(bit);
        } else {
            self.words[word_idx] |= bit;
        }
        self.len += 1;
        self.live_count += 1;
        idx
    }

    #[inline]
    pub fn is_live(&self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Marks `idx` as reverted (`false`) in place without shifting indices.
    /// Returns `true` if `idx` is in bounds, `false` otherwise.
    #[inline]
    pub fn revert(&mut self, idx: usize) -> bool {
        if idx >= self.len {
            return false;
        }
        let word = &mut self.words[idx >> 6];
        let mask = 1u64 << (idx & 63);
        if (*word & mask) != 0 {
            *word &= !mask;
            self.live_count -= 1;
        }
        true
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live_count
    }

    /// Counts live bits in `0..v_fixed.min(self.len)` using word-level popcount.
    pub fn live_count_prefix(&self, v_fixed: usize) -> usize {
        let bound = v_fixed.min(self.len);
        let full_words = bound >> 6;
        let rem_bits = bound & 63;
        let mut total: usize = self.words[..full_words]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        if rem_bits > 0 {
            let mask = (1u64 << rem_bits) - 1;
            total += (self.words[full_words] & mask).count_ones() as usize;
        }
        total
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn approx_heap_bytes(&self) -> usize {
        self.words.capacity() * size_of::<u64>()
    }
}

/// Compact 24-byte node representation storing interned `u32` IDs instead of
/// per-node heap `String`s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactNode {
    pub kind: StrId,
    pub move_tok: StrId,
    pub role: StrId,
    pub turn_created: u32,
    pub payload_hash: u64,
}

/// Thin-memory, high-speed append-only turn graph backed by `StringPool` and `LiveBitset`.
#[derive(Debug, Clone, Default)]
pub struct CompactTurnGraph {
    nodes: Vec<CompactNode>,
    edges: Vec<GraphEdge>,
    live: LiveBitset,
    pool: StringPool,
    prefix_len: usize,
}

impl CompactTurnGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(nodes: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(nodes),
            edges: Vec::new(),
            live: LiveBitset::with_capacity(nodes),
            pool: StringPool::new(),
            prefix_len: 0,
        }
    }

    /// Appends a new live node with interned `kind`, `move_tok`, and `role` strings.
    pub fn append_node(
        &mut self,
        kind: &str,
        move_tok: &str,
        role: &str,
        turn_created: u32,
        payload_hash: u64,
    ) -> NodeId {
        let kind_id = self.pool.intern(kind);
        let move_id = self.pool.intern(move_tok);
        let role_id = self.pool.intern(role);
        let id = self.live.push_live() as NodeId;
        self.nodes.push(CompactNode {
            kind: kind_id,
            move_tok: move_id,
            role: role_id,
            turn_created,
            payload_hash,
        });
        id
    }

    pub fn append_edge(
        &mut self,
        from: NodeId,
        to: NodeId,
        kind: EdgeKind,
        turn_created: u32,
    ) -> Result<(), &'static str> {
        if (from as usize) >= self.nodes.len() || (to as usize) >= self.nodes.len() {
            return Err("edge references out-of-bounds node");
        }
        self.edges.push(GraphEdge {
            from,
            to,
            kind,
            turn_created,
        });
        Ok(())
    }

    /// Marks `node_id` as reverted in O(1) without removing or reordering nodes.
    #[inline]
    pub fn revert(&mut self, node_id: NodeId) -> bool {
        self.live.revert(node_id as usize)
    }

    #[inline]
    pub fn is_live(&self, node_id: NodeId) -> bool {
        self.live.is_live(node_id as usize)
    }

    /// Returns `true` iff `tok` is within `v_fixed`, within bounds, and live.
    #[inline]
    pub fn allowed(&self, v_fixed: usize, tok: u32) -> bool {
        let idx = tok as usize;
        idx < v_fixed && self.live.is_live(idx)
    }

    #[inline]
    pub fn live_count(&self) -> usize {
        self.live.live_count()
    }

    pub fn live_count_prefix(&self, v_fixed: usize) -> usize {
        self.live.live_count_prefix(v_fixed)
    }

    pub fn checkpoint_prefix(&mut self) -> usize {
        self.prefix_len = self.nodes.len();
        self.prefix_len
    }

    #[inline]
    pub fn prefix_len(&self) -> usize {
        self.prefix_len
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline]
    pub fn get_node(&self, id: NodeId) -> Option<CompactNode> {
        self.nodes.get(id as usize).copied()
    }

    #[inline]
    pub fn resolve_str(&self, id: StrId) -> Option<&str> {
        self.pool.get(id)
    }

    pub fn pool(&self) -> &StringPool {
        &self.pool
    }

    pub fn edges(&self) -> &[GraphEdge] {
        &self.edges
    }

    /// Approximate heap bytes owned by this graph (nodes + edges + live bitset + string pool).
    pub fn approx_heap_bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<CompactNode>()
            + self.edges.capacity() * size_of::<GraphEdge>()
            + self.live.approx_heap_bytes()
            + self.pool.approx_heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn append_only_prefix_preserved_and_reverted_blocked() {
        let mut g = TurnGraphView::new();
        let n0 = g.append_node(NodeKind::Entity, 1, "repo", 0x11);
        let n1 = g.append_node(NodeKind::CodeSymbol, 1, "compute_mask", 0x22);
        assert_eq!(g.checkpoint_prefix(), 2);

        let n2 = g.append_node(NodeKind::Claim, 2, "temp_claim", 0x33);
        g.append_edge(n2, n1, EdgeKind::Ref, 2).unwrap();

        // Within v_fixed = 2: n0, n1 allowed; n2 out-of-scope.
        assert!(g.allowed(2, n0));
        assert!(g.allowed(2, n1));
        assert!(!g.allowed(2, n2));

        // Revert n1: prefix length and indices remain intact, but n1 is blocked.
        assert!(g.revert_node(n1));
        assert_eq!(g.nodes().len(), 3);
        assert_eq!(g.prefix_len(), 2);
        assert!(g.allowed(3, n0));
        assert!(!g.allowed(3, n1));
        assert!(g.allowed(3, n2));
        assert_eq!(g.live_node_count(3), 2);
    }

    #[test]
    fn compact_graph_reverted_never_allowed_and_append_preserves_prefix() {
        let mut g = CompactTurnGraph::new();
        let n0 = g.append_node("Entity", "DECLARE", "subject", 1, 0x10);
        let n1 = g.append_node("CodeSymbol", "REF", "target", 1, 0x20);
        let n2 = g.append_node("Claim", "ASSERT", "fact", 1, 0x30);
        let v_fixed = g.checkpoint_prefix();
        assert_eq!(v_fixed, 3);

        // Snapshot prefix nodes before appending more.
        let prefix_before: Vec<CompactNode> = (0..v_fixed as NodeId)
            .map(|id| g.get_node(id).unwrap())
            .collect();

        // Append additional nodes after prefix checkpoint.
        let n3 = g.append_node("ToolOutput", "EMIT", "result", 2, 0x40);
        let n4 = g.append_node("Command", "RUN", "action", 2, 0x50);
        g.append_edge(n3, n1, EdgeKind::Ref, 2).unwrap();

        // append_preserves_prefix: indices 0..v_fixed are unchanged and still allowed.
        assert_eq!(g.prefix_len(), v_fixed);
        for (i, expected) in prefix_before.iter().enumerate() {
            assert_eq!(g.get_node(i as NodeId), Some(*expected));
            assert!(g.allowed(v_fixed, i as NodeId));
        }
        assert!(!g.allowed(v_fixed, n3));
        assert!(!g.allowed(v_fixed, n4));

        // reverted_never_allowed: once reverted, node is never allowed for any v_fixed.
        assert!(g.revert(n1));
        assert!(!g.is_live(n1));
        for bound in [0, 1, 2, 3, 5, 100] {
            assert!(!g.allowed(bound, n1));
        }
        // Idempotent revert does not double-decrement live_count.
        assert!(g.revert(n1));
        assert_eq!(g.live_count(), 4);
        assert_eq!(g.live_count_prefix(v_fixed), 2);
        assert!(g.is_live(n0));
        assert!(g.is_live(n2));
        assert!(g.is_live(n3));
        assert!(g.is_live(n4));
    }

    #[test]
    fn compact_graph_10k_stress_memory_and_speed() {
        const N: usize = 10_000;
        let kinds = ["Entity", "Claim", "CodeSymbol", "ToolOutput", "Command", "Value"];
        let moves = ["DECLARE", "REF", "ASSERT", "EMIT", "RUN", "REVERT"];
        let roles = ["subject", "target", "price", "count", "date", "place", "person"];

        let mut g = CompactTurnGraph::with_capacity(N);
        for i in 0..N {
            let id = g.append_node(
                kinds[i % kinds.len()],
                moves[i % moves.len()],
                roles[i % roles.len()],
                (i / 10) as u32,
                i as u64,
            );
            assert_eq!(id, i as NodeId);
        }

        // Revert every 5th node (2,000 reverted, 8,000 live).
        for i in (0..N).step_by(5) {
            assert!(g.revert(i as NodeId));
        }
        assert_eq!(g.live_count(), 8_000);
        assert_eq!(g.live_count_prefix(N), 8_000);

        let total_bytes = g.approx_heap_bytes();
        let bytes_per_node = total_bytes as f64 / N as f64;
        assert!(
            bytes_per_node < 128.0,
            "expected <128 bytes/node, got {:.2} bytes/node (total {} bytes)",
            bytes_per_node,
            total_bytes
        );

        let start = Instant::now();
        let mut live_hits = 0usize;
        for i in 0..N {
            if g.is_live(i as NodeId) {
                live_hits += 1;
            }
        }
        let elapsed = start.elapsed();
        assert_eq!(live_hits, 8_000);
        assert!(
            elapsed.as_secs_f64() * 1000.0 < 5.0,
            "expected 10,000 live checks in <5 ms, took {:?}",
            elapsed
        );

        println!(
            "CompactTurnGraph 10k benchmark: total_bytes={} ({:.2} bytes/node), 10k is_live checks={:?} ({:.4} ms), interned_strings={}",
            total_bytes,
            bytes_per_node,
            elapsed,
            elapsed.as_secs_f64() * 1000.0,
            g.pool().len(),
        );
    }
}
