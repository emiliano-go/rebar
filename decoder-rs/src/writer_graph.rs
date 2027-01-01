//! Append-only turn graph view for Rebar's Graph-Bound Writer.
//!
//! Mirrors the invariants in `proofs/RebarWriter.lean`:
//! - Nodes and edges are append-only; indices `0..prefix_len` are never removed or reordered.
//! - Reverting a node sets `live = false` in place, blocking future references via `allowed(v_fixed, tok)`.
//! - Only live nodes within the fixed turn prefix `v_fixed` are addressable.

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
