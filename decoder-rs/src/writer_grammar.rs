//! Fast mode-specific token + live-node bitmask engine for Rebar's Graph-Bound Writer.
//!
//! Enforces:
//! - Mode-specific base vocabulary masks (`Answer`, `Compute`, `Code`, `Bash`).
//! - Live-node gating via `TurnGraphView::allowed(v_fixed, node_id)`: reverted (`live=false`)
//!   and out-of-scope (`>= v_fixed`) node tokens are masked to `f32::NEG_INFINITY`.

use crate::writer_graph::TurnGraphView;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum WriterMode {
    Answer = 0,
    Compute = 1,
    Code = 2,
    Bash = 3,
}

pub struct WriterGrammar {
    vocab_size: usize,
    node_token_offset: usize,
    max_nodes: usize,
    /// Precomputed bitsets of allowed base-vocab tokens per `WriterMode`.
    mode_allowed_bits: [Vec<u64>; 4],
}

impl WriterGrammar {
    /// Creates a grammar with `vocab_size` total tokens, where tokens
    /// `[node_token_offset .. node_token_offset + max_nodes)` represent graph node references.
    /// By default all base tokens `[0 .. node_token_offset)` are allowed in all modes;
    /// use `set_mode_token_allowed` or `set_mode_range_allowed` to restrict per mode.
    pub fn new(vocab_size: usize, node_token_offset: usize, max_nodes: usize) -> Self {
        assert!(
            node_token_offset + max_nodes <= vocab_size,
            "node token range exceeds vocab_size"
        );
        let words = vocab_size.div_ceil(64);
        let mut base_bits = vec![0u64; words];
        for tok in 0..node_token_offset {
            base_bits[tok >> 6] |= 1u64 << (tok & 63);
        }
        Self {
            vocab_size,
            node_token_offset,
            max_nodes,
            mode_allowed_bits: [
                base_bits.clone(),
                base_bits.clone(),
                base_bits.clone(),
                base_bits,
            ],
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn node_token_offset(&self) -> usize {
        self.node_token_offset
    }

    pub fn set_mode_token_allowed(&mut self, mode: WriterMode, tok: usize, allowed: bool) {
        if tok >= self.node_token_offset {
            return;
        }
        let word = tok >> 6;
        let bit = 1u64 << (tok & 63);
        if allowed {
            self.mode_allowed_bits[mode as usize][word] |= bit;
        } else {
            self.mode_allowed_bits[mode as usize][word] &= !bit;
        }
    }

    pub fn set_mode_range_allowed(
        &mut self,
        mode: WriterMode,
        start: usize,
        end: usize,
        allowed: bool,
    ) {
        let clamped_end = end.min(self.node_token_offset);
        for tok in start..clamped_end {
            self.set_mode_token_allowed(mode, tok, allowed);
        }
    }

    /// Computes a dense logit mask (`0.0` for allowed, `f32::NEG_INFINITY` for blocked).
    /// `out_mask.len()` must equal `self.vocab_size`.
    #[inline]
    pub fn compute_mask(
        &self,
        mode: WriterMode,
        graph: &TurnGraphView,
        v_fixed: usize,
        out_mask: &mut [f32],
    ) {
        assert_eq!(out_mask.len(), self.vocab_size);
        let bits = &self.mode_allowed_bits[mode as usize];

        // 1. Base vocabulary tokens via precomputed bitset.
        let base_end = self.node_token_offset;
        let full_words = base_end >> 6;
        for w in 0..full_words {
            let word = bits[w];
            let base = w << 6;
            if word == u64::MAX {
                out_mask[base..base + 64].fill(0.0);
            } else if word == 0 {
                out_mask[base..base + 64].fill(f32::NEG_INFINITY);
            } else {
                for b in 0..64 {
                    out_mask[base + b] = if (word >> b) & 1 == 1 {
                        0.0
                    } else {
                        f32::NEG_INFINITY
                    };
                }
            }
        }
        for tok in (full_words << 6)..base_end {
            let allowed = (bits[tok >> 6] >> (tok & 63)) & 1 == 1;
            out_mask[tok] = if allowed { 0.0 } else { f32::NEG_INFINITY };
        }

        // 2. Graph node-reference tokens: only live nodes < v_fixed are allowed.
        let node_start = self.node_token_offset;
        let node_end = node_start + self.max_nodes;
        let nodes = graph.nodes();
        let live_bound = v_fixed.min(nodes.len()).min(self.max_nodes);
        for i in 0..live_bound {
            out_mask[node_start + i] = if nodes[i].live {
                0.0
            } else {
                f32::NEG_INFINITY
            };
        }
        if live_bound < self.max_nodes {
            out_mask[node_start + live_bound..node_end].fill(f32::NEG_INFINITY);
        }

        // 3. Any trailing tokens beyond node_end are blocked.
        if node_end < self.vocab_size {
            out_mask[node_end..self.vocab_size].fill(f32::NEG_INFINITY);
        }
    }

    /// Applies the grammar + live-node mask in-place to `logits`.
    #[inline]
    pub fn apply_mask(
        &self,
        mode: WriterMode,
        graph: &TurnGraphView,
        v_fixed: usize,
        logits: &mut [f32],
    ) {
        assert_eq!(logits.len(), self.vocab_size);
        let bits = &self.mode_allowed_bits[mode as usize];
        for tok in 0..self.node_token_offset {
            if (bits[tok >> 6] >> (tok & 63)) & 1 == 0 {
                logits[tok] = f32::NEG_INFINITY;
            }
        }
        let node_start = self.node_token_offset;
        let node_end = node_start + self.max_nodes;
        let nodes = graph.nodes();
        let live_bound = v_fixed.min(nodes.len()).min(self.max_nodes);
        for i in 0..live_bound {
            if !nodes[i].live {
                logits[node_start + i] = f32::NEG_INFINITY;
            }
        }
        if live_bound < self.max_nodes {
            logits[node_start + live_bound..node_end].fill(f32::NEG_INFINITY);
        }
        if node_end < self.vocab_size {
            logits[node_end..self.vocab_size].fill(f32::NEG_INFINITY);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer_graph::NodeKind;
    use std::time::Instant;

    #[test]
    fn reverted_and_out_of_scope_nodes_masked_to_neg_inf() {
        let mut g = TurnGraphView::new();
        let n0 = g.append_node(NodeKind::Entity, 1, "a", 1);
        let n1 = g.append_node(NodeKind::Claim, 1, "b", 2);
        let n2 = g.append_node(NodeKind::CodeSymbol, 2, "c", 3);
        g.revert_node(n1);

        let offset = 100;
        let mut grammar = WriterGrammar::new(164, offset, 64);
        grammar.set_mode_range_allowed(WriterMode::Bash, 50, 100, false);

        let mut mask = vec![0.0f32; 164];
        grammar.compute_mask(WriterMode::Bash, &g, 2, &mut mask);

        // Mode-specific base tokens: 0..50 allowed, 50..100 blocked in Bash.
        assert_eq!(mask[10], 0.0);
        assert_eq!(mask[60], f32::NEG_INFINITY);

        // Node tokens: n0 live & < v_fixed=2 => 0.0; n1 reverted => -inf; n2 >= v_fixed => -inf.
        assert_eq!(mask[offset + n0 as usize], 0.0);
        assert_eq!(mask[offset + n1 as usize], f32::NEG_INFINITY);
        assert_eq!(mask[offset + n2 as usize], f32::NEG_INFINITY);
    }

    #[test]
    fn compute_mask_latency_under_100us_per_step() {
        let mut g = TurnGraphView::new();
        for i in 0..256 {
            let id = g.append_node(NodeKind::Entity, 1, "n", i as u64);
            if i % 7 == 0 {
                g.revert_node(id);
            }
        }
        let grammar = WriterGrammar::new(32768, 30720, 2048);
        let mut mask = vec![0.0f32; 32768];

        let steps = 1000;
        let t0 = Instant::now();
        for _ in 0..steps {
            grammar.compute_mask(WriterMode::Code, &g, 256, &mut mask);
        }
        let elapsed_us = t0.elapsed().as_secs_f64() * 1e6 / (steps as f64);
        assert!(
            elapsed_us < 100.0,
            "compute_mask took {elapsed_us:.2} us/step (limit 100 us)"
        );
    }
}
