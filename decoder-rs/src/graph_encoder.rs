//! Pure-Rust `<1M` parameter Graph-JEPA encoder forward pass for Rebar's Graph-Bound Writer.
//!
//! Encodes the live prefix `0..v_fixed` of a `TurnGraphView` into an L2-normalized
//! `d_model`-dimensional latent representation.

use crate::writer_graph::{EdgeKind, NodeKind, TurnGraphView};

const NUM_NODE_KINDS: usize = 6;
const NUM_EDGE_KINDS: usize = 5;

#[derive(Debug, Clone)]
pub struct GraphEncoderLayer {
    pub w_msg: Vec<f32>,  // [d_model, d_model]
    pub w_self: Vec<f32>, // [d_model, d_model]
    pub w_ff1: Vec<f32>,  // [d_model, d_ff]
    pub w_ff2: Vec<f32>,  // [d_ff, d_model]
}

#[derive(Debug, Clone)]
pub struct GraphJEPAEncoder {
    pub d_model: usize,
    pub d_ff: usize,
    pub node_kind_emb: Vec<f32>, // [NUM_NODE_KINDS, d_model]
    pub edge_kind_emb: Vec<f32>, // [NUM_EDGE_KINDS, d_model]
    pub layers: Vec<GraphEncoderLayer>,
    pub w_proj: Vec<f32>, // [d_model, d_model]
}

impl GraphJEPAEncoder {
    /// Creates a deterministic `<1M` parameter `GraphJEPAEncoder` (`d_model=128, d_ff=256, n_layers=2`).
    pub fn new_default_seeded(seed: u64) -> Self {
        Self::new(128, 256, 2, seed)
    }

    pub fn new(d_model: usize, d_ff: usize, n_layers: usize, mut seed: u64) -> Self {
        let mut next_f32 = || -> f32 {
            // SplitMix64 PRNG -> [-0.05, 0.05]
            seed = seed.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.1
        };

        let mut init_vec = |len: usize| -> Vec<f32> { (0..len).map(|_| next_f32()).collect() };

        let node_kind_emb = init_vec(NUM_NODE_KINDS * d_model);
        let edge_kind_emb = init_vec(NUM_EDGE_KINDS * d_model);
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            layers.push(GraphEncoderLayer {
                w_msg: init_vec(d_model * d_model),
                w_self: init_vec(d_model * d_model),
                w_ff1: init_vec(d_model * d_ff),
                w_ff2: init_vec(d_ff * d_model),
            });
        }
        let w_proj = init_vec(d_model * d_model);

        Self {
            d_model,
            d_ff,
            node_kind_emb,
            edge_kind_emb,
            layers,
            w_proj,
        }
    }

    /// Total scalar parameter count.
    pub fn param_count(&self) -> usize {
        let layer_params: usize = self
            .layers
            .iter()
            .map(|l| l.w_msg.len() + l.w_self.len() + l.w_ff1.len() + l.w_ff2.len())
            .sum();
        self.node_kind_emb.len() + self.edge_kind_emb.len() + layer_params + self.w_proj.len()
    }

    /// Forward pass over live nodes in `0..v_fixed`, returning an L2-normalized `[d_model]` embedding.
    pub fn encode(&self, graph: &TurnGraphView, v_fixed: usize) -> Vec<f32> {
        let d = self.d_model;
        let nodes = graph.nodes();
        let bound = v_fixed.min(nodes.len());
        if bound == 0 {
            return vec![0.0; d];
        }

        // Initialize node states from kind embeddings + payload hash signature.
        let mut h = vec![0.0f32; bound * d];
        for (i, node) in nodes[..bound].iter().enumerate() {
            if !node.live {
                continue;
            }
            let kind_idx = node_kind_index(node.kind);
            let emb = &self.node_kind_emb[kind_idx * d..(kind_idx + 1) * d];
            let dst = &mut h[i * d..(i + 1) * d];
            dst.copy_from_slice(emb);
            // Fold payload_hash deterministically into first 8 dims.
            for k in 0..8.min(d) {
                let byte = ((node.payload_hash >> (k * 8)) & 0xff) as f32 / 255.0;
                dst[k] += (byte - 0.5) * 0.05;
            }
        }

        // Message-passing + FFN layers over live edges within `0..bound`.
        let mut next_h = vec![0.0f32; bound * d];
        let mut msg_accum = vec![0.0f32; bound * d];
        let mut deg = vec![0usize; bound];
        let mut ff_hidden = vec![0.0f32; self.d_ff];

        for layer in &self.layers {
            msg_accum.fill(0.0);
            deg.fill(0);

            for edge in graph.edges() {
                let u = edge.from as usize;
                let v = edge.to as usize;
                if u >= bound || v >= bound || !nodes[u].live || !nodes[v].live {
                    continue;
                }
                let e_idx = edge_kind_index(edge.kind);
                let e_emb = &self.edge_kind_emb[e_idx * d..(e_idx + 1) * d];
                let src_u = &h[u * d..(u + 1) * d];
                let dst_v = &mut msg_accum[v * d..(v + 1) * d];
                for j in 0..d {
                    dst_v[j] += src_u[j] + e_emb[j];
                }
                deg[v] += 1;
            }

            for i in 0..bound {
                if !nodes[i].live {
                    next_h[i * d..(i + 1) * d].fill(0.0);
                    continue;
                }
                let inv_deg = if deg[i] > 0 {
                    1.0 / (deg[i] as f32)
                } else {
                    0.0
                };
                let h_i = &h[i * d..(i + 1) * d];
                let m_i = &msg_accum[i * d..(i + 1) * d];
                let out_i = &mut next_h[i * d..(i + 1) * d];

                for row in 0..d {
                    let mut acc = h_i[row]; // residual
                    let w_s = &layer.w_self[row * d..(row + 1) * d];
                    let w_m = &layer.w_msg[row * d..(row + 1) * d];
                    for col in 0..d {
                        acc += w_s[col] * h_i[col] + w_m[col] * (m_i[col] * inv_deg);
                    }
                    out_i[row] = acc;
                }

                // 2-layer ReLU FFN with residual.
                for r in 0..self.d_ff {
                    let mut acc = 0.0f32;
                    let w1 = &layer.w_ff1[r * d..(r + 1) * d];
                    for c in 0..d {
                        acc += w1[c] * out_i[c];
                    }
                    ff_hidden[r] = acc.max(0.0);
                }
                for r in 0..d {
                    let mut acc = out_i[r];
                    let w2 = &layer.w_ff2[r * self.d_ff..(r + 1) * self.d_ff];
                    for c in 0..self.d_ff {
                        acc += w2[c] * ff_hidden[c];
                    }
                    out_i[r] = acc;
                }
            }
            std::mem::swap(&mut h, &mut next_h);
        }

        // Mean pool over live nodes, project, and L2-normalize.
        let mut pooled = vec![0.0f32; d];
        let mut live_count = 0usize;
        for i in 0..bound {
            if nodes[i].live {
                for j in 0..d {
                    pooled[j] += h[i * d + j];
                }
                live_count += 1;
            }
        }
        if live_count == 0 {
            return vec![0.0; d];
        }
        let inv_n = 1.0 / (live_count as f32);
        for v in &mut pooled {
            *v *= inv_n;
        }

        let mut out = vec![0.0f32; d];
        for r in 0..d {
            let mut acc = 0.0f32;
            let wp = &self.w_proj[r * d..(r + 1) * d];
            for c in 0..d {
                acc += wp[c] * pooled[c];
            }
            out[r] = acc;
        }

        let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-12 {
            let inv_norm = 1.0 / norm;
            for v in &mut out {
                *v *= inv_norm;
            }
        }
        out
    }
}

#[inline]
fn node_kind_index(k: NodeKind) -> usize {
    match k {
        NodeKind::Entity => 0,
        NodeKind::Claim => 1,
        NodeKind::CodeSymbol => 2,
        NodeKind::ToolOutput => 3,
        NodeKind::Command => 4,
        NodeKind::Value => 5,
    }
}

#[inline]
fn edge_kind_index(k: EdgeKind) -> usize {
    match k {
        EdgeKind::Ref => 0,
        EdgeKind::DependsOn => 1,
        EdgeKind::Produces => 2,
        EdgeKind::Reverts => 3,
        EdgeKind::Contains => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_is_under_1m_params_and_ignores_reverted_nodes() {
        let enc = GraphJEPAEncoder::new_default_seeded(42);
        assert!(
            enc.param_count() < 1_000_000,
            "param_count {} >= 1M",
            enc.param_count()
        );

        let mut g1 = TurnGraphView::new();
        let n0 = g1.append_node(NodeKind::Entity, 1, "repo", 0xaa);
        let n1 = g1.append_node(NodeKind::CodeSymbol, 1, "fn_a", 0xbb);
        g1.append_edge(n0, n1, EdgeKind::Contains, 1).unwrap();

        let z1 = enc.encode(&g1, 2);
        assert_eq!(z1.len(), enc.d_model);
        let norm: f32 = z1.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

        // Adding a reverted node or out-of-scope node must not change encoding at v_fixed=2.
        let mut g2 = g1.clone();
        let n2 = g2.append_node(NodeKind::Claim, 2, "reverted", 0xcc);
        g2.revert_node(n2);
        let z2 = enc.encode(&g2, 3);
        assert_eq!(z1, z2);
    }
}
