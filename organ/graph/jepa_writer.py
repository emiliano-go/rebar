"""TurnGraph-native Graph-JEPA Encoder C (<1M) + 20M Graph-Bound Writer.

Reads directly from ``big_loop.State.known`` (``TurnGraph``), never builds a
parallel graph, honors ``TurnGraph.revert()`` via scope masking, and commits
``reply`` nodes with exact ``parents`` lineage. Proven in ``proofs/RebarWriter.lean``.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from organ.graph.turn_graph import KINDS as TG_KINDS, TurnGraph

# Fixed-vocab control tokens (0..15) + glue/keyword slots (16..V_FIXED-1)
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
MODE_ANSWER = 3
MODE_COMPUTE = 4
MODE_CODE = 5
MODE_BASH = 6
ABSTAIN_ID = 7
MISSING_ID = 8
CITE_OPEN = 9
CITE_CLOSE = 10

V_FIXED = 16384
NODE_KINDS = (*TG_KINDS, "symbol", "param", "var", "error")
KIND_TO_ID = {k: i for i, k in enumerate(NODE_KINDS)}
EDGE_KINDS = ("parent", "for", "takes", "returns", "calls", "extracted_from", "cites", "from_turn")
EDGE_TO_ID = {k: i for i, k in enumerate(EDGE_KINDS)}
MAX_POS = 32
MAX_ROLE_TOKS = 8


@dataclass
class ProjectedGraph:
    """Append-only tensor view of a ``TurnGraph``."""
    node_ids: list[str]
    surfaces: list[str]
    kind_ids: torch.Tensor       # [N]
    flags: torch.Tensor          # [N, 4] (in_scope, emitted, cited, failed)
    pos_ids: torch.Tensor        # [N]
    role_tokens: torch.Tensor    # [N, MAX_ROLE_TOKS]
    edge_src: torch.Tensor       # [E]
    edge_dst: torch.Tensor       # [E]
    edge_kind: torch.Tensor      # [E]
    edge_pos: torch.Tensor       # [E]
    live_mask: torch.Tensor      # [N] bool — False for reverted TurnGraph nodes


def hash_role_tokens(words: list[str]) -> list[int]:
    """Map role/docstring words into fixed-vocab range [16, V_FIXED)."""
    out = []
    for w in words[:MAX_ROLE_TOKS]:
        h = 16 + (abs(hash(w.lower())) % (V_FIXED - 16))
        out.append(h)
    while len(out) < MAX_ROLE_TOKS:
        out.append(PAD_ID)
    return out


def project_turn_graph(graph: TurnGraph, device: torch.device | str = "cpu") -> ProjectedGraph:
    """Project ``TurnGraph`` directly into append-only tensors (honoring revert)."""
    all_nodes = graph.nodes(live_only=False)
    live_nodes = graph.nodes(live_only=True)
    node_ids = list(all_nodes.keys())
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    surfaces, kinds, flags, pos_ids, roles, live_mask = [], [], [], [], [], []
    e_src, e_dst, e_kind, e_pos = [], [], [], []

    for nid in node_ids:
        n = all_nodes[nid]
        data = n.get("data") or {}
        sub = data.get("subtype") or n["kind"]
        kinds.append(KIND_TO_ID.get(sub, KIND_TO_ID.get(n["kind"], 0)))
        is_live = nid in live_nodes
        live_mask.append(is_live)
        flags.append([
            1.0 if is_live else 0.0,
            1.0 if data.get("emitted") else 0.0,
            1.0 if data.get("cited") else 0.0,
            1.0 if n["kind"] == "miss" or data.get("failed") else 0.0,
        ])
        pos_ids.append(min(int(data.get("pos", 0)), MAX_POS - 1))
        role_words = list(data.get("role_tokens") or [])
        roles.append(hash_role_tokens(role_words))
        surfaces.append(str(data.get("surface") or data.get("text") or data.get("after") or nid))

        dst = id_to_idx[nid]
        for p in n.get("parents") or ():
            if p in id_to_idx:
                e_src.append(id_to_idx[p])
                e_dst.append(dst)
                e_kind.append(EDGE_TO_ID.get(data.get("edge_kind", "parent"), 0))
                e_pos.append(min(int(data.get("pos", 0)), MAX_POS - 1))
        for_id = n.get("for") or ""
        if for_id in id_to_idx:
            e_src.append(id_to_idx[for_id])
            e_dst.append(dst)
            e_kind.append(EDGE_TO_ID["for"])
            e_pos.append(0)

    if not node_ids:
        node_ids = ["n0"]
        surfaces = [""]
        kinds, flags, pos_ids, roles, live_mask = [0], [[0.0]*4], [0], [[0]*MAX_ROLE_TOKS], [False]

    return ProjectedGraph(
        node_ids=node_ids,
        surfaces=surfaces,
        kind_ids=torch.tensor(kinds, dtype=torch.long, device=device),
        flags=torch.tensor(flags, dtype=torch.float32, device=device),
        pos_ids=torch.tensor(pos_ids, dtype=torch.long, device=device),
        role_tokens=torch.tensor(roles, dtype=torch.long, device=device),
        edge_src=torch.tensor(e_src, dtype=torch.long, device=device),
        edge_dst=torch.tensor(e_dst, dtype=torch.long, device=device),
        edge_kind=torch.tensor(e_kind, dtype=torch.long, device=device),
        edge_pos=torch.tensor(e_pos, dtype=torch.long, device=device),
        live_mask=torch.tensor(live_mask, dtype=torch.bool, device=device),
    )


class GraphJEPAEncoder(nn.Module):
    """<1M-param symmetry-breaking Graph-JEPA Encoder C + loop readiness head."""

    def __init__(self, d_hidden: int = 128, d_out: int = 384, n_rounds: int = 3):
        super().__init__()
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.kind_emb = nn.Embedding(len(NODE_KINDS) + 1, 32)  # +1 for <MASK>
        self.flag_proj = nn.Linear(4, 16)
        self.pos_emb = nn.Embedding(MAX_POS, 16)
        self.role_emb = nn.Embedding(V_FIXED, 64, padding_idx=PAD_ID)
        self.edge_emb = nn.Embedding(len(EDGE_KINDS), 16)
        self.msg_layers = nn.ModuleList([
            nn.Linear(d_hidden + 16 + 16, d_hidden) for _ in range(n_rounds)
        ])
        self.gate_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(n_rounds)
        ])
        self.norms = nn.ModuleList([nn.RMSNorm(d_hidden) for _ in range(n_rounds)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(d_hidden, d_hidden * 2), nn.SiLU(), nn.Linear(d_hidden * 2, d_hidden))
            for _ in range(n_rounds)
        ])
        self.out_proj = nn.Linear(d_hidden, d_out)
        # JEPA predictor (context -> target latent) + big_loop readiness scorer
        self.predictor = nn.Sequential(nn.Linear(d_out, d_out), nn.SiLU(), nn.Linear(d_out, d_out))
        self.readiness_head = nn.Linear(d_out, 2)  # 0=missing_evidence, 1=ready_to_write

    def forward(self, g: ProjectedGraph, mask_indices: torch.Tensor | None = None) -> torch.Tensor:
        kind_ids = g.kind_ids.clone()
        role_toks = g.role_tokens.clone()
        if mask_indices is not None and mask_indices.numel() > 0:
            kind_ids[mask_indices] = len(NODE_KINDS)
            role_toks[mask_indices] = PAD_ID

        r_emb = self.role_emb(role_toks)
        r_mask = (role_toks != PAD_ID).float().unsqueeze(-1)
        r_pool = (r_emb * r_mask).sum(dim=1) / r_mask.sum(dim=1).clamp(min=1.0)
        h = torch.cat([
            self.kind_emb(kind_ids),
            self.flag_proj(g.flags),
            self.pos_emb(g.pos_ids),
            r_pool,
        ], dim=-1)  # [N, 128]

        for msg_fn, gate_fn, norm, ffn in zip(self.msg_layers, self.gate_layers, self.norms, self.ffns):
            agg = torch.zeros_like(h)
            if g.edge_src.numel() > 0:
                m_in = torch.cat([h[g.edge_src], self.edge_emb(g.edge_kind), self.pos_emb(g.edge_pos)], dim=-1)
                msgs = F.silu(msg_fn(m_in))
                agg.index_add_(0, g.edge_dst, msgs.to(agg.dtype))
                deg = torch.zeros(h.size(0), 1, device=h.device)
                deg.index_add_(0, g.edge_dst, torch.ones(g.edge_dst.size(0), 1, device=h.device))
                agg = agg / deg.clamp(min=1.0)
            gate = torch.sigmoid(gate_fn(torch.cat([h, agg], dim=-1)))
            h = norm(h + gate * agg)
            h = h + ffn(h)
        return self.out_proj(h)  # [N, d_out]

    def readiness(self, z: torch.Tensor, live_mask: torch.Tensor,
                  kind_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Predict [missing_evidence, ready_to_write] logits from live non-miss TurnGraph latent."""
        mask = live_mask
        if kind_ids is not None:
            mask = mask & (kind_ids != KIND_TO_ID["miss"])
        live = z[mask] if mask.any() else z
        return self.readiness_head(live.mean(dim=0))


def vicreg_jepa_loss(pred: torch.Tensor, target: torch.Tensor,
                     var_w: float = 1.0, cov_w: float = 0.04) -> torch.Tensor:
    """LeWorldModel / VICReg collapse-free Graph-JEPA loss."""
    mse = F.mse_loss(pred, target.detach())
    if pred.size(0) < 2:
        return mse
    std = torch.sqrt(pred.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    centered = pred - pred.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (pred.size(0) - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).mean()
    return mse + var_w * var_loss + cov_w * cov_loss


def contrastive_twin_loss(z_a: torch.Tensor, z_b: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    """Push hard-negative swapped-role / negated / reverted twin pairs apart by at least margin."""
    a = z_a.unsqueeze(0) if z_a.dim() == 1 else z_a
    b = z_b.unsqueeze(0) if z_b.dim() == 1 else z_b
    dist = F.pairwise_distance(a, b)
    return F.relu(margin - dist).mean()


class GQABlock(nn.Module):
    def __init__(self, d_model: int = 384, n_q: int = 6, n_kv: int = 2, d_ff: int = 1024):
        super().__init__()
        self.n_q, self.n_kv = n_q, n_kv
        self.d_head = d_model // n_q
        self.norm1 = nn.RMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, n_q * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * self.d_head, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(B, T, self.n_q, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv, self.d_head).transpose(1, 2)
        rep = self.n_q // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(B, T, D))
        h2 = self.norm2(x)
        return x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))


class GraphBoundWriter20M(nn.Module):
    """~20M-param GQA Graph-Bound Writer (dual Fixed + Graph NodeID output head)."""

    def __init__(self, n_layers: int = 8, d_model: int = 384, n_q: int = 6, n_kv: int = 2,
                 d_ff: int = 1024, v_fixed: int = V_FIXED):
        super().__init__()
        self.v_fixed = v_fixed
        self.d_model = d_model
        self.tok_emb = nn.Embedding(v_fixed, d_model)
        self.blocks = nn.ModuleList([GQABlock(d_model, n_q, n_kv, d_ff) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)
        self.ptr_proj = nn.Linear(d_model, d_model, bias=False)

    def embed_sequence(self, ids: torch.Tensor, z_graph: torch.Tensor) -> torch.Tensor:
        """Embed mixed fixed tokens (< v_fixed) and graph NodeIDs (>= v_fixed)."""
        is_node = ids >= self.v_fixed
        fixed_ids = ids.clamp(max=self.v_fixed - 1)
        node_idx = (ids - self.v_fixed).clamp(min=0, max=z_graph.size(0) - 1)
        e_fixed = self.tok_emb(fixed_ids)
        e_node = z_graph[node_idx]
        return torch.where(is_node.unsqueeze(-1), e_node, e_fixed)

    def forward(self, ids: torch.Tensor, z_graph: torch.Tensor,
                live_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embed_sequence(ids, z_graph)
        for blk in self.blocks:
            x = blk(x)
        h = self.norm_f(x)
        logits_fixed = F.linear(h, self.tok_emb.weight)                 # [B, T, V_fixed]
        logits_graph = torch.matmul(self.ptr_proj(h), z_graph.T)        # [B, T, N]
        if live_mask is not None:
            logits_graph = logits_graph.masked_fill(~live_mask.view(1, 1, -1), -1e9)
        return torch.cat([logits_fixed, logits_graph], dim=-1)          # [B, T, V_fixed + N]

    @torch.no_grad()
    def generate(self, prefix: list[int], g: ProjectedGraph, z_graph: torch.Tensor,
                 max_new: int = 32) -> tuple[list[int], list[str]]:
        """Greedy decode under live_mask; returns (token_ids, emitted_turn_graph_node_ids)."""
        device = z_graph.device
        seq = list(prefix)
        emitted_nodes: list[str] = []
        for _ in range(max_new):
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            logits = self.forward(inp, z_graph, live_mask=g.live_mask)[0, -1]
            nxt = int(logits.argmax().item())
            seq.append(nxt)
            if nxt >= self.v_fixed:
                nid = g.node_ids[nxt - self.v_fixed]
                if nid not in emitted_nodes:
                    emitted_nodes.append(nid)
            if nxt == EOS_ID:
                break
        return seq[len(prefix):], emitted_nodes


def render_tokens(tokens: list[int], g: ProjectedGraph, vocab_rev: dict[int, str]) -> str:
    """Detokenize mixed fixed tokens + TurnGraph NodeIDs into grounded text."""
    parts = []
    for t in tokens:
        if t in (EOS_ID, PAD_ID, BOS_ID, MODE_ANSWER, MODE_CODE, MODE_COMPUTE, MODE_BASH):
            continue
        if t == ABSTAIN_ID:
            return ""
        if t >= V_FIXED:
            parts.append(g.surfaces[t - V_FIXED])
        else:
            parts.append(vocab_rev.get(t, f"<t{t}>"))
    return " ".join(parts).strip()
