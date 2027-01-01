"""350M Graph-Bound Writer + Graph-JEPA Encoder C trainer for RTX 3070 (8 GB VRAM).

Uses:
- Native Ampere bf16 autocast (zero GradScaler overflow)
- Per-layer gradient checkpointing
- GQA (16 Q-heads / 4 KV-heads) + SwiGLU + tied 8,192 fixed vocab
- Micro-batch 1 with gradient accumulation + periodic checkpointing & auto-resume
- Reads real delexicalized JSONL splits from ``data/writer/`` + ``models/writer/fixed_vocab.json``
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from organ.graph.jepa_writer import (
    ABSTAIN_ID, BOS_ID, EOS_ID, MODE_ANSWER, MODE_CODE, MODE_COMPUTE,
    V_FIXED, GQABlock, GraphJEPAEncoder, project_turn_graph,
)
from organ.graph.turn_graph import TurnGraph


class GraphBoundWriter350M(nn.Module):
    """~345M-param GQA Graph-Bound Writer with gradient checkpointing."""

    def __init__(self, n_layers: int = 24, d_model: int = 1024, n_q: int = 16, n_kv: int = 4,
                 d_ff: int = 3584, v_fixed: int = V_FIXED, use_ckpt: bool = True):
        super().__init__()
        self.v_fixed = v_fixed
        self.d_model = d_model
        self.use_ckpt = use_ckpt
        self.tok_emb = nn.Embedding(v_fixed, d_model)
        self.blocks = nn.ModuleList([GQABlock(d_model, n_q, n_kv, d_ff) for _ in range(n_layers)])
        self.norm_f = nn.RMSNorm(d_model)
        self.ptr_proj = nn.Linear(d_model, d_model, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def embed_sequence(self, ids: torch.Tensor, z_graph: torch.Tensor) -> torch.Tensor:
        is_node = ids >= self.v_fixed
        fixed_ids = ids.clamp(max=self.v_fixed - 1)
        node_idx = (ids - self.v_fixed).clamp(min=0, max=z_graph.size(0) - 1)
        return torch.where(is_node.unsqueeze(-1), z_graph[node_idx], self.tok_emb(fixed_ids))

    def forward(self, ids: torch.Tensor, z_graph: torch.Tensor,
                live_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embed_sequence(ids, z_graph)
        for blk in self.blocks:
            if self.use_ckpt and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        h = self.norm_f(x)
        logits_fixed = F.linear(h, self.tok_emb.weight)
        logits_graph = torch.matmul(self.ptr_proj(h), z_graph.T)
        if live_mask is not None:
            logits_graph = logits_graph.masked_fill(~live_mask.view(1, 1, -1), -1e4)
        return torch.cat([logits_fixed, logits_graph], dim=-1)


def load_vocab(path: pathlib.Path) -> dict[str, int]:
    raw = json.loads(path.read_text())
    if isinstance(raw, dict) and "token_to_id" in raw:
        return {str(k): int(v) for k, v in raw["token_to_id"].items()}
    if isinstance(raw, list):
        return {str(tok): i for i, tok in enumerate(raw)}
    return {str(k): int(v) for k, v in raw.items() if isinstance(v, int)}


def row_to_turn_graph_and_seq(row: dict, vocab: dict[str, int]) -> tuple[TurnGraph, list[int], int]:
    g = TurnGraph()
    req_text = str(row.get("request") or row.get("question") or row.get("mode") or "task")[:120]
    req_id = g.request(req_text)
    gdata = row.get("graph") or {}
    nodes = gdata.get("nodes") or []
    id_map: dict[int, int] = {}
    for idx_i, n in enumerate(nodes[:64]):
        surf = str(n.get("surface") or n.get("name") or f"n{idx_i}")[:80]
        roles = [str(w) for w in (n.get("role_tokens") or surf.split("_")[:4])]
        nid = g.add(
            "evidence",
            {"subtype": str(n.get("kind") or "evidence"), "surface": surf,
             "pos": int(n.get("pos", 0)), "role_tokens": roles},
            move="data",
            for_=req_id,
        )
        id_map[int(n.get("id", idx_i))] = len(g.nodes(live_only=False)) - 1

    mode_str = str(row.get("mode") or "ANSWER").upper()
    mode_tok = {"ANSWER": MODE_ANSWER, "CODE": MODE_CODE, "COMPUTE": MODE_COMPUTE}.get(mode_str, MODE_ANSWER)
    n_live = len(g.nodes(live_only=False))
    prefix = [V_FIXED + i for i in range(n_live)] + [BOS_ID, mode_tok]

    target_raw = row.get("target") or row.get("target_tokens") or []
    target_ids: list[int] = []
    if isinstance(target_raw, str):
        target_raw = target_raw.split()
    for item in target_raw[:128]:
        if isinstance(item, dict) and "node" in item:
            ni = id_map.get(int(item["node"]), 0)
            target_ids.append(V_FIXED + ni)
        elif isinstance(item, int):
            target_ids.append(min(max(item, 0), V_FIXED - 1))
        else:
            s = str(item)
            if s == "<ABSTAIN>":
                target_ids.append(ABSTAIN_ID)
            elif s == "<EOS>":
                target_ids.append(EOS_ID)
            else:
                target_ids.append(vocab.get(s, vocab.get(s.lower(), 16)))
    if not target_ids or target_ids[-1] != EOS_ID:
        target_ids.append(EOS_ID)
    return g, prefix + target_ids, len(prefix)


def load_rows(data_dir: pathlib.Path, max_per_file: int) -> list[dict]:
    rows = []
    for name in ("code_train.jsonl", "answer_train.jsonl", "compute_train.jsonl"):
        p = data_dir / name
        if not p.exists():
            continue
        with p.open() as f:
            for i, line in enumerate(f):
                if i >= max_per_file:
                    break
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/eclipse/Documents/GitHub/rebar/data/writer")
    ap.add_argument("--vocab", default="/home/eclipse/Documents/GitHub/rebar/models/writer/fixed_vocab.json")
    ap.add_argument("--out-dir", default="/home/eclipse/Documents/GitHub/rebar/models/writer_350m")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--max-per-file", type=int, default=20000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_vocab(pathlib.Path(args.vocab))
    rows = load_rows(pathlib.Path(args.data_dir), args.max_per_file)
    assert rows, f"No training rows found in {args.data_dir}"
    rng = random.Random(2027)

    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    enc = GraphJEPAEncoder(d_hidden=128, d_out=1024, n_rounds=2).to(device=device, dtype=model_dtype)
    writer = GraphBoundWriter350M(n_layers=24, d_model=1024, n_q=16, n_kv=4, d_ff=3584, use_ckpt=True).to(device=device, dtype=model_dtype)

    enc_p = sum(p.numel() for p in enc.parameters())
    w_p = sum(p.numel() for p in writer.parameters())
    print(f"Device: {device} | GraphJEPAEncoder: {enc_p/1e6:.2f}M | GraphBoundWriter350M: {w_p/1e6:.2f}M | Rows: {len(rows)}")

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "latest.pt"
    start_step = 0
    if latest.exists():
        ckpt = torch.load(latest, map_location=device, weights_only=True)
        enc.load_state_dict(ckpt["enc"])
        writer.load_state_dict(ckpt["writer"])
        start_step = int(ckpt.get("step", 0))
        print(f"Resumed from {latest} at step {start_step}")

    # Memory-efficient optimizer for 8 GB RTX 3070 (bf16 weights + factored second moment -> ~2.1 GB VRAM!)
    params = list(enc.parameters()) + list(writer.parameters())
    opt = torch.optim.Adafactor(params, lr=args.lr, weight_decay=0.01)
    print("Optimizer: torch.optim.Adafactor (bf16 native)")

    t0 = time.perf_counter()
    tok_count = 0
    running_loss = 0.0
    opt.zero_grad(set_to_none=True)

    for step in range(start_step + 1, args.steps + 1):
        for _ in range(args.batch_size):
            row = rng.choice(rows)
            tg, seq, pref_len = row_to_turn_graph_and_seq(row, vocab)
            pg = project_turn_graph(tg, device=device)
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[pref_len:], dtype=torch.long, device=device)
            tok_count += len(seq)

            with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                z = enc(pg)
                logits = writer(inp, z, pg.live_mask)[0, pref_len - 1:]
                loss = F.cross_entropy(logits, tgt) / (args.grad_accum * args.batch_size)

            loss.backward()
            running_loss += float(loss.item()) * args.grad_accum

        if step % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % 10 == 0 or step == args.steps:
            dt = max(time.perf_counter() - t0, 1e-6)
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            print(f"step {step:6d}/{args.steps} | loss={running_loss/10:.4f} | {tok_count/dt:6.0f} tok/s | peak_vram={vram_gb:.2f} GB", flush=True)
            running_loss = 0.0

        if step % args.save_every == 0 or step == args.steps:
            torch.save({"step": step, "enc": enc.state_dict(), "writer": writer.state_dict()}, latest)
            print(f"Saved checkpoint: {latest} (step {step})", flush=True)


if __name__ == "__main__":
    main()
