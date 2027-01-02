"""Bulletproof, zero-waste H100 80 GB trainer for 350M Graph-Bound Writer + Graph-JEPA Encoder C.

Features:
- Full 350M architecture: V_FIXED=16384, 24L, d=1024, GQA 16Q/4KV, SwiGLU d_ff=3584
- H100 optimizations: bfloat16 autocast, optional --compile, fused AdamW, cosine LR + linear warmup
- Default --batch-size 32, --grad-accum 2
- NaN/Inf loss & gradient guard (skips bad step without corrupting weights)
- Atomic checkpointing (tmp -> os.replace) saving enc, writer, optimizer, scheduler, RNG, step
- Rolling last-3 checkpoints (ckpt_step_*.pt) + latest.pt for exact auto-resume
- Pre-flight 5-step sanity check (finite loss/grads, no optimizer step)
- Live ETA and $/hr cost tracker (--hourly-rate 2.10)
- --tiny --cpu --steps 3 support for fast CPU-only smoke testing
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import time
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from organ.graph.jepa_writer import (
    ABSTAIN_ID,
    BOS_ID,
    EOS_ID,
    MODE_ANSWER,
    MODE_CODE,
    MODE_COMPUTE,
    V_FIXED,
    GQABlock,
    GraphJEPAEncoder,
    project_turn_graph,
)
from organ.graph.turn_graph import TurnGraph


class GraphBoundWriter350M(nn.Module):
    """~345M-param GQA Graph-Bound Writer with optional gradient checkpointing."""

    def __init__(
        self,
        n_layers: int = 24,
        d_model: int = 1024,
        n_q: int = 16,
        n_kv: int = 4,
        d_ff: int = 3584,
        v_fixed: int = V_FIXED,
        use_ckpt: bool = False,
    ):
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
        tok_e = self.tok_emb(fixed_ids)
        if z_graph.dim() == 2:
            node_idx = (ids - self.v_fixed).clamp(min=0, max=z_graph.size(0) - 1)
            node_e = z_graph[node_idx]
        else:
            node_idx = (ids - self.v_fixed).clamp(min=0, max=z_graph.size(1) - 1)
            gather_idx = node_idx.unsqueeze(-1).expand(-1, -1, z_graph.size(-1))
            node_e = torch.gather(z_graph, 1, gather_idx)
        return torch.where(is_node.unsqueeze(-1), node_e, tok_e)

    def forward(
        self,
        ids: torch.Tensor,
        z_graph: torch.Tensor,
        live_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed_sequence(ids, z_graph)
        for blk in self.blocks:
            if self.use_ckpt and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        h = self.norm_f(x)
        logits_fixed = F.linear(h, self.tok_emb.weight)
        if z_graph.dim() == 2:
            logits_graph = torch.matmul(self.ptr_proj(h), z_graph.T)
            if live_mask is not None:
                logits_graph = logits_graph.masked_fill(~live_mask.view(1, 1, -1), -1e4)
        else:
            logits_graph = torch.bmm(self.ptr_proj(h), z_graph.transpose(1, 2))
            if live_mask is not None:
                logits_graph = logits_graph.masked_fill(~live_mask.unsqueeze(1), -1e4)
        return torch.cat([logits_fixed, logits_graph], dim=-1)


def load_vocab(path: pathlib.Path) -> dict[str, int]:
    raw = json.loads(path.read_text())
    if isinstance(raw, dict) and "token_to_id" in raw:
        return {str(k): int(v) for k, v in raw["token_to_id"].items()}
    if isinstance(raw, list):
        return {str(tok): i for i, tok in enumerate(raw)}
    return {str(k): int(v) for k, v in raw.items() if isinstance(v, int)}


_TOKEN_RE = re.compile(r"<[A-Za-z_]+>|\n|\t|[A-Za-z]+|[^\sA-Za-z]")
_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}
_PUNCT_NORM = {
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2032": "'",
}


def tokenize_text(text: str, vocab: dict[str, int]) -> list[int]:
    """Deterministic longest-match subword/character tokenizer.

    Splits on whitespace/punctuation and falls back to longest-prefix subwords
    and single characters in `vocab`. Never maps unknown tokens to `<ans>`.
    """
    unk_id = vocab.get("<unk>", 1)
    nl_id = vocab.get("<nl>", 20)
    tab_id = vocab.get("<tab>", 19)
    out: list[int] = []
    for tok in _TOKEN_RE.findall(text):
        if tok == "<ABSTAIN>":
            out.append(ABSTAIN_ID)
            continue
        if tok == "<EOS>":
            out.append(EOS_ID)
            continue
        if tok == "\n":
            out.append(nl_id)
            continue
        if tok == "\t":
            out.append(tab_id)
            continue
        if tok in vocab:
            out.append(vocab[tok])
            continue
        low = tok.lower()
        if low in vocab:
            out.append(vocab[low])
            continue
        i = 0
        n = len(low)
        while i < n:
            matched = False
            for j in range(min(n, i + 24), i, -1):
                sub = low[i:j]
                if sub in vocab:
                    out.append(vocab[sub])
                    i = j
                    matched = True
                    break
            if not matched:
                ch = low[i]
                if ch in _DIGIT_WORDS and _DIGIT_WORDS[ch] in vocab:
                    out.append(vocab[_DIGIT_WORDS[ch]])
                elif ch in _PUNCT_NORM and _PUNCT_NORM[ch] in vocab:
                    out.append(vocab[_PUNCT_NORM[ch]])
                else:
                    norm = "".join(
                        c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c)
                    )
                    if norm and norm in vocab:
                        out.append(vocab[norm])
                    else:
                        out.append(unk_id)
                i += 1
    return out


def detokenize_ids(ids: list[int], id_to_token: dict[int, str], tg: TurnGraph | None = None) -> str:
    """Convert a sequence of target/predicted token IDs back to readable text."""
    parts: list[str] = []
    nodes = tg.nodes(live_only=False) if tg is not None else []
    for tid in ids:
        if tid == EOS_ID:
            break
        if tid == ABSTAIN_ID:
            parts.append("<ABSTAIN>")
        elif tid >= V_FIXED:
            idx = tid - V_FIXED
            if 0 <= idx < len(nodes):
                parts.append(str(nodes[idx].payload.get("surface", f"<node:{idx}>")))
            else:
                parts.append(f"<node:{idx}>")
        else:
            tok = id_to_token.get(tid, "<unk>")
            if tok == "<nl>":
                parts.append("\n")
            elif tok == "<tab>":
                parts.append("\t")
            else:
                parts.append(tok)
    return " ".join(parts)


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
        g.add(
            "evidence",
            {
                "subtype": str(n.get("kind") or "evidence"),
                "surface": surf,
                "pos": int(n.get("pos", 0)),
                "role_tokens": roles,
            },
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
        target_ids = tokenize_text(target_raw, vocab)[:128]
    else:
        for item in target_raw[:128]:
            if isinstance(item, dict) and "node" in item:
                ni = id_map.get(int(item["node"]), 0)
                target_ids.append(V_FIXED + ni)
            elif isinstance(item, int):
                target_ids.append(min(max(item, 0), V_FIXED - 1))
            else:
                target_ids.extend(tokenize_text(str(item), vocab))
        target_ids = target_ids[:128]
    if not target_ids or target_ids[-1] != EOS_ID:
        target_ids.append(EOS_ID)
    return g, prefix + target_ids, len(prefix)


def load_rows(data_dir: pathlib.Path, max_per_file: int) -> list[dict]:
    rows = []
    files = sorted(p for p in data_dir.glob("*.jsonl") if not p.name.startswith("exam_"))
    for p in files:
        with p.open() as f:
            for i, line in enumerate(f):
                if max_per_file > 0 and i >= max_per_file:
                    break
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def format_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:d}h{m:02d}m{sec:02d}s"
    if m > 0:
        return f"{m:d}m{sec:02d}s"
    return f"{sec:d}s"


def atomic_save_checkpoint(
    out_dir: pathlib.Path,
    step: int,
    enc: nn.Module,
    writer: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    rng: random.Random,
    tok_count: int,
    nan_skips: int,
    keep_last: int = 3,
) -> pathlib.Path:
    enc_raw = getattr(enc, "_orig_mod", enc)
    writer_raw = getattr(writer, "_orig_mod", writer)
    payload = {
        "step": step,
        "enc": enc_raw.state_dict(),
        "writer": writer_raw.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "py_rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "tok_count": tok_count,
        "nan_skips": nan_skips,
    }

    step_path = out_dir / f"ckpt_step_{step:07d}.pt"
    tmp_step = out_dir / f".ckpt_step_{step:07d}.pt.tmp"
    torch.save(payload, tmp_step)
    os.replace(tmp_step, step_path)

    latest_path = out_dir / "latest.pt"
    tmp_latest = out_dir / ".latest.pt.tmp"
    torch.save(payload, tmp_latest)
    os.replace(tmp_latest, latest_path)

    all_ckpts = sorted(out_dir.glob("ckpt_step_*.pt"))
    if len(all_ckpts) > keep_last:
        for old in all_ckpts[:-keep_last]:
            old.unlink(missing_ok=True)

    return step_path


def has_nonfinite_grads(params: list[nn.Parameter]) -> bool:
    for p in params:
        if p.grad is not None:
            if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                return True
    return False


def preflight_check(
    rows: list[dict],
    vocab: dict[str, int],
    max_rows: int = 100,
    max_unk_rate: float = 0.01,
) -> tuple[int, int, float]:
    """Hard pre-flight data guard on the first `max_rows` rows.

    Raises RuntimeError if `<ans>` appears in any target sequence or if the
    unknown-token rate exceeds `max_unk_rate` (default 1%).
    """
    ans_id = vocab.get("<ans>", 16)
    unk_id = vocab.get("<unk>", 1)
    total_tokens = 0
    unk_tokens = 0
    for idx, row in enumerate(rows[:max_rows]):
        _, seq, pref_len = row_to_turn_graph_and_seq(row, vocab)
        tgt_ids = seq[pref_len:]
        if ans_id in tgt_ids:
            raise RuntimeError(
                f"Pre-flight data guard failed: <ans> (id={ans_id}) found in target of row {idx}"
            )
        total_tokens += len(tgt_ids)
        unk_tokens += sum(1 for tid in tgt_ids if tid == unk_id)
    unk_rate = unk_tokens / max(1, total_tokens)
    if unk_rate > max_unk_rate:
        raise RuntimeError(
            f"Pre-flight data guard failed: unknown-token rate {unk_rate:.4%} "
            f"({unk_tokens}/{total_tokens}) exceeds {max_unk_rate:.2%}"
        )
    return total_tokens, unk_tokens, unk_rate


@torch.no_grad()
def greedy_decode(
    enc: nn.Module,
    writer: nn.Module,
    row: dict,
    vocab: dict[str, int],
    device: torch.device,
    max_new_tokens: int = 64,
) -> tuple[list[int], list[int], TurnGraph]:
    """Greedy autoregressive decode from a row's graph+mode prefix."""
    was_enc_train = enc.training
    was_writer_train = writer.training
    enc.eval()
    writer.eval()
    try:
        tg, seq, pref_len = row_to_turn_graph_and_seq(row, vocab)
        target_ids = seq[pref_len:]
        cur = list(seq[:pref_len])
        pg = project_turn_graph(tg, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z = enc(pg)
            pred_ids: list[int] = []
            for _ in range(max_new_tokens):
                inp = torch.tensor([cur], dtype=torch.long, device=device)
                logits = writer(inp, z, pg.live_mask)[0, -1]
                nxt = int(torch.argmax(logits).item())
                pred_ids.append(nxt)
                cur.append(nxt)
                if nxt == EOS_ID:
                    break
        return target_ids, pred_ids, tg
    finally:
        enc.train(was_enc_train)
        writer.train(was_writer_train)


def log_generation_preview(
    step: int,
    enc: nn.Module,
    writer: nn.Module,
    sample_rows: list[dict],
    vocab: dict[str, int],
    id_to_token: dict[int, str],
    device: torch.device,
    max_new_tokens: int = 48,
) -> None:
    print(f"--- Generation preview (step {step}) ---", flush=True)
    for idx, row in enumerate(sample_rows):
        tgt_ids, pred_ids, tg = greedy_decode(
            enc, writer, row, vocab, device, max_new_tokens=max_new_tokens
        )
        tgt_str = detokenize_ids(tgt_ids, id_to_token, tg)
        pred_str = detokenize_ids(pred_ids, id_to_token, tg)
        print(f"  [{idx}] TARGET: {tgt_str}", flush=True)
        print(f"  [{idx}] PRED:   {pred_str}", flush=True)


def run_preflight(
    enc: nn.Module,
    writer: nn.Module,
    rows: list[dict],
    vocab: dict[str, int],
    device: torch.device,
    n_steps: int = 5,
) -> None:
    tot_tok, unk_tok, unk_rate = preflight_check(rows, vocab, max_rows=100, max_unk_rate=0.01)
    print(
        f"Pre-flight data guard passed (checked {min(100, len(rows))} rows, "
        f"tokens={tot_tok}, unk={unk_tok} [{unk_rate:.3%}], <ans>=0).",
        flush=True,
    )
    if n_steps <= 0:
        return
    print(f"Running {n_steps}-step pre-flight sanity check...", flush=True)
    enc.train()
    writer.train()
    params = list(enc.parameters()) + list(writer.parameters())
    for i in range(n_steps):
        row = rows[i % len(rows)]
        tg, seq, pref_len = row_to_turn_graph_and_seq(row, vocab)
        pg = project_turn_graph(tg, device=device)
        inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor(seq[pref_len:], dtype=torch.long, device=device)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z = enc(pg)
            logits = writer(inp, z, pg.live_mask)[0, pref_len - 1 :]
            loss = F.cross_entropy(logits, tgt)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Pre-flight failed at step {i + 1}: non-finite loss {loss.item()}")
        loss.backward()
        if has_nonfinite_grads(params):
            raise RuntimeError(f"Pre-flight failed at step {i + 1}: non-finite gradients")
        for p in params:
            p.grad = None
    vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
    print(f"Pre-flight passed ({n_steps} steps, peak_vram={vram_gb:.2f} GB).", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="H100 80GB trainer for 350M Graph-Bound Writer + Graph-JEPA Encoder C")
    ap.add_argument("--data-dir", default="/home/eclipse/Documents/GitHub/rebar/data/writer")
    ap.add_argument("--extra-data-dir", action="append", default=[], help="Additional data dir(s) to mix into training")
    ap.add_argument("--extra-repeat", type=int, default=3, help="Repeat factor for rows from --extra-data-dir")
    ap.add_argument("--vocab", default="/home/eclipse/Documents/GitHub/rebar/models/writer/fixed_vocab.json")
    ap.add_argument("--out-dir", default="/home/eclipse/Documents/GitHub/rebar/models/writer_350m")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="wsd", help="LR schedule: wsd (Warmup-Stable-Decay) or cosine")
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--cooldown-steps", type=int, default=0, help="Cooldown steps at end of WSD schedule (0 = flat peak LR)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--max-per-file", type=int, default=20000)
    ap.add_argument("--hourly-rate", type=float, default=2.10)
    ap.add_argument("--preflight-steps", type=int, default=5)
    ap.add_argument("--init-weights", default=None, help="Path to weights-only .pt file to warm-start enc & writer")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile")
    ap.add_argument("--grad-ckpt", action="store_true", help="Enable per-layer gradient checkpointing")
    ap.add_argument("--tiny", action="store_true", help="Use tiny model for fast smoke testing")
    ap.add_argument("--cpu", action="store_true", help="Force CPU execution")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vocab = load_vocab(pathlib.Path(args.vocab))
    id_to_token = {v: k for k, v in vocab.items()}
    rows = load_rows(pathlib.Path(args.data_dir), args.max_per_file)
    for extra_dir in args.extra_data_dir:
        extra_path = pathlib.Path(extra_dir)
        if not extra_path.exists():
            print(f"[WARN] --extra-data-dir {extra_path} does not exist, skipping.", flush=True)
            continue
        extra_rows = load_rows(extra_path, args.max_per_file)
        if extra_rows:
            rep = max(1, args.extra_repeat)
            rows.extend(extra_rows * rep)
            print(
                f"Mixed {len(extra_rows)} rows x{rep} = {len(extra_rows) * rep} from {extra_path}",
                flush=True,
            )
    assert rows, f"No training rows found in {args.data_dir}"
    preview_rows = rows[:2]
    rng = random.Random(2027)

    model_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if args.tiny:
        enc = GraphJEPAEncoder(d_hidden=128, d_out=128, n_rounds=2).to(device=device, dtype=model_dtype)
        writer = GraphBoundWriter350M(
            n_layers=2, d_model=128, n_q=4, n_kv=2, d_ff=256, use_ckpt=args.grad_ckpt
        ).to(device=device, dtype=model_dtype)
    else:
        enc = GraphJEPAEncoder(d_hidden=128, d_out=1024, n_rounds=2).to(device=device, dtype=model_dtype)
        writer = GraphBoundWriter350M(
            n_layers=24, d_model=1024, n_q=16, n_kv=4, d_ff=3584, use_ckpt=args.grad_ckpt
        ).to(device=device, dtype=model_dtype)

    enc_p = sum(p.numel() for p in enc.parameters())
    w_p = sum(p.numel() for p in writer.parameters())
    print(
        f"Device: {device} | dtype: {model_dtype} | GraphJEPAEncoder: {enc_p/1e6:.2f}M | "
        f"GraphBoundWriter: {w_p/1e6:.2f}M | Rows: {len(rows)}",
        flush=True,
    )

    if args.compile:
        print("Compiling encoder and writer with torch.compile...", flush=True)
        enc = torch.compile(enc)
        writer = torch.compile(writer)

    params = list(enc.parameters()) + list(writer.parameters())
    opt = torch.optim.AdamW(
        params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=(device.type == "cuda"),
    )

    total_opt_steps = max(1, math.ceil(args.steps / max(1, args.grad_accum)))
    warmup = min(args.warmup_steps, max(1, total_opt_steps // 10))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(max(1, warmup))
        if args.lr_schedule == "wsd":
            if args.cooldown_steps > 0:
                decay_start = max(warmup, total_opt_steps - args.cooldown_steps)
                if step_idx >= decay_start:
                    progress = float(step_idx - decay_start) / float(max(1, args.cooldown_steps))
                    progress = min(max(progress, 0.0), 1.0)
                    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            return 1.0
        progress = float(step_idx - warmup) / float(max(1, total_opt_steps - warmup))
        progress = min(max(progress, 0.0), 1.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "latest.pt"
    start_step = 0
    tok_count = 0
    nan_skips = 0

    if latest.exists():
        ckpt = torch.load(latest, map_location=device, weights_only=False)
        getattr(enc, "_orig_mod", enc).load_state_dict(ckpt["enc"])
        getattr(writer, "_orig_mod", writer).load_state_dict(ckpt["writer"])
        if "optimizer" in ckpt:
            opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            sched.load_state_dict(ckpt["scheduler"])
        if "py_rng" in ckpt:
            rng.setstate(ckpt["py_rng"])
        if "torch_rng" in ckpt and ckpt["torch_rng"] is not None:
            torch.set_rng_state(ckpt["torch_rng"].cpu())
        if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in ckpt["cuda_rng"]])
        start_step = int(ckpt.get("step", 0))
        tok_count = int(ckpt.get("tok_count", 0))
        nan_skips = int(ckpt.get("nan_skips", 0))
        print(f"Resumed from {latest} at step {start_step} (tok_count={tok_count}, nan_skips={nan_skips})", flush=True)
    else:
        if args.init_weights:
            init_path = pathlib.Path(args.init_weights)
            w_ckpt = torch.load(init_path, map_location=device, weights_only=False)
            getattr(enc, "_orig_mod", enc).load_state_dict(w_ckpt["enc"])
            getattr(writer, "_orig_mod", writer).load_state_dict(w_ckpt["writer"])
            print(f"Warm-started enc & writer weights from {init_path} (fresh optimizer/scheduler)", flush=True)
        run_preflight(enc, writer, rows, vocab, device, n_steps=args.preflight_steps)

    if start_step >= args.steps:
        print(f"Already at step {start_step} >= target {args.steps}. Nothing to do.", flush=True)
        return

    t0 = time.perf_counter()
    running_loss = 0.0
    steps_since_log = 0
    log_every = 1 if args.steps <= 20 else args.log_every
    opt.zero_grad(set_to_none=True)

    enc.train()
    writer.train()
    bucket_queue: list[list[tuple[TurnGraph, list[int], int]]] = []

    for step in range(start_step + 1, args.steps + 1):
        if not bucket_queue:
            pool_size = args.batch_size * 4
            pool = [row_to_turn_graph_and_seq(rng.choice(rows), vocab) for _ in range(pool_size)]
            pool.sort(key=lambda item: len(item[1]))
            buckets = [pool[i : i + args.batch_size] for i in range(0, pool_size, args.batch_size)]
            rng.shuffle(buckets)
            bucket_queue.extend(buckets)
        batch = bucket_queue.pop()

        pgs = []
        seqs: list[list[int]] = []
        pref_lens: list[int] = []
        for tg, seq, pref_len in batch:
            pgs.append(project_turn_graph(tg, device=device))
            seqs.append(seq)
            pref_lens.append(pref_len)
            tok_count += len(seq)

        bsz = len(seqs)
        t_max = max(len(s) - 1 for s in seqs)
        ids = torch.zeros((bsz, t_max), dtype=torch.long, device=device)
        targets = torch.full((bsz, t_max), -100, dtype=torch.long, device=device)
        for b, (seq, pref_len) in enumerate(zip(seqs, pref_lens)):
            t_b = len(seq) - 1
            ids[b, :t_b] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            targets[b, pref_len - 1 : t_b] = torch.tensor(seq[pref_len:], dtype=torch.long, device=device)

        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            z_list = [enc(pg) for pg in pgs]
            n_max = max(z.size(0) for z in z_list)
            d_model = z_list[0].size(-1)
            z_graph = z_list[0].new_zeros((bsz, n_max, d_model))
            live_mask = torch.zeros((bsz, n_max), dtype=torch.bool, device=device)
            for b, (z_i, pg) in enumerate(zip(z_list, pgs)):
                ni = z_i.size(0)
                z_graph[b, :ni] = z_i
                live_mask[b, :ni] = pg.live_mask

            logits = writer(ids, z_graph, live_mask)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100) / args.grad_accum

        if not torch.isfinite(loss):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            print(f"[WARN] step {step}: non-finite loss, skipping step (total_skips={nan_skips})", flush=True)
            continue

        loss.backward()
        step_loss = float(loss.item()) * args.grad_accum

        running_loss += step_loss
        steps_since_log += 1

        if step % args.grad_accum == 0 or step == args.steps:
            if has_nonfinite_grads(params):
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
                print(f"[WARN] step {step}: non-finite gradients, skipping optimizer step (total_skips={nan_skips})", flush=True)
            else:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        if step % log_every == 0 or step == args.steps:
            dt = max(time.perf_counter() - t0, 1e-6)
            done_in_run = step - start_step
            sec_per_step = dt / max(1, done_in_run)
            eta_sec = sec_per_step * (args.steps - step)
            cost_so_far = (dt / 3600.0) * args.hourly_rate
            vram_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            lr_now = opt.param_groups[0]["lr"]
            avg_loss = running_loss / max(1, steps_since_log)
            print(
                f"step {step:6d}/{args.steps} | loss={avg_loss:.4f} | lr={lr_now:.2e} | "
                f"{tok_count/dt:6.0f} tok/s | vram={vram_gb:.2f}GB | "
                f"elapsed={format_duration(dt)} | eta={format_duration(eta_sec)} | "
                f"cost=${cost_so_far:.3f} (${args.hourly_rate:.2f}/hr)",
                flush=True,
            )
            running_loss = 0.0
            steps_since_log = 0

        if step % args.save_every == 0 or step == args.steps:
            saved = atomic_save_checkpoint(
                out_dir=out_dir,
                step=step,
                enc=enc,
                writer=writer,
                opt=opt,
                sched=sched,
                rng=rng,
                tok_count=tok_count,
                nan_skips=nan_skips,
                keep_last=3,
            )
            print(f"Saved atomic checkpoint: {saved.name} + latest.pt (step {step})", flush=True)
            log_generation_preview(
                step=step,
                enc=enc,
                writer=writer,
                sample_rows=preview_rows,
                vocab=vocab,
                id_to_token=id_to_token,
                device=device,
            )


if __name__ == "__main__":
    main()
