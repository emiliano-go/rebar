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
import time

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


def run_preflight(
    enc: nn.Module,
    writer: nn.Module,
    rows: list[dict],
    vocab: dict[str, int],
    device: torch.device,
    n_steps: int = 5,
) -> None:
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
    ap.add_argument("--vocab", default="/home/eclipse/Documents/GitHub/rebar/models/writer/fixed_vocab.json")
    ap.add_argument("--out-dir", default="/home/eclipse/Documents/GitHub/rebar/models/writer_350m")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=500)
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
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    vocab = load_vocab(pathlib.Path(args.vocab))
    rows = load_rows(pathlib.Path(args.data_dir), args.max_per_file)
    assert rows, f"No training rows found in {args.data_dir}"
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

    warmup = min(args.warmup_steps, max(1, args.steps // 10))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(max(1, warmup))
        progress = float(step_idx - warmup) / float(max(1, args.steps - warmup))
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

    for step in range(start_step + 1, args.steps + 1):
        pgs = []
        seqs: list[list[int]] = []
        pref_lens: list[int] = []
        for _ in range(args.batch_size):
            row = rng.choice(rows)
            tg, seq, pref_len = row_to_turn_graph_and_seq(row, vocab)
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


if __name__ == "__main__":
    main()
