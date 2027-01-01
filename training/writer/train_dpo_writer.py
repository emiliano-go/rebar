"""CodeDPO / execution-preference trainer for the Graph-Bound Writer.

Supports reference-free SimPO (default) and frozen-reference DPO in bfloat16
with Adafactor for 8 GB VRAM GPUs.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import pathlib
import random

import torch
import torch.nn.functional as F

from organ.graph.jepa_writer import BOS_ID, EOS_ID, V_FIXED, GraphJEPAEncoder, project_turn_graph
from organ.graph.turn_graph import TurnGraph
from training.writer.train_350m_writer import GraphBoundWriter350M, load_vocab


def encode_text(text: str, vocab: dict[str, int] | None, max_len: int = 128) -> list[int]:
    tokens = text.strip().split()
    ids: list[int] = [BOS_ID]
    for tok in tokens[: max_len - 2]:
        if vocab and tok in vocab:
            ids.append(vocab[tok])
        else:
            ids.append(4 + (abs(hash(tok)) % (V_FIXED - 4)))
    ids.append(EOS_ID)
    return ids


def sequence_logprob(
    model: GraphBoundWriter350M,
    ids: torch.Tensor,
    z_graph: torch.Tensor,
    live_mask: torch.Tensor,
    prompt_len: int,
    avg: bool = True,
) -> torch.Tensor:
    logits = model(ids, z_graph, live_mask=live_mask)
    shift_logits = logits[:, :-1, :]
    shift_labels = ids[:, 1:]
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(tok_lp)
    start = max(0, prompt_len - 1)
    mask[:, start:] = 1.0
    summed = (tok_lp * mask).sum(dim=-1)
    if avg:
        return summed / mask.sum(dim=-1).clamp(min=1.0)
    return summed


def load_pairs(path: pathlib.Path | None) -> list[dict[str, str]]:
    if path is not None and path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        pairs = []
        for r in rows:
            chosen = r.get("chosen") or r.get("fixed_attempt")
            rejected = r.get("rejected") or r.get("failed_attempt")
            prompt = r.get("prompt") or "task"
            if chosen and rejected:
                pairs.append({"prompt": str(prompt), "chosen": str(chosen), "rejected": str(rejected)})
        if pairs:
            return pairs
    return [
        {
            "prompt": "Compute sum of 1..5",
            "chosen": "print(sum(range(1, 6)))",
            "rejected": "print(sum(range(1, 6))",
        },
        {
            "prompt": "List workspace files",
            "chosen": "ls -la .",
            "rejected": "rm -rf /",
        },
    ]


def train_dpo(args: argparse.Namespace) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    vocab = load_vocab(args.vocab) if args.vocab and args.vocab.exists() else None
    pairs = load_pairs(args.data)

    if args.tiny:
        model = GraphBoundWriter350M(
            n_layers=2, d_model=64, n_q=4, n_kv=2, d_ff=128, use_ckpt=False
        ).to(device)
        enc = GraphJEPAEncoder(d_out=64).to(device)
    else:
        model = GraphBoundWriter350M(use_ckpt=True).to(device)
        enc = GraphJEPAEncoder(d_out=1024).to(device)

    ref_model = None
    if args.loss == "dpo":
        ref_model = copy.deepcopy(model).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.Adafactor(model.parameters(), lr=args.lr)
    use_bf16 = device.type == "cuda"
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    rng = random.Random(args.seed)
    model.train()
    last_loss = 0.0

    for step in range(1, args.steps + 1):
        pair = rng.choice(pairs)
        g = TurnGraph()
        g.request(pair["prompt"])
        proj = project_turn_graph(g, device)
        z_graph, live_mask = enc(proj), proj.live_mask

        p_ids = encode_text(pair["prompt"], vocab, max_len=64)
        c_ids = torch.tensor([p_ids[:-1] + encode_text(pair["chosen"], vocab, max_len=64)[1:]], device=device)
        r_ids = torch.tensor([p_ids[:-1] + encode_text(pair["rejected"], vocab, max_len=64)[1:]], device=device)
        prompt_len = len(p_ids) - 1

        opt.zero_grad(set_to_none=True)
        with amp_ctx:
            avg_flag = args.loss == "simpo"
            lp_c = sequence_logprob(model, c_ids, z_graph, live_mask, prompt_len, avg=avg_flag)
            lp_r = sequence_logprob(model, r_ids, z_graph, live_mask, prompt_len, avg=avg_flag)
            if args.loss == "simpo":
                margin = args.beta * (lp_c - lp_r - args.gamma)
            else:
                assert ref_model is not None
                with torch.no_grad():
                    ref_c = sequence_logprob(ref_model, c_ids, z_graph, live_mask, prompt_len, avg=False)
                    ref_r = sequence_logprob(ref_model, r_ids, z_graph, live_mask, prompt_len, avg=False)
                margin = args.beta * ((lp_c - ref_c) - (lp_r - ref_r))
            loss = -F.logsigmoid(margin).mean()

        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        if step % max(1, args.log_every) == 0 or step == args.steps:
            print(f"[dpo:{args.loss}] step={step}/{args.steps} loss={last_loss:.4f}")

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict()}, args.out_dir / "dpo_writer.pt")
    return last_loss


def main() -> None:
    ap = argparse.ArgumentParser(description="CodeDPO / SimPO trainer for Graph-Bound Writer.")
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/writer/self_correction.jsonl"))
    ap.add_argument("--vocab", type=pathlib.Path, default=pathlib.Path("models/writer/fixed_vocab.json"))
    ap.add_argument("--out_dir", type=pathlib.Path, default=None)
    ap.add_argument("--loss", choices=["simpo", "dpo"], default="simpo")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--log_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    train_dpo(args)


if __name__ == "__main__":
    main()
