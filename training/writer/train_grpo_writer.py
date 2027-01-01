"""RLVR with GRPO trainer for the Graph-Bound Writer.

Samples N candidates per prompt, scores them with deterministic verifiable
rewards (Python sandbox pass, safe_bash safety, and TurnGraph live_mask /
provenance check), and updates the policy with group-relative advantage.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import random

import torch
import torch.nn.functional as F

from organ.graph.bash_projector import project_safe_bash
from organ.graph.jepa_writer import BOS_ID, EOS_ID, V_FIXED, GraphJEPAEncoder, project_turn_graph
from organ.graph.python_sandbox import run_python_sandbox
from organ.graph.turn_graph import TurnGraph
from training.writer.train_350m_writer import GraphBoundWriter350M, load_vocab
from training.writer.train_dpo_writer import encode_text, sequence_logprob


def decode_tokens(ids: list[int], inv_vocab: dict[int, str] | None) -> str:
    if not inv_vocab:
        return " ".join(str(i) for i in ids if i not in (BOS_ID, EOS_ID))
    words = [inv_vocab.get(i, "") for i in ids if i not in (BOS_ID, EOS_ID)]
    return " ".join(w for w in words if w)


@torch.no_grad()
def sample_candidate(
    model: GraphBoundWriter350M,
    prompt_ids: list[int],
    z_graph: torch.Tensor,
    live_mask: torch.Tensor,
    max_new_tokens: int = 16,
    temperature: float = 1.0,
    device: torch.device = torch.device("cpu"),
) -> list[int]:
    ids = list(prompt_ids[:-1])  # strip trailing EOS
    for _ in range(max_new_tokens):
        x = torch.tensor([ids], device=device)
        logits = model(x, z_graph, live_mask=live_mask)[:, -1, :]
        # Restrict sampling to fixed vocab for text/code generation
        probs = F.softmax(logits[:, :V_FIXED].float() / max(temperature, 1e-5), dim=-1)
        nxt = int(torch.multinomial(probs, num_samples=1).item())
        ids.append(nxt)
        if nxt == EOS_ID:
            break
    if ids[-1] != EOS_ID:
        ids.append(EOS_ID)
    return ids


def verify_candidate_reward(
    mode: str,
    prompt: str,
    candidate_text: str,
    enc: GraphJEPAEncoder,
    device: torch.device,
) -> float:
    """Deterministic verifiable reward: sandbox/safe_bash + TurnGraph live_mask/provenance."""
    g = TurnGraph()
    req_id = g.request(prompt)
    reward = 0.0

    if mode == "CODE":
        _, data = run_python_sandbox(candidate_text, g, for_=req_id)
        if data.get("status") == "done":
            reward += 1.0
    elif mode == "BASH":
        _, data = project_safe_bash(candidate_text, g, for_=req_id)
        if data.get("status") == "done":
            reward += 1.0

    live_mask = project_turn_graph(g, device).live_mask
    live_nodes = g.nodes(live_only=True)
    if bool(live_mask.any().item()) and len(live_nodes) > 0:
        reward += 0.5
    return reward


def load_prompts(path: pathlib.Path | None) -> list[dict[str, str]]:
    if path is not None and path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        out = [
            {"mode": str(r.get("mode", "CODE")), "prompt": str(r.get("prompt", "task"))}
            for r in rows
            if r.get("prompt")
        ]
        if out:
            return out
    return [
        {"mode": "CODE", "prompt": "print(sum(range(1, 6)))"},
        {"mode": "BASH", "prompt": "ls -la ."},
    ]


def train_grpo(args: argparse.Namespace) -> float:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    vocab = load_vocab(args.vocab) if args.vocab and args.vocab.exists() else None
    inv_vocab = {v: k for k, v in vocab.items()} if vocab else None
    prompts = load_prompts(args.prompts)

    if args.tiny:
        model = GraphBoundWriter350M(
            n_layers=2, d_model=64, n_q=4, n_kv=2, d_ff=128, use_ckpt=False
        ).to(device)
        enc = GraphJEPAEncoder(d_out=64).to(device)
    else:
        model = GraphBoundWriter350M(use_ckpt=True).to(device)
        enc = GraphJEPAEncoder(d_out=1024).to(device)

    opt = torch.optim.Adafactor(model.parameters(), lr=args.lr)
    use_bf16 = device.type == "cuda"
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    rng = random.Random(args.seed)
    last_loss = 0.0

    for step in range(1, args.steps + 1):
        item = rng.choice(prompts)
        g = TurnGraph()
        g.request(item["prompt"])
        proj = project_turn_graph(g, device)
        z_graph, live_mask = enc(proj), proj.live_mask
        p_ids = encode_text(item["prompt"], vocab, max_len=64)
        prompt_len = len(p_ids) - 1

        model.eval()
        candidates: list[list[int]] = []
        rewards: list[float] = []
        for _ in range(args.group_size):
            cand_ids = sample_candidate(
                model, p_ids, z_graph, live_mask,
                max_new_tokens=args.max_new_tokens, device=device,
            )
            cand_text = decode_tokens(cand_ids[prompt_len:], inv_vocab)
            r = verify_candidate_reward(item["mode"], item["prompt"], cand_text, enc, device)
            candidates.append(cand_ids)
            rewards.append(r)

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        adv = (r_tensor - r_tensor.mean()) / (r_tensor.std(unbiased=False) + 1e-8)

        model.train()
        opt.zero_grad(set_to_none=True)
        total_loss = torch.tensor(0.0, device=device)
        with amp_ctx:
            for cand_ids, a_i in zip(candidates, adv):
                seq = torch.tensor([cand_ids], device=device)
                lp = sequence_logprob(model, seq, z_graph, live_mask, prompt_len, avg=True)
                total_loss = total_loss - (a_i * lp.squeeze(0)) / len(candidates)

        total_loss.backward()
        opt.step()
        last_loss = float(total_loss.item())
        if step % max(1, args.log_every) == 0 or step == args.steps:
            print(
                f"[grpo] step={step}/{args.steps} mean_reward={r_tensor.mean().item():.3f} loss={last_loss:.4f}"
            )

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict()}, args.out_dir / "grpo_writer.pt")
    return last_loss


def main() -> None:
    ap = argparse.ArgumentParser(description="RLVR with GRPO trainer for Graph-Bound Writer.")
    ap.add_argument("--prompts", type=pathlib.Path, default=pathlib.Path("data/writer/self_correction.jsonl"))
    ap.add_argument("--vocab", type=pathlib.Path, default=pathlib.Path("models/writer/fixed_vocab.json"))
    ap.add_argument("--out_dir", type=pathlib.Path, default=None)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--group_size", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--log_every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    train_grpo(args)


if __name__ == "__main__":
    main()
