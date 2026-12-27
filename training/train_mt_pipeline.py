"""Train the multi-tool pipeline NN: supervised warm-start + GRPO RL.

Training data is synthetic and open-only (no BFCL episodes/gold).  The RL
reward comes from the deterministic synthetic blueprint environment.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from model.pipeline_planner import PipelineConfig, PipelinePlanner
from training.mt_pipeline_data import evaluate


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _batch(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def _metrics(model, rows, device, limit=0):
    rows = rows[:limit] if limit else rows
    out = {"n": 0, "exact": 0, "valid": 0, "tool_f1": 0.0,
           "dep_f1": 0.0, "reward": 0.0,
           "multi_call_completion": 0.0, "execution_success": 0}
    for row in rows:
        pred = model.sample_plans([row], device=device, sample=False,
                                  group=1)[0]
        ev = evaluate(row, pred["calls"], pred["deps"])
        out["n"] += 1
        for key in ("exact", "valid", "execution_success"):
            out[key] += int(bool(ev.get(key, 0)))
        for key in ("tool_f1", "dep_f1", "reward",
                    "multi_call_completion"):
            out[key] += float(ev.get(key, 0.0))
    n = max(1, out["n"])
    for key in ("tool_f1", "dep_f1", "reward",
                "multi_call_completion"):
        out[key] /= n
    out["exact"] = out["exact"] / n
    out["valid"] = out["valid"] / n
    out["execution_success"] = out["execution_success"] / n
    return out


def _supervised_epoch(model, rows, opt, device, batch_size=4):
    model.train()
    total = 0.0
    n = 0
    for chunk in _batch(rows, batch_size):
        out = model.forward_teacher(
            chunk, [r.get("plan") or [] for r in chunk], device=device)
        B, S, T1 = out["tool_logits"].shape
        target = torch.where(out["target_mask"], out["targets"],
                             out["targets"].new_full(out["targets"].shape, -100))
        loss_tool = F.cross_entropy(
            out["tool_logits"].reshape(-1, T1), target.reshape(-1),
            ignore_index=-100)
        mask = out["dep_mask"]
        dep_loss = (F.binary_cross_entropy_with_logits(
            out["dep_logits"], out["dep_target"], reduction="none") * mask)
        loss_dep = dep_loss.sum() / mask.sum().clamp(min=1)
        loss = loss_tool + 0.5 * loss_dep
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += float(loss.detach())
        n += 1
    return total / max(1, n)


def _grpo(model, rows, opt, device, steps=30, group=4, lr=0.0,
          batch_tasks=4, entropy_coef=0.01):
    """GRPO over a batch of tasks, with policy entropy regularization."""
    model.eval()  # frozen encoder + deterministic head dropout; grads still flow
    rng = random.Random(13)
    history = []
    for step in range(int(steps)):
        picked = [rng.choice(rows) for _ in range(max(1, int(batch_tasks)))]
        all_adv = []
        all_logp = []
        all_ent = []
        rewards_all = []
        exact_all = []
        for row in picked:
            rolls = model.sample_plans(
                [row], device=device, sample=True, group=group, temperature=1.0)
            rewards = []
            evals = []
            for roll in rolls:
                ev = evaluate(row, roll["calls"], roll["deps"])
                evals.append(ev)
                rewards.append(float(ev["reward"]))
            r = torch.tensor(rewards, device=device, dtype=torch.float32)
            # group-normalized advantage for this task; zero-variance groups
            # contribute zero advantage rather than an arbitrary sign.
            adv = (r - r.mean()) / (r.std(unbiased=False) + 1e-6)
            all_adv.extend(adv)
            all_logp.extend([roll["logprob"] for roll in rolls])
            all_ent.extend([roll["entropy"] for roll in rolls])
            rewards_all.extend(rewards)
            exact_all.extend([int(e["exact"]) for e in evals])
        adv = torch.stack([a.to(device) for a in all_adv])
        logp = torch.stack(all_logp)
        ent = torch.stack(all_ent)
        loss = -(adv.detach() * logp).mean() - entropy_coef * ent.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history.append({"step": step,
                        "reward": sum(rewards_all) / len(rewards_all),
                        "exact": sum(exact_all) / len(exact_all),
                        "entropy": float(ent.mean().detach())})
    return history

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--out", default="models/mt_pipeline/mt_pipeline.pt")
    ap.add_argument("--supervised-epochs", type=int, default=1)
    ap.add_argument("--rl-steps", type=int, default=30)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--rl-batch-tasks", type=int, default=4)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--rl-lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--init", default="")
    ap.add_argument("--unfreeze-layers", type=int, default=0)
    ap.add_argument("--include-param-desc", action="store_true")
    ap.add_argument("--max-query-tokens", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--max-tools", type=int, default=10)
    args = ap.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA required for pipeline training")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    # Repeated tools are legal and required by many multi-call plans.
    train = _load(args.train)
    valid = _load(args.valid)
    print("pipeline rows", {"train": len(train), "valid": len(valid)},
          flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = PipelineConfig(max_steps=4, max_tools=args.max_tools,
                         max_length=args.max_len,
                         include_param_desc=args.include_param_desc,
                         max_query_tokens=args.max_query_tokens)
    model = PipelinePlanner(cfg).to(device)
    if args.unfreeze_layers:
        n = model.unfreeze_last_layers(args.unfreeze_layers)
        print("unfroze encoder layers", n, flush=True)
    if args.init:
        data = torch.load(args.init, map_location=device)
        model.load_state_dict(data["state_dict"], strict=True)
        print("loaded init", args.init, flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    for epoch in range(int(args.supervised_epochs)):
        loss = _supervised_epoch(model, train, opt, device, args.batch)
        metrics = _metrics(model, valid, device, limit=0)
        print("supervised epoch", epoch + 1, "loss", round(loss, 4),
              json.dumps(metrics, sort_keys=True), flush=True)
    if args.rl_steps:
        pre_rl = out.with_name(out.stem + "_supervised.pt")
        torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, pre_rl)
        print("saved supervised", pre_rl, flush=True)
        rl_opt = torch.optim.AdamW(params, lr=args.rl_lr, weight_decay=0.01)
        history = _grpo(model, train, rl_opt, device, args.rl_steps,
                        args.group, args.rl_lr, args.rl_batch_tasks,
                        args.entropy_coef)
        metrics = _metrics(model, valid, device, limit=0)
        print("rl", json.dumps(history[-3:], sort_keys=True), flush=True)
        print("post-rl", json.dumps(metrics, sort_keys=True), flush=True)
    torch.save({"config": cfg.__dict__, "state_dict": model.state_dict()}, out)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
