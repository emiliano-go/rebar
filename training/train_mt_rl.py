"""GPU REINFORCE training for the MT structured planner head.

Actions are sampled from the factorised head: response mode, tool choice,
call count, and parameter-presence bits.  Argument spans/values are decoded by
the pointer/value heads and scored by the open mock environment.  The encoder
is frozen; no BFCL episode or gold call is loaded.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model.function_planner import (
    MODE_LABELS, FunctionPlannerConfig, FunctionPlannerHead,
    decode_planner_calls)
from training.function_planner_data import (
    build_example, collate_examples)
from training.mt_rl_env import OpenMTEnv, normalize_call, load_open_rows
from training.train_function_planner import (
    batch_to_device, encode_hidden, head_forward, load_encoder)


def _build_examples(rows, tokenizer, args):
    out, kept = [], []
    for row in rows:
        ex = build_example(
            row, tokenizer, max_length=args.max_len,
            max_tools=args.max_tools, max_params=args.max_params,
            max_calls=args.max_calls, max_spans=args.max_spans)
        if ex is not None:
            out.append(ex)
            kept.append(row)
    return out, kept


@torch.no_grad()
def _sample_batch(head, head_out, hidden, moved, batch, meta, rows, args,
                  device):
    """Draw one structured action per row; return sampled actions + logp."""
    B = len(rows)
    actions = []
    logps = []
    entropies = []
    for b, (row, m) in enumerate(zip(rows, meta)):
        mode_logits = head_out["mode_logits"][b]
        mode_dist = torch.distributions.Categorical(logits=mode_logits)
        mode_i = mode_dist.sample()
        logp = mode_dist.log_prob(mode_i)
        ent = mode_dist.entropy()
        mode_name = MODE_LABELS[int(mode_i)]
        calls = []
        if mode_name == "call":
            tool_dist = torch.distributions.Categorical(
                logits=head_out["tool_logits"][b])
            if args.stage == "count":
                # Curriculum stage 1: tool is frozen to the best current
                # choice; only call-count and abstention are explored.
                tool_i = tool_dist.probs.argmax()
            else:
                tool_i = tool_dist.sample()
                logp = logp + tool_dist.log_prob(tool_i)
                ent = ent + tool_dist.entropy()
            n_tools = head_out["tool_logits"].shape[1]
            if int(tool_i) >= n_tools:
                tool_i = torch.zeros_like(tool_i)
            # Call count is the first active slot; sample a slot categorical.
            act_logits = head_out["active_logits"][b, tool_i]
            act_dist = torch.distributions.Categorical(logits=act_logits)
            slot_i = act_dist.sample()
            logp = logp + act_dist.log_prob(slot_i)
            ent = ent + act_dist.entropy()
            count = int(slot_i) + 1
            # Sample presence bits for the selected tool's first call.
            p_logits = head_out["presence_logits"][b, tool_i, 0]
            p = torch.sigmoid(p_logits)
            if args.stage == "full":
                bits = torch.bernoulli(p)
                logp = logp - F.binary_cross_entropy_with_logits(
                    p_logits, bits, reduction="sum")
                ent = ent - (
                    p * torch.log(p.clamp_min(1e-6))
                    + (1 - p) * torch.log((1 - p).clamp_min(1e-6))).sum()
            else:
                # Stage 1/2: argument decisions stay greedy until the
                # call-count/tool policy is stable.
                bits = (p >= 0.5).to(p.dtype)
            # Force the sampled action into a one-row output for the pointer
            # decoder, so the returned argument spans/values belong to this
            # action and not to a different batch row.
            sub = {}
            for key, value in head_out.items():
                if torch.is_tensor(value) and value.dim() >= 1 \
                        and value.shape[0] == B:
                    sub[key] = value[b:b + 1].detach().clone()
            sub["active_logits"] = sub["active_logits"].fill_(-10.0)
            for s in range(min(count, args.max_calls)):
                sub["active_logits"][0, tool_i, s] = 10.0
            bits_for_decode = bits.to(sub["presence_logits"].dtype)
            sub["presence_logits"][0, tool_i, 0] = torch.where(
                bits_for_decode > 0.5,
                torch.full_like(p_logits, 10.0),
                torch.full_like(p_logits, -10.0))
            decoded = decode_planner_calls(
                sub, [m], call_threshold=0.5, presence_threshold=0.5,
                max_span_tokens=args.max_span_tokens, head=head,
                use_gate=True, action_min_logprob=-0.5)[0]
            calls = [c for c in (normalize_call(x) for x in decoded) if c]
        actions.append((mode_name, calls))
        logps.append(logp)
        entropies.append(ent)
    return actions, torch.stack(logps), torch.stack(entropies)


def train(head_hidden, head_out, actions, logps, entropies, rows, optimizer,
          baseline, args):
    total_reward = 0.0
    total_success = 0
    total_extra = 0
    metrics = []
    losses = []
    for i, (row, (mode_name, calls)) in enumerate(zip(rows, actions)):
        env = OpenMTEnv(row, expected_mode=str(row.get("mode") or "call"))
        reward, info = env.reward(calls, mode_name)
        total_reward += reward
        total_success += int(bool(info.get("success")))
        total_extra += int(info.get("extra_calls") or 0)
        advantage = float(reward) - baseline
        loss = -(logps[i] * advantage) - args.entropy * entropies[i]
        losses.append(loss)
        baseline = 0.95 * baseline + 0.05 * float(reward)
        metrics.append((float(reward), info))
    if losses:
        optimizer.zero_grad(set_to_none=True)
        (torch.stack(losses).mean()).backward()
        torch.nn.utils.clip_grad_norm_(head_hidden.parameters(), 1.0)
        optimizer.step()
    return (total_reward / max(1, len(rows)),
            total_success / max(1, len(rows)),
            total_extra / max(1, len(rows)), baseline, metrics)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--limit", type=int, default=1200)
    ap.add_argument("--synthesize", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--stage", choices=["count", "tool", "full"],
                    default="full")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-tools", type=int, default=16)
    ap.add_argument("--max-params", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--max-span-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable; refusing CPU training")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tokenizer, encoder = load_encoder(device, torch.float32)
    rows = load_open_rows(list(args.train), limit=args.limit,
                          eval_data=args.eval_data,
                          synthesize=args.synthesize)
    print("rl open rows", len(rows), flush=True)
    examples, rows = _build_examples(rows, tokenizer, args)
    print("rl examples", len(examples), flush=True)
    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size), max_tools=args.max_tools,
        max_params=args.max_params, max_calls=args.max_calls,
        max_spans=args.max_spans)
    head = FunctionPlannerHead(cfg).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        head.load_state_dict(ck.get("state_dict", ck), strict=False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    baseline = 0.0
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(examples)))
        random.shuffle(order)
        t0 = time.time()
        total = success = extra = 0.0
        for start in range(0, len(order), args.batch):
            idxs = order[start:start + args.batch]
            exs = [examples[i] for i in idxs]
            batch = collate_examples(exs)
            moved = batch_to_device(batch, device)
            with torch.no_grad():
                hidden = encode_hidden(encoder, moved, device, True)
            head.train()
            head_out = head_forward(head, hidden, moved)
            actions, logps, entropies = _sample_batch(
                head, head_out, hidden, moved, batch, batch["meta"],
                [rows[i] for i in idxs], args, device)
            # The sampled actions were produced with no_grad; attach the
            # current head log-probs to the same action indices instead.
            new_logps = []
            new_ents = []
            for j, (row, (mode_name, calls)) in enumerate(
                    zip([rows[i] for i in idxs], actions)):
                mode_i = MODE_LABELS.index(mode_name)
                mode_dist = torch.distributions.Categorical(
                    logits=head_out["mode_logits"][j])
                lp = mode_dist.log_prob(torch.tensor(
                    mode_i, device=device))
                ent = mode_dist.entropy()
                if mode_name == "call" and calls:
                    name = calls[0]["name"]
                    tool_names = [str(fn.get("name")) for fn in
                                  batch["meta"][j]["tools"]]
                    if name in tool_names:
                        ti = tool_names.index(name)
                        if args.stage != "count":
                            tool_dist = torch.distributions.Categorical(
                                logits=head_out["tool_logits"][j])
                            lp = lp + tool_dist.log_prob(torch.tensor(
                                ti, device=device))
                            ent = ent + tool_dist.entropy()
                        # Reconstruct count from decoded calls for this tool.
                        count = sum(1 for c in calls
                                    if c["name"] == name)
                        act_dist = torch.distributions.Categorical(
                            logits=head_out["active_logits"][j, ti])
                        slot = min(max(0, count - 1),
                                   args.max_calls - 1)
                        lp = lp + act_dist.log_prob(torch.tensor(
                            slot, device=device))
                        ent = ent + act_dist.entropy()
                        if args.stage == "full":
                            pnames = list(
                                (batch["meta"][j].get("param_names") or
                                 [[]])[ti])[:args.max_params]
                            if pnames:
                                p_logits = head_out["presence_logits"][
                                    j, ti, 0, :len(pnames)]
                                bits = torch.tensor(
                                    [1.0 if p in calls[0]["args"] else 0.0
                                     for p in pnames], device=device,
                                    dtype=p_logits.dtype)
                                lp = lp - F.binary_cross_entropy_with_logits(
                                    p_logits, bits, reduction="sum")
                                p = torch.sigmoid(p_logits)
                                ent = ent - (
                                    p * torch.log(p.clamp_min(1e-6))
                                    + (1 - p) * torch.log(
                                        (1 - p).clamp_min(1e-6))).sum()
                new_logps.append(lp)
                new_ents.append(ent)
            total, success, extra, baseline, _ = train(
                head, head_out, actions, torch.stack(new_logps),
                torch.stack(new_ents), [rows[i] for i in idxs],
                optimizer, baseline, args)
            n = start + len(idxs)
            if start % (args.batch * 40) == 0:
                print("epoch %d %d/%d reward %.3f success %.3f extra %.3f"
                      % (epoch, n, len(order), total, success, extra),
                      flush=True)
        print("epoch %d done %.1fs reward %.3f success %.3f extra %.3f"
              % (epoch, time.time() - t0, total, success, extra), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": head.cfg.__dict__,
                "state_dict": head.state_dict()}, out)
    print("saved", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
