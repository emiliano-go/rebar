"""GPU REINFORCE on the multi-turn open dialogue environment.

The supervised controller is trained on open rows.  This stage rolls out the
same structured planner head over scripted multi-turn episodes, executes the
sampled actions in the deterministic mock API, and uses the terminal
checker-style reward (final-state match, exact tool multiset, legal args,
extra-call penalty).  Only discrete mode/tool/count/presence choices receive
gradient; argument spans are decoded by the pointer/action heads.

No BFCL episodes, gold calls, or BFCL function names are loaded here.
"""
from __future__ import annotations

import argparse
import json
import random
import time
import types
from pathlib import Path

import torch
import torch.nn.functional as F

from model.function_planner import (
    MODE_LABELS, FunctionPlannerConfig, FunctionPlannerHead)
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.function_planner_data import build_example, collate_examples
from training.mt_dialogue_rl_env import (
    MultiTurnOpenEnv, episode_from_turn_rows, synthesize_episodes)
from organ.mt_plan import compose_query
from training.train_function_planner import (
    batch_to_device, encode_hidden, head_forward, load_encoder)
from training.train_mt_rl import _sample_batch


def _normalize_tools(row):
    from training.function_planner_data import _functions_from_row
    return _functions_from_row(row)


def load_function_library(paths, eval_data="", limit=0):
    """Collect audited open functions and no-call rows from open JSONL."""
    exclude = set()
    try:
        exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    except Exception:
        exclude = set()
    exclude |= {sanitize_tool_name(n) for n in exclude}
    library = {}
    direct_rows = []
    read = 0
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                read += 1
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if str(row.get("source") or "") not in (
                        "apigen-mt", "open-single", "synthetic-open"):
                    continue
                funcs = _normalize_tools(row)
                for fn in funcs:
                    name = str(fn.get("name") or "")
                    if not name or name in exclude:
                        continue
                    library.setdefault(name, fn)
                calls = row.get("calls") or []
                if not calls and str(row.get("mode") or "") in (
                        "direct", "clarify", "no_call"):
                    direct_rows.append(row)
                if limit and read >= limit:
                    break
        if limit and read >= limit:
            break
    return list(library.values()), direct_rows


def build_episodes(functions, direct_rows, count=60, depth=2,
                   direct_count=20, seed=23):
    episodes = synthesize_episodes(
        functions, count=max(0, int(count)), depth=depth, seed=seed)
    if direct_rows and direct_count:
        rng = random.Random(seed + 31)
        pool = list(direct_rows)
        rng.shuffle(pool)
        for row in pool[:max(0, int(direct_count))]:
            episodes.append(episode_from_turn_rows([row]))
    return episodes


def _load_head(init, cfg, device):
    head = FunctionPlannerHead(cfg).to(device)
    if not init:
        return head
    data = torch.load(init, map_location="cpu", weights_only=False)
    sd = dict(data.get("state_dict", data))
    if any(k.startswith("planner.") for k in sd):
        sd = {k[len("planner."):]: v for k, v in sd.items()
              if k.startswith("planner.")}
    head.load_state_dict(sd, strict=False)
    return head


def _action_log_prob(head_out, meta, mode_name, calls, args, device):
    """Recompute logp/entropy for a sampled action with gradients attached."""
    mode_i = MODE_LABELS.index(mode_name)
    mode_dist = torch.distributions.Categorical(
        logits=head_out["mode_logits"][0])
    logp = mode_dist.log_prob(torch.tensor(mode_i, device=device))
    ent = mode_dist.entropy()
    if mode_name == "call" and calls:
        tool_names = [str(fn.get("name"))
                      for fn in (meta.get("tools") or [])]
        name = calls[0]["name"]
        if name in tool_names:
            ti = tool_names.index(name)
            tool_dist = torch.distributions.Categorical(
                logits=head_out["tool_logits"][0])
            logp = logp + tool_dist.log_prob(
                torch.tensor(ti, device=device))
            ent = ent + tool_dist.entropy()
            count = sum(1 for c in calls if c["name"] == name)
            act_dist = torch.distributions.Categorical(
                logits=head_out["active_logits"][0, ti])
            slot = min(max(0, count - 1), args.max_calls - 1)
            logp = logp + act_dist.log_prob(
                torch.tensor(slot, device=device))
            ent = ent + act_dist.entropy()
            if getattr(args, "stage", "full") == "full":
                pnames = list((meta.get("param_names") or [[]])[ti]
                              )[:args.max_params]
                if pnames:
                    p_logits = head_out["presence_logits"][
                        0, ti, 0, :len(pnames)]
                    bits = torch.tensor(
                        [1.0 if p in calls[0]["args"] else 0.0
                         for p in pnames], device=device,
                        dtype=p_logits.dtype)
                    logp = logp - F.binary_cross_entropy_with_logits(
                        p_logits, bits, reduction="sum")
                    p = torch.sigmoid(p_logits)
                    ent = ent - (
                        p * torch.log(p.clamp_min(1e-6))
                        + (1 - p) * torch.log((1 - p).clamp_min(1e-6))).sum()
    return logp, ent


def rollout(head, tokenizer, encoder, env, args, device, rng):
    user = env.reset()
    records = []
    total_reward = 0.0
    info = {}
    done = False
    while not done:
        turn = env.user.current()
        if turn is None:
            break
        functions = list(turn.get("functions") or [])
        if functions:
            rng.shuffle(functions)
        previous = [r.value for r in env.api.history[-2:]]
        query = compose_query(user, previous=previous, pending=[],
                              state_lines=[])
        row = {"query": query, "functions": functions,
               "calls": list(turn.get("calls") or []),
               "mode": str(turn.get("mode") or "call")}
        example = build_example(
            row, tokenizer, max_length=args.max_len,
            max_tools=args.max_tools, max_params=args.max_params,
            max_calls=args.max_calls, max_spans=args.max_spans)
        if example is None:
            break
        batch = collate_examples([example])
        moved = batch_to_device(batch, device)
        with torch.no_grad():
            hidden = encode_hidden(encoder, moved, device, True)
        head.train()
        head_out = head_forward(head, hidden, moved)
        actions, _, _ = _sample_batch(
            head, head_out, hidden, moved, batch, batch["meta"], [row],
            args, device)
        mode_name, calls = actions[0]
        logp, ent = _action_log_prob(
            head_out, batch["meta"][0], mode_name, calls, args, device)
        user, reward, done, info = env.step(mode_name, calls)
        total_reward = float(reward)
        records.append((logp, ent))
    return records, total_reward, info


def train_step(head, optimizer, records, reward, baseline, entropy_coef):
    if not records:
        return baseline
    advantage = float(reward) - baseline
    logp = torch.stack([r[0] for r in records]).sum()
    ent = torch.stack([r[1] for r in records]).sum()
    loss = -(logp * advantage) - entropy_coef * ent
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
    optimizer.step()
    return 0.95 * baseline + 0.05 * float(reward)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--functions-from", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    ap.add_argument("--limit-rows", type=int, default=20000)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--direct-episodes", type=int, default=20)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--max-episodes", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-tools", type=int, default=16)
    ap.add_argument("--max-params", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--max-span-tokens", type=int, default=64)
    ap.add_argument("--stage", choices=["count", "tool", "full"],
                    default="full")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tokenizer, encoder = load_encoder(device, torch.float32)
    functions, direct_rows = load_function_library(
        list(args.functions_from), args.eval_data, limit=args.limit_rows)
    print("rl dialogue functions", len(functions),
          "direct rows", len(direct_rows), flush=True)
    episodes = build_episodes(
        functions, direct_rows, count=args.episodes, depth=args.depth,
        direct_count=args.direct_episodes, seed=args.seed)
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]
    print("rl dialogue episodes", len(episodes), flush=True)
    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size), max_tools=args.max_tools,
        max_params=args.max_params, max_calls=args.max_calls,
        max_spans=args.max_spans)
    head = _load_head(args.init, cfg, device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    baseline = 0.0
    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(episodes)))
        rng.shuffle(order)
        t0 = time.time()
        reward_sum = success = steps = 0
        for n, index in enumerate(order, 1):
            turns = episodes[index]
            env = MultiTurnOpenEnv(turns)
            records, reward, info = rollout(
                head, tokenizer, encoder, env, args, device, rng)
            baseline = train_step(
                head, optimizer, records, reward, baseline, args.entropy)
            reward_sum += float(reward)
            success += int(bool(info.get("success")))
            steps += len(records)
            if n % 10 == 0 or n == len(order):
                print("epoch %d %d/%d reward %.3f success %.3f steps %d"
                      % (epoch, n, len(order),
                         reward_sum / max(1, n),
                         success / max(1, n), steps), flush=True)
        print("epoch %d done %.1fs reward %.3f success %.3f"
              % (epoch, time.time() - t0,
                 reward_sum / max(1, len(order)),
                 success / max(1, len(order))), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": head.cfg.__dict__,
                "state_dict": head.state_dict()}, out)
    print("saved", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
