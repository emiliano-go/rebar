"""Calibrated contextual bandit for MT actionability routing.

Actions: trust the learned planner, deterministic fallback, or ask.
Reward comes from the open mock environment (success minus extra-call cost).
This is an offline simulation over open rows; BFCL is never read.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from model.function_planner import (
    MODE_LABELS, FunctionPlannerConfig, FunctionPlannerHead,
    decode_planner_calls)
from training.function_planner_data import build_example, collate_examples
from training.mt_rl_env import OpenMTEnv, normalize_call, load_open_rows
from training.train_function_planner import (
    batch_to_device, encode_hidden, head_forward, load_encoder)

ACTIONS = ("trust_head", "fallback", "ask")


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / max(1e-12, e.sum())


def _entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1.0)
    return float(-(p * np.log(p)).sum())


def _ece(probs, labels, bins=10):
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    total = max(1, len(probs))
    e = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (probs >= lo) & (probs < hi if i < bins - 1
                                else probs <= hi)
        if mask.any():
            e += abs(probs[mask].mean() - labels[mask].mean()) * mask.sum()
    return float(e / total)


def _calibrate(logits, labels):
    """Temperature scaling on open data; returns (temperature, before, after)."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    def stats(temp):
        z = logits / max(1e-6, temp)
        z = z - z.max(-1, keepdims=True)
        e = np.exp(z)
        p = e / e.sum(-1, keepdims=True)
        nll = float(-np.log(np.clip(
            p[np.arange(len(labels)), labels], 1e-12, 1.0)).mean())
        ece = _ece(p.max(-1), (p.argmax(-1) == labels).astype(float))
        return nll, ece
    _, before = stats(1.0)
    best_t, best = 1.0, stats(1.0)[0]
    for t in np.linspace(0.25, 4.0, 76):
        v = stats(float(t))[0]
        if v < best:
            best_t, best = float(t), v
    _, after = stats(best_t)
    return best_t, before, after, best


def _fallback_call(row):
    """Deterministic lexical fallback over the offered schemas."""
    q = set(re.findall(r"[a-z0-9]+", str(row.get("query") or "").lower()))
    best_name, best_score, best_fn = "", 0.0, None
    for fn in row.get("functions") or []:
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        text = " ".join([str(fn.get("name") or ""),
                         str(fn.get("description") or "")])
        toks = set(re.findall(r"[a-z0-9]+", text.lower()))
        score = len(q & toks) / max(1, len(toks) ** 0.5)
        if score > best_score:
            best_name, best_score, best_fn = str(fn["name"]), score, fn
    if best_fn is None or best_score < 1.5:
        return []
    params = best_fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = params.get("required") or []
    args = {}
    for p in required:
        # Prefer a quoted token in the query; otherwise leave it empty so
        # the mock environment penalizes the incomplete call.
        m = re.search(r"['\"]([^'\"]+)['\"]", str(row.get("query") or ""))
        if m:
            args[p] = m.group(1)
        elif props.get(p, {}).get("type") in ("integer", "number"):
            n = re.search(r"\b(\d+(?:\.\d+)?)\b", str(row.get("query") or ""))
            if n:
                args[p] = (int(float(n.group(1)))
                           if props.get(p, {}).get("type") == "integer"
                           else float(n.group(1)))
    return [{"name": best_name, "args": args}]


@torch.no_grad()
def _predictions(rows, args, tokenizer, encoder, head):
    examples = []
    kept = []
    for row in rows:
        ex = build_example(row, tokenizer, max_length=args.max_len,
                           max_tools=args.max_tools,
                           max_params=args.max_params,
                           max_calls=args.max_calls,
                           max_spans=args.max_spans)
        if ex is not None:
            examples.append(ex)
            kept.append(row)
    out_rows = []
    for start in range(0, len(examples), args.batch):
        chunk = examples[start:start + args.batch]
        batch = collate_examples(chunk)
        moved = batch_to_device(batch, args.device)
        hidden = encode_hidden(encoder, moved, args.device, True)
        head_out = head_forward(head, hidden, moved)
        decoded = decode_planner_calls(
            head_out, batch["meta"], call_threshold=0.5,
            presence_threshold=0.5, head=head)
        mode_logits = head_out["mode_logits"].detach().float().cpu().numpy()
        tool_probs = torch.softmax(
            head_out["tool_logits"].detach().float(), -1).cpu().numpy()
        for j, row in enumerate(kept[start:start + args.batch]):
            mode_probs = _softmax(mode_logits[j])
            tp = tool_probs[j]
            out_rows.append({
                "row": row, "calls": [
                    c for c in (normalize_call(x) for x in decoded[j]) if c],
                "mode": MODE_LABELS[int(mode_probs.argmax())],
                "mode_logits": mode_logits[j].tolist(),
                "mode_probs": mode_probs.tolist(),
                "tool_max": float(tp.max()),
                "tool_entropy": _entropy(tp),
            })
    return out_rows


def _features(item, temperature, trust_reward, fallback_reward, res):
    row = item["row"]
    mode_logits = np.asarray(item["mode_logits"]) / temperature
    p = _softmax(mode_logits)
    q = str(row.get("query") or "")
    return np.asarray([
        1.0,
        float(p.max()),
        _entropy(p),
        float(item["tool_max"]),
        float(item["tool_entropy"]),
        min(1.0, len(q) / 400.0),
        min(1.0, len(row.get("functions") or []) / 16.0),
        1.0 if "previous tool result" in q.lower() else 0.0,
        min(1.0, max(0.0, trust_reward) / 2.25),
        min(1.0, max(0.0, fallback_reward) / 2.25),
    ], dtype=np.float64), p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", action="append", required=True)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-tools", type=int, default=16)
    ap.add_argument("--max-params", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--epsilon", type=float, default=0.1)
    ap.add_argument("--ask-cap", type=float, default=0.20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init", default="models/mt_state_planner/mt_state_planner.pt")
    ap.add_argument("--out", default="/data/agent-work/tmp/mt_router_bandit.json")
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable; refusing CPU training")
    device = torch.device(args.device)
    args.device = device
    tokenizer, encoder = load_encoder(device, torch.float32)
    rows = load_open_rows(list(args.rows), limit=args.limit,
                          eval_data=args.eval_data)
    print("bandit open rows", len(rows), flush=True)
    # Use the first half for calibration, the rest for bandit simulation.
    half = max(1, len(rows) // 2)
    calib_rows, play_rows = rows[:half], rows[half:]
    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size), max_tools=args.max_tools,
        max_params=args.max_params, max_calls=args.max_calls,
        max_spans=args.max_spans)
    head = FunctionPlannerHead(cfg).to(device)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    head.load_state_dict(ck.get("state_dict", ck), strict=False)
    head.eval()
    cal_items = _predictions(calib_rows, args, tokenizer, encoder, head)
    play_items = _predictions(play_rows, args, tokenizer, encoder, head)
    labels = [MODE_LABELS.index(str(item["row"].get("mode") or "call"))
              if str(item["row"].get("mode") or "call") in MODE_LABELS else 0
              for item in cal_items]
    temp, before_ece, after_ece, after_nll = _calibrate(
        [item["mode_logits"] for item in cal_items], labels)
    print("calibration temperature %.3f ece_before %.3f ece_after %.3f "
          "nll_after %.3f" % (temp, before_ece, after_ece, after_nll),
          flush=True)
    d = 10
    A = [np.eye(d) for _ in ACTIONS]
    b = [np.zeros(d) for _ in ACTIONS]
    counts = {a: 0 for a in ACTIONS}
    chosen_rewards = []
    records = []
    for idx, item in enumerate(play_items):
        row = item["row"]
        env = OpenMTEnv(row, expected_mode=str(row.get("mode") or "call"))
        trust_reward, trust_info = env.reward(
            item["calls"], item["mode"])
        fb_calls = _fallback_call(row)
        fallback_reward, fb_info = env.reward(
            fb_calls, "call" if fb_calls else "direct")
        ask_reward, ask_info = env.reward([], "clarify")
        rewards = {
            "trust_head": float(trust_reward),
            "fallback": float(fallback_reward),
            "ask": float(ask_reward),
        }
        x, _p = _features(item, temp, trust_reward, fallback_reward, {})
        scores = []
        for ai, action in enumerate(ACTIONS):
            Ainv = np.linalg.inv(A[ai])
            theta = Ainv @ b[ai]
            ucb = float(theta @ x + args.alpha * math.sqrt(
                max(0.0, float(x @ Ainv @ x))))
            if action == "ask" and idx > 20 and \
                    counts["ask"] / max(1, idx) >= args.ask_cap:
                ucb -= 10.0
            scores.append(ucb)
        if np.random.random() < args.epsilon:
            action_i = int(np.random.randint(len(ACTIONS)))
        else:
            action_i = int(np.argmax(scores))
        action = ACTIONS[action_i]
        r = rewards[action]
        counts[action] += 1
        chosen_rewards.append(r)
        A[action_i] += np.outer(x, x)
        b[action_i] += r * x
        records.append({"id": row.get("id"), "action": action,
                        "reward": r, "rewards": rewards,
                        "trust": trust_info, "fallback": fb_info})
    print("actions", counts, "mean_reward %.3f"
          % (sum(chosen_rewards) / max(1, len(chosen_rewards))),
          flush=True)
    # Greedy offline action values under the learned policy.
    greedy = {a: 0 for a in ACTIONS}
    greedy_rewards = []
    for gi, item in enumerate(play_items):
        row = item["row"]
        env = OpenMTEnv(row, expected_mode=str(row.get("mode") or "call"))
        tr = env.reward(item["calls"], item["mode"])[0]
        fb = _fallback_call(row)
        fr = env.reward(fb, "call" if fb else "direct")[0]
        ar = env.reward([], "clarify")[0]
        x, _p = _features(item, temp, tr, fr, {})
        vals = []
        for ai, action in enumerate(ACTIONS):
            theta = np.linalg.inv(A[ai]) @ b[ai]
            vals.append(float(theta @ x))
        if gi > 20 and greedy["ask"] / max(1, gi) >= args.ask_cap:
            vals[2] -= 10.0
        ai = int(np.argmax(vals))
        greedy[ACTIONS[ai]] += 1
        greedy_rewards.append({"trust_head": tr, "fallback": fr,
                               "ask": ar}[ACTIONS[ai]])
    print("greedy_actions", greedy,
          "mean %.3f" % (sum(greedy_rewards) / max(1, len(greedy_rewards))))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "temperature": temp, "ece_before": before_ece,
        "ece_after": after_ece, "nll_after": after_nll, "actions": counts,
        "mean_reward": sum(chosen_rewards) / max(1, len(chosen_rewards)),
        "greedy_actions": greedy,
        "greedy_mean_reward": sum(greedy_rewards) / max(1, len(greedy_rewards)),
        "records": records[:100],
    }, indent=2))
    print("saved", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
