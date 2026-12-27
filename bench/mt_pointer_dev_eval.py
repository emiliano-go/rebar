#!/usr/bin/env python3
"""Component evaluation of the pointer head on the fixed BFCL MT dev split.

Teacher-forced state: after each turn the gold calls are executed against a
separate mock Env, and the ledger is built from that state.  No deterministic
planner participates.  Metrics:

* honest E5 top-12 tool-selection exact/F1 and gold-tool recall;
* binding exact-call given tool-correct, and with gold tools as candidates;
* mode accuracy against the call/no-call gold;
* exact-call with honest E5 top-12 candidates.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "tool_system"))

os.environ.setdefault(
    "BFCL_OFFICIAL_DATA",
    "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")

import torch  # noqa: E402

from model.function_planner import (  # noqa: E402
    FunctionPlannerConfig,
    FunctionPlannerHead,
    canonical_calls,
    calls_equal,
    decode_planner_calls,
)
from organ.dialogue_state import DialogueState  # noqa: E402
from organ.mt_schema_world import split_call  # noqa: E402
from training.build_mt_pointer_dataset import (  # noqa: E402
    enrich_row,
    select_candidates,
)
from training.function_planner_data import (  # noqa: E402
    build_example,
    collate_examples,
)
from training.train_function_planner import (  # noqa: E402
    batch_to_device,
    encode_hidden,
    head_forward,
    load_encoder,
)


def _parse_gold(text: str, functions: list[dict]) -> dict:
    """Parse a BFCL call string, mapping positional args by schema order."""
    name, args = split_call(text)
    by_name = {str(fn.get("name")): fn for fn in functions}
    try:
        tree = ast.parse(str(text).strip(), mode="eval").body
        positional = list(getattr(tree, "args", []) or [])
        if positional:
            fn = by_name.get(name)
            props = list(((fn.get("parameters") or {}).get("properties")
                          or {}).keys()) if fn else []
            for i, node in enumerate(positional):
                if i >= len(props):
                    break
                try:
                    value = ast.literal_eval(node)
                except Exception:
                    value = ast.unparse(node)
                args.setdefault(props[i], value)
    except Exception:
        pass
    return {"name": name, "args": dict(args or {})}


def _row(text: str, functions: list[dict], gold: list[dict],
         state: dict) -> dict:
    raw = {
        "query": "User: " + str(text or ""),
        "functions": functions,
        "calls": gold,
        "mode": "call" if gold else "no_call",
        "mode_target": 0 if gold else 2,
        "state": state,
    }
    enriched = enrich_row(raw, max_values=12)
    raw["query"] = enriched["query"]
    raw["ledger_lines"] = enriched["ledger_lines"]
    raw["ledger_spans"] = enriched["ledger_spans"]
    raw["ledger_range"] = enriched["ledger_range"]
    return raw


@torch.no_grad()
def _predict(head, tokenizer, encoder, row, args, device):
    ex = build_example(
        row, tokenizer, max_length=args.max_len, max_tools=args.k,
        max_params=10, max_calls=3, max_spans=4, max_actions=12)
    if ex is None:
        return [], None, None, None
    batch = collate_examples([ex])
    meta = batch["meta"]
    batch = batch_to_device(batch, device)
    hidden = encode_hidden(encoder, batch, device, True)
    out = head_forward(head, hidden, batch)
    calls = canonical_calls(decode_planner_calls(
        out, meta, call_threshold=args.call_threshold,
        presence_threshold=args.presence_threshold,
        head=head)[0])
    mode = int(out["mode_logits"].argmax(-1).item())
    return calls, mode, meta[0], out


def _tool_names(calls):
    return sorted(str(call.get("name")) for call in calls)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint",
                    default="/data/agent-work/tmp/mt_pointer_v1.pt")
    ap.add_argument("--out",
                    default="/data/agent-work/tmp/mt_pointer_dev_eval.json")
    ap.add_argument("--limit", type=int, default=0,
                    help="episode limit; 0 uses the full dev-100")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--debug-turns", type=int, default=3)
    ap.add_argument("--call-threshold", type=float, default=0.5)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from mt_oracle_ablations import (  # noqa: E402
        Env, _multi_turn_functions, dev_rows, load_entries, user_text,
    )
    device = torch.device(args.device)
    tokenizer, encoder = load_encoder(device, torch.float32)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = FunctionPlannerConfig(**ck["config"])
    head = FunctionPlannerHead(cfg).to(device)
    head.load_state_dict(ck["state_dict"])
    head.eval()

    entries, possible = load_entries()
    rows = dev_rows(entries, possible)
    if args.limit:
        rows = rows[:args.limit]
    totals = Counter()
    by_cat = {}
    per_episode = []
    samples = []
    for cat, entry, poss in rows:
        offered, holdout = _multi_turn_functions(entry, os.environ[
            "BFCL_OFFICIAL_DATA"])
        offered = list(offered)
        env = Env(entry, cat, model_name="ptre_dev_%s" % entry["id"])
        state = DialogueState()
        ep = {"id": entry["id"], "category": cat, "turns": 0,
              "tool_exact": 0, "exact_call": 0, "gold_tool_exact": 0,
              "gold_tool_turns": 0, "mode_ok": 0,
              "gold_call_turns": 0, "gold_recall": 0}
        for ti in range(len(entry["question"])):
            if ti in holdout:
                offered.extend(holdout[ti])
                continue
            text = user_text({"question": [entry["question"][ti]]})
            gold_strings = list(poss[ti]) if ti < len(poss) else []
            gold = [_parse_gold(s, offered) for s in gold_strings]
            state.observe_user(text)
            state_dict = state.to_dict()

            # Honest E5 top-k candidate selection.
            raw = {"query": "User: " + text, "functions": offered,
                   "calls": gold}
            candidates, cand_meta = select_candidates(
                raw, offered, gold, "call", args.k, use_e5=True,
                force_gold=False)
            cand_names = {str(fn["name"]) for fn in candidates}
            gold_names = [call["name"] for call in gold]
            recall = bool(gold_names) and all(n in cand_names
                                              for n in gold_names)
            pred, mode, _meta, out = _predict(
                head, tokenizer, encoder,
                _row(text, candidates, gold, state_dict), args, device)
            tool_exact = _tool_names(pred) == _tool_names(gold)
            exact = calls_equal(pred, gold)
            pc = Counter(call["name"] for call in pred)
            gc = Counter(call["name"] for call in gold)
            tp = sum((pc & gc).values())
            ep["turns"] += 1
            ep["tool_exact"] += int(tool_exact)
            ep["exact_call"] += int(exact)
            ep["mode_ok"] += int(mode == (0 if gold else 2))
            ep["gold_call_turns"] += int(bool(gold))
            ep["gold_recall"] += int(recall)
            totals["turns"] += 1
            totals["gold_call_turns"] += int(bool(gold))
            totals["tool_exact"] += int(tool_exact)
            totals["exact_call"] += int(exact)
            totals["pred_calls"] += sum(pc.values())
            totals["gold_calls"] += sum(gc.values())
            totals["tool_tp"] += tp
            totals["empty_pred"] += int(bool(gold) and not pred)
            totals["mode_ok"] += int(mode == (0 if gold else 2))
            totals["gold_recall"] += int(recall)
            if len(samples) < args.debug_turns:
                samples.append({
                    "id": entry["id"], "turn": ti, "text": text[:300],
                    "gold": gold, "pred": pred,
                    "candidate_names": [str(fn["name"]) for fn in candidates],
                    "tool_exact": tool_exact, "exact_call": exact,
                    "mode": mode, "gold_mode": 0 if gold else 2,
                    "count_pred": (int(out["count_logits"].argmax(-1).item())
                                   if out.get("count_logits") is not None
                                   else None),
                    "active_max": (float(out["active_logits"].sigmoid().max())
                                   if out.get("active_logits") is not None
                                   else None),
                })

            # Binding with gold tools as the candidate set.
            gold_tool_set = set(gold_names)
            gold_funcs = [fn for fn in offered
                          if str(fn["name"]) in gold_tool_set]
            if gold and gold_funcs:
                gpred, _gmode, _gmeta, _gout = _predict(
                    head, tokenizer, encoder,
                    _row(text, gold_funcs, gold, state_dict), args, device)
                gexact = calls_equal(gpred, gold)
                ep["gold_tool_turns"] += 1
                ep["gold_tool_exact"] += int(gexact)
                totals["gold_tool_turns"] += 1
                totals["gold_tool_exact"] += int(gexact)
                if (samples and samples[-1]["id"] == entry["id"]
                        and samples[-1]["turn"] == ti):
                    samples[-1]["gold_tool_pred"] = gpred
                    samples[-1]["gold_tool_exact_flag"] = gexact

            # Teacher-forced state update: execute the gold calls.
            try:
                results = env.execute(gold_strings) if gold_strings else []
            except Exception as exc:
                results = ["Error: %s" % type(exc).__name__] * len(gold)
            for call, result in zip(gold, results):
                state.record_call(call["name"], call["args"], result)
        per_episode.append(ep)
        by_cat[cat] = by_cat.get(cat, Counter())
        for key in ("turns", "tool_exact", "exact_call", "gold_tool_turns",
                    "gold_tool_exact", "mode_ok", "gold_call_turns",
                    "gold_recall"):
            by_cat[cat][key] += ep[key]

    def _rates(c):
        return {
            "turns": c.get("turns", 0),
            "gold_call_turns": c.get("gold_call_turns", 0),
            "tool_exact_rate": c.get("tool_exact", 0) / max(
                1, c.get("turns", 0)),
            "exact_call_rate": c.get("exact_call", 0) / max(
                1, c.get("turns", 0)),
            "binding_given_tool_exact_rate": c.get("exact_call", 0) / max(
                1, c.get("tool_exact", 0)),
            "gold_tool_exact_rate": c.get("gold_tool_exact", 0) / max(
                1, c.get("gold_tool_turns", 0)),
            "mode_acc": c.get("mode_ok", 0) / max(1, c.get("turns", 0)),
            "gold_topk_recall": c.get("gold_recall", 0) / max(
                1, c.get("gold_call_turns", 0)),
            "tool_precision": c.get("tool_tp", 0) / max(
                1, c.get("pred_calls", 0)),
            "tool_recall": c.get("tool_tp", 0) / max(
                1, c.get("gold_calls", 0)),
            "tool_f1": (2.0 * c.get("tool_tp", 0)
                        / max(1, c.get("pred_calls", 0)
                              + c.get("gold_calls", 0))),
            "empty_pred_rate": c.get("empty_pred", 0) / max(
                1, c.get("gold_call_turns", 0)),
            "pred_calls": c.get("pred_calls", 0),
            "gold_calls": c.get("gold_calls", 0),
            "tool_tp": c.get("tool_tp", 0),
            "empty_pred": c.get("empty_pred", 0),
        }

    report = {
        "checkpoint": args.checkpoint,
        "episodes": len(rows),
        "device": str(device),
        "summary": _rates(totals),
        "by_category": {cat: _rates(c) for cat, c in by_cat.items()},
        "samples": samples,
        "per_episode": per_episode,
    }
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items()
                      if k != "per_episode"}, indent=1))


if __name__ == "__main__":
    main()
