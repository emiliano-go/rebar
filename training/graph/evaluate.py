"""Evaluate a planner checkpoint: exact call set, argument exact match, per loop depth.

For each synthetic step the model decodes under the planner grammar at a fixed loop depth
k. The output is parsed and checked with decode_target. Reported metrics:

- valid: the output parses as a PlanDelta for the offered tools (typed failures counted
  with their reason, never dropped).
- call_set_exact: the multiset of (operation, arguments) equals the gold multiset.
- op_set_exact: the multiset of operations equals the gold multiset.
- arg_exact: fraction of gold calls whose (operation, arguments) appears in the output.
- outcome_exact: the outcome field matches.

Results are reported per loop depth, per split, per family and per failure kind.
Latency is wall time per decode on this machine (CPU by default), with p50 and p95 and the
process max RSS. Use the split `heldout_schema` for unseen schemas and `heldout_family`
for an unseen family.
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import torch

from model.looped.grammar import BOS, Grammar, compile_calls, constrained_greedy
from model.looped.trunk import extend
from organ.graph.errors import GraphError
from training.graph import synth
from training.graph.data_format import Example, decode_target
from training.graph.train import build_model, select_device

_GRAMMARS: dict[str, Grammar] = {}


def grammar_for(tools: Sequence[dict[str, Any]], allow_refs: bool = True) -> Grammar:
    key = json.dumps([{"name": t["name"], "parameters": t["parameters"]} for t in tools],
                     ensure_ascii=True) + str(allow_refs)
    if key not in _GRAMMARS:
        _GRAMMARS[key] = compile_calls(tools, allow_refs)
    return _GRAMMARS[key]


def calls_of(target: bytes) -> tuple[list[tuple[str, str]], str]:
    """Gold (operation, canonical arguments) pairs and the outcome, from target bytes."""
    body = json.loads(target.decode("utf-8"))
    calls = [(c["operation"], json.dumps(c["arguments"], sort_keys=True)) for c in body["calls"]]
    return calls, body["outcome"]


def score(pred: bytes | None, gold: bytes) -> dict[str, Any]:
    gold_calls, gold_outcome = calls_of(gold)
    if pred is None:
        return {"valid": False, "call_set_exact": False, "op_set_exact": False,
                "arg_exact": 0.0, "outcome_exact": False}
    pred_calls, pred_outcome = calls_of(pred)
    arg_hits = sum(1 for call in gold_calls if call in pred_calls)
    return {
        "valid": True,
        "call_set_exact": sorted(pred_calls) == sorted(gold_calls),
        "op_set_exact": sorted(o for o, _ in pred_calls) == sorted(o for o, _ in gold_calls),
        "arg_exact": arg_hits / len(gold_calls) if gold_calls else float(not pred_calls),
        "outcome_exact": pred_outcome == gold_outcome,
    }


def decode(model: torch.nn.Module, ex: Example, tools: Sequence[dict[str, Any]],
           loops: int, device: torch.device, max_bytes: int) -> tuple[bytes | None, str]:
    """Constrained greedy decode. Returns (bytes or None, failure reason or '')."""
    prefix = [BOS, *ex.prompt]
    # Incremental: each call feeds only the bytes added since the last call (KV cache).
    state: dict = {"cache": None, "fed": 0}

    def next_logits(ids: list[int]) -> torch.Tensor:
        new = ids[state["fed"]:]
        tokens = torch.tensor([new], dtype=torch.long, device=device)
        logits, state["cache"] = extend(model, tokens, state["cache"], loops)
        state["fed"] = len(ids)
        return logits[0, -1]

    try:
        raw = bytes(ex.prompt).decode("utf-8", "replace")
        ran = '"observations":[]' not in raw
        decoded = constrained_greedy(next_logits, grammar_for(tools, ran), max_bytes=max_bytes,
                                     prefix=prefix)
    except GraphError as exc:
        return None, exc.reason
    try:
        decode_target(decoded.data, tools, ex.trace_id, ex.step)
    except GraphError as exc:
        return None, exc.reason
    return decoded.data, ""


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"n": 0}
    return {
        "n": len(rows),
        "valid": sum(r["valid"] for r in rows) / len(rows),
        "call_set_exact": sum(r["call_set_exact"] for r in rows) / len(rows),
        "op_set_exact": sum(r["op_set_exact"] for r in rows) / len(rows),
        "arg_exact": sum(r["arg_exact"] for r in rows) / len(rows),
        "outcome_exact": sum(r["outcome_exact"] for r in rows) / len(rows),
    }


def evaluate(checkpoint: str, split: str, traces: int, seed: int, loops_list: Sequence[int],
             device_name: str = "cpu", max_bytes: int = 1024,
             data_dir: str | None = None) -> dict[str, Any]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    device = select_device(device_name)
    model = build_model(cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    if data_dir:
        from training.graph import dataset
        items = dataset.load(data_dir, split)
        generated, stats = [], synth.GenStats()
    else:
        generated, stats = synth.generate(split, traces, seed)
        items = [(ex, tr.tools, tr.failure) for tr in generated for ex in tr.examples]
    rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    by_failure: dict[tuple[int, str], list[dict[str, Any]]] = defaultdict(list)
    reasons: Counter = Counter()
    latencies: dict[int, list[float]] = defaultdict(list)
    for loops in loops_list:
        for ex, tools, failure in items:
            started = time.perf_counter()
            with torch.inference_mode():
                pred, reason = decode(model, ex, tools, loops, device, max_bytes)
            latencies[loops].append(time.perf_counter() - started)
            if pred is None:
                reasons[f"k{loops}:{reason}"] += 1
            result = score(pred, ex.target)
            rows[loops].append(result)
            by_family[(loops, ex.family)].append(result)
            by_failure[(loops, failure)].append(result)
    per_k = {}
    for loops in loops_list:
        lat = sorted(latencies[loops])
        per_k[str(loops)] = {
            **_summary(rows[loops]),
            "per_family": {fam: _summary(by_family[(loops, fam)])
                           for fam in sorted({f for (k, f) in by_family if k == loops})},
            "per_failure": {f: _summary(by_failure[(loops, f)])
                            for f in sorted({f for (k, f) in by_failure if k == loops})},
            "latency_ms_p50": 1000 * statistics.median(lat) if lat else None,
            "latency_ms_p95": 1000 * lat[int(0.95 * (len(lat) - 1))] if lat else None,
        }
    return {
        "checkpoint": checkpoint, "split": split, "data_dir": data_dir,
        "traces": len(generated) if not data_dir else None,
        "examples": len(items), "generation_rejected": stats.rejected,
        "seed": seed, "device": str(device), "config_hash": state.get("config_hash"),
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "decode_failures": dict(reasons), "per_k": per_k,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a planner checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="heldout_schema", choices=synth.SPLITS)
    parser.add_argument("--traces", type=int, default=40)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--loops", default="1,2,3,4")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--data-dir", default=None, help="frozen dataset dir (dataset.build)")
    args = parser.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(min(16, torch.get_num_threads()))
    loops_list = [int(x) for x in args.loops.split(",")]
    report = evaluate(args.checkpoint, args.split, args.traces, args.seed, loops_list,
                      args.device, data_dir=args.data_dir)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
