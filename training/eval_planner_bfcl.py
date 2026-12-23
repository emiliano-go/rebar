"""Score a trained function planner on BFCL first-N (evaluation only).

BFCL is never a training source; this script reads the eval files, runs the
planner, and grades against the accepted-answer files.

    .venv-cuda/bin/python training/eval_planner_bfcl.py \
        --ckpt /data/agent-work/tmp/function_planner.pt \
        --splits simple multiple live_multiple --limit 50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.function_planner import (  # noqa: E402
    FunctionPlannerConfig,
    FunctionPlannerHead,
    decode_planner_calls,
)
from training.function_planner_data import (  # noqa: E402
    FunctionPlannerDataset,
    build_example,
    collate_examples,
)
from training.function_planner_eval import (  # noqa: E402
    aggregate,
    grade_bfcl,
    load_bfcl_split,
)
from training.train_function_planner import (  # noqa: E402
    batch_to_device,
    encode_hidden,
    head_forward,
    load_encoder,
)


def load_head(path: str, device: torch.device) -> FunctionPlannerHead:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = FunctionPlannerConfig(**(ck.get("config") or {}))
    head = FunctionPlannerHead(cfg).to(device)
    missing, _unexpected = head.load_state_dict(ck["state_dict"], strict=False)
    if missing:
        print("partial checkpoint: %d missing keys" % len(missing), flush=True)
    head.has_value_completion = not any(
        k.startswith(("enum_head", "bool_head")) for k in missing)
    head.eval()
    return head


@torch.no_grad()
def run_split(head, encoder, tokenizer, rows, device, batch_size, use_amp,
              call_threshold, presence_threshold, enum_threshold=0.5,
              bool_threshold=0.5):
    examples = []
    for row in rows:
        ex = build_example(
            {"query": row["query"], "functions": row["functions"], "calls": []},
            tokenizer, max_length=512, max_tools=head.cfg.max_tools,
            max_params=head.cfg.max_params, max_calls=head.cfg.max_calls)
        if ex is not None:
            examples.append((ex, row))
    loader = DataLoader(
        [e for e, _r in examples], batch_size=batch_size, shuffle=False,
        collate_fn=collate_examples)
    graded = []
    offset = 0
    for batch in loader:
        moved = batch_to_device(batch, device)
        hidden = encode_hidden(encoder, moved, device, use_amp)
        out = head_forward(head, hidden, moved)
        preds = decode_planner_calls(
            out, batch["meta"], call_threshold=call_threshold,
            presence_threshold=presence_threshold,
            enum_threshold=enum_threshold if getattr(
                head, "has_value_completion", True) else 2.0,
            bool_threshold=bool_threshold if getattr(
                head, "has_value_completion", True) else 2.0)
        for pred in preds:
            row = examples[offset][1]
            offset += 1
            g = grade_bfcl(pred, row["gold"])
            g["id"] = row["id"]
            g["pred"] = pred
            graded.append(g)
    return graded


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bfcl-dir", default="/data/bfcl_v3")
    ap.add_argument("--v4-dir",
                    default="/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")
    ap.add_argument("--splits", nargs="+", default=["simple"])
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--call-threshold", type=float, default=0.5)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--enum-threshold", type=float, default=0.5)
    ap.add_argument("--bool-threshold", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    device = torch.device(args.device)
    use_amp = device.type == "cuda"
    tokenizer, encoder = load_encoder(
        device, torch.bfloat16 if device.type == "cuda" else torch.float32)
    head = load_head(args.ckpt, device)
    report = {}
    for split in args.splits:
        bfcl_dir = args.bfcl_dir if split == "simple" else args.v4_dir
        rows = load_bfcl_split(bfcl_dir, split, limit=args.limit)
        if not rows:
            print("skip %s: no rows" % split, flush=True)
            continue
        graded = run_split(
            head, encoder, tokenizer, rows, device, args.batch, use_amp,
            args.call_threshold, args.presence_threshold,
            args.enum_threshold, args.bool_threshold)
        agg = aggregate(graded)
        report[split] = {"metrics": agg,
                         "wrong": [g["id"] for g in graded if not g["call_ok"]][:20]}
        print("%-14s %s" % (split, json.dumps(agg, sort_keys=True)), flush=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
        print("saved", args.out, flush=True)


if __name__ == "__main__":
    main()
