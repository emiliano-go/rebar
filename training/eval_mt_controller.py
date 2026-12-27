"""Evaluate the trained MT controller checkpoint on an open split."""
from __future__ import annotations

import argparse
import json

import torch

from model.function_planner import FunctionPlannerConfig
from model.mt_controller_head import MTControllerHead
from training.train_function_planner import load_encoder
from training.train_mt_controller import _examples, _rows, evaluate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--checkpoint",
                    default="models/mt_controller/mt_controller.pt")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-data", default=(
        "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable")
    args.use_amp = device.type == "cuda"
    args.max_len = 384
    args.max_tools = 16
    args.max_params = 12
    args.max_calls = 3
    args.max_spans = 4
    args.call_threshold = 0.5
    args.presence_threshold = 0.5
    tokenizer, encoder = load_encoder(device, torch.float32)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = FunctionPlannerConfig(**ck.get("config", {}))
    head = MTControllerHead(cfg).to(device)
    head.load_state_dict(ck["state_dict"], strict=False)
    rows, stats = _rows([args.rows], set())
    rows = rows[:args.limit]
    examples, _ = _examples(rows, tokenizer, args)
    report = evaluate(head, encoder, examples, args, device)
    report["source"] = args.rows
    report["stats"] = stats
    report["examples"] = len(examples)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out:
        from pathlib import Path
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
