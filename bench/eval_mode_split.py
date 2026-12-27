"""Evaluate a controller/planner mode head on normal vs missing-function rows."""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import torch

from model.function_planner import FunctionPlannerConfig
from model.mt_controller_head import MTControllerHead
from training.train_mt_controller import _examples, _rows, evaluate
from training.train_function_planner import load_encoder


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--normal", required=True)
    ap.add_argument("--missing", required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--max-tools", type=int, default=16)
    ap.add_argument("--max-params", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-data", default=(
        "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"))
    a = ap.parse_args()
    device = torch.device(a.device)
    tokenizer, encoder = load_encoder(device, torch.float32)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    cfg_dict = dict(ck.get("config") or {})
    cfg = FunctionPlannerConfig(
        enc_dim=int(getattr(encoder.config, "hidden_size")),
        max_tools=int(cfg_dict.get("max_tools", a.max_tools)),
        max_params=int(cfg_dict.get("max_params", a.max_params)),
        max_calls=int(cfg_dict.get("max_calls", a.max_calls)),
        max_spans=int(cfg_dict.get("max_spans", a.max_spans)),
        hidden=int(cfg_dict.get("hidden", 384)),
        dropout=float(cfg_dict.get("dropout", 0.1)))
    head = MTControllerHead(cfg).to(device)
    sd = ck.get("state_dict", ck)
    if any(str(k).startswith("planner.") for k in sd):
        head.load_state_dict(sd, strict=False)
    else:
        head.planner.load_state_dict(sd, strict=False)
    if ck.get("encoder_state"):
        encoder.load_state_dict(ck["encoder_state"], strict=False)
    args = SimpleNamespace(
        batch=a.batch, use_amp=False, max_len=a.max_len,
        max_tools=a.max_tools, max_params=a.max_params,
        max_calls=a.max_calls, max_spans=a.max_spans,
        call_threshold=0.5, presence_threshold=0.5,
        eval_data=a.eval_data)
    report = {}
    for name, path in (("normal", a.normal), ("missing", a.missing)):
        rows, stats = _rows([path], set())
        examples, _ = _examples(rows, tokenizer, args)
        metrics = evaluate(head, encoder, examples, args, device)
        report[name] = {"stats": stats, "examples": len(examples),
                        "metrics": metrics}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
