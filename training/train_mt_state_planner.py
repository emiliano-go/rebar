"""GPU trainer for the state-conditioned MT planner head.

Trains the factorised selection/multiplicity/argument head plus the new
five-way response-mode head on audited open-only state rows.  BFCL eval
function identities are excluded; no BFCL episode or gold call is loaded.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model.function_planner import (
    FunctionPlannerConfig, FunctionPlannerHead, decode_planner_calls, canonical_calls,
    planner_loss)
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.function_planner_data import (
    FunctionPlannerDataset, build_example, collate_examples)
from training.train_function_planner import (
    batch_to_device, encode_hidden, head_forward, load_encoder)


def _rows(paths: list[str], exclude: set[str]) -> tuple[list[dict], dict]:
    rows = []
    stats = {"read": 0, "dropped_eval": 0, "dropped_bad": 0, "kept": 0}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                stats["read"] += 1
                try:
                    row = json.loads(line)
                except Exception:
                    stats["dropped_bad"] += 1
                    continue
                names = [str(f.get("name")) for f in row.get("functions") or []
                         if isinstance(f, dict) and f.get("name")]
                if exclude and (set(names) & exclude
                                or {sanitize_tool_name(n) for n in names} & exclude):
                    stats["dropped_eval"] += 1
                    continue
                rows.append(row)
                stats["kept"] += 1
    return rows, stats


def _examples(rows, tokenizer, args):
    out = []
    for row in rows:
        ex = build_example(
            row, tokenizer, max_length=args.max_len,
            max_tools=args.max_tools, max_params=args.max_params,
            max_calls=args.max_calls, max_spans=args.max_spans)
        if ex is not None:
            out.append(ex)
    return out


@torch.no_grad()
def evaluate(head, encoder, examples, args, device):
    head.eval()
    loader = DataLoader(FunctionPlannerDataset(examples),
                        batch_size=max(1, args.batch), shuffle=False,
                        collate_fn=collate_examples)
    mode_ok = mode_total = 0
    call_ok = call_total = 0
    exact = total = 0
    for batch in loader:
        moved = batch_to_device(batch, device)
        hidden = encode_hidden(encoder, moved, device, args.use_amp)
        out = head_forward(head, hidden, moved)
        pred_mode = out["mode_logits"].argmax(-1)
        gold_mode = batch["mode_target"].to(device)
        valid = gold_mode >= 0
        mode_ok += int((pred_mode[valid] == gold_mode[valid]).sum())
        mode_total += int(valid.sum())
        preds = decode_planner_calls(
            out, batch["meta"], call_threshold=args.call_threshold,
            presence_threshold=args.presence_threshold)
        for pred, gold, meta in zip(preds, batch["gold_calls"],
                                    batch["meta"]):
            total += 1
            pred_c = canonical_calls(pred)
            gold_c = canonical_calls(gold)
            if pred_c == gold_c:
                exact += 1
            if bool(pred_c) == bool(gold_c):
                call_ok += 1
            call_total += 1
    return {
        "mode_acc": mode_ok / max(1, mode_total),
        "call_presence_acc": call_ok / max(1, call_total),
        "exact_call": exact / max(1, total),
        "n": total,
    }


def train_head(examples, val_examples, encoder, args, device, init=""):
    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size), max_tools=args.max_tools,
        max_params=args.max_params, max_calls=args.max_calls,
        max_spans=args.max_spans)
    head = FunctionPlannerHead(cfg).to(device)
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        head.load_state_dict(ck.get("state_dict", ck), strict=False)
    loader = DataLoader(FunctionPlannerDataset(examples),
                        batch_size=args.batch, shuffle=True,
                        collate_fn=collate_examples)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    total = max(1, args.epochs * len(loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total, pct_start=0.05)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        sums = {"loss": 0.0, "mode": 0.0, "tool": 0.0, "active": 0.0}
        for batch in loader:
            moved = batch_to_device(batch, device)
            hidden = encode_hidden(encoder, moved, device, args.use_amp)
            out = head_forward(head, hidden, moved)
            losses = planner_loss(
                out, moved["active"], moved["active_mask"],
                moved["presence"], moved["presence_mask"],
                moved["span_start"], moved["span_end"], moved["query_mask"],
                enum_target=moved["enum_target"],
                bool_target=moved["bool_target"],
                w_tool=args.tool_weight,
                w_list=args.list_weight,
                w_active=args.active_weight)
            mode_t = batch["mode_target"].to(device)
            mode_loss = F.cross_entropy(
                out["mode_logits"], mode_t,
                weight=torch.tensor(
                    [1.0, 1.2, 1.6], device=device,
                    dtype=out["mode_logits"].dtype))
            loss = losses["loss"] + args.mode_weight * mode_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            sums["loss"] += float(loss.detach())
            sums["mode"] += float(mode_loss.detach())
            sums["tool"] += float(losses["tool"].detach())
            sums["active"] += float(losses["active"].detach())
        n = max(1, len(loader))
        metrics = evaluate(head, encoder, val_examples, args, device) \
            if val_examples else {}
        print("epoch %d/%d %.1fs | %s | %s" % (
            epoch, args.epochs, time.time() - t0,
            " ".join("%s %.3f" % (k, v / n) for k, v in sums.items()),
            json.dumps(metrics, sort_keys=True)), flush=True)
    head.eval()
    return head


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="append", required=True)
    ap.add_argument("--valid", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--mode-weight", type=float, default=1.0)
    ap.add_argument("--tool-weight", type=float, default=0.5)
    ap.add_argument("--list-weight", type=float, default=0.5)
    ap.add_argument("--active-weight", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-tools", type=int, default=16)
    ap.add_argument("--max-params", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--call-threshold", type=float, default=0.5)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--none-device", default="cuda")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-data", default="/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable; refusing CPU training")
    device = torch.device(args.device)
    args.use_amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    tokenizer, encoder = load_encoder(device, torch.float32)
    exclude = set()
    try:
        exclude = bfcl_eval_function_names(args.eval_data)
    except Exception as exc:
        print("eval_guard unavailable:", exc, flush=True)
    rows, stats = _rows(list(args.train), exclude)
    print("train rows", stats, flush=True)
    train_ex = _examples(rows, tokenizer, args)
    print("train examples", len(train_ex), flush=True)
    val_ex = []
    if args.valid:
        vrows, vstats = _rows(list(args.valid), exclude)
        print("valid rows", vstats, flush=True)
        val_ex = _examples(vrows, tokenizer, args)
        print("valid examples", len(val_ex), flush=True)
    head = train_head(train_ex, val_ex, encoder, args, device, args.init)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": head.cfg.__dict__,
                "state_dict": head.state_dict()}, out)
    print("saved", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
