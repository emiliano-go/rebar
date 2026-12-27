"""Train the state-conditioned pointer head on enriched open pointer rows.

Unlike train_mt_planner.py (which builds shortlists with the legacy selector
and drops zero-call rows), this trainer consumes the JSONL produced by
build_mt_pointer_dataset.py.  It keeps all four modes and trains the mode
head, pointer spans, enum/bool completion, span gates and value-action
decoder on GPU.  No BFCL rows are read.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.function_planner import (  # noqa: E402
    MODE_LABELS,
    FunctionPlannerConfig,
    FunctionPlannerHead,
    calls_equal,
    decode_planner_calls,
    planner_loss,
)
from training.function_planner_data import (  # noqa: E402
    FunctionPlannerDataset,
    build_example,
    collate_examples,
)
from training.train_function_planner import (  # noqa: E402
    action_batch_loss,
    batch_to_device,
    encode_hidden,
    head_forward,
    load_encoder,
)


def _load_rows(path: str, limit: int = 0) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
            if limit and len(rows) >= limit:
                break
    return rows


def _split_rows(rows: list[dict], val_every: int = 10, seed: int = 0):
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    if val_every <= 0:
        return rows, []
    n_val = max(1, len(rows) // val_every) if rows else 0
    val_idx = set(order[:n_val])
    train = [row for i, row in enumerate(rows) if i not in val_idx]
    val = [row for i, row in enumerate(rows) if i in val_idx]
    return train, val


def _examples(rows: list[dict], tokenizer, args) -> list[dict]:
    out = []
    for row in rows:
        try:
            ex = build_example(
                row, tokenizer, max_length=args.max_len,
                max_tools=args.max_tools, max_params=args.max_params,
                max_calls=args.max_calls, max_spans=args.max_spans,
                max_actions=args.max_actions)
        except Exception:
            ex = None
        if ex is not None:
            out.append(ex)
    return out


def _forward(head, encoder, moved, args):
    hidden = encode_hidden(encoder, moved, args.device_obj, args.use_amp)
    out = head_forward(head, hidden, moved)
    losses = planner_loss(
        out, moved["active"], moved["active_mask"], moved["presence"],
        moved["presence_mask"], moved["span_start"], moved["span_end"],
        moved["query_mask"], enum_target=moved["enum_target"],
        bool_target=moved["bool_target"], span_gate=moved["span_gate"],
        mode_target=moved["mode_target"],
        source_target=moved["source_target"])
    act = action_batch_loss(
        head, out.get("p_state"), moved["action_target"],
        weight=args.action_weight) if out.get("p_state") is not None else {
            "loss": losses["loss"].new_zeros(())}
    return out, losses, act


@torch.no_grad()
def _metrics(head, encoder, examples, args, device):
    head.eval()
    loader = DataLoader(FunctionPlannerDataset(examples),
                        batch_size=max(1, args.batch), shuffle=False,
                        collate_fn=collate_examples)
    total = 0
    mode_ok = mode_total = 0
    ptr_ok = ptr_total = 0
    exact = 0
    for batch in loader:
        moved = batch_to_device(batch, device)
        out, losses, act = _forward(head, encoder, moved, args)
        total += len(batch["meta"])
        mt = moved["mode_target"]
        valid_mode = mt >= 0
        mode_ok += int((out["mode_logits"].argmax(-1)[valid_mode]
                        == mt[valid_mode]).sum())
        mode_total += int(valid_mode.sum())
        ss = moved["span_start"]
        se = moved["span_end"]
        sp = out["start_logits"].argmax(-1)
        ep = out["end_logits"].argmax(-1)
        if sp.dim() == ss.dim() + 1 and ss.shape[-1] == 1:
            ss = ss.squeeze(-1)
            se = se.squeeze(-1)
        elif sp.dim() == ss.dim() and ss.shape[-1] == 1:
            pass
        valid = ss >= 0
        if valid.any():
            ptr_ok += int(((sp == ss) & (ep == se) & valid).sum())
            ptr_total += int(valid.sum())
        preds = decode_planner_calls(
            out, batch["meta"], call_threshold=args.call_threshold,
            presence_threshold=args.presence_threshold, head=head)
        for pred, gold in zip(preds, batch["gold_calls"]):
            exact += int(calls_equal(pred, gold))
    return {
        "examples": total,
        "mode_acc": mode_ok / max(1, mode_total),
        "pointer_acc": ptr_ok / max(1, ptr_total),
        "exact_call": exact / max(1, total),
        "mode_total": mode_total,
        "pointer_total": ptr_total,
    }


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.device_obj = device
    args.use_amp = bool(args.use_amp and device.type == "cuda")
    tokenizer, encoder = load_encoder(device, torch.float32)

    rows = _load_rows(args.source, limit=args.limit)
    train_rows, val_rows = _split_rows(rows, val_every=args.val_every,
                                       seed=args.seed)
    train_ex = _examples(train_rows, tokenizer, args)
    val_ex = _examples(val_rows, tokenizer, args)
    if not train_ex:
        raise SystemExit("no training examples")
    mode_counts = {}
    for row in rows:
        name = str(row.get("mode_name") or row.get("mode") or "unknown")
        mode_counts[name] = mode_counts.get(name, 0) + 1
    print("rows %d train_ex %d val_ex %d modes %s"
          % (len(rows), len(train_ex), len(val_ex), mode_counts),
          flush=True)

    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size),
        max_tools=args.max_tools, max_params=args.max_params,
        max_calls=args.max_calls, max_spans=args.max_spans,
        max_actions=args.max_actions)
    head = FunctionPlannerHead(cfg).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        state = ck.get("state_dict", ck)
        try:
            from model.function_planner import load_head_state
            missing, unexpected, dropped = load_head_state(head, state)
            print("init missing=%d unexpected=%d dropped=%d"
                  % (len(missing), len(unexpected), len(dropped)), flush=True)
        except Exception as exc:
            print("init skipped: %s" % type(exc).__name__, flush=True)

    train_loader = DataLoader(
        FunctionPlannerDataset(train_ex), batch_size=args.batch,
        shuffle=True, collate_fn=collate_examples)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    steps = max(1, args.epochs * len(train_loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    best = None
    best_key = None
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        sums = {"loss": 0.0, "mode": 0.0, "source": 0.0, "active": 0.0,
                "tool": 0.0, "presence": 0.0, "start": 0.0, "end": 0.0,
                "action": 0.0}
        for batch in train_loader:
            moved = batch_to_device(batch, device)
            out, losses, act = _forward(head, encoder, moved, args)
            loss = losses["loss"] + act["loss"]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            for key in sums:
                if key == "action":
                    sums[key] += float(act["loss"].detach())
                else:
                    sums[key] += float(losses[key].detach())
        n = max(1, len(train_loader))
        val = _metrics(head, encoder, val_ex, args, device) if val_ex else {}
        entry = {"epoch": epoch, "seconds": round(time.time() - t0, 1),
                 "train": {k: round(v / n, 4) for k, v in sums.items()},
                 "val": val}
        history.append(entry)
        print("epoch %d/%d %.1fs train %s val %s"
              % (epoch, args.epochs, time.time() - t0,
                 json.dumps(entry["train"]), json.dumps(val)), flush=True)
        key = (val.get("pointer_acc", 0.0), val.get("mode_acc", 0.0),
               val.get("exact_call", 0.0))
        if best_key is None or key > best_key:
            best_key = key
            best = {k: v.detach().cpu() for k, v in head.state_dict().items()}
            if args.save_best:
                out = Path(args.out)
                out.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "config": head.cfg.__dict__, "state_dict": best,
                    "history": history, "args": vars(args),
                    "mode_labels": list(MODE_LABELS),
                    "best_metrics": val,
                }, out)

    if best is None:
        best = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": head.cfg.__dict__, "state_dict": best,
        "history": history, "args": vars(args),
        "mode_labels": list(MODE_LABELS),
        "best_metrics": history[-1]["val"] if history else {},
    }, out)
    if args.report:
        Path(args.report).write_text(json.dumps({
            "rows": len(rows), "train_examples": len(train_ex),
            "val_examples": len(val_ex), "mode_counts": mode_counts,
            "history": history, "out": str(out),
            "mode_labels": list(MODE_LABELS),
        }, indent=1))
    print("saved", out, flush=True)
    return history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="/data/agent-work/tmp/mt_pointer.pt")
    ap.add_argument("--report", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--action-weight", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-tools", type=int, default=12)
    ap.add_argument("--max-params", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--max-actions", type=int, default=12)
    ap.add_argument("--call-threshold", type=float, default=0.5)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--use-amp", action="store_true", default=True)
    ap.add_argument("--save-best", action="store_true", default=True)
    args = ap.parse_args()
    train(args)


if __name__ == "__main__":
    main()
