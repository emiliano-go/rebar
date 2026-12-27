"""GPU trainer for the MT controller organelles on audited open rows.

Trains the structured planner head plus user-act and uncertainty heads.
No BFCL episode or gold call is loaded; a CUDA device is required.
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
    FunctionPlannerConfig, decode_planner_calls, canonical_calls,
    calls_equal, planner_loss)
from model.mt_controller_head import ACT_INDEX, ACT_LABELS, MTControllerHead
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.function_planner_data import (
    FunctionPlannerDataset, build_example, collate_examples)
from training.train_function_planner import (
    action_batch_loss, batch_to_device, encode_hidden, load_encoder)


def _rows(paths, exclude):
    rows, stats = [], {"read": 0, "dropped_eval": 0, "dropped_bad": 0,
                       "kept": 0}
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
                names = {str(f.get("name")) for f in row.get("functions") or []
                         if isinstance(f, dict) and f.get("name")}
                if exclude and (names & exclude
                                or {sanitize_tool_name(n) for n in names}
                                & exclude):
                    stats["dropped_eval"] += 1
                    continue
                rows.append(row)
                stats["kept"] += 1
    return rows, stats


def _examples(rows, tokenizer, args):
    examples, kept = [], []
    for row in rows:
        ex = build_example(
            row, tokenizer, max_length=args.max_len,
            max_tools=args.max_tools, max_params=args.max_params,
            max_calls=args.max_calls, max_spans=args.max_spans)
        if ex is None:
            continue
        act = ACT_INDEX.get(str(row.get("user_act") or "").lower(), 0)
        uncertain = 1 if str(row.get("mode") or "") in (
            "need_slot", "need_method") else 0
        ex["act_target"] = int(act)
        ex["uncertainty_target"] = int(uncertain)
        examples.append(ex)
        kept.append(row)
    return examples, kept


def _collate(batch):
    out = collate_examples(batch)
    out["act_target"] = torch.tensor(
        [int(x.get("act_target", 0)) for x in batch], dtype=torch.long)
    out["uncertainty_target"] = torch.tensor(
        [float(x.get("uncertainty_target", 0)) for x in batch],
        dtype=torch.float32)
    return out


@torch.no_grad()
def evaluate(head, encoder, examples, args, device):
    head.eval()
    loader = DataLoader(FunctionPlannerDataset(examples),
                        batch_size=max(1, args.batch), shuffle=False,
                        collate_fn=_collate)
    mode_ok = mode_tot = act_ok = act_tot = 0
    unc_tp = unc_fp = unc_fn = 0
    exact = total = call_ok = 0
    recall1 = recall3 = tool_tot = 0
    for batch in loader:
        moved = batch_to_device(batch, device)
        hidden = encode_hidden(encoder, moved, device, args.use_amp)
        out = head(
            enc_hidden=hidden, query_mask=moved["query_mask"],
            tool_mask=moved["tool_mask"],
            param_token_mask=moved["param_token_mask"],
            param_type=moved["param_type"],
            param_required=moved["param_required"])
        pred_mode = out["mode_logits"].argmax(-1)
        gold_mode = batch["mode_target"].to(device)
        valid = gold_mode >= 0
        mode_ok += int((pred_mode[valid] == gold_mode[valid]).sum())
        mode_tot += int(valid.sum())
        pred_act = out["act_logits"].argmax(-1)
        gold_act = batch["act_target"].to(device)
        act_ok += int((pred_act == gold_act).sum())
        act_tot += int(gold_act.numel())
        pred_unc = out["uncertainty_logit"] > 0
        gold_unc = batch["uncertainty_target"].to(device) > 0.5
        unc_tp += int((pred_unc & gold_unc).sum())
        unc_fp += int((pred_unc & ~gold_unc).sum())
        unc_fn += int((~pred_unc & gold_unc).sum())
        preds = decode_planner_calls(
            out, batch["meta"], call_threshold=args.call_threshold,
            presence_threshold=args.presence_threshold, head=head.planner)
        for pred, gold, meta in zip(preds, batch["gold_calls"],
                                    batch["meta"]):
            total += 1
            pred_c = canonical_calls(pred)
            gold_c = canonical_calls(gold)
            exact += int(calls_equal(pred_c, gold_c))
            call_ok += int(bool(pred_c) == bool(gold_c))
    # Dedicated per-row tool recall@1/@3 pass (keeps batch indexing explicit).
    for start in range(0, len(examples), max(1, args.batch)):
        chunk = examples[start:start + max(1, args.batch)]
        batch = _collate(chunk)
        moved = batch_to_device(batch, device)
        hidden = encode_hidden(encoder, moved, device, args.use_amp)
        out = head(
            enc_hidden=hidden, query_mask=moved["query_mask"],
            tool_mask=moved["tool_mask"],
            param_token_mask=moved["param_token_mask"],
            param_type=moved["param_type"],
            param_required=moved["param_required"])
        for j, (gold, meta) in enumerate(zip(batch["gold_calls"],
                                             batch["meta"])):
            if not gold:
                continue
            first = normalize_first(gold[0])
            if not first:
                continue
            names = [str(fn.get("name")) for fn in meta["tools"]]
            if first not in names:
                continue
            tool_tot += 1
            ti = names.index(first)
            rank = int((out["tool_logits"][j] >
                        out["tool_logits"][j, ti]).sum()) + 1
            recall1 += int(rank == 1)
            recall3 += int(rank <= 3)
    prec = unc_tp / max(1, unc_tp + unc_fp)
    rec = unc_tp / max(1, unc_tp + unc_fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "mode_acc": mode_ok / max(1, mode_tot),
        "act_acc": act_ok / max(1, act_tot),
        "uncertainty_precision": prec,
        "uncertainty_recall": rec,
        "uncertainty_f1": f1,
        "tool_recall@1": recall1 / max(1, tool_tot),
        "tool_recall@3": recall3 / max(1, tool_tot),
        "call_presence_acc": call_ok / max(1, total),
        "exact_call": exact / max(1, total),
        "n": total,
    }


def normalize_first(raw):
    if isinstance(raw, dict) and "name" in raw:
        return str(raw["name"])
    if isinstance(raw, dict) and len(raw) == 1:
        return str(next(iter(raw)))
    if isinstance(raw, str):
        return raw.split("(", 1)[0].strip()
    return ""


def train(args, device):
    tokenizer, encoder = load_encoder(device, torch.float32)
    if getattr(args, "unfreeze_layers", 0):
        layers = list(getattr(encoder, "layers", []) or [])
        for layer in layers[-int(args.unfreeze_layers):]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in encoder.parameters():
            if p.requires_grad:
                p.requires_grad = True
    exclude = set()
    try:
        exclude = bfcl_eval_function_names(args.eval_data)
    except Exception as exc:
        print("eval_guard unavailable:", exc, flush=True)
    rows, stats = _rows(args.train, exclude)
    if args.limit:
        rows = rows[:args.limit]
    print("train rows", stats, "selected", len(rows), flush=True)
    examples, _ = _examples(rows, tokenizer, args)
    print("train examples", len(examples), flush=True)
    val_examples = []
    if args.valid:
        vrows, vstats = _rows(args.valid, exclude)
        if args.limit:
            vrows = vrows[:max(20, args.limit // 4)]
        val_examples, _ = _examples(vrows, tokenizer, args)
        print("valid rows", vstats, "examples", len(val_examples), flush=True)
    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size), max_tools=args.max_tools,
        max_params=args.max_params, max_calls=args.max_calls,
        max_spans=args.max_spans, hidden=args.hidden,
        dropout=args.dropout)
    head = MTControllerHead(cfg).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        if any(k.startswith("planner.") for k in sd):
            head.load_state_dict(sd, strict=False)
        else:
            head.planner.load_state_dict(sd, strict=False)
        if getattr(args, "unfreeze_layers", 0) and ck.get("encoder_state"):
            enc_sd = ck["encoder_state"]
            missing, _ = encoder.load_state_dict(enc_sd, strict=False)
            print("loaded encoder_state (%d tensors, %d missing)"
                  % (len(enc_sd), len(missing)), flush=True)
    loader = DataLoader(FunctionPlannerDataset(examples),
                        batch_size=args.batch, shuffle=True,
                        collate_fn=_collate)
    enc_params = ([p for p in encoder.parameters() if p.requires_grad]
                  if getattr(args, "unfreeze_layers", 0) else [])
    if enc_params:
        enc_lr = (args.encoder_lr if getattr(args, "encoder_lr", 0) > 0
                  else 0.25 * args.lr)
        groups = [{"params": list(head.parameters()), "lr": args.lr},
                  {"params": enc_params, "lr": enc_lr}]
        opt = torch.optim.AdamW(groups, lr=args.lr,
                                weight_decay=args.weight_decay)
        max_lr = [args.lr, enc_lr]
        print("fine-tuning encoder: %d params, head lr %g, encoder lr %g"
              % (len(enc_params), args.lr, enc_lr), flush=True)
    else:
        opt = torch.optim.AdamW(list(head.parameters()), lr=args.lr,
                                weight_decay=args.weight_decay)
        max_lr = args.lr
    total_steps = max(1, args.epochs * len(loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=max_lr, total_steps=total_steps, pct_start=0.05)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        sums = {"loss": 0.0, "mode": 0.0, "act": 0.0, "unc": 0.0,
                "tool": 0.0, "action": 0.0}
        for batch in loader:
            moved = batch_to_device(batch, device)
            if getattr(args, "unfreeze_layers", 0):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                        enabled=args.use_amp and device.type == "cuda"):
                    hidden = encoder(
                        input_ids=moved["input_ids"],
                        attention_mask=moved["attention_mask"],
                    ).last_hidden_state.float()
            else:
                hidden = encode_hidden(encoder, moved, device, args.use_amp)
            out = head(
                enc_hidden=hidden, query_mask=moved["query_mask"],
                tool_mask=moved["tool_mask"],
                param_token_mask=moved["param_token_mask"],
                param_type=moved["param_type"],
                param_required=moved["param_required"])
            losses = planner_loss(
                out, moved["active"], moved["active_mask"],
                moved["presence"], moved["presence_mask"],
                moved["span_start"], moved["span_end"], moved["query_mask"],
                enum_target=moved["enum_target"],
                bool_target=moved["bool_target"],
                span_gate=moved["span_gate"],
                w_tool=args.tool_weight, w_list=args.list_weight,
                w_active=args.active_weight,
                active_pos_weight=args.active_pos_weight,
                w_stop=args.stop_weight,
                w_gate=args.gate_weight,
                tool_pos_weight=args.tool_pos_weight,
                presence_pos_weight=args.presence_pos_weight)
            # The value-action decoder is a separate GRU; without this term
            # train_mt_controller left it at its init (from the older
            # function-planner checkpoint), so composed/normalised arguments
            # could not improve during overfit or full training.
            act_seq = action_batch_loss(
                head.planner, out["p_state"], moved["action_target"],
                weight=args.action_weight)
            losses["loss"] = losses["loss"] + act_seq["loss"]
            mode_t = batch["mode_target"].to(device)
            valid = mode_t >= 0
            mode_loss = (F.cross_entropy(
                out["mode_logits"][valid], mode_t[valid],
                weight=torch.tensor([1.0, 1.2, 1.6], device=device,
                                    dtype=out["mode_logits"].dtype))
                if bool(valid.any()) else out["mode_logits"].new_zeros(()))
            act_loss = F.cross_entropy(
                out["act_logits"],
                batch["act_target"].to(device),
                weight=torch.tensor([1.0, 1.2, 1.0, 1.6, 1.2, 1.2],
                                    device=device,
                                    dtype=out["act_logits"].dtype))
            unc_loss = F.binary_cross_entropy_with_logits(
                out["uncertainty_logit"],
                batch["uncertainty_target"].to(device))
            loss = (losses["loss"] + args.mode_weight * mode_loss
                    + args.act_weight * act_loss
                    + args.uncertainty_weight * unc_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            sums["loss"] += float(loss.detach())
            sums["mode"] += float(mode_loss.detach())
            sums["act"] += float(act_loss.detach())
            sums["unc"] += float(unc_loss.detach())
            sums["tool"] += float(losses["tool"].detach())
            sums["action"] += float(act_seq["action"].detach())
        n = max(1, len(loader))
        metrics = evaluate(head, encoder, val_examples, args, device) \
            if val_examples else {}
        print("epoch %d/%d %.1fs | %s | %s" % (
            epoch, args.epochs, time.time() - t0,
            " ".join("%s %.3f" % (k, v / n) for k, v in sums.items()),
            json.dumps(metrics, sort_keys=True)), flush=True)
    head.eval()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    enc_state = ({name: param.detach().cpu()
                  for name, param in encoder.named_parameters()
                  if param.requires_grad}
                 if getattr(args, "unfreeze_layers", 0) else {})
    torch.save({"config": head.cfg.__dict__,
                "state_dict": head.state_dict(),
                "encoder_state": enc_state,
                "act_labels": list(ACT_LABELS)}, out)
    # Export the planner subset for FunctionPlanner/MTPlanner production
    # inference (decoder-primary path).  Strip the MTControllerHead wrapper
    # prefix and keep the exact FunctionPlannerConfig/state_dict contract.
    planner_state = {
        k[len("planner."):]: v for k, v in head.state_dict().items()
        if k.startswith("planner.")}
    planner_out = out.with_name(out.stem + "_planner.pt")
    torch.save({"config": head.cfg.__dict__,
                "state_dict": planner_state,
                "encoder_state": enc_state}, planner_out)
    print("saved", out, flush=True)
    print("saved planner", planner_out, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", action="append", required=True)
    ap.add_argument("--valid", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="models/mt_state_planner/mt_state_planner.pt")
    ap.add_argument("--unfreeze-layers", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--mode-weight", type=float, default=1.0)
    ap.add_argument("--act-weight", type=float, default=1.0)
    ap.add_argument("--uncertainty-weight", type=float, default=1.0)
    ap.add_argument("--tool-weight", type=float, default=0.5)
    ap.add_argument("--list-weight", type=float, default=0.5)
    ap.add_argument("--active-weight", type=float, default=1.0)
    ap.add_argument("--active-pos-weight", type=float, default=1.0)
    ap.add_argument("--stop-weight", type=float, default=0.0)
    ap.add_argument("--tool-pos-weight", type=float, default=1.0)
    ap.add_argument("--action-weight", type=float, default=1.0)
    ap.add_argument("--gate-weight", type=float, default=0.5)
    ap.add_argument("--encoder-lr", type=float, default=0.0)
    ap.add_argument("--presence-pos-weight", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--max-tools", type=int, default=16)
    ap.add_argument("--max-params", type=int, default=12)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=384)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--call-threshold", type=float, default=0.5)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-data", default=(
        "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data"))
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("cuda requested but unavailable; refusing CPU training")
    device = torch.device(args.device)
    args.use_amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    train(args, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
