"""Train the schema-conditioned function planner on Savant/open schema pairs.

The ModernBERT encoder stays frozen; only the planner head learns.  BFCL rows
are excluded by function identity before encoding and are never gradients.

Usage:
    .venv-cuda/bin/python training/train_function_planner.py \
        --data /data/agent-work/tmp/savant_fc_10k/*.jsonl \
        --out /data/agent-work/tmp/function_planner.pt --epochs 8 --batch 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.function_planner import (  # noqa: E402
    FunctionPlannerConfig,
    FunctionPlannerHead,
    decode_planner_calls,
    planner_loss,
    value_action_loss,
)
from training.function_planner_data import (  # noqa: E402
    FunctionPlannerDataset,
    build_example,
    collate_examples,
    load_function_rows,
)
from training.function_planner_eval import aggregate, grade_savant  # noqa: E402

CACHE_DIR = ROOT / ".cache" / "modernbert-base"
MODERNBERT_4HEAD_CKPT = ROOT / "models" / "modernbert_4head" / "modernbert_4head.pt"


def load_encoder(device: torch.device, dtype: torch.dtype = torch.float32):
    tokenizer = AutoTokenizer.from_pretrained(str(CACHE_DIR))
    encoder = AutoModel.from_pretrained(
        str(CACHE_DIR), attn_implementation="sdpa", use_kernels=False)
    if MODERNBERT_4HEAD_CKPT.is_file():
        ck = torch.load(str(MODERNBERT_4HEAD_CKPT), map_location="cpu",
                        weights_only=False)
        sd = ck.get("model_state_dict", ck.get("state_dict", ck)) \
            if isinstance(ck, dict) else ck
        enc_sd = {k[len("encoder."):]: v for k, v in sd.items()
                  if k.startswith("encoder.")}
        missing, unexpected = encoder.load_state_dict(enc_sd, strict=False)
        if missing:
            print("encoder missing keys:", len(missing), flush=True)
    encoder = encoder.to(device=device, dtype=dtype).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return tokenizer, encoder


def encode_hidden(encoder, batch, device, use_amp: bool):
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                               enabled=use_amp and device.type == "cuda"):
            hidden = encoder(
                input_ids=batch["input_ids"].to(device, non_blocking=True),
                attention_mask=batch["attention_mask"].to(
                    device, non_blocking=True),
            ).last_hidden_state
    return hidden.float()


def batch_to_device(batch, device):
    keys = ("input_ids", "attention_mask", "query_mask", "tool_mask",
            "param_token_mask", "param_type", "param_required", "active",
            "active_mask", "presence", "presence_mask", "span_start",
            "span_end", "span_gate", "action_target", "enum_target",
            "bool_target", "mode_target", "source_target")
    return {k: (batch[k].to(device, non_blocking=True)
                if isinstance(batch[k], torch.Tensor) else batch[k])
            for k in keys}


def action_batch_loss(head, p_state, action_target, weight=1.0):
    """Action CE on the supervised parameters only.

    The decoder logits are [B,T,S,P,L,A]; computing them for every parameter
    position makes the GRU sequence count the whole batch geometry (and OOMs
    on a small GPU) while almost every position has no target.  Gather the
    positions that carry an action target first.
    """
    keep = (action_target != -100).any(-1)
    if not bool(keep.any()):
        zero = p_state.new_zeros(())
        return {"action": zero, "loss": zero * weight}
    idx = keep.nonzero(as_tuple=False)
    ps = p_state[idx[:, 0], idx[:, 1], idx[:, 2], idx[:, 3]]
    ps = ps.view(-1, 1, 1, 1, ps.shape[-1])
    target = action_target[keep]
    action_in = torch.cat([
        torch.zeros_like(target[..., :1]),
        target[..., :-1].clamp(min=0),
    ], dim=-1)
    logits = head.action_logits(ps, action_in.view(*action_in.shape[:1], 1, 1, 1,
                                                  action_in.shape[-1]))
    return value_action_loss(logits.reshape(target.shape[0], target.shape[1], -1),
                             target, weight=weight)


def head_forward(head, hidden, batch):
    return head(
        enc_hidden=hidden,
        query_mask=batch["query_mask"],
        tool_mask=batch["tool_mask"],
        param_token_mask=batch["param_token_mask"],
        param_type=batch["param_type"],
        param_required=batch["param_required"],
    )


@torch.no_grad()
def evaluate(head, encoder, examples, device, batch_size=8, limit=0,
             use_amp=True, call_threshold=0.5, presence_threshold=0.5,
             action_min_logprob=-0.5, use_action_decode=True):
    head.eval()
    subset = examples[:limit] if limit else examples
    loader = DataLoader(FunctionPlannerDataset(subset), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_examples)
    rows = []
    for batch in loader:
        moved = batch_to_device(batch, device)
        hidden = encode_hidden(encoder, moved, device, use_amp)
        out = head_forward(head, hidden, moved)
        preds = decode_planner_calls(
            out, batch["meta"], call_threshold=call_threshold,
            presence_threshold=presence_threshold,
            head=head if use_action_decode else None,
            action_min_logprob=action_min_logprob)
        for pred, gold, meta in zip(preds, batch["gold_calls"], batch["meta"]):
            rows.append(grade_savant(pred, gold, meta["tools"]))
    return aggregate(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val-data", nargs="*", default=[])
    ap.add_argument("--out", default=str(
        ROOT / "models" / "function_planner" / "function_planner.pt"))
    ap.add_argument("--init", default="")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-tools", type=int, default=8)
    ap.add_argument("--max-params", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=8)
    ap.add_argument("--max-actions", type=int, default=16)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--eval-samples", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--encoder-dtype", choices=("auto", "fp32", "bf16"),
                    default="auto")
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--w-active", type=float, default=1.0)
    ap.add_argument("--w-presence", type=float, default=1.0)
    ap.add_argument("--w-span", type=float, default=2.0)
    ap.add_argument("--w-action", type=float, default=1.0)
    ap.add_argument("--action-min-logprob", type=float, default=-0.5)
    ap.add_argument("--no-action-decode", action="store_true")
    ap.add_argument("--call-threshold", type=float, default=0.5)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--sweep", action="store_true",
                    help="score a small threshold grid on the held-out split")
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--distractor-tools", type=int, default=0,
                    help="extra unrelated tools appended to each training prompt")
    ap.add_argument("--distractor-prob", type=float, default=0.5)
    ap.add_argument("--eval-only", action="store_true",
                    help="load --init and score --val-data without training")
    ap.add_argument("--cache-dir", default="",
                    help="reuse encoded examples across runs (keyed by inputs)")
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.encoder_dtype == "bf16" or (
            args.encoder_dtype == "auto" and device.type == "cuda"):
        enc_dtype = torch.bfloat16
    else:
        enc_dtype = torch.float32
    print("device %s encoder dtype %s" % (device, enc_dtype), flush=True)
    tokenizer, encoder = load_encoder(device, enc_dtype)
    use_amp = args.amp and device.type == "cuda"

    try:
        from training.eval_guard import bfcl_eval_function_names
        exclude = bfcl_eval_function_names()
    except Exception as exc:  # data may live outside this checkout
        print("eval_guard unavailable (%s); no BFCL name filter" % exc,
              flush=True)
        exclude = set()

    def build(paths, limit, augment=False, cache_tag=""):
        cache_path = None
        if args.cache_dir:
            # A cache must not survive a change to the code that built it.
            code_hash = hashlib.sha1(b"".join(
                Path(f).read_bytes() for f in (
                    ROOT / "training" / "function_planner_data.py",
                    ROOT / "model" / "function_planner.py",
                ))).hexdigest()
            key = {
                "code": code_hash,
                "paths": [str(p) for p in paths], "limit": limit,
                "augment": augment, "max_len": args.max_len,
                "max_tools": args.max_tools, "max_params": args.max_params,
                "max_calls": args.max_calls, "max_spans": args.max_spans,
                "max_actions": args.max_actions,
                "distractor_tools": args.distractor_tools,
                "distractor_prob": args.distractor_prob, "seed": args.seed,
                "exclude": sorted(exclude),
            }
            digest = hashlib.sha1(
                json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
            cache_path = Path(args.cache_dir) / (
                "planner_%s_%s.pt" % (cache_tag, digest))
            if cache_path.is_file():
                cached = torch.load(cache_path, weights_only=False)
                print("cached %s %d examples" % (cache_tag, len(cached)),
                      flush=True)
                return cached
        rows, stats = load_function_rows(
            paths, limit=limit or None, exclude_function_names=exclude)
        print("rows %s" % stats, flush=True)
        if augment and args.distractor_tools > 0 and rows:
            # Hard negatives from the same Savant/open pool: a single-tool row
            # becomes a selection problem without inventing new schemas.
            pool = {}
            for row in rows:
                for fn in row["functions"]:
                    pool.setdefault(str(fn["name"]), fn)
            pool_list = list(pool.values())
            rng = random.Random(args.seed)
            augmented = []
            for row in rows:
                funcs = list(row["functions"])
                if len(funcs) < args.max_tools \
                        and rng.random() < args.distractor_prob:
                    have = {str(f["name"]) for f in funcs}
                    take = min(args.distractor_tools,
                               args.max_tools - len(funcs))
                    cands = [f for f in pool_list if str(f["name"]) not in have]
                    rng.shuffle(cands)
                    funcs = funcs + cands[:take]
                augmented.append({**row, "functions": funcs})
            rows = augmented
            print("distractors: %d tools, prob %.2f, pool %d"
                  % (args.distractor_tools, args.distractor_prob,
                     len(pool_list)), flush=True)
        examples = []
        for i, row in enumerate(rows):
            ex = build_example(
                row, tokenizer, max_length=args.max_len,
                max_tools=args.max_tools, max_params=args.max_params,
                max_calls=args.max_calls, max_spans=args.max_spans,
                max_actions=args.max_actions)
            if ex is not None:
                examples.append(ex)
            if (i + 1) % 500 == 0:
                print("  encoded %d/%d" % (i + 1, len(rows)), flush=True)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(examples, cache_path)
            print("cached %s -> %s" % (cache_tag, cache_path), flush=True)
        return examples

    examples = build([Path(p) for p in args.data], args.limit, augment=True,
                     cache_tag="train")
    if len(examples) < 10:
        raise SystemExit("not enough training examples: %d" % len(examples))
    if args.val_data:
        val_examples = build([Path(p) for p in args.val_data], 0,
                             cache_tag="val")
    else:
        random.Random(args.seed).shuffle(examples)
        cut = max(1, int(len(examples) * (1.0 - args.val_ratio)))
        examples, val_examples = examples[:cut], examples[cut:]
    if args.max_train:
        examples = examples[:args.max_train]
    bound = sum(e["stats"]["bound_args"] for e in examples + val_examples)
    unbound = sum(e["stats"]["unbound_args"] for e in examples + val_examples)
    trunc = sum(int(e["stats"]["truncated"]) for e in examples + val_examples)
    print("train %d val %d | args bound %d unbound %d | truncated %d (%.1f%%)"
          % (len(examples), len(val_examples), bound, unbound, trunc,
             100.0 * trunc / max(1, len(examples) + len(val_examples))), flush=True)

    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size), max_tools=args.max_tools,
        max_params=args.max_params, max_calls=args.max_calls,
        max_spans=args.max_spans, max_actions=args.max_actions)
    head = FunctionPlannerHead(cfg).to(device)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        # A checkpoint trained before the value-completion head is still a
        # valid initialization: the runtime loads it the same way (the new
        # enum/bool heads start from their own init instead of refusing the
        # whole checkpoint).
        missing, unexpected = head.load_state_dict(ck["state_dict"],
                                                  strict=False)
        print("init from", args.init, "missing", len(missing),
              "unexpected", len(unexpected), flush=True)
    n_params = sum(p.numel() for p in head.parameters())
    print("head params %.2fM" % (n_params / 1e6), flush=True)

    if args.eval_only:
        metrics = evaluate(
            head, encoder, val_examples, device, batch_size=max(1, args.batch),
            limit=args.eval_samples, use_amp=use_amp,
            call_threshold=args.call_threshold,
            presence_threshold=args.presence_threshold)
        print("held-out %s" % json.dumps(metrics, sort_keys=True), flush=True)
        return

    loader = DataLoader(
        FunctionPlannerDataset(examples), batch_size=args.batch, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_examples,
        pin_memory=device.type == "cuda")
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    total_steps = max(1, args.epochs * len(loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.05)
    history = []
    best: tuple[float, float] | None = None
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        head.train()
        sums = {"loss": 0.0, "active": 0.0, "tool": 0.0, "list": 0.0,
                "presence": 0.0, "start": 0.0, "end": 0.0, "enum": 0.0,
                "bool": 0.0, "gate": 0.0, "action": 0.0}
        for step, batch in enumerate(loader, 1):
            moved = batch_to_device(batch, device)
            hidden = encode_hidden(encoder, moved, device, use_amp)
            out = head_forward(head, hidden, moved)
            losses = planner_loss(
                out, moved["active"], moved["active_mask"],
                moved["presence"], moved["presence_mask"],
                moved["span_start"], moved["span_end"], moved["query_mask"],
                enum_target=moved["enum_target"],
                bool_target=moved["bool_target"],
                span_gate=moved["span_gate"],
                w_active=args.w_active, w_presence=args.w_presence,
                w_span=args.w_span)
            act = action_batch_loss(
                head, out["p_state"], moved["action_target"],
                weight=args.w_action)
            losses["loss"] = losses["loss"] + act["loss"]
            losses["action"] = act["action"]
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            for k in sums:
                if k in losses:
                    sums[k] += float(losses[k].detach())
        n = max(1, len(loader))
        elapsed = time.time() - ep_t0
        per_ep = elapsed
        print("epoch %d/%d %.1fs (%.2fs/epoch ETA for remaining %d) | %s"
              % (epoch, args.epochs, elapsed, per_ep,
                 int(per_ep * (args.epochs - epoch)),
                 " ".join("%s %.4f" % (k, v / n) for k, v in sums.items())),
              flush=True)
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(
                head, encoder, val_examples, device,
                batch_size=max(1, args.batch), limit=args.eval_samples,
                use_amp=use_amp, call_threshold=args.call_threshold,
                presence_threshold=args.presence_threshold,
                action_min_logprob=args.action_min_logprob,
                use_action_decode=not args.no_action_decode)
            print("  held-out %s" % json.dumps(metrics, sort_keys=True),
                  flush=True)
            history.append({"epoch": epoch, **metrics})
            # The final epoch is not necessarily the best one: the held-out
            # call EM is noisy and peaks early on this small head.
            score = (float(metrics.get("call_em") or 0.0),
                     float(metrics.get("args_acc") or 0.0))
            if best is None or score > best:
                best = score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone()
                              for k, v in head.state_dict().items()}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sweep = []
    if args.sweep and val_examples:
        for ct, pt in ((0.4, 0.4), (0.5, 0.4), (0.5, 0.5), (0.6, 0.5),
                       (0.6, 0.6)):
            m = evaluate(
                head, encoder, val_examples, device,
                batch_size=max(1, args.batch), limit=args.eval_samples,
                use_amp=use_amp, call_threshold=ct, presence_threshold=pt,
                action_min_logprob=args.action_min_logprob,
                use_action_decode=not args.no_action_decode)
            sweep.append({"call_threshold": ct, "presence_threshold": pt, **m})
            print("  sweep ct=%.1f pt=%.1f %s"
                  % (ct, pt, json.dumps(m, sort_keys=True)), flush=True)
    torch.save({
        "config": cfg.__dict__,
        "state_dict": best_state if best_state is not None else head.state_dict(),
        "final_state_dict": head.state_dict(),
        "best_epoch": best_epoch,
        "history": history,
        "sweep": sweep,
        "args": vars(args),
    }, out)
    print("saved", out, "wall %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
