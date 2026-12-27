"""Train the multi-turn planner head with leave-one-source-out evaluation.

The head is ``model.function_planner.FunctionPlannerHead`` over the frozen
ModernBERT encoder; the prompt is the normalised multi-turn one from
``organ.mt_plan.compose_query`` and the catalogue is shortlisted by the
method-selector machinery.  Every source file is scored by a planner (and a
selector) that never saw it, and the final checkpoint is trained on all of
them for the runtime.

BFCL is never a training source: the rows come from Savant/open multi-turn
files and ``training.eval_guard`` removes any evaluated function identity.

Usage::

    .venv-cuda/bin/python training/train_mt_planner.py \\
        --source /data/agent-work/tmp/savant_fc_ext/multiturn_a.jsonl \\
        --source /data/agent-work/tmp/savant_fc_ext/multiturn_b.jsonl \\
        --source /data/agent-work/tmp/savant_fc_10k/multi_turn.jsonl \\
        --out /data/agent-work/tmp/mt_planner.pt --epochs 6
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.function_planner import (  # noqa: E402
    FunctionPlannerConfig,
    FunctionPlannerHead,
    planner_loss,
)
from organ.method_select import FEATURE_NAMES, MethodSelector  # noqa: E402
from training.function_planner_data import (  # noqa: E402
    FunctionPlannerDataset,
    build_example,
    collate_examples,
)
from training.function_planner_eval import aggregate, grade_savant  # noqa: E402
from training.mt_planner_data import (  # noqa: E402
    context_nocall_rows,
    load_mt_rows,
    load_nocall_rows,
    shortlist_rows,
    synthesise_multicall,
)
from training.train_function_planner import (  # noqa: E402
    batch_to_device,
    encode_hidden,
    head_forward,
    load_encoder,
)
from training.train_method_select import (  # noqa: E402
    load_rows as load_selector_rows,
    metrics as selector_metrics,
    standardize as selector_standardize,
    train as selector_train,
)


def selector_dataset(rows, cache):
    """Listwise selector rows over cached feature matrices (no CQ, no prior)."""
    data = []
    for source, query, specs, gold in rows:
        key = (source, query, tuple(sorted(specs)))
        if key not in cache:
            _names, X = MethodSelector().feature_matrix(query, specs)
            cache[key] = np.asarray(X, dtype=np.float64)
        names = list(specs)
        y = np.asarray([1.0 if n in gold else 0.0 for n in names])
        if y.sum() == 0:
            continue
        data.append({"source": source, "X": cache[key], "y": y,
                     "names": names})
    return data


def fit_selector(rows, cache, epochs=60, lr=0.05, l2=1e-4):
    """A method selector over cached feature matrices."""
    data = selector_dataset(rows, cache)
    mu, sd = selector_standardize(data, [])
    for row in data:
        row["Z"] = (row["X"] - mu) / sd
    w, b = selector_train(data, epochs=epochs, lr=lr, l2=l2)
    return MethodSelector(w=w, b=b, mean=mu, std=sd), data


def build_examples(rows, tokenizer, args):
    examples = []
    for row in rows:
        ex = build_example(
            row, tokenizer, max_length=args.max_len,
            max_tools=args.max_tools, max_params=args.max_params,
            max_calls=args.max_calls, max_spans=args.max_spans)
        if ex is not None:
            examples.append(ex)
    return examples


def evaluate(head, encoder, examples, device, args):
    head.eval()
    loader = DataLoader(FunctionPlannerDataset(examples),
                        batch_size=max(1, args.batch), shuffle=False,
                        collate_fn=collate_examples)
    graded = []
    with torch.no_grad():
        for batch in loader:
            moved = batch_to_device(batch, device)
            hidden = encode_hidden(encoder, moved, device, args.use_amp)
            out = head_forward(head, hidden, moved)
            from model.function_planner import decode_planner_calls
            preds = decode_planner_calls(
                out, batch["meta"], call_threshold=args.call_threshold,
                presence_threshold=args.presence_threshold)
            for pred, gold, meta in zip(preds, batch["gold_calls"],
                                        batch["meta"]):
                graded.append(grade_savant(pred, gold, meta["tools"]))
    return aggregate(graded)


def train_head(examples, val_examples, encoder, args, device, init=""):
    cfg = FunctionPlannerConfig(
        enc_dim=int(encoder.config.hidden_size), max_tools=args.max_tools,
        max_params=args.max_params, max_calls=args.max_calls,
        max_spans=args.max_spans)
    head = FunctionPlannerHead(cfg).to(device)
    if init:
        ck = torch.load(init, map_location="cpu", weights_only=False)
        head.load_state_dict(ck["state_dict"], strict=False)
    loader = DataLoader(FunctionPlannerDataset(examples),
                        batch_size=args.batch, shuffle=True,
                        collate_fn=collate_examples)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    total = max(1, args.epochs * len(loader))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=total, pct_start=0.05)
    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        head.train()
        sums = {"loss": 0.0, "mode": 0.0, "source": 0.0, "active": 0.0,
                "tool": 0.0, "presence": 0.0, "start": 0.0, "end": 0.0}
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
                mode_target=moved["mode_target"],
                source_target=moved["source_target"])
            opt.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            for key in sums:
                sums[key] += float(losses[key].detach())
        n = max(1, len(loader))
        metrics = (evaluate(head, encoder, val_examples, device, args)
                   if val_examples else {})
        history.append({"epoch": epoch, **metrics})
        print("  epoch %d/%d %.1fs | %s | held-out %s"
              % (epoch, args.epochs, time.time() - t0,
                 " ".join("%s %.3f" % (k, v / n) for k, v in sums.items()),
                 json.dumps(metrics, sort_keys=True)), flush=True)
    head.eval()
    return head, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", required=True)
    ap.add_argument("--out", default="/data/agent-work/tmp/mt_planner.pt")
    ap.add_argument("--init", default="")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-tools", type=int, default=8)
    ap.add_argument("--max-params", type=int, default=10)
    ap.add_argument("--max-calls", type=int, default=3)
    ap.add_argument("--max-spans", type=int, default=4)
    ap.add_argument("--call-threshold", type=float, default=0.5)
    ap.add_argument("--presence-threshold", type=float, default=0.5)
    ap.add_argument("--force-gold", action="store_true",
                    help="keep the gold method in the shortlist "
                         "(default: the honest selector shortlist)")
    ap.add_argument("--multicall", action="store_true",
                    help="add synthesised two-call turns from same-catalogue "
                         "row pairs")
    ap.add_argument("--nocall-source", action="append", default=[],
                    help="no-call rows (Savant irrelevance) to mix in with "
                         "conversation context")
    ap.add_argument("--no-loo", action="store_true",
                    help="skip leave-one-source-out and only fit the final head")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.use_amp = device.type == "cuda"
    tokenizer, encoder = load_encoder(device, torch.float32)

    try:
        from training.eval_guard import bfcl_eval_function_names
        exclude = bfcl_eval_function_names()
    except Exception as exc:
        print("eval_guard unavailable (%s); no BFCL name filter" % exc,
              flush=True)
        exclude = set()

    sources = [Path(p) for p in args.source]
    selector_rows = load_selector_rows(sources)
    if args.limit:
        selector_rows = selector_rows[: args.limit]
    print("selector rows %d from %d sources"
          % (len(selector_rows), len(sources)), flush=True)
    cache: dict[int, np.ndarray] = {}
    report: dict = {"sources": [str(p) for p in sources], "folds": {}}

    def augment(rows, selector):
        """Synthesised multi-call and no-call turns, shortlisted like rows."""
        extra = []
        if args.multicall:
            multi = synthesise_multicall(rows, seed=args.seed,
                                         max_calls=args.max_calls)
            extra.extend(shortlist_rows(
                multi, selector=selector, k=args.max_tools,
                force_gold=args.force_gold))
            print("  multicall rows %d -> %d" % (len(multi), len(extra)),
                  flush=True)
        if args.nocall_source:
            no_call = load_nocall_rows(args.nocall_source)
            mixed = context_nocall_rows(rows, no_call, seed=args.seed)
            short = shortlist_rows(mixed, selector=selector,
                                   k=args.max_tools,
                                   force_gold=args.force_gold)
            print("  no-call rows %d -> %d" % (len(mixed), len(short)),
                  flush=True)
            extra.extend(short)
        return rows + extra

    if not args.no_loo:
        for held in sorted({r[0] for r in selector_rows}):
            train_rows = [r for r in selector_rows if r[0] != held]
            dev_rows = [r for r in selector_rows if r[0] == held]
            # one selector that never saw the held-out source
            selector, train_data = fit_selector(train_rows, cache)
            held_data = selector_dataset(dev_rows, cache)
            mu, sd = selector_standardize(train_data, held_data)
            for row in held_data:
                row["Z"] = (row["X"] - mu) / sd
            sel_metrics = (selector_metrics(held_data, selector.w, selector.b)
                           if held_data else {})
            train_mt, _ = load_mt_rows(
                [p for p in sources if Path(p).stem != held],
                selector=selector, k=args.max_tools,
                force_gold=args.force_gold,
                exclude_function_names=exclude, limit=args.limit)
            train_mt = augment(train_mt, selector)
            held_mt, _ = load_mt_rows(
                [p for p in sources if Path(p).stem == held],
                selector=selector, k=args.max_tools,
                force_gold=args.force_gold,
                exclude_function_names=exclude)
            train_ex = build_examples(train_mt, tokenizer, args)
            held_ex = build_examples(held_mt, tokenizer, args)
            print("fold %s | selector top1 %.3f | train %d held %d"
                  % (held, sel_metrics.get("top1", 0.0), len(train_ex),
                     len(held_ex)), flush=True)
            head, history = train_head(train_ex, held_ex, encoder, args,
                                       device, init=args.init)
            report["folds"][held] = {"selector": sel_metrics,
                                     "planner": history[-1] if history else {}}

    # final: selector and head on every source, for the runtime
    selector, _data = fit_selector(selector_rows, cache)
    final_mt, stats = load_mt_rows(
        sources, selector=selector, k=args.max_tools,
        force_gold=args.force_gold, exclude_function_names=exclude,
        limit=args.limit)
    final_mt = augment(final_mt, selector)
    print("final rows %s" % stats, flush=True)
    final_ex = build_examples(final_mt, tokenizer, args)
    head, history = train_head(final_ex, [], encoder, args, device,
                               init=args.init)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # the runtime shortlist loads the selector from an npz next to the head
    selector_out = out.with_suffix(".selector.npz")
    selector.save(selector_out)
    torch.save({"config": head.cfg.__dict__, "state_dict": head.state_dict(),
                "history": history, "args": vars(args),
                "selector_weights": {"w": selector.w.tolist(),
                                     "b": selector.b,
                                     "mean": None if selector.mean is None
                                     else selector.mean.tolist(),
                                     "std": None if selector.std is None
                                     else selector.std.tolist(),
                                     "features": list(FEATURE_NAMES)}},
               out)
    report["final"] = {"rows": stats, "history": history, "out": str(out),
                       "selector": str(selector_out)}
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))
    print("saved", out, "and", selector_out, flush=True)


if __name__ == "__main__":
    main()
