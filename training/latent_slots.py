#!/usr/bin/env python3
"""Supervised latent slots on the proof/plan composition split.

Each example is [EOT] prompt TOOL_PREFIX [T slots] target [newline EOT].
The slots are learned continuous vectors; their hidden states are supervised
by a 1000-way head against the proof/plan trace steps, while the target bytes
still get ordinary cross entropy.  The explicit-trace arm puts the same trace
tokens into the body as text and scores the final answer after "=>".
"""
import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "model") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "model"))

import train_intent as T  # noqa: E402
import eval_composition as E  # noqa: E402
import eval_intent  # noqa: E402
from intent_build import EOT, TOOL_PREFIX  # noqa: E402

SEQ = 512
SLOT_VOCAB = 1000
AUX_WEIGHT = 0.1
MAX_NEW = 64
MAX_NEW_TRACE = 96


def parse_arms(text):
    """'slots2,slots4,slots8,trace' -> [('slots',2), ...] in input order."""
    out = []
    for raw in text.split(","):
        raw = raw.strip()
        if not raw:
            continue
        if raw == "trace":
            out.append(("trace", 0))
        elif raw.startswith("slots") and raw[5:].isdigit():
            n = int(raw[5:])
            if not 1 <= n <= 16:
                raise ValueError("slot count must be in 1..16, got %r" % n)
            out.append(("slots", n))
        else:
            raise ValueError("unknown arm %r" % raw)
    if not out:
        raise ValueError("at least one arm is required")
    return out


def load_rows(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def trace_text(row):
    return " ".join(row.get("steps") or []) + " => "


def target_indices(row, slots):
    """The intermediate token id for every slot (last step repeated if short)."""
    steps = []
    for token in row.get("steps") or []:
        if len(token) == 5 and token[2:].isdigit():
            steps.append(int(token[2:]))
    if not steps:
        steps = [0]
    if len(steps) < slots:
        steps += [steps[-1]] * (slots - len(steps))
    return steps[:slots]


def example(row, arm, slots, seq):
    """Build one padded training example, or None when it cannot fit."""
    prompt = E.prompt_of(row)
    prefix = [EOT] + list(prompt.encode("utf-8")) + list(TOOL_PREFIX)
    if arm == "trace":
        body = list((trace_text(row) + row.get("target", "")).encode("utf-8"))
        n_slots = 0
    else:
        body = list(row.get("target", "").encode("utf-8"))
        n_slots = slots
    ids = prefix + [0] * n_slots + body + [10, EOT]
    if len(ids) > seq:
        return None
    start = len(prefix)
    zeros = start + n_slots - 1
    mask = [0] * zeros + [1] * (len(body) + 2)
    ids = ids + [EOT] * (seq - len(ids))
    mask = mask + [0] * (seq - 1 - len(mask))
    return {
        "ids": ids,
        "mask": mask,
        "start": start,
        "targets": target_indices(row, n_slots) if n_slots else [],
    }


def deterministic(seed):
    torch.manual_seed(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def arm_model(base, dev, window):
    model, _ck, _kw, _pidx = T.load_model(base, dev)
    T.set_geometry(model, window, window, 64)
    return model


def save_arm(path, model, arm, slots, head, args):
    state = {
        "model": model.state_dict(),
        "arm": arm,
        "T": slots,
        "steps": args.steps,
        "base": args.base,
        "seed": args.seed,
    }
    if arm != "trace":
        state["slots"] = head["slots"]
        state["head"] = head["head"]
    torch.save(state, path)


def train_arm(args, arm, slots, rows):
    deterministic(args.seed)
    model = arm_model(args.base, args.device, args.window)
    model.train()
    examples = [x for x in (example(row, arm, slots, args.seq) for row in rows) if x]
    if not examples:
        raise RuntimeError("no training examples fit seq=%d" % args.seq)
    dev = args.device
    slots_p = None
    head = None
    if arm == "trace":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    else:
        slots_p = nn.Parameter(torch.randn(slots, model.d, device=dev) * 0.02)
        head = nn.Linear(model.d, SLOT_VOCAB).to(dev)
        opt = torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": args.lr},
             {"params": [slots_p], "lr": args.slot_lr, "weight_decay": 0.0},
             {"params": list(head.parameters()), "lr": args.slot_lr,
              "weight_decay": 0.0}],
            lr=args.lr)
    captured = {}

    def hook(_mod, _inp, out):
        captured["h"] = out

    handle = model.norm.register_forward_hook(hook)
    rng = random.Random(args.seed + 1)
    order = []
    t0 = time.time()
    try:
        for step in range(1, args.steps + 1):
            if len(order) < args.batch:
                order.extend(rng.sample(range(len(examples)), len(examples)))
            picked = [examples[i] for i in order[:args.batch]]
            order = order[args.batch:]
            ids = torch.tensor([b["ids"] for b in picked], device=dev)
            mask = torch.tensor([b["mask"] for b in picked], device=dev)
            if arm == "trace":
                logits, _ = model(ids, ids_cpu=ids.cpu())
                loss = T.masked_loss(logits, ids, mask)
                aux = torch.zeros((), device=dev)
            else:
                starts = [b["start"] for b in picked]
                embs = []
                for bi, start in enumerate(starts):
                    e = model.emb(ids[bi])
                    embs.append(torch.cat([e[:start], slots_p, e[start + slots:]], 0))
                logits, _ = model(ids, ids_cpu=ids.cpu(),
                                  emb_override=torch.stack(embs, 0))
                loss = T.masked_loss(logits, ids, mask)
                h = captured.get("h")
                if h is None:
                    raise RuntimeError("norm hook did not capture a hidden state")
                pos = torch.tensor(
                    [[start + j for j in range(slots)] for start in starts],
                    device=dev)
                slot_h = h[torch.arange(len(picked), device=dev)[:, None], pos]
                targets = torch.tensor([b["targets"] for b in picked], device=dev)
                aux = F.cross_entropy(head(slot_h).reshape(-1, SLOT_VOCAB),
                                      targets.reshape(-1))
                loss = loss + args.aux_weight * aux
            opt.zero_grad()
            loss.backward()
            grads = list(model.parameters())
            if slots_p is not None:
                grads.append(slots_p)
            if head is not None:
                grads.extend(head.parameters())
            torch.nn.utils.clip_grad_norm_(grads, 1.0)
            opt.step()
            if step % 25 == 0 or step == args.steps:
                print("%s step %d/%d total %.4f aux %.4f (%.1fs)"
                      % (arm, step, args.steps, float(loss.detach()),
                         float(aux.detach()),
                         time.time() - t0), flush=True)
            if args.save_every and step % args.save_every == 0:
                head_state = None if head is None else {
                    "slots": slots_p.detach().cpu(),
                    "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                }
                save_arm(args.out + "-step%d.pt" % step, model, arm, slots,
                         head_state, args)
    finally:
        handle.remove()
    head_state = None if head is None else {
        "slots": slots_p.detach().cpu(),
        "head": {k: v.detach().cpu() for k, v in head.state_dict().items()},
    }
    save_arm(args.out + ".pt", model, arm, slots, head_state, args)
    return {"arm": arm, "T": slots, "examples": len(examples),
            "steps": args.steps, "seconds": round(time.time() - t0, 2),
            "params": sum(p.numel() for p in model.parameters())
            + (0 if slots_p is None else slots_p.numel()
               + sum(p.numel() for p in head.parameters()))}


def load_arm(args, path):
    model = arm_model(args.base, args.device, args.window)
    state = torch.load(path, map_location=args.device, weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    slots = None
    if state.get("arm") != "trace":
        slots = state["slots"].to(args.device)
    return model, state.get("arm"), int(state.get("T") or 0), slots


def decode_slots(model, slots, prompt, dev, max_new):
    prefix = [EOT] + list(prompt.encode("utf-8")) + list(TOOL_PREFIX)
    t = slots.shape[0]
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            ids = torch.tensor([prefix + [0] * t + out], device=dev, dtype=torch.long)
            pre = len(prefix)
            emb = torch.cat([
                model.emb(ids[:, :pre]),
                slots.view(1, t, model.d).expand(1, t, model.d),
                model.emb(ids[:, pre + t:]),
            ], dim=1)
            logits, _ = model(ids, ids_cpu=ids.cpu(), emb_override=emb)
            nxt = int(logits[0, -1].argmax())
            if nxt == EOT or nxt == 10 or nxt >= 256:
                break
            out.append(nxt)
    return bytes(out).decode("utf-8", "replace")


def decode_trace(model, prompt, dev, max_new):
    raw = eval_intent.decode(model, prompt, dev, max_new, None)
    if " => " in raw:
        return raw.rsplit(" => ", 1)[1]
    return ""


def evaluate_arm(args, arm, slots, rows):
    model, _arm, _t, slot_p = load_arm(args, args.ckpt)
    dev = args.device
    t0 = time.time()
    if arm == "trace":
        def predict(_row, prompt):
            return decode_trace(model, prompt, dev, MAX_NEW_TRACE)
    else:
        def predict(_row, prompt):
            return decode_slots(model, slot_p, prompt, dev, MAX_NEW)
    with torch.no_grad():
        results = E.evaluate(rows, predict, budget=0, window=args.window)
    summary = E.summarize(results)
    return {
        "arm": arm,
        "T": slots,
        "limit": len(rows),
        "seconds": round(time.time() - t0, 2),
        "summary": summary,
        "detail": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=["train", "eval"], default="train")
    ap.add_argument("--arms", default="slots2,slots4,slots8,trace")
    ap.add_argument("--base",
                    default=".cache/composition/baseline-proofplan-edge-big.pt")
    ap.add_argument("--train-data",
                    default=".cache/composition/short-v3-big/train.jsonl")
    ap.add_argument("--eval-data",
                    default=".cache/composition/calib-edge-v3-100.jsonl")
    ap.add_argument("--out-dir", default=".cache/slots")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=SEQ)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--slot-lr", type=float, default=1e-3,
                    dest="slot_lr")
    ap.add_argument("--aux-weight", type=float, default=AUX_WEIGHT,
                    dest="aux_weight")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=100, dest="save_every")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    arms = parse_arms(args.arms)
    os.makedirs(args.out_dir, exist_ok=True)
    if args.mode == "train":
        rows = load_rows(args.train_data, args.limit)
        summary = []
        for arm, slots in arms:
            args.out = os.path.join(args.out_dir, "%s" % (arm if arm == "trace"
                                                         else "slots%d" % slots))
            info = train_arm(args, arm, slots, rows)
            summary.append(info)
            print("TRAINED", info, flush=True)
        with open(os.path.join(args.out_dir, "train-summary.json"), "w") as h:
            json.dump(summary, h, indent=1)
        return 0
    if not args.ckpt:
        ap.error("--mode eval needs --ckpt")
    rows = load_rows(args.eval_data, args.limit)
    reports = []
    template = args.ckpt
    for arm, slots in arms:
        ckpt = template.replace("{arm}", arm if arm == "trace"
                                else "slots%d" % slots)
        args.ckpt = ckpt
        report = evaluate_arm(args, arm, slots, rows)
        path = os.path.join(args.out_dir, "eval-%s.json" % (arm if arm == "trace"
                                                           else "slots%d" % slots))
        with open(path, "w") as h:
            json.dump(report, h, indent=1)
        print("EVAL %s %.1f%% (n=%d, %.1fs) -> %s"
              % (arm if arm == "trace" else "slots%d" % slots,
                 report["summary"]["exact_pct"], report["summary"]["n"],
                 report["seconds"], path), flush=True)
        reports.append({"arm": arm, "T": slots, "summary": report["summary"]})
    with open(os.path.join(args.out_dir, "eval-summary.json"), "w") as h:
        json.dump(reports, h, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
