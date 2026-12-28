"""Joint fine-tuning of the reasoner's shared e5 encoder with both word heads.

One encoder (fine-tuned), two WordHeads (extractor: tags + value types; planner: tags). Training
alternates batches between the two tasks; each step backpropagates only that task's loss, so the
encoder sees both label sets and the heads never see each other's labels. Heads use the same
architecture as the frozen checkpoints (GRU context, layers -1,-5,-9, width 256).

Writes a directory that model/reader_heads.load() reads directly:
    encoder.pt, extractor_head.pt, planner_head.pt
Calibration is not done here: run training/reasoner/eval_reader.py --mode joint --write-calibration.

Run on GPU: .venv/bin/python training/reasoner/train_joint.py --out models/reasoner_heads/joint
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_extract as ex_mod  # noqa: E402
import train_plan as pl_mod  # noqa: E402
from common import (DATA, ENCODER, EXTRACT_TAGS, MODELS, PLAN_TAGS, VALUE_TYPES,  # noqa: E402
                    SharedEncoder, WordHead, batches, encode, head_params, read_jsonl)


def interleave(a: list, b: list) -> list[tuple[str, list]]:
    """Alternates extractor and planner batches; the longer task's tail runs at the end."""
    out, i, j = [], 0, 0
    while i < len(a) or j < len(b):
        if i < len(a):
            out.append(("extract", a[i]))
            i += 1
        if j < len(b):
            out.append(("plan", b[j]))
            j += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=3e-3)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--context", choices=("mlp", "gru"), default="gru")
    ap.add_argument("--layers", default="-1,-5,-9")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(MODELS / "joint"))
    args = ap.parse_args()
    layers = tuple(int(x) for x in args.layers.split(","))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device}", flush=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    tok = AutoTokenizer.from_pretrained(ENCODER, local_files_only=True)
    encoder = SharedEncoder(ENCODER, device=str(device), layers=layers, trainable=True)
    encoder.enc.train()
    ex_head = WordHead(encoder.feature_dim, len(EXTRACT_TAGS), len(VALUE_TYPES),
                       width=args.width, context=args.context).to(device)
    pl_head = WordHead(encoder.feature_dim, len(PLAN_TAGS), 0, width=args.width,
                       context=args.context).to(device)
    print(f"encoder params {sum(p.numel() for p in encoder.enc.parameters())} "
          f"extract head {head_params(ex_head)} plan head {head_params(pl_head)}", flush=True)

    ex_train = read_jsonl(DATA / "extract_train.jsonl")
    pl_train = read_jsonl(DATA / "plan_train.jsonl")
    print(f"extract train {len(ex_train)} plan train {len(pl_train)}", flush=True)

    groups = [{"params": encoder.enc.parameters(), "lr": args.lr_enc},
              {"params": ex_head.parameters(), "lr": args.lr_head},
              {"params": pl_head.parameters(), "lr": args.lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = (len(ex_train) + args.batch - 1) // args.batch + \
        (len(pl_train) + args.batch - 1) // args.batch
    total_steps = args.epochs * steps_per_epoch
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)
    params = [p for g in groups for p in g["params"]]

    t0 = time.time()
    for ep in range(args.epochs):
        sums = {"extract": 0.0, "plan": 0.0}
        counts = {"extract": 0, "plan": 0}
        ex_batches = batches(ex_train, args.batch, True, rng)
        pl_batches = batches(pl_train, args.batch, True, rng)
        ex_head.train()
        pl_head.train()
        for task, chunk in interleave(ex_batches, pl_batches):
            words = [r["words"] for r in chunk]
            enc, wi = encode(tok, words)
            labels = torch.full(wi.shape, -100, dtype=torch.long)
            type_labels = torch.full(wi.shape, -100, dtype=torch.long)
            for b, r in enumerate(chunk):
                if task == "extract":
                    tags, types = ex_mod.label_fn(r)
                else:
                    tags, types = pl_mod.label_fn(r)
                for w, t in enumerate(tags):
                    if wi[b, w] >= 0:
                        labels[b, w] = t
                if types is not None:
                    for w, t in enumerate(types):
                        if wi[b, w] >= 0:
                            type_labels[b, w] = t
            feats = encoder.word_features(enc["input_ids"].to(device),
                                          enc["attention_mask"].to(device), wi.to(device))
            lengths = (wi >= 0).sum(1)
            if task == "extract":
                tag_logits, type_logits = ex_head(feats, lengths)
            else:
                tag_logits, type_logits = pl_head(feats, lengths)
            loss = F.cross_entropy(tag_logits.reshape(-1, tag_logits.size(-1)),
                                   labels.to(device).reshape(-1), ignore_index=-100)
            if type_logits is not None and (type_labels != -100).any():
                loss = loss + F.cross_entropy(
                    type_logits.reshape(-1, type_logits.size(-1)),
                    type_labels.to(device).reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            sums[task] += loss.item()
            counts[task] += 1
        print(f"epoch {ep + 1}/{args.epochs} "
              f"extract loss {sums['extract'] / max(counts['extract'], 1):.4f} "
              f"plan loss {sums['plan'] / max(counts['plan'], 1):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    encoder.enc.eval()
    ex_head.eval()
    pl_head.eval()
    # the encoder state is saved in full (it differs from the HF base weights)
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in encoder.enc.state_dict().items()},
                "encoder": ENCODER, "layers": list(layers)}, out / "encoder.pt")
    for name, head, tags, vtypes in (("extractor", ex_head, EXTRACT_TAGS, VALUE_TYPES),
                                     ("planner", pl_head, PLAN_TAGS, [])):
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
                    "tags": tags, "value_types": vtypes, "encoder": ENCODER,
                    "hidden": encoder.feature_dim, "width": args.width,
                    "context": args.context, "layers": list(layers)},
                   out / f"{name}_head.pt")
    print(f"saved to {out}", flush=True)


if __name__ == "__main__":
    main()
