#!/usr/bin/env python3
"""codeintent_probe: can the 3M intent arm learn code commands?

The production repair decoder is trained to translate messy text into the
canonical commands of the *record* tools.  Code-mode commands (review,
outline, explain, generate, scaffold) are recognised today by deterministic
routing only and are absent from the decoder's CANONICALS grammar, so this
probe asks the narrow question that comes before any grammar work: does the
arm learn the mapping at all, and how many steps does it take?

It writes a code-intent train/val split (canonical targets validated through
core_py/code_commands.py, never hand-asserted), then evaluates a checkpoint
by greedy byte decoding in the training stream format
``[EOT] text \\ntool> target \\n [EOT]``.

The default split is a row shuffle, so a val path also appears in train and
the score mostly measures the path/name priors the arm memorised. Passing
``--holdout-paths`` / ``--holdout-names`` moves every row whose canonical
mentions a held-out item into a separate ``val_held.jsonl`` and keeps those
items out of train entirely: the score on that file is the compositional
one (new paths, same command grammar). ``val.jsonl`` stays the in-distribution
split so the two numbers are comparable.

Usage:
  python codeintent_probe.py build --out /tmp/codeintent --n 400
  python codeintent_probe.py eval --ckpt models/rebar-intent-v3d.pt \
      --val /tmp/codeintent/val.jsonl --general-val /data/ornith-byte/intent/val.jsonl

Torch is needed only for `eval`; run it on a GPU device when the host has one
(this file refuses to start a CPU training/eval job silently: --device is
required and must name a CUDA device unless --allow-cpu is passed).
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)
from core_py import code_commands as cc  # noqa: E402

FILES = ["src/roles.py", "internal/ddl.go", "app/server.py", "tests/test_policy.py",
         "scripts/generate_seo.py", "pkg/reader.rs", "docs/architecture.md"]
NAMES = ["audit_cmd", "reviews_app", "reader", "policy", "wire", "ledger"]
TEMPLATED = ["check", "users", "zone", "parser", "handler"]
RENAMED = ["audit", "reviews", "area", "ledger", "policy"]
TEMPLATES = [
    lambda r: ("review %s" % r.choice(FILES), "review"),
    lambda r: ("outline %s" % r.choice(FILES), "outline"),
    lambda r: ("explain %s" % r.choice(FILES), "explain"),
    lambda r: ("generate %s from %s" % (r.choice(NAMES), r.choice(FILES)), "generate"),
    lambda r: ("generate %s from %s renaming %s to %s" % (
        r.choice(NAMES), r.choice(FILES), r.choice(TEMPLATED),
        r.choice(RENAMED)), "generate"),
    lambda r: ("scaffold %s from %s" % (r.choice(NAMES), r.choice(FILES)),
               "scaffold"),
    lambda r: ("scaffold %s from %s renaming %s to %s" % (
        r.choice(NAMES), r.choice(FILES), r.choice(TEMPLATED),
        r.choice(RENAMED)), "scaffold"),
]
SYNONYM = {
    "review": ["look over", "check", "go through", "audit", "inspect"],
    "outline": ["map out", "summarize the structure of", "outline"],
    "explain": ["walk me through", "explain", "describe"],
    "generate": ["stamp", "generate", "create"],
    "scaffold": ["scaffold", "bootstrap", "set up"],
}
FILLERS = ["", "please ", "hey ", "can you ", "i need you to ", "quickly "]


def validate(canonical, kind):
    fn = {"review": cc.review_command, "outline": cc.outline_command,
          "explain": cc.outline_command, "generate": cc.generate_command,
          "scaffold": cc.scaffold_command}[kind]
    return fn(canonical) is not None or (kind == "review" and canonical.split()[0] == "lint")


def messy(r, canonical, kind):
    verb, rest = canonical.split(" ", 1)
    choice = r.random()
    if choice < 0.35:
        verb = r.choice(SYNONYM[kind])
    elif choice < 0.55 and len(rest) > 4:
        i = r.randrange(1, len(rest) - 1)
        rest = rest[:i] + rest[i + 1:]          # one dropped byte
    elif choice < 0.75:
        i = r.randrange(1, len(rest) - 1)
        rest = rest[:i] + rest[i] + rest[i:]     # one doubled byte
    text = r.choice(FILLERS) + verb + " " + rest
    return text.strip()


def mentions(canonical, items):
    return any(item in canonical for item in items)


def cmd_build(a):
    r = random.Random(a.seed)
    rows = []
    seen = set()
    while len(rows) < a.n:
        canonical, kind = r.choice(TEMPLATES)(r)
        if not validate(canonical, kind):
            continue
        text = messy(r, canonical, kind)
        if (text, canonical) in seen:
            continue
        seen.add((text, canonical))
        rows.append({"text": text, "target": canonical, "kind": kind})
    r.shuffle(rows)
    holdout = [x for x in (a.holdout_paths.split(",") if a.holdout_paths else [])
               if x] + [x for x in (a.holdout_names.split(",") if a.holdout_names else [])
                        if x]
    if holdout:
        held = [row for row in rows if mentions(row["target"], holdout)]
        free = [row for row in rows if not mentions(row["target"], holdout)]
    else:
        held = []
        free = rows
    cut = max(1, int(len(free) * (1.0 - a.val_frac)))
    parts = [("train.jsonl", free[:cut]), ("val.jsonl", free[cut:])]
    if held:
        parts.append(("val_held.jsonl", held))
    os.makedirs(a.out, exist_ok=True)
    for name, part in parts:
        with open(os.path.join(a.out, name), "w") as fh:
            for row in part:
                fh.write(json.dumps(row) + "\n")
    kinds = {}
    for row in rows:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    held_kinds = {}
    for row in held:
        held_kinds[row["kind"]] = held_kinds.get(row["kind"], 0) + 1
    print("wrote %s to %s  kinds=%s  held=%s"
          % (", ".join("%s:%d" % (name, len(part)) for name, part in parts),
             a.out, kinds, held_kinds or "none"))


def load_rows(path, limit=None):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    return rows[:limit] if limit else rows


def device_of(a):
    import torch
    if a.device.startswith("cuda") and torch.cuda.is_available():
        return a.device
    if a.allow_cpu:
        return "cpu"
    raise SystemExit("refusing a CPU torch job: pass --device cuda:0 (or --allow-cpu)")


def cmd_eval(a):
    import torch
    dev = device_of(a)
    sys.path.insert(0, os.path.join(ROOT, "model"))
    from constants import EOT
    from loader import load_arm
    model, _ck = load_arm(a.ckpt)
    model = model.to(dev).eval()
    val = load_rows(a.val)
    if a.general_val and os.path.exists(a.general_val):
        val = val + [dict(r, kind="general") for r in load_rows(a.general_val, a.general_n)]
    hit = {"code": 0, "general": 0}
    tot = {"code": 0, "general": 0}
    examples = []
    with torch.no_grad():
        for row in val:
            prompt = [EOT] + list(row["text"].encode("utf-8")) + list(b"\ntool> ")
            ids = torch.tensor([prompt], device=dev, dtype=torch.long)
            out = []
            for _ in range(a.max_new):
                logits = model(ids)
                logits = logits[0] if isinstance(logits, tuple) else logits
                nxt = int(logits[0, -1].argmax())
                if nxt == EOT or nxt == 10:
                    break
                out.append(nxt)
                ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], dim=1)
            pred = bytes(b for b in out if b < 256).decode("utf-8", "replace")
            kind = "general" if row.get("kind") == "general" else "code"
            tot[kind] += 1
            ok = pred.strip() == row["target"].strip()
            hit[kind] += ok
            if len(examples) < a.show:
                examples.append((row["text"], row["target"], pred, ok))
    for kind in ("code", "general"):
        if tot[kind]:
            print("%-8s exact %d/%d = %.3f" % (kind, hit[kind], tot[kind], hit[kind] / tot[kind]))
    for text, target, pred, ok in examples:
        print("  %s %r -> %r (want %r)" % ("ok " if ok else "no ", text, pred, target))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default="/data/agent-work/tmp/codeintent")
    b.add_argument("--n", type=int, default=400)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--val-frac", type=float, default=0.2,
                   help="share of non-held rows written to val.jsonl")
    b.add_argument("--holdout-paths", default="",
                   help="comma list of paths kept out of train; rows that "
                        "mention one go to val_held.jsonl")
    b.add_argument("--holdout-names", default="",
                   help="comma list of names kept out of train")
    b.set_defaults(fn=cmd_build)
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default=os.path.join(ROOT, "models", "rebar-intent-v3d.pt"))
    e.add_argument("--val", default="/data/agent-work/tmp/codeintent/val.jsonl")
    e.add_argument("--general-val", default="")
    e.add_argument("--general-n", type=int, default=100)
    e.add_argument("--device", default="cuda:0")
    e.add_argument("--allow-cpu", action="store_true")
    e.add_argument("--max-new", type=int, default=120,
                   help="scaffold targets run past 40 bytes; the old default "
                        "truncated them and scored every one wrong")
    e.add_argument("--show", type=int, default=8)
    e.set_defaults(fn=cmd_eval)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
