#!/usr/bin/env python3
"""Collect frozen hidden states of the real Rebar 3.08M arm for the pointer
probe.

For a deterministic sample of official BFCL rows, the turn is run through the
shipped 3.08M arm (torch CPU, no training) and the final normed hidden states
(B, T, 128) are saved with, for every gold argument that has a literal span
alternative, the byte span of that alternative.

The prompt is the user turn alone: the pointer head's query comes from the
argument's own name/type/description embedding, not from a suffix, so one
forward per row serves every argument of that row.

Run with the CPU torch env:
  PYTHONPATH=$PWD/model /data/agent-work/tmp/torchenv/bin/python pointer_data.py
"""
import json
import os
import re
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, os.path.join(ROOT, "model"))
sys.path.insert(0, HERE)

from loader import load_arm  # noqa: E402
from arms import SHIPPED_INTENT_CKPT  # noqa: E402
import span_study as S  # noqa: E402

DATA = os.environ.get("BFCL_OFFICIAL_DATA", (
    "/data/agent-work/bfcl-venv/lib/python3.14/site-packages/bfcl_eval/data"))
#: rows sampled per category: every SAMPLE_EVERY-th official row
SAMPLE_EVERY = int(os.environ.get("SAMPLE_EVERY", "8"))
CATS = ["simple", "multiple", "parallel"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def word_spans(text):
    return [(m.start(), m.end(), m.group()) for m in re.finditer(r"\S+", text)]


def find_span(text, value):
    """Byte span of the first literal occurrence of value, or None."""
    if not isinstance(value, str) or not value:
        return None
    i = text.find(value)
    if i >= 0:
        return (i, i + len(value))
    return None


def main():
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))
    model, ck = load_arm(SHIPPED_INTENT_CKPT)
    model.eval()
    meta, states = [], []
    for cat in CATS:
        qpath = os.path.join(DATA, "BFCL_v3_%s.json" % cat)
        apath = os.path.join(DATA, "possible_answer", "BFCL_v3_%s.json" % cat)
        if not (os.path.exists(qpath) and os.path.exists(apath)):
            continue
        insts = load(qpath)
        answers = {d["id"]: d["ground_truth"] for d in load(apath)}
        for idx in range(0, len(insts), SAMPLE_EVERY):
            inst = insts[idx]
            gold = answers.get(inst["id"])
            if not gold:
                continue
            text = S.turn_text(inst)
            ids = torch.tensor([[256] + list(text.encode("utf-8"))])
            with torch.no_grad():
                h = model(ids, return_hidden=True)[2][0].float().numpy()
            # h[0] is the BOS position; byte i of the turn is h[i+1]
            args = []
            specs = {f["name"]: f for f in inst["function"]}
            for g in gold:
                for fn, fn_args in g.items():
                    spec = specs.get(fn) or {}
                    for arg, raw in fn_args.items():
                        prop = S.prop_of(spec, arg)
                        best = None
                        for a in S.alts(raw, prop):
                            sp = find_span(text, a) if isinstance(a, str) else None
                            if sp:
                                best = (sp, a)
                                break
                        if best is None:
                            continue
                        (a, b), val = best
                        args.append({"fn": fn, "arg": arg,
                                     "type": S.declared(prop),
                                     "desc": str(prop.get("description") or ""),
                                     "start": a, "end": b, "value": val})
            if not args:
                continue
            meta.append({"id": inst["id"], "category": cat, "text": text,
                         "len": len(text), "args": args})
            states.append(h[1:len(text) + 1].astype(np.float16))
            print("%-10s %-18s turn=%4d args=%2d" % (cat, inst["id"],
                                                    len(text), len(args)),
                  flush=True)
    out = os.path.join(HERE, "results", "pointer-data.npz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, meta=json.dumps(meta),
                        **{"h%03d" % i: s for i, s in enumerate(states)})
    print("wrote", out, "rows", len(states),
          "args", sum(len(m["args"]) for m in meta))


if __name__ == "__main__":
    main()
