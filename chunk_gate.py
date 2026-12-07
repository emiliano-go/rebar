"""Does a k-byte chunk reproduce k single-byte steps?

Everything in faststream assumes it does. A carried window that is stepped one
byte at a time is the path §114's gate validated; a carried window that is fed a
chunk of k bytes at once is a different path, and it is the one every multi-byte
scheme uses, because the point is one call per k bytes. If the two disagree, the
chunk's causal mask over the concatenated carried keys is wrong, the drafts are
being verified against a computation that saw its own future, and every
multi-byte number measured so far is measuring that bug.

The test is exact: prime the same row to the same position, then
  - sequential: call with one byte, four times, keeping the logits at each step
  - chunk: one call with those same four bytes
and compare the argmax and the logit vector at each of the four positions.

Usage:
    python chunk_gate.py --ckpt /data/ornith-byte/runs/qa_mb4.pt --n 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xtalk as X                      # noqa: E402
from xtalk_serve import load_arm        # noqa: E402

DEV = "cuda"


@torch.no_grad()
def prime(model, row: bytes) -> dict:
    ids = torch.tensor([list(row)], dtype=torch.long, device=DEV)
    st: dict = {}
    model(ids, ids_cpu=ids.cpu(), persistent_index=None, state=st, state_out=st)
    return st


@torch.no_grad()
def copy_state(st: dict) -> dict:
    return {"wbufs": [(k.clone(), v.clone()) for k, v in st["wbufs"]],
            "bank": None, "read_vec": None, "mems": None,
            "tile_idx": st["tile_idx"], "t": st["t"]}


@torch.no_grad()
def sequential(model, st: dict, chunk: list) -> list:
    out = []
    for b in chunk:
        ids = torch.tensor([[b]], dtype=torch.long, device=DEV)
        lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=None,
                      state=st, state_out=st)
        out.append(lg[0, 0].float())
    return out


@torch.no_grad()
def together(model, st: dict, chunk: list) -> list:
    ids = torch.tensor([chunk], dtype=torch.long, device=DEV)
    lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=None,
                  state=st, state_out=st)
    return [lg[0, j].float() for j in range(len(chunk))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", default="2,4,8")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out")
    a = ap.parse_args()
    model, ck = load_arm(a.ckpt)
    name = X.skill_label("upper")
    row = X.assemble(X.PHRASE["upper"][0] % b"aaaaa", name, b"AAAAA")[0]
    row = row[:row.index(X.MARK_A) + 1]
    rows = []
    for k in [int(x) for x in str(a.k).split(",") if x.strip()]:
        # four different byte patterns, so one lucky pattern cannot carry it
        for tag, chunk in (("letters", [65 + i for i in range(k)]),
                           ("digits", [48 + (i % 10) for i in range(k)]),
                           ("repeat", [65] * k)):
            s1 = prime(model, row)
            s2 = copy_state(s1)
            seq = sequential(model, s1, chunk)
            tog = together(model, s2, chunk)
            agree = sum(int(x.argmax() == y.argmax()) for x, y in zip(seq, tog))
            worst = max(float((x - y).abs().max()) for x, y in zip(seq, tog))
            rows.append({"stage": "gate", "k": k, "pattern": tag,
                         "argmax_agree": agree, "of": k,
                         "max_abs_logit_diff": round(worst, 5)})
            print(json.dumps(rows[-1]), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
