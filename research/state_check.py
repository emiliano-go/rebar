"""Does a rolled-back KV window equal the window a fresh prefill builds?

Every committed byte is a trunk argmax, so a verified stream can only differ from
the plain one if the carried state stops being the state of the committed prefix.
The audit narrowed it to a single round, where a fresh prefill disagreed with the
carried state by 8.8 nats -- far too large to be arithmetic order. So this
compares the tensors themselves: same prefix, one window carried through a chunk
and rolled back, one window built from scratch by a prefill.

Usage:
    python state_check.py --ckpt /data/ornith-byte/runs/qa_mb4.pt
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
def fresh(model, prefix: bytes) -> dict:
    ids = torch.tensor([list(prefix)], dtype=torch.long, device=DEV)
    st: dict = {}
    model(ids, ids_cpu=ids.cpu(), persistent_index=None, state=st, state_out=st)
    return st


@torch.no_grad()
def step(model, st: dict, chunk: bytes) -> dict:
    """One call from `st`; returns the state the call produced."""
    out: dict = {}
    ids = torch.tensor([list(chunk)], dtype=torch.long, device=DEV)
    model(ids, ids_cpu=ids.cpu(), persistent_index=None, state=st, state_out=out)
    return out


def clone_state(st: dict, t: int = None) -> dict:
    return {"wbufs": [(k.clone(), v.clone()) for k, v in st["wbufs"]],
            "bank": None, "read_vec": None, "mems": None,
            "tile_idx": st["tile_idx"],
            "t": st["t"] if t is None else t}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    model, _ck = load_arm(a.ckpt)
    name = X.skill_label("upper")
    row = X.assemble(X.PHRASE["upper"][0] % b"aaaaa", name, b"AAAAA")[0]
    row = row[:row.index(X.MARK_A) + 1]
    rows = []
    base = fresh(model, row)
    chunk = bytes([65 + i for i in range(a.k)])
    for commit in range(0, a.k + 1):
        after = step(model, clone_state(base), chunk)
        drop = a.k - commit
        ref = fresh(model, row + chunk[:commit])
        got_t = int(after["t"]) - drop
        ref_t = int(ref["t"])
        per, lens = [], []
        for i in range(len(after["wbufs"])):
            k, v = after["wbufs"][i]
            k = k[:, :, :k.shape[2] - drop] if drop else k
            rk = ref["wbufs"][i][0]
            lens.append((int(k.shape[2]), int(rk.shape[2])))
            n = min(int(k.shape[2]), int(rk.shape[2]))
            per.append(round(float((k[:, :, -n:] - rk[:, :, -n:]).abs().max()), 6))
        rows.append({"stage": "state", "commit": commit, "drop": drop,
                     "t_carried": got_t, "t_fresh": ref_t,
                     "lens": lens[:2], "max_abs_kv_diff": max(per),
                     "per_layer": per[:4]})
        print(json.dumps(rows[-1]), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
