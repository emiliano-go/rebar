#!/usr/bin/env python3
"""Independent audit of the Rebar-Memory 50M PLE-only result and memory subsystem.

Read-only over the main-checkout prototype; no heavy training.
"""
import glob
import json
import os
import sys

import numpy as np
import torch

PROTO = "/home/eclipse/Documents/GitHub/rebar/research/prototypes/memory-100m"
CORPUS = "/data/agent-work/wt-super-transformers/research/prototypes/super-transformers/data/text"
sys.path.insert(0, PROTO)
from memlib import MemoryLM, build_counts, load_corpus  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_results.json")


def main():
    res = {}
    # 1. inertness of the per-order PLE embedding tables
    data = load_corpus(sorted(glob.glob(os.path.join(CORPUS, "*.txt"))), limit=1_000_000)
    cut = int(len(data) * 0.9)
    tables = build_counts(data[:cut], ns=(2, 3), order=1 << 12, topj=8)
    m = MemoryLM(d=32, layers=2, heads=2, ctx=16, mem_kind="ple", ns=(2, 3),
                 order=1 << 12, d_e=8, tables=tables, gate_scalar=True)
    m.eval()
    ids = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        a = m(ids)
        before = {k: v.clone() for k, v in m.ple.state_dict().items()}
        for p in m.ple.parameters():
            p.normal_(0, 1)
        b = m(ids)
        after = m.ple.state_dict()
    res["ple_table_inert"] = {
        "max_logit_diff": float((a - b).abs().max()),
        "changed_rows": int(sum((before[k] != after[k]).sum() for k in before)),
        "table_params": m.table_params(),
        "table_bytes": m.table_bytes(),
        "ple_used_in_forward": bool(float((a - b).abs().max()) > 0),
    }
    # 2. hash collisions at the order used by the 50M run
    train = data[:cut]
    res["collisions"] = {}
    for order in (1 << 16, 1 << 20):
        entry = {}
        for n in (2, 3):
            raw = set()
            arr = train.astype(np.int64)
            for i in range(len(arr) - n):
                raw.add(tuple(arr[i:i + n]))
            hashed = set()
            for g in raw:
                h = 0
                for b in g:
                    h = (h * 131 + int(b)) & (order - 1)
                hashed.add(h)
            entry[n] = {"unique_ngrams": len(raw), "unique_hashes": len(hashed),
                        "collision_fraction": 1 - len(hashed) / len(raw)}
        res["collisions"][order] = entry
    # 3. protocol: 50M arms
    arms = {}
    for arm in ("ple", "dense", "dense2x"):
        rows = []
        for p in sorted(glob.glob(os.path.join(PROTO, "results", "train_%s_s*_s50.json" % arm))):
            d = json.load(open(p))
            rows.append({"seed": d["seed"], "bpc": d.get("bpc"),
                         "active": d["active_params"], "table_bytes": d["table_bytes"],
                         "flops": d["flops_step"], "steps": d["steps"],
                         "batch": d["batch"], "ctx": d["ctx"],
                         "tokens": d["steps"] * d["batch"] * d["ctx"]})
        bpcs = [r["bpc"] for r in rows if r["bpc"] is not None]
        arms[arm] = {"seeds": [r["seed"] for r in rows], "bpc": bpcs,
                     "n": len(bpcs),
                     "mean": float(np.mean(bpcs)) if bpcs else None,
                     "sd": float(np.std(bpcs, ddof=1)) if len(bpcs) > 1 else None,
                     "active": rows[0]["active"] if rows else None,
                     "table_bytes": rows[0]["table_bytes"] if rows else None,
                     "flops": rows[0]["flops"] if rows else None,
                     "tokens_per_seed": rows[0]["tokens"] if rows else None}
    res["arms"] = arms
    if arms["ple"]["mean"] and arms["dense"]["mean"]:
        res["ple_vs_dense_pct"] = (arms["dense"]["mean"] - arms["ple"]["mean"]) / arms["dense"]["mean"] * 100
        res["tokens_per_active_param"] = arms["ple"]["tokens_per_seed"] / arms["ple"]["active"]
        res["chinchilla_shortfall"] = 20 / res["tokens_per_active_param"]
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
