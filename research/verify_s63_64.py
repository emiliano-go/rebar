"""Assert every number quoted in report sections 63 and 64.

Section 63 is the init table, section 64 the corpus counts. Both are cheap to
recheck; if a number here drifts, the prose is wrong.

Run:  REBAR_DEV=cpu python verify_s63_64.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v6 import Rebar6  # noqa: E402
from runv4 import ARMS  # noqa: E402
from runwide import ARM_OVERRIDES  # noqa: E402

FAIL = []


def check(name, got, want, tol=0.0):
    ok = abs(got - want) <= tol if tol else got == want
    print(("PASS " if ok else "FAIL ") + f"{name}: got {got!r} want {want!r} tol {tol}")
    if not ok:
        FAIL.append(name)


def init_stats(emb_std):
    kw = dict(ARMS["full"])
    kw.update(ARM_OVERRIDES["lean"])
    torch.manual_seed(0)
    m = Rebar6(d=256, layers=8, heads=8, tile=1024, **kw).eval()
    if emb_std:
        torch.nn.init.normal_(m.emb.weight, std=emb_std)
    ids = torch.randint(0, 256, (2, 128))
    with torch.no_grad():
        lg = m(ids, ids_cpu=ids, persistent_index=None)[0].float()
    ce = float(F.cross_entropy(lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1)))
    return float(lg.std()), ce


def main():
    # --- section 63: the init table
    check("ln(260)", round(math.log(260), 3), 5.561)
    ls, ce = init_stats(0.0)
    print(f"  torch default: logit std {ls:.2f} ce {ce:.3f}")
    check("default logit std", round(ls, 2), 21.76, 0.15)
    check("default ce", round(ce, 2), 238.56, 0.30)
    ls, ce = init_stats(0.05)
    print(f"  std 0.05: logit std {ls:.2f} ce {ce:.3f}")
    check("std0.05 logit std", round(ls, 2), 0.79, 0.05)
    check("std0.05 ce", round(ce, 2), 5.86, 0.05)
    ls, ce = init_stats(0.02)
    print(f"  std 0.02: logit std {ls:.2f} ce {ce:.3f}")
    check("std0.02 logit std", round(ls, 2), 0.31, 0.03)
    check("std0.02 ce", round(ce, 2), 5.60, 0.05)
    check("238.56 / 5.561", round(238.56 / 5.561, 1), 42.9, 0.05)
    check("0.79 / 5.561", round(5.86 / 5.561, 2), 1.05, 0.01)
    check("5.60 / 5.561", round(5.60 / 5.561, 2), 1.01, 0.01)

    ck = torch.load("/data/ornith-byte/runs/final_ts.pt", map_location="cpu",
                    weights_only=False)
    sd = ck.get("model", ck)
    std = float(sd["emb.weight"].std())
    print(f"  final_ts emb std {std:.4f}")
    check("final_ts emb std", round(std, 3), 0.934, 0.002)

    # --- section 64: the corpus
    txt = Path("/data/ornith-byte/text/code-train.txt")
    check("code-train.txt bytes", txt.stat().st_size, 117_733_187)
    m = json.loads(Path("/data/ornith-byte/plain/code-train/manifest.json").read_text())
    check("shards", m["n_shards"], 30)
    check("symbol positions", m["n_positions"], 117_631_400)
    check("byte count", m["counts"]["byte"], 117_602_512)
    check("train docs (eot)", m["counts"]["eot"], 14_444)
    check("117.6 MB stated", round(117_602_512 / 1e6, 1), 117.6, 0.05)
    v = json.loads(Path("/data/ornith-byte/plain/code-val/manifest.json").read_text())
    check("val bytes", v["counts"]["byte"], 2_450_009)
    check("val docs", v["counts"]["eot"], 293)
    # 2.45 MB held out
    check("val MB stated", round(2_450_009 / 1e6, 2), 2.45, 0.01)

    print()
    if FAIL:
        print(f"{len(FAIL)} FAILED: {FAIL}")
        sys.exit(1)
    print("all checks pass")


if __name__ == "__main__":
    main()
