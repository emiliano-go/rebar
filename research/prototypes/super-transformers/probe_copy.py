#!/usr/bin/env python3
"""Copy-draft acceptance probe: how often does the exact n-gram copy candidate
predict the next byte, and how long is the accepted draft when chained?

No model forward is needed: the copy rule is exact, and the true continuation is
the text itself (an upper bound on target acceptance).

CPU only. Writes results/probe_copy.json.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(WT, "model"))
from carry import copy_candidates  # noqa: E402

RESULTS = os.path.join(HERE, "results")
DOCS = ["docs/architecture/model.md", "docs/architecture/decoder.md", "core_py/routing.py", "README.md"]
TEMPLATES = [
    "add milk to my shopping list",
    "remind me to call the dentist on friday at 3pm",
    "send an email to maria about the meeting",
    "list the files in the current directory",
    "what is the weather in montevideo",
    "create a note called groceries with milk and eggs",
]


def corpus():
    parts = []
    for d in DOCS:
        try:
            with open(os.path.join(WT, d)) as fh:
                parts.append(fh.read()[:1500])
        except OSError:
            pass
    parts.append(" ".join(TEMPLATES * 4))
    return "\n".join(parts)


def draft_len(prefix, true_ids, n=3, max_m=4):
    """Greedy copy draft from a prefix; accept while it equals the true byte."""
    cur = prefix
    accepted = 0
    for _ in range(max_m):
        pos = cur.shape[1]
        if pos >= true_ids.shape[1]:
            break
        cand = copy_candidates(cur, n)
        pred = int(cand[0, -1])
        if pred < 0 or pred != int(true_ids[0, pos]):
            break
        accepted += 1
        cur = torch.cat([cur, torch.tensor([[pred]])], 1)
    return accepted


def main():
    os.makedirs(RESULTS, exist_ok=True)
    text = corpus()
    ids = torch.tensor([[b for b in text.encode()]])
    report = {"bytes": int(ids.shape[1])}
    for n in range(2, 7):
        cand = copy_candidates(ids, n)
        valid = cand[:, :-1] >= 0
        hit = (cand[:, :-1] == ids[:, 1:]) & valid
        report[f"n{n}"] = {
            "coverage": round(float(valid.float().mean()), 4),
            "precision": round(float(hit.sum() / valid.sum().clamp_min(1)), 4),
            "hit_rate": round(float(hit.float().mean()), 4),
        }
    # chained draft length, measured over sliding windows of the corpus
    lens = {}
    for n in (2, 3, 4):
        acc = []
        for start in range(0, ids.shape[1] - 200, 97):
            chunk = ids[:, start:start + 128]
            acc.append(draft_len(chunk, ids[:, start:], n=n, max_m=4))
        lens[f"n{n}"] = {"mean": round(sum(acc) / len(acc), 3), "dist": {str(k): acc.count(k) for k in range(5)}}
    report["draft_len"] = lens
    with open(os.path.join(RESULTS, "probe_copy.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
