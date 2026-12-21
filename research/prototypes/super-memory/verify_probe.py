#!/usr/bin/env python3
"""Verification-vs-generation probe on the shipped Rebar arm.

Question: even when the reader cannot *generate* the gold multi-session count,
can it *verify* it when the answer space is enumerated? We score the first byte
of each candidate count after a memory prompt and measure the rank of the gold
count's first digit. This is the cheapest test of the "enumerate + verify"
answer-formation mechanism.

CPU only, no training, no product code. Writes results/verify_probe.json.
"""
import json
import os
import re
import sys
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = "/home/eclipse/Documents/GitHub/rebar"
sys.path.insert(0, os.path.join(MAIN, "model"))
from loader import load_arm  # noqa: E402

CKPT = os.path.join(MAIN, "models/rebar-intent-v3d.pt")
ROWS = os.path.join(MAIN, "research/lme_llm_judge/qa_bench_main_full_local.json")
DOCS = Path("/data/agent-work/tmp/lme_qa_llm_judge_full")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/verify-probe.json")


def ids_of(text):
    return torch.tensor([[b for b in text.encode()]])


def evidence_text(idx, cap=2600):
    d = DOCS / f"qa_{idx:04d}" / "docs"
    if not d.exists():
        return ""
    parts = []
    for p in sorted(d.glob("*.md")):
        parts.append(p.read_text(errors="ignore"))
    text = "\n".join(parts)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:cap]


def main():
    model, _ = load_arm(CKPT)
    model.eval()
    rows = json.loads(Path(ROWS).read_text())["rows"]
    ms = [r for r in rows if r["type"] == "multi-session" and not r["abst"]][:60]
    cands = list(range(0, 21))
    res = {"n": 0, "with_evidence": [], "no_evidence": [], "saved_em": []}
    per_row = []
    for r in ms:
        ev = evidence_text(r["index"])
        if not ev:
            continue
        q = r["question"]
        prompts = {
            "with_evidence": f"Question: {q}\n\nMemory:\n{ev}\n\nAnswer with one number.\nAnswer: ",
            "no_evidence": f"Question: {q}\n\nAnswer with one number.\nAnswer: ",
        }
        row = {"qid": r["qid"], "gold": r["gold"], "pred": r["pred"], "em": int(r["em"])}
        for name, prompt in prompts.items():
            with torch.no_grad():
                out = model(ids_of(prompt))
            logits = (out[0] if isinstance(out, tuple) else out)[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            # first byte of each candidate; candidates >=10 share the byte '1'
            scores = {}
            for c in cands:
                b = str(c).encode()[0]
                scores[c] = float(lp[b])
            gold = str(r["gold"]).strip()
            g = int(gold) if gold.isdigit() else None
            if g is None:
                continue
            order = sorted(cands, key=lambda c: -scores[c])
            # rank by first-digit group: gold digit is 1 for 10..12
            gd = 1 if g >= 10 else g
            groups = []
            for c in order:
                cd = 1 if c >= 10 else c
                if cd not in groups:
                    groups.append(cd)
            rank = groups.index(gd) + 1 if gd in groups else 99
            gscore = max(v for c, v in scores.items() if (1 if c >= 10 else c) == gd)
            row[name] = {"gold_digit": gd, "rank": rank, "top": groups[0], "nll": -gscore}
        if "with_evidence" in row and "no_evidence" in row:
            res["with_evidence"].append(row["with_evidence"])
            res["no_evidence"].append(row["no_evidence"])
            res["saved_em"].append(row["em"])
            res["n"] += 1
            per_row.append(row)
    def summ(xs):
        if not xs:
            return {}
        return {"n": len(xs),
                "top1": round(sum(1 for x in xs if x["rank"] == 1) / len(xs), 4),
                "mrr": round(sum(1 / x["rank"] for x in xs) / len(xs), 4),
                "mean_nll": round(sum(x["nll"] for x in xs) / len(xs), 4)}
    res["summary"] = {"with_evidence": summ(res["with_evidence"]),
                      "no_evidence": summ(res["no_evidence"]),
                      "saved_em": round(sum(res["saved_em"]) / max(len(res["saved_em"]), 1), 4)}
    res["rows"] = per_row
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))
    print("->", OUT)


if __name__ == "__main__":
    main()
