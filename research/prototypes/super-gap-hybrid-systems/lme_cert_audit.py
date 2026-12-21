#!/usr/bin/env python3
"""Certificate audit on the saved LongMemEval rows and their archives.

The hybrid-memory stack proposes that a candidate answer carries a
certificate - support multiplicity, type agreement, conflict - and that the
certificate level predicts correctness.  This prototype computes the
certificate from the saved archive and *evaluates* it against the saved EM
and the 120 independent-judge labels.  Nothing is tuned on those labels:
the tiers are pre-registered below.

Tiers (pre-registered, ordered by claimed strength):
  T0  pred supported in >=2 sessions, type matches, no invented number
  T1  pred supported in exactly 1 session, type matches, no invented number
  T2  type matches, no support in the archive, no invented number
  T3  type mismatch, invented number, or empty pred

A second cut splits T0/T1 by *premise independence*: the supporting
sessions' texts are compared; near-duplicate support is "correlated" and
distinct wording is "independent".  The de-correlation claim predicts
independent agreement is more accurate than correlated agreement.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
import longmemeval_run as L  # noqa: E402

REPORT = os.path.join(ROOT, "research", "lme_llm_judge",
                      "qa_bench_main_full_local.json")
LABELS = os.path.join(ROOT, "research", "lme_llm_judge", "results_pass1.json")
WORK = "/data/agent-work/tmp/lme_qa_llm_judge_full"

NUMQ = re.compile(r"\b(how many|how much|how long|how old|how often)\b", re.I)
DATEQ = re.compile(r"\b(when|what date|which day|what day|how many days|"
                   r"how many weeks|how many months|how many years)\b", re.I)
PLACEQ = re.compile(r"\b(where|which city|which country)\b", re.I)
BOOLQ = re.compile(r"^(did|do|does|is|are|was|were|have|has|can|should)\b", re.I)


def demand(question: str) -> str:
    if DATEQ.search(question):
        return "date"
    if NUMQ.search(question):
        return "number"
    if PLACEQ.search(question):
        return "place"
    if BOOLQ.match(question.strip()):
        return "boolean"
    return "entity"


def pred_kind(pred: str) -> str:
    p = str(pred).strip()
    if not p:
        return "empty"
    low = p.lower()
    if re.fullmatch(r"[\d.,$% ]+(?:days?|weeks?|months?|years?|hours?|"
                    r"minutes?|seconds?|km|miles?)?", low):
        return "number"
    if re.search(r"\b\d{4}\b|\b\d{1,2}/\d{1,2}\b|"
                 r"\b(?:january|february|march|april|may|june|july|august|"
                 r"september|october|november|december)\b", low):
        return "date"
    if low in ("yes", "no", "true", "false"):
        return "boolean"
    return "entity"


def compat(want: str, got: str) -> bool:
    if got == "empty":
        return False
    if want == got:
        return True
    if want == "number" and got == "date":
        return True  # durations are date-like
    if want == "date" and got == "number":
        return True
    if want == "entity":
        return got in ("entity", "place")
    if want == "place":
        return got in ("place", "entity")
    return False


def toks(s: str) -> list[str]:
    return L.norm(s).split()


def contains(hay: list[str], needle: list[str]) -> int:
    if not needle:
        return 0
    n = len(needle)
    return sum(1 for i in range(len(hay) - n + 1) if hay[i:i + n] == needle)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "lme_cert_results.json"))
    args = ap.parse_args()
    rep = json.load(open(REPORT))
    rows = rep["rows"]
    labels = {}
    tsv = os.path.join(ROOT, "research", "lme_llm_judge", "batches_pass1",
                       "labels_pass1.tsv")
    if os.path.exists(tsv):
        for line in open(tsv, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[1] in ("yes", "no"):
                labels[parts[0]] = parts[1] == "yes"
    tier_stat = defaultdict(lambda: {"n": 0, "em": 0, "judge_n": 0, "judge": 0})
    indep = defaultdict(lambda: {"n": 0, "em": 0, "judge_n": 0, "judge": 0})
    type_stat = defaultdict(lambda: {"n": 0, "em": 0, "judge_n": 0, "judge": 0})
    feat = defaultdict(Counter)
    for row in rows:
        if row.get("abst") or str(row.get("gold", "")).lower().startswith(
                "the information provided is not enough"):
            continue
        idx = row.get("index")
        ddir = os.path.join(WORK, f"qa_{idx:04d}", "docs")
        sessions = []
        if os.path.isdir(ddir):
            for name in sorted(os.listdir(ddir)):
                if name.endswith(".md"):
                    sessions.append(open(os.path.join(ddir, name),
                                         encoding="utf-8",
                                         errors="replace").read())
        sess_toks = [toks(s) for s in sessions]
        pred = row.get("pred") or ""
        pt = toks(pred)
        support = [i for i, st in enumerate(sess_toks) if contains(st, pt)]
        want, got = demand(row["question"]), pred_kind(pred)
        ok_type = compat(want, got)
        invented = bool(row.get("invented_numbers"))
        if not pt:
            tier = "T3"
        elif len(support) >= 2 and ok_type and not invented:
            tier = "T0"
        elif len(support) == 1 and ok_type and not invented:
            tier = "T1"
        elif ok_type and not invented:
            tier = "T2"
        else:
            tier = "T3"
        for t in (tier,):
            s = tier_stat[t]
            s["n"] += 1
            s["em"] += int(row.get("em") or 0)
            if row["qid"] in labels:
                s["judge_n"] += 1
                s["judge"] += int(labels[row["qid"]])
        ts = type_stat[f"{want}->{got}"]
        ts["n"] += 1
        ts["em"] += int(row.get("em") or 0)
        if row["qid"] in labels:
            ts["judge_n"] += 1
            ts["judge"] += int(labels[row["qid"]])
        # premise independence among supported rows
        if support:
            texts = [sessions[i] for i in support]
            sims = []
            for i in range(len(texts)):
                for j in range(i + 1, len(texts)):
                    a, b = set(toks(texts[i])), set(toks(texts[j]))
                    sims.append(len(a & b) / max(1, len(a | b)))
            kind = "correlated" if sims and max(sims) > 0.5 else "independent"
            k = indep[f"{tier}:{kind}"]
            k["n"] += 1
            k["em"] += int(row.get("em") or 0)
            if row["qid"] in labels:
                k["judge_n"] += 1
                k["judge"] += int(labels[row["qid"]])
        feat["rows"]["n"] += 1
        feat["rows"]["supported"] += bool(support)
        feat["rows"]["multi_support"] += len(support) >= 2
    print("certificate tiers (answerable rows):")
    for t in ("T0", "T1", "T2", "T3"):
        s = tier_stat[t]
        if not s["n"]:
            continue
        print(f"  {t}: n={s['n']:3d}  EM={s['em']/s['n']:.3f}  "
              f"judge={s['judge']}/{s['judge_n']}"
              + (f" = {s['judge']/s['judge_n']:.3f}" if s["judge_n"] else ""))
    print("\npremise independence:")
    for k in sorted(indep):
        s = indep[k]
        print(f"  {k:22s} n={s['n']:3d} EM={s['em']/s['n']:.3f} "
              f"judge={s['judge']}/{s['judge_n']}")
    print("\ndemand -> answer kind:")
    for k, s in sorted(type_stat.items(), key=lambda kv: -kv[1]["n"])[:10]:
        print(f"  {k:22s} n={s['n']:3d} EM={s['em']/s['n']:.3f} "
              f"judge={s['judge']}/{s['judge_n']}")
    out = {"tiers": {k: dict(v) for k, v in tier_stat.items()},
           "independence": {k: dict(v) for k, v in indep.items()},
           "demand_kind": {k: dict(v) for k, v in type_stat.items()},
           "features": {k: dict(v) for k, v in feat.items()}}
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
