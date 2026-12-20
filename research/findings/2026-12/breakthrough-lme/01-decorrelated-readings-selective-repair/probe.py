#!/usr/bin/env python3
"""Label-free signal audit on saved LongMemEval rows (CPU, stdlib only).

Joins the 500-case report to the 120-case independent judge sample and prints
the likelihood ratio of each label-free signal plus the local-judge x coverage
tier errors. Run from anywhere: python3 probe.py
"""
import collections
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../.."))
REPORT = os.path.join(ROOT, "lme_llm_judge/qa_bench_main_full_local.json")
CASES = os.path.join(ROOT, "lme_llm_judge/per_case_pass1.csv")


def load():
    rows = json.load(open(REPORT))["rows"]
    by = {r["qid"]: r for r in rows}
    data = []
    for c in csv.DictReader(open(CASES)):
        r = by[c["qid"]]
        res = r.get("result") or {}
        fa = res.get("fused_answer") or {}
        ids = set(r.get("answer_session_ids") or [])
        vals = [str(x.get("value", "")).strip().lower()
                for x in (fa.get("candidates") or [])]
        data.append(dict(
            qid=r["qid"], type=r["type"],
            y=(c["indep_label"] == "yes"),
            em=bool(r["em"]),
            local=(c["local_label"] == "yes"),
            contains=bool(r["contains_gold"]),
            cov=bool(ids) and any(i in json.dumps(res) for i in ids),
            cand_same=len(set(v for v in vals if v)) <= 1,
            cand_date=any(re.match(r"^\d{4}-\d{2}-\d{2}$", v) for v in vals),
            verified=(fa.get("verified") or 0) > 0,
            nsess=int(r.get("n_sessions") or 0),
        ))
    return data


def lam(sig, data):
    err = [x for x in data if not x["y"]]
    ok = [x for x in data if x["y"]]
    p1 = sum(1 for x in err if sig(x)) / max(1, len(err))
    p0 = sum(1 for x in ok if sig(x)) / max(1, len(ok))
    return p1, p0, (p1 + 1e-9) / (p0 + 1e-9)


SIGNALS = {
    "em": lambda x: x["em"],
    "local_judge": lambda x: x["local"],
    "contains_gold": lambda x: x["contains"],
    "coverage": lambda x: x["cov"],
    "cand_all_same": lambda x: x["cand_same"],
    "cand_has_date": lambda x: x["cand_date"],
    "cand_verified": lambda x: x["verified"],
    "multi_session": lambda x: x["nsess"] > 10,
}


def main():
    data = load()
    base = sum(1 for x in data if not x["y"]) / len(data)
    print("n=%d base_err=%.3f" % (len(data), base))
    for name, sig in SIGNALS.items():
        p1, p0, lr = lam(sig, data)
        verdict = "ADMISSIBLE" if (lr > 2 or lr < 0.5) else "flat"
        print("%-16s P(1|err)=%.3f P(1|ok)=%.3f Lam=%6.2f %s"
              % (name, p1, p0, lr, verdict))
    print("\n-- error by local judge x coverage --")
    for local in (True, False):
        for cov in (True, False):
            d = [x for x in data if x["local"] == local and x["cov"] == cov]
            if d:
                print("local=%d cov=%d n=%2d err=%.3f"
                      % (local, cov, len(d),
                         sum(1 for x in d if not x["y"]) / len(d)))
    ly = [x for x in data if x["local"]]
    print("\nlocal judge: yes=%d precision=%.3f recall=%.3f"
          % (len(ly), sum(1 for x in ly if x["y"]) / max(1, len(ly)),
             sum(1 for x in ly if x["y"]) / max(1, sum(1 for x in data if x["y"]))))
    print("\n-- error by type --")
    for t in sorted(set(x["type"] for x in data)):
        d = [x for x in data if x["type"] == t]
        print("%-24s n=%2d err=%.3f" % (t, len(d),
              sum(1 for x in d if not x["y"]) / len(d)))


if __name__ == "__main__":
    main()
