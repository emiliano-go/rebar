#!/usr/bin/env python3
"""Join the saved LongMemEval rows into the two TSVs lme-reason reads.

Inputs (committed, current checkout):
  research/lme_llm_judge/per_case_pass1.csv     120 rows, independent + local labels
  research/lme_llm_judge/results_pass1.json      same rows with pred/gold/question
  research/lme_llm_judge/qa_bench_main_full_local.json
                                               500 answer rows, local proxy, fusion trace

Outputs (deterministic; sha256 printed):
  <out>/rows120.tsv   one row per independently judged case
  <out>/rows500.tsv   one row per full-set answer (EM + local proxy + fusion fields)

Run:
  TMPDIR=/data/agent-work/tmp python3 prepare.py --out /data/agent-work/tmp/lme-reason
"""
import argparse
import csv
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "..", ".."))
JUDGE = os.path.join(ROOT, "research", "lme_llm_judge")


def clean(value):
    return str(value if value is not None else "").replace("\t", " ").replace("\r", " ").replace("\n", " ")


def write_tsv(path, header, rows):
    with open(path, "w", newline="") as f:
        f.write("\t".join(header) + "\n")
        for row in rows:
            f.write("\t".join(clean(row.get(k, "")) for k in header) + "\n")
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print("%s  n=%d  sha256=%s" % (path, len(rows), digest))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.environ.get("TMPDIR", "/tmp"), "lme-reason"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    judge_rows = {r["qid"]: r for r in json.load(open(os.path.join(JUDGE, "results_pass1.json")))["rows"]}
    rows120 = []
    for r in csv.DictReader(open(os.path.join(JUDGE, "per_case_pass1.csv"))):
        j = judge_rows[r["qid"]]
        rows120.append({
            "qid": r["qid"], "type": r["type"], "abst": int(r["abst"] == "True"),
            "indep": int(r["indep_label"] == "yes"), "local": int(r["local_label"] == "yes"),
            "em": int(r["em"]), "f1": r["f1"],
            "rubric": "" if r["rubric_pass"] == "" else r["rubric_pass"],
            "coverage": r["rubric_coverage"],
            "pred": j["pred"], "gold": j["gold"], "question": j["question"],
        })
    write_tsv(os.path.join(args.out, "rows120.tsv"),
              ["qid", "type", "abst", "indep", "local", "em", "f1", "rubric", "coverage",
               "pred", "gold", "question"], rows120)

    report = json.load(open(os.path.join(JUDGE, "qa_bench_main_full_local.json")))
    rows500 = []
    for r in report["rows"]:
        fusion = r.get("fusion") or {}
        rows500.append({
            "qid": r["qid"], "type": r["type"], "abst": int(bool(r["abst"])),
            "em": int(r["em"]), "local": int(bool(r.get("judge_label"))),
            "contains_gold": int(bool(r.get("contains_gold"))), "f1": r["f1"],
            "pred": r["pred"], "gold": r["gold"], "question": r["question"],
            "fused_fields": "" if "fields" not in fusion or fusion.get("fields") is None else fusion["fields"],
            "fused_matched": len(fusion.get("matched") or []),
            "fused_missed": len(fusion.get("missed") or []),
            "fused_verified": "" if fusion.get("verified") is None else fusion["verified"],
            "invented_numbers": len(r.get("invented_numbers") or []),
        })
    write_tsv(os.path.join(args.out, "rows500.tsv"),
              ["qid", "type", "abst", "em", "local", "contains_gold", "f1", "pred", "gold",
               "question", "fused_fields", "fused_matched", "fused_missed", "fused_verified",
               "invented_numbers"], rows500)


if __name__ == "__main__":
    main()
