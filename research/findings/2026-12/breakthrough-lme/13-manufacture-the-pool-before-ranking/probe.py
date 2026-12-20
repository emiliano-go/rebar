#!/usr/bin/env python3
"""Is there a candidate pool to rank? (CPU, stdlib only.)

Measures, on one saved LongMemEval run:
  - how often the emitted answer equals any fused candidate value;
  - how often the fused stage changed the answer (pred == before / after);
  - which rows carry a cited session source, and whether it is a gold session;
  - EM and independent-judge rates for rows with and without a session source.
"""
import csv
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../.."))
REPORT = os.path.join(ROOT, "lme_llm_judge/qa_bench_main_full_local.json")
CASES = os.path.join(ROOT, "lme_llm_judge/per_case_pass1.csv")
SESSION = re.compile(r"answer_[0-9a-f]+_\d+")


def main():
    rows = json.load(open(REPORT))["rows"]
    judge = {c["qid"]: c["indep_label"] == "yes"
             for c in csv.DictReader(open(CASES))}
    fused = [r for r in rows if (r.get("result") or {}).get("fused_answer")]
    eq_cand = before = after = 0
    for r in fused:
        fa = r["result"]["fused_answer"]
        vals = {str(c.get("value", "")).strip().lower()
                for c in (fa.get("candidates") or [])}
        eq_cand += str(r["pred"]).strip().lower() in vals
        before += fa.get("before") == r["pred"]
        after += fa.get("after") == r["pred"]
    print("rows with fused_answer:", len(fused))
    print("pred equals a fused candidate value: %d (%.1f%%)"
          % (eq_cand, 100 * eq_cand / len(fused)))
    print("pred equals fused before/after: %d / %d" % (before, after))

    def norm(s):
        return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())

    def flex(gold, value):
        a, b = norm(gold), norm(value)
        if not a or not b:
            return False
        if a in b or b in a:
            return True
        A = set(a.split())
        return len(A) <= 4 and A <= set(b.split())

    pool = [r for r in fused
            if any(flex(r["gold"], c.get("value", ""))
                   for c in r["result"]["fused_answer"].get("candidates") or [])]
    print("gold present in any fused candidate: %d/%d = %.3f"
          % (len(pool), len(fused), len(pool) / len(fused)))
    for t in sorted({r["type"] for r in fused}):
        d = [r for r in fused if r["type"] == t]
        h = [r for r in d if r in pool]
        print("%-24s n=%3d gold_in_pool=%.3f EM=%.3f"
              % (t, len(d), len(h) / len(d), sum(r["em"] for r in d) / len(d)))

    def session(r):
        m = SESSION.search(str((r.get("result") or {}).get("source")))
        return m.group(0) if m else None

    cited = [r for r in rows if session(r)]
    gold = [r for r in cited if session(r) in set(r.get("answer_session_ids") or [])]
    print("\nrows with a cited session source: %d, of which gold session: %d"
          % (len(cited), len(gold)))
    for t in sorted({r["type"] for r in rows}):
        d = [r for r in cited if r["type"] == t]
        if not d:
            continue
        j = [r for r in d if r["qid"] in judge]
        print("%-24s cited=%3d EM=%.3f judge=%d/%d"
              % (t, len(d), sum(r["em"] for r in d) / len(d),
                 sum(1 for r in j if judge[r["qid"]]), len(j)))
    for name, subset in (("cited session", cited),
                         ("no session source", [r for r in rows if r not in cited])):
        j = [r for r in subset if r["qid"] in judge]
        print("%-18s n=%3d EM=%.3f judge=%d/%d"
              % (name, len(subset), sum(r["em"] for r in subset) / len(subset),
                 sum(1 for r in j if judge[r["qid"]]), len(j)))


if __name__ == "__main__":
    main()
