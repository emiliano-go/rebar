#!/usr/bin/env python3
"""lme_rounds_eval gates: metric math, id normalization, budget counters.

The failure this pins: a measurement that silently scores zero because the
archive lowercases document ids while the benchmark ids keep their case, or
that reports neighbour/budget counters which never move. A tiny synthetic
LongMemEval-shaped slice runs through the real rebar-organ binary, so the
whole path (ingest -> round sidecar -> daemon rounds op) is exercised.

Skips the integration gates when the organ binary is not built.
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import lme_rounds_eval as E  # noqa: E402

FAILS = []
PASSES = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if ok:
        PASSES.append(name)
        return
    FAILS.append(name)
    if detail is not None:
        print("       " + repr(detail)[:400])


def synthetic_cases():
    def session(text, reply):
        return [{"role": "user", "content": text},
                {"role": "assistant", "content": reply}]
    return [
        {"question_id": "syn1", "question_type": "single-session-user",
         "question": "what is my dog named", "answer": "Rex",
         "question_date": "2023/04/11 (Tue) 10:00",
         "haystack_session_ids": ["Answer_Syn1"],
         "haystack_dates": ["2023/04/10 (Mon) 09:00"],
         "haystack_sessions": [session("I adopted a dog named Rex.", "Rex is a great name.")],
         "answer_session_ids": ["Answer_Syn1"]},
        {"question_id": "syn2", "question_type": "multi-session",
         "question": "where does my sister live", "answer": "Porto",
         "question_date": "2023/04/11 (Tue) 10:00",
         "haystack_session_ids": ["sess_a", "sess_b"],
         "haystack_dates": ["2023/04/09 (Sun) 09:00", "2023/04/10 (Mon) 09:00"],
         "haystack_sessions": [session("Bananas are yellow.", "Indeed."),
                               session("My sister lives in Porto.", "Porto is nice.")],
         "answer_session_ids": ["sess_b"]},
    ]


def main():
    gate("turn number parsed from a heading",
         E.turn_of("Session s1 > 04 User (2023-04-10)") == 4)
    gate("non-turn heading has no number", E.turn_of("Session s1") is None)
    gate("ids normalize like the archive", E.norm_id("Answer_Syn1") == "answer_syn1")

    try:
        binary = E.organ_bin()
    except SystemExit:
        print("SKIP integration gates (no rebar-organ binary)")
        return 1 if FAILS else 0

    work = tempfile.mkdtemp(prefix="lme_rounds_eval_test_")
    try:
        data = os.path.join(work, "lme.json")
        out = os.path.join(work, "rows.json")
        with open(data, "w", encoding="utf-8") as fh:
            json.dump(synthetic_cases(), fh)
        rc = E.main(["--data", data, "--organ-bin", binary, "--limit", "2",
                     "--repeat", "1", "--k", "1", "--json", out,
                     "--work", os.path.join(work, "scratch")])
        gate("harness exits 0", rc == 0, rc)
        rows = [json.loads(line) for line in open(out, encoding="utf-8")]
        gate("one row per case", len(rows) == 2, len(rows))
        by = {r["qid"]: r for r in rows}
        r1, r2 = by.get("syn1"), by.get("syn2")
        gate("mixed-case gold id still matches", r1 and r1["n_gold"] == 1, r1)
        gate("gold session recalled at round level", r1 and r1["round_session_recall"] == 1.0, r1)
        gate("gold session recalled at section level", r1 and r1["base_session_recall"] == 1.0, r1)
        gate("rounds cover at least the section turns",
             r2 and r2["round_turn_recall"] >= r2["base_turn_recall"], r2)
        gate("only the gold session is retrieved", r2 and r2["round_precision"] == 1.0, r2)
        gate("budget/neighbour counters are reported",
             all(k in r for r in rows for k in
                 ("neighbors_added", "neighbor_bytes", "dropped_by_budget",
                  "expanded_rounds", "rss_kb", "rounds_ms")), sorted(rows[0]))
        gate("sidecar build is measured", all(r["build_ms"] > 0 for r in rows))
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)
    print("LME-ROUNDS-EVAL-DONE passes=%d fails=%d" % (len(PASSES), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
