#!/usr/bin/env python3
"""qa_bench gates: scoring math, protocol rules, isolation, determinism.

The failure this pins: a run that looked fine but scored the wrong thing or
read another case's state.  The old loop set the archive env mid-run, so
every case ingested into (and read back) the live workspace archive, and
the archive lived inside the folder being ingested, so the second ingest
swallowed the archive itself.

Skips the integration gates when the LongMemEval oracle slice or the organ
binary is not present: that part is an integration gate, not a unit test.
"""
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import qa_bench  # noqa: E402
import longmemeval_run as L  # noqa: E402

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


def organ_bin():
    got = os.environ.get("REBAR_ORGAN_RS_BIN")
    if got:
        return got
    guess = os.path.join(ROOT, "organ-rs", "target", "release", "rebar-organ")
    return guess if os.path.exists(guess) else None


def have_data():
    return os.path.exists(L.DATA)


def _row(**kw):
    row = {"index": 0, "qid": "q", "base_qid": "q", "variant": "baseline",
           "seed": 0, "type": "multi-session", "abst": False,
           "gold": "g", "status": "done", "reason": None, "tool": "facts",
           "pred": "x", "em": 0, "f1": 0.0, "em_alt": 0, "f1_alt": 0.0,
           "ok": 0, "correct": 0, "contains_gold": 0, "ingest_ok": True,
           "ingests": [], "taught": 1, "n_sessions": 1,
           "evidence_sessions": 0, "masked_sessions": 0,
           "noise_sessions": 0, "shuffled_sessions": 0,
           "session_dates": [], "question_date": None,
           "answer_session_ids": [], "latency_s": 0.0, "error": None,
           "result": None}
    row.update(kw)
    return row


# ---- scoring -----------------------------------------------------------

def unit_scoring():
    gate("exact match ignores case and articles",
         L.em_f1("The Bike", ["bike"])[0] == 1)
    gate("token F1 is partial for a partial answer",
         abs(L.em_f1("red bike", ["bike"])[1] - 2 / 3) < 1e-9,
         L.em_f1("red bike", ["bike"]))
    gate("an empty prediction scores zero",
         L.em_f1("", ["bike"]) == (0, 0.0))
    gate("the best reference wins",
         L.em_f1("8 days", L.gold_refs(
             "7 days. 8 days (including the last day) is also acceptable."))[0] == 1)
    gate("a plain gold is not split",
         L.gold_refs("bike") == ["bike"], L.gold_refs("bike"))
    gate("a rubric containing 'or' stays one reference",
         L.gold_refs("Pilsner or Lager") == ["Pilsner or Lager"],
         L.gold_refs("Pilsner or Lager"))
    gate("a declared range is expanded",
         "9 days" in L.gold_refs(
             "One week. Answers ranging from 7 days to 10 days are also acceptable."))
    gate("parenthesized alternatives are references",
         "25:50" in L.gold_refs("25 minutes and 50 seconds (or 25:50)"),
         L.gold_refs("25 minutes and 50 seconds (or 25:50)"))
    gate("an integer gold is graded as text",
         L.em_f1("5", [5])[0] == 1)
    gate("a quantity word equals its digits",
         L.em_f1("2 weeks", ["Two weeks"])[0] == 1)
    gate("a compound quantity word equals its digits",
         L.em_f1("25 minutes", ["twenty-five minutes"])[0] == 1)
    gate("contains-gold is a diagnostic, not EM",
         L.contains_gold("the answer is bike", "bike")
         and L.em_f1("the answer is bike", ["bike"])[0] == 0)


def unit_protocol():
    gate("abstention follows the official _abs rule",
         L.is_abstention("gpt4_1_abs") and L.is_abstention("x_abs_2")
         and not L.is_abstention("gpt4_1"))
    gate("a refusal is recognized",
         L.is_refusal("I don't know.") and L.is_refusal(
             "The information provided is not enough."))
    gate("a substantive answer is not a refusal",
         not L.is_refusal("bike") and not L.is_refusal("7 days"))
    gate("an empty prediction is not a refusal",
         not L.is_refusal(""))
    gate("the question date parses",
         L.parse_date("2023/04/10 (Mon) 23:07") == "2023-04-10")
    gate("a missing date is None", L.parse_date("") is None)


def unit_summary():
    rows = [
        _row(em=1, f1=1.0, em_alt=1, f1_alt=1.0, correct=1, contains_gold=1),
        _row(em=0, f1=0.0, em_alt=0, f1_alt=0.0, pred=""),
        _row(abst=True, ok=1, correct=1, status="abstain", tool="issues",
             reason="no_record"),
        _row(abst=True, ok=0, correct=0, status="abstain", tool=None,
             reason="no_tool"),
    ]
    s = L.summarise(rows)
    gate("answerable EM excludes abstention cases", s["em"] == 0.5, s["em"])
    gate("abstention is counted separately", s["abstain_ok"] == [1, 2],
         s["abstain_ok"])
    gate("overall accuracy counts a correct abstention",
         s["overall_acc"] == 0.5, s["overall_acc"])
    gate("overall EM keeps abstention at zero",
         s["overall_em"] == 0.25, s["overall_em"])
    gate("per-type split covers every type",
         set(s["per_type"]) == {"multi-session"}, s["per_type"])
    diag = L.diagnose(rows)
    gate("diagnostics count the failed cases", diag["n_failed"] == 2, diag)
    gate("diagnostics keep the abstain reason mix",
         diag["multi-session"]["abstain_reasons"] == {
             "issues/no_record": 1, "None/no_tool": 1},
         diag["multi-session"])


# ---- runtime pieces ----------------------------------------------------

def unit_deadline():
    started = time.time()
    ok = False
    try:
        with L._Deadline(0.2):
            time.sleep(5)
    except TimeoutError:
        ok = time.time() - started < 2
    gate("a case deadline interrupts the worker", ok)


def unit_error_row(work):
    bad = {"question_id": "bad_1", "question_type": "multi-session",
           "question": "q", "answer": "a", "haystack_sessions": None}
    # The caller's environment is the baseline, not an empty one: the suite
    # runner sets REBAR_DATA_ROOT (and a deployment may set more), so a gate
    # that demanded these names be absent failed on a clean machine and said
    # nothing about whether the case leaked anything.
    before = {k: os.environ.get(k) for k in
              ("REBAR_ORGAN_RS_ARCHIVE", "REBAR_DATA_ROOT")}
    os.environ["REBAR_BASE_DATE"] = "2020-01-01"
    row = L.run_case(0, bad, os.path.join(work, "bad"), timeout=10)
    gate("a malformed case returns an error row instead of raising",
         row["status"] == "error" and bool(row["error"]), row["error"])
    gate("a case restores the caller's environment",
         os.environ.get("REBAR_BASE_DATE") == "2020-01-01",
         os.environ.get("REBAR_BASE_DATE"))
    gate("the failed case leaves no archive env behind",
         {k: os.environ.get(k) for k in before} == before,
         {k: os.environ.get(k) for k in before})
    os.environ.pop("REBAR_BASE_DATE", None)


def unit_leakage():
    q = {"question_id": "leak", "question_type": "multi-session",
         "answer": "CANARY-GOLD", "question_date": "2023/01/02 (Mon) 10:00",
         "haystack_dates": ["2023/01/01 (Sun) 10:00"],
         "haystack_sessions": [[{"role": "user",
                                 "content": "my favorite color is blue"}]]}
    docs = L.session_docs(q)
    gate("the gold answer never reaches the session documents",
         all("CANARY-GOLD" not in d for d in docs), docs)
    commands = []

    class FakeCtl:
        def handle(self, text, **kw):
            commands.append(text)
            return {"status": "done"}

    L.teach_from_text(FakeCtl(), docs[0], set())
    gate("the gold answer never reaches a teaching command",
         all("CANARY-GOLD" not in c for c in commands), commands)


def unit_variants():
    base = {
        "question_id": "v1", "question_type": "multi-session",
        "question": "Where did I put the bike?",
        "answer": "garage", "question_date": "2023/03/10 (Fri) 12:00",
        "haystack_session_ids": ["s0", "s1", "s2"],
        "haystack_dates": ["2023/03/01 (Wed) 10:00",
                           "2023/03/02 (Thu) 10:00",
                           "2023/03/03 (Fri) 10:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "I put the bike in the garage.",
              "has_answer": True}],
            [{"role": "user", "content": "I like tea."}],
            [{"role": "assistant", "content": "Noted.", "has_answer": False}],
        ],
        "answer_session_ids": ["s0", "s1", "s2"],
    }
    masked = L.make_variant(base, "masked")
    gate("masking drops the evidence sessions",
         masked["haystack_session_ids"] == ["s1", "s2"]
         and masked["_masked_sessions"] == 1
         and masked["_evidence_sessions"] == 1,
         masked["haystack_session_ids"])
    gate("masking keeps dates aligned with sessions",
         len(masked["haystack_dates"]) == len(masked["haystack_sessions"]) == 2,
         masked["haystack_dates"])
    gate("masking leaves the question and gold untouched",
         masked["question"] == base["question"]
         and masked["answer"] == base["answer"])
    turns = L.make_variant(base, "masked_turns")
    gate("turn masking removes every has_answer turn",
         not any(t.get("has_answer") for s in turns["haystack_sessions"]
                 for t in s), turns["haystack_sessions"])
    shuffled = L.make_variant(base, "shuffled", seed=3)
    original = {(i, d, json.dumps(s)) for i, d, s in
                zip(base["haystack_session_ids"], base["haystack_dates"],
                    base["haystack_sessions"])}
    kept = {(i, d, json.dumps(s)) for i, d, s in
            zip(shuffled["haystack_session_ids"], shuffled["haystack_dates"],
                shuffled["haystack_sessions"])}
    gate("shuffling permutes sessions without changing them",
         kept == original, [shuffled["haystack_session_ids"]])
    gate("shuffling is deterministic for one seed",
         json.dumps(L.make_variant(base, "shuffled", seed=3)) ==
         json.dumps(shuffled))
    noisy = L.make_variant(base, "noise")
    gate("noise adds exactly one session and keeps the rest in order",
         len(noisy["haystack_sessions"]) == 4
         and noisy["haystack_sessions"][:3] == base["haystack_sessions"]
         and len(noisy["haystack_dates"]) == 4)
    canary = dict(base, answer="CANARY-GOLD")

    def inputs(variant):
        probe = dict(variant)
        probe.pop("answer", None)  # the gold field passes through by design
        return json.dumps(probe)

    gate("no variant copies the gold answer into its inputs",
         all("CANARY-GOLD" not in inputs(L.make_variant(canary, kind))
             for kind in L.VARIANT_KINDS))
    gate("every variant carries its base id and kind",
         all(L.make_variant(base, kind)["_base_qid"] == "v1"
             and L.make_variant(base, kind)["_variant"] == kind
             for kind in L.VARIANT_KINDS))


def unit_split():
    cases = [{"question_id": "q%d" % i, "question_type": "multi-session"}
             for i in range(100)]
    dev, held = L.split_cases(cases, "dev"), L.split_cases(cases, "heldout")
    gate("the held-out split is disjoint from dev",
         not ({q["question_id"] for q in held}
              & {q["question_id"] for q in dev}))
    gate("the held-out split covers every case once",
         len(dev) + len(held) == len(cases))
    gate("the held-out split is stable and non-trivial",
         [q["question_id"] for q in held] ==
         [q["question_id"] for q in L.split_cases(cases, "heldout")]
         and 5 < len(held) < 45, len(held))


def unit_generalization():
    rows = [
        _row(qid="a", base_qid="a", variant="baseline", em=1, f1=1.0,
             correct=1),
        _row(qid="a::masked", base_qid="a", variant="masked", pred="",
             correct=0),
        _row(qid="b", base_qid="b", variant="baseline"),
        _row(qid="b::masked", base_qid="b", variant="masked", em=1, f1=1.0,
             correct=1),
    ]
    rep = L.generalization_report(rows)["masked"]
    gate("generalization pairs base and variant rows", rep["n_paired"] == 2,
         rep)
    gate("generalization reports the paired EM delta",
         abs(rep["delta_em"] - 0.0) < 1e-9, rep["delta_em"])
    gate("masked-correct answers are counted as leakage",
         rep["leak_correct"] == 1 and rep["leak_qids"] == ["b"], rep)


def unit_repeat():
    case = {
        "question_id": "q1", "question_type": "multi-session",
        "question": "where?", "answer": "there",
        "haystack_sessions": [[{"role": "user", "content": "hi"}]],
        "haystack_dates": ["2023/04/10 (Mon) 23:07"],
        "haystack_session_ids": ["s0"], "answer_session_ids": ["s0"],
    }
    jobs = qa_bench._variant_jobs([case], ["baseline"], seed=0, repeats=3)
    gate("a repeat runs the case once per repeat", len(jobs) == 3, len(jobs))
    gate("repeat job keys are distinct",
         len({qa_bench._job_key(q) for _, q in jobs}) == 3,
         [qa_bench._job_key(q) for _, q in jobs])
    gate("a repeat does not change the case content",
         all(q["haystack_sessions"] == case["haystack_sessions"]
             for _, q in jobs))
    gate("the repeat index is carried on the case",
         [q["_repeat"] for _, q in jobs] == [0, 1, 2],
         [q["_repeat"] for _, q in jobs])
    gate("one repeat keeps the old key shape",
         qa_bench._job_key(qa_bench._variant_jobs(
             [case], ["baseline"], seed=0)[0][1]) == ("q1", 0, 0))


def unit_validation():
    cases = L.load_cases()
    errors, warnings = L.validate_cases(cases)
    gate("the oracle slice passes protocol validation", not errors, errors[:3])
    gate("no abstention gold disagrees with the _abs marker",
         not warnings, warnings[:3])
    gate("the slice has 500 unique cases", len(cases) == 500, len(cases))
    gate("the slice has the six question types",
         {q["question_type"] for q in cases} == set(L.QUESTION_TYPES))
    gate("30 cases are abstention cases",
         sum(1 for q in cases if L.is_abstention(q["question_id"])) == 30)
    broken = [dict(cases[0], haystack_dates=[])]
    errors, _ = L.validate_cases(broken)
    gate("a date/session mismatch is a validation error", bool(errors), errors)


# ---- isolation (integration) ------------------------------------------

def _stable(row):
    return (row["qid"], row["status"], row["pred"], row["em"], row["f1"],
            row["ok"])


def unit_isolation(work):
    run1 = os.path.join(work, "pair")
    before = {k: os.environ.get(k) for k in
              ("REBAR_ORGAN_RS_ARCHIVE", "REBAR_DATA_ROOT",
               "REBAR_BASE_DATE")}
    s1, rows1 = qa_bench.run(limit=2, workers=2, work=run1, timeout=300)
    gate("two cases ran", s1["n"] == 2, s1["n"])
    gate("both cases ingested into an archive",
         s1["ingest_ok"] == [2, 2], s1["ingest_ok"])
    gate("no case errored", s1["errors"] == 0,
         [(r["qid"], r["error"]) for r in rows1])
    dirs = [os.path.join(run1, "qa_%04d" % i) for i in range(2)]
    gate("each case has its own directory",
         all(os.path.isdir(d) for d in dirs), dirs)
    archives = [os.path.join(d, "organ") for d in dirs]
    gate("the two archives are distinct directories",
         len({os.path.realpath(a) for a in archives}) == 2
         and all(os.path.isdir(a) for a in archives), archives)
    gate("the archive is outside the ingested documents tree",
         all(not os.path.exists(os.path.join(d, "docs", "organ"))
             for d in dirs), dirs)
    docs_lists = [os.listdir(os.path.join(d, "docs"))
                  for d in dirs if os.path.isdir(os.path.join(d, "docs"))]
    gate("the documents tree holds only session markdown",
         len(docs_lists) == 2
         and all(all(f.endswith(".md") for f in files) for files in docs_lists),
         docs_lists)
    gate("the parent environment is left clean",
         {k: os.environ.get(k) for k in before} == before,
         {k: os.environ.get(k) for k in
          ("REBAR_ORGAN_RS_ARCHIVE", "REBAR_DATA_ROOT", "REBAR_BASE_DATE")})

    s2, rows2 = qa_bench.run(limit=2, workers=2,
                             work=os.path.join(work, "again"), timeout=300)
    gate("two runs agree case by case",
         [_stable(r) for r in rows1] == [_stable(r) for r in rows2],
         [[_stable(r) for r in rows1], [_stable(r) for r in rows2]])

    s3, rows3 = qa_bench.run(limit=1, workers=2,
                             work=os.path.join(work, "alone"), timeout=300)
    alone = {r["qid"]: _stable(r) for r in rows3}
    gate("a case scores the same alone and beside another case",
         alone.get(rows1[0]["qid"]) == _stable(rows1[0]),
         [alone.get(rows1[0]["qid"]), _stable(rows1[0])])
    return s1, rows1


def unit_resume(work):
    root = os.path.join(work, "resume")
    qa_bench.run(limit=1, workers=1, work=root, timeout=300)
    rows_path = os.path.join(root, "rows.jsonl")
    first = len(open(rows_path).read().splitlines())
    s, rows = qa_bench.run(limit=1, workers=1, work=root, timeout=300,
                           resume=True)
    second = len(open(rows_path).read().splitlines())
    gate("resume reuses a finished case instead of re-running it",
         first == 1 and second == 1 and len(rows) == 1, [first, second])


def unit_variant_run(work):
    root = os.path.join(work, "variants")
    s, rows = qa_bench.run(limit=2, workers=2, work=root, timeout=300,
                           variants=["baseline", "masked"])
    gate("one row per case and variant", len(rows) == 4, len(rows))
    gate("the headline comes from the baseline rows",
         s["headline_variant"] == "baseline", s["headline_variant"])
    rep = s["generalization"].get("masked")
    gate("masked variants are paired against baseline",
         bool(rep) and rep["n_paired"] == 2, rep)
    base = {r["base_qid"]: r for r in rows if r["variant"] == "baseline"}
    masked = {r["base_qid"]: r for r in rows if r["variant"] == "masked"}
    gate("masking never adds sessions",
         all(masked[k]["n_sessions"] <= base[k]["n_sessions"] for k in base),
         {k: (base[k]["n_sessions"], masked[k]["n_sessions"]) for k in base})
    gate("no variant row errored",
         all(r["error"] is None for r in rows),
         [(r["qid"], r["error"]) for r in rows])


def main():
    work = tempfile.mkdtemp(prefix="qa_bench_test_",
                           dir=os.environ.get("TMPDIR"))
    try:
        print("qa_bench unit gates")
        unit_scoring()
        unit_protocol()
        unit_summary()
        unit_deadline()
        unit_error_row(work)
        unit_leakage()
        unit_variants()
        unit_split()
        unit_generalization()
        unit_repeat()
        if have_data():
            unit_validation()
        else:
            print("  QA-BENCH-SKIP no LongMemEval oracle slice")
        bin_path = organ_bin()
        if have_data() and bin_path:
            os.environ["REBAR_ORGAN_RS_BIN"] = bin_path
            print("qa_bench integration gates")
            unit_isolation(work)
            unit_variant_run(work)
            unit_resume(work)
        else:
            print("  QA-BENCH-SKIP integration (%s%s)"
                  % ("" if have_data() else "no LongMemEval oracle slice ",
                     "" if bin_path else "no organ binary"))
    finally:
        if os.environ.get("REBAR_SUITE_KEEP") != "1":
            shutil.rmtree(work, ignore_errors=True)
    print("QA-BENCH-TEST-DONE %d pass, %d fail"
          % (len(PASSES), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    # The guard matters: a spawn worker re-imports this file as __mp_main__,
    # and an unguarded body would start the benchmark inside every worker.
    sys.exit(main())
