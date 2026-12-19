#!/usr/bin/env python3
"""eval_audit gates: the audit must fail on the failures it claims to catch.

Every detector is exercised twice - once on a clean input (no finding) and
once on a planted one (finding) - because an audit that always passes is
worse than no audit.  The BFCL official-checker gate is an integration gate
and skips when the local checkouts are absent.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import eval_audit as A  # noqa: E402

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


# ---- statistics --------------------------------------------------------

def unit_stats():
    print("eval_audit stats")
    lo, hi = A.wilson(0, 10)
    gate("wilson lower bound is zero at zero hits", lo == 0.0, (lo, hi))
    lo, hi = A.wilson(10, 10)
    gate("wilson upper bound is one at all hits", hi == 1.0, (lo, hi))
    lo, hi = A.wilson(5, 10)
    gate("wilson brackets the point estimate", lo < 0.5 < hi, (lo, hi))
    gate("wilson is empty for n=0", A.wilson(0, 0) is None)
    m = A.mcnemar(10, 0)
    gate("mcnemar detects a one-sided sweep", m["p"] < 0.01, m)
    gate("mcnemar is symmetric",
         A.mcnemar(3, 7)["p"] == A.mcnemar(7, 3)["p"])
    gate("mcnemar is 1.0 with no discordant pairs", A.mcnemar(0, 0)["p"] == 1.0)
    gate("kappa is one on identical labels",
         A.cohen_kappa([1, 0, 1], [1, 0, 1]) == 1.0)
    gate("kappa is zero on chance agreement",
         abs(A.cohen_kappa([1, 0, 1, 0], [1, 0, 0, 1]) or 0) < 0.2)


# ---- static scan -------------------------------------------------------

def unit_static(work):
    print("eval_audit static scan")
    root = os.path.join(work, "fake-repo")
    os.makedirs(os.path.join(root, "organ"), exist_ok=True)
    with open(os.path.join(root, "organ", "engine.py"), "w") as fh:
        fh.write("def route(q):\n"
                 "    # a comment may mention LongMemEval once\n"
                 "    return 'haystack_sessions' in q\n")
    with open(os.path.join(root, "organ", "engine_test.py"), "w") as fh:
        fh.write("DATA = '/data/bfcl_v3/BFCL_v3_simple.json'\n")
    result = A.scan_source(root)
    high = result["high"]
    gate("a benchmark field in serving code is high severity",
         len(high) == 1 and high[0]["line"] == 3, high)
    gate("a comment mention is not high severity",
         any(f["where"] == "comment" and f["severity"] == "info"
             for f in result["findings"]))
    gate("test modules are not scanned as serving code",
         all(f["file"] != "organ/engine_test.py" for f in result["findings"]),
         result["findings"])
    with open(os.path.join(root, "organ", "engine.py"), "w") as fh:
        fh.write("def route(q):\n    return 'ok'\n")
    gate("a clean serving file produces no findings",
         not A.scan_source(root)["findings"])


# ---- split -------------------------------------------------------------

def _case(i, qtype="multi-session"):
    return {"question_id": "q%03d" % i, "question_type": qtype,
            "question": "question %d" % i, "answer": "a%d" % i,
            "haystack_sessions": [], "haystack_dates": [],
            "answer_session_ids": []}


def unit_split():
    print("eval_audit split")
    cases = [_case(i) for i in range(100)]
    r = A.split_audit(cases)
    gate("split is deterministic", r["deterministic"])
    gate("split is disjoint", r["disjoint"])
    gate("split is complete", r["complete"])
    gate("split is roughly one fifth",
         0.05 < r["heldout_fraction"] < 0.35, r["heldout_fraction"])
    gate("split passes on clean ids", r["pass"])
    dup = A.split_audit(cases + [_case(0)])
    gate("a duplicate id fails the split", not dup["pass"] and dup["duplicate_ids"])


# ---- scorer ------------------------------------------------------------

def unit_scorer():
    print("eval_audit scorer")
    r = A.scorer_audit()
    gate("all grader properties hold", r["pass"],
         [c for c in r["checks"] if not c["ok"]])


# ---- determinism -------------------------------------------------------

def _run(repeat, pred="x", ts="2026-01-01T00:00:00", path="qa_0000"):
    return {"qid": "q", "repeat": repeat, "pred": pred,
            "latency_s": 1.0 + repeat,
            "result": {"records": [{"valid_from": ts, "digest": "a" * 64}],
                       "source": "/w/%s/docs" % path}}


def unit_determinism():
    print("eval_audit determinism")
    ok = A.determinism_report([
        [_run(0, ts="2026-01-01T00:00:00", path="qa_0000")],
        [_run(1, ts="2026-01-01T00:00:01", path="qa_0001")]])
    gate("timestamps, digests and case paths are volatile", ok["pass"], ok)
    bad = A.determinism_report([[_run(0)], [_run(1, pred="y")]])
    gate("a prediction flip fails determinism", not bad["pass"], bad)


# ---- audit log ---------------------------------------------------------

def unit_audit_log(work):
    print("eval_audit audit log")
    shim = A.write_audit_shim(os.path.join(work, "shim"))
    gate("the shim is written",
         os.path.exists(os.path.join(shim, "sitecustomize.py")))
    log = os.path.join(work, "audit.log")
    with open(log, "w") as fh:
        fh.write("OPEN\t123\t/data/x/gold.json\n"
                 "NET\t123\t('127.0.0.1', 11434)\n"
                 "EXEC\t123\t('cmd',)\n"
                 "torn line\n")
    events = A.parse_audit_log(log)
    gate("events parse and a torn line is skipped", len(events) == 3, events)
    gate("kinds are preserved",
         [e["kind"] for e in events] == ["OPEN", "NET", "EXEC"])
    canary = os.path.join(work, "canary.txt")
    with open(canary, "w") as fh:
        fh.write("CANARY-XYZ")
    gate("a file containing the token is detected",
         A._file_has_token(canary, "CANARY-XYZ"))
    gate("a file without the token is not",
         not A._file_has_token(canary, "OTHER"))
    gate("allowed roots accept a child path",
         A._allowed_child_path(os.path.join(work, "case", "data", "f"),
                               work, [work]))
    gate("allowed roots reject an outside path",
         not A._allowed_child_path("/data/longmemeval/data/x.json",
                                   work, [work]))


# ---- judge prompt parity ----------------------------------------------

_OFFICIAL_MINI = '''
def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ['single-session-user']:
            template = "Q {}\\nA {}\\nR {}"
        else:
            template = "generic {} {} {}"
    else:
        template = "ABS {} {} {}"
    return template.format(question, answer, response)
'''


def unit_judge_parity(work):
    print("eval_audit judge parity")
    path = os.path.join(work, "mini_official.py")
    with open(path, "w") as fh:
        fh.write(_OFFICIAL_MINI)
    fn = A.load_official_prompt_fn(path)
    gate("the official function is extracted and executable",
         fn("single-session-user", "q", "a", "r") == "Q q\nA a\nR r")
    try:
        A.load_official_prompt_fn(os.path.join(work, "missing.py"))
        found = False
    except FileNotFoundError:
        found = True
    gate("a missing official file is refused", found)


# ---- BFCL official checker (integration) ------------------------------

def unit_bfcl_official():
    print("eval_audit BFCL official checker")
    repo = "/data/gorilla/berkeley-function-call-leaderboard"
    data = "/data/bfcl_v3"
    if not (os.path.isdir(repo) and os.path.exists(
            os.path.join(data, "BFCL_v3_simple.json"))):
        print("  EVAL-AUDIT-SKIP no BFCL checkout/data")
        return
    checker, Language = A.load_official_ast_checker(repo)
    inst = json.loads(open(os.path.join(data, "BFCL_v3_simple.json")).readline())
    gold = json.loads(open(os.path.join(data, "gold_simple.json")).readline())
    name = list(gold["ground_truth"][0])[0]
    good = [{name: {"base": 10, "height": 5, "unit": "units"}}]
    bad = [{name: {"base": 10, "height": 5}}]  # height is required? base is
    gate("the official checker accepts the gold call",
         checker(inst["function"], good, gold["ground_truth"],
                 Language.PYTHON, "simple", "local")["valid"])
    gate("the official checker rejects a wrong argument type",
         not checker(inst["function"], [{name: {"base": "ten"}}],
                     gold["ground_truth"], Language.PYTHON, "simple",
                     "local")["valid"], bad)


def main():
    work = tempfile.mkdtemp(prefix="eval_audit_test_",
                           dir=os.environ.get("TMPDIR"))
    try:
        unit_stats()
        unit_static(work)
        unit_split()
        unit_scorer()
        unit_determinism()
        unit_audit_log(work)
        unit_judge_parity(work)
        unit_bfcl_official()
    finally:
        if os.environ.get("REBAR_SUITE_KEEP") != "1":
            shutil.rmtree(work, ignore_errors=True)
    print("EVAL-AUDIT-TEST-DONE %d pass, %d fail" % (len(PASSES), len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
