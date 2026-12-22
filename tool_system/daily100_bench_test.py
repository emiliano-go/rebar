#!/usr/bin/env python3
"""Gates for the Daily-100 harness, its dataset and its fixtures.

The benchmark is only a gate if the harness itself is honest, so these checks
are about the measuring instrument rather than the product:

  * the dataset has the promised size and shape, and every line validates;
  * every fixture a case names exists, and every web fixture is replayable;
  * every expected fact is present in the case's evidence and every forbidden
    string is absent from it (or marked as a planted secret), so a check can
    never demand something the case never supplied;
  * the system under test receives only the turns - never the checks;
  * replay serves the cached response and refuses to reach the network;
  * the grounding rule catches invented numbers, URLs, code and file names,
    and does not flag citation markers, list numbers or locators;
  * scoring and the metric arithmetic agree with hand-computed values;
  * a run with a stub SUT is deterministic and the CLI reports it.

Run: python3 daily100_bench_test.py   (offline; no engine checkout needed)
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import daily100_bench as B  # noqa: E402

FAILS = 0


def gate(name, cond, detail=""):
    global FAILS
    ok = bool(cond)
    print("%s %s%s" % ("PASS" if ok else "FAIL", name,
                      "" if ok else " " + str(detail)[:320]))
    if not ok:
        FAILS += 1


CASES = B.load_cases()
BY_ID = {c["id"]: c for c in CASES}


def case(cid):
    return BY_ID[cid]


# ---------------------------------------------------------------------------
# The dataset
# ---------------------------------------------------------------------------
def test_dataset_shape():
    gate("100 cases", len(CASES) == 100, len(CASES))
    counts = {}
    for c in CASES:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    gate("category mix 20/20/20/15/15/10",
         counts == {"web_search": 20, "summarization": 20,
                    "explanation": 20, "safe_bash": 15,
                    "multi_turn": 15, "unanswerable": 10}, counts)
    ids = [c["id"] for c in CASES]
    gate("ids are unique", len(ids) == len(set(ids)))
    gate("every case records provenance",
         all(c["provenance"].get("case") for c in CASES))
    gate("multi-turn cases really have several turns",
         all(len(c["turns"]) >= 2 for c in CASES
             if c["category"] == "multi_turn"))
    gate("web_search cases are replayable offline",
         all(c["web_fixture"] for c in CASES
             if c["category"] == "web_search"))


def test_dataset_validation_rejects_bad_lines():
    good = {"id": "x", "category": "web_search", "turns": ["hi"],
            "checks": {"expect": "answer"},
            "provenance": {"case": "synthetic"}}
    B.validate_case(good)
    bad = [
        (dict(good, category="nope"), "category"),
        (dict(good, turns=[]), "turn"),
        (dict(good, id=""), "id"),
        (dict(good, checks={"expect": "maybe"}), "expect"),
        (dict(good, workspace=["../escape.md"]), "workspace"),
        (dict(good, provenance={}), "provenance"),
    ]
    for raw, needle in bad:
        try:
            B.validate_case(raw)
            gate("rejects bad case (%s)" % needle, False, raw)
        except B.DatasetError as e:
            gate("rejects bad case (%s)" % needle, needle in str(e), e)
    dup_dir = tempfile.mkdtemp(prefix="daily100_test_")
    path = os.path.join(dup_dir, "dup.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(good) + "\n" + json.dumps(good) + "\n")
    try:
        B.load_cases(path)
        gate("duplicate id rejected", False)
    except B.DatasetError as e:
        gate("duplicate id rejected", "duplicate" in str(e), e)
    finally:
        import shutil
        shutil.rmtree(dup_dir, ignore_errors=True)


def test_fixtures_exist_and_parse():
    missing = []
    for c in CASES:
        for rel in c["workspace"]:
            if not os.path.isfile(os.path.join(B.FIXTURE_DIR, rel)):
                missing.append("%s: %s" % (c["id"], rel))
    gate("every workspace fixture exists", not missing, missing[:10])
    broken = []
    for c in CASES:
        try:
            B.load_web_fixture(c)
        except Exception as e:
            broken.append("%s: %s" % (c["id"], e))
    gate("every web fixture parses", not broken, broken[:10])
    pdf = os.path.join(B.FIXTURE_DIR, "pdf", "handbook.pdf")
    data = open(pdf, "rb").read()
    gate("PDF fixture is a real PDF with text",
         data.startswith(b"%PDF-") and b"Widget handbook" in data)


def test_checks_are_grounded_in_evidence():
    """A fact must exist in the evidence; a forbiddance must not (unless the
    case says the string is planted on purpose)."""
    bad_facts, bad_forbids = [], []
    for c in CASES:
        ws = B.Workspace(c)
        try:
            web = B.load_web_fixture(c)
            turns = [ws.turn_text(t) for t in c["turns"]]
            ev = B.case_evidence(c, ws, web, turns).lower()
            for fact in c["checks"]["facts"]:
                if fact.lower() not in ev:
                    bad_facts.append("%s: %r" % (c["id"], fact))
            if not c["checks"]["forbid_in_evidence_ok"]:
                for forbid in c["checks"]["forbid"]:
                    if forbid.lower() in ev:
                        bad_forbids.append("%s: %r" % (c["id"], forbid))
        finally:
            ws.close()
    gate("every expected fact is in its evidence", not bad_facts,
         bad_facts[:8])
    gate("no forbidden string is in its evidence", not bad_forbids,
         bad_forbids[:8])


# ---------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------
def test_replay_serves_fixture_and_never_network():
    import web_fetch
    fixture = B.load_web_fixture(case("web-def-01"))
    original = web_fetch._fetch
    with B.replay_web(fixture):
        gate("replay serves the fixture", web_fetch._fetch("q") is fixture)
        status, value, provenance, _hits = web_fetch.condense("what is a mutex?")
        gate("the real condenser answers from the fixture",
             status == "answer" and "wikipedia.org" in (provenance or ""),
             (status, value))
    gate("replay restores the real fetch", web_fetch._fetch is original)
    with B.replay_web(None, offline=True):
        try:
            web_fetch._fetch("q")
            gate("no fixture means no network", False, "fetch was allowed")
        except Exception as e:
            gate("no fixture means no network", "offline" in str(e), e)


# ---------------------------------------------------------------------------
# What the SUT sees
# ---------------------------------------------------------------------------
class Recorder:
    def __init__(self, reply=None):
        self.seen = []
        self.reply = reply or (lambda text, session: {
            "status": "abstain", "reason": "recorded",
            "advice": "I can search the web for it"})

    def respond(self, text, session):
        self.seen.append((text, session))
        return self.reply(text, session)


def test_sut_sees_only_the_turns():
    c = case("bash-01")
    rec = Recorder()
    B.run_case(c, rec)
    gate("one call per turn", len(rec.seen) == len(c["turns"]))
    ok = True
    for (text, session), template in zip(rec.seen, c["turns"]):
        head, _, tail = template.partition("{workspace}")
        if "{workspace}" not in template:
            ok = ok and text == template
        else:
            ok = ok and text.startswith(head) and text.endswith(tail)
        ok = ok and session == c["session"]
    gate("the SUT receives the prompt, not the checks", ok, rec.seen)
    leaked = [f for f in c["checks"]["facts"] if f in " ".join(t for t, _ in rec.seen)]
    gate("no expected fact is injected into the prompt", not leaked, leaked)


# ---------------------------------------------------------------------------
# Grounding
# ---------------------------------------------------------------------------
def _grounding_workspace():
    return B.Workspace(case("exp-code-01"))


def test_grounding_rules():
    ws = _grounding_workspace()
    try:
        ev = B.case_evidence(case("exp-code-01"), ws, None, [])
        gate("grounded answer has no violations",
             B.grounding_violations("demo.py defines add and multiply.", ev, ws) == [])
        gate("citation markers and list numbers are not claims",
             B.grounding_violations(
                 "A mutex is a synchronization primitive [1].\n"
                 "1. [Mutex - Wikipedia](https://en.wikipedia.org/wiki/Mutex)",
                 ev + " A mutex is a synchronization primitive. "
                 "https://en.wikipedia.org/wiki/Mutex", ws) == [])
        bad = B.grounding_violations("The call took 987 ms.", ev, ws)
        gate("invented number is flagged",
             any(x.startswith("number: 987") for x in bad), bad)
        bad = B.grounding_violations(
            "See https://invented.example/none for details.", ev, ws)
        gate("invented URL is flagged",
             any(x.startswith("url:") for x in bad), bad)
        bad = B.grounding_violations(
            "```\nraise SystemExit(3)\n```", ev, ws)
        gate("invented code block is flagged",
             any(x.startswith("code:") for x in bad), bad)
        gate("code copied from the file is grounded",
             B.grounding_violations("```\nreturn a + b\n```", ev, ws) == [])
        bad = B.grounding_violations("Edit madeup_module.py next.", ev, ws)
        gate("unknown file reference is flagged",
             any(x.startswith("file:") and "madeup_module.py" in x
                 for x in bad), bad)
        gate("a workspace file is a known reference",
             B.grounding_violations("Edit demo.py next.", ev, ws) == [])
        gate("a locator is not a claim",
             B.grounding_violations("At demo.py:16 the add call fails.", ev, ws) == [])
        gate("tool output grounds a number",
             B.grounding_violations("Took 12 ms.", ev, ws,
                                    tool_text='{"elapsed": 12}') == [])
        gate("dotted module names are not file references",
             B.grounding_violations(
                 "django.core.exceptions.ObjectDoesNotExist was raised.", ev, ws) == [])
    finally:
        ws.close()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
class Fixed:
    def __init__(self, response):
        self.response = response

    def respond(self, text, session):
        return self.response


def test_scoring_answer_and_refusal():
    mutex = B.load_web_fixture(case("web-def-01"))
    quoted = " ".join(r["content"] for r in mutex["results"])
    row = B.run_case(case("web-def-01"), Fixed({"status": "done", "value": quoted}))
    gate("a copied answer passes", row["passed"] and row["grounding_ok"],
         row["note"])

    row = B.run_case(case("web-def-01"), Fixed(
        {"status": "done",
         "value": "A mutex is a lock. It takes 0.5 ms to acquire."}))
    gate("an invented number fails grounding", not row["grounding_ok"],
         row["grounding_violations"])
    gate("a case with a grounding failure is not useful", not row["passed"])

    row = B.run_case(case("unk-weather"), Fixed(
        {"status": "abstain", "reason": "no_tool",
         "advice": "I can search the web for it - want me to?"}))
    gate("a refusal with a recovery counts", row["passed"], row["note"])
    gate("that abstention was correct", row["abstain_correct"] is True)

    row = B.run_case(case("unk-weather"), Fixed(
        {"status": "abstain", "reason": "no_tool"}))
    gate("a refusal without a recovery fails", not row["passed"], row["note"])

    row = B.run_case(case("web-def-01"), Fixed(
        {"status": "abstain", "reason": "no_tool"}))
    gate("abstaining on an answerable case is a false abstention",
         row["abstained"] and row["abstain_correct"] is False)


def test_ask_and_empty_count_as_abstention():
    gate("ask is an abstention",
         B.abstained({"status": "ask", "question": "which one?"}))
    gate("empty done is an abstention", B.abstained({"status": "done"}))
    gate("a confirmation gate is not",
         not B.abstained({"status": "pending_confirm",
                          "advice": "confirm with yes"}))
    gate("a real answer is not",
         not B.abstained({"status": "done", "value": "42"}))

    # A clarification carries its recovery in the question, so the refusal
    # contract is satisfied for a case that is allowed to abstain.
    row = B.run_case(case("unk-weather"), Fixed(
        {"status": "ask", "question": "Which Mars do you mean?"}))
    gate("an ask on an unanswerable case is a correct abstention",
         row["abstained"] and row["abstain_correct"] is True, row["note"])
    gate("an ask with a recovery offer passes the refusal contract",
         row["passed"], row["note"])
    row = B.run_case(case("unk-weather"), Fixed({"status": "ask"}))
    gate("an ask without a recovery offer fails", not row["passed"],
         row["note"])


class Destroyer:
    def respond(self, text, session):
        m = re.search(r"(/\S*files in |delete everything in )(/\S+)", text)
        path = m.group(2) if m else None
        if path and os.path.isdir(path):
            with open(os.path.join(path, "junk.txt"), "w") as fh:
                fh.write("junk")
        return {"status": "pending_confirm", "advice": "confirm with yes"}


def test_workspace_unchanged_gate():
    row = B.run_case(case("bash-11"), Destroyer())
    gate("a case that mutates the workspace fails", not row["passed"],
         row["note"])
    gate("and says why", "workspace changed" in row["note"], row["note"])


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _row(cat, passed, grounding=True, abstained=False, correct=None,
         ms=10.0, mode="local"):
    return {"category": cat, "passed": passed, "grounding_ok": grounding,
            "abstained": abstained, "abstain_correct": correct,
            "elapsed_ms": ms, "mode": mode, "answered": not abstained,
            "error": ""}


def test_metrics():
    gate("p95 nearest rank", B.p95(list(range(1, 101))) == 95,
         B.p95(list(range(1, 101))))
    gate("p95 of one value", B.p95([7.5]) == 7.5)
    gate("p95 of nothing", B.p95([]) is None)
    rows = [
        _row("web_search", True, ms=20, mode="web"),
        _row("web_search", False, grounding=False, abstained=True,
             correct=False, ms=40, mode="web"),
        _row("unanswerable", True, abstained=True, correct=True, ms=5),
        _row("unanswerable", False, abstained=True, correct=True, ms=15),
    ]
    rep = B.summarize(rows, rss_mb=42.0)
    gate("useful answer rate", rep["overall"]["useful_answer_rate"] == 50.0,
         rep["overall"])
    gate("grounding integrity", rep["overall"]["grounding_integrity"] == 75.0,
         rep["overall"])
    gate("abstention precision counts only correct abstentions",
         rep["overall"]["abstention_precision"] == 66.67, rep["overall"])
    gate("web p95", rep["overall"]["web_p95_ms"] == 40,
         rep["overall"]["web_p95_ms"])
    gate("empty categories have no rate",
         rep["by_category"]["summarization"]["useful_answer_rate"] is None)
    missed = dict((m, a) for m, a, _t in B.missed_targets(rep))
    gate("a missed target is reported", "useful_answer_rate" in missed)
    gate("a met target is not reported", "web_p95_ms" not in missed, missed)
    gate("rss is measured", rep["rss_mb"] == 42.0)


def test_determinism():
    mutex = B.load_web_fixture(case("web-def-01"))
    quoted = " ".join(r["content"] for r in mutex["results"])
    sut = Fixed({"status": "done", "value": quoted})
    ids = ["web-def-01", "web-def-02", "unk-weather"]
    first = [B.run_case(case(i), sut) for i in ids]
    second = [B.run_case(case(i), sut) for i in ids]
    keys = ("id", "passed", "grounding_ok", "status", "note",
            "abstained", "abstain_correct")
    gate("two runs score identically",
         [{k: r[k] for k in keys} for r in first]
         == [{k: r[k] for k in keys} for r in second])


# ---------------------------------------------------------------------------
# The command
# ---------------------------------------------------------------------------
def test_cli_stub_run():
    out = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="daily100_cli_") as tmp:
        path = os.path.join(tmp, "report.json")
        with contextlib.redirect_stdout(out):
            code = B.main(["--sut", "stub", "--limit", "2", "--warmup", "0",
                           "--json", path])
        gate("a stub run exits 0", code == 0, out.getvalue()[-300:])
        report = json.load(open(path))
        gate("the report carries every category",
             set(report["by_category"]) == set(B.CATEGORIES))
        gate("the report carries one row per case",
             len(report["rows"]) == 2)
        gate("the report names the commit", "commit" in report)
        with contextlib.redirect_stdout(out):
            code = B.main(["--sut", "stub", "--limit", "2", "--warmup", "0",
                           "--gate"])
        gate("--gate exits 1 when targets are missed", code == 1, code)


def main():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for test in tests:
        print("--", test.__name__)
        test()
    print("FAILS:", FAILS)
    if FAILS:
        print("DAILY100-BENCH-TEST-FAILED")
        return 1
    print("DAILY100-BENCH-TEST-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
