#!/usr/bin/env python
"""Regression suite for training/loop_events.py.

    .venv/bin/python training/loop_events_test.py

Uses only synthetic fixtures: a capture file with an unknown verdict and a
malformed line, a measured snapshot, a summary store whose text must not
escape, and a verifier report. Also pins the empty-safe behavior (missing
sources are reported, never raised) and the CLI's 0/2 split.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_events as E  # noqa: E402

FAILS = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if cond:
        print("PASS %s" % name)
    else:
        FAILS.append(name)
        print("FAIL %s  %s" % (name, detail))


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write((line if isinstance(line, str)
                          else json.dumps(line)) + "\n")
    return path


def main():
    root = tempfile.mkdtemp(prefix="loop-events-")
    try:
        capture = write(os.path.join(root, "capture.jsonl"), [
            {"ts": 1000, "text": "mark mlik as bought",
             "reason": "no_subject", "verdict": "no_proposal", "user": "u1"},
            {"ts": 1001, "text": "spent 5 on lunch", "reason": "ok",
             "verdict": "accepted", "proposal": "record lunch 5",
             "replay": "accepted", "user": "u2"},
            {"ts": 1002, "text": "weird one", "reason": "new",
             "verdict": "brand_new_verdict", "user": "u1"},
            "this is not json",
        ])

        # -- capture ---------------------------------------------------
        events, problems = E.read_capture(capture, salt="s")
        check("every good capture row becomes an event", len(events) == 3, events)
        check("the malformed line is reported once", len(problems) == 1, problems)
        check("unknown verdict is kept",
              any(e["payload"]["verdict"] == "brand_new_verdict" for e in events))
        check("accepted row is a pass, not a failure",
              [e["kind"] for e in events] == ["failure", "pass", "failure"],
              [e["kind"] for e in events])
        blob = json.dumps(events)
        check("raw capture text never appears in an event",
              "mark mlik" not in blob and "spent 5" not in blob)
        check("owner is a hash, not the user id",
              all(e.get("owner", "").startswith("sha256:") for e in events)
              and "u1" not in blob)
        check("provenance keeps path and the row's byte offset",
              events[0]["ref"] == capture + "#0", events[0]["ref"])
        check("payload carries a text digest",
              len(events[0]["payload"]["text_digest"]) == 64)
        check("events validate",
              all(E.validate_event(e) is e for e in events))

        # -- missing source -------------------------------------------
        missing, problems = E.read_capture(os.path.join(root, "unset.jsonl"))
        check("missing capture is zero events", missing == [])
        check("missing capture is a reported problem",
              problems and "missing" in problems[0]["error"], problems)

        # -- measured --------------------------------------------------
        measured = write(os.path.join(root, "measured.json"), [
            json.dumps({"recorded": "18/12/26", "suites": {
                "a_test": {"status": "PASS", "rc": 0, "file": "training/a_test.py"},
                "b_test": {"status": "FAIL", "rc": 1, "file": "training/b_test.py"},
            }})])
        events, problems = E.read_measured(measured)
        check("measured gives one event per suite plus a status row",
              len(events) == 3 and not problems, (len(events), problems))
        kinds = {e["payload"].get("status") for e in events}
        check("measured keeps PASS and FAIL", {"PASS", "FAIL"} <= kinds, kinds)
        check("missing measured file is safe",
              E.read_measured(os.path.join(root, "nope.json"))[0] == [])

        # -- summaries -------------------------------------------------
        summaries = write(os.path.join(root, "session_context.json"), [
            json.dumps({"h123": [
                {"user": "secret words here", "assistant": "answer text",
                 "tool": "expenses"}]})])
        events, problems = E.read_summaries(summaries, salt="s")
        blob = json.dumps(events)
        check("summary produces one event", len(events) == 1 and not problems,
              (events, problems))
        check("summary user text never escapes",
              "secret words" not in blob and "answer text" not in blob)
        check("summary records lengths",
              events[0]["payload"]["user_chars"] == len("secret words here"))

        # -- verify ----------------------------------------------------
        verify = write(os.path.join(root, "verify.json"), [
            json.dumps({"failures": [{"reason": "amount mismatch",
                                      "owner": "u1"}]})])
        events, problems = E.read_verify(verify, salt="s")
        check("verify failure becomes an event",
              len(events) == 1 and not problems, (events, problems))
        check("verify reason is kept", "amount mismatch" in events[0]["summary"])

        # -- collect ---------------------------------------------------
        out = E.collect(capture, measured, None, summaries, verify, salt="s")
        check("collect counts every configured source",
              out["sources"]["capture"]["rows"] == 3
              and out["sources"]["measured"]["rows"] == 3
              and out["sources"]["summaries"]["rows"] == 1,
              out["sources"])
        check("unconfigured sources stay zero",
              out["sources"]["ledger"] == {"configured": False, "rows": 0,
                                           "problems": 0})
        out = E.collect()
        check("collect with nothing configured is empty and calm",
              out["events"] == [] and out["problems"] == [])

        # -- offsets ---------------------------------------------------
        # A retried night resumes from the saved cursor. The row id must be
        # the same whether the row is read from 0 or from a later offset, or
        # the dedupe that makes a retry idempotent would stop matching.
        with open(capture, "rb") as handle:
            data = handle.read()
        lines = data.splitlines(keepends=True)
        # resume at the second row: the last line of the fixture is
        # intentionally malformed, so there is no event to compare at the end
        last_offset = len(lines[0])
        from_zero = E.read_capture_at(capture, salt="s", offset=0)
        from_mid = E.read_capture_at(capture, salt="s", offset=last_offset)
        check("a mid-file cursor resumes at the same row identity",
              from_mid["events"][0]["id"] == from_zero["events"][1]["id"],
              ([e["id"] for e in from_mid["events"]],
               [e["id"] for e in from_zero["events"]]))
        check("the cursor is the end of the complete lines",
              from_zero["cursor"]["offset"] == len(data),
              (from_zero["cursor"], len(data)))
        before = E.read_capture_at(capture, salt="s", offset=0)
        with open(capture, "a") as handle:
            handle.write(json.dumps({"text": "add tea", "verdict": "accepted",
                                     "proposal": "add tea",
                                     "replay": {"status": "ok"}}) + "\n")
        after = E.read_capture_at(capture, salt="s",
                                  offset=before["cursor"]["offset"])
        check("only the appended row is read after the cursor",
              len(after["events"]) == 1, after["events"])
        with open(capture, "a") as handle:
            handle.write('{"text": "torn')
        torn = E.read_capture_at(capture, salt="s", offset=after["cursor"]["offset"])
        check("a torn last line is left for the next read",
              torn["events"] == []
              and torn["cursor"]["offset"] == after["cursor"]["offset"],
              torn)
        check("a rotated file restarts at zero",
              E.capture_cursor(capture, {"offset": 10 ** 9}) == 0)

        # -- cli -------------------------------------------------------
        loop_root = os.path.join(root, "loop")
        code = E.main(["--root", loop_root, "--capture", capture, "--salt", "s",
                       "--write"])
        check("cli exits 0 on a source with one bad line", code == 0, code)
        written = []
        for folder, _, names in os.walk(os.path.join(loop_root, "events")):
            for name in names:
                written.append(os.path.join(folder, name))
        check("cli wrote the event stream", len(written) == 1, written)
        code = E.main(["--root", loop_root, "--capture", capture, "--strict"])
        check("cli --strict turns a bad line into exit 2", code == 2, code)
        code = E.main(["--root", loop_root])
        check("cli with no sources exits 0", code == 0, code)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
