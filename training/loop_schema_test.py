#!/usr/bin/env python
"""Regression suite for training/loop_schema.py.

    .venv/bin/python training/loop_schema_test.py

Covers the loop-root contract (override chain, outside-checkout guard), the
digest/text helpers every other loop module builds on, and the validators that
turn a malformed row into a named error instead of a wrong answer.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import loop_schema as S  # noqa: E402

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


def main():
    root = tempfile.mkdtemp(prefix="loop-schema-")
    try:
        # -- root resolution -------------------------------------------
        env = {"REBAR_LOOP_ROOT": os.path.join(root, "explicit")}
        check("explicit loop root wins",
              S.loop_root(env) == os.path.join(root, "explicit"),
              S.loop_root(env))
        env = {"REBAR_DATA_ROOT": os.path.join(root, "data")}
        check("data root gets /loop",
              S.loop_root(env) == os.path.join(root, "data", "loop"),
              S.loop_root(env))
        check("default is user data",
              S.loop_root({}).endswith(os.path.join("rebar", "loop")),
              S.loop_root({}))

        # a checkout is refused; a plain temp dir is accepted
        checkout = os.path.join(root, "checkout")
        os.makedirs(checkout)
        open(os.path.join(checkout, ".git"), "w").close()
        try:
            S.ensure_root(os.path.join(checkout, "loop"))
            refused = False
        except S.SchemaError:
            refused = True
        check("loop root inside checkout is refused", refused)
        made = S.ensure_root(os.path.join(root, "root"))
        check("ensure_root creates every stage dir",
              all(os.path.isdir(os.path.join(made, name))
                  for name in S.ROOT_DIRS))
        check("ensure_root is idempotent", S.ensure_root(made) == made)

        # -- digests ---------------------------------------------------
        check("digest ignores key order",
              S.digest({"a": 1, "b": 2}) == S.digest({"b": 2, "a": 1}))
        check("digest separates values",
              S.digest({"a": 1}) != S.digest({"a": "1"}))
        check("digest of a string is its own text",
              S.digest("abc") == S.digest("abc"))

        # -- redaction -------------------------------------------------
        clean, kinds = S.redact("key sk-abcdefgh12345678 and Bearer abc.def.ghi")
        check("api key redacted", "sk-abcdefgh12345678" not in clean, clean)
        check("bearer redacted", "abc.def.ghi" not in clean, clean)
        check("redaction names what it dropped",
              set(kinds) == {"api_key", "bearer"}, kinds)
        clean, kinds = S.redact("mark milk as bought")
        check("ordinary text survives", clean == "mark milk as bought", clean)
        check("ordinary text redacts nothing", kinds == [])

        # -- owner hash ------------------------------------------------
        a = S.owner_hash("user-1", "salt")
        b = S.owner_hash("user-1", "salt")
        c = S.owner_hash("user-1", "other")
        check("owner hash is stable", a == b)
        check("owner hash is salted", a != c)
        check("owner hash hides the id", "user-1" not in a, a)
        check("no owner means no handle", S.owner_hash("") is None)

        # -- skeleton --------------------------------------------------
        check("skeleton masks numbers",
              S.skeleton("add 3 apples") == S.skeleton("add 9 apples"),
              S.skeleton("add 3 apples"))
        check("skeleton masks dates",
              S.skeleton("meeting on 21/12/26") == S.skeleton("meeting on 01/02/27"))
        check("skeleton keeps command words",
              "add" in S.skeleton("add 3 apples"), S.skeleton("add 3 apples"))
        check("skeleton masks quoted slots",
              S.skeleton('find "red shoes"') == "find {quoted}",
              S.skeleton('find "red shoes"'))
        check("skeleton is case and space blind",
              S.skeleton("  Add   3 apples ") == S.skeleton("add 3 apples"))

        # -- jsonl -----------------------------------------------------
        path = os.path.join(root, "rows.jsonl")
        with open(path, "w") as handle:
            handle.write('{"a": 1}\n')
            handle.write("not json\n")
            handle.write('[1, 2]\n')
            handle.write('{"a": 2}\n')
        rows, problems = S.read_jsonl(path)
        check("good lines survive", [row["a"] for row in rows] == [1, 2], rows)
        check("bad lines are reported", len(problems) == 2, problems)
        check("bad line numbers are kept",
              [problem["line"] for problem in problems] == [2, 3], problems)
        missing, problems = S.read_jsonl_safe(os.path.join(root, "nope"))
        check("missing file is a problem, not a crash",
              missing == [] and problems and "missing" in problems[0]["error"])
        try:
            S.read_jsonl(os.path.join(root, "nope"))
            raised = False
        except OSError:
            raised = True
        check("unreadable file raises in the strict reader", raised)

        # -- atomic json ----------------------------------------------
        out = os.path.join(root, "nested", "row.json")
        S.write_json(out, {"b": 2, "a": 1})
        check("write_json round-trips", S.read_json(out) == {"a": 1, "b": 2})
        check("write_json leaves no temp files",
              os.listdir(os.path.dirname(out)) == ["row.json"],
              os.listdir(os.path.dirname(out)))

        # -- validators ------------------------------------------------
        event = {"schema": 1, "id": "e1", "at": S.now_iso(), "source": "capture",
                 "kind": "failure", "summary": "rejected: x"}
        check("valid event passes", S.validate_event(event) is event)
        bad = dict(event)
        del bad["summary"]
        try:
            S.validate_event(bad)
            raised = False
        except S.SchemaError as exc:
            raised = "summary" in str(exc)
        check("missing event field is named", raised)
        try:
            S.validate_event(dict(event, schema=99))
            raised = False
        except S.SchemaError as exc:
            raised = "schema" in str(exc)
        check("wrong schema version is refused", raised)
        curated = {"schema": 1, "id": "c1", "from": "f1", "text": "t",
                   "template": "t", "split": "heldout", "split_key": "k",
                   "epoch": 1, "verified_by": ["replay:x"]}
        check("valid curated passes", S.validate_curated(curated) is curated)
        try:
            S.validate_curated(dict(curated, split="train"))
            raised = False
        except S.SchemaError:
            raised = True
        check("unknown split is refused", raised)
        gate = {"schema": 1, "exit": 1, "verdict": "veto", "reasons": ["x"],
                "checks": {}}
        check("valid gate passes", S.validate_gate(gate) is gate)
        try:
            S.validate_gate(dict(gate, exit=7))
            raised = False
        except S.SchemaError:
            raised = True
        check("gate exit outside 0..3 is refused", raised)

        # -- exit vocabulary ------------------------------------------
        check("exit names are the documented contract",
              S.EXIT_NAMES == {0: "pass", 1: "veto", 2: "unreadable",
                               3: "budget"}, S.EXIT_NAMES)
    finally:
        shutil.rmtree(root, ignore_errors=True)

    if FAILS:
        print("FAILED %d/%d: %s" % (len(FAILS), CHECKS, ", ".join(FAILS)))
        return 1
    print("OK %d checks" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
