#!/usr/bin/env python3
"""codegen_eval suite: the harness grades, and the code-spec layer works.

Two contracts:
  A. the harness itself - a known-good submission passes, a copy of the
     template fails (the checks can fail), an abstain task accepts only an
     abstain, a raising check is a failed check rather than a crash, and
     two runs agree.
  B. code_spec - spec parsing (markers may share a line), signature merge,
     foreign-attribute guard, import aliasing, and example verification,
     each on the same corpus the eval uses.

No network, no checkpoint, no GPU. A generated file is executed by the
grading driver, so the "pass" this suite asserts is a run, not a string.

Run: python3 tool_system/codegen_eval_test.py
Exit 0 = all gates pass.
"""
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import code_spec  # noqa: E402
import codegen_eval as ev  # noqa: E402

PASS = FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, str(detail)[:220]))


WORK = tempfile.mkdtemp(prefix="codegen_eval_test_",
                       dir=os.environ.get("TMPDIR") or "/var/tmp")
ARCHIVE = ev.materialize_corpus(WORK)
TASKS = {t["id"]: t for t in ev.build_tasks(ARCHIVE)}


def try_task(tid, engine):
    task = TASKS[tid]
    return ev.grade(task, ev.ENGINES[engine](task), 0.0)


def main():
    # A1 the rename control passes through the real generate path
    row = try_task("fn_rename_control", "template")
    gate("A1 known-good generate passes", row["pass"],
         [c for c in row["checks"] if c["ok"] is False])

    # A2 the identity control fails: the checks are not vacuous
    row = try_task("fn_rename_control", "identity")
    gate("A2 identity control fails", not row["pass"], row["checks"])

    # A3 an expected abstain accepts an abstain ...
    task = TASKS["honest_no_template"]
    good = ev.grade(task, {"status": "abstain", "files": {}}, 0.0)
    gate("A3 expected abstain passes on abstain", good["pass"], good)

    # A4 ... and rejects an answer instead of one
    bad = ev.grade(task, {"status": "done", "files": {"ghost.py": "x = 1\n"}},
                   0.0)
    gate("A4 expected abstain rejects an answer", not bad["pass"], bad)

    # A5 a raising check is one failed check, not a crashed harness
    raised = {"name": "boom",
              "code": "def check(T):\n    raise RuntimeError('kaboom')\n"}
    task = dict(TASKS["fn_rename_control"], checks=[raised])
    row = ev.grade(task, ev.ENGINES["template"](TASKS["fn_rename_control"]),
                   0.0)
    gate("A5 raising check is a failed check",
         not row["pass"] and any("kaboom" in c["detail"]
                                 for c in row["checks"]),
         row["checks"])

    # A6 determinism: two runs of the same engine agree on pass and checks
    first = try_task("fn_import_dependency", "template")
    second = try_task("fn_import_dependency", "template")
    gate("A6 two runs agree",
         first["pass"] == second["pass"]
         and [c["ok"] for c in first["checks"]]
         == [c["ok"] for c in second["checks"]])

    # A7 the summary does not count unsupported rows as failures
    rows = [{"engine": "e", "family": "f", "status": "unsupported",
             "pass": False, "compile": None, "latency_s": 0.0, "checks": []}]
    groups = ev.summarize(rows)
    gate("A7 unsupported is excluded",
         groups[("e", "f")]["n"] == 0 and groups[("e", "f")]["pass"] == 0,
         groups)

    # B1 split_spec: the marker starts the tail, the command stays clean
    cmd, spec = code_spec.split_spec(
        'generate price from textfmt.py renaming money to price '
        'signature: price(cents, symbol="$")')
    gate("B1 split_spec", "signature" not in cmd
         and cmd.endswith("money to price") and spec.startswith("signature:"),
         (cmd, spec))

    # B2 markers on one line are both parsed
    parsed = code_spec.parse_spec(
        'signature: price(cents, symbol="$") '
        'example: price(250, "\u20ac") == "\u20ac2.50"')
    gate("B2 inline markers",
         parsed["signature"] == 'price(cents, symbol="$")'
         and parsed["examples"] == [
             {"expr": "price(250, '\u20ac')", "expected": "'\u20ac2.50'"}],
         parsed)

    # B3 signature merge adds the parameter and renames the function
    src = 'def money(cents):\n    return "$%d.%02d" % (cents // 100, ' \
          'cents % 100)\n'
    merged, notes = code_spec.merge_signature(
        src, 'price(cents, symbol="$")')
    gate("B3 merge_signature",
         "def price(cents, symbol" in merged and notes[0]["applied"],
         (merged, notes))

    # B4 foreign attribute guard: dict.get survives, self.get renames
    tpl = ('class MemoryStore:\n    def add(self, k, v):\n'
           '        self.items[k] = v\n        return self.items.get(k)\n')
    new = ('class CacheStore:\n    def put(self, k, v):\n'
           '        self.items[k] = v\n        return self.items.fetch(k)\n')
    guarded, reverts = code_spec.foreign_attr_guard(tpl, new)
    gate("B4 foreign attr reverted",
         "self.items.get(k)" in guarded and reverts, (guarded, reverts))
    owned = 'class CacheStore:\n    def fetch(self, k):\n' \
            '        return self.fetch(k)\n'
    tpl2 = 'class MemoryStore:\n    def get(self, k):\n' \
           '        return self.get(k)\n'
    kept, _ = code_spec.foreign_attr_guard(tpl2, owned)
    gate("B4 self attribute kept", "self.fetch(k)" in kept, kept)

    # B5 import aliasing against the archive on disk
    code = "from ids import invoice_id\n\n\ndef f():\n    return invoice_id(1)\n"
    fixed, repairs = code_spec.resolve_imports(
        code, {"order": "invoice"}, ARCHIVE)
    gate("B5 import aliased",
         "from ids import order_id as invoice_id" in fixed
         and repairs and repairs[0]["repaired"], (fixed, repairs))

    # B5b an external import keeps its name and gains the rename as an alias
    tpl = "from collections import Counter\n\n\ndef f(x):\n" \
          "    return Counter(x)\n"
    new = "from collections import Tally\n\n\ndef f(x):\n" \
          "    return Tally(x)\n"
    fixed, repairs = code_spec.guard_external_imports(
        tpl, new, {"counter": "tally"}, ARCHIVE)
    gate("B5b external import aliased",
         "from collections import Counter as Tally" in fixed
         and repairs, (fixed, repairs))

    # B6 example verification runs the code (and catches a wrong answer)
    ok = code_spec.verify_examples(
        "def add(a, b):\n    return a + b\n",
        [{"expr": "add(2, 3)", "expected": "5"}], ARCHIVE)
    bad = code_spec.verify_examples(
        "def add(a, b):\n    return a - b\n",
        [{"expr": "add(2, 3)", "expected": "5"}], ARCHIVE)
    gate("B6 examples execute",
         ok["passed"] == 1 and bad["passed"] == 0, (ok, bad))

    # B7 end to end: the spec-only task passes through generate
    row = try_task("fn_spec_only", "template")
    gate("B7 spec-only task passes", row["pass"],
         [c for c in row["checks"] if c["ok"] is False])


try:
    main()
finally:
    shutil.rmtree(WORK, ignore_errors=True)

print("\nCODEGEN-EVAL-TEST %d pass, %d fail" % (PASS, FAIL))
print("CODEGEN-EVAL-TEST-DONE")
sys.exit(1 if FAIL else 0)
