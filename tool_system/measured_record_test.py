"""The runner writes the table it measured, and the page cannot show it stale.

`docs/reference/suites.md` said of itself that its numbers were copied from
`docs/_generated/measured.json` rather than recomputed. That was true, and it was
the whole problem: nothing recomputed the file either. On 08/12/26 the page
carried a 900 s `bash_test` red for a suite that runs in four seconds,
`codegate_test` at "FAILS: 8" from before its fix, and "not recorded" for every
suite the recent rounds had actually worked on - so the first page a reader
checks was describing code from days earlier and had no way to say so.

The runner records now, and every record carries the digest of the suite it
measured, so an edit cannot leave a green line behind. This suite holds both
halves: the record merges rather than replaces, because `-k` measures some of the
table, and the page reads five different things where it used to read two.
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import gen_docs        # noqa: E402
import run_suites      # noqa: E402

ok = True


def check(name, cond, note=""):
    global ok
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                       ("  [%s]" % str(note)[:200]) if note else ""))
    ok = ok and bool(cond)


WORK = tempfile.mkdtemp(prefix="measured_record_")
FIX = os.path.join(WORK, "suites")
os.makedirs(FIX)
JSON = os.path.join(WORK, "measured.json")


def suite(name, text):
    path = os.path.join(FIX, name)
    with open(path, "w") as fh:
        fh.write('"""%s."""\n' % text)
    return path


def row(page, stem):
    for line in page.split("\n"):
        if "fixture/%s.py" % stem in line:
            return line
    return ""


ALPHA = suite("alpha_test.py", "The first fixture")
BETA = suite("beta_test.py", "The second fixture")
GAMMA = suite("gamma_test.py", "A suite no run has measured")

# 1. a run writes a record per suite, carrying what the run said and what it read
wrote, known = run_suites.record(
    JSON,
    [("tool_system/alpha_test.py", 0, "PASS", "ALPHA-DONE 3/3",
      run_suites.digest(ALPHA)),
     ("tool_system/beta_test.py", 1, "FAIL", "BETA-DONE fails=2",
      run_suites.digest(BETA))],
    "/tmp/python3")
check("a run writes one record for each suite it measured", wrote == 2, wrote)
blob = json.load(open(JSON))
alpha = blob["suites"]["alpha_test"]
check("the record keeps the result, the verdict and the digest",
      alpha["result"] == "ALPHA-DONE 3/3" and alpha["status"] == "pass"
      and len(alpha["sha256"]) == 64 and bool(alpha["recorded"]),
      json.dumps(alpha)[:180])
check("the file says which interpreter measured it",
      blob.get("interpreter") == "/tmp/python3", blob.get("interpreter"))

# 2. a narrower run keeps the records it did not measure
run_suites.record(
    JSON,
    [("tool_system/beta_test.py", 0, "PASS", "BETA-DONE 0",
      run_suites.digest(BETA))],
    "/tmp/python3")
blob = json.load(open(JSON))
check("a later run merges instead of replacing",
      "alpha_test" in blob["suites"] and "beta_test" in blob["suites"],
      sorted(blob["suites"]))
check("and the record it did measure is replaced",
      blob["suites"]["beta_test"]["result"] == "BETA-DONE 0",
      blob["suites"]["beta_test"]["result"])

# 3. the page over the fixtures: recorded, unrecorded, then edited
gen_docs.TEST_ROOTS = [(FIX, "fixture", "this runner")]
page = gen_docs.page_suites(JSON)
check("an unchanged suite reads as the run that measured it",
      "ALPHA-DONE 3/3" in row(page, "alpha_test")
      and "changed since" not in row(page, "alpha_test"),
      row(page, "alpha_test"))
check("a suite no run has measured says so",
      "not recorded" in row(page, "gamma_test"), row(page, "gamma_test"))

# a file another repository's runner owns is not neglect
gen_docs.TEST_ROOTS = [(FIX, "fixture", "the sibling package's own runner")]
page = gen_docs.page_suites(JSON)
check("a file another runner records says whose, rather than reading neglected",
      "recorded by the sibling package's own runner" in row(page, "gamma_test"),
      row(page, "gamma_test"))
gen_docs.TEST_ROOTS = [(FIX, "fixture", "this runner")]
page = gen_docs.page_suites(JSON)

suite("alpha_test.py", "The first fixture, edited after it was measured")
page = gen_docs.page_suites(JSON)
check("a suite edited since its record is marked changed, not green",
      "changed since it was recorded" in row(page, "alpha_test"),
      row(page, "alpha_test"))

# 4. a skipped suite is not a failed one
run_suites.record(
    JSON,
    [("tool_system/beta_test.py", 1, "SKIP",
      "needs torch: rerun with --python <interpreter that has it>",
      run_suites.digest(BETA))],
    "/tmp/python3")
page = gen_docs.page_suites(JSON)
check("a skipped suite reads as skipped rather than unclean",
      "skipped:" in row(page, "beta_test")
      and "(exit" not in row(page, "beta_test"),
      row(page, "beta_test"))

# 5. a failing suite still says its exit
run_suites.record(
    JSON,
    [("tool_system/gamma_test.py", 1, "FAIL", "GAMMA-DONE fails=1",
      run_suites.digest(GAMMA))],
    "/tmp/python3")
page = gen_docs.page_suites(JSON)
check("a failing suite says its exit beside its own count",
      "GAMMA-DONE fails=1 (exit 1)" in row(page, "gamma_test"),
      row(page, "gamma_test"))

# 6. the counts name each kind rather than folding them together
summary = [ln for ln in page.split("\n") if "files:" in ln]
summary = summary[0] if summary else ""
check("the counts name every kind of answer",
      "1 skipped" in summary and "1 changed since recorded" in summary
      and "1 not clean" in summary and "0 never recorded" in summary,
      summary)

shutil.rmtree(WORK, ignore_errors=True)
print("MEASURED-RECORD-DONE fails=%d" % (0 if ok else 1))
sys.exit(0 if ok else 1)
