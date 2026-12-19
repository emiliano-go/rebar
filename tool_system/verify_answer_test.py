"""Adversarial regressions for the citation/grounding checker."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_answer  # noqa: E402

WORK = tempfile.mkdtemp(prefix="rebar_verify_answer_")
DATA = os.path.join(WORK, "data")
os.makedirs(DATA)
SPEC = {"fields": {"title": "s", "value": "n"}}
REC = {"id": 7, "title": "Widget", "item": "w", "value": 12, "secret": "old"}
REG = os.path.join(WORK, "registry.json")
ARCH = os.path.join(DATA, "items.json")
with open(ARCH, "w", encoding="utf-8") as fh:
    json.dump([REC], fh)
with open(REG, "w", encoding="utf-8") as fh:
    json.dump({"tools": [{"name": "items", "archive": "items.json",
                          "fields": SPEC["fields"]}]}, fh)
GOOD = verify_answer.digest_of("items", REC, SPEC)
FAILS = []


def run(name, answer, want):
    path = os.path.join(WORK, "answer.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(answer, fh)
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "verify_answer.py"), path,
         "--data", DATA, "--registry", REG],
        capture_output=True, text=True, timeout=60)
    ok = proc.returncode == want
    print("%s %-46s exit=%d want=%d" % ("PASS" if ok else "FAIL", name,
                                       proc.returncode, want))
    if not ok:
        FAILS.append(name)
        print(proc.stdout + proc.stderr)


run("A1 valid citation", {"evidence": [
    {"tool": "items", "id": 7, "digest": GOOD}]}, 0)
run("A3 no citations", {"answer": "the total is 999"}, 2)
run("A4 Totem-only is ungrounded", {"evidence": [
    {"tool": "totem", "id": "m1", "source": "totem"}]}, 1)
run("A6 wrong stated answer", {"answer": "the value is 999", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
run("A7 undeclared field stated", {"answer": "the secret is 'old'", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
run("A8 id '07' matches record 7", {"evidence": [
    {"tool": "items", "id": "07", "digest": GOOD}]}, 0)
run("A10 non-object answer", [{"tool": "items", "id": 7, "digest": GOOD}], 2)

print("VERIFY-ANSWER-%s" % ("OK" if not FAILS else "FAILED"))
sys.exit(1 if FAILS else 0)
