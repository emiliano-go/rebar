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
REC2 = {"id": 8, "title": "Gadget", "item": "g", "value": 8, "secret": "new"}
REG = os.path.join(WORK, "registry.json")
ARCH = os.path.join(DATA, "items.json")


def write_arch(rows):
    with open(ARCH, "w", encoding="utf-8") as fh:
        json.dump(rows, fh)


write_arch([REC, REC2])
with open(REG, "w", encoding="utf-8") as fh:
    json.dump({"tools": [{"name": "items", "archive": "items.json",
                          "fields": SPEC["fields"]}]}, fh)
GOOD = verify_answer.digest_of("items", REC, SPEC)
GOOD2 = verify_answer.digest_of("items", REC2, SPEC)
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
run("A2 valid union total", {"answer": "the total is 20", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD},
    {"tool": "items", "id": 8, "digest": GOOD2}]}, 0)
run("A2b wrong union total", {"answer": "the total is 999", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD},
    {"tool": "items", "id": 8, "digest": GOOD2}]}, 1)
run("A2c duplicate citation", {"answer": "the title is Widget", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD},
    {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
run("A2c2 duplicate does not inflate total", {
    "answer": "the total is 24", "evidence": [
        {"tool": "items", "id": 7, "digest": GOOD},
        {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
run("A2d correct count", {"answer": "the count is 2", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD},
    {"tool": "items", "id": 8, "digest": GOOD2}]}, 0)
run("A2e wrong count", {"answer": "the count is 3", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD},
    {"tool": "items", "id": 8, "digest": GOOD2}]}, 1)
run("A2f claim about absent field", {"answer": "the owner is nobody", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
run("A3 no citations", {"answer": "the total is 999"}, 2)
run("A4 Totem-only is ungrounded", {"evidence": [
    {"tool": "totem", "id": "m1", "source": "totem"}]}, 1)
run("A6 wrong stated answer", {"answer": "the value is 999", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
run("A7 undeclared field stated", {"answer": "the secret is 'old'", "evidence": [
    {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
run("A8 id '07' matches record 7", {"evidence": [
    {"tool": "items", "id": "07", "digest": GOOD}]}, 0)
write_arch([dict(REC, secret="changed"), REC2])
run("A9 undeclared field change invalidates digest", {"evidence": [
    {"tool": "items", "id": 7, "digest": GOOD}]}, 1)
write_arch([REC, REC2])
run("A10 non-object answer", [{"tool": "items", "id": 7, "digest": GOOD}], 2)


def check(name, ok):
    print("%s %-46s" % ("PASS" if ok else "FAIL", name))
    if not ok:
        FAILS.append(name)


check("A11 digest ignores mapping order",
      verify_answer.digest_of("items", {"id": 7, "a": 1, "b": 2}, SPEC)
      == verify_answer.digest_of("items", {"b": 2, "id": 7, "a": 1}, SPEC))
check("A12 digest keeps JSON types distinct",
      len({verify_answer.digest_of("items", {"id": 7, "value": v}, SPEC)
           for v in (1, 1.0, True, "1")}) == 4)
check("A13 union_check accepts a correct aggregate over unique records",
      verify_answer.union_check(
          {"answer": "the total is 20"},
          [{"tool": "items", "id": 7, "record": REC},
           {"tool": "items", "id": 8, "record": REC2}],
          {"items": SPEC}) == [])
check("A14 union_check refuses a duplicated citation",
      any("more than once" in problem for problem in verify_answer.union_check(
          {"answer": "the title is Widget"},
          [{"tool": "items", "id": 7, "record": REC},
           {"tool": "items", "id": 7, "record": REC}],
          {"items": SPEC})))

print("VERIFY-ANSWER-%s" % ("OK" if not FAILS else "FAILED"))
sys.exit(1 if FAILS else 0)
