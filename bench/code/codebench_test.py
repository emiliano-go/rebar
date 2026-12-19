#!/usr/bin/env python3
"""Checks for the codebench harness: the parts a wrong answer would hide in.

Run: python3 -m pytest bench/code/codebench_test.py -q
"""
import ast
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import codebench as cb  # noqa: E402


def test_wilson_bounds():
    p, lo, hi = cb.wilson(0, 0)
    assert (p, lo, hi) == (0.0, 0.0, 0.0)
    p, lo, hi = cb.wilson(5, 10)
    assert abs(p - 0.5) < 1e-9 and 0 < lo < p < hi < 1


def test_mutation_is_semantic_and_located():
    src = "def f(a, b):\n    if a == b:\n        return a + 1\n    return 0\n"
    out, line = cb.mutated_source(src)
    assert out is not None
    assert ast.dump(ast.parse(out)) != ast.dump(ast.parse(src))
    assert line >= 1
    # the reported line is the line that actually differs
    old, new = src.splitlines(), out.splitlines()
    diff = [i + 1 for i, (a, b) in enumerate(zip(old, new)) if a != b]
    assert diff and abs(diff[0] - line) <= 1, (diff, line)


def test_mutation_is_deterministic():
    src = "def g(x):\n    return x < 10 and x != 3\n"
    assert cb.mutated_source(src) == cb.mutated_source(src)


def test_qa_tasks_are_held_out_and_absent_probes_do_not_exist():
    repo = os.path.join(os.path.dirname(os.path.dirname(HERE)), "training")
    names = {s["name"] for s in cb.repo_symbols(repo)}
    tasks = cb.build_qa([repo], per_repo=3)
    absent = [t for t in tasks if t["kind"] == "absent"]
    assert absent
    for t in absent:
        probe = t["q"].rsplit("`", 2)[1]
        assert probe not in names
    assert tasks == cb.build_qa([repo], per_repo=3)      # deterministic


def test_extract_code_prefers_fence_and_keeps_entry():
    prompt = "def add(a, b):\n"
    ans = "```python\n    return a + b\n```"
    code = cb.extract_code(ans, prompt, "add")
    assert "def add(" in code and "return a + b" in code


def test_repoedit_fixtures_fail_before_and_pass_after_the_gold_fix():
    for task in cb.build_repoedit():
        dest = tempfile.mkdtemp(prefix="cb_test_")
        cb.materialize_repo(task, dest)
        ok, _ = cb.pytest_one(dest, task["test"])
        assert not ok, task["name"]                       # the bug is real
        path = os.path.join(dest, task["module"])
        src = open(path).read().replace(task["broken"], task["fix"])
        open(path, "w").write(src)
        ok, out = cb.pytest_one(dest, task["test"])
        assert ok, (task["name"], out)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
