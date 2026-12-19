"""Unreachable code is not kept in the engine.

A statement after a ``return``/``raise``/``continue``/``break`` in the same
block never runs. It is how a leftover experiment survives a refactor: the
new early return is added above, the old tail keeps its variables and its
imports, and nothing fails because nothing executes. The real example this
gate was written for was a whole stale block at the end of an answer helper
that still called an old two-argument signature - dead, but still read by
anyone auditing the file.

The rule is deliberately structural (AST, one block at a time), so it says
nothing about style: a ``return`` inside an ``if`` followed by code in the
function body is the normal shape and is not reported.
"""
import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Directories that ship to a user. Suites and benchmark harnesses are not
# scanned: a script may deliberately keep a dead tail for a measurement.
PRODUCTION = ("organ", "core_py", "model")

TERMINATORS = (ast.Return, ast.Raise, ast.Continue, ast.Break)


def _sources():
    for d in PRODUCTION:
        base = os.path.join(ROOT, d)
        if not os.path.isdir(base):
            continue
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = [x for x in dirs
                       if x not in ("__pycache__", "target", "tests")]
            for name in sorted(files):
                if not name.endswith(".py"):
                    continue
                if name.endswith(("_test.py", "_battery.py")):
                    continue
                path = os.path.join(dirpath, name)
                yield os.path.relpath(path, ROOT), path


def _unreachable(tree):
    """Line numbers of statements that follow a terminator in one block."""
    out = []
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            body = getattr(node, field, None)
            if not isinstance(body, list):
                continue
            for stmt, nxt in zip(body, body[1:]):
                if isinstance(stmt, TERMINATORS):
                    out.append(nxt.lineno)
                    break
    return out


def test_no_statement_follows_a_terminator():
    offenders = []
    for rel, path in _sources():
        with open(path, encoding="utf-8") as fh:
            try:
                tree = ast.parse(fh.read())
            except SyntaxError:  # a broken file is another gate's job
                continue
        for lineno in _unreachable(tree):
            offenders.append("%s:%d" % (rel, lineno))
    assert not offenders, (
        "unreachable statement(s) after return/raise/continue/break "
        "(delete the dead tail or make it reachable):\n"
        + "\n".join(offenders))
