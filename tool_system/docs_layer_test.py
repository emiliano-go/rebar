#!/usr/bin/env python3
"""Pinning suite: explain-own-code defect (16/12/2026).

When a person pastes their own code and asks Rebar to explain it, the
archive must quote and explain THEIR snippet — not answer with an
unrelated Bash example from the ingested manual.

Cases:
  1. "explain this code" + inline Python snippet -> quotes + explains
     the snippet, no manual citation, no Bash example.
  2. "explain this code" + fenced python block -> same.
  3. Non-Bash language question ("show me a python example ...") ->
     answered from the Python documents in the corpus when they bear on
     it, and never with a Bash manual example (the archive is asked for
     the language the person named).
  4. Bash manual question -> still returns the cited Bash example.

Exit 0 iff every check passes.
Run: .venv/bin/python tool_system/docs_layer_test.py
"""
import os
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
TMP = tempfile.mkdtemp(prefix="rebar_docs_layer_")
os.environ["REBAR_DATA_ROOT"] = TMP
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

import rebartools.tool_ctl as tc  # noqa: E402

ctl = tc.ToolCtl(user="doctest", data=TMP)
ing = ctl._docs_ingest("/home/eclipse/Documents/bash-test")
if ing.get("status") != "done":
    print("INGEST FAILED:", ing)
    sys.exit(1)


def check(name, prompt, must, must_not, expect_none=False):
    out = ctl._docs_code_example(prompt)
    if expect_none:
        if out is None:
            print(f"PASS {name}")
            return True
        print(f"FAIL {name}: expected no manual answer, got: {out!r:.200}")
        return False
    if not out:
        print(f"FAIL {name}: no answer for {prompt!r}")
        return False
    text = out[1] if isinstance(out, tuple) else str(out)
    ok = True
    for m in must:
        if m not in text:
            print(f"FAIL {name}: missing {m!r}")
            ok = False
    for m in must_not:
        if m in text:
            print(f"FAIL {name}: must not contain {m!r}")
            ok = False
    if ok:
        print(f"PASS {name}")
    return ok


results = [
    check(
        "own python snippet inline",
        "explain this code: def greet(n):\n    return 'hi ' + n",
        ["def greet(n):", "return 'hi ' + n", "What it does"],
        ["case word in", "Bash Reference Manual", "esac"],
    ),
    check(
        "own python snippet fenced",
        "explain this code:\n```python\nx = 1\nprint(x)\n```",
        ["x = 1", "print(x)", "What it does"],
        ["case word in", "Bash Reference Manual", "esac"],
    ),
    check(
        "non-bash language: never a bash manual example",
        "show me a python example of a for loop",
        ["```python"],
        ["for name [ [in words", "Bash Reference Manual"],
    ),
    check(
        "bash manual still works",
        "give me a code example of a for loop in bash",
        ["for name [ [in words", "3.2.5.1 Looping Constructs"],
        ["until test-commands"],
    ),
]

sys.exit(0 if all(results) else 1)
