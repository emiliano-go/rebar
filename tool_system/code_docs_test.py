#!/usr/bin/env python3
"""Pinning suite: code-intent questions over the ingested docs archive.

Ingests /home/eclipse/Documents/bash-test into a scratch ToolCtl and checks
that _docs_code_example returns the canonical, cited <pre> template for each
topic (regression: "example" as a query word used to make unrelated gettext
blocks win on inverse-document frequency; "for" being stopworded used to
lose to the until/while templates on document order).

Exit 0 iff every check passes. Run: .venv/bin/python tool_system/code_docs_test.py
"""
import os
import shutil
import sys
import tempfile

os.environ["REBAR_TOTEM"] = "0"
TMP = tempfile.mkdtemp(prefix="rebar_code_docs_")
os.environ["REBAR_DATA_ROOT"] = TMP
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))

import rebartools.tool_ctl as tc  # noqa: E402

ctl = tc.ToolCtl(user="codetest", data=TMP)
ing = ctl._docs_ingest("/home/eclipse/Documents/bash-test")
if ing.get("status") != "done":
    print("INGEST FAILED:", ing)
    sys.exit(1)

# (prompt, [must contain], [must NOT contain])
CASES = [
    ("show me an example of a case statement in bash",
     ["case word in", "esac", "3.2.5.2 Conditional Constructs",
      "From Bash Reference Manual.html"],
     ["example.pot"]),
    ("how do I redirect output to a file",
     ["[n]>[|]word", "3.6.2 Redirecting Output"],
     []),
    ("show me the code in sample.py",
     ["def greet", "From sample.py"],
     []),
    ("give me a code example of a for loop in bash",
     ["for name [ [in words", "3.2.5.1 Looping Constructs"],
     ["until test-commands", "while test-commands"]),
    ("example of how a trap works in bash",
     ["trap [-lpP]", "4.1 Bourne Shell Builtins"],
     ["TEXTDOMAIN=example"]),
    ("how do I make the script exit on error",
     [">word 2>&1", "3.6.4 Redirecting Standard Output"],
     []),
]

fail = 0
for prompt, must, must_not in CASES:
    out = ctl._docs_code_example(prompt)
    ok = True
    if not out:
        print(f"FAIL (no answer): {prompt}")
        ok = False
    else:
        _status, text, _span = out
        if "```" not in text:
            print(f"FAIL (no fenced block): {prompt}")
            ok = False
        for m in must:
            if m not in text:
                print(f"FAIL (missing {m!r}): {prompt}")
                ok = False
        for m in must_not:
            if m in text:
                print(f"FAIL (unexpected {m!r}): {prompt}")
                ok = False
    print(("PASS " if ok else "FAIL ") + prompt)
    fail += 0 if ok else 1

for prompt in ["hello there", "what is the refund policy"]:
    out = ctl._docs_code_example(prompt)
    ok = out is None
    print(("PASS " if ok else "FAIL ") + prompt + " (falls through)")
    fail += 0 if ok else 1

shutil.rmtree(TMP, ignore_errors=True)
print(f"{'ALL PASS' if fail == 0 else str(fail) + ' FAILURES'}")
sys.exit(1 if fail else 0)
