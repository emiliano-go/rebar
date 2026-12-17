"""Two-tier grounding gate regression tests.

Tier A anchors (numbers, dates, versions, code, proper nouns) must survive
verbatim and negation polarity must not flip. Tier B predicates may vary
only by morphological normalisation or a curated synonym pair. A rejected
candidate falls back to the verbatim source sentence.

No network, no engine, no LLM: the functions are called directly.

Run: .venv/bin/python tool_system/grounding_tier_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import web_fetch  # noqa: E402

fail = 0
gate = web_fetch._gate
fallback = getattr(web_fetch, "_grounded_or_verbatim", None)


def chk(name, cond, detail=""):
    global fail
    tail = (" :: " + detail) if detail and not cond else ""
    print(("PASS " if cond else "FAIL ") + name + tail)
    if not cond:
        fail += 1


BASH = "Bash was developed for Unix-like operating systems"
BASH_SHELL = "Bash is an interactive command interpreter"


# --- 1. Tier B: a lemmatised change is accepted ---------------------------
chk("accepts a lemmatised predicate",
    gate("The command created files", "The command creates files"),
    "created / creates")

# --- 2. Tier B: a curated synonym is accepted -----------------------------
chk("accepts a curated synonym",
    gate("Bash was built for Unix-like operating systems", BASH),
    "developed -> built")

# --- 3. Tier B: a synonym outside the curated map is rejected -------------
chk("rejects an uncurated synonym",
    not gate("Bash was invented for Unix-like operating systems", BASH),
    "developed -> invented")

# --- 4. Tier A: a dropped anchor is rejected ------------------------------
chk("rejects a dropped proper-noun anchor",
    not gate("Bash was developed for operating systems", BASH),
    "Unix dropped")

# --- 5. Tier A: an altered number is rejected -----------------------------
chk("rejects an altered number",
    not gate("Python 3.12 is fast", "Python 3.11 is fast"), "3.11 -> 3.12")

# --- 6. Tier A: an added number is rejected -------------------------------
chk("rejects an added number",
    not gate("Bash 5 is fast", "Bash is fast"), "5 added")

# --- 7. Tier A: flipped negation is rejected ------------------------------
# No anchor changes here: only the negation status can catch it.
chk("rejects flipped negation",
    not gate("The tool is fast", "The tool is not fast"), "not dropped")
chk("rejects an added negation",
    not gate("Bash does not support Windows", "Bash supports Windows"),
    "not added")

# --- 8. Tier A: an added proper noun is rejected --------------------------
chk("rejects an added proper noun",
    not gate("Bash is an interactive Linux command interpreter", BASH_SHELL),
    "Linux added")

# --- 9. Fail closed: a rejected candidate yields the verbatim sentence ---
if fallback is None:
    chk("falls back to verbatim on rejection", False, "no _grounded_or_verbatim")
else:
    chk("falls back to verbatim on rejection",
        fallback("Bash is an interactive Linux command interpreter",
                 BASH_SHELL) == BASH_SHELL)
    chk("keeps an accepted candidate",
        fallback("Bash was built for Unix-like operating systems", BASH)
        == "Bash was built for Unix-like operating systems")

print("GROUNDING-TIER-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
