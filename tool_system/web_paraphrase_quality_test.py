"""Quality regression tests for no-clause web paraphrases.

The condenser must be able to say a claim in a second honest shape even when
the claim has no movable trailing clause. A stuttered copula ("X is is Y") or
a repeated subject ("X is x is Y") is repaired by keeping every content word
and only dropping a stopword copula or adding an appositive "or". The
grounding gate decides every rendering, and a rejected one falls back to the
verbatim sentence.

No network, no engine, no LLM: the functions are called directly.

Run: .venv/bin/python tool_system/web_paraphrase_quality_test.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import web_fetch  # noqa: E402

fail = 0
STUTTER = ("HTTP is is an application layer protocol in the Internet "
           "protocol suite")
APPOS = ("Python (programming language) is python is a high-level "
         "general-purpose language")
HTTP_URL = "https://en.wikipedia.org/wiki/HTTP"
QUARK_URL = "https://en.wikipedia.org/wiki/Quark"


def chk(name, cond, detail=""):
    global fail
    tail = (" :: " + detail) if detail and not cond else ""
    print(("PASS " if cond else "FAIL ") + name + tail)
    if not cond:
        fail += 1


# --- 1. a claim with no movable clause still gets a second rendering ------
forms = web_fetch._realisations(STUTTER, first=True)
chk("no-clause stutter has a second rendering", len(forms) >= 2, repr(forms))
chk("the stutter is repaired",
    "HTTP is an application layer protocol in the Internet protocol suite"
    in forms, repr(forms))
for f in forms:
    chk("every stutter rendering passes the gate",
        web_fetch._gate(f, STUTTER), f)

# --- 2. a repeated subject becomes an apposition --------------------------
aforms = web_fetch._realisations(APPOS, first=True)
chk("repeated subject gets an apposition",
    any("or Python" in f for f in aforms), repr(aforms))
for f in aforms:
    chk("every apposition rendering passes the gate",
        web_fetch._gate(f, APPOS), f)

# --- 3. the gate rejects lost anchors or substituted content -------------
chk("gate rejects a dropped anchor",
    not web_fetch._gate(STUTTER.replace("HTTP ", ""), STUTTER),
    STUTTER.replace("HTTP ", ""))
chk("gate rejects a substituted content word",
    not web_fetch._gate(STUTTER.replace("protocol", "system"), STUTTER),
    STUTTER.replace("protocol", "system"))

# --- 4. markers and sources stay aligned after a repaired claim ----------
summary, sources = web_fetch.digest("what is http?", [
    {"title": "Hypertext Transfer Protocol", "snippet": STUTTER + ".",
     "url": HTTP_URL},
    {"title": "Quark (particle)",
     "snippet": "A quark is a type of elementary particle.", "url": QUARK_URL},
])
markers = re.findall(r"\[(\d+)\]", summary)
numbers = re.findall(r"(?m)^(\d+)\.", sources)
chk("markers are numbered in order", markers == ["1", "2"], str(markers))
chk("sources are numbered in order", numbers == ["1", "2"], str(numbers))
chk("every marker has a source", markers == numbers,
    "%s vs %s" % (markers, numbers))
chk("sources block keeps its shape",
    sources.splitlines() == [
        "1. [Hypertext Transfer Protocol](%s)" % HTTP_URL,
        "2. [Quark (particle)](%s)" % QUARK_URL,
    ], repr(sources))
chk("the repaired claim is the one cited",
    "HTTP is an application layer protocol" in summary, summary)

print("WEB-PARAPHRASE-QUALITY-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
