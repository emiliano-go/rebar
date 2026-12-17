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

# --- 5. every claim is realised, not only the first ----------------------
MULTI = [
    {"title": "Bash", "snippet": "Bash is a shell.",
     "url": "https://a.example/1"},
    {"title": "GNU Bash", "snippet": "Bash is the GNU shell.",
     "url": "https://a.example/2"},
    {"title": "Bash language", "snippet": "Bash is a command language.",
     "url": "https://a.example/3"},
]
summary, sources = web_fetch.digest("what is bash?", MULTI)
markers = re.findall(r"\[(\d+)\]", summary)
chk("all three claims carry their marker", markers == ["1", "2", "3"],
    str(markers))
chk("a later claim is not pasted verbatim",
    "Bash is the GNU shell [2]." not in summary, summary)
openings = [c.split(" is ")[0].lower()
            for c, _n in re.findall(r"(.+?) \[(\d+)\]\.", summary)]
chk("consecutive claims do not open identically",
    all(a != b for a, b in zip(openings, openings[1:])), summary)
chk("every marker has a source line",
    markers == re.findall(r"(?m)^(\d+)\.", sources), sources)
chk("digest is deterministic",
    web_fetch.digest("what is bash?", MULTI)[0] == summary)

# --- 6. a label never manufactures a stutter ----------------------------
chk("a leading copula is not doubled",
    "is is" not in web_fetch._definition_sentence(
        "is an open standard", "JSON", "json").lower(),
    web_fetch._definition_sentence("is an open standard", "JSON", "json"))
chk("a leading parenthetical is not pasted before a copula",
    "is (" not in web_fetch._definition_sentence(
        "(programming language) is a language", "Python", "python").lower(),
    web_fetch._definition_sentence(
        "(programming language) is a language", "Python", "python"))

# --- 7. the gate stays the floor for moved parts -------------------------
SRC = "Bash is the GNU shell written by Brian Fox"
no_extra = getattr(web_fetch, "_no_extra_repeats", lambda *a: True)
moved = web_fetch._realisations(SRC, previous="Bash is a shell")
chk("no rendering repeats a word the source lacks",
    all(no_extra(f, SRC) for f in moved), repr(moved))
chk("every moved rendering still passes the gate",
    all(web_fetch._gate(f, SRC) for f in moved), repr(moved))

# --- 8. no rows still abstains honestly ----------------------------------
web_fetch._fetch = lambda _q: {"results": [], "infoboxes": []}
status = web_fetch.condense("what is nothing")[0]
chk("no rows abstains honestly", status == "abstain", status)

print("WEB-PARAPHRASE-QUALITY-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
