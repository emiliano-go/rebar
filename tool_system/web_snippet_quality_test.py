"""Source-quality regression tests for the web lookup condenser.

The condenser must not turn a junk search snippet into a confident
definition. These tests feed fake proxy rows (no network, no engine, no
LLM) and pin the three live failures:

1. a date-led fragment was rewritten as "Bash is 22 sep 2020";
2. a snippet that only repeated the subject became a cited "Bash [2]";
3. a Spanish article joined an English answer.

It also pins the honest paths: one good row still answers, and when every
row is rejected the condenser abstains instead of answering badly.

Run: .venv/bin/python tool_system/web_snippet_quality_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import web_fetch  # noqa: E402

fail = 0


def chk(name, cond, detail=""):
    global fail
    tail = (" :: " + str(detail)) if detail and not cond else ""
    print(("PASS " if cond else "FAIL ") + name + tail)
    if not cond:
        fail += 1


def row(title, snippet, url):
    return {"title": title, "snippet": snippet, "url": url}


def lookup(query, rows):
    # the proxy carries result text in "content"; _rows() maps it to "snippet"
    results = [{"title": r["title"], "content": r["snippet"], "url": r["url"]}
               for r in rows]
    web_fetch._fetch = lambda _q: {"results": results, "infoboxes": []}
    return web_fetch.condense(query)


BASH_GOOD = row(
    "Bash (Unix shell)",
    "Bash is an interactive command interpreter and command language "
    "developed for Unix-like operating systems.",
    "https://en.wikipedia.org/wiki/Bash_(Unix_shell)")
BASH_DATE = row(
    "Bash",
    "22 sep 2020 Bash 5.0 was released with new shell options.",
    "https://example.com/bash-date")
BASH_SUBJECT = row("Bash shell", "Bash", "https://example.com/bash-subject")
BASH_ELLIPSIS = row("Bash shell", "Bash ... Bash is a command language.",
                    "https://example.com/bash-ellipsis")
QUARK_GOOD = row(
    "Quark",
    "A quark is a type of elementary particle and a fundamental "
    "constituent of matter.",
    "https://en.wikipedia.org/wiki/Quark")
QUARK_SUBJECT = row("Quark (particle)", "Quark is",
                    "https://example.com/quark-subject")
QUARK_ES = row(
    "Cuark",
    "En física de partículas, los cuarks o quarks son los fermiones "
    "elementales masivos que constituyen la materia.",
    "https://es.wikipedia.org/wiki/Cuark")

# --- 1. a date-led fragment is not a claim --------------------------------
st, value, _src, _hits = lookup("what is bash?", [BASH_DATE])
chk("date-led snippet alone abstains", st == "abstain", (st, value))
chk("no invented 'Bash is <date>' claim", "Bash is 22" not in value, value)

# --- 2. a snippet that only restates the subject adds nothing ------------
st, value, _src, hits = lookup("what is bash?", [BASH_GOOD, BASH_SUBJECT])
chk("subject-only snippet is not cited",
    all("bash-subject" not in h["url"] for h in hits), hits)
chk("no bare 'Bash [2]' bullet", "Bash [2]" not in value, value)

st, value, _src, _hits = lookup("what is bash?", [BASH_ELLIPSIS])
chk("subject-only lead after condensation abstains", st == "abstain",
    (st, value))

st, value, _src, hits = lookup("what is a quark?", [QUARK_GOOD,
                                                    QUARK_SUBJECT])
chk("subject plus copula is not cited",
    all("quark-subject" not in h["url"] for h in hits), hits)

# --- 3. language agreement between question and source ------------------
st, value, _src, hits = lookup("what is a quark?", [QUARK_GOOD, QUARK_ES])
chk("Spanish source dropped for an English question",
    all("es.wikipedia.org" not in h["url"] for h in hits), hits)
chk("Spanish text absent from the English answer",
    "física" not in value and "fermiones" not in value, value)

st, value, _src, _hits = lookup("what is a quark?", [QUARK_ES])
chk("Spanish-only row abstains for an English question", st == "abstain",
    (st, value))
chk("language abstain says what was missing",
    "English" in value or "language" in value, value)

# --- 4. a good row still produces an honest answer -----------------------
st, value, _src, hits = lookup("what is a quark?", [QUARK_GOOD])
chk("good row still answers", st == "answer", (st, value))
chk("good answer keeps the definition",
    "elementary particle" in value and "[1]" in value, value)

# --- 5. every row bad: abstain, never answer badly -----------------------
st, value, _src, hits = lookup("what is bash?",
                              [BASH_DATE, BASH_SUBJECT, QUARK_ES])
chk("all-bad rows abstain", st == "abstain", (st, value))
chk("all-bad rows cite nothing", not hits, hits)

print("WEB-SNIPPET-QUALITY-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
