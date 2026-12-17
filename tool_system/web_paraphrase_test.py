"""Surface-realisation regression tests for the web lookup condenser.

The same cited claim may be said in more than one honest shape: Tier A
anchors must survive exactly, Tier B predicates may vary only through
inflection or the curated synonyms, and the choice must be stable per
source URL. No network, no engine, no LLM: the functions are called
directly.

Run: .venv/bin/python tool_system/web_paraphrase_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import web_fetch  # noqa: E402

fail = 0
BASH = ("Bash is an interactive command interpreter and command language "
        "developed for Unix-like operating systems")
URL = "https://en.wikipedia.org/wiki/Bash_(Unix_shell)"
OTHER_URLS = ("https://example.org/bash", "https://www.gnu.org/software/bash/",
              "https://man7.org/linux/man-pages/man1/bash.1.html")


def chk(name, cond, detail=""):
    global fail
    tail = (" :: " + detail) if detail and not cond else ""
    print(("PASS " if cond else "FAIL ") + name + tail)
    if not cond:
        fail += 1


def fn(name):
    return getattr(web_fetch, name, None)


realisations = fn("_realisations") or (lambda *a, **k: [])
gate = fn("_gate") or (lambda *a, **k: False)
realise = fn("_realise") or (lambda *a, **k: "")

# --- 1. several honest shapes, verbatim always one of them ----------------
forms = realisations(BASH, first=True)
chk("at least 4 distinct renderings", len(set(forms)) >= 4, repr(forms))
chk("verbatim sentence is a rendering", BASH in forms, repr(forms))
chk("a reordered rendering exists", any(f != BASH for f in forms), repr(forms))

# --- 2. every rendering passes the grounding gate ------------------------
for f in forms:
    chk("gate keeps the claim grounded", gate(f, BASH), f)

# --- 3. the gate's two tiers: curated variation vs lost anchors ----------
# Tier B: a curated synonym may replace a predicate ...
curated = BASH.replace("developed", "built")
chk("curated synonym is accepted", gate(curated, BASH), curated)
# ... but an uncurated one may not.
uncurated = BASH.replace("developed", "invented")
chk("uncurated synonym is rejected", not gate(uncurated, BASH), uncurated)
# Tier A: an anchor (here the proper noun Unix) may never disappear.
bad_drop = BASH.replace("Unix-like ", "")
chk("dropped anchor is rejected", not gate(bad_drop, BASH), bad_drop)

# --- 4. the chosen rendering is always a gated one ------------------------
chosen = realise(BASH, URL, first=True)
chk("realise returns an accepted rendering", chosen in forms and gate(chosen, BASH),
    repr(chosen))

# --- 5. the [n] marker and the sources block are unchanged ----------------
hits = [{"title": "Bash (Unix shell)", "snippet": BASH + ".", "url": URL},
        {"title": "GNU Bash", "snippet": "Bash is the GNU shell.",
         "url": "https://www.gnu.org/software/bash/"}]
summary, sources = web_fetch.digest("what is bash?", hits)
chk("citation markers are unchanged",
    summary.endswith(" [1].") or " [1]." in summary and " [2]." in summary,
    summary)
chk("lead claim is one of the renderings",
    summary.split(" [1].")[0] in forms, summary)
chk("sources block is unchanged",
    sources.splitlines()[0] == "1. [Bash (Unix shell)](%s)" % URL, sources)

# --- 6. stable per source, varied across sources --------------------------
chk("same URL always yields the same rendering",
    realise(BASH, URL, first=True) == realise(BASH, URL, first=True),
    repr(realise(BASH, URL, first=True)))
chk("two pages do not read identically",
    len({realise(BASH, u, first=True) for u in (URL,) + OTHER_URLS}) > 1,
    repr([realise(BASH, u, first=True) for u in (URL,) + OTHER_URLS]))

# --- 7. nothing to reorder keeps the old behaviour ------------------------
PLAIN = ("A quark is a type of elementary particle and a fundamental "
         "constituent of matter")
chk("nothing to reorder stays verbatim", realise(PLAIN, URL, first=True) == PLAIN,
    repr(realise(PLAIN, URL, first=True)))

# --- 8. discourse openers only on the first claim -------------------------
chk("openers only on the first claim",
    any(f.startswith(("In short,", "Put simply,")) for f in forms)
    and all(not f.startswith(("In short,", "Put simply,"))
            for f in realisations(BASH, first=False)),
    repr(realisations(BASH, first=False)))

print("WEB-PARAPHRASE-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
