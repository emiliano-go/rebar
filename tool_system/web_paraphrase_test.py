"""Surface-realisation regression tests for the web lookup condenser.

The same cited claim may be said in more than one honest shape. Tier A
anchors — numbers, dates, names, code — must survive exactly and keep
their polarity; Tier B predicates may vary only through inflection or a
curated synonym. Fluency ranks the gated forms, so the choice is
deterministic and a claim that follows one on the same subject does not
open the same way twice. No network, no engine, no LLM.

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
PLAIN = ("A quark is a type of elementary particle and a fundamental "
         "constituent of matter")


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
fluency = fn("_fluency") or (lambda *a, **k: 0.0)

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
chosen = realise(BASH, first=True)
chk("realise returns an accepted rendering", chosen in forms and gate(chosen, BASH),
    repr(chosen))

# --- 5. the [n] marker and the sources block are unchanged ---------------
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

# --- 6. deterministic, and cohesion after a shared subject ---------------
chk("same claim and context always read the same",
    realise(BASH, first=True) == realise(BASH, first=True))
chk("selection is not a hash of the URL", fn("_stable_index") is None,
    repr(fn("_stable_index")))
prev = realise("Bash is a shell", first=True)
second = realise("Bash is the GNU shell", previous=prev)
chk("a following claim on the same subject does not open the same way",
    not second.lower().startswith("bash is"), second)
# The word-level check moved into the grounding tier, which is where content
# words are now classified; the gate that must still hold is the one this
# suite already exercises: every rendering the chooser returns is grounded.
import grounding_tiers
chk("the cohesive form keeps every anchor",
    grounding_tiers.grounded(second, "Bash is the GNU shell"), second)

# --- 7. nothing to reorder keeps the old behaviour ------------------------
chk("nothing to reorder stays verbatim", realise(PLAIN, first=True) == PLAIN,
    repr(realise(PLAIN, first=True)))

# --- 8. discourse openers only on the first claim -------------------------
chk("openers only on the first claim",
    any(f.startswith(("In short,", "Put simply,")) for f in forms)
    and all(not f.startswith(("In short,", "Put simply,"))
            for f in realisations(BASH, first=False)),
    repr(realisations(BASH, first=False)))

# --- 9. movable parts beyond a participial clause ------------------------
parts_of = fn("_reorder_parts") or (lambda *_: [])
chk("relative clause is a movable part",
    any(p.get("kind") == "relative"
        for p in parts_of("Bash is a shell that is free software")))
chk("parenthetical is a movable part",
    any(p.get("kind") == "parenthetical"
        for p in parts_of("Bash is a shell (free software)")))
chk("appositive is a movable part",
    any(p.get("kind") == "appositive"
        for p in parts_of("Bash, a shell, is free software")))
rforms = realisations("Bash is a shell that is free software")
chk("relative clause becomes non-restrictive",
    any(", which is free software" in f for f in rforms), repr(rforms))
aforms = realisations("Bash, a shell, is free software")
chk("appositive moves behind the complement",
    "Bash is free software, a shell" in aforms, repr(aforms))

# --- 10. fluency ranks, it does not hash ---------------------------------
chk("fluency prefers an uppercase opening",
    fluency("Bash is a shell", "Bash is a shell")
    > fluency("bash is a shell", "bash is a shell"))
LOWER = "bash is a shell developed for Unix-like systems"
lower_chosen = realise(LOWER)
chk("a lowercase opening is avoided when another form exists",
    lower_chosen[:1].isupper(), lower_chosen)

print("WEB-PARAPHRASE-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
