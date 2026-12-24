#!/usr/bin/env python3
"""Offline deterministic gates for the yes/no claim-verification organ.

Every case injects search_fn/fetch_fn into organ.claim_verify.verify, so no
network and no local/generative model is involved.  The same file must pass
under .venv/bin/python (transformers+torch NLI available) and under system
python3 (lexical fallback only).

Run:
  python3 tool_system/claim_verify_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "organ"))

from organ import claim_verify as CV          # noqa: E402

FAILS = []


def gate(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:400])


class FakeCtl:
    """No archive/documentary answer; only the web fixture supplies text."""

    def _docs_answer(self, text):
        return None


def run(text, pages, *, title_url=None, fail_search=False):
    """Verify against injected pages. pages: [(url, title, text), ...]."""
    by_url = {}
    results = []
    for url, title, body in pages:
        by_url[url] = body
        results.append({"url": url, "title": title,
                        "snippet": (body or "")[:200]})
    calls = []

    def search(query, timeout):
        calls.append(query)
        if fail_search:
            raise RuntimeError("search down")
        return {"results": results}

    def fetch(url, timeout):
        if url.startswith("https://en.wikipedia.org/api/rest_v1/"):
            return "{}"          # no Wikipedia summary; fixture pages are it
        return by_url.get(url, "")

    got = CV.verify(FakeCtl(), text, timeout=1.0,
                    search_fn=search, fetch_fn=fetch)
    return got, calls


def evidence_text(res):
    if not isinstance(res, dict):
        return ""
    ev = res.get("evidence") or []
    if ev:
        return str(ev[0].get("text") or "")
    return str(res.get("value") or "")


def main():
    # --- non-claims and arithmetic ------------------------------------
    r, calls = run("Tell me about Paris", [])
    gate("non-claim turn returns None", r is None, r)
    r, calls = run("What is the capital of France?", [])
    gate("ordinary wh-question returns None", r is None, r)

    r, calls = run("Is 2+2=4?", [], fail_search=True)
    gate("arithmetic true -> support, no search",
         isinstance(r, dict) and r.get("status") == "done"
         and r.get("verdict") == "support" and r.get("source") == "arithmetic"
         and not calls, (r, calls))
    r, calls = run("Is 2+2=5?", [], fail_search=True)
    gate("arithmetic false -> refute, no search",
         isinstance(r, dict) and r.get("verdict") == "refute"
         and r.get("source") == "arithmetic" and not calls, (r, calls))

    # --- direct support with citation ---------------------------------
    url = "https://en.wikipedia.org/wiki/Sky"
    r, calls = run("Is the sky blue?",
                   [(url, "Sky", "The sky is blue because of Rayleigh scattering.")])
    gate("direct support quotes sentence and URL",
         isinstance(r, dict) and r.get("status") == "done"
         and r.get("verdict") == "support" and r.get("source") == url
         and "sky is blue" in evidence_text(r), r)
    gate("support value starts with Yes", str(r.get("value", "")).startswith("Yes"),
         r)

    # --- refutation ----------------------------------------------------
    url = "https://en.wikipedia.org/wiki/Earth"
    r, calls = run("Is the Earth flat?",
                   [(url, "Earth", "The Earth is not flat; its shape is an oblate spheroid.")])
    gate("negated/opposite evidence refutes",
         isinstance(r, dict) and r.get("verdict") == "refute"
         and r.get("source") == url, r)

    # --- conflict -> abstain with both citations -----------------------
    u1 = "https://en.wikipedia.org/wiki/Amazon_River"
    u2 = "https://en.wikipedia.org/wiki/Nile"
    r, calls = run("Is the Amazon the longest river?", [
        (u1, "Amazon River", "The Amazon River is the longest river in the world."),
        (u2, "Nile", "The Nile River is the longest river in the world."),
    ])
    gate("conflicting sources abstain disputed",
         isinstance(r, dict) and r.get("status") == "abstain"
         and r.get("reason") == "disputed"
         and len(r.get("evidence") or []) >= 2, r)

    # --- no evidence abstains, never guesses ---------------------------
    r, calls = run("Is the sky green?", [])
    gate("no evidence abstains",
         isinstance(r, dict) and r.get("status") == "abstain"
         and r.get("reason") == "no_evidence", r)

    # --- search/fetch failures never raise -----------------------------
    r, calls = run("Is the sky blue?", [], fail_search=True)
    gate("search failure abstains without raising",
         isinstance(r, dict) and r.get("status") == "abstain", r)

    # --- fragments, question titles and hedges are not citations -------
    url = "https://gml.noaa.gov/grad/about/redsky/"
    r, calls = run("Is the sky red?", [
        (url, "Red sky", "efficiently, and that is why the sky is blue!"),
        (url, "Red sky", "The sky may sometimes appear red at sunset."),
    ])
    gate("lowercase fragment and hedge are rejected",
         isinstance(r, dict) and r.get("status") == "abstain", r)
    r, calls = run("Is the sky red?", [
        ("https://en.wikipedia.org/wiki/Sky", "Why is the sky blue?",
         "The sky is blue."),
    ])
    gate("question title page does not become the citation",
         isinstance(r, dict) and r.get("verdict") == "refute"
         and "sky is blue" in evidence_text(r), r)

    # --- clickbait title page is dropped -------------------------------
    click = "https://www.ndtv.com/science/the-earth-is-not-revolving-around-the-sun"
    good = "https://science.nasa.gov/earth/facts/"
    r, calls = run("Does the Earth revolve around the Sun?", [
        (click, "The Earth Is Not Revolving Around The Sun But Something Else ... NASA Explains", "The Earth Is Not Revolving Around The Sun."),
        (good, "Earth Facts", "Earth revolves around the Sun once every 365 days."),
    ])
    gate("clickbait page is dropped; direct source supports",
         isinstance(r, dict) and r.get("verdict") == "support"
         and r.get("source") == good, r)

    # --- raw wikitext artifacts are cleaned/rejected -------------------
    url = "https://en.wikipedia.org/wiki/Fish"
    r, calls = run("Do fish have gills?", [
        (url, "Fish", 'Gills allow fish to breathe underwater.}}"},\"image2\":{\"wt\":\"breathing in fish.jpg\"},\"alt2\":{\"wt\":\"\"}'),
    ])
    txt = evidence_text(r)
    gate("wikitext tail is stripped from citation",
         isinstance(r, dict) and r.get("verdict") == "support"
         and "Gills allow fish to breathe underwater." in txt
         and "image2" not in txt and "}}" not in txt, r)

    # --- pronoun lead resolves against the page subject ----------------
    url = "https://en.wikipedia.org/wiki/Sun"
    r, calls = run("Is the Sun hot?", [
        (url, "Sun", "The Sun is the star at the centre of the Solar System. It is a massive sphere of hot plasma."),
    ])
    gate("pronoun lead about the subject supports",
         isinstance(r, dict) and r.get("verdict") == "support"
         and "hot plasma" in evidence_text(r), r)

    # --- double-stem regression: largest ocean -------------------------
    url = "https://en.wikipedia.org/wiki/Pacific_Ocean"
    r, calls = run("Is the Pacific the largest ocean?", [
        (url, "Pacific Ocean", "The Pacific Ocean is the largest and deepest of Earth's five oceanic divisions."),
    ])
    gate("superlative predicate matches after stemming",
         isinstance(r, dict) and r.get("verdict") == "support", r)

    # --- qualifier and cross-subject refutation ------------------------
    us = "https://en.wikipedia.org/wiki/Sahara"
    ua = "https://en.wikipedia.org/wiki/Antarctica"
    r, calls = run("Is the Sahara the largest desert?", [
        (us, "Sahara", "The Sahara is the largest hot desert in the world."),
        (ua, "Antarctica", "Antarctica is the largest desert in the world."),
    ])
    gate("qualified superlative does not support; other subject refutes",
         isinstance(r, dict) and r.get("verdict") == "refute"
         and "Antarctica" in evidence_text(r), r)

    # --- unique role: another capital refutes --------------------------
    uf = "https://en.wikipedia.org/wiki/France"
    uk = "https://en.wikipedia.org/wiki/United_Kingdom"
    r, calls = run("Is London the capital of France?", [
        (uf, "France", "Paris is the capital and largest city of France."),
        (uk, "United Kingdom", "London is the capital and largest city of the United Kingdom."),
    ])
    gate("different capital of the claimed country refutes",
         isinstance(r, dict) and r.get("verdict") == "refute", r)

    # --- NLI diagnostic: a different true fact must not refute ---------
    url = "https://en.wikipedia.org/wiki/Earth"
    r, calls = run("Is Earth the third planet from the Sun?", [
        (url, "Earth", "Earth revolves around the Sun."),
    ])
    gate("unrelated true fact neither supports nor refutes",
         isinstance(r, dict) and r.get("status") == "abstain", r)

    # --- discussion-only refutes are discounted ------------------------
    url = "https://en.wikipedia.org/wiki/Dinosaur"
    r, calls = run("Are birds dinosaurs?", [
        (url, "Dinosaur", "The present scientific consensus is that birds are a group of maniraptoran theropod dinosaurs."),
        (url, "Dinosaur", "This forced paleontologists to rule out a dinosaurian origin, and raised questions about digit homology in birds."),
    ])
    gate("consensus support beats discussion refute",
         isinstance(r, dict) and r.get("verdict") == "support", r)

    # --- boiling point: 99.61 C at 100 kPa is not a contradiction ------
    ub = "https://en.wikipedia.org/wiki/Boiling_point"
    r, calls = run("Does water boil at 100 C?", [
        (ub, "Boiling point", "Water boils at 100 degrees Celsius at standard pressure."),
        (ub, "Boiling point", "Water boils at 99.61 degrees Celsius at 100 kPa."),
    ])
    gate("standard-pressure boiling point supports, no bare conflict",
         isinstance(r, dict) and r.get("verdict") == "support", r)

    # --- no local model / Ollama integration ---------------------------
    try:
        import organ.claim_judge  # noqa: F401
        has_judge = True
    except Exception:
        has_judge = False
    gate("claim_judge module is gone", not has_judge)
    src = ""
    for name in ("claim_verify.py", "claim_nli.py"):
        with open(os.path.join(ROOT, "organ", name), encoding="utf-8") as f:
            src += f.read().lower()
    gate("no ollama/local-llm integration in claim organ",
         not any(w in src for w in ("ollama", "11434", "claim_judge",
                                    "api/chat", "qwen")))

    print()
    if FAILS:
        print("FAILED %d: %s" % (len(FAILS), ", ".join(FAILS)))
        return 1
    print("PASS all claim verification gates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
