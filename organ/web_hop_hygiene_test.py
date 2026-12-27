"""Synthetic unit tests for deterministic hop hygiene (no BFCL rows)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from organ import web_hop_hygiene as H


def _nat(low: str) -> bool:
    return low in {"british", "brazilian", "democratic"}


def _check(ans, kind="name", noun="album", subq="What is the album of Italy?",
           question="What is the album?", context=""):
    return H.check_hop_answer(
        ans, kind=kind, noun=noun, subq=subq, question=question,
        context=context, is_nationality=_nat,
        junk_re=None, junk_tokens={"search", "home", "wiki"})


def main() -> int:
    fails = []

    def ok(cond, msg):
        if not cond:
            fails.append(msg)

    # Title wrappers are stripped, not rejected.
    text, info = _check("Atlantic Records - Wikipedia")
    ok(text == "Atlantic Records" and info["action"] == "stripped",
       "title strip: %r %r" % (text, info))

    # Junk tokens and empty spans are rejected.
    text, info = _check("Search")
    ok(text == "" and info.get("reject"), "junk token: %r %r" % (text, info))
    text, info = _check("")
    ok(text == "" and info.get("reject"), "empty reject")

    # Mid-word truncation is rejected.
    text, info = _check("econom", kind="place", noun="university",
                        subq="Where did the president of the university study?",
                        question="Where did the president study?",
                        context="The economy of the country grew.")
    ok(text == "" and info.get("reason") == "midword_truncation",
       "midword: %r %r" % (text, info))

    # Whole-word occurrence is kept.
    text, info = _check("Economy", kind="place", noun="university",
                        question="Where did the president study?",
                        context="The economy of the country grew.")
    ok(text == "Economy" and not info.get("reject"),
       "whole word: %r %r" % (text, info))

    # Lists rejected for single-entity kinds.
    text, info = _check("rome, milan, naples, turin, and palermo",
                        kind="name", noun="oldest building",
                        question="In which year was the oldest building built?")
    ok(text == "" and info.get("reason") == "list_answer",
       "list: %r %r" % (text, info))

    # Nationality rejected for a place slot unless asked for.
    text, info = _check("british", kind="place", noun="birthplace",
                        subq="Which birthplace of the actor?",
                        question="Which birthplace of the actor?")
    ok(text == "" and info.get("reason") == "nationality_for_kind",
       "nationality: %r %r" % (text, info))
    text, info = _check("british", kind="person", noun="nationality",
                        subq="What nationality is the actor?",
                        question="What nationality is the actor?")
    ok(text == "british" and not info.get("reject"),
       "nationality asked: %r %r" % (text, info))

    # Plan echo (relation noun alone) rejected.
    text, info = _check("university", kind="org", noun="university",
                        question="Which university?")
    ok(text == "" and info.get("reason") == "plan_echo",
       "plan echo: %r %r" % (text, info))

    # Numbers and dates pass.
    for ans, kind in (("27", "date"), ("1957", "date"), ("51", "number")):
        text, info = _check(ans, kind=kind, noun="year",
                            question="In which year?")
        ok(text == ans and not info.get("reject"),
           "numeric %s: %r %r" % (ans, text, info))

    # Degenerate duplicate template falls back; legitimate repeats pass.
    subq, info = H.check_subquestion(
        "Which university of the university?", kind="org",
        noun="university", last_entity="", question="Where did the president study?")
    ok(info.get("action") == "fallback" and subq,
       "dup template: %r %r" % (subq, info))
    subq, info = H.check_subquestion(
        "Which album won Album of the Year at the 67th annual Grammy Awards?",
        kind="name", noun="album", last_entity="",
        question="What was the release date of the album?")
    ok(info.get("action") == "accept" and "album won Album" in subq,
       "legit repeat: %r %r" % (subq, info))

    # Valid anchor fallback uses the last valid entity.
    fb = H.fallback_question("person", "mayor", "London", "Who?")
    ok("mayor" in fb and "London" in fb, "fallback entity: %r" % fb)

    if fails:
        print("FAIL", len(fails))
        for f in fails:
            print(" -", f)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
