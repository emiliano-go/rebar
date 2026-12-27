"""Synthetic tests for the web -> composer handoff payload."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from organ import web_handoff as H


def _p(text, url, title, hop=1, kind="prose"):
    return SimpleNamespace(text=text, url=url, title=title, hop=hop,
                           kind=kind, score=0.0)


def main() -> int:
    fails = []

    def ok(cond, msg):
        if not cond:
            fails.append(msg)

    p1 = _p("Atlantic Records was founded in 1947.", "u1", "Atlantic")
    p2 = _p("Other text", "u2", "Other")
    p3 = _p("Atlantic Records again", "u1", "Atlantic")
    chunks = H.build_chunks([p2, p1, p3], support=p1, limit=2)
    ok(len(chunks) == 2 and chunks[0]["selected"] and
       chunks[0]["url"] == "u1", "chunks support first: %r" % chunks)
    ok(chunks[1]["url"] == "u2", "chunks dedupe/order: %r" % chunks)

    got = {"answer": "spotify", "score": 1.5, "passage": p2}
    cands = H.build_candidates(
        [{"answer": "Atlantic Records", "score": 2.0, "passage": p1},
         {"answer": "Spotify", "score": 1.5, "passage": p2}],
        "spotify", "Spotify", got)
    ok(len(cands) == 2 and cands[0]["answer"].lower() == "spotify" and
       cands[0]["selected"], "candidate selected first: %r" % cands)
    ok(any(c["answer"] == "Atlantic Records" and not c["selected"]
           for c in cands), "candidate other kept")

    result = {
        "answer": "spotify", "evidence": [
            {"text": p1.text, "citation": "S1", "url": "u1", "title": "Atlantic"},
            {"text": p2.text, "citation": "S2", "url": "u2", "title": "Other"},
        ],
    }
    H.attach_handoff(
        result, answer_surface="Spotify", got=got, ranked=[p2, p1],
        passages=[p1, p2], qa_candidates=[
            {"answer": "Atlantic Records", "score": 2.0, "passage": p1},
            {"answer": "Spotify", "score": 1.5, "passage": p2}],
        format_hint="Format your answer as a name.", resolved=["x"],
        hops_expected=2)
    ok(result["answer_raw"] == "Spotify", "answer_raw")
    ok(result["format_hint"].startswith("Format"), "format_hint")
    ok(len(result["chunks"]) == 2 and len(result["candidates"]) == 2,
       "chunks/candidates attached")
    ok(result["alternatives"] == ["Atlantic Records"],
       "alternatives: %r" % result["alternatives"])
    ok(result["abstain_recommended"] is False, "abstain false")
    ok(result["confidence_signals"]["all_hops_resolved"] is False and
       result["confidence_signals"]["reader_score"] == 1.5,
       "confidence signals: %r" % result["confidence_signals"])

    # Lexical pool chunks append after the ranked base, marked with origin.
    far = _p("A biography of Daniel O'Day in the pharmaceutical industry.",
             "u3", "Biography")
    gold = _p("He graduated from Georgetown University in 1996.",
              "u4", "Georgetown")
    lex = H.build_chunks(
        [p1], support=p1, limit=4, base_limit=1,
        query="Daniel O'Day Georgetown", pool=[far, gold])
    ok(len(lex) == 3 and lex[0]["selected"] and
       lex[0]["origin"] == "support", "base chunk origin: %r" % lex)
    ok(any(c["origin"] == "lexical" and "Georgetown" in c["text"]
           for c in lex), "lexical chunk appended: %r" % lex)
    ok(all("lex_score" in c for c in lex if c["origin"] == "lexical"),
       "lexical chunk scored")
    ok(H.build_chunks([p1], support=p1, limit=1, base_limit=1,
                      pool=[gold], query="Georgetown")[0]["url"] == "u1",
       "base kept before lexical within limit")

    empty = {"answer": "", "evidence": []}
    H.attach_handoff(empty, answer_surface="", got=None, ranked=[],
                     hops_expected=0)
    ok(empty["abstain_recommended"] is True and empty["chunks"] == [] and
       empty["candidates"] == [], "empty payload")

    if fails:
        print("FAIL", len(fails))
        for f in fails:
            print(" -", f)
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
