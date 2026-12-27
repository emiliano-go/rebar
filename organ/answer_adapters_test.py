#!/usr/bin/env python3
"""M1 gates: every organ adapter builds a canonical packet the composer renders."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ.answer_head import compose  # noqa: E402
from organ.answer_packet import (  # noqa: E402
    from_archive_result,
    from_explain_card,
    from_memory_result,
    from_tool_result,
    from_vision_result,
)
from organ.explain_card import Card, Row, Source, Section  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    if cond:
        print("PASS %s" % name)
    else:
        fails += 1
        print("FAIL %s %s" % (name, detail))


def result(answer="42", evidence=None):
    return {
        "answer": answer,
        "question": "What is the answer?",
        "kind": "number",
        "confidence": "high",
        "evidence": evidence or [{"text": "The value is 42.", "citation": "S1",
                                  "title": "doc", "url": "https://x/1"}],
        "sources": [{"index": 1, "title": "doc", "url": "https://x/1"}],
    }


def check_adapter(name, builder):
    packet = builder(result())
    gate("%s packet organ/answer/evidence" % name,
         packet.organ == name and packet.answer == "42" and len(packet.evidence) == 1,
         (packet.organ, packet.answer, packet.evidence))
    out = compose(packet)
    gate("%s card renders answer + source" % name,
         'The answer is **42**<sup><a href="#src-1">1</a></sup>.' in out.prose
         and "Sources:" in out.prose
         and '<a id="src-1"></a>' in out.prose,
         out.prose[:100])
    gate("%s grounded fact selected" % name,
         packet.grounded and packet.facts and packet.facts[0]["text"] == "The value is 42.",
         (packet.grounded, packet.facts))


def test_adapters():
    check_adapter("archive", from_archive_result)
    check_adapter("memory", from_memory_result)
    check_adapter("tool", from_tool_result)
    check_adapter("vision", from_vision_result)


def test_generic_shapes():
    from organ.answer_packet import from_generic_result
    # string evidence, value key, missing sources
    packet = from_generic_result("tool", {"value": "ok", "evidence": ["ok done"],
                                          "query": "did it work"})
    gate("string evidence + value key", packet.answer == "ok" and packet.evidence[0]["text"] == "ok done",
         (packet.answer, packet.evidence))
    # empty result abstains deterministically
    empty = from_generic_result("memory", {})
    out = compose(empty)
    gate("empty packet composes to empty", out.prose == "" and out.source == "deterministic",
         (out.prose, out.source))
    # no evidence still caveats grounded=False and does not invent
    bare = from_memory_result({"answer": "milk", "question": "in stock?"})
    out2 = compose(bare)
    gate("bare answer caveated", "The answer is **milk**" in out2.prose
         and any("No supporting evidence" in c for c in bare.caveats), bare.caveats)


def test_explain_card():
    from organ.answer_head import compose_explain_card
    src = Source(kind="file", label="a.py", path="a.py")
    card = Card(title="What is a.py?", kind="code")
    card.add("Quote", [Row(text="def f(): pass", source=src)])
    card.remember("def f(): pass")
    card.finalize()
    packet = from_explain_card(card)
    gate("explain card packet", packet.organ == "explain"
         and packet.evidence and packet.evidence[0]["text"] == "def f(): pass",
         (packet.organ, packet.evidence))
    gate("explain card has source", bool(packet.sources), packet.sources)
    out = compose(packet)
    gate("explain card composes non-empty", bool(out.prose), out.source)
    central = compose_explain_card(card)
    gate("explain card central renderer keeps heading/quote and links",
         central.prose.startswith("## What is a.py?")
         and "def f(): pass" in central.prose
         and '<sup><a href="#src-1">1</a></sup>' in central.prose
         and '<a id="src-1"></a>' in central.prose,
         central.prose[:200])


def test_compose_result_helper():
    from organ.answer_head import compose_result
    out = compose_result("tool", result())
    gate("generic result helper composes with central links",
         '<sup><a href="#src-1">1</a></sup>' in out.prose
         and "The answer is **42**" in out.prose,
         out.prose[:160])


def test_summary_lane_uses_central_composer():
    from organ import summarize as S
    from organ.answer_head import compose_summary
    src = S.Source(kind="text", text="Alpha began in 2010. Beta grew in 2015.",
                   label="example.txt")
    out = compose_summary(S.summarize(src, mode="bullets",
                                      query="summarize this"))
    gate("summary lane composes through AnswerComposer",
         "Alpha began in 2010." in out.prose and "[example.txt]" in out.prose,
         out.prose)


def test_no_learned_import_for_non_web():
    import organ.answer_head as AH
    imported = [m for m in sys.modules if m == "torch"]
    os.environ["REBAR_ANSWER_BACKEND"] = "auto"
    try:
        os.environ["REBAR_WEB_ANSWER_GENERATOR"] = "0"
        compose(from_tool_result(result()))
    finally:
        os.environ.pop("REBAR_WEB_ANSWER_GENERATOR", None)
        os.environ.pop("REBAR_ANSWER_BACKEND", None)
    gate("non-web card path adds no torch", not imported)


if __name__ == "__main__":
    test_adapters()
    test_generic_shapes()
    test_explain_card()
    test_compose_result_helper()
    test_summary_lane_uses_central_composer()
    test_no_learned_import_for_non_web()
    print("ANSWER-ADAPTER-TESTS %s fails=%d" % ("PASS" if not fails else "FAIL", fails))
    sys.exit(1 if fails else 0)
