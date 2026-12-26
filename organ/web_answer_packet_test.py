#!/usr/bin/env python3
"""Tests for the grounded verbose AnswerPacket/card (P0)."""
from __future__ import annotations

from organ.web_answer_packet import (
    build_answer_packet,
    render_answer_card,
)


def sample(answer="1897"):
    return {
        "final_question": "In which year was Zhejiang University founded?",
        "answer": answer,
        "kind": "date",
        "confidence": "high",
        "evidence": [{
            "text": "Zhejiang University was founded in 1897 and has "
                    "campuses in Hangzhou.",
            "citation": "S1",
            "url": "https://example.org/zju",
            "title": "Zhejiang University",
        }],
        "sources": [{
            "index": 1,
            "title": "Zhejiang University",
            "url": "https://example.org/zju",
        }],
    }


def test_grounded_card():
    result = sample()
    packet = build_answer_packet(result)
    assert packet["answer"] == "1897"
    assert packet["grounded"] is True
    assert packet["facts"][0]["text"].startswith("Zhejiang University")
    card = render_answer_card(result)
    assert "The answer is **1897** [S1]." in card
    assert 'Zhejiang University was founded in 1897' in card
    assert "Sources:" in card
    assert "[S1] Zhejiang University" in card
    assert "Next step:" in card
    print("PASS grounded card")


def test_date_normalization():
    result = sample("2024-10-25")
    result["evidence"][0]["text"] = "The game released on October 25, 2024."
    packet = build_answer_packet(result)
    assert packet["grounded"] is True
    print("PASS date normalization")


def test_unsupported_answer_is_caveated():
    result = sample("1897")
    result["answer"] = "1900"
    packet = build_answer_packet(result)
    assert packet["grounded"] is False
    assert any("normalized" in c for c in packet["caveats"])
    print("PASS unsupported answer caveat")


def test_empty_abstains():
    result = sample("")
    assert render_answer_card(result) == ""
    print("PASS empty abstains")


if __name__ == "__main__":
    test_grounded_card()
    test_date_normalization()
    test_unsupported_answer_is_caveated()
    test_empty_abstains()
    print("WEB-ANSWER-PACKET-TESTS PASS fails=0")
