"""Regression tests for exact sealed-record lookup and ingest format cleanup."""
from __future__ import annotations

from organ.consumer import consumer_extract as ce
from organ.consumer import ingest


def test_sealed_record_positive_is_exact():
    evidence = [(
        "The sealed record for sector KESTREL-1500 reads: VAULT-KESTREL-15-ABC123.",
        "doc",
    )]
    hit = ce._sealed_record_answer(
        "What does the sealed record for sector KESTREL-1500 read?",
        {}, evidence)
    assert hit is not None
    status, value, span = hit
    assert status == "answer"
    assert "VAULT-KESTREL-15-ABC123" in value
    assert span is not None


def test_sealed_record_missing_sector_abstains_not_nearest():
    evidence = [(
        "The sealed record for sector ORCHID-1501 reads: VAULT-ORCHID-15-0C9C1F.",
        "doc",
    )]
    hit = ce._sealed_record_answer(
        "What does the sealed record for sector ZEPHYR-9990 read?",
        {}, evidence)
    assert hit is not None
    status, value, span = hit
    assert status == "abstain"
    assert value.startswith("not_answerable_from_archive")
    assert "ZEPHYR-9990" in value
    assert "VAULT-" not in value
    assert span is None


def test_sealed_record_other_question_is_not_intercepted():
    assert ce._sealed_record_answer(
        "What is the sealed record count?", {}, []) is None


def test_strip_format_drops_zero_width_characters():
    assert ingest._strip_format("a\u200bb\u200dc") == "abc"
    assert ingest._strip_format("plain text") == "plain text"
