"""Tests for unbounded chunk-and-loop translation with TurnGraph glossary & invariant checks."""

from __future__ import annotations

import pathlib

from organ.graph.translate_loop import chunk_text_for_translation, translate_document
from organ.graph.turn_graph import TurnGraph
from organ.graph.user_profile import UserProfileStore


def test_long_translation_chunks_preserves_glossary_and_numbers(tmp_path: pathlib.Path):
    profile = UserProfileStore(tmp_path / "profile.jsonl")
    profile.remember_alias("TurnGraph", "TurnGraph")

    long_doc = "\n\n".join(
        [
            f"Paragraph {i}: The lease for TurnGraph Studio costs 1250 USD per month starting 2027."
            for i in range(1, 21)
        ]
    )
    chunks = chunk_text_for_translation(long_doc, max_chars=180)
    assert len(chunks) == 20

    def _mock_translate(chunk: str, lang: str, gloss: dict[str, str]) -> str:
        assert "TurnGraph" in gloss
        return f"[{lang}] " + chunk.replace("The lease for", "El contrato de")

    g = TurnGraph()
    res = translate_document(
        long_doc,
        "es",
        _mock_translate,
        g,
        profile=profile,
        max_chunk_chars=180,
    )
    assert res.chunks_translated == 20
    assert res.invariants_intact is True
    assert "1250" in res.text
    assert "TurnGraph" in res.text


def test_translation_flags_dropped_number_as_miss():
    g = TurnGraph()

    def _bad_translate(chunk: str, lang: str, gloss: dict[str, str]) -> str:
        return "El total es cero."  # dropped 450!

    res = translate_document("The total is 450 USD.", "es", _bad_translate, g)
    assert res.invariants_intact is False
    assert len(res.miss_node_ids) == 1
