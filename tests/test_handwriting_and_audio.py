"""Tests for multilingual OCR/handwriting Correction-to-Crop Loop and AudioOrgan hooks."""
from __future__ import annotations

import pytest

from organ.graph.audio_organ import AudioOrgan
from organ.graph.errors import GraphError
from organ.graph.handwriting_loop import (
    HandwritingPair,
    HandwritingSelfTrainer,
    char_error_rate,
)
from organ.graph.turn_graph import TurnGraph


# ---- 1. CER math (exact Unicode Levenshtein) ----


def test_char_error_rate_exact_unicode():
    assert char_error_rate("", "") == 0.0
    assert char_error_rate("abc", "") == 1.0
    assert char_error_rate("", "abc") == 1.0
    assert char_error_rate("hello", "hello") == 0.0
    assert char_error_rate("helo", "hello") == pytest.approx(1 / 5)
    # Accents (ES / FR / DE / PT)
    assert char_error_rate("cafe", "café") == pytest.approx(1 / 4)
    assert char_error_rate("uber", "über") == pytest.approx(1 / 4)
    assert char_error_rate("acao", "ação") == pytest.approx(2 / 4)
    # CJK (JA / ZH)
    assert char_error_rate("東京駅", "東京都") == pytest.approx(1 / 3)
    assert char_error_rate("你好世", "你好世界") == pytest.approx(1 / 4)
    # Cyrillic (RU)
    assert char_error_rate("привт", "привет") == pytest.approx(1 / 6)


# ---- 2. Multilingual correction recording & JSONL store ----


MULTILINGUAL_SAMPLES = [
    ("en", "crop_en.png", "reciept", "receipt"),
    ("es", "crop_es.png", "manana", "mañana"),
    ("fr", "crop_fr.png", "ecole", "école"),
    ("de", "crop_de.png", "Strasse", "Straße"),
    ("ja", "crop_ja.png", "東京駅", "東京都"),
    ("zh", "crop_zh.png", "你好世", "你好世界"),
    ("ru", "crop_ru.png", "привт", "привет"),
]


def test_handwriting_record_correction_multilingual(tmp_path):
    trainer = HandwritingSelfTrainer(store_dir=tmp_path)
    graph = TurnGraph()

    assert not trainer.ready_to_train(min_pairs=7)

    for lang, crop, pred, corr in MULTILINGUAL_SAMPLES:
        node_id, pair = trainer.record_correction(
            crop, pred, corr, graph, language=lang
        )
        assert pair.language == lang
        assert pair.corrected_text == corr
        node = graph.nodes()[node_id]
        assert node["kind"] == "evidence"
        assert node["data"]["modality"] == "handwriting_correction"
        assert node["data"]["language"] == lang
        assert node["data"]["corrected_text"] == corr
        assert node["data"]["cer"] == pytest.approx(char_error_rate(pred, corr))

    assert trainer.ready_to_train(min_pairs=7)
    assert not trainer.ready_to_train(min_pairs=8)

    loaded = trainer.load_pairs()
    assert len(loaded) == len(MULTILINGUAL_SAMPLES)
    assert [p.corrected_text for p in loaded] == [s[3] for s in MULTILINGUAL_SAMPLES]
    assert [p.language for p in loaded] == [s[0] for s in MULTILINGUAL_SAMPLES]


# ---- 3. Held-out promotion & rollback gate ----


def test_handwriting_gated_promote_strict_improvement(tmp_path):
    trainer = HandwritingSelfTrainer(store_dir=tmp_path)
    graph = TurnGraph()
    heldout = [
        HandwritingPair(crop, pred, corr, lang, 1.0)
        for lang, crop, pred, corr in MULTILINGUAL_SAMPLES
    ]

    result = trainer.gated_promote(
        eval_before_fn=lambda p: p.predicted_text,
        eval_after_fn=lambda p: p.corrected_text,
        heldout_pairs=heldout,
        graph=graph,
    )
    assert result["promoted"] is True
    assert result["rolled_back"] is False
    assert result["after_cer"] == 0.0
    assert result["before_cer"] > 0.0
    assert result["n_heldout"] == len(heldout)

    node = graph.nodes()[result["node_id"]]
    assert node["kind"] == "evidence"
    assert node["data"]["promoted"] is True
    assert node["data"]["rolled_back"] is False


def test_handwriting_gated_promote_rollback_on_tie_and_regression(tmp_path):
    trainer = HandwritingSelfTrainer(store_dir=tmp_path)
    heldout = [
        HandwritingPair("c1.png", "café", "café", "fr", 1.0),
        HandwritingPair("c2.png", "manana", "mañana", "es", 1.0),
    ]

    # Tie: after_cer == before_cer -> must NOT promote
    g_tie = TurnGraph()
    res_tie = trainer.gated_promote(
        eval_before_fn=lambda p: p.predicted_text,
        eval_after_fn=lambda p: p.predicted_text,
        heldout_pairs=heldout,
        graph=g_tie,
    )
    assert res_tie["promoted"] is False
    assert res_tie["rolled_back"] is True
    tie_node = g_tie.nodes()[res_tie["node_id"]]
    assert tie_node["kind"] == "miss"
    assert tie_node["data"]["rolled_back"] is True

    # Regression: after_cer > before_cer -> must NOT promote
    g_reg = TurnGraph()
    res_reg = trainer.gated_promote(
        eval_before_fn=lambda p: p.corrected_text,
        eval_after_fn=lambda p: "xxxxx",
        heldout_pairs=heldout,
        graph=g_reg,
    )
    assert res_reg["promoted"] is False
    assert res_reg["rolled_back"] is True
    assert res_reg["after_cer"] > res_reg["before_cer"]
    reg_node = g_reg.nodes()[res_reg["node_id"]]
    assert reg_node["kind"] == "miss"
    assert reg_node["data"]["rolled_back"] is True

    # Empty heldout must raise loudly
    with pytest.raises(ValueError, match="non-empty"):
        trainer.gated_promote(
            eval_before_fn=lambda p: p.predicted_text,
            eval_after_fn=lambda p: p.corrected_text,
            heldout_pairs=[],
            graph=g_reg,
        )


# ---- 4. Multilingual AudioOrgan STT/TTS hooks ----


def test_audio_organ_multilingual_hooks_and_metadata():
    seen_stt: list[tuple[bytes | str, str]] = []
    seen_tts: list[tuple[str, str]] = []

    def fake_stt(audio: bytes | str, *, language: str = "auto") -> str:
        seen_stt.append((audio, language))
        return {"es": "hola mundo", "ja": "こんにちは"}.get(language, "hello")

    def fake_tts(text: str, *, language: str = "auto") -> bytes:
        seen_tts.append((text, language))
        return f"[{language}]{text}".encode("utf-8")

    organ = AudioOrgan(stt_fn=fake_stt, tts_fn=fake_tts)
    graph = TurnGraph()

    nid_es, text_es = organ.transcribe_to_graph(graph, b"wav-es", language="es")
    assert text_es == "hola mundo"
    assert graph.nodes()[nid_es]["kind"] == "evidence"
    assert graph.nodes()[nid_es]["data"]["language"] == "es"

    nid_ja, text_ja = organ.transcribe_to_graph(graph, b"wav-ja", language="ja")
    assert text_ja == "こんにちは"
    assert graph.nodes()[nid_ja]["data"]["language"] == "ja"

    audio_out = organ.synthesize_reply(
        graph, "了解しました", from_node=nid_ja, language="ja"
    )
    assert audio_out == "[ja]了解しました".encode("utf-8")

    replies = [n for n in graph.nodes().values() if n["kind"] == "reply"]
    assert len(replies) == 1
    assert replies[0]["data"]["language"] == "ja"
    assert replies[0]["data"]["from_node"] == nid_ja
    assert seen_stt == [(b"wav-es", "es"), (b"wav-ja", "ja")]
    assert seen_tts == [("了解しました", "ja")]


def test_audio_organ_simple_one_arg_hooks_and_reverted_node_guard():
    organ = AudioOrgan(
        stt_fn=lambda audio: "bonjour",
        tts_fn=lambda text: text.encode("utf-8"),
    )
    graph = TurnGraph()
    nid, transcript = organ.transcribe_to_graph(graph, b"raw", language="fr")
    assert transcript == "bonjour"
    assert graph.nodes()[nid]["data"]["language"] == "fr"

    graph.revert(nid, reason="stale")
    with pytest.raises(GraphError):
        organ.synthesize_reply(graph, "salut", from_node=nid, language="fr")
