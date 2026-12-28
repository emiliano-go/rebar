"""The memory gate is a veto only: chit-chat statements are not saved; a missing head raises."""
from __future__ import annotations

import pytest

import model.memory_gate as gate
from tool_system import api_graph_memory as api


def _fake(label: str):
    calls = []

    def classify(text: str):
        calls.append(text)
        return label, 0.99
    return classify, calls


def test_chit_chat_statement_is_vetoed():
    classify, calls = _fake("chit_chat")
    assert api.vetoed("my cat just knocked over a glass", classify)
    assert calls == ["my cat just knocked over a glass"]


def test_fact_label_does_not_block_saving():
    classify, _ = _fake("fact_statement")
    assert not api.vetoed("I live in Leeds", classify)


def test_other_label_does_not_block_saving():
    classify, _ = _fake("other")
    assert not api.vetoed("my dog is called Biscuit", classify)


def test_question_is_never_vetoed_and_gate_not_consulted():
    classify, calls = _fake("chit_chat")
    assert not api.vetoed("what is my name?", classify)
    assert calls == []


def test_missing_head_raises_not_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, "HEAD_DIR", tmp_path / "absent")
    gate._STATE.clear()
    try:
        with pytest.raises(FileNotFoundError):
            api.vetoed("I live in Leeds")
    finally:
        gate._STATE.clear()


def test_bad_gate_input_raises():
    with pytest.raises(TypeError):
        gate.classify(None)  # type: ignore[arg-type]
