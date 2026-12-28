"""Refusal lanes render, the personal check reads the pronoun by class, and
small talk is recognised by class. Synthetic phrasings only."""
import pytest

import core_py.shared  # noqa: F401  (import order: shared before the render modules)
import rebar_ops
from core_py import voice_lines as V
from tool_system import render_answer as R


def _refusal_keys(lang):
    return sorted(k for k in V.catalog(lang)["messages"] if k.startswith("refusal."))


@pytest.mark.parametrize("lang", ["en", "es"])
def test_every_refusal_lane_renders_without_a_subject(lang, monkeypatch):
    """Each refusal lane, reached through its reason with no tool and no
    subject, renders text: no KeyError, no HTTP 500."""
    V.set_language(lang)
    try:
        for key in _refusal_keys(lang):
            reason = key[len("refusal."):]
            text = R._render_b23({"reason": reason, "ask": "Some request?"}, None)
            assert text.strip(), (lang, key)
    finally:
        V.set_language("")


@pytest.mark.parametrize("lang", ["en", "es"])
def test_every_refusal_lane_renders_with_a_subject(lang):
    V.set_language(lang)
    try:
        for key in _refusal_keys(lang):
            reason = key[len("refusal."):]
            text = R._render_b23({"reason": reason, "tool": "shopping",
                                  "ask": "Some request?"}, None)
            assert text.strip(), (lang, key)
    finally:
        V.set_language("")


def test_a_lane_missing_its_slot_is_traced_and_uses_the_slot_free_wording(monkeypatch):
    events = []
    monkeypatch.setattr(rebar_ops, "log", lambda **f: events.append(f))
    text = R._lane_say({"ask": "x"}, "refusal.unsupported")
    assert text in V.variants("refusal.no_tool")
    assert events and events[0]["event"] == "render_slot_missing"
    assert events[0]["missing"] == ["subject"]


def test_a_lane_with_its_slots_is_not_traced(monkeypatch):
    events = []
    monkeypatch.setattr(rebar_ops, "log", lambda **f: events.append(f))
    R._lane_say({"ask": "x"}, "refusal.unsupported", subject="shopping")
    assert events == []


def test_translate_style_request_is_a_plain_refusal_not_an_error():
    text = R._render_b23({"reason": "unsupported", "ask": "Translate good luck into Spanish."}, None)
    assert "{" not in text and text.strip()


@pytest.mark.parametrize("text", [
    "How do I make a simple omelette?",
    "Should I learn Python or JavaScript first?",
    "Can I replace butter with oil in a cake?",
    "I can't sleep, what helps?",
    "What should I cook for dinner?",
])
def test_general_questions_with_i_are_not_personal(text):
    assert not R._is_personal(text.lower())


@pytest.mark.parametrize("text", [
    "What did I spend on food this month?",
    "I spent 20 dollars on lunch",
    "I paid rent today",
    "I owe Sam 40",
    "I bought a desk",
    "Show my notes",
    "What are our meetings about?",
    "Give me the total of mine",
])
def test_record_statements_and_own_records_are_personal(text):
    assert R._is_personal(text.lower())


@pytest.mark.parametrize("text", [
    "hey", "Hi there!", "Good morning", "Hola", "buenas tardes",
    "Thanks a lot, that helped!", "thank you so much", "gracias",
    "Goodnight, thanks for the help!", "how are you doing today?",
    "How's it going?", "Hi, how are you?", "¿cómo estás?", "qué tal",
    "bye", "see you later", "take care", "adiós", "hasta luego",
])
def test_small_talk_is_recognised_by_class(text):
    from core_py import small_talk as S
    assert S.reply(text), text


@pytest.mark.parametrize("text", [
    "add milk to my list", "thanks, what is 2 plus 2",
    "thanks for the notes I sent you yesterday about the budget",
    "how do I make bread?", "can you help me find my notes",
    "hi, remind me to call mom", "good night, delete my expenses",
])
def test_requests_that_mention_a_greeting_are_not_small_talk(text):
    from core_py import small_talk as S
    assert S.reply(text) is None, text
