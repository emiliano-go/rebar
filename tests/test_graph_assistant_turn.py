from datetime import datetime

import pytest

from core_py import voice_lines
from organ.graph import assistant_turn as turn

NOW = datetime(2026, 12, 27, 15, 30).astimezone()


@pytest.mark.parametrize("lang", voice_lines.languages())
@pytest.mark.parametrize("intent", [i for i in turn.INTENTS if i != "other"])
def test_every_intent_has_a_reply_in_every_language(lang, intent):
    voice_lines.set_language(lang)
    try:
        got = turn.answer("and tomorrow please now", ["what time is it"],
                          detect=lambda text: intent, now=NOW)
    finally:
        voice_lines.set_language("")
    assert got and got[1]


def test_other_is_left_alone():
    assert turn.answer("add milk", [], detect=lambda text: "other") is None


def test_relative_day_needs_a_day_word():
    assert turn.answer("and then?", [], detect=lambda text: "relative_day", now=NOW) is None


def test_reply_language_is_the_last_one_asked_for():
    asked = {"habla español": "spanish", "english again": "english"}
    detect = lambda text: asked.get(text, "other")
    assert turn.reply_language(["habla español", "hola"], detect) == "es"
    assert turn.reply_language(["habla español", "english again"], detect) == "en"
    assert turn.reply_language(["hola"], detect) == ""
