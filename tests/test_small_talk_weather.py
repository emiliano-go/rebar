"""A message that only mentions weather or temperature is a question, not a refusal."""
from core_py import small_talk


def test_weather_words_are_not_refused():
    assert small_talk.reply("At what temperature does water freeze?") is None
    assert small_talk.reply("what is the weather in Paris?") is None
    assert small_talk.reply("hello") is not None
