"""Small talk and honest limits: short whole messages only, English and Spanish."""
import pytest

from core_py import small_talk as S


@pytest.mark.parametrize("text, starts", [
    ("hey whats up", "Not much"),
    ("how are you doing today?", "Doing well"),
    ("thanks a lot, that helped!", "You're welcome"),
    ("hi", "Hi, I'm"),
    ("¿cómo estás?", "Bien"),
    ("hola", "¡Hola! Soy"),
    ("gracias", "¡De nada!"),
    ("adiós", "¡Hasta luego!"),
])
def test_small_talk_gets_a_natural_reply(text, starts):
    assert S.reply(text).startswith(starts)


def test_a_joke_request_gets_a_joke():
    assert "?" in S.reply("tell me a joke") or "." in S.reply("tell me a joke")
    assert S.reply("cuéntame un chiste").startswith("¿")


@pytest.mark.parametrize("text, must", [
    ("what's the weather in Paris right now?", "can't check live weather"),
    ("what's the stock price of AAPL right now?", "live market data"),
    ("email my boss that I'm running late", "nothing has been sent"),
    ("envía un correo a mi jefe", "no he enviado nada"),
])
def test_impossible_live_requests_are_refused_honestly(text, must):
    assert must in S.reply(text)


@pytest.mark.parametrize("text", [
    "remind me to call mom tomorrow at 9am",
    "add milk to my shopping list",
    "write a message to my mum about the party",
    "what is 17% of 2340?",
    "thanks for the notes I sent you yesterday about the quarterly budget review",
    "send it to him",
])
def test_real_requests_are_not_small_talk(text):
    assert S.reply(text) is None
