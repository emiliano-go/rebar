"""Plain small talk and honest limits, answered before the routing lanes.

Only a short, whole message matches: a greeting, a thank-you, a how-are-you, a goodbye, a
joke request, or a request for something this assistant cannot reach (live weather, live
prices, sending email). English and Spanish. Anything else returns None and the normal
lanes handle it, so a real request is never answered with small talk.

The limit replies say what cannot be done and where the person can get it; they never
claim an action happened.
"""
from __future__ import annotations

import os
import re

from core_py.voice_lines import say

#: Longer than this is a request, not small talk.
MAX_WORDS = 8

_STRIP = re.compile(r"[^\w\s']+")
_ES_GREET = re.compile(r"^(?:hola|buenos dias|buenas tardes|buenas noches|buenas)$")
_EN_GREET = re.compile(r"^(?:hi|hello|hey|hiya|howdy|yo|good (?:morning|afternoon|evening))"
                       r"(?: there| rebar)?$")
_EN_WHATS_UP = re.compile(r"^(?:hey )?(?:what'?s up|whats up|wassup|sup|how'?s it going)"
                          r"(?: there)?$")
_ES_WHATS_UP = re.compile(r"^(?:hola )?que tal$")
_EN_HOW = re.compile(r"^(?:hi |hey |hello )?(?:how are you(?: doing)?(?: today| now)?|"
                     r"how'?re you(?: doing)?|are you (?:ok|okay|alright)|how do you do)$")
_ES_HOW = re.compile(r"^(?:hola )?(?:c[oó]mo est[aá]s|c[oó]mo andas|qu[eé] tal est[aá]s)"
                     r"(?: hoy)?$")
_EN_THANKS = re.compile(r"^(?:thanks|thank you|thx|ty|cheers)\b")
_ES_THANKS = re.compile(r"^(?:gracias|muchas gracias|mil gracias)\b")
_EN_BYE = re.compile(r"^(?:bye|goodbye|good night|see you(?: later)?)$")
_ES_BYE = re.compile(r"^(?:adi[oó]s|chao|hasta luego|nos vemos)$")
_EN_JOKE = re.compile(r"\b(?:tell me|say|give me|share) (?:a |an |one )?(?:joke|funny)\b")
_ES_JOKE = re.compile(r"\b(?:cu[eé]ntame|dime|di) (?:un |una )?chiste\b")
_EN_WEATHER = re.compile(r"\b(?:weather|forecast|temperature)\b")
_ES_WEATHER = re.compile(r"\b(?:clima|pron[oó]stico|temperatura|tiempo (?:en|hace|de))\b")
_EN_STOCK = re.compile(r"\b(?:stock price|share price|stock quote|stock value|"
                       r"(?:current|live) price|price of [a-z]+ (?:stock|share))\b")
_ES_STOCK = re.compile(r"\b(?:precio de las acciones|precio de la acci[oó]n|cotizaci[oó]n)\b")
_EN_EMAIL = re.compile(r"\bsend (?:an? |my |the )?(?:email|e-mail|mail)\b|\bemail (?:my|the|him|"
                       r"her|them|a)\b")
_ES_EMAIL = re.compile(r"\b(?:env[ií]a|manda|mandar|enviar) (?:un |el |mi )?(?:correo|email)\b")


def _normalize(text: str) -> str:
    return " ".join(_STRIP.sub(" ", text.casefold().replace("’", "'")).split())


def _name() -> str:
    """The assistant's name is deployment configuration (default Rebar)."""
    return os.environ.get("REBAR_NAME", "Rebar")


def _say(key: str, lang: str, norm: str, **slots) -> str:
    """The reply in the language the message was written in; the same message,
    the same reply."""
    return say(None, key, _extra=(norm,), lang=lang, **slots)


def reply(text: str) -> str | None:
    """The small-talk or honest-limit reply for a short message, or None."""
    norm = _normalize(str(text or ""))
    if not norm or len(norm.split()) > MAX_WORDS:
        return None
    if _ES_GREET.match(norm):
        return _say("talk.greet", "es", norm, name=_name())
    if _EN_GREET.match(norm):
        return _say("talk.greet", "en", norm, name=_name())
    if _ES_WHATS_UP.match(norm):
        return _say("talk.whats_up", "es", norm)
    if _EN_WHATS_UP.match(norm):
        return _say("talk.whats_up", "en", norm)
    if _ES_HOW.match(norm):
        return _say("talk.how", "es", norm)
    if _EN_HOW.match(norm):
        return _say("talk.how", "en", norm)
    if _ES_THANKS.match(norm):
        return _say("talk.thanks", "es", norm)
    if _EN_THANKS.match(norm):
        return _say("talk.thanks", "en", norm)
    if _ES_BYE.match(norm):
        return _say("talk.bye", "es", norm)
    if _EN_BYE.match(norm):
        return _say("talk.bye", "en", norm)
    if _ES_JOKE.search(norm):
        return _say("talk.joke", "es", norm)
    if _EN_JOKE.search(norm):
        return _say("talk.joke", "en", norm)
    if _EN_WEATHER.search(norm):
        return _say("limit.weather", "en", norm)
    if _ES_WEATHER.search(norm):
        return _say("limit.weather", "es", norm)
    if _EN_STOCK.search(norm):
        return _say("limit.stock", "en", norm)
    if _ES_STOCK.search(norm):
        return _say("limit.stock", "es", norm)
    if _EN_EMAIL.search(norm):
        return _say("limit.email", "en", norm)
    if _ES_EMAIL.search(norm):
        return _say("limit.email", "es", norm)
    return None
