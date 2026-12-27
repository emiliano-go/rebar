"""Plain small talk and honest limits, answered before the routing lanes.

Only a short, whole message matches: a greeting, a thank-you, a how-are-you, a goodbye, a
joke request, or a request for something this assistant cannot reach (live weather, live
prices, sending email). English and Spanish. Anything else returns None and the normal
lanes handle it, so a real request is never answered with small talk.

The limit replies say what cannot be done and where the person can get it; they never
claim an action happened.
"""
from __future__ import annotations

import re

#: Longer than this is a request, not small talk.
MAX_WORDS = 8

_STRIP = re.compile(r"[^\w\s']+")
_EN_JOKES = (
    "Why did the spreadsheet cry? It had too many unresolved cells.",
    "I would tell you a UDP joke, but you might not get it.",
    "Why do programmers prefer dark mode? Because light attracts bugs.",
)
_ES_JOKES = (
    "¿Qué le dice un jaguar a otro? ¡Jaguar you!",
    "¿Cuál es el colmo de un programador? Tener una novia que siempre le da la razón.",
)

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


def _pick(options: tuple[str, ...], norm: str) -> str:
    """One reply from the table, chosen by the message itself: the same message, same reply."""
    return options[sum(map(ord, norm)) % len(options)]


def reply(text: str) -> str | None:
    """The small-talk or honest-limit reply for a short message, or None."""
    norm = _normalize(str(text or ""))
    if not norm or len(norm.split()) > MAX_WORDS:
        return None
    if _ES_GREET.match(norm):
        return "¡Hola! ¿En qué te puedo ayudar?"
    if _EN_GREET.match(norm):
        return "Hi! What can I help you with?"
    if _ES_WHATS_UP.match(norm):
        return "¿Qué tal? ¿En qué te ayudo?"
    if _EN_WHATS_UP.match(norm):
        return "Not much. What can I help you with?"
    if _ES_HOW.match(norm):
        return "Bien, gracias. ¿En qué te puedo ayudar?"
    if _EN_HOW.match(norm):
        return "Doing well, thanks for asking. What can I help you with?"
    if _ES_THANKS.match(norm):
        return "¡De nada!"
    if _EN_THANKS.match(norm):
        return "You're welcome."
    if _ES_BYE.match(norm):
        return "¡Hasta luego!"
    if _EN_BYE.match(norm):
        return "Bye for now."
    if _ES_JOKE.search(norm):
        return _pick(_ES_JOKES, norm)
    if _EN_JOKE.search(norm):
        return _pick(_EN_JOKES, norm)
    if _EN_WEATHER.search(norm):
        return ("I can't check live weather, so I don't know what it is like there right now. "
                "A weather site or app will have the current forecast.")
    if _ES_WEATHER.search(norm):
        return ("No puedo consultar el tiempo en vivo, así que no sé cómo está ahora mismo. "
                "Una app del tiempo tendrá el pronóstico actual.")
    if _EN_STOCK.search(norm):
        return ("I don't have live market data, so I can't give the current price. "
                "A broker or finance site will show it.")
    if _ES_STOCK.search(norm):
        return ("No tengo datos de mercado en vivo, así que no puedo dar el precio actual. "
                "Un broker o una web financiera lo mostrará.")
    if _EN_EMAIL.search(norm):
        return ("I can't send email from here, so nothing has been sent. "
                "You'll need to send it from your mail app.")
    if _ES_EMAIL.search(norm):
        return ("No puedo enviar correos desde aquí, así que no he enviado nada. "
                "Tendrás que enviarlo desde tu aplicación de correo.")
    return None
