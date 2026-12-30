"""Weather questions, answered from forecast numbers instead of page sentences.

A weather page states "today" as of when it was written and builds its numbers in the browser, so
quoting it is often wrong or impossible. The forecast is data: code reads the place and the day from
the question, asks Open-Meteo (free for non-commercial use, no key), and states the numbers it got.
Only the place name and its coordinates are sent.

    asked(question) -> Ask | None      None: not a forecast question, the page finder handles it
    answer(ask)     -> result dict in the shape of web_research.run_find_research
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from organ import web_find

GEOCODE = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST = "https://api.open-meteo.com/v1/forecast"
SOURCE = {"index": 1, "title": "Open-Meteo forecast", "url": "https://open-meteo.com/", "date": None}

_TOPIC = re.compile(r"\b(weather|forecast|rain(?:ing|y)?|snow(?:ing|y)?|sunny|cloudy|windy|storm(?:y)?|umbrella|"
                    r"temperature|degrees|how (?:hot|cold|warm)|hot|cold|warm)\b", re.I)
_STRONG = re.compile(r"\b(weather|forecast)\b", re.I)
_WHEN = re.compile(r"\b(today|tonight|right now|now|currently|at the moment|tomorrow|this week(?:end)?|"
                   r"next week|on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b", re.I)
# a question about climate, history or physics is not a forecast
_NOT = re.compile(r"\b(average|usually|typical|climate|normally|record|ever|boil|melt|freez|cook|oven|body|"
                  r"in (?:january|february|march|april|may|june|july|august|september|october|november|december)|"
                  r"(?:19|20)\d\d|mean|means|define|definition)\w*", re.I)
_PLACE = re.compile(r"\b(?:in|for|at)\s+((?:[A-ZÀ-Þ][\w'.\-]*)(?:[ \-](?:de|da|do|del|upon|am|la|le|[A-ZÀ-Þ][\w'.\-]*))*"
                    r"(?:,\s*[A-ZÀ-Þ][\w .\-]*?)?)(?=\s*(?:\?|$|today|tonight|tomorrow|right|now|this|next|on|currently|at the)\b|\s*[?.!]?$)")
# "weather in new york right now", typed without capitals; the place service says whether it exists
_TYPED = re.compile(r"\b(?:in|for|at)\s+(?!(?:the|my|our|a|an|this|that|here|there|\d)\b)([a-zà-þ][\w'.\-]*(?:\s+[a-zà-þ][\w'.\-]*){0,3}?)"
                    r"(?=\s*(?:[?.!,]|$|(?:today|tonight|tomorrow|right now|now|this|next|on|currently|at the)\b))")
_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_CODES = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
          51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
          61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
          71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light rain showers",
          81: "rain showers", 82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers",
          95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with heavy hail"}


@dataclass
class Ask:
    place: str          # "" when the question names none
    when: str           # "now", "today", "tomorrow", "weekend", "week" or a weekday
    fahrenheit: bool


def asked(question: str) -> Optional[Ask]:
    q = (question or "").strip()
    if not _TOPIC.search(q) or _NOT.search(q):
        return None
    when, place = _WHEN.search(q), _PLACE.search(q)
    if not (_STRONG.search(q) or when):
        return None
    word = (when.group(1).lower() if when else "now")
    if word.startswith("on "):
        word = word[3:]
    elif word in ("right now", "now", "currently", "at the moment"):
        word = "now"
    elif word == "tonight":
        word = "today"
    elif word == "this weekend":
        word = "weekend"
    elif word in ("this week", "next week"):
        word = "week"
    if place is None:
        place = _TYPED.search(q)
    name = place.group(1).strip(" .,") if place else ""
    return Ask(name, word, bool(re.search(r"\bfahrenheit\b|°F", q, re.I)))


def _get(url: str, params: dict) -> dict:
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "rebar-model/1.0", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=float(os.environ.get("REBAR_SEARCH_TIMEOUT", "8"))) as resp:
            return json.loads(resp.read(1 << 20))
    except (OSError, ValueError) as exc:
        raise web_find.Unreachable("weather service: %s" % exc) from exc


def _find_place(place: str) -> Optional[dict]:
    name, _, within = (part.strip() for part in place.partition(","))
    found = _get(GEOCODE, {"name": name, "count": 10, "language": "en", "format": "json"}).get("results") or []
    if within:
        w = within.lower()
        found = [r for r in found if w in (str(r.get("country", "")).lower(), str(r.get("admin1", "")).lower(),
                                           str(r.get("country_code", "")).lower())]
    return found[0] if found else None


def _days(when: str, dates: List[str]) -> List[int]:
    """Which entries of the daily forecast, whose first is today at the place, the question means."""
    weekday = [dt.date.fromisoformat(d).weekday() for d in dates]
    if when == "tomorrow":
        return [1]
    if when == "weekend":
        first = next(i for i, w in enumerate(weekday) if w >= 5)
        return [first] + ([first + 1] if weekday[first] == 5 and first + 1 < len(dates) else [])
    if when == "week":
        return list(range(min(7, len(dates))))
    if when in _DAYS:
        return [next(i for i, w in enumerate(weekday) if w == _DAYS.index(when))]
    return [0]


def _abstain(reason: str, detail: str) -> Dict[str, Any]:
    return {"status": "abstain", "tool": "research", "reason": reason, "detail": detail, "diagnostics": {}}


def answer(ask: Ask) -> Dict[str, Any]:
    if not ask.place:
        return _abstain("weather_place_missing", "Which town or city?")
    spot = _find_place(ask.place)
    if spot is None:
        return _abstain("weather_place_unknown", "No place called %s." % ask.place)
    params = {"latitude": spot["latitude"], "longitude": spot["longitude"], "timezone": "auto", "forecast_days": 8,
              "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
              "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max"}
    unit = "\u00b0F" if ask.fahrenheit else "\u00b0C"
    if ask.fahrenheit:
        params["temperature_unit"] = "fahrenheit"
    data = _get(FORECAST, params)
    daily, now = data["daily"], data["current"]
    where = ", ".join(dict.fromkeys(x for x in (spot["name"], spot.get("admin1"), spot.get("country")) if x))
    lines = []
    if ask.when == "now":
        lines.append("%s right now: %s, %d%s (feels like %d%s), wind %d km/h." % (
            where, _CODES.get(now["weather_code"], "unknown sky"), round(now["temperature_2m"]), unit,
            round(now["apparent_temperature"]), unit, round(now["wind_speed_10m"])))
    for i in _days("today" if ask.when == "now" else ask.when, daily["time"]):
        date = dt.date.fromisoformat(daily["time"][i])
        lines.append("%s%s %d %s: %s, %d to %d%s, chance of rain or snow %d%%." % (
            "" if ask.when == "now" else where + ", ", date.strftime("%A"), date.day, date.strftime("%B"),
            _CODES.get(daily["weather_code"][i], "unknown sky"), round(daily["temperature_2m_min"][i]),
            round(daily["temperature_2m_max"][i]), unit, daily["precipitation_probability_max"][i] or 0))
    value = "\n".join(lines) + "\n\u2014 Open-Meteo forecast (local time there)"
    return {"status": "done", "tool": "research", "value": value, "sources": [dict(SOURCE)],
            "confidence": 1.0, "diagnostics": {"weather": {"place": where, "when": ask.when}}, "kept_texts": lines}
