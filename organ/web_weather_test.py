import pytest

from organ import web_weather as w


@pytest.mark.parametrize("q,place,when", [
    ("What's the weather like in Lisbon today?", "Lisbon", "today"),
    ("Is it going to rain in Dublin tomorrow?", "Dublin", "tomorrow"),
    ("What's the temperature in Oslo right now?", "Oslo", "now"),
    ("Will it be sunny in Madrid this weekend?", "Madrid", "weekend"),
    ("weather in New York on Friday", "New York", "friday"),
    ("How cold is it in Rio de Janeiro now?", "Rio de Janeiro", "now"),
    ("Weather forecast for Paris, Texas", "Paris, Texas", "now"),
    ("Do I need an umbrella today?", "", "today"),
])
def test_forecast_questions(q, place, when):
    got = w.asked(q)
    assert got and (got.place, got.when) == (place, when)


@pytest.mark.parametrize("q", [
    "What is the boiling temperature of water?",
    "What is the average temperature in Antarctica?",
    "What does a weather front mean?",
    "Who wrote The Snow Queen?",
    "How hot is the Sun?",
    "What was the weather in London in 1952?",
    "Is it hot in Cairo in July?",
])
def test_other_questions(q):
    assert w.asked(q) is None


def test_answer_states_only_fetched_numbers(monkeypatch):
    def get(url, params):
        if url == w.GEOCODE:
            return {"results": [{"name": "Oslo", "admin1": "Oslo", "country": "Norway", "latitude": 1, "longitude": 2}]}
        return {"current": {"temperature_2m": -3.4, "apparent_temperature": -8, "weather_code": 71,
                            "wind_speed_10m": 12},
                "daily": {"time": ["2026-12-28", "2026-12-29"], "weather_code": [71, 3],
                          "temperature_2m_max": [-1, 0], "temperature_2m_min": [-6, -5],
                          "precipitation_probability_max": [80, 10]}}
    monkeypatch.setattr(w, "_get", get)
    got = w.answer(w.asked("What's the temperature in Oslo right now?"))
    assert "Oslo, Norway right now: light snow, -3°C (feels like -8°C), wind 12 km/h." in got["value"]
    assert "Monday 28 December: light snow, -6 to -1°C, chance of rain or snow 80%." in got["value"]
