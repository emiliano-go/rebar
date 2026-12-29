"""Currency conversion is the math move's job, not the engine's."""
from types import SimpleNamespace

from core_py.registry_api import RegistryApiMixin
from loop_moves import plans


class _LaneCtl(RegistryApiMixin):
    pending = None

    def __init__(self):
        self.calls = []

    def _hostile_screen(self, text):
        return None

    def _negation_screen(self, text, low):
        return None, low

    def _currency_command(self, text, low):
        self.calls.append(("currency", text, low))
        return {"status": "done", "tool": "currency", "action": "query",
                "value": "100.00 USD = 92.59 EUR"}


def test_the_engine_offers_currency_as_a_loop_lane():
    ctl = _LaneCtl()
    got = ctl.loop_lane("currency", "convert 100 USD to EUR")
    assert got["status"] == "done" and "92.59" in got["value"]
    assert ctl.calls == [("currency", "convert 100 USD to EUR", "convert 100 usd to eur")]


def test_a_non_conversion_never_reaches_currency():
    ctl = _LaneCtl()
    assert ctl.loop_lane("currency", "tell me a story about a lighthouse") is None
    assert ctl.calls == []


def test_the_math_move_renders_the_currency_lane_reply():
    class Ctl:
        def loop_lane(self, name, text):
            assert name == "currency"
            return {"status": "done", "tool": "currency", "action": "query",
                    "value": "100.00 USD = 92.59 EUR",
                    "converted": [{"from": "USD", "to": "EUR", "value": 92.59}]}

    turn = SimpleNamespace(plain=True, user="parity", ctl=Ctl())
    obs = plans.moves(turn)["math"].run("convert 100 USD to EUR", None)
    assert obs is not None and obs.status == "done" and "92.59 EUR" in obs.text
