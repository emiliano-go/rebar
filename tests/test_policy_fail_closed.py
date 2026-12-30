"""Policy failures must deny the web fallback rather than widening access."""
from __future__ import annotations

import pytest
import core_py.shared  # noqa: F401 - establish the core import order
from core_py import handle_gates as HG


class _BoomPolicy:
    def allowed(self, *args, **kwargs):
        raise RuntimeError("policy backend exploded")


class _FakeHost:
    user = "local"
    _docs_note = None

    def __init__(self):
        self.policy = _BoomPolicy()

    def _surface(self, name):
        return {"level": "external"}


def test_policy_exception_does_not_fall_through_to_web(monkeypatch):
    monkeypatch.setattr(HG, "_docs_first_open_answer", lambda self, text: None)
    host = _FakeHost()
    with pytest.raises(RuntimeError, match="exploded"):     # said out loud, and nothing is searched
        HG.HandleGatesMixin._structured_open_answer(host, "what is this?")
