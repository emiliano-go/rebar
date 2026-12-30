"""The gate replays web results: what was fetched once is what every later run reads."""
import pytest

from core_py.web_cache import frozen


def test_frozen_replays_and_keeps_no_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("REBAR_WEB_CACHE_DIR", raising=False)
    assert frozen("k", ("a",), lambda: 1) == 1 and frozen("k", ("a",), lambda: 2) == 2
    monkeypatch.setenv("REBAR_WEB_CACHE_DIR", str(tmp_path))
    with pytest.raises(OSError):
        frozen("k", ("a",), lambda: (_ for _ in ()).throw(OSError()))
    assert frozen("k", ("a",), lambda: 3) == 3
    assert frozen("k", ("a",), lambda: 4) == 3
