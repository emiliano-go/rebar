"""A web service that refuses (403) is a miss the loop goes on from, whoever is asked."""
import io
import urllib.error
import urllib.request

import pytest

from organ import web_research


@pytest.mark.parametrize("question", ["what is the weather in Oslo tomorrow?", "who designed the Oresund bridge?",
                                      "how tall is the Eiffel tower?"])
@pytest.mark.parametrize("code", [403, 429, 500])
def test_a_refusal_is_reported_and_does_not_raise(monkeypatch, question, code):
    def refuse(req, *a, **k):
        raise urllib.error.HTTPError(getattr(req, "full_url", str(req)), code, "refused", {}, io.BytesIO(b""))
    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", lambda self, req, *a, **k: refuse(req))
    got = web_research.run_find_research(question, timeout_s=5, hold={})
    assert got["status"] != "done" and got["reason"] == "web_unreachable"
