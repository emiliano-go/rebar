"""The reply catalogs: same keys and slots everywhere, no fallback, facts verbatim."""
import datetime
import json
import os
import re
import shutil
import string
from pathlib import Path

import pytest

from core_py import small_talk, voice, voice_lines as V

ROOT = Path(__file__).resolve().parents[1]
FACTS = ("Verona Kestrel", "1873", "https://example.org/kestrel", "42.75")


@pytest.fixture(autouse=True)
def _fresh():
    voice.reset()
    V.set_language("")
    yield
    V.set_language("")
    voice.reset()


def _frames(value):
    return [f for v in value.values() for f in v] if isinstance(value, dict) else value


def _slots(value):
    return {n for f in _frames(value) for _, n, _, _ in string.Formatter().parse(f) if n}


def test_every_catalog_has_the_same_keys_and_slots():
    assert {"en", "es"} <= set(V.languages())
    reference = V.catalog("en")["messages"]
    for code in V.languages():
        messages = V.catalog(code)["messages"]
        assert set(messages) == set(reference), code
        for key, value in messages.items():
            assert _slots(value) == _slots(reference[key]), (code, key)
    assert V.check() == []


def test_every_key_named_in_the_code_exists():
    used = set()
    call = re.compile(r"\b(?:say|compose|more|_say)\(\s*(?:r|None),?\s*\"([a-z_]+(?:\.[a-z0-9_]+)+)\"")
    for folder in ("core_py", "organ", "tool_system"):
        for path in (ROOT / folder).rglob("*.py"):
            if not path.name.endswith("_test.py"):
                used |= set(call.findall(path.read_text(encoding="utf-8")))
    used = {k for k in used if not k.endswith(("_", "."))}
    assert len(used) > 100
    assert used - set(V.catalog("en")["messages"]) == set()


def _copy_catalogs(tmp_path, monkeypatch):
    for code in V.languages():
        shutil.copy(os.path.join(V.LOCALES_DIR, code + ".json"), tmp_path)
    monkeypatch.setattr(V, "LOCALES_DIR", str(tmp_path))


def test_a_missing_key_or_catalog_raises_instead_of_using_english(tmp_path, monkeypatch):
    _copy_catalogs(tmp_path, monkeypatch)
    data = json.loads((tmp_path / "es.json").read_text(encoding="utf-8"))
    del data["messages"]["docs.lead"]
    (tmp_path / "es.json").write_text(json.dumps(data), encoding="utf-8")
    V.set_language("es")
    with pytest.raises(KeyError):
        V.say(None, "docs.lead")
    assert "es: missing docs.lead" in V.check()
    V.set_language("de")
    with pytest.raises(FileNotFoundError):
        V.say(None, "web.note")


def test_a_missing_slot_raises():
    with pytest.raises(KeyError):
        V.say(None, "web.head")


def _fake_language(tmp_path, monkeypatch):
    """A third language written only as data: three plural forms, its own order."""
    _copy_catalogs(tmp_path, monkeypatch)
    data = json.loads((tmp_path / "en.json").read_text(encoding="utf-8"))
    for key, value in data["messages"].items():
        mark = lambda frames: ["zz " + f for f in frames]
        if not key.startswith(("list.", "number.", "money.", "date.", "time.")):
            data["messages"][key] = ({k: mark(v) for k, v in value.items()}
                                     if isinstance(value, dict) else mark(value))
    messages = data["messages"]
    messages["list.and.pair"] = ["{b} ko {a}"]
    messages["number.decimal"] = [";"]
    messages["date.long"] = ["{month}/{day} {weekday}"]
    messages["count.entries"] = {"one": ["{n} ru"], "few": ["{n} rua"], "other": ["{n} ruo"]}
    for key, value in messages.items():
        if isinstance(value, dict):
            value.setdefault("few", value["other"])
    data["language"] = "zz"
    data["forbidden"] = []
    data["plural_rules"] = [{"form": "one", "in": [1]},
                            {"form": "few", "mod": 10, "in": [[2, 4]],
                             "not_mod": 100, "not_in": [[12, 14]]}]
    (tmp_path / "zz.json").write_text(json.dumps(data), encoding="utf-8")


def test_a_third_language_needs_only_a_file(tmp_path, monkeypatch):
    _fake_language(tmp_path, monkeypatch)
    assert V.check() == []
    V.set_language("zz")
    assert [V.say(None, "count.entries", n=n) for n in (1, 3, 5, 12, 23)] == [
        "1 ru", "3 rua", "5 ruo", "12 ruo", "23 rua"]
    assert V.join_words(["A", "B"]) == "B ko A"
    assert V.money(4.5, "usd") == "USD 4;50"
    day = datetime.date(2026, 1, 5)
    assert V.date_words(day, datetime.date(2026, 3, 1)) == "January/5 Monday"
    saved = V.record_sentence(None, "shopping", {"item": "Oat milk"})
    assert saved.startswith("zz ") and "oat milk" in saved
    assert small_talk.reply("thanks") .startswith("You're welcome")


@pytest.mark.parametrize("code", ["en", "es"])
@pytest.mark.parametrize("lead", ["docs.lead", "explain.lead", "answer.lead",
                                  "summary.lead", "research.lead", "conflict.lead"])
def test_a_lead_leaves_the_evidence_verbatim(code, lead):
    V.set_language(code)
    body = '"%s was founded in %s." [1]\n\nTotal %s' % (FACTS[0], FACTS[1], FACTS[3])
    sources = "1. [%s](%s)" % (FACTS[0], FACTS[2])
    out = V.compose({"ask": "x"}, lead, body, sources)
    assert out.endswith(body + "\n\n" + sources)
    assert not any(fact in out[:out.index(body)] for fact in FACTS)


@pytest.mark.parametrize("code", ["en", "es"])
def test_rendered_answers_keep_every_fact(code):
    import api_core
    V.set_language(code)
    evidence = "%s was founded in %s. Source: %s" % FACTS[:3]
    for result in ({"status": "done", "tool": "web", "query": FACTS[0], "value": evidence},
                   {"status": "done", "tool": "explain", "value": evidence},
                   {"status": "done", "tool": "summarize", "value": evidence},
                   {"status": "done", "tool": "docs", "action": "query",
                    "value": evidence, "source": "history.md"},
                   {"status": "conflict", "tool": "docs", "value": evidence,
                    "source": ["history.md"]}):
        out = api_core.render(dict(result, ask="tell me"))
        assert evidence in out, result
        assert out != evidence, result
