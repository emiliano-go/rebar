"""A value of a structured file is set by its key, and every other byte stays.

The unit tests run the parsers of core_py/safe_bash/keyedit.py; the chat tests run a real turn
through the safe file path (ask, yes or no, undo). Temporary folders only.
"""
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from core_py.safe_bash import keyedit
from core_py.safe_bash.keyedit import KeyEditError

LEAN = Path.home() / ".elan/bin/lean"
PROOF = Path(__file__).parents[1] / "proofs" / "RebarFileEdit.lean"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MCP_HOME = os.environ.get("REBAR_MCP_HOME") or os.path.join(os.path.dirname(ROOT), "rebar-mcp")


def _edit(name, text, old, new):
    got = keyedit.edit(name, text.encode("utf-8") if isinstance(text, str) else text, old, new)
    return None if got is None else got[0].decode("utf-8")


def _refused(name, text, old, new):
    with pytest.raises(KeyEditError) as info:
        keyedit.edit(name, text.encode("utf-8"), old, new)
    return info.value


# ---- by format: only the value's bytes change, and the file still parses -------------------------

def test_json_value_keeps_int_type_and_every_other_byte():
    before = '{\n  "port": 8080,\n  "name": "app"\n}\n'
    after = _edit("config.json", before, "port", "9000")
    assert after == '{\n  "port": 9000,\n  "name": "app"\n}\n'
    assert keyedit.data(after, "json") == {"port": 9000, "name": "app"}


def test_json_string_stays_a_string_and_an_int_is_not_made_one_by_a_word():
    assert _edit("c.json", '{"port": "8080"}', "port", "9000") == '{"port": "9000"}'
    assert _refused("c.json", '{"port": 8080}', "port", "lots").reason == "type"


def test_json_nested_key_is_found_by_dotted_path_and_crlf_survives():
    before = '{\r\n  "server": {\r\n    "port": 1\r\n  }\r\n}'
    after = _edit("c.json", before, "server.port", "2")
    assert after == '{\r\n  "server": {\r\n    "port": 2\r\n  }\r\n}'


def test_json_key_that_is_in_two_places_is_refused_with_the_places():
    err = _refused("c.json", '{"port": 1, "srv": {"port": 2}}', "port", "9")
    assert err.reason == "ambiguous"
    assert "port on line 1" in err.detail and "srv.port on line 1" in err.detail


def test_json_duplicate_key_in_one_object_is_refused():
    err = _refused("c.json", '{\n"port": 1,\n"port": 2\n}', "port", "9")
    assert err.reason == "ambiguous" and "line 2" in err.detail and "line 3" in err.detail


def test_json_key_name_inside_a_string_value_is_not_a_second_place():
    assert _edit("c.json", '{"note": "port", "port": 1}', "port", "7") == '{"note": "port", "port": 7}'


def test_text_that_is_part_of_a_key_is_refused_not_replaced():
    err = _refused("c.json", '{"port": 1}', "po", "x")
    assert err.reason == "is_key" and "line 1" in err.detail


def test_text_occurring_twice_is_refused_with_its_lines():
    err = _refused("c.json", '{\n"a": "x",\n"b": "x"\n}', "x", "y")
    assert err.reason == "ambiguous" and "lines 2, 3" in err.detail


def test_a_list_or_object_is_not_set_by_one_value():
    assert _refused("c.json", '{"ports": [1, 2]}', "ports", "3").reason == "not_a_value"


def test_toml_value_keeps_its_comment_and_comments_are_not_keys():
    before = '# port = 1\n[server]\nport = 8080 # main\nname = "x"\n'
    after = _edit("c.toml", before, "server.port", "9000")
    assert after == '# port = 1\n[server]\nport = 9000 # main\nname = "x"\n'


def test_toml_array_table_entries_are_places():
    err = _refused("c.toml", '[[items]]\nport = 2\n[[items]]\nport = 3\n', "port", "9")
    assert err.reason == "ambiguous" and "items.0.port" in err.detail and "items.1.port" in err.detail


def test_toml_multiline_string_is_refused():
    assert _refused("c.toml", 'a = """\nport = 1\n"""\nport = 2\n', "port", "9").reason == "unsupported"


def test_yaml_value_keeps_quotes_and_other_lines():
    before = 'port: 8080\nname: "app"\nserver:\n  port: 1\n'
    assert _edit("c.yaml", before, "server.port", "2") == 'port: 8080\nname: "app"\nserver:\n  port: 2\n'
    assert _edit("c.yml", 'name: "app"\n', "name", "x y") == 'name: "x y"\n'


def test_ini_and_env_values_are_strings_and_keep_their_quotes():
    assert _edit("c.ini", "[main]\nport = 8080\nname: app\n", "main.port", "9000") == "[main]\nport = 9000\nname: app\n"
    assert _edit("prod.env", 'export PORT=8080\nNAME="x y" # c\n', "PORT", "9000") == 'export PORT=9000\nNAME="x y" # c\n'
    assert _edit("prod.env", 'NAME="x y"\n', "NAME", "z") == 'NAME="z"\n'


def test_no_trailing_newline_is_kept():
    assert _edit("c.json", '{"port": 1}', "port", "2") == '{"port": 2}'


def test_a_non_structured_file_is_not_touched_by_this_module():
    assert keyedit.edit("notes.txt", b"port 1\n", "port", "2") is None


def test_a_file_that_does_not_parse_is_refused():
    assert _refused("c.json", '{"port": 1', "port", "2").reason == "unreadable"


@pytest.mark.parametrize("name,text,old,new", [
    ("c.json", '{"port": 8080}', "port", "9000"), ("c.toml", "port = 8080\n", "port", "9000"),
    ("c.yaml", "port: 8080\n", "port", "9000"), ("c.ini", "[s]\nport = 8080\n", "s.port", "9000"),
    ("c.env", "PORT=8080\n", "PORT", "9000")])
def test_setting_the_old_value_back_gives_the_same_bytes(name, text, old, new):
    after = _edit(name, text, old, new)
    assert after != text
    assert _edit(name, after, old, "8080") == text


# ---- the proof model, tied to Python by random cases -----------------------------------------------

@pytest.mark.skipif(not LEAN.exists(), reason="Lean is not installed")
def test_the_same_splice_in_lean(tmp_path):
    rng = random.Random(9)
    cases = []
    for _ in range(120):
        n = rng.randint(0, 6)
        xs = [rng.randint(0, 5) for _ in range(n)]
        s = rng.randint(0, n)
        e = rng.randint(s, n)
        new = [rng.randint(0, 5) for _ in range(rng.randint(0, 3))]
        cases.append((xs, s, e, new))
    lits = lambda xs: "[%s]" % ", ".join(str(x) for x in xs) if xs else "([] : List Nat)"
    lines, want = [], []
    for xs, s, e, new in cases:
        out = xs[:s] + new + xs[e:]
        back = out[:s] + xs[s:e] + out[s + len(new):]
        want.append((str(out), str(back)))
        lines.append("#eval IO.println (toString (RebarFileEdit.splice (%s : List Nat) %d %d %s))" % (lits(xs), s, e, lits(new)))
        lines.append("#eval IO.println (toString (RebarFileEdit.splice (RebarFileEdit.splice (%s : List Nat) %d %d %s) %d (%d + %s.length) ((((%s : List Nat).take %d).drop %d))))"
                     % (lits(xs), s, e, lits(new), s, s, lits(new), lits(xs), e, s))
    file = tmp_path / "Check.lean"
    file.write_text(PROOF.read_text(encoding="utf-8") + "\nopen RebarFileEdit\n" + "\n".join(lines) + "\n", encoding="utf-8")
    got = subprocess.run([str(LEAN), str(file)], capture_output=True, text=True, timeout=240)
    assert got.returncode == 0, got.stdout + got.stderr
    rows = got.stdout.strip().splitlines()
    assert rows == [piece for pair in want for piece in pair]


# ---- the chat path: ask, then yes, no, or undo ------------------------------------------------------

@pytest.fixture()
def ctl(tmp_path, monkeypatch):
    monkeypatch.setenv("REBAR_MCP_HOME", MCP_HOME)
    monkeypatch.setenv("REBAR_TOTEM", "0")
    monkeypatch.setenv("REBAR_LEARN", "0")
    monkeypatch.setenv("REBAR_SCHEDULE", "0")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("REBAR_DATA_ROOT", str(data))
    tool_system = os.path.join(ROOT, "tool_system")
    if tool_system not in sys.path:
        sys.path.insert(0, tool_system)
    from engine_inproc import ToolCtl
    yield ToolCtl(user="file-edit-test", data=str(data))


@pytest.fixture()
def config(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    path = ws / "config.json"
    path.write_bytes(b'{\r\n  "port": 8080,\r\n  "name": "app"\r\n}')
    return path


needs_engine = pytest.mark.skipif(not os.path.isdir(MCP_HOME), reason="rebar-mcp checkout not available")


@needs_engine
def test_chat_shows_the_exact_lines_and_sets_only_the_value_on_yes(ctl, config):
    original = config.read_bytes()
    asked = ctl.turn("change port to 9000 in %s" % config, session_id="s")
    assert asked["status"] == "pending_confirm", asked
    shown = asked["preview"]["shown"]
    assert shown == [{"file": "config.json", "line": 2, "before": '  "port": 8080,', "after": '  "port": 9000,'}]
    assert "config.json, line 2" in asked["reply"] and '"port": 9000' in asked["reply"]
    assert config.read_bytes() == original
    done = ctl.turn("yes", session_id="s")
    assert done["status"] == "done", done
    assert config.read_bytes() == original.replace(b"8080", b"9000")


@needs_engine
def test_no_leaves_the_file_as_it_was(ctl, config):
    original = config.read_bytes()
    assert ctl.turn("change port to 9000 in %s" % config, session_id="s")["status"] == "pending_confirm"
    assert ctl.turn("no", session_id="s")["status"] == "declined"
    assert config.read_bytes() == original


@needs_engine
def test_a_file_changed_before_yes_is_not_written(ctl, config):
    assert ctl.turn("change port to 9000 in %s" % config, session_id="s")["status"] == "pending_confirm"
    outside = b'{"port": 1}'
    config.write_bytes(outside)
    assert ctl.turn("yes", session_id="s")["status"] == "declined"
    assert config.read_bytes() == outside


def _undo_plan(ctl):
    # the shell's own undo, asked directly: chat routing sends this phrase to the explain lane first
    from core_py.safe_bash import bridge
    return bridge.handle(ctl, "undo the last file change")


@needs_engine
def test_undo_restores_the_exact_bytes(ctl, config):
    original = config.read_bytes()
    assert ctl.turn("change port to 9000 in %s" % config, session_id="s")["status"] == "pending_confirm"
    assert ctl.turn("yes", session_id="s")["status"] == "done"
    assert _undo_plan(ctl)["status"] == "pending_confirm"
    assert ctl.turn("yes", session_id="s")["status"] == "done"
    assert config.read_bytes() == original


@needs_engine
def test_undo_after_an_outside_edit_is_refused_and_keeps_the_edit(ctl, config):
    assert ctl.turn("change port to 9000 in %s" % config, session_id="s")["status"] == "pending_confirm"
    assert ctl.turn("yes", session_id="s")["status"] == "done"
    outside = b'{"port": 5}'
    config.write_bytes(outside)
    refused = _undo_plan(ctl)
    assert refused["status"] == "abstain" and "changed after that edit" in str(refused)
    assert config.read_bytes() == outside


@needs_engine
def test_places_are_named_when_the_key_is_not_one_place(ctl, tmp_path):
    path = tmp_path / "ws" / "nested.json"
    path.parent.mkdir()
    path.write_bytes(b'{"port": 1, "srv": {"port": 2}}')
    result = ctl.turn("change port to 9 in %s" % path, session_id="s")
    assert result["status"] != "pending_confirm"
    assert path.read_bytes() == b'{"port": 1, "srv": {"port": 2}}'
    assert "srv.port on line 1" in str(result)
