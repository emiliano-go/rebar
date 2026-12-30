"""Setting one value of a structured file by its key, in the file's own format.

A key is named by its name or dotted path and must be found exactly once in the file's own parse
(JSON, YAML, TOML, INI, .env). Only the value's bytes change: the type stays, every other byte stays,
and the edit is refused unless the file still parses to the same data everywhere else. A text edit
in one of these files is refused when it would touch a key. `splice` and the undo are modelled in
proofs/RebarFileEdit.lean; tests/test_file_edit.py runs the same cases in Python and Lean.
"""
from __future__ import annotations

import bisect
import configparser
import copy
import json
import os
import re
import tomllib
from typing import NamedTuple

import yaml

_FORMATS = {".json": "json", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".ini": "ini", ".cfg": "ini"}
_NAME = r"[A-Za-z0-9_-]+|\"[^\"]*\"|'[^']*'"
_HEADER = re.compile(r"^\s*(\[\[?)\s*([^\[\]]+?)\s*\]\]?\s*(?:#.*)?$")
_TOML_KEY = re.compile(r"^\s*((?:%s)(?:\s*\.\s*(?:%s))*)\s*=\s*" % (_NAME, _NAME))
_INI_KEY = re.compile(r"^(\s*)([^=:\s#;][^=:]*?)\s*([=:])\s*")
_ENV_KEY = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=\s*")
_INT = re.compile(r"[+-]?\d+")
_FLOAT = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")


class KeyEditError(Exception):
    def __init__(self, reason, detail=""):
        super().__init__(detail or reason)
        self.reason = reason
        self.detail = detail


class Place(NamedTuple):
    path: tuple     # key names, and list indices, from the top of the file
    line: int       # 1-based line of the value's start
    start: int      # value span in the text (character offsets)
    end: int
    kind: str       # string | int | float | bool | null | container | other
    quoted: str     # the quote character when the value is quoted, else ""


class Layout(NamedTuple):
    fmt: str
    places: tuple          # Place for every key and index
    keys: tuple            # (start, end) of every key token, for text edits


def fmt_of(path: str) -> str:
    """The structured format of a file by its name, or "" for any other file."""
    name = os.path.basename(path)
    if name == ".env" or name.endswith(".env"):
        return "env"
    return _FORMATS.get(os.path.splitext(name)[1].lower(), "")


def _line_starts(text: str) -> list[int]:
    return [0] + [m.end() for m in re.finditer("\n", text)]


def _line(starts: list[int], index: int) -> int:
    return bisect.bisect_right(starts, index)


def _unquote_key(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    return raw


def _kind(obj) -> str:
    if obj is None:
        return "null"
    if isinstance(obj, bool):
        return "bool"
    if isinstance(obj, int):
        return "int"
    if isinstance(obj, float):
        return "float"
    if isinstance(obj, str):
        return "string"
    return "container"


# ---- layouts: where each key's value is --------------------------------------------------------

def _json_layout(text: str) -> Layout:
    json.loads(text)                        # refuses what is not JSON; the walk below trusts it
    starts, places, keys = _line_starts(text), [], []
    dec = json.JSONDecoder()

    def ws(i: int) -> int:
        while i < len(text) and text[i] in " \t\r\n":
            i += 1
        return i

    def value(i: int, path: tuple) -> int:
        i = ws(i)
        if text[i] in "{[":
            end = container(i, path)
            kind, quoted = "container", ""
        else:
            obj, end = dec.raw_decode(text, i)
            kind, quoted = _kind(obj), ('"' if text[i] == '"' else "")
        if path:
            places.append(Place(path, _line(starts, i), i, end, kind, quoted))
        return end

    def container(i: int, path: tuple) -> int:
        opener = text[i]
        closer = "}" if opener == "{" else "]"
        j, n = ws(i + 1), 0
        if text[j] == closer:
            return j + 1
        while True:
            if opener == "{":
                key, after = json.decoder.scanstring(text, j + 1)
                keys.append((j, after))
                j = ws(after) + 1                    # past the colon
                j = value(j, path + (key,))
            else:
                j = value(j, path + (n,))
                n += 1
            j = ws(j)
            if text[j] == ",":
                j = ws(j + 1)
                continue
            return j + 1

    value(0, ())
    return Layout("json", tuple(places), tuple(keys))


def _yaml_layout(text: str) -> Layout:
    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
    except yaml.YAMLError as exc:
        raise KeyEditError("unreadable", "the YAML does not parse: %s" % exc.__class__.__name__)
    places, keys = [], []
    tags = {"tag:yaml.org,2002:int": "int", "tag:yaml.org,2002:float": "float", "tag:yaml.org,2002:bool": "bool",
            "tag:yaml.org,2002:null": "null", "tag:yaml.org,2002:str": "string"}

    def record(node, path: tuple) -> None:
        if isinstance(node, yaml.ScalarNode):
            kind = tags.get(node.tag, "other")
        else:
            kind = "container"
        quoted = node.style if isinstance(node, yaml.ScalarNode) and node.style in ("'", '"') else ""
        places.append(Place(path, node.start_mark.line + 1, node.start_mark.index, node.end_mark.index, kind, quoted))

    def walk(node, path: tuple) -> None:
        if isinstance(node, yaml.MappingNode):
            for key, val in node.value:
                if not isinstance(key, yaml.ScalarNode):
                    raise KeyEditError("unsupported", "a key that is not a plain name")
                keys.append((key.start_mark.index, key.end_mark.index))
                sub = path + (key.value,)
                record(val, sub)
                walk(val, sub)
        elif isinstance(node, yaml.SequenceNode):
            for n, val in enumerate(node.value):
                sub = path + (n,)
                record(val, sub)
                walk(val, sub)

    if root is not None:
        walk(root, ())
    return Layout("yaml", tuple(places), tuple(keys))


def _toml_layout(text: str) -> Layout:
    tomllib.loads(text)                     # refuses what is not TOML
    places, keys, base, counts = [], [], (), {}
    pos = 0
    for raw in text.splitlines(keepends=True):
        start = pos
        pos += len(raw)
        body = raw.rstrip("\r\n")
        if not body.strip() or body.lstrip().startswith("#"):
            continue
        if re.match(r"^\s*(?:\"\"\"|''')", body) or '"""' in body or "'''" in body:
            raise KeyEditError("unsupported", "a multi-line string is not edited by key")
        header = _HEADER.match(body)
        if header:
            names = tuple(_unquote_key(p) for p in header.group(2).split("."))
            keys.append((start + header.start(2), start + header.end(2)))
            if header.group(1) == "[[":
                counts[names] = counts.get(names, -1) + 1
                base = names + (counts[names],)
            else:
                base = names
            continue
        found = _TOML_KEY.match(body)
        if not found:
            continue
        names = tuple(_unquote_key(p) for p in found.group(1).split("."))
        keys.append((start + found.start(1), start + found.end(1)))
        vi = found.end()
        while vi < len(body) and body[vi] in " \t":
            vi += 1
        c = body[vi:vi + 1]
        quoted = ""
        if c in ("\"", "'"):
            quoted, j, end = c, vi + 1, None
            while j < len(body):
                if c == '"' and body[j] == "\\":
                    j += 2
                    continue
                if body[j] == c:
                    end = j + 1
                    break
                j += 1
            if end is None:
                raise KeyEditError("unsupported", "an unclosed string on line %d" % (text.count("\n", 0, start) + 1))
            kind = "string"
        elif c in ("[", "{"):
            end, kind = len(body.rstrip()), "container"
        else:
            cut = body.find("#", vi)
            end = len(body[:cut] if cut >= 0 else body.rstrip())
            end = len(body[:end].rstrip())
            word = body[vi:end]
            if word in ("true", "false"):
                kind = "bool"
            elif _INT.fullmatch(word.replace("_", "")):
                kind = "int"
            elif _FLOAT.fullmatch(word.replace("_", "")) or word in ("inf", "+inf", "-inf", "nan", "+nan", "-nan"):
                kind = "float"
            else:
                kind = "other"                  # a date or time
        path = base + names
        places.append(Place(path, text.count("\n", 0, start + vi) + 1, start + vi, start + end, kind, quoted))
    return Layout("toml", tuple(places), tuple(keys))


def _ini_layout(text: str) -> Layout:
    _ini_data(text)                         # refuses what configparser refuses
    places, keys, section = [], [], ""
    pos = 0
    for raw in text.splitlines(keepends=True):
        start = pos
        pos += len(raw)
        body = raw.rstrip("\r\n")
        stripped = body.strip()
        if not stripped or stripped[0] in "#;":
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1]
            continue
        found = _INI_KEY.match(body)
        if not found or body[:1].isspace():
            continue
        name = found.group(2).rstrip()
        keys.append((start + found.start(2), start + found.start(2) + len(name)))
        vi = found.end()
        end = len(body.rstrip())
        places.append(Place((section, name), text.count("\n", 0, start + vi) + 1, start + vi, start + end, "string", ""))
    return Layout("ini", tuple(places), tuple(keys))


def _env_layout(text: str) -> Layout:
    places, keys, pos = [], [], 0
    for raw in text.splitlines(keepends=True):
        start = pos
        pos += len(raw)
        body = raw.rstrip("\r\n")
        found = _ENV_KEY.match(body)
        if not found:
            continue
        keys.append((start + found.start(1), start + found.end(1)))
        vi = found.end()
        quoted = body[vi:vi + 1] if body[vi:vi + 1] in ("\"", "'") else ""
        if quoted:
            close = body.find(quoted, vi + 1)
            if close < 0:
                raise KeyEditError("unsupported", "an unclosed value on line %d" % (text.count("\n", 0, start) + 1))
            end = close + 1
        else:
            cut = body.find(" #", vi)
            end = len(body[:cut] if cut >= 0 else body.rstrip())
            end = len(body[:end].rstrip())
        places.append(Place((found.group(1),), text.count("\n", 0, start + vi) + 1, start + vi, start + end, "string", quoted))
    return Layout("env", tuple(places), tuple(keys))


_LAYOUTS = {"json": _json_layout, "yaml": _yaml_layout, "toml": _toml_layout, "ini": _ini_layout, "env": _env_layout}


def layout(text: str, fmt: str) -> Layout:
    try:
        return _LAYOUTS[fmt](text)
    except KeyEditError:
        raise
    except (ValueError, KeyError, IndexError, tomllib.TOMLDecodeError, configparser.Error) as exc:
        raise KeyEditError("unreadable", "the file does not parse as %s: %s" % (fmt.upper(), exc.__class__.__name__))


# ---- parsing the whole file, to prove what did and did not change -----------------------------

def _ini_data(text: str) -> dict:
    parser = configparser.ConfigParser(interpolation=None, strict=True)
    parser.optionxform = str
    parser.read_string(text)
    return {section: dict(parser.items(section, raw=True)) for section in parser.sections()}


def _env_data(text: str) -> dict:
    out = {}
    for name, value in [(p.path[0], text[p.start:p.end]) for p in _env_layout(text).places]:
        out[name] = value.strip("\"'") if value[:1] in ("\"", "'") else value
    return out


def data(text: str, fmt: str):
    if fmt == "json":
        return json.loads(text)
    if fmt == "yaml":
        return yaml.safe_load(text)
    if fmt == "toml":
        return tomllib.loads(text)
    if fmt == "ini":
        return _ini_data(text)
    return _env_data(text)


def parses(text: str, fmt: str) -> bool:
    try:
        data(text, fmt)
        return True
    except (ValueError, yaml.YAMLError, tomllib.TOMLDecodeError, configparser.Error):
        return False


def _with(tree, path: tuple, value):
    tree = copy.deepcopy(tree)
    cur = tree
    for part in path[:-1]:
        cur = cur[part]
    cur[path[-1]] = value
    return tree


# ---- the edit -----------------------------------------------------------------------------------

def splice(text: str, start: int, end: int, new: str) -> str:
    """Only the span [start, end) changes. proofs/RebarFileEdit.lean: `splice`."""
    return text[:start] + new + text[end:]


def literal(place: Place, said: str):
    """The value the words name, in the type the file holds it as. A key that holds a list, an
    object, a null or a date is not set by one value."""
    kind, text = place.kind, said.strip()
    if kind == "string":
        return said
    if kind == "int" and _INT.fullmatch(text):
        return int(text)
    if kind == "float" and _FLOAT.fullmatch(text):
        return float(text)
    if kind == "bool" and text.lower() in ("true", "false"):
        return text.lower() == "true"
    if kind in ("container", "null", "other"):
        raise KeyEditError("not_a_value", "this key holds a %s, not one value" % (
            {"container": "list or object", "null": "null", "other": "date or time"}[kind]))
    raise KeyEditError("type", "the key holds a %s; %r is not one" % (kind, said))


def render(fmt: str, place: Place, value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value) if isinstance(value, float) else str(value)
    if fmt == "yaml" and place.quoted != '"' and place.quoted != "'" and re.fullmatch(r"[A-Za-z0-9_./-]+", value) \
            and yaml.safe_load(value) == value:
        return value
    if fmt == "yaml" and place.quoted == "'":
        return "'" + value.replace("'", "''") + "'"
    if fmt == "env" or fmt == "ini":
        if "\n" in value or "\r" in value or (place.quoted and place.quoted in value):
            raise KeyEditError("unsupported", "the new value would break the line")
        return place.quoted + value + place.quoted if place.quoted else value
    if fmt in ("json", "toml", "yaml"):
        return json.dumps(value, ensure_ascii=False)
    raise KeyEditError("unsupported", fmt)


def set_value(text: str, fmt: str, place: Place, value) -> str:
    """The text with the one value replaced, proven to parse to the same data elsewhere."""
    if fmt in ("json", "toml", "yaml") and isinstance(value, float) and value != value:
        raise KeyEditError("unsupported", "nan is not set by key")
    out = splice(text, place.start, place.end, render(fmt, place, value))
    before, after = data(text, fmt), data(out, fmt)
    expected = _with(before, place.path, value)
    if repr(after) != repr(expected):
        raise KeyEditError("verify", "the edit would change more than the key")
    return out


def named(place_list: tuple, name: str) -> tuple:
    """The places a key name or dotted path names exactly."""
    return tuple(p for p in place_list if p.path and isinstance(p.path[-1], str)
                 and (name == p.path[-1] or name == ".".join(str(x) for x in p.path)))


def where(places) -> str:
    return "; ".join("%s on line %d" % (".".join(str(x) for x in p.path), p.line) for p in places)


def _occurrences(text: str, needle: str) -> list[int]:
    found, at = [], text.find(needle)
    while at >= 0:
        found.append(at)
        at = text.find(needle, at + 1)
    return found


def _on_keys(lay: Layout, text: str, old: str, found: list[int]) -> list[int]:
    return sorted({text.count("\n", 0, at) + 1 for at in found if any(s < at + len(old) and at < e for s, e in lay.keys)})


def edit(path: str, raw: bytes, old: str, new: str):
    """(new bytes, shown lines) for one edit of a structured file, or None for any other file.

    `old` is a key (its name or dotted path) or a piece of text. A key must be exactly one place in
    the file; a piece of text must occur exactly once and must not be a key. Every refusal names the
    places. Raises KeyEditError for every refusal."""
    fmt = fmt_of(path)
    if not fmt:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise KeyEditError("unreadable", "the file is not UTF-8 text")
    lay = layout(text, fmt)
    hits = named(lay.places, old)
    if len(hits) > 1:
        raise KeyEditError("ambiguous", "%r is a key in %d places: %s" % (old, len(hits), where(hits)))
    if hits:
        out = set_value(text, fmt, hits[0], literal(hits[0], new))
    else:
        if not old:
            raise KeyEditError("empty_old", "nothing to change")
        found = _occurrences(text, old)
        if not found:
            raise KeyEditError("not_found", "%r is neither a key nor text in this file" % old)
        keyed = _on_keys(lay, text, old, found)
        if keyed:
            raise KeyEditError("is_key", "%r is a key on line %s, not a value; name the key and its new value"
                               % (old, ", ".join(str(n) for n in keyed)))
        if len(found) > 1:
            raise KeyEditError("ambiguous", "%r occurs %d times, on lines %s; make it unique" % (
                old, len(found), ", ".join(str(text.count("\n", 0, at) + 1) for at in found)))
        out = splice(text, found[0], found[0] + len(old), new)
    if not parses(out, fmt):
        raise KeyEditError("verify", "the edited file would not parse")
    encoded = out.encode("utf-8")
    return encoded, shown(raw, encoded)


def check_all(path: str, raw: bytes, old: str, new: str) -> None:
    """A replace-all in a structured file: no occurrence may be a key, and the result must parse."""
    fmt = fmt_of(path)
    if not fmt:
        return
    text = raw.decode("utf-8")
    lay = layout(text, fmt)
    keyed = _on_keys(lay, text, old, _occurrences(text, old))
    if keyed:
        raise KeyEditError("is_key", "%r is a key on line %s, not a value" % (old, ", ".join(str(n) for n in keyed)))
    if not parses(text.replace(old, new), fmt):
        raise KeyEditError("verify", "the edited file would not parse")


def shown(before: bytes, after: bytes) -> list[dict]:
    """The lines that differ, with their numbers, before and after (at most eight)."""
    old = before.decode("utf-8", "replace").split("\n")
    new = after.decode("utf-8", "replace").split("\n")
    head = 0
    while head < min(len(old), len(new)) and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < min(len(old), len(new)) - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1
    old_mid, new_mid = old[head:len(old) - tail], new[head:len(new) - tail]
    rows = [{"line": head + k + 1,
             "before": (old_mid[k] if k < len(old_mid) else "").rstrip("\r"),
             "after": (new_mid[k] if k < len(new_mid) else "").rstrip("\r")}
            for k in range(max(len(old_mid), len(new_mid)))]
    return rows[:8]
