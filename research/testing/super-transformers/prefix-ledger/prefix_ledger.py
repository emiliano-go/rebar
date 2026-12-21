"""PrefixLedger: a deterministic typed multi-turn state ledger.

The ledger carries conversation state as typed slots instead of relying on a
longer context window.  It is written only from the user's turns and from the
tool calls the agent itself executed (their arguments and results).  It never
reads benchmark ground truth, a gold answer, or a test file.

Slot types are inferred from the field name and the value::

    file dir id number text list dict bool

Every entry keeps its origin (``user``, ``arg`` or ``result``), the turn it was
seen in, and the method that produced it, so a later resolution can say which
antecedent it used.  Nothing here is learned: resolution is a fixed set of
rules over the typed stacks.
"""
from __future__ import annotations

import ast
import json
import re
from collections import defaultdict

__all__ = ["TypedLedger", "Entry", "infer_type"]

_FILE_EXT = re.compile(r"\.[A-Za-z0-9]{1,6}$")

_CONTENT_KEYS = (
    "content", "message", "comment", "description", "title", "resolution",
    "pattern", "text", "body", "summary", "response", "output", "diff",
)

_DIR_KEYS = ("dir", "dir_name", "dirname", "directory", "folder")


_NUMBER_KEYS = (
    "amount", "price", "cost", "value", "budget", "limit", "count", "number",
    "num", "lines", "line", "total", "average", "result", "balance", "distance",
    "weight", "percent", "percentage", "rate", "score",
)

_ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4,
             "last": -1}
#: Number-like parameters, by exact name (a qualifier such as ``passport`` in
#: ``passport_number`` makes the value an identifier, not a quantity).
_NUMBER_PARAMS = set(_NUMBER_KEYS) | {"num_lines", "line_count", "n", "k"}

#: Verbs after which ``it`` is an object pronoun rather than a dummy subject.
_OBJECT_VERBS = (
    "copy|move|sort|display|show|open|delete|remove|read|view|cat|grep|count|"
    "rename|secure|juxtapose|compare|archive|save|write|append|concatenate|"
    "inspect|analy[sz]e|check|edit|update|print|output|find|locate|extract|"
    "summari[sz]e|calculate|compute|upload|download|send|fetch|retrieve|"
    "process|split|merge|clean|validate|verify|parse|convert|touch|create|"
    "organize|organise|list|diff|tail|head|chmod|backup|restore"
)

#: Explicit cues that a follow-up is assigning the pending value.
_CUE = re.compile(r"\b(to be exact|exactly|specifically|in fact|actually|"
                  r"i mean|it should be|should be|the value is|namely)\b",
                  re.I)

_ERROR_WORDS = ("error", "not found", "cannot", "can't", "no such", "invalid",
                "not logged in", "not authenticated", "please login",
                "missing", "failed", "does not exist")


def _snake(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def looks_like_file(value):
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or " " in text:
        return False
    if _FILE_EXT.search(text):
        return True
    return "/" in text and not text.endswith("/")


def _looks_like_dir(value):
    if not isinstance(value, str):
        return False
    text = value.strip()
    return bool(text) and (text.endswith("/") or
                           (not _FILE_EXT.search(text) and " " not in text
                            and "." not in text))


def infer_type(key, value):
    """The slot type of one argument or result leaf."""
    k = _snake(key)
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    if any(word in k for word in _CONTENT_KEYS):
        return "text"
    if k.endswith("_id") or k == "id":
        return "id"
    if k in ("file", "filename", "file_name", "filepath", "file_path") or \
            "filename" in k:
        return "file"
    if k == "path":
        return ("file" if looks_like_file(value)
                else "dir" if _looks_like_dir(value) else "text")
    if k in _DIR_KEYS or k.endswith("_dir"):
        return "dir"
    if k in _NUMBER_PARAMS or k.endswith(("_count", "_lines", "_amount",
                                         "_price", "_total")):
        return "number"
    if looks_like_file(value):
        return "file"
    if _looks_like_dir(value) and ("dir" in k or "folder" in k or
                                  "path" in k):
        return "dir"
    return "text"


def _as_data(value):
    """The executor returns strings; a dict result arrives as JSON text."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("{", "["):
            try:
                return json.loads(text)
            except ValueError:
                try:                      # the executor also prints reprs
                    return ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    return value
    return value


def _flatten(obj, out=None):
    out = {} if out is None else out
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, dict):
                _flatten(value, out)
            else:
                out[str(key)] = value
    return out


def _is_error(result):
    text = str(result).strip().lower()
    if text.startswith("error") or text.startswith("traceback"):
        return True
    return any(word in text for word in _ERROR_WORDS)


class Entry:
    """One typed slot write."""

    __slots__ = ("seq", "origin", "type", "key", "value", "turn", "source")

    def __init__(self, seq, origin, type_, key, value, turn, source):
        self.seq = seq
        self.origin = origin      # user | arg | result
        self.type = type_
        self.key = key
        self.value = value
        self.turn = turn
        self.source = source

    def __repr__(self):
        return "Entry(%s, %s, %s=%r, turn=%d)" % (
            self.origin, self.type, self.key, self.value, self.turn)

    def as_dict(self):
        return {"origin": self.origin, "type": self.type, "key": self.key,
                "value": self.value if isinstance(
                    self.value, (str, int, float, bool, list, dict, type(None))
                ) else str(self.value),
                "turn": self.turn, "source": self.source}


class TypedLedger:
    """Typed stacks written by the conversation and read by later turns."""

    MAX_LIST = 200

    def __init__(self):
        self.entries = []
        self._by_type = defaultdict(list)
        self._by_key = defaultdict(list)
        self.calls = []
        self.failures = []
        self.last_fill = {"labeled": 0, "typed": 0}
        self._seq = 0

    # -- writing -----------------------------------------------------------
    def _add(self, origin, key, value, turn, source, type_=None):
        if value is None:
            return None
        self._seq += 1
        entry = Entry(self._seq, origin, type_ or infer_type(key, value),
                      _snake(key), value, turn, source)
        self.entries.append(entry)
        self._by_type[entry.type].append(entry)
        self._by_key[entry.key].append(entry)
        return entry

    def ingest_user(self, turn, text):
        """Typed literals the user's turn states explicitly."""
        text = str(text or "")
        for literal in re.findall(r"'([^']*)'|\"([^\"]*)\"", text):
            value = literal[0] or literal[1]
            if not value:
                continue
            kind = "file" if looks_like_file(value) else "text"
            self._add("user", "literal", value, turn, "user", type_=kind)
        for token in re.findall(r"[\w./-]*[\w-]+\.[A-Za-z0-9]{1,6}\b", text):
            self._add("user", "file", token, turn, "user")
        for token in re.findall(r"\bUSR\d+\b", text):
            self._add("user", "user_id", token, turn, "user")

    def ingest_call(self, turn, call, result):
        """Record one executed call: its arguments and its typed result."""
        name = getattr(call, "name", str(call))
        args = dict(getattr(call, "args", {}) or {})
        data = _as_data(result)
        self.calls.append({"turn": turn, "method": name, "args": args,
                           "result": data if isinstance(
                               data, (dict, list, str, int, float, bool,
                                      type(None))) else str(data)})
        for key, value in args.items():
            self._add("arg", key, value, turn, name)
        if isinstance(data, dict):
            for key, value in _flatten(data).items():
                self._add("result", key, value, turn, name)
            if data:
                self._add("result", "result", str(data)[:400], turn, name,
                          type_="text")
        elif isinstance(data, list):
            self._add("result", "list", data[:self.MAX_LIST], turn, name)
            for item in data[:self.MAX_LIST]:
                if isinstance(item, str):
                    self._add("result", "item", item, turn, name)
                elif isinstance(item, dict):
                    for key, value in _flatten(item).items():
                        self._add("result", key, value, turn, name)
        else:
            self._add("result", "result", data, turn, name)
        if _is_error(result):
            self.failures.append({"turn": turn, "method": name, "args": args,
                                  "error": str(result)[:300]})
        return data

    # -- reading -----------------------------------------------------------
    def latest(self, type_=None, key=None, origins=None, prefer_non_user=False):
        """Most recent entry matching the filters."""
        if key is not None:
            pool = self._by_key.get(_snake(key), [])
        elif type_ is not None:
            pool = self._by_type.get(type_, [])
        else:
            pool = self.entries
        best = None
        for entry in reversed(pool):
            if origins is not None and entry.origin not in origins:
                continue
            if type_ is not None and entry.type != type_:
                continue
            if prefer_non_user and entry.origin == "user":
                if best is None:
                    best = entry          # keep as a weaker fallback
                continue
            return entry
        return best

    def values(self, type_=None, key=None, limit=None):
        pool = (self._by_key.get(_snake(key), []) if key is not None
                else self._by_type.get(type_, []) if type_ is not None
                else self.entries)
        out = [e.value for e in pool]
        return out[-limit:] if limit else out

    def ordinal(self, index, noun=""):
        """The n-th (or last) item of the most recent list result."""
        for entry in reversed(self._by_type.get("list", [])):
            items = entry.value if isinstance(entry.value, list) else []
            if noun in ("file", "document"):
                items = [i for i in items if looks_like_file(i)]
            elif noun in ("folder", "directory"):
                items = [i for i in items if not looks_like_file(i)]
            if items:
                try:
                    return items[index]
                except IndexError:
                    return None
        # no list result: fall back to the typed stacks
        if noun in ("file", "document"):
            stack = self._by_type.get("file", [])
        elif noun in ("folder", "directory"):
            stack = self._by_type.get("dir", [])
        else:
            stack = [e for t in ("file", "dir", "id", "number", "text")
                     for e in self._by_type.get(t, [])]
            stack.sort(key=lambda e: e.seq)
        if not stack:
            return None
        try:
            return stack[index].value
        except IndexError:
            return None

    def slot(self, param, clause=""):
        """A typed value for an implicit parameter, or ``None``.

        Order: an exact result/argument key, then a name alias, then the
        parameter's expected type.  User-stated literals are only a fallback
        so a fresh literal in the request cannot shadow the tool history.
        """
        p = _snake(param)
        entry = self.latest(key=p, prefer_non_user=True)
        if entry is not None and entry.origin != "user":
            return entry.value
        for alias in _aliases(p):
            entry = self.latest(key=alias, prefer_non_user=True)
            if entry is not None and entry.origin != "user":
                return entry.value
        want = param_type(p)
        if want:
            entry = self.latest(type_=want, prefer_non_user=True)
            if entry is not None and entry.origin != "user":
                return entry.value
        if entry is not None:
            return entry.value
        return None

    def slot_confident(self, param):
        """A typed value for ``param`` only when the history is unambiguous.

        Unlike :meth:`slot`, a type-only match is accepted only when every
        non-user entry of that type carries the same value, so a stack of
        different numbers cannot silently supply the wrong one.
        """
        p = _snake(param)
        entry = self.latest(key=p, origins=("arg", "result"))
        if entry is not None:
            return entry.value
        for alias in _aliases(p):
            entry = self.latest(key=alias, origins=("arg", "result"))
            if entry is not None:
                return entry.value
        want = param_type(p)
        if want:
            values = []
            for item in reversed(self._by_type.get(want, [])):
                if item.origin == "user":
                    continue
                if item.value not in values:
                    values.append(item.value)
                if len(values) > 1:
                    break
            if len(values) == 1:
                return values[0]
        return None

    def slot_any(self, keys):
        """First typed value among ``keys`` (used by the Facts adapter)."""
        for key in keys:
            entry = self.latest(key=key, prefer_non_user=True)
            if entry is not None:
                return entry.value
        for key in keys:
            want = param_type(_snake(key))
            if want:
                entry = self.latest(type_=want, prefer_non_user=True)
                if entry is not None:
                    return entry.value
        return None

    # -- text resolution ---------------------------------------------------
    def resolve_text(self, text):
        """Rewrite a turn's anaphora to the typed values they denote."""
        out = str(text or "")
        if not out:
            return out
        out = self._resolve_ordinals(out)
        out = self._resolve_possessives(out)
        out = self._resolve_definites(out)
        out = self._resolve_object_pronouns(out)
        return out

    def _quote(self, value):
        text = str(value)
        if "'" in text:
            return '"%s"' % text
        return "'%s'" % text

    def _resolve_ordinals(self, text):
        def repl(match):
            index = _ORDINALS[match.group(1).lower()]
            value = self.ordinal(index, match.group(2).lower())
            return self._quote(value) if value is not None else match.group(0)
        return re.sub(r"\bthe\s+(first|second|third|fourth|fifth|last)\s+"
                      r"(file|document|folder|directory|one)\b",
                      repl, text, flags=re.I)

    def _resolve_possessives(self, text):
        file_ = self.latest(type_="file")
        if file_ is None:
            return text

        def repl(match):
            noun = match.group(1).lower()
            if noun.startswith("content") or noun in ("data", "text",
                                                      "lines"):
                return "the %s of %s" % (noun, self._quote(file_.value))
            return match.group(0)
        return re.sub(r"\bits\s+(contents?|data|text|lines|name|path)\b",
                      repl, text, flags=re.I)

    def _resolve_definites(self, text):
        file_ = self.latest(type_="file")
        dir_ = self.latest(type_="dir")

        def file_repl(match):
            if file_ is None:
                return match.group(0)
            return self._quote(file_.value)

        def dir_repl(match):
            if dir_ is None:
                return match.group(0)
            return self._quote(dir_.value)

        text = re.sub(r"\bthe\s+(?:previous|last|same)\s+"
                      r"(?:file|document)\b", file_repl, text, flags=re.I)
        text = re.sub(r"\bthe\s+(?:previous|last|same)\s+"
                      r"(?:directory|folder|dir)\b", dir_repl, text,
                      flags=re.I)
        return text

    def _resolve_object_pronouns(self, text):
        file_ = self.latest(type_="file")
        if file_ is None:
            return text
        # a turn that already names a file is left alone: the pronoun may
        # denote a different one and there is no way to prove which
        if re.search(r"'[^']*\.[A-Za-z0-9]{1,6}'|\"[^\"]*\.[A-Za-z0-9]{1,6}\"",
                     text):
            return text
        return re.sub(r"\b(%s)\s+it\b" % _OBJECT_VERBS,
                      lambda m: "%s %s" % (m.group(1), self._quote(file_.value)),
                      text, flags=re.I)

    # -- pending obligations ----------------------------------------------
    def pending_fill(self, unresolved, follow_up, strict=False, cue=False):
        """Typed slots a follow-up turn supplies for a pending obligation.

        ``strict`` accepts only an explicit labelled assignment
        ("the file is 'x'"); the default also fills a single missing slot
        from the follow-up's value when its type matches.  ``cue`` requires
        an explicit assignment cue (or the parameter's own name) before that
        type-only fill.
        """
        self.last_fill = {"labeled": 0, "typed": 0}
        method = getattr(unresolved, "method", None)
        reason = str(getattr(unresolved, "reason", "") or "")
        missing = []
        if reason.startswith("missing:"):
            missing = [p for p in reason.split(":", 1)[1].split(",") if p]
        elif method is not None:
            args = getattr(unresolved, "args", {}) or {}
            missing = [p for p in method.required if p not in args]
        if not missing:
            return {}
        text = str(follow_up or "")
        filled = {}
        assigned = re.finditer(
            r"(?:the\s+)?([\w ]{1,48}?)\s*(?:is|should be|:|=)\s*"
            r"('[^']*'|\"[^\"]*\"|\d+(?:\.\d+)?|[\w./-]+)", text, re.I)
        for match in assigned:
            label = _snake(match.group(1))
            raw = match.group(2)
            value = raw[1:-1] if raw[:1] in ("'", '"') else raw
            for param in missing:
                if param in filled:
                    continue
                if _label_matches(label, param):
                    filled[param] = _cast(value, param)
                    self.last_fill["labeled"] += 1
        if len(missing) == 1 and missing[0] not in filled and not strict:
            param = missing[0]
            named = any(word in _snake(text) for word in _snake(param).split("_")
                        if len(word) > 2)
            if not cue or named or _CUE.search(text):
                value = _last_typed_value(text, param)
                if value is not None:
                    filled[param] = value
                    self.last_fill["typed"] += 1
        return filled

    # -- reporting ---------------------------------------------------------
    def summary(self):
        return {
            "entries": len(self.entries),
            "by_type": {t: len(v) for t, v in sorted(self._by_type.items())},
            "by_origin": {o: sum(1 for e in self.entries if e.origin == o)
                          for o in ("user", "arg", "result")},
            "calls": len(self.calls),
            "failures": len(self.failures),
            "top_keys": sorted({e.key for e in self.entries}),
        }


def _aliases(param):
    p = _snake(param)
    out = []
    if p in ("filename", "file_name", "filepath", "file_path", "file"):
        out = ["file", "filename", "file_name", "path", "name"]
    elif p in ("dir_name", "directory", "folder", "dir", "dirname"):
        out = ["dir", "dir_name", "folder", "directory", "path"]
    elif p.endswith("_id"):
        out = [p, p[:-3] + "id", p[:-3]]
    elif p == "id":
        out = ["id", "user_id", "ticket_id", "order_id"]
    elif param_type(p) == "text":
        out = ["content", "message", "diff_lines", "matching_lines",
               "sorted_content", "file_content", "terminal_output",
               "last_lines", "result"]
    elif param_type(p) == "number":
        out = ["count", "number", "result", "total", "amount", "price"]
    return out


def param_type(param):
    """The slot type a parameter name expects, or ``None``."""
    p = _snake(param)
    if p in ("filename", "file_name", "filepath", "file_path", "file"):
        return "file"
    if p in ("dir_name", "directory", "folder", "dir", "dirname"):
        return "dir"
    if p.endswith("_id") or p == "id":
        return "id"
    if any(word in p for word in _CONTENT_KEYS):
        return "text"
    if p in _NUMBER_PARAMS or p.endswith(("_count", "_lines", "_amount",
                                          "_price", "_total")):
        return "number"
    return None


def _label_matches(label, param):
    label = _snake(label)
    param = _snake(param)
    if not label:
        return False
    if label == param or label in param or param in label:
        return True
    words = set(label.split("_")) & set(param.split("_"))
    return bool(words)


def _cast(value, param):
    want = param_type(param)
    if want == "number":
        try:
            return float(value) if "." in str(value) else int(value)
        except (TypeError, ValueError):
            return value
    return value


def _last_typed_value(text, param):
    want = param_type(param)
    if want == "number":
        found = re.findall(r"\b\d+(?:\.\d+)?\b", text)
        if found:
            return _cast(found[-1], param)
    if want in ("file", "dir", "id", "text"):
        quoted = re.findall(r"'([^']*)'|\"([^\"]*)\"", text)
        if quoted:
            value = quoted[-1][0] or quoted[-1][1]
            return value
        if want == "file":
            found = re.findall(r"[\w./-]*[\w-]+\.[A-Za-z0-9]{1,6}\b", text)
            if found:
                return found[-1]
    return None
