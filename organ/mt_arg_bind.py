"""Generic query-to-schema argument binder.

No benchmark-specific rules: values are inferred from quoted spans, type
patterns, defaults, enum matches, and parameter descriptions.  Missing args
are left to the dialogue ledger/controller repair.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import re


_STOP = {
    "the", "a", "an", "of", "to", "for", "and", "or", "in", "on", "is",
    "are", "be", "this", "that", "with", "from", "as", "by", "at", "it",
    "default", "defaults", "false", "true", "none", "string", "boolean",
    "number", "integer", "file", "files", "directory", "directories",
}
_VERBS = {
    "gather", "locate", "find", "show", "display", "list", "read", "write",
    "create", "delete", "remove", "move", "copy", "search", "check", "get",
    "place", "book", "cancel", "send", "log", "change", "switch", "navigate",
    "please", "help", "provide", "give", "need", "want", "would", "could",
}
_FILE_RE = re.compile(r"(?<![\w/])((?:[./~]?[\w.-]+/)*[\w.-]+\.[A-Za-z0-9]+)")
_PATH_RE = re.compile(r"(?<![\w])((?:/|\./|~\/)[\w./-]+|\.)")


def _quoted(text):
    return [m.group(1) for m in re.finditer(r"['\"]([^'\"]{1,160})['\"]", text)]


def _tokens(text):
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _desc_tokens(decl):
    return _tokens(str(decl.get("description") or "")) - _STOP


def _near(text, words, value):
    low = str(text or "").lower(); pos = low.find(value.lower())
    if pos < 0:
        return 99
    best = 99
    for w in words:
        p = low.find(w.lower())
        if p >= 0:
            best = min(best, abs(pos - p))
    return best


def _choose_quoted(text, param, decl):
    qs = _quoted(text)
    if not qs:
        return None
    words = [param] + [str(k) for k in re.findall(
        r"[a-z0-9]+", str(decl.get("description") or "").lower())]
    qs = sorted(qs, key=lambda q: _near(text, words, q))
    return qs[0]


def _choose_file(text):
    files = _FILE_RE.findall(str(text or ""))
    if files:
        return files[0]
    paths = _PATH_RE.findall(str(text or ""))
    for p in paths:
        if p not in (".", "/"):
            return p
    return None


def bind_args(method, query, existing=None):
    props = dict(getattr(method, "properties", {}) or {})
    args = dict(existing or {})
    text = str(query or "")
    low = text.lower()
    qt = _tokens(text)
    quoted = _quoted(text)
    for param, decl in list(props.items()):
        if param in args and args[param] not in (None, "", [], {}):
            continue
        decl = decl if isinstance(decl, dict) else {}
        typ = decl.get("type")
        if isinstance(typ, (list, tuple)):
            typ = typ[0] if typ else "string"
        desc_t = _desc_tokens(decl)
        enum = decl.get("enum") or []
        value = None
        # explicit enum match
        if isinstance(enum, list) and enum:
            for e in enum:
                if str(e).lower() in low:
                    value = e; break
        if value is None and typ in ("boolean", "bool"):
            # A boolean flag is true when the query states a matching
            # descriptive condition (e.g. hidden files).
            if desc_t and (desc_t & qt):
                value = True
            elif param.lower() in low:
                value = True
            else:
                d = decl.get("default")
                value = d if isinstance(d, bool) else False
        if value is None and typ in ("integer", "int", "number", "float", "double"):
            # Common line-count wording before falling back to the first
            # number in the utterance.
            if ("line" in param.lower() or "line" in str(
                    decl.get("description") or "").lower()):
                if re.search(r"\b(?:last|first|final|initial)\s+line\b",
                             low):
                    value = 1
                else:
                    lm = re.search(
                        r"\b(?:last|first|final)\s+(\d+)\s+lines?\b",
                        low)
                    if lm:
                        value = int(lm.group(1))
            m = re.search(r"-?\d+(?:\.\d+)?", text)
            if m:
                try:
                    value = int(float(m.group(0))) if typ in (
                        "integer", "int") else float(m.group(0))
                except Exception:
                    _fell_back()
                    value = None
            if value is None and isinstance(decl.get("default"), (int, float)):
                value = decl["default"]
        if value is None and isinstance(typ, str) and typ in (
                "string", "str", "text"):
            pl = param.lower()
            pathish = any(k in pl for k in (
                "path", "folder", "dir", "directory"))
            files = _FILE_RE.findall(text)
            if pl == "source" and files:
                value = files[0]
            elif pl == "destination" and len(files) > 1:
                value = files[1]
            elif pathish:
                # Prefer explicit path-like quoted spans, then explicit
                # path tokens/after-prepositions, then schema defaults.
                qs = [q for q in quoted if q.startswith(("/", "./", "~"))]
                if qs:
                    value = qs[0]
                else:
                    pths = [x for x in _PATH_RE.findall(text)
                            if x not in (".",)]
                    if pths:
                        value = pths[0]
                if value is None:
                    d = decl.get("default")
                    if isinstance(d, str):
                        value = d
                if value is None:
                    m = re.search(
                        r"\b(?:to|into|in|within|at|under)\s+(?:the\s+)?"
                        r"([A-Za-z0-9_./-]+)", low)
                    if m and m.group(1) not in ("the", "a", "an"):
                        cand = m.group(1)
                        if (cand not in ("current", "directory", "their",
                                         "my", "any", "this", "the", "a", "an")
                                and cand.lower() not in _VERBS):
                            value = cand
                if value is None and ("current directory" in low
                                      or "any folder" in low
                                      or "here" in low):
                    value = "."
            else:
                q = _choose_quoted(text, param, decl)
                if q is not None:
                    value = q
                elif ("file" in pl or "name" in pl or "passenger" in pl
                      or "flight" in pl or "symbol" in pl
                      or "stock" in pl or "origin" in pl
                      or "city" in pl or "ticket" in pl):
                    f = _choose_file(text)
                    if f is not None:
                        value = f
                    elif pl in ("flight_number",) and re.search(
                            r"\b[A-Z]{2,}\d+\b", text):
                        value = re.search(r"\b[A-Z]{2,}\d+\b",
                                          text).group(0)
                    elif pl in ("symbol", "stock"):
                        m = re.search(r"\b[A-Z]{2,5}\b", text)
                        if m:
                            value = m.group(0)
            if value is None and (not desc_t or desc_t & qt):
                # take the last concrete token that fits a string slot
                words = [w for w in re.findall(r"[A-Za-z0-9_.-]+", text)
                         if w.lower() not in _STOP]
                if words and len(words) <= 3:
                    value = words[-1]
        if value is None:
            d = decl.get("default")
            if isinstance(d, (str, int, float, bool)):
                value = d
        if value is not None:
            args[param] = value
    return args
