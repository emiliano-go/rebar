"""The language packs shared by the organ, claims and the answer surface.

One JSON file in ``data/languages`` describes one language (schema
``rebar-language-pack/v1``): codes and aliases, script and analyzer family,
function words for detection, stopwords, stem and cognate suffix rules,
currency aliases, number separators, month names, date order, sentence
punctuation and answer templates where a language ships them. ``_base.json``
carries the language-independent defaults and has no code.

This module is deliberately only data access. It never imports the organ, a
tool or the answer renderer, so both the engine and the HTTP surface can read
the same packs without a cycle. A malformed external pack is reported through
``diagnostics()`` instead of being trusted; an unknown language simply has no
stopwords and keeps the generic Unicode behavior.
"""

import json
import os
import re
from functools import lru_cache

SCHEMA = "rebar-language-pack/v1"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_PACK_DIR = os.path.join(ROOT, "data", "languages")
ENV_PACKS = "REBAR_LANGUAGE_PACKS"
DEFAULT_LOCALE = "en"
ANALYZERS = ("unicode", "latin", "space", "cjk")
DATE_ORDERS = ("dmy", "mdy", "ymd")


class LanguagePackError(ValueError):
    """A shipped pack is unreadable or violates the schema."""


class LanguagePack:
    """One validated pack, with its source path for diagnostics."""

    def __init__(self, path, data):
        self.path = path
        self.data = data

    @property
    def code(self):
        return self.data.get("code")

    @property
    def name(self):
        return self.data.get("name") or self.code or "base"

    @property
    def aliases(self):
        return tuple(self.data.get("aliases") or ())

    @property
    def script(self):
        return self.data.get("script") or "any"

    @property
    def analyzer(self):
        return self.data.get("analyzer") or "unicode"

    @property
    def function_words(self):
        return tuple(self.data.get("function_words") or ())

    @property
    def stopwords(self):
        return tuple(self.data.get("stopwords") or ())

    @property
    def months(self):
        out = {}
        for key, names in (self.data.get("months") or {}).items():
            out[int(key)] = tuple(names)
        return out

    @property
    def date_order(self):
        return tuple((self.data.get("date") or {}).get("order") or ())

    @property
    def sentence(self):
        return self.data.get("sentence") or {}

    @property
    def templates(self):
        return dict(self.data.get("templates") or {})

    @property
    def locale_supported(self):
        return bool((self.data.get("locale") or {}).get("supported"))

    @property
    def answer_templates(self):
        return bool((self.data.get("locale") or {}).get("answer_templates"))

    @property
    def is_default(self):
        return bool(self.data.get("default"))

    def __repr__(self):
        return "LanguagePack(%r)" % (self.code or "base",)


class _Registry:
    def __init__(self, packs, diagnostics):
        self.packs = tuple(packs)
        self.diagnostics = tuple(diagnostics)
        self.by_code = {}
        for index, pack in enumerate(self.packs):
            if not pack.code:
                continue
            for key in (pack.code,) + pack.aliases:
                normal = _normalise(key)
                if normal not in self.by_code:
                    self.by_code[normal] = index

    def pack(self, code):
        if not isinstance(code, str) or not code.strip():
            return None
        key = _normalise(code)
        index = self.by_code.get(key)
        if index is None:
            index = self.by_code.get(key.split("-")[0])
        return self.packs[index] if index is not None else None


def _normalise(code):
    return str(code).strip().lower().replace("_", "-")


def _json_files(directory):
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    return [
        os.path.join(directory, name)
        for name in names
        if name.endswith(".json") and name != "schema.json"
        and not name.startswith(".")
    ]


def _env_paths():
    raw = os.environ.get(ENV_PACKS)
    if not raw:
        return []
    out = []
    for entry in raw.split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        if os.path.isdir(entry):
            out.extend(
                path for path in _json_files(entry)
                if not os.path.basename(path).startswith("_")
            )
        elif entry.endswith(".json"):
            out.append(entry)
    return out


def _validate(pack, path):
    data = pack.data
    where = os.path.basename(path)
    if data.get("schema") != SCHEMA:
        raise LanguagePackError(
            "%s: schema must be %r, got %r"
            % (where, SCHEMA, data.get("schema")))
    if data.get("role") == "base":
        return
    if not isinstance(data.get("code"), str) or not data["code"].strip():
        raise LanguagePackError("%s: a language pack needs a code" % where)
    if pack.analyzer not in ANALYZERS:
        raise LanguagePackError(
            "%s: unknown analyzer %r (choose from %s)"
            % (where, pack.analyzer, ", ".join(ANALYZERS)))
    for number in pack.months:
        if not 1 <= number <= 12:
            raise LanguagePackError("%s: month %d is outside 1..12"
                                    % (where, number))
    bad = [order for order in pack.date_order if order not in DATE_ORDERS]
    if bad:
        raise LanguagePackError("%s: unknown date order %r" % (where, bad))
    for key, value in pack.templates.items():
        if not isinstance(value, str):
            raise LanguagePackError(
                "%s: answer template %r must be a string" % (where, key))


@lru_cache(maxsize=1)
def _registry():
    packs = []
    diagnostics = []
    paths = _json_files(DEFAULT_PACK_DIR) + _env_paths()
    if not paths:
        diagnostics.append(
            "no language packs found under %s" % DEFAULT_PACK_DIR)
    for path in paths:
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise LanguagePackError("%s: pack must be a JSON object"
                                        % os.path.basename(path))
            pack = LanguagePack(path, data)
            _validate(pack, path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            if os.path.dirname(os.path.abspath(path)) == DEFAULT_PACK_DIR:
                raise
            diagnostics.append(str(exc))
            continue
        packs.append(pack)
    return _Registry(packs, diagnostics)


def reload():
    """Drop the cached registry (tests that change REBAR_LANGUAGE_PACKS)."""
    _registry.cache_clear()


def packs():
    """Every loaded pack, base first."""
    return _registry().packs


def languages():
    """Every pack that describes a language (has a code)."""
    return tuple(pack for pack in packs() if pack.code)


def diagnostics():
    """Non-fatal problems from external packs."""
    return _registry().diagnostics


def pack(code):
    """The pack for a code or alias, or None for an unknown language."""
    return _registry().pack(code)


def supported_locales():
    """Codes whose pack claims locale/answer support."""
    return tuple(pack.code for pack in languages() if pack.locale_supported)


def answer_locales():
    """Codes that actually ship answer templates."""
    return tuple(pack.code for pack in languages() if pack.answer_templates)


def default_locale():
    """The declared default, else the first answer locale, else English."""
    for pack in languages():
        if pack.is_default:
            return pack.code
    shipped = answer_locales()
    if shipped:
        return shipped[0]
    supported = supported_locales()
    return supported[0] if supported else DEFAULT_LOCALE


def sentence_terminators():
    """Terminator characters from every pack, in first-seen order."""
    out = []
    for pack in packs():
        for char in pack.sentence.get("terminators") or ():
            if char not in out:
                out.append(char)
    return "".join(out)


def sentence_start_ranges():
    """Regex character-class fragments that may start a sentence."""
    out = []
    for pack in packs():
        for fragment in pack.sentence.get("start_ranges") or ():
            if fragment not in out:
                out.append(fragment)
    return tuple(out)


def abbreviations():
    """Sentence-internal abbreviation forms from every pack."""
    out = []
    for pack in packs():
        for word in pack.sentence.get("abbreviations") or ():
            if word not in out:
                out.append(word)
    return tuple(out)


def _starter_fragment(fragment):
    if re.fullmatch(r"[A-Za-z0-9]-[A-Za-z0-9]", fragment):
        return fragment
    if len(fragment) == 1 and not fragment.isalnum():
        return re.escape(fragment)
    if len(fragment) == 1 and fragment.isalnum():
        return re.escape(fragment)
    raise LanguagePackError("unsafe sentence start range %r" % fragment)


def sentence_split_pattern():
    """The regex that splits a line after a terminator and before a starter."""
    terminators = "".join(re.escape(c) for c in sentence_terminators())
    starters = "".join(_starter_fragment(f) for f in sentence_start_ranges())
    if not terminators or not starters:
        return r"(?!)"
    return r"(?<=[%s])\s+(?=[%s])" % (terminators, starters)


def abbreviation_pattern():
    """The regex matching a trailing abbreviation period."""
    words = sorted(abbreviations(), key=len, reverse=True)
    if not words:
        return r"(?!x)x"
    return r"\b(?:%s)\.$" % "|".join(re.escape(w) for w in words)
