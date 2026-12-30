"""The schema surface: compile a spec to compact text, give it readable aliases.

Two deterministic, model-free levers from the schema-surface finding:

* **compile** - a JSON schema rendered as one compact line
  (``name [arg:type arg:type*]``) with no JSON punctuation.  Every byte saved
  is a decoding step for the model, and the required marker keeps the
  information that matters.
* **alias** - the ways a person might pronounce a tool's name (singular or
  plural, hyphen/underscore/space, verb first).  Aliases are presentation
  only: the canonical name stays the registry key, and an alias that two
  tools would share is dropped rather than guessed.

No tool names are special-cased; everything is derived from the spec.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

from functools import lru_cache
import math
import os
import re
import unicodedata

from core_py.shared import CREATE_VERBS, DELETE_VERBS, EDIT_VERBS, QUERY_VERBS

_VERBS = frozenset(str(v).lower() for v in
                   set(CREATE_VERBS) | set(DELETE_VERBS) | set(EDIT_VERBS)
                   | set(QUERY_VERBS))

_SEP = re.compile(r"[^a-z0-9]+")
#: Unicode word characters for evidence matching.  Tool schemas and requests
#: are not always ASCII (``uber.ride`` in a Vietnamese turn, Chinese/Korean
#: catalogues): ``\w`` with Python's Unicode tables keeps letters in every
#: script, while ``[^\W_]`` excludes the underscore separator.
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CJK_RANGES = (
    (0x3040, 0x30ff),   # Hiragana / Katakana
    (0x3400, 0x4dbf),   # CJK Extension A
    (0x4e00, 0x9fff),   # CJK Unified Ideographs
    (0xac00, 0xd7af),   # Hangul Syllables
    (0x1100, 0x11ff),   # Hangul Jamo
)
_LATIN_FOLD = str.maketrans({
    "đ": "d", "ð": "d", "ø": "o", "ł": "l", "æ": "ae", "œ": "oe",
    "ß": "ss", "þ": "th",
})
_EN_STOP = frozenset("""
a about above after again against all am an and any are as at be because
been before being below between both but by can could did do does doing down
during each few for from further had has have having he her here hers him his
how i if in into is it its just me more most my no nor not of off on once only
or other our out over own same she should so some such than that the their
them then there these they this those through to too under until up very was
we were what when where which while who whom whose why will with would you
your
""".split())


@lru_cache(maxsize=8192)
def _is_cjk(ch):
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


@lru_cache(maxsize=8192)
def _fold_word(word):
    """Accent-folded lowercase form of one word, strokes included."""
    folded = unicodedata.normalize("NFKD", word.casefold())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return folded.translate(_LATIN_FOLD)


_STEM_INVARIANT = frozenset(
    "news series species physics mathematics economics politics ethics means "
    "lens".split())


@lru_cache(maxsize=8192)
def _stem(token):
    """A light, deterministic stem shared by requests and schemas.

    Exact spelling still matches because both sides pass through the same
    rule; the folds only let inflections meet (``cook``/``cooking``,
    ``accelerate``/``acceleration``, ``cities``/``city``).  Non-ASCII words
    are left alone - the Unicode fold is the whole rule there.
    """
    tok = str(token or "")
    if len(tok) < 4 or not tok.isascii() or not tok.isalpha() \
            or tok in _STEM_INVARIANT:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        tok = tok[:-3] + "y"
    elif tok.endswith(("sses", "xes", "zes", "ches", "shes")):
        tok = tok[:-2]
    elif tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        tok = tok[:-1]
    if len(tok) >= 6 and tok.endswith("ing"):
        tok = tok[:-3]
    elif len(tok) >= 5 and tok.endswith("ed"):
        tok = tok[:-2]
    elif len(tok) >= 7 and tok.endswith("ation"):
        tok = tok[:-5] + "ate"
    if len(tok) >= 5 and tok.endswith("e"):
        tok = tok[:-1]
    if len(tok) >= 4 and tok[-1] == tok[-2] and tok[-1] not in "lsz":
        tok = tok[:-1]
    return tok


@lru_cache(maxsize=256)
def _request_language(text):
    """The best-matching shipped language pack for ``text``, or None.

    Detection uses the pack's function words, not its stopwords: stopword
    lists carry ordinary words from other languages (German "war", "die",
    "den") that must never filter English evidence.  A tie or a single hit
    is unresolved and falls back to the compact English list.
    """
    try:
        from core_py import language_packs
    except Exception:
        _fell_back()
        return None
    tokens = {_fold_word(t) for t in _WORD_RE.findall(str(text or ""))}
    if not tokens:
        return None
    best = None
    best_score = 0
    tied = False
    for pack in language_packs.languages():
        words = {_fold_word(str(w)) for w in pack.function_words}
        score = len(tokens & words)
        if score > best_score:
            best, best_score, tied = pack, score, False
        elif score and score == best_score:
            tied = True
    if best_score < 2 or tied:
        return None
    return best


def _stopwords(text=""):
    """Function words for the request's language plus compact English grammar.

    Only the detected pack contributes stopwords.  Unioning every language
    pack globally would drop common English words that are function words
    elsewhere ("war", "die", "den", "son") and turn an ordinary request into
    a no-evidence one.
    """
    words = set(_EN_STOP)
    pack = _request_language(text)
    if pack is not None:
        words.update(_fold_word(str(w)) for w in pack.stopwords)
        words.update(_fold_word(str(w)) for w in pack.function_words)
    return words


@lru_cache(maxsize=512)
def _stop_set(text=""):
    return frozenset(_stopwords(text))


#: Open-domain wh-questions are requests for information even when the
#: question names nothing in a generic search/QA tool's schema ("what is
#: Imjin war").  The prior is only consulted when the ordinary evidence
#: finds nothing at all, so a question about the weather still ranks the
#: weather tool through its own words.
_QUESTION_RE = re.compile(
    r"^\s*(?:what|who|whom|whose|which|when|where|why|how)\b", re.I)
_KNOWLEDGE_PRIOR = " information web search answer question"


def _prose_tokens(text):
    """Evidence tokens for prose fields: numeric literals are not identity.

    A schema's parameter description can publish an example date
    ("'2023-04-15'") or a count; a request carrying any date/money/number
    would otherwise score every tool whose prose happens to show one.  A
    number in the tool name or argument name stays evidence.
    """
    return [tok for tok in _canonical_tokens(text, False) if not tok.isdigit()]


@lru_cache(maxsize=16384)
def _stems(word):
    """Canonical stems for one folded word, with ies-plural ambiguity.

    ``movies`` is ``movie`` + ``s`` while ``cities`` is ``city`` + ``ies``;
    without a dictionary both readings are kept so either request spelling
    finds the schema.  All other words have one light stem.
    """
    primary = _stem(word)
    out = [primary]
    if word.endswith("ies") and len(word) > 4:
        alt = _stem(word[:-1])
        if alt != primary and alt not in out:
            out.append(alt)
    return tuple(out)


#: Retrieval-intent verbs.  A request that says "looking for" or "search"
#: is asking a search tool to retrieve something; expanding the query with
#: the family lets a schema whose name/description chose another member of
#: the family ("search_advice") still receive the evidence.  ``find`` is a
#: family target but not a trigger: it is used by non-retrieval requests too
#: ("find the intersection"), where blanket expansion adds false evidence.
_INTENT_FAMILY = frozenset("search find look seek".split())
# Stored in the same stemmed form as canonical query tokens.
_INTENT_TRIGGERS = frozenset(
    stem
    for word in "search look seek locate retrieve fetch discover".split()
    for stem in _stems(_fold_word(word))
)
_KNOWLEDGE_TOOL_WORDS = frozenset(
    stem
    for word in "information web search answer question knowledge".split()
    for stem in _stems(_fold_word(word))
)


def _expand_intent(tokens):
    out = list(tokens)
    if any(t in _INTENT_TRIGGERS for t in tokens):
        for word in sorted(_INTENT_FAMILY):
            if word not in out:
                out.append(word)
    return out


@lru_cache(maxsize=4096)
def _canonical_tokens_cached(text, drop_stopwords, expand_intent, stop_key):
    return tuple(_canonical_tokens_impl(
        text, drop_stopwords, expand_intent,
        frozenset(stop_key) if stop_key is not None else None))


def _canonical_tokens(text, drop_stopwords=True, expand_intent=False,
                      stop=None):
    """Canonical evidence tokens for one text, preserving script.

    Latin words are accent-folded, lightly stemmed and (for a query)
    stopword-filtered; identifier words split at camelCase too.  CJK/Kana/
    Hangul runs become character bigrams so a Chinese or Korean phrase can
    meet the same phrase inside a schema without a word segmenter.  The
    result is a list in first-seen order.
    """
    stop_key = None if stop is None else frozenset(stop)
    return list(_canonical_tokens_cached(
        str(text or ""), bool(drop_stopwords), bool(expand_intent), stop_key))


def _canonical_tokens_impl(text, drop_stopwords=True, expand_intent=False,
                           stop=None):
    text = str(text or "")
    if not text:
        return []
    text = _CAMEL.sub("_", text)
    if drop_stopwords:
        stop = _stop_set(text) if stop is None else stop
    else:
        stop = frozenset()
    out = []
    for chunk in _WORD_RE.findall(text):
        # Split a mixed script run (``mbox系统``) before folding.
        groups = []
        for ch in chunk:
            kind = _is_cjk(ch)
            if groups and groups[-1][0] == kind:
                groups[-1][1].append(ch)
            else:
                groups.append((kind, [ch]))
        for is_cjk_run, chars in groups:
            piece = "".join(chars)
            if is_cjk_run:
                if len(piece) == 1:
                    out.append(piece)
                else:
                    out.extend(piece[i:i + 2] for i in range(len(piece) - 1))
                continue
            word = _fold_word(piece)
            if not word or word in stop:
                continue
            for stem in _stems(word):
                if stem in stop:
                    continue
                if stem not in out:
                    out.append(stem)
    return _expand_intent(out) if expand_intent else out
#: Identifier word boundaries: ``getWeather`` is two words, ``JSONParser`` is
#: ``JSON`` + ``Parser``.  Tool and argument names come from many ecosystems
#: (BFCL alone mixes camelCase, snake_case and dotted names), and a request is
#: written in words: without this split, ``getWeather`` can never match the
#: request's "get the weather".
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def name_tokens(name):
    """The words of one identifier: separators and camelCase both split.

    ``getWeather`` -> ``["get", "weather"]``; ``JSONParser`` ->
    ``["json", "parser"]``; ``año_vehiculo`` -> ``["a", "o", "vehiculo"]``
    (non-ASCII letters are separators, the same rule as before).
    """
    text = _CAMEL.sub("_", str(name or ""))
    return [t for t in _SEP.split(text.lower()) if t]


def _fold(token):
    """A light plural fold, or the token itself when no rule applies.

    Requests inflect nouns ("search the cities") while schemas often name
    them in the singular.  Only forms with a reliable rule are folded, and a
    word ending in ``ss``/``us``/``is`` is left alone (``class``, ``status``,
    ``analysis`` are not plurals).
    """
    tok = str(token or "")
    if len(tok) < 4 or tok.endswith(("ss", "us", "is")):
        return tok
    if tok.endswith("ies"):
        return tok[:-3] + "y"
    if tok.endswith("es") and tok[-3] in "sxzh":
        return tok[:-2]
    if tok.endswith("s"):
        return tok[:-1]
    return tok


def match_tokens(text):
    """Tokens for evidence matching: the words plus their plural folds.

    Both spellings are kept, so a fold can only add a way for two texts to
    match - it never removes the exact one.  Used for the shortlist's evidence
    fields and for the request, never for the canonical name phrase (which has
    to stay exact to earn the phrase bonus).
    """
    out = []
    for token in name_tokens(text):
        if token not in out:
            out.append(token)
        folded = _fold(token)
        if folded != token and folded not in out:
            out.append(folded)
    return out


def compile_schema(spec, description_chars=0):
    """One compact line for a tool spec or an OpenAI ``{"function": ...}``.

    ``spec`` may be a registry spec (``fields``/``description``) or a function
    document (``parameters``).  ``description_chars`` keeps that many
    characters of the description (0 drops it: the name and arguments are the
    callable part).
    """
    fn = (spec or {}).get("function") or spec or {}
    name = str(fn.get("name") or "tool")
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    required = [str(x) for x in (params.get("required") or [])]
    parts = []
    for arg, meta in props.items():
        meta = meta or {}
        typ = meta.get("type") or "any"
        if typ == "array":
            item = (meta.get("items") or {}).get("type")
            typ = "array<%s>" % item if item else "array"
        mark = "*" if arg in required else ""
        enum = meta.get("enum")
        if enum:
            typ += "{%s}" % "|".join(str(x) for x in enum[:6])
        parts.append("%s:%s%s" % (arg, typ, mark))
    if not parts:
        # registry-spec shape: field name -> "type@anchor"
        for arg, decl in (fn.get("fields") or {}).items():
            if str(arg).startswith("_"):
                continue
            typ = str(decl).split("@", 1)[0]
            parts.append("%s:%s" % (arg, typ))
    desc = str(fn.get("description") or "") if description_chars else ""
    if desc:
        desc = desc[:description_chars].strip()
    line = "%s [%s]" % (name, " ".join(parts))
    return line + (" " + desc if desc else "")


def describe_registry(specs, limit=0):
    """The registry as compact lines, bounded to ``limit`` tools (0 = all)."""
    items = list(specs or [])
    if limit:
        items = items[:limit]
    return "\n".join(compile_schema(s) for s in items)


def _plural_forms(word):
    if not word:
        return []
    if word.endswith("s"):
        return [word[:-1]]
    return [word + "s"]


def alias_candidates(name):
    """Pronounceable presentation forms of one tool name.

    Deterministic and ordered: the canonical name first, then separator
    variants, then the last token singularised/pluralised, then a verb-first
    order when the name ends in a known CRUD verb.  Duplicates are removed.
    """
    tokens = name_tokens(name)
    if not tokens:
        return []
    forms = [str(name).strip().lower(), "_".join(tokens), "-".join(tokens),
             " ".join(tokens), "".join(tokens)]
    last = tokens[-1]
    for alt in _plural_forms(last):
        forms.append("_".join(tokens[:-1] + [alt]))
        forms.append(" ".join(tokens[:-1] + [alt]))
    if last in _VERBS and len(tokens) > 1:
        forms.append("_".join([last] + tokens[:-1]))
        forms.append(" ".join([last] + tokens[:-1]))
    out = []
    for form in forms:
        if form and form not in out:
            out.append(form)
    return out


def alias_map(specs):
    """``alias -> canonical name`` for a registry, collisions dropped.

    ``specs`` is any iterable of specs or function documents.  A form shared
    by two tools is ambiguous and is removed entirely, so resolution never
    has to break a tie.
    """
    owners = {}
    for spec in specs or []:
        fn = (spec or {}).get("function") or spec or {}
        name = str(fn.get("name") or "")
        if not name:
            continue
        for alias in alias_candidates(name):
            owners.setdefault(alias, set()).add(name)
    return {alias: next(iter(names)) for alias, names in owners.items()
            if len(names) == 1}


def resolve(name, aliases):
    """The canonical tool a spoken name means, or the name itself."""
    low = str(name or "").strip().lower()
    return (aliases or {}).get(low, name)


#: The evidence fields one tool contributes to the shortlist.  ``name`` is the
#: tool's own name and aliases, ``desc`` its prose, ``params``/``pdesc`` the
#: argument names and their descriptions, ``enum`` closed value sets and
#: ``examples`` any example values the spec publishes.  The canonical name
#: tuple is kept apart: it is not an overlap field but the phrase the request
#: has to contain for the phrase bonus.
_EVIDENCE_FIELDS = ("name", "desc", "params", "pdesc", "enum", "examples")

#: How much one shared token in a field is worth.  A name token is the
#: strongest evidence; a description word is context, and an argument name or
#: example value is between the two because it says what the tool operates on.
_FIELD_WEIGHTS = {"name": 1.0, "desc": 0.35, "params": 0.8, "pdesc": 0.5,
                  "enum": 0.4, "examples": 0.5}

#: A request that says most of a tool's name is about that tool even when the
#: schema overlap is thin; a request that repeats the whole name as a phrase
#: is stronger still.
_NAME_COVERAGE = 0.6
_PHRASE_BONUS = 0.8
#: IDF is computed over the offered catalogue (the domain context of this
#: turn) and softened: with a handful of tools the raw log is noisy, and a
#: token every tool has must still count for something.
_IDF_EXPONENT = 0.5


def _spec_function(spec):
    return (spec or {}).get("function") or spec or {}


def _knowledge_tool_name(name):
    """Whether the tool's own name marks it as generic knowledge/search."""
    return bool(_KNOWLEDGE_TOOL_WORDS.intersection(
        _canonical_tokens(name, False)))


def _evidence_fields(spec):
    """One tool's evidence as token sets per field plus its name phrase."""
    fn = _spec_function(spec)
    name = str(fn.get("name") or "")
    name_words = set(_canonical_tokens(name, False))
    for alias in alias_candidates(name):
        name_words |= set(_canonical_tokens(alias, False))
    params = fn.get("parameters") or {}
    props = params.get("properties") or {}
    param_words, param_desc, enum, examples = set(), set(), set(), set()
    for pname, meta in props.items():
        param_words |= set(_canonical_tokens(pname, False))
        if isinstance(meta, dict):
            param_desc |= set(_prose_tokens(meta.get("description")))
            for value in meta.get("enum") or []:
                enum |= set(_canonical_tokens(value, False))
            for value in meta.get("examples") or []:
                examples |= set(_prose_tokens(value))
    for source in (fn.get("examples") or [], params.get("examples") or []):
        for value in source:
            examples |= set(_prose_tokens(value))
    # registry-spec shape: fields name -> "type@anchor", field_meta the
    # original JSON Schema descriptions and enums
    for pname in (fn.get("fields") or {}):
        if not str(pname).startswith("_"):
            param_words |= set(_canonical_tokens(pname, False))
    for meta in (fn.get("field_meta") or {}).values():
        if isinstance(meta, dict):
            param_desc |= set(_prose_tokens(meta.get("description")))
            for value in meta.get("enum") or []:
                enum |= set(_canonical_tokens(value, False))
    fields = {
        "name": name_words,
        "desc": set(_prose_tokens(fn.get("description"))),
        "params": param_words,
        "pdesc": param_desc,
        "enum": enum,
        "examples": examples,
    }
    phrase = tuple(_canonical_tokens(name, False))
    return fields, phrase


def _contains_phrase(tokens, phrase):
    """Whether ``phrase`` appears contiguously in ``tokens``."""
    phrase = tuple(phrase or ())
    if not phrase:
        return False
    n = len(phrase)
    return any(tuple(tokens[i:i + n]) == phrase
               for i in range(len(tokens) - n + 1))


def _field_weights(field_sets):
    """IDF- and specificity-weighted token values per field.

    ``field_sets`` is one mapping per tool.  A token every offered tool has
    carries no distinguishing power, so its IDF is low; a field whose
    average tool carries few tokens is more specific per match, so its
    values are scaled up.  Derived only from the offered catalogue.
    """
    n = max(1, len(field_sets))
    weights = {}
    for field in _EVIDENCE_FIELDS:
        docs = [set(f.get(field) or ()) for f in field_sets]
        df = {}
        for doc in docs:
            for token in doc:
                df[token] = df.get(token, 0) + 1
        avg = sum(len(doc) for doc in docs) / n
        scale = (1.0 / math.sqrt(avg)) if avg else 1.0
        weights[field] = {
            token: (math.log(1.0 + (n - count + 0.5) / (count + 0.5))
                    ** _IDF_EXPONENT) * scale
            for token, count in df.items()}
    return weights


_SHORTLIST_LIB = None
_SHORTLIST_TRIED = False


def _shortlist_lib():
    """``librebar_organ.so`` for the shortlist kernel, or None.

    The scoring loop is the hot part of ranking a large live tool catalogue,
    so it lives in Rust (``organ-rs/src/shortlist.rs``); this only marshals.
    Absent library or ``REBAR_FASTPATH=0`` -> the Python rule below, which the
    Rust rule is parity-tested against.
    """
    global _SHORTLIST_LIB, _SHORTLIST_TRIED
    if _SHORTLIST_TRIED:
        return _SHORTLIST_LIB
    _SHORTLIST_TRIED = True
    if os.environ.get("REBAR_FASTPATH", "1").strip() == "0":
        return None
    import ctypes
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.path.join(root, "organ-rs", "target", "release",
                          "librebar_organ.so")]
    bin_env = os.environ.get("REBAR_ORGAN_RS_BIN", "").strip()
    if bin_env:
        cands.insert(0, os.path.join(os.path.dirname(os.path.abspath(bin_env)),
                                    "librebar_organ.so"))
    u32 = ctypes.POINTER(ctypes.c_uint32)
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            fn = lib.rb_shortlist_score
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.c_size_t,
                u32, ctypes.c_size_t,
                u32, ctypes.c_size_t,
                u32, ctypes.c_size_t,
                u32, ctypes.c_size_t,
                u32, ctypes.c_size_t,
                u32, ctypes.c_size_t,
                u32, ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                u32,
            ]
            _SHORTLIST_LIB = lib
            return lib
        except Exception:
            _fell_back()
            continue
    return None


def _shortlist_arrays(items, text, query_stopwords=False,
                      with_phrase_query=False):
    """Token-id arrays shared by the Rust kernel and the Python fallback.

    Schema evidence keeps its stopwords so a query retry can still use them
    when the filtered query finds no evidence at all; the query itself is
    filtered by default.
    """
    vocab = {}

    def ids(seq):
        out = []
        for token in seq:
            tid = vocab.get(token)
            if tid is None:
                tid = len(vocab)
                vocab[token] = tid
            out.append(tid)
        return out

    evidence_list, phrases, covers = [], [], []
    # A closed enum value is evidence about a tool only when the value is
    # not already named by a sibling tool's prose/parameters: "mbox" as an
    # on-call session type must not outvote a workspace tool whose
    # description says "in the mbox system".
    prose = []
    for name, spec in items:
        evidence, phrase = _evidence_fields(spec)
        evidence_list.append(evidence)
        prose.append(set().union(*(evidence[f] for f in _EVIDENCE_FIELDS
                                   if f != "enum")))
        phrases.append(ids(list(phrase)))
        name_toks = _canonical_tokens(name, False)
        cover = [w for w in name_toks if len(w) >= 3]
        if not cover:
            cover = name_toks
        # Coverage saturates after five name words: a longer descriptive
        # name is not weaker evidence than a short one when the request
        # says the same distinctive words.
        covers.append(ids(cover[:5]))
    fields = []
    for i, evidence in enumerate(evidence_list):
        elsewhere = set()
        for j, words in enumerate(prose):
            if j != i:
                elsewhere |= words
        enum = evidence["enum"] - elsewhere
        fields.append([ids(sorted(enum if f == "enum" else evidence[f]))
                       for f in _EVIDENCE_FIELDS])
    query_toks = _canonical_tokens(text, not query_stopwords,
                                   expand_intent=True)
    q_ids = ids(query_toks)
    if with_phrase_query:
        if query_stopwords:
            phrase_q_ids = list(q_ids)
        else:
            phrase_q_ids = ids(_canonical_tokens(text, False,
                                                  expand_intent=True))
        return fields, covers, phrases, q_ids, phrase_q_ids
    return fields, covers, phrases, q_ids


def _rust_shortlist_scores(fields, covers, phrases, q_ids,
                           phrase_q_ids=None):
    """Scores from the Rust kernel, or None when the library is absent.

    ``phrase_q_ids``, when given, carries the unfiltered query tokens for the
    exact-name phrase test.  Field overlap still uses ``q_ids``; the phrase
    bonus is added here after the kernel so the two streams stay separate.
    """
    lib = _shortlist_lib()
    if lib is None or not fields:
        return None
    import ctypes
    n = len(fields)

    def flat(groups):
        values, offs = [], [0]
        for group in groups:
            values.extend(group)
            offs.append(len(values))
        return values, offs

    def arr(values):
        a = (ctypes.c_uint32 * max(1, len(values)))()
        for i, value in enumerate(values):
            a[i] = value
        return a

    field_tokens, field_off = flat([f for tool in fields for f in tool])
    cover_tokens, cover_off = flat(covers)
    kernel_phrases = ([[] for _ in fields]
                      if phrase_q_ids is not None else phrases)
    phrase_tokens, phrase_off = flat(kernel_phrases)
    out = (ctypes.c_float * n)()
    hits = (ctypes.c_uint32 * n)()
    try:
        rc = lib.rb_shortlist_score(
            n, arr(q_ids), len(q_ids),
            arr(field_tokens), len(field_tokens),
            arr(field_off), len(field_off),
            arr(cover_tokens), len(cover_tokens),
            arr(cover_off), len(cover_off),
            arr(phrase_tokens), len(phrase_tokens),
            arr(phrase_off), len(phrase_off),
            out, hits)
    except Exception:
        _fell_back()
        return None
    if rc != 0:
        return None
    scores = [out[i] for i in range(n)]
    if phrase_q_ids is not None:
        for i, phrase in enumerate(phrases):
            if _contains_phrase(phrase_q_ids, phrase):
                scores[i] += _PHRASE_BONUS
    return scores


def _python_shortlist_scores(fields, covers, phrases, q_ids,
                             phrase_q_ids=None):
    """The parity fallback: the same weights and sums as the Rust kernel."""
    field_sets = [{f: set(vals) for f, vals in zip(_EVIDENCE_FIELDS, tool)}
                  for tool in fields]
    weights = _field_weights(field_sets)
    asked = set(q_ids)
    phrase_asked = q_ids if phrase_q_ids is None else phrase_q_ids
    scores = []
    for tool, cover, phrase in zip(fields, covers, phrases):
        score = 0.0
        for field, values in zip(_EVIDENCE_FIELDS, tool):
            weight = _FIELD_WEIGHTS[field]
            for token in values:
                if token in asked:
                    score += weight * weights[field].get(token, 0.0)
        if cover:
            score += _NAME_COVERAGE * (
                sum(1 for t in cover if t in asked) / len(cover))
        if _contains_phrase(phrase_asked, phrase):
            score += _PHRASE_BONUS
        scores.append(score)
    return scores


def bounded_shortlist(text, specs, k=8, expand_to=20, floor=0.5,
                      knowledge_prior=True):
    """A deterministic, registry-bounded candidate set for one request.

    Ranks tools by field-weighted evidence: the request's overlap with the
    tool's name/aliases, description, argument names and descriptions, enum
    values and examples, each token weighted by how distinctive it is in the
    offered catalogue (the domain context of this turn).  A request that
    says most of a tool's name, or repeats it as a phrase, gets an extra
    bonus.  Keeps the top ``k``, and expands once to ``expand_to`` when the
    best candidate is below ``floor`` - the adaptive-depth rule: a weak top
    match means the first depth was too shallow, not that nothing fits.

    Returns ``{"candidates", "depth", "decision", "reason", "scores"}`` where
    ``decision`` is ``ok``, ``ambiguous`` (tied top) or ``no_tool_fits``
    (no shared evidence).  It never returns the whole registry: the bound is
    the point.
    """
    items = []
    for spec in specs or []:
        fn = _spec_function(spec)
        name = str(fn.get("name") or "")
        if name:
            items.append((name, spec))
    if not items:
        return {"candidates": [], "depth": 0, "decision": "no_tool_fits",
                "reason": "empty_registry", "scores": {}, "score_list": [],
                "weak": False}
    fields, covers, phrases, q_ids, phrase_q_ids = _shortlist_arrays(
        items, text, with_phrase_query=True)
    raw = _rust_shortlist_scores(fields, covers, phrases, q_ids,
                                 phrase_q_ids=phrase_q_ids)
    if raw is None:
        raw = _python_shortlist_scores(fields, covers, phrases, q_ids,
                                       phrase_q_ids=phrase_q_ids)
    weak = False
    if knowledge_prior and (not raw or max(raw) <= 0.0) \
            and _QUESTION_RE.search(str(text or "")):
        # A wh-question with no evidence in the catalogue is asking for
        # knowledge; give generic information/search tools their own intent
        # words before falling back to grammar-only matches.  Domain tools
        # keep their original scores instead of matching the injected words.
        base_raw = raw
        fields, covers, phrases, q_ids, prior_phrase_q_ids = _shortlist_arrays(
            items, str(text) + _KNOWLEDGE_PRIOR, with_phrase_query=True)
        prior_raw = _rust_shortlist_scores(
            fields, covers, phrases, q_ids,
            phrase_q_ids=prior_phrase_q_ids)
        if prior_raw is None:
            prior_raw = _python_shortlist_scores(
                fields, covers, phrases, q_ids,
                phrase_q_ids=prior_phrase_q_ids)
        raw = [prior if _knowledge_tool_name(name) else base
               for (name, _spec), prior, base in zip(items, prior_raw, base_raw)]
    if not raw or max(raw) <= 0.0:
        # The filtered query shares nothing with the catalogue (a short
        # factual request, for example).  Retry with the unfiltered query
        # rather than returning no candidate when a function word or a name
        # still carries the only evidence there is.  The result is marked
        # weak so a neural ranker is not outvoted by grammar words.
        weak = True
        fields, covers, phrases, q_ids, phrase_q_ids = _shortlist_arrays(
            items, text, query_stopwords=True, with_phrase_query=True)
        raw = _rust_shortlist_scores(fields, covers, phrases, q_ids,
                                     phrase_q_ids=phrase_q_ids)
        if raw is None:
            raw = _python_shortlist_scores(fields, covers, phrases, q_ids,
                                           phrase_q_ids=phrase_q_ids)
    score_list = [float(value) for value in raw]
    scores = {name: float(value)
              for (name, _spec), value in zip(items, score_list)}
    ranked = sorted(((score_list[i], items[i][0])
                     for i in range(len(items)) if score_list[i] > 0),
                    key=lambda r: (-r[0], r[1]))
    if not ranked:
        return {"candidates": [], "depth": 0, "decision": "no_tool_fits",
                "reason": "no_shared_evidence", "scores": scores,
                "score_list": score_list, "weak": weak}
    top = ranked[0][0]
    depth = k
    if top < floor and expand_to > k:
        depth = min(expand_to, len(ranked))
    chosen = [name for _score, name in ranked[:depth]]
    tied = [name for score, name in ranked if score == top]
    decision = "ambiguous" if len(tied) > 1 else "ok"
    return {"candidates": chosen, "depth": len(chosen), "decision": decision,
            "reason": ("tied_top_%d" % len(tied)) if decision == "ambiguous"
            else "ranked", "scores": scores, "score_list": score_list,
            "weak": weak}
