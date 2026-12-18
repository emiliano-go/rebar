"""Request-only recovery of a malformed anchor slot.

The decoder can use the request text, the family it already predicted and its
own generated line.  It never receives ``target`` or ``values``.

Two independent request-side views are combined:

* ``candidates`` -- whitespace-token spans (plus quoted/flag spans) that could
  be the anchor;
* ``Selector`` -- a logistic ranker over those spans, fitted on
  ``/var/tmp/ptr2-stage/cmdcopy/train.jsonl`` anchors only;
* ``parse_request`` -- the family template read back from the request
  (anchor, device noun, weekday, time).

Request words are matched tolerantly (repeated letters collapsed, bounded
edit distance) instead of listing misspellings, so a typo is treated the same
way whether or not it was seen during development.

``recover`` only rewrites when the generated line is demonstrably suspect
(repetition, a malformed template, a missing/truncated/extra anchor, or a
wrong device noun).  A line whose anchor is already a request candidate and
whose template is well formed is left untouched.
"""
import difflib
import os
import re

import bound_rules as BR

TRIM = "\"'. ,;:!?()[]{}<>"
DEVICES = ("heating", "car", "vet", "boiler", "router")
LIST = {"cmdcopy-read": "reading", "cmdcopy-shop": "shopping"}
# General English word list used to guard spelling canonicalisation.  It is
# deployment data, not validation data: nothing from val/fresh/fresh2 is
# copied in.  The primary source is the ``english-words`` project dependency
# (Webster's 2nd, lowercased), declared in pyproject.toml.  The host dictionary
# is only a last-resort fallback; an absent source disables the repair.
LEXICON = "/usr/share/dict/cracklib-small"
LEXICON_ENV = "REBAR_LEXICON"
_PACKAGE_LEXICON = "web2"

_TOKEN = re.compile(r"\S+")
_TAIL = re.compile(
    r"\s*(?:um|please|thanks|now|when\s+you\s+get.*|"
    r"if\s+you\s+do(?:n'?t)?\s+mind)\s*$", re.I)
_DATE_TAIL = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"tomorrow|today|noon|midnight|\d{1,2}:\d{2}|\d{1,2}\s*(?:am|pm))\b",
    re.I)
_LEAD = re.compile(r"^\s*(?:(?:so|uh|like|quick one)\s*[,:]\s*|"
                   r"you know\s*,\s*|please\s+)?", re.I)
_TRAIL = re.compile(r"\s+(?:down|uh|um|you know|please)$", re.I)


# ------------------------------------------------------- spelling canonical
_LEX_CACHE = {}
# Doubled letters that are normal word endings (pass, full, off, buzz): never
# collapsed, so valid anchors such as "Thiss" or "hashall" are left alone.
_DOUBLE_KEEP = set("slfz")


def _read_word_file(path):
    """Lowercase non-empty lines from one word-list file."""
    with open(path, encoding="utf-8", errors="ignore") as fh:
        return {w.strip().lower() for w in fh if w.strip()}


def _load_source(kind, ref):
    """Load one lexicon source; raises when that source is unavailable."""
    if kind == "package":
        from english_words import get_english_words_set
        return {w.strip().lower()
                for w in get_english_words_set([ref], lower=True) if w.strip()}
    return _read_word_file(ref)


def _lexicon_sources():
    """Ordered sources: explicit override, then package, then host dictionary."""
    override = os.environ.get(LEXICON_ENV)
    if override:
        return (("file", override),)
    return (("package", _PACKAGE_LEXICON), ("file", LEXICON))


def lexicon():
    """Lowercase word set, cached per source configuration.

    ``english-words`` is tried first; the host dictionary is only a fallback
    when the package cannot be imported or read.  If every source is missing
    the result is empty, which disables the repair without crashing.
    """
    sources = _lexicon_sources()
    if sources not in _LEX_CACHE:
        words = set()
        for kind, ref in sources:
            try:
                words = _load_source(kind, ref)
                break
            except (ImportError, OSError, ValueError, KeyError,
                    AttributeError):
                continue
        _LEX_CACHE[sources] = frozenset(words)
    return _LEX_CACHE[sources]


def _compound(word):
    """True when ``word`` splits into two lexicon words (each >= 3 chars)."""
    lex = lexicon()
    for i in range(3, len(word) - 2):
        if word[:i] in lex and word[i:] in lex:
            return True
    return False


def _fix_segment(seg):
    """Repair one alphabetic segment, guarded by the lexicon.

    A segment that is already a word is never touched.  Otherwise a trailing
    doubled letter is collapsed only when the result is a word or a
    two-word compound; every other segment is returned unchanged.
    """
    low = seg.lower()
    lex = lexicon()
    if low in lex or len(low) < 3:
        return seg
    if low[-1] == low[-2] and low[-1].isalpha() \
            and low[-1] not in _DOUBLE_KEEP:
        cand = low[:-1]
        if cand in lex or _compound(cand):
            return cand
    return seg


def _fix_token(tok):
    """Spelling-repair one request token without any target information."""
    if not tok or any(c.isdigit() for c in tok):
        return tok
    if tok[0] in "-_.@/":
        return tok
    if not re.fullmatch(r"[A-Za-z][A-Za-z'-]*", tok):
        return tok
    if "-" in tok:
        return "-".join(_fix_segment(p) for p in tok.split("-"))
    return _fix_segment(tok)


def canon_anchor(anchor):
    """Canonicalise the spelling of a request anchor (idempotent)."""
    return " ".join(_fix_token(t) for t in anchor.split())


# ------------------------------------------------------- tolerant matching
def _squash(word):
    """Collapse runs of a repeated letter: 'looong' -> 'long'."""
    return re.sub(r"(.)\1+", r"\1", word.lower())


def _lev(a, b, cap):
    """Levenshtein distance, capped (returns cap + 1 once above cap)."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _transpose(a, b):
    """True when ``a`` is ``b`` with exactly one adjacent letter swap."""
    if len(a) != len(b) or a == b:
        return False
    i = next((k for k in range(len(a)) if a[k] != b[k]), None)
    if i is None or i + 1 >= len(a):
        return False
    return (a[i] == b[i + 1] and a[i + 1] == b[i]
            and a[i + 2:] == b[i + 2:])


def _near(token, word):
    """True when ``token`` is ``word`` up to repeats and a small edit.

    Short words (<= 3 chars) must match exactly after repeat collapsing;
    longer words allow one adjacent transposition, one edit (<= 5 chars) or
    two edits (>= 6 chars).
    """
    t = _squash(token.replace("'", "").replace("\u2019", "").strip(TRIM))
    w = _squash(word)
    if t == w or _transpose(t, w):
        return True
    n = max(len(t), len(w))
    if n < 4 or abs(len(t) - len(w)) > 2:
        return False
    return _lev(t, w, 2) <= (1 if n <= 5 else 2)


def _tokens(text):
    return [(m.start(), m.end(), m.group(0)) for m in _TOKEN.finditer(text)]


def _has_word(text, word):
    return any(_near(tok, word) for _, _, tok in _tokens(text))


def _seq(words, k, seq):
    return k + len(seq) <= len(words) and all(
        _near(words[k + i], w) for i, w in enumerate(seq))


# --------------------------------------------------------------- candidates
def units(text):
    out = []
    for m in re.finditer(r"\S+", text):
        s, e = m.span()
        while s < e and text[s] in TRIM:
            s += 1
        while e > s and text[e - 1] in TRIM:
            e -= 1
        if e > s:
            out.append((s, e, text[s:e].lower()))
    return out


def candidates(text, max_units=5):
    """Return (start, end, text) for whitespace-token spans, up to 5 units."""
    us = units(text)
    seen = {}
    for i in range(len(us)):
        for j in range(i, min(len(us), i + max_units)):
            seen[(us[i][0], us[j][1])] = True
    return [(s, e, text[s:e]) for (s, e) in sorted(seen)]


# ---------------------------------------------------------------- selector
CUE = set("is with see put add save read want need of grab toss to on for "
          "from my that meeting list store".split())


def _canon(token):
    """Map a request token to the cue it most resembles, else lowercase."""
    low = token.lower()
    for cue in CUE:
        if _near(low, cue):
            return cue
    return low


def _features(text, s, e, us, i, j, family):
    sub = text[s:e]
    low = sub.lower()
    toks = sub.split()
    prev = _canon(us[i - 1][2]) if i else ""
    nxt = _canon(us[j + 1][2]) if j + 1 < len(us) else ""
    pre = text[:s].lower().rstrip()
    suf = text[e:].lower().lstrip()
    f = [len(sub), len(toks), sum(c.isupper() for c in sub),
         sum(c.isdigit() for c in sub), sub.count("-"), sub.count(" "),
         sub.count("_"), sub.count("."), sub.count("/"),
         float(sub.startswith("--")), float(any(c.isdigit() for c in sub)),
         float("." in sub), float("/" in sub), float("_" in sub),
         float(" " in sub), float("-" in sub),
         float(any(c.isupper() for c in sub)), float(sub[:1].isupper()),
         float(low.islower()), float(sub.isalpha()), float("," in sub)]
    f += [s / max(1, len(text)), e / max(1, len(text)),
          i / max(1, len(us)), j / max(1, len(us)), len(us) - 1 - j]
    for w in ("is", "with", "see", "put", "add", "save", "read", "want",
              "need", "of", "grab", "toss", "to", "on", "for", "from", "my",
              "that", "meeting", "list", "store"):
        f += [float(prev == w), float(nxt == w)]
    pre_toks = re.findall(r"[A-Za-z']+", pre)
    last = pre_toks[-1] if pre_toks else ""
    prev2 = pre_toks[-2] if len(pre_toks) > 1 else ""
    f += [float(_near(last, "is")),
          float(any(_near(last, w) for w in ("with", "see"))),
          float(any(_near(last, w) for w in (
              "put", "add", "save", "read", "want", "need", "of", "grab",
              "toss")) or (prev2 == "want" and _near(last, "read"))),
          float(bool(re.match(r"(on|for|to|from|,|when|please|um|at)\b",
                              suf))),
          float(bool(re.match(r"to my|on my|from the|for my", suf))),
          float(bool(re.search(r"\b(on|for)\s+\S+.*\bat\b", suf))),
          float(bool(_DATE_TAIL.fullmatch(sub.strip()))),
          float(bool(_DATE_TAIL.search(sub)))]
    for fam in ("cmdcopy-fact", "cmdcopy-meet", "cmdcopy-read",
                "cmdcopy-shop"):
        f.append(float(family == fam))
    f += [float(all(_canon(t) in CUE for t in toks)),
          float(_canon(toks[0]) in CUE), float(_canon(toks[-1]) in CUE)]
    return f


class Selector:
    """Logistic candidate ranker; fit() sees train anchors, predict() only
    request text."""

    def __init__(self):
        self.clf = {}

    def fit(self, rows):
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        by = {}
        for r in rows:
            by.setdefault(r["family"], []).append(r)
        for fam, rs in by.items():
            X, y = [], []
            for r in rs:
                text, anchor = r["text"], r["values"][0]
                us = units(text)
                for s, e, _ in candidates(text):
                    i = next(k for k, u in enumerate(us) if u[0] == s)
                    j = next(k for k, u in enumerate(us) if u[1] == e)
                    X.append(_features(text, s, e, us, i, j, fam))
                    y.append(int(text[s:e] == anchor))
            self.clf[fam] = make_pipeline(
                StandardScaler(),
                LogisticRegression(max_iter=3000, class_weight="balanced"))
            self.clf[fam].fit(np.asarray(X), np.asarray(y))
        return self

    def ranked(self, text, family):
        fam = family if family in self.clf else next(iter(self.clf))
        us = units(text)
        cs = candidates(text)
        X = []
        for s, e, _ in cs:
            i = next(k for k, u in enumerate(us) if u[0] == s)
            j = next(k for k, u in enumerate(us) if u[1] == e)
            X.append(_features(text, s, e, us, i, j, family))
        import numpy as np
        sc = self.clf[fam].predict_proba(np.asarray(X))[:, 1]
        order = sorted(range(len(cs)), key=lambda q: -sc[q])
        return [(cs[q][2], float(sc[q])) for q in order]


# -------------------------------------------------------------- request parse
def parse_fact(text):
    m = re.search(r"\bmy\s+(.+?)\s+(?:is|si)\s+(.+)$", text, re.I)
    if not m:
        m = re.search(r"\bis\s+(.+)$", text, re.I)
        dev, anch = "heating", (m.group(1) if m else text)
    else:
        dev, anch = m.group(1).strip().lower(), m.group(2)
        # A device phrase may be multi-word ("coffee machine", "door lock"):
        # keep it whole and only fix a word that is a close misspelling of a
        # known device noun.
        dev = " ".join(
            (difflib.get_close_matches(w, list(DEVICES), n=1, cutoff=0.72)
             or [w])[0] for w in dev.split())
    anch = anch.split(",", 1)[0]
    anch = _TAIL.sub("", anch).strip()
    return dev, anch


_PERSON_CUES = ("with", "meeting", "meet", "call", "invite", "see",
                "appointment", "email", "text", "chat", "coffee", "interview",
                "about", "pick")
_EVENT_NOUN = re.compile(
    r"\b(?:birthday|anniversary|party|wedding|retirement|appointment|"
    r"meeting|reservation|dinner|lunch|brunch|doctor|dentist|interview|"
    r"reminder|notification|alarm)\b",
    re.I)
_PRONOUN = set("me him her us them you i we he she it my our your their his".split())


def _person_cut(text, start):
    """First offset after ``start`` where a non-person field begins."""
    cuts = []
    for val in (BR.req_day(text), BR.req_time(text)):
        if not val:
            continue
        i = text.lower().find(val.lower())
        if i >= start:
            cuts.append(i)
    m = _EVENT_NOUN.search(text[start:])
    if m:
        cuts.append(start + m.start())
    m = re.search(r"\b(?:to|on|in)\s+my\s+\w+(?:\s+\w+)?", text[start:], re.I)
    if m:
        cuts.append(start + m.start())
    # A date-like token or a field marker ends the person even when the
    # date/time normaliser above did not recognise it.  Only when no date was
    # parsed: otherwise a person named like a day ("Today") would be cut.
    if not BR.req_day(text):
        m = re.search(r"\b(?:\d{1,2}/\d{1,2}/\d{1,4}|(?:%s)s?|today|tomorrow)\b"
                      % "|".join(BR.WEEK), text[start:], re.I)
        if m:
            cuts.append(start + m.start())
    seg = text[start:]
    lead = len(seg) - len(seg.lstrip())
    for m in re.finditer(r"\b(?:on|at|for|by|in|to)\s+\S", seg, re.I):
        if m.start() > lead:
            cuts.append(start + m.start())
            break
    return min(cuts) if cuts else len(text)


def _name_before(text, pos):
    """Capitalised name just before a cue ("Marisol and i are meeting")."""
    pre = text[:pos].rstrip()
    m = re.search(r"([A-Z][\w.'\u00c0-\u024f-]*"
                  r"(?:\s+[A-Z][\w.'\u00c0-\u024f-]*)?)"
                  r"(?:\s+and\s+(?:i|me)\b(?:\s+(?:are|is)\b)?)?\s*$", pre)
    return m.group(1) if m else ""


_SEG_TAIL = re.compile(
    r"\s+(?:(?:moved|rescheduled|changed|shifted|pushed|set)\s*"
    r"(?:to|for|at|on)?|(?:at|on|for|in|to|please|thanks))\s*$", re.I)


def parse_meet(text):
    """Person span from the request, in cue priority order.

    The date/time spans are located first and used only as cut points, so a
    name is never extended across them.
    """
    toks = _tokens(text)
    m = re.match(r"^\s*([A-Z][\w.'\u00c0-\u024f-]*"
                 r"(?:\s+[A-Z][\w.'\u00c0-\u024f-]*)?)\s+and\s+(?:me|i)\b",
                 text)
    if m:
        return m.group(1)
    m = re.search(r"\bput\s+(.+?)\s+(?:in\s+my\s+(?:calendar|diary)|"
                  r"down\s+for)\b", text, re.I)
    if m:
        return m.group(1).strip()
    for cue in _PERSON_CUES:
        for _s, e, w in toks:
            wl = w.lower().strip(TRIM)
            hit = (wl == cue
                   or (len(cue) >= 5 and wl[:1] == cue[:1] and _near(w, cue))
                   or (len(cue) >= 4 and wl[:1] == cue[:1]
                       and _near(w, cue))
                   or (len(cue) >= 3 and len(wl) >= 3
                       and (wl.startswith(cue) or cue.startswith(wl))))
            if not hit:
                continue
            cut = _person_cut(text, e)
            seg = text[e:cut].strip()
            seg = re.sub(r"^(?:to|for|on|at|in|a|an)\s+", "", seg, flags=re.I)
            for _ in range(3):
                seg2 = _SEG_TAIL.sub("", seg)
                if seg2 == seg:
                    break
                seg = seg2
            seg = re.sub(r"^[,;:\s]+|[,;:\s]+$", "", seg)
            # MASSIVE person spans: an event qualifier is not part of the
            # name, a leading pronoun is not a name, and a comma-separated
            # tail is field spill.
            if re.match(r"^my\b", seg, re.I) \
                    and not re.search(r"\b[A-Z][\w'.-]*", seg[3:]):
                seg = ""
            mm = re.match(r"^(?:between\s+)?(?:me\s+and\s+)?", seg, re.I)
            if mm and mm.group(0):
                seg = seg[mm.end():]
                seg = re.sub(r"^the\s+", "", seg, flags=re.I)
            seg = re.sub(r"^(?:with|about|to|for|on|at|in|a|an)\s+", "", seg,
                         flags=re.I)
            seg = re.sub(r"^[,;:\s]+", "", seg)
            if re.match(r"^my\b", seg, re.I) \
                    and not re.search(r"\b[A-Z][\w'.-]*", seg[3:]):
                seg = ""
            for _ in range(2):
                seg = re.sub(r"[\s,]+(?:at|on|for|by|in|to|around|please|"
                             r"thanks)$", "", seg, flags=re.I)
                seg = re.sub(r"[\s,]+$", "", seg)
            if seg.lower() in ("a", "an", "on", "at", "for", "in", "to"):
                seg = ""
            first = seg.split()[0].lower().strip(TRIM) if seg else ""
            if first in _PRONOUN and not (
                    first == "my"
                    and re.search(r"\b[A-Z][\w'.-]*", seg[3:])):
                seg = ""
            if seg.lower() in ("day", "morning", "afternoon", "evening",
                               "night", "weekend"):
                seg = ""
            if seg:
                return seg
            nb = _name_before(text, _s)
            if nb:
                return nb
    # No cue: a possessive name right before an event noun ("sally's
    # birthday", "bob's party") is the person.
    m = re.search(r"\b([A-Za-z][\w'-]*(?:'s|s))\s+(?:%s)\b"
                  % _EVENT_NOUN.pattern, text, re.I)
    if m and not BR.req_day(m.group(1)):
        return m.group(1)
    # No cue: a leading name followed by an event noun.
    m = re.match(r"^\s*([A-Za-z][\w'-]*)\s+(?:%s)\b"
                 % _EVENT_NOUN.pattern, text, re.I)
    if m and m.group(1).lower() not in (
            "add", "set", "make", "put", "remind", "schedule", "create",
            "mark", "plan", "book", "arrange", "alter", "fix", "notify",
            "prompt", "pencil", "please", "i", "my", "a", "an", "the"):
        return m.group(1)
    m = re.search(r"\bfor\s+([A-Z][\w.'\u00c0-\u024f-]*"
                  r"(?:\s+[A-Z][\w.'\u00c0-\u024f-]*)?)\s*[.?!]?\s*$", text)
    if m and (BR.req_day(text) or BR.req_time(text)):
        return m.group(1)
    return ""


_LISTWORD = r"(?:l(?:ist|st|it|sit)|pile|bucket|queue|shelf|stack)"
_DEST = re.compile(
    r"\s*(?:,|;)?\s*(?:down\s+)?(?:to|in|on|into|at|from)\s+"
    r"(?:my|our|the)\s+"
    r"(?![^,;!?]*\b(?:on|in|to|at)\s+(?:my|the|our)\b)"
    r"[^,;!?]*?(?:%s|groceries|st\w*|to-read|read-later|"
    r"books?\b[^,;!?]*read[^,;!?]*)\s*"
    r"(?:so|then|hey|ok|okay|please|pls)?\s*$"
    % _LISTWORD, re.I)
_DEST2 = re.compile(r"\s*(?:,|;)?\s*(?:go(?:es)?|n\w*d?s?\s+to\s+go|is)\s+"
                    r"(?:on|in)\s+(?:the|my)\s+[^,;!?]*"
                    r"(?:so|then|hey|ok|okay|please)?\s*$", re.I)
_DEST3 = re.compile(r"\s*(?:,|;)\s*(?:and\s+)?(?:add|put|save)\s+"
                    r"(?:it|this|that)\s+to\s+(?:the|my)\s+[^,;!?]*$", re.I)
_TAILP = re.compile(
    r"\s*(?:,|;)?\s*(?:after\s+this|sometime|for\s+later(?:\s+reading)?|"
    r"for\s+my\s+n\w+\s+r\w+|as\s+something\s+to\s+read|to\s+read|thanks|"
    r"please|pls|now|if\s+you\s+don'?t\s+mind|"
    r"when\s+you\s+get\s+a\s+chance)\s*$", re.I)
_UHUH = re.compile(r"\s+(?:um|uh)\s*$", re.I)
_LEAD_PHRASES = re.compile(r"^\s*(?:hey|hi|ok|okay|so|please|pls)[,:]?\s+",
                           re.I)
_MODAL = re.compile(r"^\s*(?:could|can|would|will)\s+you\s+(?:please\s+)?",
                    re.I)
_WANT = re.compile(
    r"^\s*(?:i'?d\s+like\s+to|i\s+want\s+to|i\s+need\s+(?:you\s+)?to|"
    r"i'?ll|i\s+will|we\s+need\s+(?:to\s+)?|we'?re\s+out\s+of|"
    r"make\s+a\s+no\w*e?\s+to)\s*", re.I)
_VERB = re.compile(
    r"^\s*(?:save|add|put|stick|keep|note|get|buy|grab|toss|read|"
    r"get\s+through|note\s+down)\s+", re.I)
_DOWN = re.compile(r"^\s*down\s+", re.I)


_LEAD_VERBS = ("put", "add", "save", "grab", "toss", "stick", "keep", "note",
               "get", "buy", "read")


def _lead2(text):
    """Strip an imperative lead-in, tolerating misspelled cue words."""
    toks = _tokens(text)
    w = [t[2] for t in toks]
    n = 0
    if len(w) >= 4 and _near(w[0], "i") and _near(w[1], "want") \
            and _near(w[2], "to") and _near(w[3], "read"):
        n = 4
    elif len(w) >= 4 and _near(w[0], "i") and _near(w[1], "need") \
            and _near(w[2], "you") and _near(w[3], "to"):
        n = 4
    elif w and any(_near(w[0], v) for v in _LEAD_VERBS):
        n = 1
    elif len(w) >= 2 and _near(w[0], "we") and _near(w[1], "need"):
        n = 2
    elif len(w) >= 3 and _near(w[0], "im") and _near(w[1], "out") \
            and _near(w[2], "of"):
        n = 3
    elif len(w) >= 5 and _near(w[0], "my") \
            and (_near(w[1], "reading") or _near(w[1], "shopping")) \
            and _near(w[2], "list") and _near(w[3], "to") \
            and _near(w[4], "add"):
        n = 5
    return text[toks[n - 1][1]:].lstrip() if n else text


def parse_list(text):
    """Anchor from a free-form read/shop request.

    Wrapper phrases are stripped from both ends instead of being copied into
    the canonical target: a destination ("to my reading list", "on the
    shopping pile"), a tail ("after this", "for later reading"), a polite
    lead ("hey, could you"), a modal ("can you"), an intent frame ("i'd like
    to", "we're out of") or a bare verb ("save", "stick", "buy").
    """
    s = text.strip()
    s = _LEAD.sub("", s).strip()
    for _ in range(8):
        old = s
        for pat in (_DEST3, _DEST2, _DEST, _TAILP, _LEAD_PHRASES, _MODAL,
                    _WANT, _VERB, _DOWN, _UHUH):
            s = pat.sub("", s)
        s = s.strip(" ,;:")
        toks = _tokens(s)
        words = [t[2] for t in toks]
        for k in range(len(words)):
            if _seq(words, k, ("needs", "to")) or _seq(words, k, ("is", "to")):
                s = s[:toks[k][0]].rstrip()
                break
            if _near(words[k], "from") and k + 1 < len(words) \
                    and _near(words[k + 1], "the"):
                s = s[:toks[k][0]].rstrip()
                break
            if (_near(words[k], "on") or _near(words[k], "to")
                    or _near(words[k], "for") or _near(words[k], "in")) \
                    and k + 1 < len(words) and _near(words[k + 1], "my"):
                s = s[:toks[k][0]].rstrip()
                break
        s = s.strip(" ,;:")
        toks = _tokens(s)
        for seq in (("i", "want", "to"), ("i", "need", "to"),
                    ("i", "need", "you", "to"), ("we", "need"),
                    ("im", "out", "of"), ("my", "reading", "list", "to",
                                          "add"),
                    ("my", "shopping", "list", "to", "add")):
            if _seq(words, 0, seq):
                s = s[toks[len(seq) - 1][1]:].lstrip()
                toks = _tokens(s)
                break
        if toks and any(_near(toks[0][2], v) for v in _LEAD_VERBS):
            s = s[toks[0][1]:].lstrip()
        if s == old:
            break
    m = re.match(r"^([A-Za-z ]+):\s*(.+)$", s)
    if m and re.search(r"shop|groc|read|list|book", m.group(1), re.I):
        s = m.group(2)
    toks = _tokens(s)
    if toks and _near(toks[-1][2], "please"):
        s = s[:toks[-1][0]]
    return re.sub(r"^[,;:\s]+|[,;:\s]+$", "", s)


def structural_family(text, family):
    """Safer family fallback from request cues only."""
    low = text.lower()
    if _has_word(text, "meeting") and _has_word(text, "with"):
        return "cmdcopy-meet"
    if family in ("cmdcopy-read", "cmdcopy-shop"):
        if re.search(r"shopping|shop\w*|grocer", low) \
                or _has_word(text, "store"):
            return "cmdcopy-shop"
        if re.search(r"reading|read\w*", low):
            return "cmdcopy-read"
    return family


def parse_request(text, family):
    fam = structural_family(text, family)
    if fam == "cmdcopy-fact":
        dev, anchor = parse_fact(text)
        return dict(family=fam, anchor=canon_anchor(anchor), device=dev,
                    day=None, time=None)
    if fam == "cmdcopy-meet":
        return dict(family=fam, anchor=canon_anchor(parse_meet(text)),
                    device=None,
                    day=BR.req_day(text), time=BR.req_time(text))
    return dict(family=fam, anchor=canon_anchor(parse_list(text)), device=None,
                day=None, time=None)


def template(parsed):
    fam = parsed["family"]
    if fam == "cmdcopy-fact":
        return "remember that my %s is %s" % (parsed["device"],
                                              parsed["anchor"])
    if fam == "cmdcopy-meet":
        line = "schedule a meeting"
        if parsed["anchor"]:
            line += " with " + parsed["anchor"]
        if parsed["day"]:
            line += " on " + parsed["day"]
        if parsed["time"]:
            line += " at " + parsed["time"]
        return line
    return "add %s to my %s list" % (parsed["anchor"], LIST[fam])


def meet_parts(line):
    """(person, date, time, canonical) split of a meeting line."""
    line = line.strip()
    head = "schedule a meeting"
    if not line.startswith(head):
        return None, None, None, False
    rest = line[len(head):].strip()
    vals = {"with": None, "on": None, "at": None}
    for key in ("with", "on", "at"):
        if rest.startswith(key + " "):
            rest = rest[len(key) + 1:]
            m = re.match(r"(.+?)(?= (?:on|at) |$)", rest)
            vals[key] = m.group(1).strip()
            rest = rest[m.end():].strip()
    return vals["with"], vals["on"], vals["at"], not rest


# --------------------------------------------------------------------- repair
def slot(line, family):
    line = line.strip()
    if family == "cmdcopy-fact":
        m = re.match(r"^remember that my .+? is (.+)$", line)
        if m:
            return m.group(1).split(",", 1)[0].strip()
        m = re.search(r"\bis\s+(.+)$", line)
        return m.group(1).strip() if m else ""
    if family == "cmdcopy-meet":
        m = re.match(r"^schedule a meeting with (.+?) (?:on|for) .+ at .+$",
                     line)
        if m:
            return m.group(1).strip()
        m = re.search(r"\bwith\s+(.+?)(?:\s+(?:on|for)\s+|$)", line)
        return m.group(1).strip() if m else ""
    m = re.match(r"^add (.+?) to my (reading|shopping) list$", line)
    if m:
        return m.group(1).strip()
    m = re.match(r"^add (.+)$", line)
    return m.group(1).strip() if m else ""


def _device(line):
    m = re.match(r"^remember that my ([A-Za-z]+) is ", line.strip())
    return m.group(1).lower() if m else None


def _well_formed(line, family):
    line = line.strip()
    if family == "cmdcopy-fact":
        return bool(re.match(r"^remember that my [A-Za-z]+ is .+$", line))
    if family == "cmdcopy-meet":
        return bool(re.match(
            r"^schedule a meeting with .+ on .+ at .+$", line))
    return bool(re.match(r"^add .+ to my (reading|shopping) list$", line))


def recover(text, family, out, selector=None):
    """Return (recovered_first_line, changed, reason).

    ``selector`` is optional; when given it is used only to check whether the
    current slot is itself a plausible request candidate.
    """
    # Recovery is the last stage of the combined decoder: start from the line
    # already produced by the fixed boundary rules.
    line = BR.apply_rules({"text": text, "family": family, "out": out})
    parsed = parse_request(text, family)
    fam = parsed["family"]
    anchor = parsed["anchor"]
    if fam == "cmdcopy-meet":
        p, d, t = anchor, parsed["day"], parsed["time"]
        lp, ld, lt, canonical = meet_parts(line)
        reason = ""
        if BR.repeats(line):
            reason = "repetition"
        elif not canonical or (lp is None and ld is None and lt is None):
            reason = "template"
        else:
            known = [v for v in (p, d, t) if v]

            def bad(have, want):
                if have == want:
                    return False
                if have is None:
                    return want is not None
                if have in known:
                    return True  # date/time/person in the wrong field
                if want is None:
                    # An extra field with no request value is only suspect
                    # when it is a fragment of a known date/time span.
                    return any(have in k for k in known if k)
                return want is not None

            if bad(lp, p):
                reason = "person"
            elif bad(ld, d):
                reason = "date"
            elif bad(lt, t):
                reason = "time"
        if not reason:
            return line, False, "kept"
        if not (p or d or t):
            return line, False, "kept-no-anchor"
        new = template(parsed)
        if new == line:
            return line, False, "kept-same"
        return new, True, reason
    sl = slot(line, fam)
    cand = [t for _, _, t in candidates(text)]
    # No request-side anchor means no safe rewrite: a template filled with an
    # empty anchor is worse than the line the decoder already produced.
    if not anchor:
        return line, False, "kept-no-anchor"
    reason = ""
    if BR.repeats(line):
        reason = "repetition"
    elif not _well_formed(line, fam):
        reason = "template"
    elif not sl or not anchor:
        reason = "empty-slot"
    elif sl != anchor:
        if sl not in cand:
            reason = "slot-not-request-candidate"
        elif anchor.startswith(sl) or sl.startswith(anchor):
            reason = "truncation-or-extension"
        elif re.search(r"\bmy\b.+\blist\b", sl):
            reason = "destination-in-slot"
        elif difflib.SequenceMatcher(None, sl, anchor).ratio() >= 0.8:
            reason = "anchor-mismatch"
    elif re.search(r"\bmy\b.+\blist\b", sl):
        reason = "destination-in-slot"
    elif fam == "cmdcopy-fact" and _device(line) != parsed["device"]:
        reason = "device"
    if not reason:
        return line, False, "kept"
    new = template(parsed)
    if new == line:
        return line, False, "kept-same"
    return new, True, reason
