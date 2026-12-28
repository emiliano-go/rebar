"""memory submodule: memory_evidence (split of consumer_memory.py)."""
from core_py.loud import fell_back as _fell_back
import math
import os
import re

MIN_OVERLAP = 5

_STOP = set(
    "what which who whom whose when where why how did do does is are was were "
    "be been being a an the of to in on at for from by with as and or that "
    "this these those it its he she they them his her their i we you my our "
    "about into over under after before during through between can could "
    "would should will have has had done".split())

_QWORDS = set(
    "many much long often old first last earliest latest earlier later "
    "currently current now still originally before after ago next previous "
    "recently total altogether combined average".split())

_PRONOUNS = set(
    "i me my mine we us our ours you your yours he him his she her hers it "
    "its they them their theirs this that these those there here".split())

_GENERIC = set(
    "sure okay ok yes no well great good nice thanks thank hi hello "
    "congratulations absolutely definitely certainly".split())

_NP_JOIN = set("of the and de van von for in on at with".split())

_BAD_TAIL = set("of and or the a an to in on at for with by from as but".split())

_CONTRACTION = set("ve m s t re ll d".split())

_PRONOUN_FORMS = set("ive im ill youre youve weve".split())

_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
           "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}

_MONTH_RE = (r"(?:january|february|march|april|may|june|july|august|"
             r"september|october|november|december)")

_DATE_RE = re.compile(
    r"\b(?:(?:%s)\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:%s)(?:\s+\d{4})?"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?"
    r"|\d{1,2}:\d{2}\s*(?:am|pm)?)"
    % (_MONTH_RE, _MONTH_RE), re.I)

_FREQ_RE = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
    r"|once|twice|daily|weekly|monthly)\s*(?:times?|x)?\s*(?:a|per|each|every)\s*"
    r"(?:day|week|month|year)\b", re.I)

_RANGE_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*[-\u2013]\s*\d+(?:\.\d+)?"
                       r"(?:\s*(?:hours?|minutes?|days?|weeks?|months?|years?|%))?", re.I)

_ORD_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:st|nd|rd|th)(?![A-Za-z])", re.I)

_DUR_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|a couple of|a few)\s+"
    r"(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?)\b", re.I)

_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\d[\d,]*(?:\.\d+)?|one|two|three|four|five|six|"
    r"seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s+(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?|times?"
    r"|items?|points?|percent|%|dollars?|pounds?))?(?![A-Za-z])",
    re.I)

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12}

_REL_DAY = {"yesterday": -1, "today": 0, "tomorrow": 1}

_TARGET_RE = re.compile(
    r"\b(?:what|which)\s+([a-z][a-z' -]{1,30}?)\s+(?:did|do|does|have|has|"
    r"had|am|is|was|were|will|would|can|could)\b")

_TYPE_WORDS = {
    "number": {"many", "much", "number", "count", "total"},
    "money": {"spend", "spent", "money", "worth", "cost", "paid", "pay",
              "price", "raise", "raised", "earn", "earned", "total"},
    "date": {"when", "date", "day", "year", "month", "time"},
    "time": {"time", "wake", "bed", "clock", "hour"},
    "duration": {"long", "duration", "hours", "minutes", "weeks", "days"},
    "place": {"where", "place", "location", "city", "store", "shop"},
    "person": {"who", "person", "someone"},
    "name": {"name", "called"},
    "color": {"color", "colour"},
    "speed": {"speed", "fast"},
    "size": {"size", "big", "large", "height", "weight"},
}

_TYPE_RX = {
    "money": re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*\s*(?:dollars|bucks|usd)\b", re.I),
    "date": _DATE_RE,
    "time": re.compile(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b", re.I),
    "duration": _DUR_RE,
    "speed": re.compile(r"\b\d+(?:\.\d+)?\s*(?:mbps|gbps|kbps|mph|km/h|g)\b", re.I),
    "size": re.compile(r"\b\d+(?:\.\d+)?\s*(?:inch(?:es)?|\"|cm|mm|ft|feet|kg|lbs?|gb|tb)\b", re.I),
    "color": re.compile(r"\b(?:red|blue|green|gray|grey|black|white|yellow|"
                        r"orange|purple|pink|brown|navy|beige|teal|gold|silver)\b", re.I),
    "number": _NUM_RE,
}

def expected_type(qa):
    low = qa["low"]
    toks = set(_toks(low))
    if qa["kind"] == "count":
        if re.search(r"how much|money|spend|cost|worth|pay", low):
            return "money"
        return "number"
    if qa["kind"] == "date":
        return "date"
    if qa["kind"] == "duration":
        return "duration" if re.search(r"how long", low) else "number"
    if qa["kind"] == "where":
        return "place"
    if qa["kind"] == "who":
        return "person"
    for t, words in _TYPE_WORDS.items():
        if toks & words:
            return t
    return "generic"

_CAP_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:'[a-z]+)?"
    r"(?:\s+(?:of|the|de|van|von|and)?\s*[A-Z][a-z0-9]+(?:'[a-z]+)?){0,4})\b")

_LOC_PREP = re.compile(r"\b(?:in|at|from|to|near|outside|inside|downtown)\s+",
                       re.I)

def _text(doc):
    if isinstance(doc, str):
        return doc
    if isinstance(doc, (bytes, bytearray)):
        try:
            return bytes(doc).decode("utf-8")
        except UnicodeDecodeError:
            return bytes(doc).decode("latin-1")
    try:
        return bytes(doc).decode("utf-8", "replace")
    except Exception:
        _fell_back()
        return str(doc)

def _toks(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

def _stem(w):
    """A light suffix stem: complete/completed and visit/visited are one word.

    Exact tokens made the overlap floor unreachable whenever the question and
    the remembered sentence used different inflections - "what degree did I
    complete" shared nothing with "I completed a degree" - which is a
    vocabulary accident, not missing evidence. The stem is only used for
    matching; the answer is still copied from the sentence as written.
    """
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[:-len(suf)]
            break
    # a 5-character prefix is the archive's own word identity (consumer_text
    # stem5): it keeps complete/completed together without letting "book"
    # match "booklet".
    return w[:5]

_MEM_LIB = None
_MEM_TRIED = False


def _mem_lib():
    """librebar_organ loaded directly for batched sentence stems, or None.

    Same discovery as consumer_text's anchor scan: the library built beside
    the organ binary (or the repo build output). Absent library or
    REBAR_FASTPATH=0 leaves the Python rule in place, and that rule is what
    the Rust path is parity-tested against.
    """
    global _MEM_LIB, _MEM_TRIED
    if _MEM_TRIED:
        return _MEM_LIB
    _MEM_TRIED = True
    if os.environ.get("REBAR_FASTPATH", "1") == "0":
        return None
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    cands = [os.path.join(root, "organ-rs", "target", "release",
                          "librebar_organ.so")]
    bin_env = os.environ.get("REBAR_ORGAN_RS_BIN", "").strip()
    if bin_env:
        cands.insert(0, os.path.join(os.path.dirname(os.path.abspath(bin_env)),
                                    "librebar_organ.so"))
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            fn = getattr(lib, "rb_mem_stem_sets_many", None)
            if fn is None:
                continue
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_free_u32.restype = None
            lib.rb_free_u32.argtypes = [ctypes.POINTER(ctypes.c_uint32),
                                        ctypes.c_size_t]
            _MEM_LIB = lib
            return lib
        except Exception:
            _fell_back()
            continue
    return None


def _rs_stem_sets(texts):
    """Per-sentence stem sets from Rust, or None when unavailable.

    None means "not available here" (no library, bad text), never "no
    stems": an empty text really returns an empty set.
    """
    lib = _mem_lib()
    if lib is None or not texts:
        return None
    try:
        import ctypes
        enc = [str(t).encode("utf-8") for t in texts]
        blob = b"".join(enc)
        offs = [0]
        for e in enc:
            offs.append(offs[-1] + len(e))
        blob_arr = (ctypes.c_uint8 * max(1, len(blob))).from_buffer_copy(
            blob or b"\0")
        off_arr = (ctypes.c_uint32 * len(offs))(*offs)
        ov = ctypes.POINTER(ctypes.c_uint32)()
        ovo = ctypes.POINTER(ctypes.c_uint32)()
        ovn = ctypes.c_size_t(0)
        oi = ctypes.POINTER(ctypes.c_uint32)()
        oio = ctypes.POINTER(ctypes.c_uint32)()
        oil = ctypes.c_size_t(0)
        rc = lib.rb_mem_stem_sets_many(
            blob_arr, len(blob), off_arr, len(texts),
            ctypes.byref(ov), ctypes.byref(ovo), ctypes.byref(ovn),
            ctypes.byref(oi), ctypes.byref(oio), ctypes.byref(oil))
        if rc != 0:
            return None
        try:
            nv = ovn.value
            ni = oil.value
            # cast once: indexing a ctypes POINTER from Python per element
            # costs more than the Rust work it reads
            vcp = ctypes.cast(ov, ctypes.POINTER(ctypes.c_uint32 * max(1, nv)))[0]
            voff = ctypes.cast(
                ovo, ctypes.POINTER(ctypes.c_uint32 * (nv + 1)))[0]
            idx = ctypes.cast(oi, ctypes.POINTER(ctypes.c_uint32 * max(1, ni)))[0]
            ioff = ctypes.cast(
                oio, ctypes.POINTER(ctypes.c_uint32 * (len(texts) + 1)))[0]
            voc = ["".join(map(chr, vcp[voff[i]:voff[i + 1]]))
                   for i in range(nv)]
            return [frozenset(voc[k] for k in idx[ioff[t]:ioff[t + 1]])
                    for t in range(len(texts))]
        finally:
            lib.rb_free_u32(ov, ovn.value)
            lib.rb_free_u32(ovo, ovn.value + 1)
            lib.rb_free_u32(oi, oil.value)
            lib.rb_free_u32(oio, len(texts) + 1)
    except Exception:
        _fell_back()
        return None


def _stem_sets(sentences):
    """Distinct stem set of every sentence, Rust batched when available."""
    sets = _rs_stem_sets(sentences)
    if sets is not None:
        return sets
    return [{_stem(t) for t in _toks(s)} for s in sentences]


def _qtype(question):
    ql = question.lower().strip()
    if re.match(r"^how (?:many|much|long|old|often)\b", ql):
        return "num"
    if re.match(r"^(?:when|what year|what date)\b", ql):
        return "date"
    if re.match(r"^(?:who|whom)\b", ql):
        return "who"
    if re.match(r"^where\b", ql):
        return "where"
    return "what"

def _content(text, keep_qwords=False):
    out = []
    for w in _toks(text):
        if w in _STOP or len(w) < 2:
            continue
        if not keep_qwords and w in _QWORDS:
            continue
        out.append(w)
    return out

_DATE_HEAD = re.compile(
    r"^#\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s*\([A-Za-z]+\))?"
    r"(?:\s+(\d{1,2}):(\d{2}))?")

_ROLE_LINE = re.compile(r"^(User|Assistant|Human|System)\s*:\s*(.*)$", re.I)

_TURN_HEAD = re.compile(
    r"^##\s+(?:\d+\s+)?(User|Assistant|Human|System)\s*\((.*)\)\s*$", re.I)

_ANY_DATE = re.compile(
    r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})(?:\s*\([A-Za-z]+\))?"
    r"(?:\s+(\d{1,2}):(\d{2}))?")

class Segment:
    """One conversation turn, dated by the session heading above it."""
    __slots__ = ("date", "role", "text", "si")

    def __init__(self, date, role, text, si):
        self.date = date
        self.role = role
        self.text = text
        self.si = si

    def __repr__(self):
        return "Segment(%r, %r, %r)" % (self.date, self.role, self.text[:40])

def parse_archive(doc):
    """Dated turns: a heading with a date dates every turn under it.

    Two archive spellings are the same log: a prose/transcript archive with
    '# YYYY/MM/DD' section headings and 'User:' lines, and a conversation
    archive where each turn is a '## NN User (date)' heading. Both become
    dated segments, because a later turn can correct an earlier one in
    either.
    """
    segments = []
    date = None
    si = -1
    cur = None
    for raw in _text(doc).splitlines():
        line = raw.rstrip()
        if line.startswith("### "):
            si += 1
            continue
        m = _DATE_HEAD.match(line.strip())
        if m:
            y, mo, da = (int(x) for x in m.group(1, 2, 3))
            hh = int(m.group(4) or 0)
            mm = int(m.group(5) or 0)
            date = (y, mo, da, hh, mm)
            continue
        tm = _TURN_HEAD.match(line.strip())
        if tm:
            if cur is not None:
                segments.append(cur)
            dm = _ANY_DATE.search(tm.group(2))
            if dm:
                y, mo, da = (int(x) for x in dm.group(1, 2, 3))
                date = (y, mo, da, int(dm.group(4) or 0),
                        int(dm.group(5) or 0))
            cur = Segment(date, tm.group(1).lower(), "", si)
            continue
        if line.startswith("#"):
            dm = _ANY_DATE.search(line)
            if dm:
                y, mo, da = (int(x) for x in dm.group(1, 2, 3))
                date = (y, mo, da, int(dm.group(4) or 0),
                        int(dm.group(5) or 0))
                continue
        rm = _ROLE_LINE.match(line.strip())
        if rm:
            if cur is not None:
                segments.append(cur)
            cur = Segment(date, rm.group(1).lower(), rm.group(2), si)
            continue
        if cur is not None and line.strip():
            cur.text += "\n" + line.strip()
    if cur is not None:
        segments.append(cur)
    return segments

def _sentence_segments(segments):
    """(date, role, sentence, segment_index) for every sentence."""
    out = []
    for idx, seg in enumerate(segments):
        for sent in re.split(r"(?<=[.!?])\s+|\n+", seg.text):
            sent = sent.strip()
            if len(sent) > 12 and not re.fullmatch(r"[|\s:-]+", sent):
                out.append((seg.date, seg.role, sent, idx))
    return out

def analyze(question):
    q = " ".join(str(question).split())
    low = q.lower()
    a = {"q": q, "low": low}
    a["personal"] = bool(re.search(
        r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine|we|we're|we've|our|us)\b", low))
    if re.match(r"^how (?:many|much)\b", low):
        a["kind"] = "count"
    elif re.match(r"^how (?:long|old)\b", low):
        a["kind"] = "duration"
    elif re.match(r"^(?:when|what year|what date|what time|which month)\b", low):
        a["kind"] = "date"
    elif re.match(r"^where\b", low):
        a["kind"] = "where"
    elif re.match(r"^(?:who|whom)\b", low):
        a["kind"] = "who"
    elif re.search(r"\b(?:recommend|suggest|advice|resources?|tips?)\b", low):
        a["kind"] = "preference"
    elif re.match(r"^(?:is|are|was|were|do|does|did|have|has|had|am|can|"
                  r"will|would|should)\b", low):
        a["kind"] = "yesno"
    elif re.match(r"^(?:which|what)\b.*\b(?:first|earliest|latest|last)\b", low):
        a["kind"] = "order"
    else:
        a["kind"] = "what"
    a["content"] = _content(q)
    a["content_q"] = _content(q, keep_qwords=True)
    a["stems"] = {_stem(w) for w in a["content"]}
    a["stems_q"] = {_stem(w) for w in a["content_q"]}
    a["tokens"] = set(_toks(q))
    a["numbers"] = {int(n) for n in re.findall(r"\b(\d{1,4})\b", q)}
    a["quoted"] = [m.strip() for m in re.findall(r"['\"]([^'\"]{2,60})['\"]", q)]
    a["caps"] = [c for c in (m.group(0) for m in re.finditer(
        r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*)*\b", q))
        if c.lower() not in _STOP and c.lower() not in _PRONOUNS]
    a["source_hint"] = ("assistant" if re.search(
        r"\b(?:you|your|our (?:chat|conversation)|remind me|previous chat)\b", low)
        else "user")
    a["latest"] = bool(re.search(
        r"\b(?:currently|current|now|still|latest|most recent|these days)\b", low))
    a["earliest"] = bool(re.search(
        r"\b(?:first|earliest|original|originally|initially|initial|"
        r"previous|previously|used to|before|prior)\b", low))
    m = _TARGET_RE.search(low)
    a["target"] = m.group(1).strip() if m else ""
    a["etype"] = expected_type(a)
    if not a["target"]:
        m = re.match(r"^(?:where|who|when)\b", low)
        a["target"] = ""
    return a

def _idf(sentences, stem_sets=None):
    """Inverse document frequency of every stem.

    `stem_sets` is the per-sentence output of `_stem_sets`, so a caller that
    also ranks (`rank_evidence`) tokenizes the archive once instead of twice.
    """
    if stem_sets is None:
        stem_sets = _stem_sets([s[2] for s in sentences])
    df = {}
    for st in stem_sets:
        for w in st:
            df[w] = df.get(w, 0) + 1
    n = max(len(sentences), 1)
    return {w: math.log(1.0 + n / c) for w, c in df.items()}

def _sentence_stems(sent):
    return {_stem(t) for t in _toks(sent)}

def rank_evidence(sents, qa, idf, limit=40, stem_sets=None):
    """Score every sentence by IDF-weighted stem overlap with the question.

    The score is evidence about the QUESTION'S subject, not a bag-of-words
    similarity: a sentence that merely shares a common word with the
    question ranks far below one that shares the rare ones. First-person
    statements are what a question about the user's own life is answered by,
    so role weighs in; the assistant is preferred only when the question
    asks what it said.
    """
    want = qa["stems"]
    want_q = qa["stems_q"]
    target_st = {_stem(w) for w in _toks(qa["target"])} if qa["target"] else set()
    scored = []
    for pos, (date, role, sent, idx) in enumerate(sents):
        st = stem_sets[pos] if stem_sets is not None else _sentence_stems(sent)
        hit = want & st
        if not hit:
            continue
        score = sum(idf.get(s, 0.1) for s in hit)
        score += 0.2 * sum(idf.get(s, 0.1) for s in (want_q - want) & st)
        for cap in qa["caps"] + qa["quoted"]:
            ctoks = [t for t in _toks(cap) if t not in _STOP]
            if ctoks and all(t in st for t in ctoks):
                # a named entity from the question is the strongest single
                # cue: the line that names it is about it, however many
                # topic words an intro sentence repeats
                score += 5.0 + 1.5 * len(ctoks)
        if target_st & st:
            score += 1.0
        if qa["source_hint"] == "assistant":
            score *= 1.3 if role == "assistant" else 0.9
        else:
            score *= 1.15 if role == "user" else 0.75
        # a list of recommendations is assistant prose, not a memory of the
        # user's life: many bullets/commas with few first-person statements
        if role == "assistant" and sent.count(",") > 8:
            score *= 0.7
        scored.append((score, len(hit), date, role, sent, idx))
    scored.sort(key=lambda x: (-x[0], x[2] or (0, 0, 0, 0, 0)))
    return scored[:limit]

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")

_CLAUSE_SPLIT = re.compile(
    r"\s*(?:[;!?]|\.\s|,\s*(?:and|but|so|which|who|whom|because|although|"
    r"though|while|when|where|if|since|as)\b|\s+[-\u2013\u2014]{1,2}\s+)\s*",
    re.I)

_COPULA = {"is", "was", "are", "were", "am", "be", "been", "being"}

_NAME_VERB = {"called", "named", "titled", "dubbed", "known"}

class Tok:
    __slots__ = ("w", "low", "start", "end", "cls", "stem")

    def __init__(self, w, start, end, cls, stem):
        self.w = w
        self.low = w.lower()
        self.start = start
        self.end = end
        self.cls = cls
        self.stem = stem

def _clauses(sentence):
    out = []
    pos = 0
    for m in _CLAUSE_SPLIT.finditer(sentence):
        if m.start() > pos:
            out.append((pos, m.start()))
        pos = m.end()
    if pos < len(sentence):
        out.append((pos, len(sentence)))
    return out or [(0, len(sentence))]

def _classify(sentence, qa, lo=0, hi=None):
    hi = len(sentence) if hi is None else hi
    toks = []
    for m in _TOKEN_RE.finditer(sentence, lo, hi):
        w = m.group(0)
        low = w.lower()
        if low in _CONTRACTION and m.start() > 0 and sentence[m.start() - 1] in "'’":
            cls = "P"
        elif low.replace("'", "").replace("’", "") in _PRONOUN_FORMS:
            cls = "P"
        elif low in _QWORDS:
            cls = "Q"
        elif _stem(low) in qa["stems"]:
            cls = "Q"
        elif low in _PRONOUNS:
            cls = "P"
        elif low in _STOP:
            cls = "S"
        elif low in _GENERIC:
            cls = "G"
        else:
            cls = "N"
        toks.append(Tok(w, m.start(), m.end(), cls, _stem(low)))
    return toks

def _span_text(sentence, toks, i, j):
    return sentence[toks[i].start:toks[j].end]

def _span_quality(sentence, toks, i, j, qa, frame="run"):
    """How answer-shaped is toks[i:j] (inclusive) for this question.

    Specificity beats length: a number, a date, a unit or a proper name is
    what an answer looks like, while a long run of ordinary words is usually
    the surrounding prose ("already spent 10-12" is context around 12 hours).
    """
    words = [t.low for t in toks[i:j + 1]]
    if not words:
        return -99
    text = _span_text(sentence, toks, i, j)
    q = 0.0
    value_like = bool(
        _NUM_RE.search(text) or _DATE_RE.search(text) or _FREQ_RE.search(text)
        or _RANGE_RE.search(text) or _ORD_RE.search(text)
        or any(ch.isdigit() for ch in text))
    if value_like:
        q += 1.2
    elif text[:1].isupper():
        q += 0.9
    elif j > i:
        q += 0.4
    n_inf = sum(1 for t in toks[i:j + 1] if t.cls == "N")
    q += min(n_inf, 3) * 0.25
    if len(words) > 5:
        q -= 0.6 * (len(words) - 5)
    if words[-1] in _BAD_TAIL or words[0] in _CONTRACTION:
        q -= 3
    if toks[i].cls == "P" and toks[i].low != "i":
        q -= 2
    if any(w in _GENERIC for w in words):
        q -= 1.5
    if "|" in text or re.search(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", text):
        q -= 4
    if frame == "copula":
        q += 0.7
    elif frame == "name":
        q += 1.0
    elif frame == "loc":
        q += 0.5
    elif frame == "apposition":
        q += 0.8
    elif frame == "head":
        q += 0.8
    if frame == "loc" and qa["kind"] != "where" \
            and text.lower() in str(qa.get("q", "")).lower():
        # A place the question itself names is context ("at the state
        # university"), not the value being asked for.
        q -= 2.0
    n_q = sum(1 for t in toks[i:j + 1] if t.cls == "Q")
    q -= 0.45 * max(0, n_q - 1)
    qpos = [k for k, t in enumerate(toks) if t.cls == "Q"]
    if qpos:
        dist = min(abs(k - j) if k < i else abs(k - i) if k > j else 0
                   for k in qpos)
        q += max(0.0, 1.2 - dist / 8.0)
    kind = qa["kind"]
    et = qa.get("etype") or "generic"
    rx = _TYPE_RX.get(et)
    if rx is not None:
        if rx.search(text):
            q += 1.5
        elif et in ("number", "money", "date", "time", "duration", "speed",
                    "size"):
            q -= 0.6
    elif et in ("place", "person", "name"):
        if frame in ("loc", "copula", "name"):
            q += 0.6
    if kind == "where":
        pre = sentence[:toks[i].start].rstrip().lower()
        if _LOC_PREP.search(pre[-24:] + " "):
            q += 1.5
        elif frame == "loc":
            q += 0.5
    if kind == "count":
        if _NUM_RE.fullmatch(text.strip()):
            q += 2.0
        elif _NUM_RE.search(text):
            q += 0.3
        if len(words) > 5:
            q -= 0.8
    if kind == "date":
        if _DATE_RE.search(text):
            q += 1.5
    if kind == "duration":
        if _DUR_RE.search(text) or _FREQ_RE.search(text) \
                or _NUM_RE.fullmatch(text.strip()):
            q += 1.2
    if kind == "who":
        if text[:1].isupper() and not any(w in _PRONOUNS for w in words):
            q += 0.8
    if qa["target"]:
        tgt = {_stem(w) for w in _toks(qa["target"])}
        if tgt & {t.stem for t in toks[i:j + 1]}:
            q += 0.8
    return q
