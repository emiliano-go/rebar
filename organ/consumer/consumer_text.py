"""Text preparation for the consumer QA model: stems, anchors, markdown.

Split out of consumer_extract.py so each file stays reviewable; the
extract module imports these names back, so `consumer_extract.X` paths
used by benches and suites are unchanged.
"""
from core_py.loud import fell_back as _fell_back
import os
import re
import sys
from functools import lru_cache

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebar_lang as lang
try:
    from .span_hit import SpanHit
except ImportError:                      # flat import path (sys.path: HERE)
    from span_hit import SpanHit
try:
    from .. import latent_context as _latent
except ImportError:                      # flat import path (sys.path: HERE)
    try:
        from organ import latent_context as _latent
    except ImportError:
        _latent = None

TILE = 1024
# The benchmark corpus used to be imported here, so every process that loaded
# the consumer paid to build it (regexes over the whole fixture text, plus
# numpy) before answering a single question. Only the extract module's
# __main__ self-check reads it, and it imports bench_data there.

# Natural-language dates count too ('14 April', 'March 2027', '3 de abril'):
# conversational archives (LongMemEval-shaped) write dates in words, and
# numeric-only matching abstained every date question on them (11/12/26).
_MONTHS = (r"january|february|march|april|may|june|july|august|september|"
           r"october|november|december|enero|febrero|marzo|abril|mayo|junio|"
           r"julio|agosto|septiembre|setiembre|octubre|noviembre|diciembre")
_DATE_CORE = (r"(?:\d{2}/\d{2}/\d{2}|\d{4}-\d{2}-\d{2}"
              r"|\d{1,2}(?:\s+de)?\s+(?:%s)(?:\s+\d{4})?"
              r"|(?:%s)\s+\d{1,2}(?:,?\s+\d{4})?)" % (_MONTHS, _MONTHS))
DATE = re.compile(r"\b(" + _DATE_CORE + r")\b", re.I)
# Bare years only count as dates inside a year context ('proved by Cauchy in 1823',
# 'edicion 2011'): math books are full of 4-digit numbers that are not years
# (problem numbers, constants), so the context word is required, not optional.
YEARCTX = re.compile(r"\b(?:in|en|el|a[nñ]o|year|since|edition|edici[oó]n|"
                     r"published|publicado)\s+(1[5-9]\d{2}|20[0-2]\d)\b", re.I)
TIME = re.compile(r"\bat (\d{2}:\d{2})")
MONEY = re.compile(r"(\d[\d,]*) dollars")
DUR = re.compile(r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)[- ]year")
NAME = re.compile(r"(?:named|name is|is called|Dr\.?)\s+([A-Z][a-z]+)")
EXPIRY = re.compile(r"expir\w*\s*(?:on|:)?\s*(" + _DATE_CORE + r")", re.I)
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
       "seven": 7, "eight": 8, "nine": 9, "ten": 10}
FILLER = {"find", "the", "document", "where", "i", "discussed", "about",
          "did", "my", "in", "a", "of", "ever", "mention", "please", "say",
          "said", "what", "when", "how", "much", "is", "on", "for",
          "which", "file", "talks",
          # Spanish doc-question syntax ('cual documento habla de X' -> topic 'X')
          "cual", "cuales", "documento", "documentos", "habla", "hablan",
          "que", "una", "un", "la", "el", "los", "las", "de", "del", "se",
          "sobre", "libro", "libros", "capitulo"}

STOPQ = {"when", "what", "did", "do", "does", "i", "my", "is", "the", "a", "an",
         "of", "about", "in", "on", "at", "for", "to", "me", "it", "that",
         "these", "or", "which", "how", "much", "many", "ever", "mention",
         "still", "need", "say", "said", "where", "was", "were", "am", "are", "be",
         "and", "but", "with", "from", "by", "as", "so", "if", "then", "there",
         "here", "this", "not", "also", "into",
         # conversational discourse words - a closed class, same fix as "one" in the KJV
         # controller. Measured (consumer_behavior battery A): without them the lexicon gate
         # fires on filler ("hey, quick one, when is X?" -> "subject not in archive: hey").
         "hey", "hi", "hello", "please", "thanks", "thank", "quick", "quickly", "one",
         "just", "really", "know", "you", "your", "exactly", "tell", "can", "could",
         "would", "wondering", "wonder", "curious", "possibly", "maybe", "remember",
         "explain", "explains", "explained", "describe", "describes",
         "right", "again", "bit", "little", "more",
         # Spanish question grammar - same closed-class rule. Measured 06/12/26 on the
         # math books: 'que es una derivada' refused with 'subject not in archive: una'
         # because the function words became anchor stems.
         "que", "es", "la", "el", "una", "un", "de", "del", "para", "con",
         "se", "en", "por", "como", "cuando", "cual", "cuales", "cuanto",
         "cuanta", "cuantos", "cuantas", "quien", "quienes", "son", "habla",
         "hablan", "sobre",
         # spanish auxiliaries ('cuando fue publicado' - 'fue' is the copula,
         # not the subject; measured 06/12/26: it became a junk stem)
         "fue", "era", "hay", "muy", "ya"}
STRIP = {"meeting", "appointment", "date", "time", "name", "last", "week",
         "total", "cost", "charge", "spend", "file", "talks", "document",
         # transaction verbs: structure, never the topic. pay/paid stem
         # apart (stem5 strips nothing from either), so as anchors they
         # abstained LongMem-shaped questions on a morphology technicality
         # ('subject not in archive: pay') - measured 11/12/26
         "pay", "paid", "pays", "buy", "bought", "buys", "owe", "owed",
         "sell", "sold", "sells", "earn", "earned", "receive", "received",
         # quantifiers: 'everyone' stems to 'every', which no archive
         # contains, and abstained sum questions before aggregation ran
         "everyone", "everybody", "everything", "everywhere", "altogether",
         "combined", "all",
         # count-question structure: 'how many times did X mention Y' -
         # times/mention stems ('tim', 'menti') are in no archive and
         # abstained every count question at the missing-stem gate
         "times", "mention", "mentioned", "mentions", "many", "often",
         # count-question structure ('how many times is X mentioned'):
         # 'times'/'mentioned' became required anchors no archive carries
         # ('subject not in archive: menti, plumb, tim' - the question's
         # own syntax refusing itself, 11/12/26)
         "times", "mention", "mentions", "mentioned", "often", "many",
         "discussed", "find", "supported", "expire", "expires", "expiry",
         "preferred", "delivery", "deliver",
         # question-syntax words: never the thing asked about, so never anchors. Measured
         # (battery + corpus-4 regression): the lexicon gate fired on them ('subject not in
         # archive: done/betwe/chang') and refused questions the corpus answers.
         "done", "between", "changed",
         # enumeration kind words ("explain rule 116", "list all rules"):
         # the family or number is the subject, the kind word is syntax
         "rule", "rules", "finding", "findings", "gate", "gates",
         "check", "checks", "series", "item", "items"}

def content_words(q):
    # letter-led alphanumeric tokens ("r116", "g7", "sha256") are IDs - a
    # question about "R116" must anchor on the id, not on a stray kind word
    return [w for w in re.findall(r"[a-z]+[0-9][a-z0-9]*|[a-z]{2,}", q.lower())
            if w not in STOPQ]

def subject_words(q):
    """Content words minus question-structure words. If nothing survives (a question made
    entirely of structure words, like 'preferred delivery date'), fall back to all content
    words: an empty anchor would abstain on a question the corpus can answer. Exception:
    a sum-shaped question ('how much did everyone pay in total') has NO topic noun by
    construction - resurrecting its structure words as required anchors abstained it on
    'every/total' not being in the archive (11/12/26); empty anchors let the sum
    aggregate over the corpus instead."""
    cw = content_words(q)
    subj = [w for w in cw if w not in STRIP]
    if subj:
        return subj
    if re.search(r"\b(total|altogether|combined|in all|all together)\b", q.lower()):
        return []
    return cw

# Irregular and e-drop verb forms stem5's suffix rules cannot reach:
# 'paid' (4 letters) survives the strip guard whole, so 'pay' never
# matches a corpus that only writes 'paid' - the LongMem-shaped eval
# abstained "subject not in archive: pay" on exactly this. Applied
# before the suffix rules on BOTH sides (question and corpus stem
# through the same function), so the map only has to agree with itself.
_VERB_BASE = {
    "paid": "pay", "spent": "spend", "bought": "buy", "lent": "lend",
    "won": "win", "met": "meet", "sent": "send", "told": "tell",
    "gave": "give", "took": "take", "wrote": "write", "found": "find",
    "kept": "keep", "held": "hold", "left": "leave", "sold": "sell",
    "moved": "move", "lived": "live", "loved": "love", "hated": "hate",
    "used": "use", "became": "become", "began": "begin", "chose": "choose",
    "drank": "drink", "ate": "eat", "fell": "fall", "felt": "feel",
    "grew": "grow", "knew": "know", "lost": "lose",
    "ran": "run", "said": "say", "saw": "see", "spoke": "speak",
    "stood": "stand", "taught": "teach", "thought": "think",
    "understood": "understand",
}


@lru_cache(maxsize=8192)
def stem5(w):
    """Light stem then 5-byte prefix: 'meeting'->'meet', 'charging'->'charg',
    'delivery'->'deliv'. Applied at WORD level on BOTH sides, so 'book' does NOT match
    'booklet' - the raw substring anchor manufactured a false conflict (corpus-2: the vet
    card's 'vaccination booklet' matched the book-club question's 'book' and its date
    18/12/26 clashed with the real answer 09/12/26)."""
    w = _VERB_BASE.get(w.lower(), w.lower())
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            if suf == "es":
                # "-es" is the plural of a sibilant or "-o" word
                # ("boxes" -> "box", "goes" -> "go"); after any other
                # consonant the plural is a bare "-s" ("lives" -> "live",
                # "houses" -> "house"). Stripping "es" everywhere stemmed
                # "lives" to "liv" while "live" stayed "live".
                base = w[:-2]
                w = base if base.endswith(("x", "z", "ch", "sh", "ss", "o")) else w[:-1]
            else:
                w = w[:-len(suf)]
            break
    return w[:5] if len(w) > 5 else w

_ID_TOKEN_RE = re.compile(r"^[a-z]+[0-9][a-z0-9]*$")

@lru_cache(maxsize=8192)
def token_stem(w):
    """Stem one token. Letter-led alphanumeric ids (r116, q12, h059) keep
    their letters and strip padding zeros, so the question side and the
    corpus side agree regardless of pad width ('what is Q12' anchors on
    Q012's span); every other token stems as a word."""
    low = w.lower()
    if _ID_TOKEN_RE.match(low):
        m = re.match(r"^([a-z]+)(0*[0-9][a-z0-9]*)$", low)
        return m.group(1) + m.group(2).lstrip("0") if m else low
    return stem5(low)

def anchor_stems(q):
    return {token_stem(w) for w in subject_words(q)}

def _fold(q):
    """ASCII-fold the question. Spanish questions arrive with accents in any mix
    ('que es una derivada'); triggers and stems are ASCII byte patterns, and
    without the fold 'que' tokenises to the junk stem 'qu'. Folding the question
    side also MATCHES the doc side: the archive is latin-1 bytes, where an
    accented word already splits into ASCII runs ('funcion' + 'n')."""
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", q)
                   if not unicodedata.combining(c))

_TOCLINE = re.compile(r"\.(?:\s*\.){3,}")
_TOCPAGE = re.compile(r"(?:\.\s*)+\d{1,4}\s*$")

def _toc_line(ln):
    """A table-of-contents entry ('5.2. Permutaciones . . . . 47') is navigation,
    not a definition. Measured 06/12/26 on the math books: 'what is a permutation'
    answered with the dotted TOC line instead of the definition."""
    return bool(_TOCLINE.search(ln) or _TOCPAGE.search(ln))

_ARITH_OP = {"plus", "minus", "times", "multiplied", "divided", "over",
             "squared", "cubed", "mas", "menos"}

def _arith_only(q):
    """True when a question is pure arithmetic ('what is 17 plus 26'): at least
    one operator word, and every token is a number, an operator, or question
    grammar. The archive quotes; it does not compute. Measured 06/12/26 on the
    math books: the whatis path answered 'Gaussian elimination plus
    back-substitution' - a coincidental quote, i.e. fabrication. Refuse and let
    a calculator tool own it."""
    toks = re.findall(r"\d+|[a-z]+", q.lower())
    if not any(t in _ARITH_OP for t in toks):
        return False
    if not any(t.isdigit() for t in toks):
        return False
    return all(t.isdigit() or t in _ARITH_OP or t in STOPQ or t in STRIP
               for t in toks)

_ANCHOR_RX = re.compile(r"[A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z]{2,}")

_ANCHOR_LIB = None
_ANCHOR_TRIED = False


def _anchor_lib():
    """librebar_organ loaded directly for the pure-text stem scan, or None.

    The scan is not an archive operation: it takes text and returns positions,
    so it runs in-process through ctypes instead of one daemon round trip per
    span. The stem rule itself lives once, in organ-rs (token::py_token_stem);
    this only marshals. Absent library or REBAR_FASTPATH=0 -> the Python rule
    below, which the Rust rule is parity-tested against.
    """
    global _ANCHOR_LIB, _ANCHOR_TRIED
    if _ANCHOR_TRIED:
        return _ANCHOR_LIB
    _ANCHOR_TRIED = True
    if os.environ.get("REBAR_FASTPATH", "1") == "0":
        return None
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(os.path.dirname(here))
    cands = [os.path.join(root, "organ-rs", "target", "release",
                          "librebar_organ.so")]
    # a deployment that points the organ binary elsewhere gets the library
    # that was built beside it, without a second environment variable
    bin_env = os.environ.get("REBAR_ORGAN_RS_BIN", "").strip()
    if bin_env:
        cands.insert(0, os.path.join(os.path.dirname(os.path.abspath(bin_env)),
                                    "librebar_organ.so"))
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.rb_anchor_scan.restype = ctypes.c_int
            lib.rb_anchor_scan.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_free_u32.restype = None
            lib.rb_free_u32.argtypes = [ctypes.POINTER(ctypes.c_uint32),
                                        ctypes.c_size_t]
            many = getattr(lib, "rb_stem_hits_many", None)
            if many is not None:
                many.restype = ctypes.c_int
                many.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.POINTER(ctypes.c_size_t),
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32))]
            sel = getattr(lib, "rb_matches_near", None)
            if sel is not None:
                sel.restype = ctypes.c_int
                sel.argtypes = [
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t)]
            _ANCHOR_LIB = lib
            return lib
        except Exception:
            _fell_back()
            continue
    return None


def _rs_anchor_pairs(text, stems):
    """[(char position, stem)] from the Rust scan, or None to use Python.

    None means "not available here" (no library, bytes input, unencodable
    text), never "no matches" - an empty list is a real empty result.
    """
    lib = _anchor_lib()
    if lib is None or not stems or not isinstance(text, str):
        return None
    try:
        import ctypes
        from array import array
        names = sorted(stems)
        raw = text.encode("utf-8")
        cp = array("I")
        offs = [0]
        for name in names:
            a = array("I")
            a.frombytes(str(name).encode("utf-32-le"))
            cp.extend(a)
            offs.append(len(cp))
        text_arr = (ctypes.c_uint8 * max(1, len(raw))).from_buffer_copy(
            raw or b"\0")
        cp_arr = (ctypes.c_uint32 * max(1, len(cp)))(*(cp or [0]))
        off_arr = (ctypes.c_uint32 * len(offs))(*offs)
        ptr = ctypes.POINTER(ctypes.c_uint32)()
        n = ctypes.c_size_t(0)
        rc = lib.rb_anchor_scan(text_arr, len(raw), cp_arr, off_arr,
                                len(offs) - 1, ctypes.byref(ptr),
                                ctypes.byref(n))
        if rc != 0:
            return None
        try:
            buf = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32 * n.value))
            flat = [buf.contents[i] for i in range(n.value)]
        finally:
            lib.rb_free_u32(ptr, n.value)
        return [(flat[i], names[flat[i + 1]]) for i in range(0, len(flat), 2)]
    except Exception:
        _fell_back()
        return None


def _rs_match_sel(positions, starts, radius, mode):
    """near/closest selection over index arrays from Rust, or None.

    mode 0 returns every start within radius of any position (start order);
    mode 1 returns the nearest start per position (earliest on a tie).
    """
    lib = _anchor_lib()
    if lib is None or getattr(lib, "rb_matches_near", None) is None:
        return None
    try:
        import ctypes
        positions, starts = list(positions), list(starts)
        cap = len(starts) if mode == 0 else len(positions)
        if cap == 0:
            return []
        parr = (ctypes.c_uint32 * max(1, len(positions)))(*positions)
        sarr = (ctypes.c_uint32 * len(starts))(*starts)
        out = (ctypes.c_uint32 * cap)()
        n = ctypes.c_size_t(0)
        rc = lib.rb_matches_near(parr, len(positions), sarr, len(starts),
                                 int(radius), int(mode), out, cap,
                                 ctypes.byref(n))
        if rc != 0:
            return None
        return [out[i] for i in range(n.value)]
    except Exception:
        _fell_back()
        return None


def _rs_stem_hits_many(texts, terms):
    """Term-index sequence per text from Rust, or None.

    Each entry is one int per token: the index of the token's stem in
    `terms`, or -1. None is "unavailable here"; a list of empty lists is a
    real result.
    """
    lib = _anchor_lib()
    terms = list(terms)
    if lib is None or not texts or not terms \
            or getattr(lib, "rb_stem_hits_many", None) is None:
        return None
    try:
        import ctypes
        from array import array
        enc = [str(t).encode("utf-8") for t in texts]
        blob = b"".join(enc)
        offs = [0]
        for e in enc:
            offs.append(offs[-1] + len(e))
        tcp = array("I")
        toffs = [0]
        for term in terms:
            a = array("I")
            a.frombytes(str(term).encode("utf-32-le"))
            tcp.extend(a)
            toffs.append(len(tcp))
        blob_arr = (ctypes.c_uint8 * max(1, len(blob))).from_buffer_copy(
            blob or b"\0")
        off_arr = (ctypes.c_uint32 * len(offs))(*offs)
        tcp_arr = (ctypes.c_uint32 * max(1, len(tcp)))(*(tcp or [0]))
        toff_arr = (ctypes.c_uint32 * len(toffs))(*toffs)
        oi = ctypes.POINTER(ctypes.c_uint32)()
        oil = ctypes.c_size_t(0)
        oto = ctypes.POINTER(ctypes.c_uint32)()
        rc = lib.rb_stem_hits_many(blob_arr, len(blob), off_arr, len(texts),
                                   tcp_arr, toff_arr, len(terms),
                                   ctypes.byref(oi), ctypes.byref(oil),
                                   ctypes.byref(oto))
        if rc != 0:
            return None
        try:
            idx = ctypes.cast(
                oi, ctypes.POINTER(ctypes.c_uint32 * oil.value)).contents \
                if oil.value else ()
            toff = ctypes.cast(
                oto, ctypes.POINTER(ctypes.c_uint32 * (len(texts) + 1))).contents
            return [[-1 if idx[j] == 0xFFFFFFFF else int(idx[j])
                     for j in range(toff[i], toff[i + 1])]
                    for i in range(len(texts))]
        finally:
            lib.rb_free_u32(oi, oil.value)
            lib.rb_free_u32(oto, len(texts) + 1)
    except Exception:
        _fell_back()
        return None


def anchor_matches(text, stems):
    """Which anchor stems this text actually carries (a set, not positions)."""
    got = set()
    if not stems:
        return got
    pairs = _rs_anchor_pairs(text, stems)
    if pairs is not None:
        return {st for _, st in pairs}
    for m in _ANCHOR_RX.finditer(text):
        st = token_stem(m.group(0))
        if st in stems:
            got.add(st)
    return got


def anchor_positions(text, stems):
    """Byte positions of the tokens whose stem is one of the anchor stems."""
    if not stems:
        return []
    # callers pass archive slices straight from ctx["doc"], which is
    # bytes on the SQuAD/VirtualDoc path; latin-1 keeps offsets 1:1
    if isinstance(text, (bytes, bytearray, memoryview)):
        text = bytes(text).decode("latin-1")
    pairs = _rs_anchor_pairs(text, stems)
    if pairs is not None:
        return [pos for pos, _ in pairs]
    return [m.start() for m in _ANCHOR_RX.finditer(text)
            if token_stem(m.group(0)) in stems]


def stemvocab(ctx):
    """Stems of every token in the archive, computed once per corpus and cached on ctx.

    A question whose subject words are attested NOWHERE in the archive asks about something
    the archive never mentioned; answering it from partial word matches (a near-miss anchor
    sitting near an unrelated date) is fabrication. Measured 06/12/26 on corpus-4: 'When is
    the next deploy freeze?' was answered '12/01/27' from the postmortem's 'a bad deploy took
    the gateway down on 12/01/27' - 'deploy' matched, 'freeze' exists nowhere. The per-span
    version of this rule (every stem inside the winning span) was measured and REJECTED: it
    broke legitimate partial attestation and converted a correct delivery-date conflict into
    a wrong single answer. Partial word matches within a span stay valid evidence; a subject
    word absent from the whole archive is not."""
    sv = ctx.get("_stemvocab")
    if sv is None:
        raise RuntimeError(
            "stemvocab requires the Rust organ's py_stems op: "
            "build organ-rs (cargo build --release "
            "--manifest-path organ-rs/Cargo.toml) or set REBAR_ORGAN_RS_BIN")
    return sv

def join_on_record(stems, ctx):
    """True if the subject stems co-occur in at least ONE span anywhere in the archive.

    Cross-span safety (review 3): a multi-stem subject is a RELATIONSHIP, and a
    relationship needs explicit attestation before it can carry an answer. Measured
    (battery C, 06/12/26): 'When is the plumber flight?' and 'When is the hosting
    rotation?' were answered from ONE stem's date although the join is on record
    nowhere - a fabricated relationship. This is the question-level rule the E5
    per-span variant could not be: co-occurrence is required SOMEWHERE, not in the
    answering span, so the delivery-date conflict (stems co-occur in the first
    email, dates disagree across emails) keeps working and partial attestation
    within the winning span stays valid evidence. Exemptions, each measured or
    structural: sum (multi-document by design), diff (its join is 'two versions of
    the anchor', already guarded by the two-span requirement). Narrowing words the
    anchor strips ('appointment' vs 'check-up') are NOT covered - that class needs
    word-sense knowledge (the learned layer, v2 roadmap P2/P3)."""
    rust = ctx.get("rust") if isinstance(ctx, dict) else None
    return bool(rust is not None and rust.join_on_record(stems))

def join_on_record_multi(stems, ctx):
    """Cross-document join: evidence spans per stem, or None when unavailable.

    The single-span join refuses a relationship spread over two documents
    ("Vega owns Halcyon" in one brief, "Halcyon's launch window" in another).
    This asks the Rust organ for the multi-span verdict: every stem attested,
    the spans connected through selective bridge stems, with each span's
    provenance so the answer can cite the chain. Returns a dict with `join`,
    `spans`, `missing`, `disconnected` and `conflicts`.
    """
    rust = ctx.get("rust") if isinstance(ctx, dict) else None
    if rust is None:
        return None
    headers = ctx.get("rust_headers") or None
    doc_ids = ctx.get("rust_doc_ids") or None
    fn = getattr(rust, "join_record_multi", None)
    if fn is None:
        return {"join": bool(rust.join_on_record(stems)), "spans": [],
                "missing": [], "disconnected": [], "conflicts": []}
    return fn(stems, headers, doc_ids)

# The install's language, loaded once at import. A code that is not shipped raises
# here rather than answering in English, so a mistyped setting fails where it is read.
_L = lang.load()


def _has(text, marks):
    """True when any of the language's marker phrases appears in the question."""
    return any(m in text for m in marks)


_PAT_RX = {}


def _rx(pattern):
    """Compiled form of a language-config pattern, cached for the process."""
    rx = _PAT_RX.get(pattern)
    if rx is None:
        rx = _PAT_RX[pattern] = re.compile(pattern)
    return rx


def _match(text, patterns):
    """True when any pattern matches at the start of the question."""
    return any(_rx(p).match(text) for p in patterns)


def _search(text, patterns):
    """True when any pattern appears anywhere in the question."""
    return any(_rx(p).search(text) for p in patterns)


_COUNT_TIMES_RE = re.compile(r"\bhow many times\b|\bnumber of times\b|\bhow often\b"
                             r"|\btimes did\b|\bmentions? of\b")
_CHOICE_ORD_RE = re.compile(
    r"\b(first|earliest|oldest|earlier|last|latest|newest|later|most recent)\b")
_CHOICE_WH_RE = re.compile(r"^\s*(which|what)\b")


def qtype(q):
    """Which answer shape a question asks for, in this install's language.

    The shapes and their order are rebar's; the phrases that name them come from
    rebar_lang, so an install speaks one language without any answer path knowing
    which one.
    """
    ql = q.lower()
    if _has(ql, _L.DOC):
        return "doc"
    if _has(ql, _L.VERIFY):
        # "is it true that X" is the natural codebase verify phrasing
        # (measured: all four repo verify questions abstained on it)
        return "verify"
    if _has(ql, _L.DIFF):
        return "diff"
    if _has(ql, _L.EXPIRE):
        return "expire"
    # Mention counting ('how many times did X mention Y'): multi-document
    # by design like sum, and outranks money/date above it in phrasing
    # ("how many times did Marta pay" is a count, not an amount).
    if _COUNT_TIMES_RE.search(ql):
        return "count"
    if _CHOICE_ORD_RE.search(ql) and _CHOICE_WH_RE.search(ql):
        return "choice"
    # interrogative priority: a "when" question is asking for a time, and must not be
    # rerouted by a content keyword. Measured (battery C): "When is the plumber charge?"
    # answered the price - a type mismatch. Money questions never contain "when".
    if _has(ql, _L.DATE) or _match(ql, getattr(_L, "YEAR", ())):
        return "date"
    # "how many" is a count before it is an amount: a count owns its own
    # interrogative and must not fall through to money.
    if _match(ql, getattr(_L, "COUNT", ())):
        return "count"
    if _has(ql, _L.MONEY):
        return "sum" if _has(ql, _L.SUM) else "money"
    if _has(ql, _L.NAME):
        return "name"
    if _has(ql, _L.DATE_AGAIN):
        return "date"
    # definition lookup LAST: every specialised type above owns its interrogatives
    # ("what is the delivery date" stays date, "what is the plumber charge" stays
    # money, "what is the name of my vet" stays name); only unmatched "what/who
    # is/are" questions land here.
    # an architecture question is a diagram request whatever verb carries it
    # ("draft me the architecture", "sketch the architecture of X"): the
    # noun names the deliverable, not the verb - and it outranks the whatis
    # definition lookup, which would answer with a prose fragment instead
    if _search(ql, _L.DIAGRAM_NOUN):
        return "diagram"
    # "how does X work" asks for the mechanism: an ordered explanation, not
    # the section that defines X. It sits before the definition lookup because
    # "explain how ..." is also a whatis phrase, and the process shape is the
    # more specific one.
    if _search(ql, getattr(_L, "PROCESS", ())):
        return "process"
    # "where is X" is a definition lookup over personal notes, not a second
    # question type: the sentence that names X is the sentence that says where it
    # is. It used to fall through to "unknown question type", so the most natural
    # way to ask about a cupboard got a refusal. Time questions are still caught
    # above (a "when" question owns its interrogative) and a named document is
    # still a doc question, so this arm only catches what nothing else claimed.
    if _match(ql, _L.WHATIS) or _match(ql, getattr(_L, "WHERE", ())) \
            or _match(ql, getattr(_L, "PERSON", ())) \
            or _match(ql, getattr(_L, "OPEN", ())):
        return "whatis"
    if _search(ql, _L.DIAGRAM_LATE) or _rx(_L.DRAW).match(ql):
        return "diagram"
    return "unknown"

# The document context window is a harness budget, but the organ is a layer
# below the harness and may not import it (see the layering gate). So the
# budget arrives as data: the caller puts it on ctx, the deployment may set
# the environment, and the default below is the smallest honest fallback.
# 32k bytes of document context, the shipping default; 16k stays
# selectable explicitly for low-memory machines.
DOCUMENT_CONTEXT_DEFAULT = 32768


def _env_number(name, default):
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    text = str(raw).strip().lower().replace("_", "")
    mult = 1
    if text and text[-1] in ("k", "m", "g"):
        mult = {"k": 1024, "m": 1024 ** 2, "g": 1024 ** 3}[text[-1]]
        text = text[:-1]
    try:
        return int(float(text) * mult)
    except (TypeError, ValueError):
        return default


def _document_budget(ctx=None):
    """Bytes of document evidence this turn may carry.

    ctx wins (the harness resolved the setting for this workspace), then
    REBAR_DOC_CONTEXT_WINDOW, then the 32k fallback.
    """
    if isinstance(ctx, dict):
        for key in ("document_context_budget", "doc_context_window"):
            value = ctx.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and value > 0:
                return int(value)
    return max(1, _env_number("REBAR_DOC_CONTEXT_WINDOW",
                              DOCUMENT_CONTEXT_DEFAULT))


def _retrieval_limit(ctx=None):
    if isinstance(ctx, dict):
        value = ctx.get("retrieval_k")
        if isinstance(value, (int, float)) and not isinstance(value, bool) \
                and value > 0:
            return int(value)
    return max(1, _env_number("REBAR_RETRIEVAL_K", 20))


def _admit(spans, budget):
    """Admit spans until the budget is spent; the first always fits.

    The floor rule is the context package's (organ-rs/src/context.rs): an
    empty result with nothing dropped is indistinguishable from an empty
    archive, while one oversized span plus a drop count says what happened.
    Returns (kept, used, dropped).
    """
    kept, used, dropped = [], 0, 0
    for span in spans:
        cost = len(span[0])
        if kept and used + cost > budget:
            dropped += 1
            continue
        kept.append(span)
        used += cost
    return kept, used, dropped


def doc_context_budget(ctx=None):
    """Document-context byte budget; explicit env override, then harness/ctx."""
    raw = os.environ.get("REBAR_DOC_CONTEXT_BUDGET")
    if raw:
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            pass
    if isinstance(ctx, dict):
        for key in ("document_context_budget", "doc_context_window"):
            value = ctx.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) \
                    and value > 0:
                return int(value)
    try:
        from organ import window_profiles
        return int(window_profiles.document_profile()["bytes"])
    except Exception:
        _fell_back()
        return _document_budget(ctx)


_REQUEST_FRAME = [
    re.compile(r"\b(?:can|could|would|will) you (?:please )?(?:remind me|tell me|"
               r"help me|show me|give me|let me know)\b", re.I),
    re.compile(r"\bi (?:was|am|'m) (?:just )?wondering (?:if|whether)?\b", re.I),
    re.compile(r"\b(?:remind me|do you remember|by any chance|for me|please|"
               r"i'd like to know|i want to know)\b", re.I),
]


def retrieval_query(query):
    """The question with its request frame removed, for retrieval only.

    "Can you remind me of the name of the hostel you recommended" and
    "hostel recommended" ask the same thing; the frame words are frequent
    everywhere and dilute BM25's subject terms. The answer path still gets
    the full question - only the search string is rewritten - and a rewrite
    that leaves nothing is discarded by the caller.
    """
    s = query
    for rx in _REQUEST_FRAME:
        s = rx.sub(" ", s)
    s = " ".join(s.split())
    return s if len(s) >= 3 else query


def ranked_spans(query, L, ctx, k=10):
    """Retrieve sections from the Rust organ (the only retrieval path).

    ctx["rust"] is a RustOrgan over the persistent archive built by
    ingest_files; L is accepted for signature compatibility and ignored.
    Hits are re-wrapped in the Python span shape ("### name (text)"
    header line inside the text, filename as the header) so downstream
    body_of/_file_header handling is unchanged. Search is scoped to
    this ctx's documents (ctx["rust_doc_ids"]). No Rust organ (or any
    Rust failure) means abstention: there is no Python fallback index.

    Retrieval is the Rust context package: it returns exact section
    bytes under a byte budget (search text is truncated at 2000 chars),
    carries SourceRef provenance and version conflicts, and is one
    daemon round trip. An organ binary without the `context` op cannot
    retrieve: that is an abstention, never a silent search-hits
    substitute. The package is left on ctx["_context_package"] for
    citation code.
    """
    rust = ctx.get("rust") if isinstance(ctx, dict) else None
    if rust is None:
        return []
    try:
        k = min(int(k), _retrieval_limit(ctx))
        budget = _document_budget(ctx)
        filemap = ctx.get("rust_filemap") or {}
        doc_ids = ctx.get("rust_doc_ids")
        budget = doc_context_budget(ctx)
        if os.environ.get("REBAR_MULTIHOP"):
            # Conservative multi-hop repair: the production package stays
            # byte for byte and a bounded append from uncovered question
            # aspects follows it.  Off means the old line, unchanged.
            try:
                from . import multihop as _mh
            except ImportError:
                import multihop as _mh
            try:
                _res = _mh.retrieve_multihop(
                    rust, query, doc_ids=doc_ids, budget=budget, k=k,
                    config=_mh.multihop_config())
                pkg = _res.get("package")
            except Exception:  # never lose retrieval to the planning layer
                _fell_back()
                pkg = rust.context_package(retrieval_query(query), k=k,
                                           doc_ids=doc_ids, budget=budget,
                                           intent="ranked_spans")
        else:
            pkg = rust.context_package(retrieval_query(query), k=k,
                                       doc_ids=doc_ids,
                                       budget=budget, intent="ranked_spans")
        if pkg is None:
            return []
        # An older version of an evidence document is invisible to a query:
        # the index holds the latest one. When the package reports such a
        # conflict, ask once more for the older bytes and answer from both
        # versions instead of silently presenting the latest as the only one.
        conflicts = ((pkg.get("verification") or {}).get("conflicts") or [])
        if conflicts:
            full = rust.context_package(query, k=k, doc_ids=doc_ids,
                                        budget=budget, intent="ranked_spans",
                                        include_versions=True)
            if full is not None and len(full.get("evidence") or []) > len(
                    pkg.get("evidence") or []):
                pkg = full
        # State-key repair: a question about a changing state often retrieves
        # the OLD statement first (word overlap is equal, the old sentence is
        # often longer). One extra search for the question's key puts the
        # latest-valid mention first; it is a no-op when the chain has one
        # value or the question has no state shape. REBAR_STATE_KEYS=0 turns
        # it off for a paired measurement.
        if os.environ.get("REBAR_STATE_KEYS", "1") != "0":
            try:
                from . import state_keys as _sk
            except ImportError:
                import state_keys as _sk
            pkg = _sk.rank_package(
                retrieval_query(query), rust, pkg, doc_ids=doc_ids,
                doc_dates=ctx.get("rust_doc_dates") or {}, budget=budget,
                k=k, owner=ctx.get("owner") or "default")
        ctx["_context_package"] = pkg
        evidence = pkg.get("evidence") or []
        try:
            from . import coverage_trace as _ct
        except ImportError:
            import coverage_trace as _ct
        _ct.trace("package", q=query, k=int(k), budget=int(budget),
                  docs=_ct.docs_of(pkg), kept=len(evidence),
                  dropped=int(((pkg.get("verification") or {})
                               .get("dropped_by_budget") or 0)),
                  used=sum(len(e.get("excerpt") or "") for e in evidence))
        try:
            from . import coverage_first as _cf
        except ImportError:
            import coverage_first as _cf
        if _cf.enabled("merge"):
            _cf.remember_package(ctx, pkg)
        if isinstance(ctx, dict):
            dropped = ((pkg.get("verification") or {}).get("dropped_by_budget", 0)
                       if isinstance(pkg.get("verification"), dict) else 0)
            ctx["document_context"] = {
                "budget": max(1, int(budget)),
                "used": sum(len(e.get("excerpt", "")) for e in evidence),
                "kept": len(evidence),
                "found": len(evidence) + int(dropped or 0),
                "dropped": int(dropped or 0),
                "unit": "tokens/bytes (one byte per token)"}
        dates = ctx.get("rust_doc_dates") or {}
        out = []
        for e in evidence:
            did = e.get("doc_id")
            fname = filemap.get(did, did)
            header = "### %s (text)" % fname
            date = dates.get(did)
            if date:
                header += " [session: %s]" % date
            out.append(SpanHit(header + "\n" + e.get("excerpt", ""), fname,
                               {"doc_id": did,
                                "version": e.get("version"),
                                "start": e.get("start"),
                                "end": e.get("end"),
                                "section": e.get("section") or "",
                                "text": e.get("excerpt", "")}))
        if _latent is not None and _latent.enabled("mount"):
            try:
                store = _latent.store_from_ctx(ctx)
                mount = _latent.mount_for_question(store, query,
                                                   _latent.as_of())
                if mount is not None:
                    ctx["_latent_mount"] = mount.to_obj()
                    rev = {v: k for k, v in filemap.items()}
                    extra = []
                    for rec in mount.records[:4]:
                        fname = rec.source.doc
                        did = rev.get(fname)
                        header = "### %s (text)" % fname
                        if rec.source.date:
                            header += " [session: %s]" % rec.source.date
                        line = "[latent %s] %s %s = %s" % (
                            mount.mount_id()[:8], rec.date or "undated",
                            rec.key, rec.value)
                        extra.append(SpanHit(header + "\n" + line, fname, {
                            "doc_id": did, "version": 1, "start": 0,
                            "end": 0, "section": "latent:%s" % mount.call.op,
                            "text": line,
                            "mount_id": mount.mount_id(),
                            "rid": rec.rid}))
                    for comp in mount.computed:
                        src = mount.records[0] if mount.records else None
                        if src is None:
                            continue
                        fname = src.source.doc
                        header = "### %s (text)" % fname
                        if src.source.date:
                            header += " [session: %s]" % src.source.date
                        line = "[latent %s] %s: %s" % (
                            mount.mount_id()[:8], comp["name"],
                            comp["value"])
                        extra.append(SpanHit(header + "\n" + line, fname, {
                            "doc_id": rev.get(fname), "version": 1,
                            "start": 0, "end": 0,
                            "section": "latent:%s" % mount.call.op,
                            "text": line,
                            "mount_id": mount.mount_id()}))
                    out.extend(extra)
            except Exception:
                _fell_back()
                pass
        return _neural_rerank(query, _engram_rerank(query, out, ctx), ctx)
    except Exception:
        _fell_back()
        return []


def _note_component(name, **fields):
    try:
        from ..component_trace import note
    except ImportError:
        try:
            from component_trace import note
        except ImportError:
            return
    note(name, **fields)


def _neural_rerank(query, spans, ctx=None):
    """Reorder retrieved spans with the CQ 4-head discriminative core.

    Opt-in (``REBAR_CQ_RERANK=1``) and a no-op when the core cannot load: the
    deterministic order is the fallback, never an error. The activation is
    recorded on the component trace so a run can say whether the neural head
    executed, independently of whether it helped. One rerank per question
    context: the same archive is searched several times while one question is
    answered, and paying the 150M forward pass for every repeat bought
    nothing measured.
    """
    if os.environ.get("REBAR_CQ_RERANK", "0") != "1" or not spans:
        return spans
    if isinstance(ctx, dict):
        if ctx.get("_cq_rerank_done"):
            return spans
        ctx["_cq_rerank_done"] = True
    try:
        try:
            from ..cq_core_backend import get_cq_backend
            from ..non_generative_pipeline import EvidenceSpan
        except ImportError:
            from cq_core_backend import get_cq_backend
            from non_generative_pipeline import EvidenceSpan
        backend = get_cq_backend()
    except Exception as e:  # a missing model or lib is a reported no-op
        _fell_back()
        _note_component("cq_rerank", outcome="error", error=str(e)[:200])
        return spans
    if backend is None:
        _note_component("cq_rerank", outcome="unavailable")
        return spans
    try:
        # Only the head can win: reranking twenty spans costs the same as
        # reranking the eight that matter and changes nothing below them.
        head = spans[:8]
        ev = [EvidenceSpan(span_id=str(i), source=str(s[1] or ""),
                           text=str(s[0]))
              for i, s in enumerate(head)]
        ranked = backend.rerank(query, ev, top_k=len(ev))
        score = {r.span.span_id: float(r.rerank_score) for r in ranked}
        order = sorted(range(len(head)),
                       key=lambda i: -score.get(str(i), -1e9))
        _note_component("cq_rerank", outcome="ran", n=len(ev),
                        top=ranked[0].span.span_id if ranked else None)
        return [head[i] for i in order] + list(spans[len(head):])
    except Exception as e:
        _fell_back()
        _note_component("cq_rerank", outcome="error", error=str(e)[:200])
        return spans


def _engram_rerank(query, spans, ctx=None):
    """Reorder spans by the engram sidecar's hashed n-gram score.

    Off unless REBAR_ENGRAM_ENABLE=1 (the sidecar's own switch); the sidecar
    had no caller in the answer path, so enabling the variable alone used to
    change nothing. A failure is a reported no-op, never an error.
    """
    key = tuple(str(s[0])[:80] for s in spans)
    cache = (ctx.setdefault("_engram_rerank_cache", {})
             if isinstance(ctx, dict) else {})
    if key in cache:
        return cache[key]
    try:
        try:
            from .engram_sidecar import Index, enabled
        except ImportError:
            from engram_sidecar import Index, enabled
        if not enabled() or not spans:
            return spans
        docs = [(str(s[1] or "s%d" % i), str(s[0]))
                for i, s in enumerate(spans)]
        idx = Index(docs)
        scores = idx.ngram_scores(query)
        order = sorted(range(len(spans)), key=lambda i: -scores[i])
        _note_component("engram", outcome="ran", n=len(docs))
        out = [spans[i] for i in order]
        cache[key] = out
        return out
    except Exception as e:
        _fell_back()
        _note_component("engram", outcome="error", error=str(e)[:200])
        return spans

def body_of(tx):
    return tx.split("\n", 1)[1] if "\n" in tx else tx

def line_at(tx, p):
    """The full line containing byte position p."""
    a = tx.rfind("\n", 0, p) + 1
    b = tx.find("\n", p)
    return tx[a:b if b != -1 else len(tx)]

def md_clean(s):
    """Strip markdown decoration so an archive line reads as a sentence."""
    s = s.replace("<!--", "").replace("-->", "")  # HTML comments, keep inner text
    s = re.sub(r"\{#[^}]*\}", "", s)          # {#anchor} ids
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)  # links -> link text
    s = re.sub(r"[*_`]+", "", s)              # emphasis / code spans
    s = re.sub(r"^\s*#+\s*", "", s)           # heading marks
    s = re.sub(r"^\s*[-*]\s+", "", s)         # list bullets
    return s.strip()


def md_prose(s):
    """Clean an archive line for PROSE display but keep the source's inline
    markdown: code spans and emphasis are meaning (`trap '' ERR`, `VERSION`,
    **important**), not decoration - stripping them turns code into broken
    prose. Only headings, links, anchors and comments are neutralized."""
    s = s.replace("<!--", "").replace("-->", "")
    s = re.sub(r"\{#[^}]*\}", "", s)
    s = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s)
    s = re.sub(r"^\s*#+\s*", "", s)
    s = re.sub(r"^\s*[-*]\s+", "", s)
    return s.strip()

def _wordtrim(s, n):
    """Trim s to at most n chars at a word boundary. A hard cut mid-phrase
    reads like corruption ("HIGH when a curated payload or takeover...")."""
    if len(s) <= n:
        return s
    cut = s[:n].rfind(" ")
    return (s[:cut] if cut > 40 else s[:n]).rstrip(" ,;") + "..."

def extra_ok(s):
    """An extra (a sentence cited from another file) must be a FINISHED
    sentence, not a fragment: it ends on terminal punctuation and is not an
    id-list line ("G001/G002/G003. Many unrelated packages sharing a" cites
    nothing and reads as broken)."""
    t = s.strip()
    if not t or not re.search(r"[.!?][\"')\]]*$", t):
        return False
    if len(re.findall(r"\b[A-Z]\d{2,}\b", t[:60])) > 2:
        return False
    return True

def title_beyond(ln, want):
    """True when a heading names the thing beyond its identifier: '### R104:
    Error Handling Suppressed' defines; a bare '### R104' is a cross-reference
    stub (measured on the trustsight rules: the stub in reference/rules/system.md
    outranked the real section in rules/integrity.md by document order)."""
    rest = md_clean(ln).lower()
    for w in want:
        rest = rest.replace(w, "")
    return len(rest.strip(" :-")) >= 3

def _file_header(ln):
    """The ingest's synthetic per-file header line ('### name (text)') is
    packaging, not a definition heading; it also ends its own 'section' at
    the first real heading, so it must never be the chosen heading."""
    return bool(re.match(r"^### .*\((?:text|code)\)\s*$", ln.strip()))


def best_line(tx, pos):
    """The line to quote for anchor positions: a heading line defines, a
    comment line is metadata, prose is the fallback. A TOC line is navigation -
    it is only ever the last resort when the anchors hit nothing else."""
    lns = [line_at(tx, p) for p in pos]
    cand = [ln for ln in lns if not _toc_line(ln)] or lns
    for ln in cand:
        if ln.lstrip().startswith("#") and not _file_header(ln):
            return ln
    for ln in cand:
        if not ln.lstrip().startswith("<!--") and not _file_header(ln):
            return ln
    return cand[0]

def anchor_line_scores(text, stems):
    """Lines carrying anchor stems, best first: (weight, distinct, -start, line).

    `best_line` answers "which line for these positions", and its caller
    passes the positions of EVERY anchor, so on a whole long document the
    first line that matches any anchor wins - a question about project B
    was answered with the first sentence about project A. Weight is
    inverse document frequency inside the span: a rare subject word
    outranks a word the span repeats everywhere.
    """
    if not stems:
        return []
    lines, df = {}, {}
    pairs = _rs_anchor_pairs(text, stems)
    if pairs is None:
        pairs = []
        for m in _ANCHOR_RX.finditer(text):
            st = token_stem(m.group(0))
            if st in stems:
                pairs.append((m.start(), st))
    for pos, st in pairs:
        a = text.rfind("\n", 0, pos) + 1
        b = text.find("\n", pos)
        b = len(text) if b < 0 else b
        lines.setdefault((a, b), set()).add(st)
        df[st] = df.get(st, 0) + 1
    out = []
    for (a, b), got in lines.items():
        weight = sum(1.0 / df[s] for s in got)
        out.append((weight, len(got), -a, text[a:b]))
    out.sort(reverse=True)
    return out


def best_anchor_line(text, stems):
    """The single best-scoring anchor line, or None."""
    ranked = anchor_line_scores(text, stems)
    return ranked[0][3] if ranked else None


def _whatis_section(tx, ln):
    """The heading's section: lines after ln until the next heading at the
    same or higher level - a section ends where the next one begins."""
    lines = tx.split("\n")
    i = lines.index(ln)
    lvl = len(ln) - len(ln.lstrip("#"))
    out = []
    for l2 in lines[i + 1:]:
        st = l2.lstrip()
        if st.startswith("#") and len(st) - len(st.lstrip("#")) <= lvl:
            break
        out.append(l2)
    return out


def _section_text(doc, spans, rid):
    """The section under the heading that defines rid, and its file. A heading
    must carry a title beyond the id (a separator or at least a non-stub
    remainder): anchor stubs ("### Q7 {#q7}") point at the definition, they
    are not one - the real heading elsewhere owns the section."""
    pat = re.compile(r"^#{1,6}\s+%s\b\s*[:\-]?\s*(.+)$" % re.escape(rid), re.M)
    fallback = None
    for s0, s1, hdr in spans:
        tx = doc[s0:s1]
        for m in pat.finditer(tx):
            ttl = re.sub(r"\s*\{#[^}]*\}", "", m.group(1)).strip()
            if not ttl or ttl.startswith(("and ", "or ", "vs ", "why ")):
                continue          # anchor stub or discussion heading
            if not re.search(r"^#{1,6}\s+%s\b\s*[:\-]" % re.escape(rid), m.group(0)):
                if fallback is None:
                    fallback = (m.group(0), tx, hdr)
                continue          # separator-less: keep as a last resort
            try:
                return "\n".join(_whatis_section(tx, m.group(0))), hdr
            except ValueError:
                continue
    if fallback is not None:
        ln, tx, hdr = fallback
        try:
            return "\n".join(_whatis_section(tx, ln)), hdr
        except ValueError:
            pass
    return None, None


def _explain_prose(section):
    """The definition paragraph of a section, for enumeration explanations:
    the first contiguous prose block (meta bullets, code, tables and
    headings are not prose), condensed to its first finished sentences."""
    para = []
    for l2 in section.split("\n"):
        st = l2.strip()
        if not st or st.startswith(("#", "```", "|", "[//", ">")):
            if para:
                break
            continue
        if re.match(r"^[-*]\s+\*\*", st):
            if para:
                break
            continue
        para.append(st)
    text = md_clean(" ".join(para))
    out = []
    for s in re.split(r"(?<=[.!?])\s+", text):
        s = s.strip()
        if not s or not extra_ok(s):
            continue      # fragments and id-lists explain nothing
        if re.match(r"(?:see|refer to)\b", s, re.I):
            continue      # a pointer to the definition elsewhere, not one
        out.append(s)
        if len(out) >= 3 or sum(len(x) for x in out) > 400:
            break
    text = " ".join(out)
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text



__all__ = ['DATE', 'DUR', 'EXPIRY', 'FILLER', 'HERE', 'MONEY', 'NAME', 'NUM', 'STOPQ', 'STRIP', 'TILE', 'TIME', 'YEARCTX', '_ARITH_OP', '_ID_TOKEN_RE', '_L', '_TOCLINE', '_TOCPAGE', '_arith_only', '_explain_prose', '_file_header', '_fold', '_has', '_match', '_search', '_section_text', '_toc_line', '_whatis_section', '_wordtrim', 'anchor_line_scores', 'anchor_matches', 'anchor_positions', 'anchor_stems', 'best_anchor_line', 'best_line', 'body_of', 'content_words', 'extra_ok', 'join_on_record', 'join_on_record_multi', 'line_at', 'md_clean', 'md_prose', 'qtype', 'ranked_spans', 'stem5', 'stemvocab', 'subject_words', 'title_beyond', 'token_stem']
