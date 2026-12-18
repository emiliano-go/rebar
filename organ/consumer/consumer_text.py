"""Text preparation for the consumer QA model: stems, anchors, markdown.

Split out of consumer_extract.py so each file stays reviewable; the
extract module imports these names back, so `consumer_extract.X` paths
used by benches and suites are unchanged.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebar_lang as lang

TILE = 1024
try:
    from .bench_data import BENCH, SPANS, doc  # noqa: F401
except ImportError:  # loaded flat (script mode)
    from bench_data import BENCH, SPANS, doc  # noqa: F401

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


def stem5(w):
    """Light stem then 5-byte prefix: 'meeting'->'meet', 'charging'->'charg',
    'delivery'->'deliv'. Applied at WORD level on BOTH sides, so 'book' does NOT match
    'booklet' - the raw substring anchor manufactured a false conflict (corpus-2: the vet
    card's 'vaccination booklet' matched the book-club question's 'book' and its date
    18/12/26 clashed with the real answer 09/12/26)."""
    w = _VERB_BASE.get(w.lower(), w.lower())
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[:-len(suf)]
            break
    return w[:5] if len(w) > 5 else w

_ID_TOKEN_RE = re.compile(r"^[a-z]+[0-9][a-z0-9]*$")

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

def anchor_positions(text, stems):
    """Byte positions of the tokens whose stem is one of the anchor stems."""
    if not stems:
        return []
    return [m.start() for m in re.finditer(r"[A-Za-z]+[0-9][A-Za-z0-9]*"
                                          r"|[A-Za-z]{2,}", text)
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
        sv = {token_stem(m.group(0)) for m in
              re.finditer(r"[A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z]{2,}",
                          ctx["doc"].decode("latin-1"))}
        ctx["_stemvocab"] = sv
    return sv

JOIN_WINDOW = 4096
"""Byte cap on the unit a JOIN is attested in. A span larger than this is a
file, not one semantic unit: measured 07/12/26 on the fastapi archive, the
question 'what is the capital of france' passed the join via @francisbergin
plus a lone 'capitalize' half a megabyte apart inside the 747KB
release-notes.md, and was answered with an uppercase-tutorial citation.
Spans at or under the cap (the median span is 4096B, the delivery-date
emails included) are never split, so every measured join case is unchanged;
only file-scale spans get windowed."""


def spanstems(ctx):
    """Per-span stem sets, computed once per corpus and cached on ctx.

    The span (document/file) is the semantic unit a JOIN is attested in:
    'server maintenance window' is on record only if some one document says
    all three. Spans above JOIN_WINDOW split into aligned sub-spans: a
    relationship is words that appear TOGETHER, and half a megabyte of
    release notes is not together."""
    ss = ctx.get("_spanstems")
    if ss is None:
        ss = []
        for s0, s1, _ in ctx["spans"]:
            if s1 - s0 <= JOIN_WINDOW:
                chunks = [(s0, s1)]
            else:
                chunks = [(w, min(w + JOIN_WINDOW, s1))
                          for w in range(s0, s1, JOIN_WINDOW)]
            for c0, c1 in chunks:
                ss.append({stem5(m.group(0))
                           for m in re.finditer(r"[A-Za-z]{2,}",
                                                ctx["doc"][c0:c1].decode("latin-1"))})
        ctx["_spanstems"] = ss
    return ss

def _stem_same(a, b):
    """Two stems name the same word when they differ only by a trailing e.

    stem5 truncates to five bytes after one suffix strip, and the strip is
    asymmetric on a word whose base ends in e: 'leaves' loses 'es' ('leav')
    while 'leave' is already five bytes and keeps its e. Both sides are the
    same word, so a JOIN must not fail on that difference alone.
    """
    if a == b:
        return True
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= 4 and long_ == short + "e"


def _stem_variants(s):
    """The span stems t with _stem_same(s, t): s itself, s+'e', or s minus e.

    Exact restatement of _stem_same for one side of the pair, so a join is a
    few set intersections instead of len(ss) Python calls per subject stem.
    """
    v = {s}
    if len(s) >= 4:
        v.add(s + "e")
    if s.endswith("e") and len(s) - 1 >= 4:
        v.add(s[:-1])
    return v


def _stems_join_variants(variants, ss):
    return all(not v.isdisjoint(ss) for v in variants)


def _stems_join(stems, ss):
    return _stems_join_variants([_stem_variants(s) for s in stems], ss)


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
    if rust is not None:
        try:
            if rust.join_on_record(stems):
                return True
        except Exception:
            pass
        headers = ctx.get("rust_headers") if isinstance(ctx, dict) else None
        if headers is not None and hasattr(rust, "join_on_record_spans"):
            # The body-only verdict above is trusted when it fires (as it
            # always was); a False is exact-stem only, so ask the span join,
            # which applies this function's own rule (header line included,
            # windows aligned to the span start) over the same scope. Its
            # verdict is final: no Python re-scan, no cold stem build.
            cache = ctx.setdefault("_join_spans_cache", {}) if isinstance(ctx, dict) else None
            key = tuple(sorted(stems))
            if cache is not None and key in cache:
                return cache[key]
            try:
                verdict = rust.join_on_record_spans(stems, headers,
                                                    ctx.get("rust_doc_ids"))
            except Exception:
                verdict = None
            if verdict is not None:
                if cache is not None:
                    cache[key] = verdict
                return verdict
    variants = [_stem_variants(s) for s in stems]
    return any(_stems_join_variants(variants, ss) for ss in spanstems(ctx))

# The install's language, loaded once at import. A code that is not shipped raises
# here rather than answering in English, so a mistyped setting fails where it is read.
_L = lang.load()


def _has(text, marks):
    """True when any of the language's marker phrases appears in the question."""
    return any(m in text for m in marks)


def _match(text, patterns):
    """True when any pattern matches at the start of the question."""
    return any(re.match(p, text) for p in patterns)


def _search(text, patterns):
    """True when any pattern appears anywhere in the question."""
    return any(re.search(p, text) for p in patterns)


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
    if re.search(r"\bhow many times\b|\bnumber of times\b|\bhow often\b"
                 r"|\btimes did\b|\bmentions? of\b", ql):
        return "count"
    if re.search(r"\b(first|earliest|oldest|earlier|last|latest|newest|later|most recent)\b", ql) \
            and re.search(r"^\s*(which|what)\b", ql):
        return "choice"
    # interrogative priority: a "when" question is asking for a time, and must not be
    # rerouted by a content keyword. Measured (battery C): "When is the plumber charge?"
    # answered the price - a type mismatch. Money questions never contain "when".
    if _has(ql, _L.DATE):
        return "date"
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
    # "where is X" is a definition lookup over personal notes, not a second
    # question type: the sentence that names X is the sentence that says where it
    # is. It used to fall through to "unknown question type", so the most natural
    # way to ask about a cupboard got a refusal. Time questions are still caught
    # above (a "when" question owns its interrogative) and a named document is
    # still a doc question, so this arm only catches what nothing else claimed.
    if _match(ql, _L.WHATIS):
        return "whatis"
    if _search(ql, _L.DIAGRAM_LATE) or re.match(_L.DRAW, ql):
        return "diagram"
    return "unknown"

# The document context window is a harness budget, but the organ is a layer
# below the harness and may not import it (see the layering gate). So the
# budget arrives as data: the caller puts it on ctx, the deployment may set
# the environment, and the default below is the smallest honest fallback.
# 16k bytes = 16k tokens in this byte-level model, the small-machine default.
DOCUMENT_CONTEXT_DEFAULT = 16384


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
    REBAR_DOC_CONTEXT_WINDOW, then the 16k fallback.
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
    return _document_budget(ctx)


def ranked_spans(query, L, ctx, k=10):
    """Retrieve sections from the Rust organ (the only retrieval path).

    ctx["rust"] is a RustOrgan over the persistent archive built by
    ingest_files; L is accepted for signature compatibility and ignored.
    Hits are re-wrapped in the Python span shape ("### name (text)"
    header line inside the text, filename as the header) so downstream
    body_of/_file_header handling is unchanged. Search is scoped to
    this ctx's documents (ctx["rust_doc_ids"]). No Rust organ (or any
    Rust failure) means abstention: there is no Python fallback index.

    The document context window bounds what comes back: hits are admitted
    until their characters are spent, the first is always admitted, and the
    rest are counted. The report is written to ``ctx["document_context"]``
    so a caller can say "I read 12 of 20 sections" instead of implying it
    read everything the organ found.
    """
    rust = ctx.get("rust") if isinstance(ctx, dict) else None
    if rust is None:
        return []
    try:
        k = min(int(k), _retrieval_limit(ctx))
        budget = _document_budget(ctx)
        filemap = ctx.get("rust_filemap") or {}
        doc_ids = ctx.get("rust_doc_ids")
        pkg = None
        if (os.environ.get("REBAR_CONTEXT_PACKAGE", "1") != "0"
                and hasattr(rust, "context_package")):
            budget = doc_context_budget(ctx)
            pkg = rust.context_package(query, k=k, doc_ids=doc_ids,
                                       budget=budget, intent="ranked_spans")
        if pkg is not None:
            ctx["_context_package"] = pkg
            return [("### %s (text)\n" % filemap.get(e.get("doc_id"), e.get("doc_id"))
                     + e.get("excerpt", ""),
                     filemap.get(e.get("doc_id"), e.get("doc_id")))
                    for e in (pkg.get("evidence") or [])]
        out = []
        for h in rust.search_hits(query, k=k, doc_ids=doc_ids):
            fname = filemap.get(h["doc_id"], h["doc_id"])
            out.append(("### %s (text)\n" % fname + h["text"], fname))
        kept, used, dropped = _admit(out, budget)
        if isinstance(ctx, dict):
            ctx["document_context"] = {
                "budget": budget, "used": used, "kept": len(kept),
                "found": len(out), "dropped": dropped,
                "unit": "tokens/bytes (one byte per token)"}
        return kept
    except Exception:
        return []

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



__all__ = ['DATE', 'DUR', 'EXPIRY', 'FILLER', 'HERE', 'JOIN_WINDOW', 'MONEY', 'NAME', 'NUM', 'STOPQ', 'STRIP', 'TILE', 'TIME', 'YEARCTX', '_ARITH_OP', '_ID_TOKEN_RE', '_L', '_TOCLINE', '_TOCPAGE', '_arith_only', '_explain_prose', '_file_header', '_fold', '_has', '_match', '_search', '_section_text', '_toc_line', '_whatis_section', '_wordtrim', 'anchor_positions', 'anchor_stems', 'best_line', 'body_of', 'content_words', 'extra_ok', 'join_on_record', 'line_at', 'md_clean', 'md_prose', 'qtype', 'ranked_spans', 'spanstems', 'stem5', 'stemvocab', 'subject_words', 'title_beyond', 'token_stem']
