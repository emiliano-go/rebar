"""E1c: typed extraction for consumer questions, measured against consumer_bench. v5.

v4 held-out lesson (consumer_fresh.py, second archive, prototype untouched): 2/10 ok, 0 wrong,
8 safe gaps. The gaps decompose into four measured classes:
- the ANCHOR TABLE was corpus-1 knowledge ('flight', 'insurance', 'book club' were absent), so
  v5 derives the anchor from the QUESTION's own subject words via 5-byte stem prefixes
  (delivery -> deliv, matching 'deliver' and 'delivery') instead of a lookup table;
- question-document vocabulary differs ('appointment' vs 'check-up', 'meeting' vs 'meets');
  the stem-prefix anchor plus OR over subject words covers the surviving cases;
- the ROUTER keywords were too narrow ('cost', 'spend...total', 'which file talks about');
- the verify CLAIM SHAPE was hardcoded to 'the warranty covers'; v5 splits generic claims
  after ':' and checks each verbatim against the retrieved text.

Other v5 changes, each fixing a measured corpus-2 gap:
- date and conflict are ONE type: dates are gathered across all anchor-matching documents, one
  value -> answer, several -> conflict report (a moved flight is a conflict, not a top-span pick);
- closest(): each anchor match contributes its NEAREST date only - a document mentioning
  'runs out on X, decision by Y' answers X, not a conflict between X and Y;
- money/sum anchor on the FULL text (headers included): the topic word can live in the header
  ('pharmacy note') while the fact lives in the body; dates stay body-only (header dates are
  note-timestamps, not facts);
- expire falls back to a stated expiry ('expires on 22/08/27') when no start+duration exists.

Protocol: corpus-1 must stay 9/9 (regression); corpus-2 is the set the fixes were designed
AFTER, so it measures fix-of-known-gaps; a third archive (consumer_third.py) is the
generalization check - authored with knowledge of the machinery, so it validates consistency
and content transfer, not phrasing independence.
"""
import math, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
from lexical_index import LexicalIndex

TILE = 1024
src = open(os.path.join(HERE, "consumer_bench.py")).read()
ns = {"TILE": TILE, "re": re, "np": np}
exec(src[src.index("DOCS = ["):src.index("L = LexicalIndex")], ns)
doc, BENCH, SPANS = ns["doc"], ns["BENCH"], ns["SPANS"]

DATE = re.compile(r"\b(\d{2}/\d{2}/\d{2})\b")
# Bare years only count as dates inside a year context ('proved by Cauchy in 1823',
# 'edicion 2011'): math books are full of 4-digit numbers that are not years
# (problem numbers, constants), so the context word is required, not optional.
YEARCTX = re.compile(r"\b(?:in|en|el|a[nñ]o|year|since|edition|edici[oó]n|"
                     r"published|publicado)\s+(1[5-9]\d{2}|20[0-2]\d)\b", re.I)
TIME = re.compile(r"\bat (\d{2}:\d{2})")
MONEY = re.compile(r"(\d[\d,]*) dollars")
DUR = re.compile(r"(one|two|three|four|five|six|seven|eight|nine|ten|\d+)[- ]year")
NAME = re.compile(r"(?:named|name is|is called|Dr\.?)\s+([A-Z][a-z]+)")
EXPIRY = re.compile(r"expir\w*\s*(?:on|:)?\s*(\d{2}/\d{2}/\d{2})", re.I)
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
    words: an empty anchor would abstain on a question the corpus can answer."""
    cw = content_words(q)
    subj = [w for w in cw if w not in STRIP]
    return subj or cw

def stem5(w):
    """Light stem then 5-byte prefix: 'meeting'->'meet', 'charging'->'charg',
    'delivery'->'deliv'. Applied at WORD level on BOTH sides, so 'book' does NOT match
    'booklet' - the raw substring anchor manufactured a false conflict (corpus-2: the vet
    card's 'vaccination booklet' matched the book-club question's 'book' and its date
    18/12/26 clashed with the real answer 09/12/26)."""
    w = w.lower()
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
    return any(stems <= ss for ss in spanstems(ctx))

def qtype(q):
    ql = q.lower()
    if ("find the document" in ql or "which file" in ql or "talks about" in ql
            or "cual documento" in ql or "que documento" in ql
            or "habla de" in ql or "hablan de" in ql):
        return "doc"
    if ("supported" in ql or "which of these" in ql
            # "is it true that X" is the natural codebase verify phrasing
            # (measured: all four repo verify questions abstained on it)
            or ql.startswith("is it true") or "is it true that" in ql):
        return "verify"
    if "changed between" in ql or "difference between" in ql:
        return "diff"
    if "expire" in ql:
        return "expire"
    # interrogative priority: a "when" question is asking for a time, and must not be
    # rerouted by a content keyword. Measured (battery C): "When is the plumber charge?"
    # answered the price - a type mismatch. Money questions never contain "when".
    if "when" in ql or "what date" in ql or "cuando" in ql or "que fecha" in ql:
        return "date"
    if ("how much" in ql or "charge" in ql or "cost" in ql or "spend" in ql
            or "cuanto" in ql or "cuanta" in ql):
        return "sum" if "total" in ql else "money"
    if "name of" in ql or "el nombre de" in ql or "quien" in ql or "quienes" in ql:
        return "name"
    if "when" in ql or "appointment" in ql or "meeting" in ql or "date" in ql:
        return "date"
    # definition lookup LAST: every specialised type above owns its interrogatives
    # ("what is the delivery date" stays date, "what is the plumber charge" stays
    # money, "what is the name of my vet" stays name); only unmatched "what/who
    # is/are" questions land here.
    # an architecture question is a diagram request whatever verb carries it
    # ("draft me the architecture", "sketch the architecture of X"): the
    # noun names the deliverable, not the verb - and it outranks the whatis
    # definition lookup, which would answer with a prose fragment instead
    if re.search(r"\barchitect\w*\b", ql) or re.search(r"\bblueprints?\b", ql):
        return "diagram"
    # "where is X" is a definition lookup over personal notes, not a second
    # question type: the sentence that names X is the sentence that says where it
    # is. It used to fall through to "unknown question type", so the most natural
    # way to ask about a cupboard got a refusal. Time questions are still caught
    # above (a "when" question owns its interrogative) and a named document is
    # still a doc question, so this arm only catches what nothing else claimed.
    if re.match(r"\s*(?:what|who)\s+(?:is|are)\b", ql) \
            or re.match(r"\s*where\s+(?:is|are|was|were)\b", ql) \
            or re.match(r"\s*(?:que|quien(?:es)?)\s+(?:es|son)\b", ql) \
            or re.match(r"\s*donde\s+(?:esta|estan)\b", ql) \
            or re.match(r"\s*como\s+se\b", ql) \
            or re.match(r"\s*(?:explain|describe)\b", ql) \
            or re.match(r"\s*tell\s+me\s+(?:more\s+)?about\b", ql):
        return "whatis"
    if re.search(r"\b(?:diagram|timeline|visuali[sz]e|flowchart)\b", ql) \
            or re.search(r"\b(?:chart|graph)\b", ql) \
            or re.match(r"\s*draw\b", ql):
        return "diagram"
    return "unknown"

def ranked_spans(query, L, ctx, k=10):
    """Retrieve tiles, fold them into their documents, rank documents by best tile rank.

    ctx carries the corpus (doc, tile, spans) so the same answering machinery can run on
    any archive; the caller builds ctx for its corpus.
    """
    doc, TILE, SPANS = ctx["doc"], ctx["tile"], ctx["spans"]
    res = L.search(query, k=k)
    rank_of = {t: r for r, (t, _) in enumerate(res)}
    out = []
    for s0, s1, hdr in SPANS:
        tiles = range(s0 // TILE, max(s0 // TILE + 1, math.ceil(s1 / TILE)))
        best = min((rank_of.get(t, 999) for t in tiles), default=999)
        if best < 999:
            out.append((best, s0, s1, hdr))
    out.sort()
    return [(doc[s0:s1].decode("latin-1"), hdr) for _, s0, s1, hdr in out]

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


def _sentences(text):
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if p.strip()]


def _sent_with(chunks, want):
    """First complete sentence (<= 240 chars) naming any variant of the term
    (h59 and h059 are the same rule); hard-wrapped lines are joined first."""
    for s in _sentences(" ".join(chunks).replace("`", "")):
        if any(w in s.lower() for w in want):
            return s if len(s) <= 240 else None
    return None


def defined_in(d, ctx, ident):
    """True when some span defines ident with a heading line. The ask-back CTA
    promises an answer, so it must only point at terms that have one."""
    low = ident.lower()
    for s0, s1, _h in ctx["spans"]:
        for ln in d[s0:s1].split("\n"):
            st = ln.lstrip()
            if st.startswith("#") and not _file_header(st) and low in st.lower():
                return True
    return False


_DISP_VERB = re.compile(r"\b(?:remov\w*|retir\w*|reserv\w*|renam\w*|replac\w*|"
                        r"supersed\w*|skipp\w*|dropp\w*|drops\b|discontinu\w*|deprecat\w*|"
                        r"merg\w*)\b", re.I)


def _row_cells(st):
    return [c.strip(" `*") for c in st.strip().strip("|").split("|")]


def _table_roles(lines, i):
    """Column roles from the header of the table containing data row i.
    Only a header that names 'old' and 'new' columns (a rename mapping)
    produces roles; anything else is not a mapping table."""
    j = i - 1
    while j >= 0 and lines[j].strip().startswith("|"):
        j -= 1
    if j + 1 >= i - 1:
        return []
    roles = [c.lower() for c in _row_cells(lines[j + 1])]
    return roles if "old" in roles and "new" in roles else []


def disposition_answer(d, ctx, want, idents):
    """What the archive says happened to a term with no definition page: a
    rename row in an Old->New mapping table, or a prose sentence pairing the
    term with a disposition verb (removed, retired, reserved, skipped,
    replaced, deprecated...). Returns (value, span, cta_ident) or None when
    the archive genuinely says nothing about the term."""
    for s0, s1, hdr in ctx["spans"]:
        tx = d[s0:s1]
        lines = tx.split("\n")
        for i, ln in enumerate(lines):
            st = ln.strip()
            if not any(w in st.lower() for w in want):
                continue
            if st.startswith("|"):
                roles = _table_roles(lines, i)
                cells = _row_cells(st)
                for j, c in enumerate(cells):
                    if c.lower() not in want or j >= len(roles):
                        continue
                    if roles[j] == "old" and j + 1 < len(cells) \
                            and roles[j + 1] == "new":
                        return ("%s has no definition page in the archive - "
                                "it was renamed to %s."
                                % (", ".join(idents), cells[j + 1]),
                                (tx, hdr), cells[j + 1])
                    if roles[j] == "new" and j > 0 and roles[j - 1] == "old":
                        return ("%s has no definition page in the archive - "
                                "it is the new id for %s."
                                % (", ".join(idents), cells[j - 1]),
                                (tx, hdr), cells[j - 1])
                continue
            c = md_clean(st).strip()
            if _file_header(st) or c.lower().startswith("see "):
                continue
            for s in _sentences(c.replace("`", "")):
                low = s.lower()
                if any(w in low for w in want) and _DISP_VERB.search(s):
                    return ("%s has no definition page in the archive - %s"
                            % (", ".join(idents), s), (tx, hdr), None)
    return None


def ident_sentence(tx, want):
    """First prose sentence in tx that names any variant of the term; None
    when the only mentions are tables, headings, code, comments, emoji lines
    or See-stubs - those are not explanatory claims about the term."""
    fence = False
    para = []
    skip_wrap = False      # a wrapped bullet's continuation is a fragment
    for ln in tx.split("\n"):
        st = ln.strip()
        if st.startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        if not st:
            if para:
                s = _sent_with(para, want)
                if s:
                    return s
                para = []
            skip_wrap = False
            continue
        if st.startswith(("#", "|", "<!--")) or any(ord(c) >= 0x2000 for c in st):
            continue
        if _file_header(st):
            continue
        if len(re.findall(r"\b[A-Z]\d{2,}\b", st[:60])) > 2:
            continue          # an id-list line is an index, not prose: citing
                              # it as a definition answers with a table row
        c = md_prose(st).strip()
        if c.lower().startswith("see "):
            continue
        if st.startswith(("-", "*", ">")):
            s = _sent_with([c], want)      # a bullet is its own paragraph
            if s:
                return s
            skip_wrap = st[0] in "-*"
            continue
        if skip_wrap:
            skip_wrap = False
            continue
        if any(w in st.lower() for w in want):
            para.append(c)
        elif para and not re.search(r"[.!?][\"')\]]*$", para[-1].rstrip()):
            # the sentence wraps onto this line ("...reads history and" /
            # "keeps the count"): keep it whole or the extra cites a fragment
            para.append(c)
    return _sent_with(para, want) if para else None


def whatis_text(tx, ln, hdr=None, depth=False):
    """Condensed definition paragraph for a term. The heading names the term;
    the section under it is condensed into one paragraph: its metadata bullets
    (severity, category, pattern) as a compact clause, then the defining
    sentence plus the sentences that carry use/purpose information. Code
    fences, tables, emoji markers and other headings stay out of prose."""
    head = md_clean(ln)
    if not ln.lstrip().startswith("#"):
        # a prose hit, not a section: trim to a sentence boundary (a 300-char
        # axe through the middle reads like corruption) and title it with the
        # file it came from
        stub = head[:400]
        cut = stub.rfind(". ")
        if cut > 120:
            stub = stub[:cut + 1]
        elif not stub.endswith("."):
            stub = stub.rstrip(" .") + "..."
        if hdr:
            stub = "**%s**\n\n%s" % (hdr, stub)
        return stub
    # the ingest file header ("### name (text)") is packaging, not a definition:
    # the section is still the file, but the paragraph opens on content, not
    # on the filename
    file_header = re.match(r"^### .*\((?:text|code)\)\s*$", ln.strip())
    meta, prose, fence = [], [], False
    # a wrapped bullet continues on the next line without its marker; that
    # continuation is a fragment ("surface a person must read"), not prose
    skip_wrap = False
    for l2 in _whatis_section(tx, ln):
        st = l2.strip()
        if st.startswith("```"):
            fence = not fence
            continue
        if fence or st.startswith("|"):
            continue
        if not st:
            skip_wrap = False             # a blank line ends the bullet
            continue
        if st.startswith("<!--") or st.startswith("-->"):
            continue                       # comment lines are metadata, not prose
        if any(ord(c) >= 0x2000 for c in st):
            continue                       # emoji flag/mark lines are examples, not prose
        m = re.match(r"^[-*]\s+\*\*([^*:]{2,20}):\*\*\s*(.+)$", st)
        if m:
            v = md_prose(m.group(2)).strip(" .")
            if len(v) > 200:              # Conditions are long; 70 cut them mid-clause
                v = _wordtrim(v, 200)
            meta.append((m.group(1).strip(), v))
            skip_wrap = True
            continue
        if st.startswith(("-", "*", ">", "#")):
            skip_wrap = st[0] in "-*"
            continue
        if skip_wrap:
            skip_wrap = False
            continue
        skip_wrap = False
        prose.append(st)
    keep = []
    # code spans survive the sentence split: park the backticks on a control
    # char so a `.` inside code never cuts a sentence, then restore them
    for s in _sentences(" ".join(prose).replace("`", "\x01")):
        s = s.replace("\x01", "`")
        if len(re.findall(r"\b[A-Z]\d{2,}\b", s[:60])) > 2:
            continue             # an id-list sentence is an index row, not a
                                 # definition; the next real sentence is the one
        low = s.lower()
        if len(keep) < (6 if depth else 2):
            keep.append(s)                 # the opening sentences are the definition
        elif not depth and len(keep) < 3 and re.search(
                r"\b(use[sd]?|using|example|when|because|must|should|purpose)\b", low):
            keep.append(s)
        if sum(len(x) for x in keep) > (1400 if depth else 420):
            break
    # markdown output: a bold title line, an italic meta line, the definition
    # paragraph, then Pattern/Condition as bullets - a raw regex in flowing
    # prose is unreadable, in `backticks` it is the clearest thing on the page
    mi = dict(meta)
    sev = mi.get("Severity", "").strip()
    m0 = re.match(r"([A-Za-z]+)", sev)
    sevv = (m0.group(1) if m0 else sev).strip()
    # the weight parens may carry qualifiers ("(weight 0 on members)") - the
    # number is the weight, the rest stays with the severity it qualifies
    wtm = re.search(r"\(weight (\d+)[^)]*\)", sev)
    wt = wtm.group(1) if wtm else None
    # anything beyond "WORD (weight N ...)" is a conditional escalation
    # ("MEDIUM (weight 0 on members); HIGH when a takeover happens"): keep it
    # whole in one segment - truncating it and gluing on "severity" produced
    # "HIGH when a curated payload or takeover... severity"
    tail = sev[m0.end():] if m0 else ""
    cond = re.sub(r"\(\s*weight \d+[^)]*\)", "", tail).strip(" ;.,")
    parts = []
    if file_header and hdr:
        parts.append("**%s**" % hdr)   # the section is the whole file: its name is the title
    elif not file_header:
        parts.append("**%s**" % head.rstrip(" ."))
    metas = []
    mv = lambda v: v.replace("`", "").replace("*", "").strip()
    if mi.get("Category") and sevv and not cond:
        metas.append("%s rule" % mv(mi["Category"]))
        metas.append("%s severity" % mv(sevv))
        if wt:
            metas.append("weight %s" % wt)
    elif sevv:
        if mi.get("Category"):
            metas.append("%s rule" % mv(mi["Category"]))
        metas.append(_wordtrim("severity: " + sev, 120))
    elif mi.get("Category"):
        metas.append(mv(mi["Category"]))
    other = [(k, v) for k, v in meta
             if k not in ("Severity", "Category", "Pattern", "Condition",
                          "Description", "Note", "Notes")]
    for kv in other[:3]:
        metas.append(_wordtrim("%s: %s" % (kv[0], mv(kv[1])), 90))
    if hdr and not file_header:
        metas.insert(0, "from %s" % hdr)   # cite the defining file up front
    if metas:
        parts.append("*%s*" % " · ".join(metas))
    if keep:
        # dangling verb-initial fragments ("Must come before R099...") become
        # sentences wherever they sit in the paragraph, not only up front
        out_s = []
        for s in keep:
            if re.match(r"^(Must|Should|Cannot)\b", s):
                s = "It " + s[0].lower() + s[1:]
            out_s.append(s)
        k0 = out_s[0]
        mv = re.match(r"^([A-Z][a-z]+es)\b", k0)
        if mv and mv.group(1) not in ("These", "Those", "Sometimes"):
            k0 = "It " + k0[0].lower() + k0[1:]
        out_s[0] = k0
        para = " ".join(out_s)
        if para and para[0].islower():
            para = para[0].upper() + para[1:]
        if len(para) > 520:                # trim to a sentence boundary, not mid-word
            cut = para[:520].rfind(". ")
            para = (para[:cut].rstrip(" .") + ".") if cut > 200 else para[:520].rstrip() + "..."
        parts.append(para)
    bullets = []
    if mi.get("Pattern"):
        bullets.append("- **Pattern:** `%s`" % mi["Pattern"].replace("`", ""))
    if mi.get("Condition"):
        bullets.append("- **Fires when:** %s" % mi["Condition"])
    # a Description is prose, not a meta clause: crammed into the italic line
    # it truncated mid-sentence ("A unit staged...") - it reads as its own line
    if mi.get("Description"):
        bullets.append("- **Description:** %s" % _wordtrim(mi["Description"], 220))
    if mi.get("Note") or mi.get("Notes"):
        bullets.append("- **Note:** %s" % _wordtrim(mi.get("Note") or mi.get("Notes"),
                                                   220))
    if bullets:
        parts.append("\n".join(bullets))
    return "\n\n".join(parts).strip()

def near(text, pat, positions, radius=140):
    return [m.group(1) for m in pat.finditer(text)
            if any(p - radius <= m.start() <= p + radius for p in positions)]

def closest(text, pat, positions, radius=140):
    """Per anchor match, the nearest pattern hit only: 'runs out on X, decision by Y'
    answers X, instead of manufacturing a conflict between X and Y."""
    out = []
    for p in positions:
        best, bd = None, 10 ** 9
        for m in pat.finditer(text):
            if p - radius <= m.start() <= p + radius:
                d = abs(m.start() - p)
                if d < bd:
                    bd, best = d, m.group(1)
        if best:
            out.append(best)
    return out

def numbers_in(text):
    """(value, following-word) for every number - digit runs or the NUM word map (one..ten).
    The following word carries the unit in the answer ('3 -> 5 weeks')."""
    out = []
    for m in re.finditer(r"\d+|[A-Za-z]+", text):
        t = m.group(0)
        if t.isdigit():
            val = int(t)
        elif t.lower() in NUM:
            val = NUM[t.lower()]
        else:
            continue
        nxt = re.search(r"[A-Za-z]+", text[m.end():m.end() + 15])
        out.append((val, nxt.group(0).lower() if nxt else ""))
    return out

# question-input repair before anything else touches the text: collapse stray
# whitespace, glue "R 104"/"R-104"/"R.104" into R104 (the ident machinery needs
# the digits attached to the prefix), and fix the common question-word typos.
# Question typos land here, not in the archive: the archive stays byte-honest.
TYPO_Q = {
    "waht": "what", "whcih": "which", "hwen": "when",
    "wahts": "what is", "whats": "what is", "whens": "when is",
    "whos": "who is", "hows": "how is", "wheres": "where is",
}


_LIST_RE = re.compile(r"\b(?:list|show|enumerate|explain|describe|tell me about)\b"
                      r"[^.?!]*?\b(?:all|every)\b\s+"
                      r"(?:the\s+|me\s+)?([a-z0-9 *-]+?)\s*\??$", re.I)
_WHICH_RE = re.compile(r"\b(?:which|what)\s+([a-z0-9 *-]+?)\s+"
                       r"(?:are there|exist|do we have|do you have)\b", re.I)
_WHATARE_RE = re.compile(r"\bwhat\s+are\s+(?:the\s+|all\s+|our\s+)?"
                         r"([a-z0-9 *-]+?)\s*\??$", re.I)
# a singular what-is over an id family is still the roster: "what is the
# G series" names a family, not one subject - the whatis branch would hunt
# a defining line for "g series" that no archive states
_WHATIS_FAM_RE = re.compile(r"\bwhat\s+is\s+(?:the\s+|all\s+|our\s+)?"
                            r"([a-z0-9 *-]+?)\s*\??$", re.I)
_HOWFAM_RE = re.compile(r"\bhow\s+(?:do|does|did)\s+(?:the\s+|all\s+|our\s+)?"
                        r"([a-z0-9 *-]+?)\s+(?:work|works|operat\w*|"
                        r"functio\w*)\b\s*\??$", re.I)
_HOWMANY_RE = re.compile(r"\bhow\s+many\s+([a-z0-9 *-]+?)\s*\??$", re.I)
_EXPLAIN_RE = re.compile(r"\b(?:explain|describ\w*|with\s+(?:an\s+|their\s+)?expl\w*)\b",
                         re.I)
_TAIL_RE = re.compile(r"\s*\b(?:are there|is there|exist|do we have|do you have|"
                      r"with\s+(?:an\s+|their\s+)?expl\w*|in detail|please|"
                      r"now|exactly)\b.*$", re.I)
_KIND = re.compile(r"(rules?|findings?|checks?|gates?|policies|controls?|"
                   r"requirements?|thresholds?|categories)")
_FAM = re.compile(r"\b([a-z])[\s-]*(?:series|class|family|group)\b|"
                  r"\b([a-z])\s+(?:rules?|findings?|checks?|gates?)\b|"
                  r"\b([a-z])(?:\d{1,4}|xx+)\b")


def q_list(q):
    """An enumeration question: 'list me all R series rules', 'which rules
    exist', 'explain to me all g rules', 'how many R rules are there'.
    Returns (family_letter_or_None, subject, explain, count) for a list
    request, None otherwise. The subject must name an id family (a letter
    series, 'R1xx', 'R rules') or a plural kind word - 'show the shopping
    list' names neither and stays with the tool layer."""
    explain = bool(_EXPLAIN_RE.search(q))
    count = False
    m = _LIST_RE.search(q) or _WHICH_RE.search(q) or _WHATARE_RE.search(q)
    if not m:
        m2 = _HOWMANY_RE.search(q)
        if m2 is not None:
            m, count = m2, True
        else:
            # the family shapes: a singular what-is over a family, or a
            # how-works plural - both name the roster, not one subject
            m3 = _WHATIS_FAM_RE.search(q) or _HOWFAM_RE.search(q)
            if m3 is None:
                return None
            subj3 = _TAIL_RE.sub("", m3.group(1).strip().lower()).strip()
            # only a SERIES WORD names the roster ("the g series"); an id-
            # shaped subject ("h017", "g15") is one component - the whatis
            # branch owns it
            if not re.match(r"^[a-z][\s-]*(?:series|class|family|group)s?"
                            r"\s*$", subj3):
                return None
            fam3 = _FAM.search(subj3)
            if not fam3:
                return None
            letter3 = (fam3.group(1) or fam3.group(2)
                       or fam3.group(3)).upper()
            # "how do X work" asks for the mechanism: the explained roster
            return (letter3, subj3, _HOWFAM_RE.search(q) is not None, False)
    if m is None:
        return None
    subj = _TAIL_RE.sub("", m.group(1).strip().lower()).strip()
    fam = _FAM.search(subj)
    if not fam:
        if not _KIND.search(subj):
            return None
        return (None, subj, explain, count)
    return ((fam.group(1) or fam.group(2) or fam.group(3)).upper(), subj,
            explain, count)


def _kind_noun(subj):
    m = _KIND.search(subj)
    return m.group(1) if m else "ids"


def _known_ids_hint(q, d, spans):
    """When the question names something id-shaped that the archive does
    not define, the ids it DOES define are the honest next offer: a real
    roster of what exists, never a guess at what was meant."""
    m = re.search(r"\b([A-Za-z])[\s¿?*#.,;-]*\??\s*$", q.strip())
    if not m:
        return None
    letter = m.group(1).upper()
    ids = set()
    for s0, s1, _h in spans:
        for hm in re.finditer(r"^#{1,6}\s+(%s0*\d{1,3})\b" % re.escape(letter),
                              d[s0:s1], re.M):
            ids.add(hm.group(1))
    if len(ids) < 2:
        return None
    return ("known %s-ids: %s - ask about one of those"
            % (letter, ", ".join(sorted(ids)[:12])))


def resolve_bare_number(q, ctx):
    """'explain rule 116' - a bare number after a kind word. When exactly one
    id family in the archive owns those digits the question is rewritten to
    that ident before the gates run (the kind word must never become a stem:
    the subject_words fallback reintroduces stripped structure words); several
    families is a question back, none is an honest refusal."""
    kn = re.search(r"\b(?:rules?|findings?|gates?|checks?|items?)\s+(\d{1,4})\b",
                   q.lower())
    if not kn or re.search(r"\b[A-Za-z]\d{1,4}\b", q):
        return q, None          # no bare number, or an ident is already named
    num = kn.group(1)
    d = ctx["doc"].decode("latin-1")
    fam = set()
    for s0, s1, _h in ctx["spans"]:
        for m2 in re.finditer(r"\b([A-Za-z])0*%s\b" % re.escape(num), d[s0:s1]):
            fam.add(m2.group(1).upper())
    if len(fam) == 1:
        return q.replace(kn.group(0), fam.pop() + num, 1), None
    if not fam:
        return None, "no id %s in the archive" % num
    return None, ("ambiguous: %s - name the series"
                  % " or ".join(sorted(f + num for f in fam)))


_DIAG_STRIP = {"diagram", "chart", "flowchart", "graph", "timeline",
               "visualize", "visualise", "draw", "me", "make", "create",
               "show", "a", "an", "of", "the", "for", "please", "us"}


def _mmd_label(s, n=80):
    """A mermaid-safe label: no quotes, braces or backticks, trimmed at a
    word boundary."""
    s = re.sub(r"[\"'`{}<>|]", "", md_clean(s))
    s = " ".join(s.split())
    if len(s) > n:
        cut = s[:n].rfind(" ")
        s = (s[:cut] if cut > 30 else s[:n]).rstrip(" ,;") + "..."
    return s


def _diagram_steps(tx):
    """Ordered numbered lines in a span become a flowchart, in document
    order."""
    steps = [_mmd_label(m.group(2)) for m in
             re.finditer(r"^\s*(\d{1,2})[\.\):-]\s+(\S.*)$", tx, re.M)]
    ordered, seen = [], set()
    for label in steps:
        if label and label.lower() not in seen:
            seen.add(label.lower())
            ordered.append(label)
    if len(ordered) < 3:
        return None
    lines = ["flowchart TD"]
    for i, label in enumerate(ordered[:14]):
        lines.append('    n%d["%s"]' % (i + 1, label))
    for i in range(1, min(len(ordered), 14)):
        lines.append("    n%d --> n%d" % (i, i + 1))
    return "```mermaid\n%s\n```" % "\n".join(lines)


def _diagram_map(tx):
    """Explicit mapping pairs become directed edges: a two-column table
    (rows after its separator line) or 'A -> B' lines. A definition table
    (its second column is prose - 'H029 | package name resembles a far more
    popular one') is NOT a mapping: the edge count guard would draw a
    nonsense graph of rules pointing at their own descriptions."""
    edges, seen = [], set()
    data = []
    for r in re.findall(r"^\s*\|(.+)\|\s*$", tx, re.M):
        if re.match(r"^[\s:|-]+$", "|" + r):
            data = []          # the separator: the header row above is dropped
            continue
        cells = [c.strip() for c in r.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0] and cells[1]:
            data.append((cells[0], cells[1]))
    if len(data) >= 2:
        pairs = [(a, b) for a, b in data if len(b.split()) <= 3]
    else:
        pairs = [(m.group(1), m.group(2).strip()) for m in
                 re.finditer(r"^\s*([A-Za-z0-9_.-]{1,24})\s*(?:->|=>)\s*(\S.*)$",
                             tx, re.M)]
    for a, b in pairs:
        k = (a.lower(), b.lower())
        if k in seen:
            continue
        seen.add(k)
        edges.append((a, b))
    if len(edges) < 2:
        return None
    names = []
    for a, b in edges[:24]:
        for nm in (a, b):
            if nm not in names:
                names.append(nm)
    lines = ["graph LR"]
    for i, nm in enumerate(names[:40]):
        lines.append('    m%d["%s"]' % (i + 1, _mmd_label(nm, 40)))
    for a, b in edges[:24]:
        lines.append("    m%d --> m%d" % (names.index(a) + 1, names.index(b) + 1))
    return "```mermaid\n%s\n```" % "\n".join(lines)


ISO_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def _trim_tail(snip):
    while snip and re.search(
            r"\b(?:is|are|was|were|on|at|the|a|an|of|for|to|now)\b[\s.:,;]*$",
            snip):
        snip = re.sub(
            r"\b(?:is|are|was|were|on|at|the|a|an|of|for|to|now)\b[\s.:,;]*$",
            "", snip).strip()
    return snip


def _timeline_events(tx):
    """Dated lines in a span become (date, snippet) events; the date is cut
    from the snippet and dangling prepositions trimmed. Changelog dates live
    in ISO format inside bare date headings ("## 2026-12-05"), where the
    event text is the NEXT line - a pending date attaches to it."""
    evs, pend = [], []
    for ln in tx.split("\n"):
        st = re.sub(r"^#+\s*", "", " ".join(ln.split()))
        if not st or st.startswith(("|", ">", "```")):
            continue
        dms = list(DATE.finditer(st)) + list(ISO_DATE.finditer(st))
        if dms:
            snip = _mmd_label(
                re.sub(DATE, "", re.sub(ISO_DATE, "", st)), 60)
            snip = _trim_tail(snip.lstrip(":- ").strip())
            if snip:
                evs.append((dms[0].group(1), snip))
            else:
                pend.append(dms[0].group(1))
        elif pend:
            snip = _mmd_label(st, 60)
            if snip:
                for dt in pend:
                    evs.append((dt, snip))
                pend = []
    return evs


# ---------- the architecture graph: relations scattered across all files ----------
# Measured on five real repos (trustsight, harness, dsh-totem, laya,
# xmlstreamer-ng): the component vocabulary of prose docs is backticked code
# identifiers, and a relation is one verb with its nearest mention before
# (subject) and after (object) inside tight, clause-free gaps. Every edge is
# a real sentence; the graph cites how many files it was composed from.

_ARCH_VERBS = ("watches|monitors|observes|sees|feeds|fed to|calls|invokes|uses|"
               "triggers|primes|correlates|owns|manages|drives|produces|emits|"
               "sends|reads|writes|tracks|indexes|scores|filters|routes|"
               "stores|serves|exposes|queries|remembers|recogni[sz]es|detects|"
               "scans|collects|aggregates|normalizes|parses|decodes|validates|"
               "reports|logs|pins|replaces|wraps|wired to|built on|builds on|"
               "depends on|maps to|talks to|reports to|delegates to|extends|"
               "launches|streams|cuts|carries|handles|mediates|bridges|"
               "implements|reads|read|treats|treat|ignores|ignore|strips|"
               "strip|scopes to|scope to|splits|split|masks|mask|unwraps|"
               "unwrap|requires|require|keeps|keep|collapses|collapse|"
               "resolves|resolve|aligns|align|demotes|demote|credits|credit|"
               "dedupes|dedupe|joins|join|narrows|narrow|caches|cache")
_ARCH_VERB_RE = re.compile(r"\b(" + _ARCH_VERBS + r")\b", re.I)
_ARCH_CODEISH = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]{0,39}$")
_ARCH_MD = re.compile(r"^(?:#{1,6}\s|[-*>|]\s|\d+[.)]\s|```|\||!\[)")
_ARCH_PRONOUN = re.compile(r"\b(?:it|they|he|she|we|you|this|that|these|"
                           r"those)\s*$", re.I)
_ARCH_BREAKER = re.compile(r"[.!?;:]")
_ARCH_NOT_COMP = {"none", "true", "false", "int", "str", "bool", "self", "cls",
                  "list", "dict", "float", "null", "yes", "no", "the", "a",
                  "an", "it", "this", "that", "these", "those", "them",
                  "they", "we", "us", "him", "her", "me", "there", "here",
                  "one", "two", "three", "four", "five", "six", "seven",
                  "eight", "nine", "ten", "if", "when", "why", "how", "what",
                  "where"}
_ARCH_CLAUSE = ("that|which|who|whom|when|because|while|so|if|but|and|or|"
                "how|what|why|whether|before|after|during|across|against|"
                "between|with|without|from|into|onto|to|for|as|by|on|at|in|"
                "over|under|than|then|once|where|is|are|was|were|does|do|"
                "inside|outside|within|near|it|they|them|their|his|her|our|"
                # a mid-phrase article means the noun phrase has ENDED -
                # "carries a directive the watchdog executes" must not
                # become one node "directive the watchdog executes"; the
                # optional article a leading NP may carry is consumed by
                # the (?:the|a|an|its) prefix in _ARCH_NP, never by _ARCH_W
                "the|a|an")
_ARCH_W = r"(?!%s)[a-z][a-z0-9_-]*" % _ARCH_CLAUSE
# an NP object that starts with a modal or aux verb is a verb phrase the
# sentence continues with ("review cache would need ..."), never a thing
_ARCH_MODAL = re.compile(r"^(?:would|will|shall|should|could|might|must|can|"
                        r"may|need|needs|want|wants|have|has|had|be|been|"
                        r"get|gets|got)\b", re.I)
_ARCH_NP = r"(?:(?:the|a|an|its)\s+)?(?:%s(?:\s+(?:of\s+)?%s){0,3})" % (
    _ARCH_W, _ARCH_W)
_ARCH_PROSE_REL = re.compile(
    r"(?:^|[.!?]\s+|\n)"
    r"(?P<a>(?:[A-Z][a-z0-9]+(?:[ _-][A-Za-z0-9]+)*|[A-Z]{2,}[0-9]*|"
    r"[A-Z]0*\d{1,4}|[A-Z](?=[\s,.:]))"
    r"(?:\s*(?:/|,|, and|and)\s*[A-Z]0*\d{1,4})*)\s+"
    r"(?P<v>" + _ARCH_VERBS + r")\s+"
    r"(?P<b>" + _ARCH_NP + r")")
# a noun-phrase object matched at a known position (backtick-pass fallback)
_ARCH_NP_AFTER = re.compile(r"\s*(?:(?:the|a|an|its)\s+)?((" + _ARCH_W
                            + r")(?:\s+(?:of\s+)?" + _ARCH_W + r"){0,3})")
_ARCH_PROSE_COMP = re.compile(
    r"(?:[A-Z]0*\d{1,4}|[A-Z]{2,}[0-9]*|[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+|"
    r"[A-Z]-series|[A-Z][a-z0-9]+|[A-Z])")
# measured on the trustsight archive: a rule id (h017, g003 - one of dozens
# of sibling findings, self-described by its own file) and a POSIX utility
# the prose cites (printf, tee - external tools) both accumulate enough
# relations to pass the block bar, but neither is architecture: a rule is
# DATA the system owns (it gets the roster question - "what is the G
# series"), a utility is an edge. Cross-file corroboration does NOT
# separate them (h017: 3 files; printf: 7 files; measured), entity class
# does.
_ARCH_RULE_ID = re.compile(r"^[a-z]\d{2,4}$")
_ARCH_UTILITY = {
    "printf", "echo", "tee", "cat", "curl", "wget", "sha256sum", "setsid",
    "nohup", "make", "meson", "cmake", "pip", "git", "tar", "gzip", "sort",
    "grep", "awk", "sed", "touch", "chmod", "mkdir", "cp", "mv", "rm", "ln",
    "env", "sh", "bash", "python", "python3", "node", "npm", "jq", "xargs",
    "ls", "sudo", "systemctl"}


def _arch_sentences(txt):
    """Markdown-aware unwrap (blockquotes are prose, wrapped lines join),
    then split on sentence enders - lowercase continuations included,
    because over-splitting is harmless for gap-limited extraction. List
    items are stripped of their markers and bold wrappers: changelogs and
    spec sheets state their facts as bullets, and dropping the marker keeps
    those sentences extractable."""
    paras, buf = [], ""
    for ln in txt.split("\n"):
        st = re.sub(r"^>\s?", "", ln.strip())
        st = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", st)
        st = st.replace("**", "")
        if not st or _ARCH_MD.match(st):
            if buf:
                paras.append(buf)
            buf = ""
            continue
        buf = (buf + " " + st).strip() if buf else st
    if buf:
        paras.append(buf)
    out = []
    for p in paras:
        for s in re.split(r"(?<=[.!?;])\s+", p):
            s = s.strip()
            if s:
                out.append(s)
    return out


def _arch_gap(g):
    """The gap between two mentions with other code spans removed: our own
    closing tick opens the gap, the object's opening tick closes it, and a
    file path inside must not read as a sentence breaker."""
    if g.startswith("`"):
        g = g[1:]
    if g.endswith("`"):
        g = g[:-1]
    return re.sub(r"`[^`]*`", " ", g)


def _arch_mentions(s):
    out = []
    for m in re.finditer(r"`([^`\n]{1,40})`", s):
        name = m.group(1).strip()
        if "/" in name or len(name) < 2 \
                or not _ARCH_CODEISH.fullmatch(name) \
                or name.lower() in _ARCH_NOT_COMP:
            continue          # a path or a loop variable is not a component
        out.append((m.start(1), m.end(1), name))
    return out


def _arch_backtick_edges(s):
    """backtick -> backtick: one edge per verb, nearest mentions around it."""
    out = []
    ms = _arch_mentions(s)
    if not ms:
        return out
    for v in _ARCH_VERB_RE.finditer(s):
        subjs = []
        for i in range(len(ms) - 1, -1, -1):
            p0, p1, name = ms[i]
            if p1 > v.start():
                continue
            gap = _arch_gap(s[p1:v.start()])
            if len(gap) <= 50 and not _ARCH_BREAKER.search(gap) \
                    and not _ARCH_PRONOUN.search(gap):
                # a compound subject ("`H017`/`C016` scope to hook bodies")
                # states the relation for every part joined by a bare
                # separator, so walk back through "/"- and "and"-joins
                subjs = [name]
                j = i - 1
                while j >= 0:
                    q0, q1, qname = ms[j]
                    g2 = _arch_gap(s[q1:p0]).strip()
                    if g2 in ("/", ",", "and", "and,") or g2.strip("/") == "":
                        subjs.append(qname)
                        p0, p1 = q0, q1
                        j -= 1
                    else:
                        break
            break
        if not subjs:
            continue
        obj, obj_kind = None, None
        for p0, p1, name in ms:
            if p0 >= v.end():
                gap = _arch_gap(s[v.end():p0])
                if len(gap) <= 40 and not _ARCH_BREAKER.search(gap) \
                        and not re.search(r"\b(?:that|which|who)\b", gap):
                    obj, obj_kind = name, "code"
                break
        if obj is None:
            # no backticked object within reach: a clean short noun phrase
            # right after the verb is still an honest object ("`H017`
            # strips a literal re-exec opener"); an immediately following
            # backtick span extends it ("treats an escaped `$(...)`")
            nm = _ARCH_NP_AFTER.match(s, v.end())
            if nm:
                b = re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "",
                           nm.group(1).strip(), flags=re.I)
                mm = re.match(r"\s*`([^`]{2,30})`", s[nm.end():])
                if mm and b:
                    b = (b + " " + mm.group(1)).strip()
                    b = re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "",
                               b, flags=re.I)
                if b and 1 <= len(b.split()) <= 4 and len(b) >= 3 \
                        and b.lower() not in _ARCH_NOT_COMP \
                        and not _ARCH_MODAL.match(b):
                    obj, obj_kind = b, "np"
        if obj is None:
            continue
        for subj in subjs:
            if obj.lower() == subj.lower():
                continue
            out.append((subj, v.group(1).lower(), obj, "code", obj_kind))
    return out


def _arch_prose_edges(s):
    """Component-shaped subject + short noun-phrase object, for corpora that
    never use backticks (measured on the trustsight rule docs). A compound
    subject ("H108/H017 ignore...") states the relation for EVERY part."""
    out = []
    for m in _ARCH_PROSE_REL.finditer(s):
        a = re.sub(r"^(?:the|a|an|its)\s+", "", m.group("a").strip(), flags=re.I)
        b = re.sub(r"\s+", " ", re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "",
                                      m.group("b").strip(), flags=re.I))
        mm = re.match(r"\s*`([^`]{2,30})`", s[m.end():])
        if mm and b:
            b = (b + " " + mm.group(1)).strip()
        if b:
            b = re.sub(r"^(?:the|a|an|its|every|each|their|his|her|our)\s+", "", b, flags=re.I)
        if not b or len(b) < 3 or len(b.split()) > 5 or b.lower() in _ARCH_NOT_COMP \
                or _ARCH_MODAL.match(b):
            continue
        for part in re.split(r"\s*(?:/|,|, and|and)\s*", a):
            part = part.strip()
            if not part or part.lower() in _ARCH_NOT_COMP:
                continue
            if not _ARCH_PROSE_COMP.fullmatch(part):
                continue
            if b.lower() == part.lower():
                continue
            out.append((part, m.group("v").lower(), b, "prose", "np"))
    return out


def _arch_span_edges(tx):
    """All component relations one span states."""
    edges = []
    tx = re.sub(r"```.*?```", "", tx, flags=re.S)
    for s in _arch_sentences(tx):
        if len(s) > 700:
            continue
        edges.extend(_arch_backtick_edges(s))
        edges.extend(_arch_prose_edges(s))
    return edges


_ARCH_CHANGELOG = {"replaces", "renames", "renames to", "renamed", "adds",
                   "removes", "removed", "drops", "dropped", "deprecates"}


def _arch_edge_weight(e):
    """3 = both endpoints backticked code ids, 2 = one code endpoint,
    1 = prose only; +1 when two or more files state the same relation.
    Changelog verbs (schema renames, removals) floor at 1: they are real
    facts but they are history, not architecture."""
    if e["v"] in _ARCH_CHANGELOG:
        return 1
    t = 3 if e["sa"] == "code" and e["sb"] == "code" else \
        (2 if "code" in (e["sa"], e["sb"]) else 1)
    if len(e["hdrs"]) >= 2:
        t += 1
    return t


def _arch_answer(q, ctx):
    """One graph composed from the component relations the archive states
    across ALL its files - per component first, then the big picture as a
    composition of blocks: only code-named components with enough evidenced
    relations become blocks, prose nouns stay leaves inside them, and a
    sparse archive falls back to the flat picture. Every edge is a real,
    cited sentence; naming a component narrows to its one-hop
    neighbourhood; nothing is ever invented."""
    d = ctx["doc"].decode("latin-1")
    raw, seen = [], {}
    for s0, s1, hdr in ctx["spans"]:
        for a, v, b, sa, sb in _arch_span_edges(d[s0:s1]):
            k = (a.lower(), v, b.lower())
            e = seen.get(k)
            if e is None:
                e = {"a": a, "v": v, "b": b, "sa": sa, "sb": sb,
                     "hdrs": set()}
                seen[k] = e
                raw.append(e)
            e["hdrs"].add(hdr)
    m = re.search(r"\barchitect\w*\s+(?:of|for)\s+(?:the\s+)?"
                  r"([A-Za-z_][\w.:-]*)", q, re.I)
    if m:
        tgt = m.group(1).lower()
        sel = [e for e in raw if tgt in (e["a"].lower(), e["b"].lower())]
        if not sel:
            return ("abstain", "no relations mention %s in the archive" % tgt,
                    None)
        return _arch_flat(sel)
    if not raw:
        return ("abstain", "no component relations found in the archive - "
                "the documents never state one named component doing "
                "something to another", None)
    comp = {}
    for e in raw:
        w = _arch_edge_weight(e)
        for name, kind in ((e["a"].lower(), e["sa"]),
                           (e["b"].lower(), e["sb"])):
            st = comp.setdefault(name, {"w": 0, "aw": 0, "code": False,
                                        "files": set(),
                                        "name": e["a"]
                                        if name == e["a"].lower() else e["b"]})
            st["w"] += w
            if e["v"] not in _ARCH_CHANGELOG:
                st["aw"] += w
            st["files"] |= e["hdrs"]
            if kind == "code":
                st["code"] = True
    blocks = {n for n, st in comp.items()
              if st["code"] and st["aw"] >= 3
              and not _ARCH_RULE_ID.fullmatch(n)
              and n not in _ARCH_UTILITY}
    if len(blocks) < 3 or len(raw) < 6:
        # a sparse archive reads better as one flat picture
        return _arch_flat(raw[:40])
    return _arch_composed(raw, comp, blocks)


def _arch_flat(sel):
    """The flat picture: every stated relation in span order, capped."""
    sel = sel[:40]
    names, srcs = [], set()
    for e in sel:
        srcs |= e["hdrs"]
        for nm in (e["a"], e["b"]):
            if nm.lower() not in [x.lower() for x in names]:
                names.append(nm)
    idx = {nm.lower(): i + 1 for i, nm in enumerate(names[:60])}
    lines = ["graph LR"]
    for i, nm in enumerate(names[:60]):
        label = re.sub(r"[\"`{}<>|]", "", nm)[:40]
        lines.append('    m%d["%s"]' % (i + 1, label))
    for e in sel:
        if e["a"].lower() in idx and e["b"].lower() in idx:
            lines.append('    m%d -- "%s" --> m%d'
                         % (idx[e["a"].lower()], e["v"], idx[e["b"].lower()]))
    return ("answer", "```mermaid\n%s\n```\n\n*%d relations from %d files*"
            % ("\n".join(lines), len(sel), len(srcs)), None)


def _arch_composed(raw, comp, blocks):
    """The big picture as a composition of component blocks: each block is
    one code-named component with its best-evidenced relations drawn inside
    it, blocks link to blocks when the archive states the relation (one
    arrow per pair, the best-evidenced verb as its label), prose nouns stay
    leaves inside their block, and unqualified noise never enters."""
    order = sorted(blocks, key=lambda n: (-comp[n]["aw"], n))[:12]
    bset = set(order)
    lines, nid, drawn = ["graph LR"], {}, []

    def node(name):
        k = name.lower()
        if k not in nid:
            nid[k] = "m%d" % (len(nid) + 1)
            label = re.sub(r"[\"`{}<>|]", "", name)[:40]
            lines.append('    %s["%s"]' % (nid[k], label))
        return nid[k]

    sg = {n: "SG%d" % (i + 1) for i, n in enumerate(order)}
    for n in order:
        label = re.sub(r"[\"`{}<>|]", "", comp[n]["name"])[:40]
        lines.append('    subgraph %s["%s"]' % (sg[n], label))
        rep = node(n)
        inc = [e for e in raw if n in (e["a"].lower(), e["b"].lower())
               and not (e["a"].lower() in bset and e["b"].lower() in bset)]
        for e in sorted(inc, key=_arch_edge_weight, reverse=True)[:4]:
            if e["a"].lower() == n:
                leaf = node(e["b"])
                lines.append('    %s -- "%s" --> %s' % (rep, e["v"], leaf))
            else:
                leaf = node(e["a"])
                lines.append('    %s -- "%s" --> %s' % (leaf, e["v"], rep))
            drawn.append(e)
        lines.append("    end")
    pair = {}
    for e in sorted(raw, key=_arch_edge_weight, reverse=True):
        ea, eb = e["a"].lower(), e["b"].lower()
        if ea in bset and eb in bset and ea != eb and (ea, eb) not in pair:
            pair[(ea, eb)] = e
            lines.append('    %s -- "%s" --> %s'
                         % (sg[ea], e["v"], sg[eb]))
            drawn.append(e)
    files = set()
    for e in drawn:
        files |= e["hdrs"]
    return ("answer", "```mermaid\n%s\n```\n\n*%d relations across %d files, "
            "composed from %d component blocks (%d relations stated in all)*"
            % ("\n".join(lines), len(drawn), len(files), len(order), len(raw)),
            None)


def diagram_answer(q, L, ctx):
    """Build a mermaid diagram only from structure the archive shows: ordered
    steps become a flowchart, explicit mapping pairs edges, dated events a
    timeline, and an architecture question composes one graph from the
    component relations scattered across ALL files. No structure -> refusal,
    never an invented picture."""
    if re.search(r"\barchitect", q, re.I) or re.search(r"\bblueprints?\b", q, re.I):
        return _arch_answer(q, ctx)
    topic = " ".join(w for w in re.findall(r"[a-z]+", q.lower())
                     if w not in FILLER and w not in _DIAG_STRIP)
    spans = ranked_spans(topic, L, ctx) if topic else []
    # the diagram must be ABOUT what was asked: a retrieved span only counts
    # when the topic's stems actually occur in it (the same attestation the
    # date branch uses - without it "diagram the teapot" happily drew the
    # delivery dates of whatever BM25 returned first). The TOPIC attests, not
    # the question: anchor_stems treats "delivery" as structure ("preferred
    # delivery date" - the object anchors), so "diagram the delivery
    # timeline" would otherwise attest against nothing and refuse.
    stems = {stem5(w) for w in topic.split()}
    if stems:
        spans = [(tx, hdr) for tx, hdr in spans
                 if anchor_positions(tx, stems)]
    if "timeline" in q.lower():
        # the user NAMED the picture: dated events or an honest refusal - a
        # steps list found elsewhere would be a different diagram than the
        # one asked for
        if spans:
            evs, srcs, seen = [], [], set()
            for tx, hdr in spans[:6]:
                got = _timeline_events(tx)
                if got:
                    srcs.append(hdr)
                for dt, snip in got:
                    k = (dt, snip[:30].lower())
                    if k not in seen:
                        seen.add(k)
                        evs.append((dt, snip))
            if len(evs) >= 2:
                lines = ["timeline"]
                if topic:
                    lines.append("    title %s" % _mmd_label(topic, 60))
                for dt, snip in evs[:15]:
                    lines.append("    %s : %s" % (dt, snip))
                return ("answer", "```mermaid\n%s\n```" % "\n".join(lines),
                        (spans[0][0], ", ".join(srcs[:4]) or spans[0][1]))
            return ("abstain", "no dated events found"
                    + (" for %s" % topic if topic else ""), None)
        return ("abstain", "no document retrieved for the timeline", None)
    for tx, hdr in spans[:6]:
        mmd = _diagram_steps(tx) or _diagram_map(tx)
        if mmd:
            return ("answer", mmd, (tx, hdr))
    if spans:
        evs, srcs, seen = [], [], set()
        for tx, hdr in spans[:6]:
            got = _timeline_events(tx)
            if got:
                srcs.append(hdr)
            for dt, snip in got:
                k = (dt, snip[:30].lower())
                if k not in seen:
                    seen.add(k)
                    evs.append((dt, snip))
        if len(evs) >= 2:
            lines = ["timeline"]
            if topic:
                lines.append("    title %s" % _mmd_label(topic, 60))
            for dt, snip in evs[:15]:
                lines.append("    %s : %s" % (dt, snip))
            return ("answer", "```mermaid\n%s\n```" % "\n".join(lines),
                    (spans[0][0], ", ".join(srcs[:4]) or spans[0][1]))
    return ("abstain",
            "no diagrammable structure (steps, mappings or dated events) found"
            + (" for %s" % topic if topic else ""), None)


def answer(q, L, ctx, depth=False):
    q = " ".join(q.split())
    q = _fold(q)
    q = re.sub(r"\b([A-Z])[\s\-\.]{1,2}(\d{1,4})\b", r"\1\2", q)
    q = " ".join(TYPO_Q.get(w, w) for w in q.split())
    if _arith_only(q):
        return ("abstain",
                "arithmetic is not something the archive can do; it needs a calculator tool",
                None)
    t = qtype(q)
    if t == "whatis":
        rq, rerr = resolve_bare_number(q, ctx)
        if rerr:
            return ("abstain", rerr, None)
        q = rq
    stems = anchor_stems(q)
    # a named ident (H064, R116) IS the subject for a retrieval question:
    # the span whose heading defines it outranks any topical retrieval -
    # "H064 architecture" must answer from H064's own page, not from the
    # system architecture page that matches the topic word alone. The
    # what-is machinery (renames, dispositions, ask-backs) keeps its own
    # ident flow; idents here compare zero-padding-free (q12 == q012).
    if t in ("doc", "diagram"):
        idm = re.findall(r"\b[A-Za-z]\d{1,4}[A-Za-z0-9]*\b", q)
        if idm and ctx.get("spans"):
            want = {re.sub(r"^([A-Za-z])0+(?=\d)", r"\1", i).lower()
                    for i in idm}
            first = None      # first span with any heading for the ident
            titled = None     # first span whose heading carries a title
            # (a hub page lists every id: its FIRST ident heading is some
            # other rule, so every heading in every span must be checked;
            # a bare "{#anchor}" stub points at a definition elsewhere and
            # loses to the span whose heading names the rule)
            for a, b, hdr in ctx["spans"]:
                tx = ctx["doc"][a:b].decode("latin-1")
                for hm in re.finditer(
                        r"^#{1,6}\s+([A-Z]\d{1,4})\s*[:\-]?\s*(.*)$",
                        tx, re.M):
                    key = re.sub(r"^([A-Za-z])0+(?=\d)", r"\1",
                                 hm.group(1)).lower()
                    if key not in want:
                        continue
                    if first is None:
                        first = (hdr, tx)
                    if titled is None:
                        title = hm.group(2).strip()
                        if title != "" and not title.startswith("{"):
                            titled = (hdr, tx)
                if titled is not None:
                    break
            if (titled or first) is not None:
                # the named rule IS the subject: hand it to the what-is
                # machinery, which renders the definition extract (renames
                # and dispositions included) instead of a bare file name
                return answer("what is %s" % idm[0], L, ctx, depth=depth)
    if t == "doc":
        topic = " ".join(w for w in re.findall(r"[a-z]+", q.lower()) if w not in FILLER)
        spans = ranked_spans(topic, L, ctx)
        if not spans:
            return ("abstain", "no document retrieved", None)
        # code navigation: a question naming an identifier ("which file
        # implements compile_data") is answered by the span that DEFINES it
        # - "def compile_data(" / "class Foo:" - not by usage sites, which
        # mention the name more often and win plain retrieval. Fires only
        # when a definition exists among the retrieved spans: prose
        # archives define nothing, so document corpora keep their ranking.
        ids_ = [w for w in re.findall(r"[a-z_][a-z0-9_]{3,}", q.lower())
                if w not in FILLER]
        # an underscored identifier is a code symbol: the span that DEFINES
        # it is the answer wherever retrieval ranks it - usage sites mention
        # the symbol more often and win plain retrieval (measured:
        # score_text answered by a helper that imports it). Prose archives
        # contain no "def x(" lines, so document corpora never enter here.
        for w in [x for x in ids_ if "_" in x]:
            pat = re.compile(r"\b(?:def|class) %s\b" % re.escape(w))
            for a, b, hdr in ctx["spans"]:
                tx = ctx["doc"][a:b].decode("latin-1").lower()
                if pat.search(tx):
                    return ("answer", hdr, (ctx["doc"][a:b].decode("latin-1"), hdr))
        def _defines(s):
            tx = s[0].lower()
            return sum(1 for w in ids_
                       if re.search(r"\b(?:def|class) %s\b" % re.escape(w), tx))
        if ids_ and any(_defines(s) for s in spans):
            spans = [t[2] for t in sorted(
                ((-_defines(s), i, s) for i, s in enumerate(spans)),
                key=lambda t: (t[0], t[1]))]
            return ("answer", spans[0][1], spans[0])
        # navigation: when a retrieved document's own filename carries the
        # question's topic, it IS the target. Measured on big repos: an
        # inventory page that mentions every title (docs-inventory.md) or a
        # compiled corpus (llms-full.txt) outranks threat-model.md itself on
        # "which file talks about the threat model" - retrieval scores text
        # strength, not file identity. Only reorders when a name matches;
        # questions whose answer is not the eponymous file keep their ranking.
        tstems = {w[:5] for w in topic.split() if len(w) > 3}
        def _hdr_hits(s):
            hdr = (s[1] or "").lower()
            return sum(1 for st in tstems if st in hdr)
        if any(_hdr_hits(s) for s in spans):
            spans = [t[2] for t in sorted(
                ((-_hdr_hits(s), i, s) for i, s in enumerate(spans)),
                key=lambda t: (t[0], t[1]))]
        return ("answer", spans[0][1], spans[0])
    # ---- enumeration: 'list all R series rules' names a family and the
    #      archive answers with the ids it DEFINES - a heading is the proof of
    #      definition, so mention-only and renamed-away ids never appear
    lst = q_list(q)
    if lst is not None:
        letter, subj, explain, count = lst
        if depth:
            # a depth follow-up on a list asks for the explained form
            explain, count = True, False
        doc = ctx["doc"].decode("latin-1")
        found, seen = [], set()
        for s0, s1, hdr in ctx["spans"]:
            for ln in doc[s0:s1].split("\n"):
                st = ln.strip()
                if not st.startswith("#") or _file_header(st):
                    continue
                hm = re.match(r"^#{1,6}\s+([A-Z]\d{1,4})\s*[:\-]?\s*(.+)$", st)
                if not hm or hm.group(1) in seen:
                    continue
                ttl = re.sub(r"\s*\{#[^}]*\}", "", hm.group(2)).strip()
                if not ttl:
                    continue    # a bare anchor stub ("R001 {#r001}") points
                                # at the definition elsewhere - it is not one
                if ttl.lower().startswith(("and ", "or ", "vs ", "why ")):
                    continue    # a discussion heading ("R001 and R002: why...")
                                # talks about ids, it does not define them
                if letter and not hm.group(1).startswith(letter):
                    continue
                seen.add(hm.group(1))
                found.append((hm.group(1), ttl, hdr))
        if not found:
            return ("abstain",
                    "no %s ids are defined in the archive"
                    % ((letter + "-series") if letter else "such"), None)
        found.sort(key=lambda f: (f[0][0], int(re.sub(r"\D", "", f[0]) or 0)))
        noun = _kind_noun(subj)
        head = ("%s-series %s (%d defined)" % (letter, noun, len(found))
                if letter else "All defined %s (%d)" % (noun, len(found)))
        if count:
            return ("answer", "**%s**" % head, None)
        if explain:
            # each id gets its definition paragraph, not a bare title
            cap = 30
            items = []
            for rid, ttl, hdr in found[:cap]:
                sec, _sh = _section_text(doc, ctx["spans"], rid)
                prose = _explain_prose(sec) if sec else ""
                if prose:
                    items.append("- **%s: %s** — %s" % (rid, ttl, prose))
                else:
                    items.append("- **%s**: %s" % (rid, ttl))
            body = "\n".join(items)
        else:
            cap = 60
            body = "\n".join("- **%s**: %s" % (rid, ttl) for rid, ttl, _ in found[:cap])
        if len(found) > cap:
            body += "\n\n*...and %d more*" % (len(found) - cap)
        files = []
        for _r, _t, h in found:
            if h not in files:
                files.append(h)
        if len(files) > 1:
            body += "\n\n*defined in %s*" % ", ".join(files[:6])
        return ("answer", "**%s**\n\n%s" % (head, body), None)
    if t == "diagram":
        # a diagram is only drawn from structure the archive actually shows;
        # rendering is the caller's job (the value is a fenced mermaid block)
        return diagram_answer(q, L, ctx)
    spans = ranked_spans(q, L, ctx)
    if not spans:
        return ("abstain", "no document retrieved", None)
    if t == "verify":
        body = q.split(":", 1)[1] if ":" in q else q
        # "is it true that X" hands over only X as the claim - the lead-in is
        # question syntax, never archive text (measured: four repo verifies
        # matched nothing while their claims sat verbatim in the files)
        body = re.sub(r"^\s*is it true\s+(?:that\s+)?", "", body, flags=re.I)
        claims = [c.strip(" .?") for c in re.split(r",\s*or\s*|\s+or\s+", body) if c.strip(" .?")]
        text = " ".join(tx for tx, _ in spans)
        norm = " ".join(text.lower().split())
        supported = [c for c in claims if " ".join(c.lower().split()) in norm]
        if len(supported) == 1:
            return ("answer", supported[0], spans[0])
        if len(supported) > 1:
            return ("conflict", "both supported", spans[:2])
        return ("abstain", "neither claim found verbatim", None)
    missing = stems - stemvocab(ctx)
    if missing:
        return ("abstain", "subject not in archive: %s" % ", ".join(sorted(missing)), None)
    # A multi-stem subject is a COMPOUND CONCEPT. Measured 07/12/26 on the
    # fastapi archive: 'what is the capital of france' answered from the
    # uppercase tutorial because 'capit' (capital letters) and 'franc'
    # (@francisbergin in the release notes) are each attested somewhere and
    # the definition path never asked whether the PAIR is on record. The
    # join is now required for every multi-stem subject except the
    # structurally exempt: diff (two versions of one anchor, two-span rule
    # below), sum (multi-document by design), verify (verbatim claim check,
    # not subject retrieval).
    if len(stems) > 1 and t not in ("diff", "sum", "verify") \
            and not join_on_record(stems, ctx):
        return ("abstain", "subject combination not on record: %s" % ", ".join(sorted(stems)), None)
    if t == "diff":
        # A diff over two versions is TWO EXTRACTIONS PLUS A COMPARISON - it never needed the
        # model. E2 measured the model path at 0 (the changed numbers do not surface in the
        # continuation), while the gold ("300->450, 3->5 weeks") is deterministically
        # extractable: numbers from each version's body, aligned in order, report the pairs
        # that moved. Bodies only: headers carry the version labels (v1/v2) which are not
        # document content.
        if not stems:
            return ("abstain", "no anchor term", None)
        cand = [(tx, hdr) for tx, hdr in spans if anchor_positions(tx, stems)]
        if len(cand) < 2:
            return ("abstain", "a diff needs two versions, found %d" % len(cand), None)
        (a, ha), (b, hb) = cand[0], cand[1]
        # Arrow direction: the EARLIER note in the document is read as the earlier version.
        # Retrieval rank says nothing about version order, document position does.
        doc = ctx["doc"]
        ao = doc.find(a[:64].encode("latin-1", "ignore"))
        bo = doc.find(b[:64].encode("latin-1", "ignore"))
        if ao > bo:  # -1 (not found) sorts first and is harmless: both unknown -> no swap
            (a, ha), (b, hb) = (b, hb), (a, ha)
        na, nb = numbers_in(body_of(a)), numbers_in(body_of(b))
        if not na or not nb:
            return ("abstain", "no numbers to compare", None)
        if len(na) != len(nb):
            return ("abstain", "versions differ in shape (%d vs %d numbers)" % (len(na), len(nb)),
                    (a, ha))
        changed = []
        for (va, ca), (vb, cb) in zip(na, nb):
            if va != vb:
                changed.append("%d -> %d %s" % (va, vb, cb) if cb else "%d -> %d" % (va, vb))
        if not changed:
            return ("abstain", "no numeric changes between the versions", None)
        return ("answer", "; ".join(changed), (a, ha))
    if t == "date":
        if not stems:
            return ("abstain", "no anchor term", None)
        hits = []
        for tx, hdr in spans[:6]:
            body = body_of(tx)
            pos = anchor_positions(body, stems)
            if not pos:
                continue
            # years are ambient in prose (copyright pages, prefaces) while a
            # dd/mm/yy is a self-contained token: the year fallback demands a
            # tighter anchor distance so a neighbouring sentence's year never
            # answers (measured 06/12/26: 'constant can reach 1823' answered
            # the previous sentence's 1987 at radius 140)
            ds = closest(body, DATE, pos) \
                or closest(body, YEARCTX, pos, radius=90)
            if ds:
                hits.append((sorted(set(ds)), near(body, TIME, pos), hdr))
        allv = sorted({d for ds, _, _ in hits for d in ds})
        if len(allv) > 1:
            return ("conflict", "two values on record: %s" % " and ".join(allv[:2]), spans[:2])
        if not allv:
            return ("abstain", "no date near anchor", None)
        tm = next((ts[0] for ds, ts, _ in hits if ts), "")
        return ("answer", allv[0] + ((" at " + tm) if tm else ""), spans[0])
    if t == "money":
        if not stems:
            return ("abstain", "no anchor term", None)
        for tx, hdr in spans[:6]:
            pos = anchor_positions(tx, stems)
            if not pos:
                continue
            moneys = sorted(set(int(m.replace(",", "")) for m in near(tx, MONEY, pos)))
            if not moneys:
                continue
            if len(moneys) > 1:
                return ("abstain", "several amounts in %s" % hdr, (tx, hdr))
            return ("answer", "%d dollars" % moneys[0], (tx, hdr))
        return ("abstain", "no money near anchor", None)
    if t == "sum":
        if not stems:
            return ("abstain", "no anchor term", None)
        moneys = set()
        for tx, hdr in spans:  # ALL retrieved docs: the second item can rank below the top 8
            pos = anchor_positions(tx, stems)
            if not pos:
                continue
            moneys.update(int(m.replace(",", "")) for m in near(tx, MONEY, pos))
        if not moneys:
            return ("abstain", "no amounts found near the topic", None)
        uq = sorted(moneys)
        # 'in total' implies plurality: a one-item total is more likely a missed document
        # (measured: distractor saturation kept the second note out of the top-10) than a
        # real total, and presenting a partial sum as the total is a confident, unverifiable
        # wrong answer. Refuse instead.
        if len(uq) == 1:
            return ("abstain", "only one item found for a total; aggregation may be incomplete", None)
        return ("answer", "%d dollars (sum of %s)" % (sum(uq), " + ".join(str(x) for x in uq)), spans)
    if t == "expire":
        if not stems:
            return ("abstain", "no anchor term", None)
        for tx, hdr in spans[:6]:
            if not anchor_positions(tx, stems):
                continue
            dm, start = DUR.search(tx), DATE.search(tx)
            if dm and start:
                yrs = int(NUM.get(dm.group(1), dm.group(1)))
                d, mth, y = start.group(1).split("/")
                return ("answer", "%s/%s/%s" % (d, mth, "%02d" % (int(y) + yrs)), (tx, hdr))
            m2 = EXPIRY.search(tx)
            if m2:
                return ("answer", m2.group(1), (tx, hdr))
        return ("abstain", "no start date or stated expiry found", None)
    if t == "name":
        if not stems:
            return ("abstain", "no anchor term", None)
        for tx, hdr in spans[:6]:
            if not anchor_positions(tx, stems):
                continue
            names = NAME.findall(tx)
            if names:
                return ("answer", names[0], (tx, hdr))
        return ("abstain", "no name stated for the anchor", None)
    if t == "whatis":
        # Definition lookup, e.g. "what is rule R104". Identifiers (letter+digit
        # tokens: R104, S011, PKGBUILD) are invisible to the [A-Za-z]{2,} index
        # and the stems machinery, so they get a direct corpus scan instead of
        # BM25. Docs define things in headings, so a heading occurrence wins over
        # every prose mention; the answer is the cleaned heading plus the first
        # content lines under it.
        toks = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9]{1,}", q)
                if w.lower() not in STOPQ and w.lower() not in STRIP]
        idents = [w for w in toks if any(c.isdigit() for c in w)]
        wstems = {stem5(w) for w in toks if not any(c.isdigit() for c in w)}
        d = ctx["doc"].decode("latin-1")
        if idents:
            # h59 and h059 must resolve to the same rule: the archive pads
            # ids to fixed width, users don't - widen every ident to its
            # zero-padded and zero-stripped siblings
            want = set()
            for i in idents:
                low = i.lower()
                want.add(low)
                mv = re.match(r"^([a-z]+)(\d+)$", low)
                if mv:
                    for dv in (mv.group(2).zfill(3), mv.group(2).zfill(2),
                               mv.group(2).lstrip("0")):
                        if dv:
                            want.add(mv.group(1) + dv)
            best = None
            mentions = []
            hist = None
            for s0, s1, hdr in ctx["spans"]:
                tx = d[s0:s1]
                if not any(w in tx.lower() for w in want):
                    continue
                mentions.append(hdr)
                is_log = "changelog" in hdr.lower()
                lines = tx.split("\n")
                heads = [ln for ln in lines
                         if any(w in ln.lower() for w in want)
                         and ln.lstrip().startswith("#")
                         and not _file_header(ln)]
                strong = next((ln for ln in heads if title_beyond(ln, want)), None)
                # prose fallback: a complete sentence naming the term; tables,
                # comments, code and See-stubs never define anything (R110
                # lives only in a weights table row - a mention, not a
                # definition). A changelog is ALSO not a definition - it is a
                # temporal record ("R087 read a host list only, so ... never
                # was") - citing it for what a thing IS misdates the
                # statement. Its sentences are kept separately and answered
                # as framed history when nothing defines the term.
                prose = None
                if not heads and not is_log:
                    prose = ident_sentence(tx, want)
                if is_log and hist is None:
                    hs = ident_sentence(tx, want)
                    if hs:
                        hist = (hdr, hs)
                # strong definition heading > bare heading (stub) > prose
                # sentence; document order breaks ties
                ln = strong or (heads[0] if heads else prose)
                key = (0 if strong else 1 if heads else 2, s0)
                if ln is not None and (best is None or key < best[0]):
                    best = (key, tx, hdr, ln)
            if best is None:
                # the term has no definition page, but the archive may still
                # record what happened to it: a rename row in an Old->New
                # mapping table (R110 -> H059) or a prose disposition
                # sentence ("removed", "retired", "reserved"...)
                disp = disposition_answer(d, ctx, want, idents)
                if disp:
                    dval, dsp, dcta = disp
                    if dcta and defined_in(d, ctx, dcta.lower()):
                        dval += " Want to know about **%s**?" % dcta
                    return ("answer", dval, dsp)
                if mentions:
                    if hist:
                        return ("answer",
                                "%s is not defined in the archive. *%s* records: %s"
                                % (", ".join(idents), hist[0], hist[1]),
                                (None, hist[0]))
                    return ("abstain",
                            "%s is mentioned (%s) but never defined in the archive"
                            % (", ".join(idents), ", ".join(mentions[:3])), None)
                return ("abstain", "subject not in archive: %s" % ", ".join(idents), None)
            _, tx, hdr, ln = best
            para = whatis_text(tx, ln, hdr, depth=depth)
            # multi-source answer: one explanatory sentence from up to two
            # OTHER files that mention the term, then the co-occurring
            # identifier from the primary section as the connected topic with
            # multi-source answer, woven into one paragraph: one explanatory
            # sentence from up to two OTHER files that mention the term ("the
            # changelog adds: ..."), then the co-occurring identifier from the
            # primary section as a connected topic the user can follow up on
            extras, seenx = [], set()
            for s0b, s1b, hdr2 in ctx["spans"]:
                if len(extras) >= (4 if depth else 2) or hdr2 == hdr:
                    continue
                if "changelog" in hdr2.lower():
                    # a changelog is a temporal record ("Q11 now also covers
                    # ...", "used to carry only ..."), not a definitional
                    # source: citing it for what a thing IS misdates the
                    # statement and reads as a wrong citation
                    continue
                tx2 = d[s0b:s1b]
                if not any(w in tx2.lower() for w in want):
                    continue
                s = ident_sentence(tx2, want)
                if s and not extra_ok(s):
                    continue          # fragments and id-lists cite nothing
                k = (s or "")[:40].lower()
                if s and k not in para.lower() and k not in seenx:
                    seenx.add(k)
                    extras.append((hdr2, s))
            val = para
            for hdr2, s in extras:
                val += "\n- From *%s*: %s" % (hdr2, s)
            if ln.lstrip().startswith("#"):
                cnt = {}
                # capital-letter ids only: lowercase "v1" in "v1.2" is a
                # version token, not a term anyone can ask about
                for w in re.findall(r"\b[A-Z]\d{1,}\b",
                                    "\n".join(_whatis_section(tx, ln))):
                    if w.lower() not in want:
                        cnt[w] = cnt.get(w, 0) + 1
                # the ask-back must not dead-end: only point at terms that are
                # themselves defined somewhere in the archive
                for cand, _n in sorted(cnt.items(), key=lambda kv: -kv[1]):
                    if defined_in(d, ctx, cand):
                        val += "\n\nWant to know about **%s**?" % cand
                        break
            return ("answer", val.strip(), (tx, hdr))
        # word anchors only: a heading anchor line is a definition, so the first
        # retrieved span carrying one wins; otherwise the first anchor line.
        # A TOC line never wins while a prose anchor exists.
        pick = None
        toc_pick = None
        for tx, hdr in spans[:6]:
            pos = anchor_positions(tx, wstems)
            if not pos:
                continue
            ln = best_line(tx, pos)
            if _toc_line(ln):
                if toc_pick is None:
                    toc_pick = (tx, hdr, ln)
                continue
            if pick is None:
                pick = (tx, hdr, ln)
            if ln.lstrip().startswith("#"):
                pick = (tx, hdr, ln)
                break
        pick = pick or toc_pick
        if pick is None:
            for s0, s1, hdr in ctx["spans"]:
                tx = d[s0:s1]
                pos = anchor_positions(tx, wstems)
                if pos:
                    pick = (tx, hdr, best_line(tx, pos))
                    break
        if pick is None:
            hint = _known_ids_hint(q, d, ctx["spans"])
            return ("abstain", "no defining line found for the subject"
                    + (" - %s" % hint if hint else ""), None)
        tx, hdr, ln = pick
        return ("answer", whatis_text(tx, ln, hdr, depth=depth), (tx, hdr))
    return ("abstain", "unknown question type", None)

if __name__ == "__main__":
    L = LexicalIndex(TILE, method="bm25", expand=True).build(doc)
    ok = wrong = abst = na = 0
    print("%-58s %-9s %s" % ("question", "outcome", "value"))
    print("-" * 110)
    for it in BENCH:
        if it.get("needs_model"):
            na += 1
            print("%-58s %-9s %s" % (it["q"][:58], "MODEL", it["gold"]))
            continue
        kind, val, span = answer(it["q"], L, {"doc": doc, "tile": TILE, "spans": SPANS})
        g = it["gold"] or ""
        gpart = g.split("=")[-1] if it["type"] == "inference" else g
        keys = re.findall(r"\d{2}/\d{2}/\d{2}|\d+", gpart)
        if kind in ("abstain", "conflict"):
            good = (it["type"] == "unanswerable" and kind == "abstain") or \
                   (it["type"].endswith("(conflict)") and kind == "conflict")
            if good: ok += 1
            else: abst += 1
        else:
            # containment is symmetric: the verification gold stores a claim's key part
            # ('motor failures'), a generic verifier answers the full claim that contains it
            good = all(k in str(val) for k in keys) if keys else (str(val) in g or g in str(val))
            if good: ok += 1
            else: wrong += 1
        print("%-58s %-9s %s" % (it["q"][:58], kind, str(val)[:46]))
    print("-" * 110)
    print("ok %d | wrong %d | abstained %d | model-only %d | total %d" % (ok, wrong, abst, na, len(BENCH)))
    print("REGRESSION: %s" % ("9/9" if (ok == 9 and wrong == 0) else "BROKEN - investigate before any claim"))
    print("EXTRACT-DONE")
