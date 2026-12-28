"""Dialogue recall: a user-question -> assistant-answer exchange index.

A person who returns to an earlier conversation ("our previous chat about
X", "you told me Y", "the list you gave me") is not asking a new factual
question about the world.  They are pointing at an exchange that already
happened: the user turn that asked about X and the assistant turn that
answered it.  Retrieval over a transcript ranks individual turns, which
can split the question from the answer or let a later, unrelated mention
of the same topic win.  This module indexes exchanges instead.

An exchange is one assistant turn paired with the nearest user turn before
it in the same session.  Both sides are searchable, because the detail a
follow-up asks for may sit in either side ("the show I used as an example"
was said by the user; "the restaurant you recommended" was said by the
assistant).  The question's content stems rank exchanges by topic; the
best exchange's answer side is then read with the ordinary episodic
extractors plus the structured shapes a recalled answer takes (tables,
counts, section lists, handles, ratios).
"""
from core_py.loud import fell_back as _fell_back
import math
import os
import re

try:
    from .consumer_text import token_stem
    from .episodic_scoring import (_qterms, _qtype, _speaker_target, _stem_seq,
                                   _want, _sentences, _trim, _fits,
                                   _STRICT_WANTS)
    from .episodic_extract import _extract, _plausible
    from .episodic_temporal import _all_turns, _table_blocks
    from .episodic_ledger import _answer_from_turns
except ImportError:  # loaded flat (script/test path inserts the package dir)
    from consumer_text import token_stem
    from episodic_scoring import (_qterms, _qtype, _speaker_target, _stem_seq,
                                  _want, _sentences, _trim, _fits,
                                  _STRICT_WANTS)
    from episodic_extract import _extract, _plausible
    from episodic_temporal import _all_turns, _table_blocks
    from episodic_ledger import _answer_from_turns

_RECALL_CUE = re.compile(
    r"\b(?:previous|prior|earlier|last time|last night|the other day)\b|"
    r"\b(?:we|you and i) (?:discussed|talked|chatted|covered|went over)\b|"
    r"\b(?:you|i) (?:told|said|mentioned|recommended|suggested|provided|"
    r"gave|listed|shared|sent)\b|"
    r"\b(?:remind|remember|recall|check back|going back|looking back|"
    r"follow[- ]?up|going through|looking at our|checking)\b|"
    r"\b(?:our|the) (?:previous|earlier|last) (?:chat|conversation|"
    r"discussion|talk)\b|"
    r"\b(?:the list|the one|that .* (?:you|we)|the .* you (?:gave|"
    r"provided|recommended|suggested|mentioned|sent))\b", re.I)

# Conversational framing: present in almost every follow-up question and
# absent from the answer itself, so it must not outvote the topic words
# when sentences inside an exchange are compared.
_META_WORDS = frozenset("""
a an the i me my mine we us our ours you your yours he him his she her it its
they them their this that these those and or but if then so because is are
was were be been being am do does did have has had can could would should
will shall may might must not no yes please
previous prior earlier before last time chat conversation discussion talked
talk discuss discussed mentioned mention said say told tell suggest
suggested recommend recommended provided provide gave give given check
checking back going looking follow followup clarify confirm wonder wondering
wanted want think thought recall remember remind know tell show
""".split())

def _meta_stems():
    return {token_stem(w) for w in _META_WORDS}

_META_STEMS = _meta_stems()

def is_recall_question(q):
    """True when the question points back at an earlier exchange."""
    return bool(_RECALL_CUE.search(str(q or "")))

_ORD_SUFFIX = frozenset({"st", "nd", "rd", "th"})

def _content_terms(q):
    """Question stems with conversational framing removed, in q order."""
    terms = _qterms(q)
    out = [t for t in terms if t not in _META_STEMS
           and t not in _ORD_SUFFIX]
    return out or list(terms)

_ASK_CUE = re.compile(
    r"\b(?:remind me|tell me|do you remember|remember|i was wondering|"
    r"i wanted to (?:confirm|clarify|check|know)|wanted to (?:confirm|"
    r"clarify|check|know)|please confirm|confirm)\b", re.I)
_WH_LAST = re.compile(r"\b(?:what|which|how|where|when|who)\b", re.I)

def _ask_text(q):
    """The part of a follow-up that actually asks, after the topic frame.

    "I was going through our previous conversation about X and was
    wondering if you could remind me what Y" has a topic clause (select the
    exchange) and an ask clause (select the sentence inside it).  Sentence
    ranking over the whole question lets the topic preamble swamp the ask.
    """
    q = str(q or "")
    last = None
    for m in _ASK_CUE.finditer(q):
        last = m
    if last is not None:
        tail = q[last.end():].strip(" ,;:-")
        if len(tail) >= 3:
            return tail
    ms = list(_WH_LAST.finditer(q))
    return q[ms[-1].start():] if ms else q

_ORDINAL_RE = re.compile(
    r"\b(?:\d{1,3}(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|"
    r"seventh|eighth|ninth|tenth|last|final)\b"
    r"(?!\s+(?:part|half|book|chapter|time|night|week|month|year|day))",
    re.I)

def _ordinal_question(q):
    """A question about a numbered/last item in a list, not 'last time'."""
    return bool(_ORDINAL_RE.search(str(q or "")))

_COLLECTION_RE = re.compile(
    r"\b(?:what|which)\s+(?:are|were|kind|kinds|type|types)\b|"
    r"\b(?:list|objective|objectives|process|processes|items?|options?|"
    r"examples?|steps?|methods?|techniques?|ways?)\b", re.I)

def _is_collection_question(q):
    return bool(_COLLECTION_RE.search(str(q or "")))

def _pair_key(turn):
    """A turn's session/document identity for pairing."""
    return (turn.get("file") or "", turn.get("session") or "")

def build_pairs(turns):
    """Pair each assistant turn with the nearest preceding user turn.

    The input is the archive's dated turn list (document order).  A user
    turn opens an exchange; following assistant turns belong to the most
    recent user turn until the next user turn, which handles a multi-step
    answer to one prompt without inventing a user question for the second
    assistant turn.
    """
    out = []
    last_user = {}
    for i, t in enumerate(turns or []):
        if not isinstance(t, dict):
            continue
        key = _pair_key(t)
        if t.get("speaker") == "user":
            last_user[key] = t
        elif t.get("speaker") == "assistant":
            user = last_user.get(key)
            out.append({"index": i, "user": user, "assistant": t,
                        "file": t.get("file") or "",
                        "session": t.get("session") or "",
                        "date": t.get("date")})
    return out

def pair_text(pair):
    u = (pair.get("user") or {}).get("text") or ""
    a = (pair.get("assistant") or {}).get("text") or ""
    return u + "\n" + a

def _adjacent_bonus(terms, stems_seq, idf):
    """Extra weight for question bigrams that appear adjacent in the text."""
    bonus = 0.0
    pairs = list(zip(terms, terms[1:]))
    for a, b in pairs:
        if a == b:
            continue
        for i in range(len(stems_seq) - 1):
            if stems_seq[i] == a and stems_seq[i + 1] == b:
                bonus += 0.5 * (idf.get(a, 1.0) + idf.get(b, 1.0))
                break
    return bonus

def _best_unit_score(text, terms, idf):
    """The strongest single-sentence match inside an exchange."""
    best = 0.0
    for u in _unit_texts(text):
        seq = _stem_seq(u)
        st = set(seq)
        hit = [t for t in terms if _term_in(t, st)]
        if not hit:
            continue
        sc = sum(idf.get(t, 1.0) for t in hit) * (1.0 + 0.25 * (len(hit) - 1))
        sc += _adjacent_bonus(terms, seq, idf)
        if sc > best:
            best = sc
    return best

def rank_pairs(q, pairs):
    """Rank exchanges by query-topic overlap (rare stems weigh more).

    Both sides of an exchange count because the topic can come from either:
    the user's request names the task, the assistant's answer names the
    entities.  Document frequency is computed over exchanges, so a word
    every exchange repeats does not dominate.  Question bigrams appearing
    adjacent in an exchange get a phrase bonus ("shift rotation", "dessert
    shop"), and a later exchange wins a tie because a corrected answer
    supersedes an earlier draft of the same topic.
    """
    terms = _content_terms(q)
    ask_terms = _content_terms(_ask_text(q))
    if not terms or not pairs:
        return []
    scored = []
    df = {t: 0 for t in terms}
    for p in pairs:
        stems_seq = _stem_seq(pair_text(p))
        stems = set(stems_seq)
        p["_stems"] = stems
        p["_seq"] = stems_seq
        for t in terms:
            if t in stems:
                df[t] += 1
    n = max(1, len(pairs))
    idf = {t: math.log(1.0 + (n - df.get(t, 0) + 0.5) /
                      (df.get(t, 0) + 0.5)) for t in terms}
    prefer = _prefer_side(q)
    ask_set = set(ask_terms)
    for p in pairs:
        hit = [t for t in terms if t in p["_stems"]]
        if not hit:
            continue
        score = sum(idf[t] ** 1.5 for t in hit)
        score *= 1.0 + 0.25 * (len(hit) - 1)
        ahit = [t for t in ask_terms if t in p["_stems"]]
        score += 0.5 * sum(idf.get(t, 1.0) ** 1.5 for t in ahit)
        score += _adjacent_bonus(terms, p["_seq"], idf)
        # the strongest single-sentence match is what a follow-up points at;
        # a long list that mentions the topic in many places should not beat
        # one concise exchange that actually answers the ask
        score += 0.8 * _best_unit_score(pair_text(p), ask_terms, idf)
        if prefer:
            side = p.get(prefer) or {}
            sside = set(_stem_seq(side.get("text") or ""))
            score += 0.25 * sum(idf[t] for t in hit if t in sside)
        scored.append((score, p["index"], p))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [p for _s, _i, p in scored]

def _prefer_side(q):
    """Which side of an exchange the question asks about, when it says."""
    low = str(q or "").lower()
    if re.search(r"\b(?:i|we) (?:told|said|mentioned|used|gave|shared)\b|"
                 r"\bshow i used\b", low):
        return "user"
    if _speaker_target(q) == "assistant":
        return "assistant"
    if re.search(r"\b(?:you|your) (?:recommended|suggested|mentioned|"
                 r"provided|gave|told|said|listed)\b", low):
        return "assistant"
    return None

def _side_text(pair, side):
    t = pair.get(side) or {}
    return t.get("text") or ""

# ---- structured extractors for recalled answers -------------------------

def _table_answer(q, text, terms):
    """The cell (or column header) a table rows/columns point at.

    Two shapes: the existing row+column lookup (row label and column header
    both named), and the inverse where the question names a row label and
    an entity found inside the row, so the answer is the column header the
    entity sits under ("rotation for Admon on Sunday" in a shift table).
    """
    termset = set(terms)
    for header, rows in _table_blocks(text):
        hstems = [set(_stem_seq(h)) for h in header]
        for row in rows:
            if len(row) < 2:
                continue
            rowst = set(_stem_seq(row[0]))
            for ci, cell in enumerate(row[1:], 1):
                if not cell:
                    continue
                cst = set(_stem_seq(cell))
                if ci < len(hstems) and (hstems[ci] & termset) and (rowst & termset):
                    return cell.strip()
                if (cst & termset) and (rowst & termset) and ci < len(header):
                    head = header[ci].strip()
                    if head:
                        return head
    return None

_NUM_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
              "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
              "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
              "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
              "nineteen": 19, "twenty": 20}

_NUM_RE = r"(?:\d+(?:\.\d+)?|" + "|".join(_NUM_WORDS) + r")"
_RANGE_RE = _NUM_RE + r"\s*(?:-|–|to|or)\s*" + _NUM_RE
_PAREN_COUNT_RE = re.compile(
    r"([A-Za-z][A-Za-z -]{1,40}?)\s*\(\s*(" + _NUM_RE + r")\s*\)")
_BEFORE_COUNT_RE = re.compile(
    r"\b(" + _RANGE_RE + r")\s+((?:[A-Za-z][A-Za-z-]*\s+){0,2})([A-Za-z][A-Za-z-]*)\b")

def _count_answer(q, text, terms):
    """A count stated as 'Noun (N)' or 'N ... noun', for 'how many'."""
    if _qtype(q) != "count" and not re.search(r"\bhow many\b", q or "", re.I):
        return None
    termset = set(terms)
    for m in _PAREN_COUNT_RE.finditer(text):
        obj = m.group(1).strip()
        if set(_stem_seq(obj)) & termset:
            return m.group(2)
    for m in _BEFORE_COUNT_RE.finditer(text):
        obj = (m.group(2) + " " + m.group(3)).strip()
        if set(_stem_seq(obj)) & termset:
            # a bare "1" list marker is layout, not a count
            line_start = text.rfind("\n", 0, m.start()) + 1
            if re.match(r"\s*\d+[.)]\s*$", text[line_start:m.start()]):
                continue
            return m.group(1)
    return None

def _ratio_answer(q, text):
    if not re.search(r"\b(?:ratio|proportion)\b", q or "", re.I):
        return None
    m = re.search(r"\b\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?\b", text)
    return m.group(0).strip() if m else None

def _handle_answer(q, text):
    if not re.search(r"\b(?:instagram|handle|username|account)\b", q or "", re.I):
        return None
    text = text.replace("\\_", "_")
    m = re.search(r"@[A-Za-z0-9][A-Za-z0-9_.]*[A-Za-z0-9_]"
                  r"|(?:\b[A-Za-z0-9_.]*_[A-Za-z0-9_.]+\b)", text)
    if m:
        return m.group(0).replace("\\", "")
    return None

_PHONE_LINE_RE = re.compile(
    r"(?:phone|tel|telephone|call)[^\n:]{0,20}:?\s*"
    r"(\+?\d[\d\s()./-]{6,}\d)", re.I)
_PHONE_RE = re.compile(r"\+\d[\d\s()./-]{6,}\d|\b\d{3}[\s.-]\d{3}[\s.-]\d{4}\b")

def _phone_answer(q, text):
    if not re.search(r"\b(?:phone|telephone|call)\b", q or "", re.I):
        return None
    m = _PHONE_LINE_RE.search(text) or _PHONE_RE.search(text)
    return m.group(1).strip() if m else None

def _section_items(q, text, terms):
    """Items under a heading the question names.

    A recalled answer often has a sub-answer per entity ("Lake Charles
    Refinery:" followed by bullets).  The question names one heading; the
    answer is the labels of the bullets under it, read in order.
    """
    termset = set(terms)
    text = re.sub(r"(?<=[.;])\s+(?=\d{1,2}[.)]\s+[A-Z])", "\n", text or "")
    text = re.sub(r"(?<=:)\s+(?=\d{1,2}[.)]\s+)", "\n", text)
    lines = text.splitlines()
    best = None
    for i, line in enumerate(lines):
        m = re.match(r"^\s*(?:\d+[.)]\s*|\*\s*)?(?:\*\*)?"
                     r"([^:*#\n]{2,100}?)(?:\*\*)?:\s*$", line)
        if not m:
            continue
        head = m.group(1).strip()
        hstems = set(_stem_seq(head))
        hit = hstems & termset
        if len(hit) < min(2, len(hstems)):
            continue
        items, j = [], i + 1
        while j < len(lines):
            ln = lines[j]
            if not ln.strip():
                j += 1
                continue
            if re.match(r"^\s*(?:\d+[.)]|#)\s+\S", ln) and not \
                    re.match(r"^\s*\d+[.)]\s*$", ln):
                # next sibling heading ends this section unless it is a
                # lower-level sub-item numbered line starting with a label
                if re.match(r"^\s*\d+[.)]\s+[A-Z][^:]*:\s*", ln):
                    break
            bm = re.match(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(.+)$", ln)
            if not bm:
                if items:
                    break
                j += 1
                continue
            body = bm.group(1).strip().strip("*")
            label = re.split(r"\s+[-\u2013\u2014]\s+|:\s+", body, 1)[0]
            label = re.sub(r"\*\*", "", label).strip(" .;:")
            if label and label not in items:
                items.append(label)
            j += 1
        if items:
            cand = (len(hit), len(items), items)
            if best is None or cand[:2] > best[:2]:
                best = cand
    if not best or len(best[2]) < 2:
        return None
    items = best[2]
    if len(items) == 2:
        return "%s and %s" % (items[0], items[1])
    return "%s, and %s" % (", ".join(items[:-1]), items[-1])

def _unit_texts(text):
    """Sentences/list items, with packed inline numbered lists split apart.

    Transcripts often store several list items on one line ("1. A - ... 2.
    B - ..."); treating that line as one sentence lets the first item's label
    answer a question about the fourth.
    """
    text = re.sub(r"(?<=[.;])\s+(?=\d{1,2}[.)]\s+[A-Z\"'])",
                  "\n", text or "")
    text = re.sub(r"(?<=[:])\s+(?=\d{1,2}[.)]\s+)", "\n", text)
    return _sentences(text)

def _term_in(term, stems):
    """Exact stem hit, or a shared five-character prefix (fruit/fruity)."""
    if term in stems:
        return True
    if len(term) >= 5:
        pre = term[:5]
        return any(s.startswith(pre) or (len(s) >= 5 and term.startswith(s[:5]))
                   for s in stems)
    return False

def _units_score(q, text, terms):
    """(score, unit, index) for each sentence/list line in text."""
    units = _unit_texts(text)
    if not units:
        return []
    seqs = [_stem_seq(u) for u in units]
    df = {t: 0 for t in terms}
    for seq in seqs:
        st = set(seq)
        for t in terms:
            if _term_in(t, st):
                df[t] += 1
    n = max(1, len(units))
    idf = {t: math.log(1.0 + (n - df.get(t, 0) + 0.5) /
                      (df.get(t, 0) + 0.5)) for t in terms}
    out = []
    for i, (u, seq) in enumerate(zip(units, seqs)):
        st = set(seq)
        hit = [t for t in terms if _term_in(t, st)]
        if not hit:
            continue
        sc = sum(idf[t] for t in hit) * (1.0 + 0.25 * (len(hit) - 1))
        sc += _adjacent_bonus(terms, seq, idf)
        out.append((sc, u, i))
    out.sort(key=lambda x: (-x[0], -x[2]))
    return out

_LIST_ITEM_RE = re.compile(r"^\s*(?:\d{1,3}[.)]|[-*+])\s+(.+)$")

def _strip_item(unit):
    """A list item without its marker; prose units are returned as is."""
    m = _LIST_ITEM_RE.match(unit or "")
    return m.group(1).strip() if m else (unit or "").strip()

def _item_label(unit):
    """The head label of a list item: '5. Veja - ...' -> 'Veja'."""
    body = _strip_item(unit)
    if body.endswith(":") or body.startswith("#"):
        return ""
    q = re.match(r'^["\']([^"\']{2,160})["\']', body)
    if q:
        return q.group(1).strip()
    tail = body.split(" - ", 1)[0] if " - " in body else body
    tail = re.split(r"[:\u2013\u2014]", tail, 1)[0]
    tail = tail.strip(" .*`")
    if len(tail) > 140:
        return ""
    return tail

_GENERIC_FOCUS = frozenset("""
name names kind kinds type types one ones other others thing things
person people place places company companies store stores shop shops
restaurant restaurants hotel hotels book books movie movies film films song
songs show shows video videos item items option options example examples
""".split())

def _focus_noun(q):
    """The head noun a 'what ...' or 'which ...' question asks about."""
    m = re.search(r"\b(?:what|which)\s+(?:was\s+|is\s+|were\s+|are\s+)?"
                  r"(?:the\s+|a\s+|an\s+|that\s+|this\s+|your\s+)?"
                  r"([a-z][a-z-]+)", str(q or ""), re.I)
    if not m:
        return ""
    w = m.group(1).lower()
    return "" if w in _GENERIC_FOCUS else w

def _label_ok(q, unit, label, terms):
    """Whether a list item's head label is the answer the question asks."""
    if not label:
        return False
    low = str(q or "").lower()
    if re.search(r"\bhow (?:long|many|much|old|often)\b|"
                 r"\bwhat (?:time|date|day|year|month|colour|color|ratio|"
                 r"proportion|percent|percentage|amount|price)\b", low):
        return False
    if _qtype(q) in ("duration", "count", "money", "when"):
        return False
    focus = _focus_noun(q)
    if focus and _stem_seq(focus) and not (
            set(_stem_seq(focus)) & set(_stem_seq(label))):
        # the question asks for an attribute of the item, not the item's name
        return False
    if set(_stem_seq(label)) & set(terms):
        return True
    body = set(_stem_seq(unit))
    if len(body & set(terms)) >= min(2, len(terms)) and re.search(
            r"\b(?:name of|remind me of|tell me of|which .* (?:you|was|is)|"
            r"the one that|that .* you (?:recommended|suggested|mentioned))\b",
            low):
        return True
    return False

def _chapter_answer(q, units):
    """A 'which chapter/book/part' answer, read as its titled clause."""
    if not re.search(r"\b(?:which|what)\s+(?:chapter|book|part|section|act|"
                     r"episode)\b", q or "", re.I):
        return None
    ranked = sorted(units[:8], key=lambda x: (-x[0], x[2]))
    titled = None
    for _sc, unit, _i in ranked:
        m = re.search(r"\b((?:Chapter|Book|Part|Section|Act|Episode)\s+\d+"
                      r"[^.!?\n]{0,160})", unit)
        if not m:
            continue
        got = _trim(m.group(1), 30)
        mq = re.search(r"\btitled\s+([\"']).*?\1", got, re.I)
        if mq:
            return re.sub(r"([,;:])([\"'])", r"\2", got[:mq.end()])
        if re.search(r"\btitled\b", got, re.I):
            return got
        if titled is None:
            titled = got
    return titled

def _name_answer(q, units):
    """A name/title asked for as 'the name of X', read from a copula clause.

    "One of the best trails ... is the GR-90." -> "GR-90".
    """
    if _want(q) != "name" and not re.search(
            r"\b(?:name of|named|called|titled)\b", q or "", re.I):
        return None
    for _sc, unit, _i in units[:6]:
        body = _strip_item(unit)
        for rx in (
                r"\b(?:is|was|are|were|called|named|titled)\s+"
                r"[\"']([^\"']{2,120})[\"']",
                r"\b(?:is|was|called|named)\s+(?:the\s+)?"
                r"([A-Z0-9][A-Za-z0-9'’.-]*(?:\s+[A-Z0-9][A-Za-z0-9'’.-]*){0,4})"):
            m = re.search(rx, body)
            if m:
                v = m.group(1).strip(" .,;:")
                if v and not re.match(r"^(?:a|an|the|also|not|here)\b", v, re.I):
                    return v
    return None

def _focus_answer(q, units):
    """A value introduced by a preposition around the question's focus noun.

    "what sealant ..." over "Seal the vase with Mod Podge or another sealant"
    -> "Mod Podge or another sealant".  The ordinary reader treats the
    question's own topic words as the named entity and rejects the value as
    an echo, so the focus phrase is read directly.
    """
    focus = _focus_noun(q)
    if not focus:
        return None
    fst = set(_stem_seq(focus))
    for _sc, unit, _i in units[:4]:
        body = _strip_item(unit)
        if not (set(_stem_seq(body)) & fst):
            continue
        for m in re.finditer(
                r"\b(?:with|using|use|apply|add|mix|seal(?:ed)?\s+with)\s+"
                r"([^.;]{2,120})", body, re.I):
            got = re.split(r"\s+(?:to|for|that|which|and\s+make|so\s+that)\b",
                           m.group(1), 1)[0].strip(" ,;:()")
            if got and set(_stem_seq(got)) & fst:
                return got
        m = re.search(re.escape(focus) + r"\s*(?:is|was|:)\s*"
                      r"([^.;]{2,100})", body, re.I)
        if m:
            return m.group(1).strip(" ,;:()")
    return None

def _extract_from_side(q, text, terms):
    """Extract a value from one side of an exchange, or None."""
    qtype = _qtype(q)
    tq = _qterms(q)
    ranked = _units_score(q, text, terms)

    def first_structured(fn, whole=False):
        if whole:
            got = fn(text)
            return got
        for _sc, unit, _i in ranked[:6]:
            got = fn(_strip_item(unit))
            if got:
                return got
        return None

    # Tables and named sections are document-shaped, not sentence-shaped.
    got = _table_answer(q, text, terms)
    if got:
        return got, "table"
    if _is_collection_question(q):
        got = _section_items(q, text, terms)
        if got:
            return got, "section"
    if _qtype(q) == "count" or re.search(r"\bhow many\b", q or "", re.I):
        got = first_structured(lambda u: _count_answer(q, u, terms))
        if not got:
            got = _count_answer(q, text, terms)
        if got:
            return got, "count"
    if re.search(r"\b(?:ratio|proportion)\b", q or "", re.I):
        got = first_structured(lambda u: _ratio_answer(q, u))
        if got:
            return got, "ratio"
    if re.search(r"\b(?:instagram|handle|username|account)\b", q or "", re.I):
        got = first_structured(lambda u: _handle_answer(q, u))
        if got:
            return got, "handle"
    if re.search(r"\b(?:phone|telephone|call)\b", q or "", re.I):
        got = first_structured(lambda u: _phone_answer(q, u))
        if not got:
            got = _phone_answer(q, text)
        if got:
            return got, "phone"

    # A list item's head label is its name ("5. Veja - ..."); accept it only
    # when the label answers the question's kind, otherwise the answer is
    # inside the item's prose.
    for _sc, unit, _i in ranked[:3]:
        if _LIST_ITEM_RE.match(unit):
            label = _item_label(unit)
            if _label_ok(q, unit, label, terms):
                return label, "unit"

    got = _chapter_answer(q, ranked)
    if got:
        return got, "chapter"
    got = _focus_answer(q, ranked)
    if got:
        return got, "focus"
    want = _want(q)
    typed_want = want in ("name", "org", "person", "place", "role") or \
        want in _STRICT_WANTS
    best = None
    for sc, unit, i in ranked[:8]:
        body = _strip_item(unit)
        v = _extract(body, q, qtype, tq)
        if not v or not _plausible(v, qtype, q, tq):
            continue
        quality = sc
        if typed_want:
            quality *= 1.6 if _fits(v, want) else 0.55
        if best is None or quality > best[0]:
            best = (quality, v)
    if best:
        return best[1], "unit"
    # No typed candidate from the top units: a name after a copula can still
    # be the answer the reader's generic extractor missed.
    got = _name_answer(q, ranked)
    if got:
        return got, "name"
    return None

def _real_want(q):
    """The asked-for type, with company/brand questions overriding a stray role."""
    w = _want(q)
    if re.search(r"\b(?:company|companies|brand|brands|organization|"
                 r"organisation|business|employer|manufacturer)\b",
                 str(q or ""), re.I) and w in ("role", "what"):
        return "org"
    return w

def _dedicated(q, pair, terms):
    prefer = _prefer_side(q)
    order = ["assistant", "user"]
    if prefer == "user":
        order = ["user", "assistant"]
    results = []
    for side in order:
        got = _extract_from_side(q, _side_text(pair, side), terms)
        if got:
            results.append((side, got[0], got[1]))
    if not results:
        return None
    want = _real_want(q)
    typed = want in ("name", "org", "person", "place", "role") or \
        want in _STRICT_WANTS
    if typed:
        for side, value, kind in results:
            if _fits(value, want):
                return value, side
    return results[0][1], results[0][0]

def _read_pair(q, pair, terms, ctx, prefer=None):
    """Run the ordinary episodic reader over one exchange."""
    out = []
    u, a = pair.get("user"), pair.get("assistant")
    ordered = [a, u] if prefer == "assistant" else [u, a]
    for t in ordered:
        if t:
            out.append(dict(t))
    try:
        r = _answer_from_turns(q, out, terms, ctx, None)
    except Exception:
        _fell_back()
        return None
    if r and r[0] == "answer" and r[1]:
        return r
    return None

def _polish(q, value):
    """Drop articles from colour answers; the question asked for the color."""
    v = str(value or "").strip()
    if re.search(r"\bwhat colou?r\b", q or "", re.I):
        v = re.sub(r"^(?:a|an|the)\s+", "", v, flags=re.I)
    return v

def recall_answer(q, turns, ctx=None):
    """Answer a recall/follow-up question from the exchange it points at.

    Returns the usual ("answer", value, span) triple, or None when the
    question is not recall-shaped or no exchange yields a grounded value,
    so the caller's ordinary path is never preempted by a guess.
    """
    if os.environ.get("REBAR_DIALOGUE_RECALL", "1") == "0":
        return None
    if not is_recall_question(q):
        return None
    archive = None
    if isinstance(ctx, dict):
        try:
            archive = _all_turns(ctx)
        except Exception:
            _fell_back()
            archive = None
    pairs = build_pairs(archive or turns or [])
    if not pairs:
        return None
    ranked = rank_pairs(q, pairs)
    if not ranked:
        return None
    terms = _qterms(q)
    ordinal = _ordinal_question(q)
    ask_terms = _content_terms(_ask_text(q))
    for pair in ranked[:3]:
        if not ordinal:
            got = _dedicated(q, pair, ask_terms)
            if got:
                value = _polish(q, got[0])
                side = got[1] if len(got) > 1 else "assistant"
                t = pair.get(side) or pair.get("assistant") or {}
                return ("answer", value,
                        (t.get("text") or "", pair["file"]))
        r = _read_pair(q, pair, terms, ctx, prefer=_prefer_side(q))
        if r:
            return (r[0], _polish(q, r[1]), (r[2] if len(r) > 2 else "", pair["file"]))
    return None
