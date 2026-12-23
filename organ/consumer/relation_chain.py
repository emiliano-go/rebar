"""Relational chain answering over a flat archive of stated facts.

A question like "What is the country of citizenship of the spouse of the
author of Our Mutual Friend?" names a chain: start at the anchor (Our Mutual
Friend), apply "author", then "spouse", then "country of citizenship". A
reader that answers from one retrieved sentence stops at the first hop
("The author of Our Mutual Friend is Charles Darwin").

This module walks the chain over the archive text itself. Every hop searches
the statements that mention the current entity and one relation word, keeps
the LATEST statement (an archive is a log: a later statement supersedes an
earlier one), and extracts the object. It answers only when every hop
resolves to exactly one value, so a chain it cannot follow leaves the
ordinary answer path untouched.

It is a pure function of (question, text): no benchmark vocabulary, no
lookup table of answers, no model.
"""
import os
import re

# Relation word -> the words an archive uses to state it. Only generic
# relation vocabulary; a word missing here simply falls back to its own stem.
_SYNONYMS = {
    "author": ("author", "wrote", "written", "writer"),
    "spouse": ("spouse", "married", "husband", "wife", "partner"),
    "citizenship": ("citizen", "citizenship", "nationality"),
    "country": ("country", "citizen", "nation"),
    "birthplace": ("born", "birthplace", "birth", "created", "founded",
                   "originated", "established", "made", "comes from"),
    "born": ("born", "birthplace", "birth"),
    "sport": ("sport", "plays", "played", "athlete"),
    "position": ("position", "plays", "player"),
    "capital": ("capital",),
    "founder": ("founded", "founder"),
    "founded": ("founded", "founder"),
    "educated": ("educated", "university", "studied", "attended", "school"),
    "education": ("educated", "university", "studied", "attended", "school"),
    "location": ("located", "location", "city", "died", "lives", "based"),
    "work": ("worked", "work", "employer", "works"),
    "headquarters": ("headquarters", "located", "based"),
    "died": ("died", "death", "passed away"),
    "pass": ("died", "passed away", "death"),
    "away": ("died", "passed away", "death"),
    "religion": ("religion", "religious", "affiliated", "worships"),
    "language": ("language", "speaks", "spoke"),
    "continent": ("continent",),
    "chief": ("chief executive", "ceo", "director"),
    "executive": ("chief executive", "ceo"),
    "officer": ("chief executive", "ceo", "director"),
    "director": ("director", "led", "head"),
    "chairperson": ("chairperson", "chair", "led"),
    "leader": ("leader", "led", "head"),
    "member": ("member", "belongs"),
    "genre": ("genre",),
    "occupation": ("occupation", "works as", "profession"),
    "award": ("award", "won"),
    "party": ("party", "member of"),
    "team": ("team", "plays for"),
    "origin": ("created", "founded", "originated", "established",
               "comes from", "born", "made"),
    "official": ("official",),
    "faith": ("religion", "religious", "faith", "believes", "worships"),
    "affiliation": ("affiliated", "religion", "member", "follows", "believes"),
    "partner": ("partner", "spouse", "married", "husband", "wife"),
    "significant": ("partner", "spouse", "married", "husband", "wife"),
}

#: Answer-type nouns: the "country" in "which country ...".  They name the
#: kind of value the question wants, not a relation to walk, so a segment
#: that only carries one of them is dropped from the hop list.
_QTYPE = frozenset("""
country city state province region continent position sport religion
language capital location headquarters town village name person number
many much time date year month day week kind type place
""".split())

_STOP = frozenset("""
a an the of in to at by from with on for and or is was are were be been
what which who whom whose where when how why did does do has have had
country city person name
i my me you your he him his she her it its they them their we our us
current currently now also still
that those these there here
""".split())

_GENERIC = frozenset("""
city country state province region continent position sport religion
language capital location headquarters town village
""".split())

_LEAD = re.compile(
    r"^\s*(?:what|which|who|whom|where|when|how)\s+(?:is|was|are|were|did|"
    r"does|do|has|have|had)?\s*", re.I)


def enabled():
    """REBAR_CHAIN=0 turns the chain override off for a paired measurement."""
    return os.environ.get("REBAR_CHAIN", "1") != "0"


def _segments(question):
    """(anchor, [relations]) from the question's "of" chain, or None.

    The relations come back innermost first: the one applied directly to the
    anchor, then the next, and the outermost last.
    """
    q = str(question or "").strip().rstrip("?").strip()
    q = _LEAD.sub("", q)
    if " of " not in q.lower():
        return None
    parts = [p.strip() for p in re.split(r"\s+of\s+", q, flags=re.I)]
    if len(parts) < 2:
        return None
    anchor = _clean_entity(parts[-1])
    if not anchor:
        return None
    rels = [_relation(p) for p in reversed(parts[:-1])]
    rels = [r for r in rels if r]
    return (anchor, rels) if rels else None


def chain_shape(question):
    """True when the question names an "of" relation chain."""
    return _segments(question) is not None


def _relation(text):
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]
    return words[-1] if words else ""


def _clean_entity(text):
    s = str(text or "").strip(" .?!,;:\"'`*")
    s = re.sub(r"^(?:the|a|an)\s+", "", s, flags=re.I)
    return s


def _line_number(line):
    m = re.match(r"\s*(\d+)[.)]\s+", line)
    return int(m.group(1)) if m else -1


def _statements(text):
    """(order, line) for every statement-like line of the archive."""
    out = []
    for i, line in enumerate(str(text or "").splitlines()):
        line = line.strip()
        if len(line) < 12 or line.startswith(("#", "-", "|")):
            continue
        n = _line_number(line)
        out.append((n if n >= 0 else i, line))
    return out


def _predicates(rel):
    words = [rel]
    words.extend(_SYNONYMS.get(rel, ()))
    out = []
    for w in words:
        for piece in re.findall(r"[a-z]+", w.lower()):
            if piece not in _STOP and len(piece) > 2 and piece not in out:
                out.append(piece)
    return out


def _object_after(line, entity, preds):
    """The object of the statement, or None when the line is not one."""
    low = line.lower()
    ent = entity.lower()
    if ent not in low:
        return None
    # the predicate occurrence nearest to the end of the line is the one the
    # statement is about ("... associated with the sport of baseball")
    pos, hit = -1, ""
    for p in preds:
        j = low.rfind(p)
        if j > pos:
            pos, hit = j, p
    if pos < 0:
        return None
    tail = line[pos + len(hit):]
    # the entity may sit after the predicate ("The author of X is Y"): then
    # the value is what follows the entity, not the entity itself
    k = tail.lower().rfind(ent)
    if k >= 0:
        rest = tail[k + len(ent):]
        m = re.search(r"\b(?:is|was|are|were)\b(.*)", rest)
        if m:
            return _clean_value(m.group(1))
        return None
    return _clean_value(tail)


_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&.\-]*")


def _clean_value(text):
    """Strip prepositions and generic nouns from the front of an object."""
    s = str(text or "").strip()
    s = re.split(r"(?<=[a-z0-9])[.;]\s*$", s)[0].strip()
    for _ in range(6):
        m = _TOKEN.match(s)
        if not m:
            break
        w = m.group(0).lower().strip(".")
        if w in ("a", "an", "the", "of", "to", "in", "at", "by", "from",
                 "with", "on", "for", "as", "and") or w in _GENERIC:
            s = s[m.end():].lstrip()
            continue
        break
    s = s.strip(" .;:,")
    return s if len(s) >= 2 else None


def chain_answer(question, text, max_hops=4):
    """Follow the question's relation chain; the final entity or None."""
    got = chain_answer_with_source(question, text, max_hops=max_hops)
    return got[0] if got else None


def _chain_v1(question, text, max_hops=4):
    """Follow the question's relation chain over the archive text.

    Returns (final entity, the statement it was read from) or None: a hop
    that finds no statement, or more than one equally-latest value, ends the
    walk without an answer.
    """
    parsed = _segments(question)
    if not parsed:
        return None
    value, rels = parsed
    stmts = _statements(text)
    if not stmts:
        return None
    source = ""
    for rel in rels[:max_hops]:
        preds = _predicates(rel)
        hits = []
        for order, line in stmts:
            obj = _object_after(line, value, preds)
            if obj:
                hits.append((order, obj, line))
        if not hits:
            return None
        latest = max(o for o, _v, _l in hits)
        chosen = [(v, line) for o, v, line in hits if o == latest]
        values = {v for v, _l in chosen}
        if len(values) != 1:
            return None
        value = values.pop()
        if not value:
            return None
        source = next(line for v, line in chosen if v == value)
    return value, source


def _content_words(text):
    """Lowercased content words, pronouns and question furniture removed."""
    return [w for w in re.findall(r"[^\W_]+(?:['&.\-][^\W_]+)*",
                                 str(text).lower(), re.UNICODE)
            if w not in _STOP]


def _predicates_v2(rel):
    """Predicate words for one relation phrase, with per-word paraphrase.

    The original ``_predicates`` expands only the whole phrase, so "pass
    away" never reaches "died" and "sport associated" never reaches "plays".
    Expanding every content word keeps the mapping compositional.
    """
    words = [rel]
    for word in _content_words(rel):
        words.extend(_SYNONYMS.get(word, ()))
    out = []
    for word in words:
        for piece in re.findall(r"[a-z]+", word.lower()):
            if piece not in _STOP and len(piece) > 2 and piece not in out:
                out.append(piece)
    return out


def _drop_type(words):
    """Drop an answer-type noun ("the country" in "which country")."""
    return [w for w in words if w not in _QTYPE]


def _clean_entity2(text):
    """A candidate anchor with leading/trailing connectives removed."""
    s = str(text or "").strip(" .?!,;:\"'`*")
    for _ in range(3):
        s = re.sub(r"^(?:the|a|an|of|in|on|at|from|to|by|with)\s+", "",
                   s, flags=re.I)
    s = re.sub(r"\s+(?:of|in|on|at|from|to|by|with|the)$", "", s, flags=re.I)
    return s


_CAPS = re.compile(r"^[A-Z0-9]")
_CONNECTIVE = frozenset(
    "of the and de van von du da for in on".split())


def _entity_candidates(question, text):
    """Phrases of the question that occur in the archive, longest first.

    Capitalised runs (joined over lowercase connectives) and quoted titles
    are the anchor source.  Suffixes of a run are kept too: in "the sport
    associated with Steve Sax" the run starts at "Steve" but the archive
    names the person "Steve Sax", while in "the Tunisia national football
    team" the archive names the whole phrase.
    """
    q = str(question or "")
    low = str(text or "").lower()
    cands = []
    for m in re.finditer(r"[\"“]([^\"”]{2,60})[\"”]", q):
        cands.append(m.group(1).strip())
    toks = re.findall(r"[^\W_]+(?:['&.\-][^\W_]+)*", q, re.UNICODE)
    run = []
    for tok in toks + ["."]:
        if run and tok.lower() in _CONNECTIVE:
            run.append(tok)
        elif _CAPS.match(tok):
            run.append(tok)
        else:
            while run and run[-1].lower() in _CONNECTIVE:
                run.pop()
            if run:
                cands.append(" ".join(run))
                for i in range(1, len(run)):
                    cands.append(" ".join(run[i:]))
            run = []
    out, seen = [], set()
    for cand in sorted(cands, key=len, reverse=True):
        cand = _clean_entity2(cand)
        key = cand.lower()
        if len(cand) < 2 or key in seen:
            continue
        seen.add(key)
        if key in low:
            out.append(cand)
    return out


def _segments_v2(question, text):
    """(anchor, [relation phrases innermost first]) or None.

    The anchor is the longest question phrase the archive actually names.
    Relations come from the two sides of the anchor: the "of"-chain to its
    left (nearest first) and the predicate phrase to its right.  Left
    relations apply first because they are the subject the right-hand verb
    is said of ("the spouse of Igor ... passed away").
    """
    q = str(question or "").strip().rstrip("?").strip()
    ents = _entity_candidates(q, text)
    if not ents:
        return None
    anchor = ents[0]
    i = q.lower().rfind(anchor.lower())
    if i < 0:
        i = q.lower().find(anchor.lower())
    low = str(text or "").lower()
    tail = q[i + len(anchor):]
    for word in re.findall(r"[^\W_]+(?:['&.\-][^\W_]+)*", tail, re.UNICODE):
        longer = anchor + " " + word
        if longer.lower() in low:
            anchor = longer
        else:
            break
    left, right = q[:i], q[i + len(anchor):]
    rels = []
    for part in reversed(re.split(r"\s+of\s+", left, flags=re.I)):
        words = _drop_type(_content_words(part))
        if words:
            rels.append(" ".join(words))
    words = _drop_type(_content_words(right))
    if words:
        rels.append(" ".join(words))
    return (anchor, rels) if rels else None


_V2_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9'&.\-]*")


def _clean_value2(text):
    """Strip leading determiners, prepositions and generic nouns."""
    s = str(text or "").strip()
    s = re.split(r"(?<=[a-z0-9])[.;]\s*$", s)[0].strip()
    for _ in range(6):
        m = _V2_TOKEN.match(s)
        if not m:
            break
        w = m.group(0).lower().strip(".")
        if w in ("a", "an", "the", "of", "to", "in", "at", "by", "from",
                 "with", "on", "for", "as", "and", "is", "was", "are",
                 "were") or w in _GENERIC:
            s = s[m.end():].lstrip()
            continue
        break
    s = s.strip(" .;:,\"'`")
    return s if len(s) >= 2 else None


_QUOTED = re.compile(r"[\"“']([^\"”']{2,80})[\"”']")


def _quoted_fragment(value, line):
    """True when ``value`` is a fragment of a quoted title in ``line``.

    A reader that cuts a value out of '"The Body Scan Meditation"' returns
    'Meditation', which is capitalised and short - entity-like - but is not
    an entity the archive names.  A real answer may be quoted as a whole
    ('"Mindful.org"'), so only containment inside a longer quoted span is
    rejected.
    """
    v = str(value or "").lower()
    if not v:
        return False
    for m in _QUOTED.finditer(str(line or "")):
        inner = m.group(1).strip().lower()
        if inner == v:
            return False
        if v in inner:
            return True
    return False


_SUFFIXES = ("ization", "ations", "ation", "ments", "ment", "ness",
             "ities", "ity", "ies", "ers", "er", "ors", "or", "ing",
             "ed", "es", "s")


def _root(word):
    """A crude stem: enough for paraphrase matching, not for linguistics."""
    w = str(word or "").lower()
    for suf in _SUFFIXES:
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def _same_stem(a, b):
    """Whether two words share a stem ("developer" / "developed")."""
    ra, rb = _root(a), _root(b)
    if ra == rb:
        return True
    if len(ra) < 4 or len(rb) < 4:
        return False
    return ra.startswith(rb) or rb.startswith(ra)


def _object_from2(line, entity, preds):
    """The value the statement gives for ``entity`` under one predicate."""
    low = line.lower()
    ent = entity.lower()
    if ent not in low:
        return None
    pos, hit = -1, ""
    for m in re.finditer(r"[a-z0-9]+", low):
        word = m.group(0)
        if any(_same_stem(word, p) for p in preds) and m.start() > pos:
            pos, hit = m.start(), word
    if pos < 0:
        return None
    tail = line[pos + len(hit):]
    if ent in tail.lower():
        # "The author of X is Y": the entity sits inside the subject, so the
        # value is what follows the copula after it.
        rest = tail[tail.lower().rfind(ent) + len(ent):]
        m = re.search(r"\b(?:is|was|are|were)\b(.*)", rest)
        return _clean_value2(m.group(1)) if m else None
    if ent in line[:pos].lower():
        # entity before the predicate: the value follows it
        return _clean_value2(tail)
    return _clean_value2(tail) or _clean_value2(line[:pos])


def _chain_v2(question, text, max_hops=4):
    """Chain walk with a data-driven anchor and paraphrase-aware hops."""
    parsed = _segments_v2(question, text)
    if not parsed:
        return None
    value, rels = parsed
    stmts = _statements(text)
    if not stmts:
        return None
    source = ""
    for rel in rels[:max_hops]:
        preds = _predicates_v2(rel)
        hits = _hop_hits(stmts, value, preds)
        if not hits:
            # A hop value can carry modifiers the archive never joins to the
            # entity ("Tunisia national football team" vs a statement about
            # "Tunisia"): retry the same relation on the longest shorter
            # phrase the archive does name.
            for variant in _entity_variants(value, text):
                hits = _hop_hits(stmts, variant, preds)
                if hits:
                    value = variant
                    break
        if not hits:
            return None
        latest = max(order for order, _v, _l in hits)
        values = {}
        for _o, val, line in hits:
            if _o == latest:
                values.setdefault(val, line)
        if len(values) != 1:
            # A later statement restates the relation in several lines: keep
            # the value the archive itself uses as an entity elsewhere, and
            # refuse when that does not decide.
            known = {v: sum(1 for _o, ln in stmts if v.lower() in ln.lower())
                     for v in values}
            ranked = sorted(values, key=lambda v: -known[v])
            if len(ranked) > 1 and known[ranked[0]] == known[ranked[1]]:
                return None
            value = ranked[0]
            source = values[value]
            continue
        value, source = next(iter(values.items()))
        if not value:
            return None
    if source and _quoted_fragment(value, source):
        return None
    return value, source


def _hop_hits(stmts, entity, preds):
    """Statements giving a value for ``entity`` under ``preds``."""
    hits = []
    for order, line in stmts:
        obj = _object_from2(line, entity, preds)
        if obj:
            hits.append((order, obj, line))
    return hits


def _entity_variants(value, text):
    """Longest shorter phrases of ``value`` that the archive names."""
    words = str(value or "").split()
    if len(words) < 2:
        return []
    low = str(text or "").lower()
    original = " ".join(words).lower()
    out, seen = [], set()
    for cut in range(1, len(words)):
        for cand in (" ".join(words[cut:]), " ".join(words[:-cut])):
            key = cand.lower()
            if key == original or key in seen or key in _STOP:
                continue
            seen.add(key)
            if key in low:
                out.append(cand)
    out.sort(key=len, reverse=True)
    return out[:6]


def chain_answer_with_source(question, text, max_hops=4):
    """Follow the question's relation chain over the archive text.

    The paraphrase-aware walk runs first.  It answers whenever it resolves,
    even with a value a caller may later reject with ``entity_like``: on a
    paired measurement over a conflicting fact archive, falling back to the
    original walk after a resolved-but-unshaped value cost more correct
    answers than it recovered.  Only a walk that did not resolve hands the
    question to the original single-word-predicate walk.
    """
    got = _chain_v2(question, text, max_hops=max_hops)
    if got is not None:
        return got
    return _chain_v1(question, text, max_hops=max_hops)


def entity_like(value):
    """True when a chain value reads like an entity, not a sentence scrap.

    The guard that keeps the chain from replacing a good ordinary answer with
    a fragment: a value is entity-like when it starts with a capital or a
    digit, is short, and carries no exclamation/question punctuation.
    """
    s = str(value or "").strip()
    if not s or len(s) > 80 or len(s.split()) > 8:
        return False
    if not re.match(r"^[A-Z0-9]", s):
        return False
    if re.search(r"[!?]", s) or s.endswith((")", ":", ";")):
        return False
    return True
