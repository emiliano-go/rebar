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
    "birthplace": ("born", "birthplace", "birth"),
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
}

_STOP = frozenset("""
a an the of in to at by from with on for and or is was are were be been
what which who whom whose where when how why did does do has have had
country city person name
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


def chain_answer_with_source(question, text, max_hops=4):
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
