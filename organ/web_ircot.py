"""IRCoT-style multi-hop web reader.

One focused subquestion per hop: search, read, extract with a local
extractive QA model, then rewrite the next subquestion from the resolved
entity.  This is deliberately different from the older static hop planner:
the next query is built from *one* resolved entity, never from a five-value
pool, and a model reads the evidence instead of extracting capitalised spans.

The module is network-free: the caller owns search and fetch.  The QA model
is local and lazy-loaded; when it is unavailable the reader falls back to the
existing extractive candidates, so a fresh checkout still runs.
"""
from __future__ import annotations

import os
import re
import threading
from html import unescape
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from organ.policy_config import value as _policy_value
except ImportError:  # flat import path (script/test)
    from policy_config import value as _policy_value

from organ.web_handoff import (
    HANDOFF_BASE_CHUNKS,
    HANDOFF_CHUNK_LIMIT,
    attach_handoff,
    build_chunks,
)
from organ.web_reasoning import (
    Candidate,
    HopPart,
    HopPlan,
    Passage,
    _collect,
    _collect_aux,
    _kind_of_head,
    _no_evidence,
    _source_index,
    candidates_for,
    content_words,
    descriptor_order,
    main_index,
    norm_space,
    plan_question,
    rank_passages,
    render_brief,
    words,
)

SearchFn = Callable[[str, float], Sequence[Dict[str, Any]]]
FetchFn = Callable[[str, float], str]

_QA_MODEL_DEFAULT = str(
    _policy_value("model_ids", "qa_reader_small", "reader-small"))
_QUESTION_VERBS = frozenset({
    "win", "wins", "won", "born", "earn", "earns", "earned", "attend",
    "attends", "attended", "complete", "completes", "completed", "live",
    "lives", "lived", "play", "plays", "played", "work", "works", "worked",
    "die", "dies", "died", "marry", "marries", "married", "become",
    "becomes", "became", "found", "founded", "write", "writes", "wrote",
    "paint", "paints", "painted", "start", "starts", "started",
    "receive", "receives", "received", "get", "gets", "got",
    "recieve", "launch", "launches", "launched",
    "study", "studies", "studied", "graduate", "graduates", "graduated",
    "inaugurate", "inaugurates", "inaugurated", "hold", "holds", "held",
    "build", "builds", "built", "establish", "establishes", "established",
    "release", "releases", "released", "surround", "surrounds",
    "surrounded", "contain", "contains", "contained", "have", "has", "had",
    "host", "hosts", "hosted",
})
_VERB_BASE = {
    "attended": "attend", "attends": "attend", "completed": "complete",
    "completes": "complete", "won": "win", "wins": "win", "earned": "earn",
    "earns": "earn", "lived": "live", "lives": "live", "played": "play",
    "plays": "play", "worked": "work", "works": "work", "married": "marry",
    "marries": "marry", "became": "become", "becomes": "become",
    "founded": "found", "wrote": "write", "writes": "write",
    "painted": "paint", "paints": "paint", "started": "start",
    "starts": "start", "died": "die", "dies": "die",
    "receives": "receive", "received": "receive", "gets": "get",
    "got": "get", "studies": "study", "studied": "study",
    "launches": "launch", "launched": "launch",
    "graduates": "graduate", "graduated": "graduate",
    "inaugurates": "inaugurate", "inaugurated": "inaugurate",
    "holds": "hold", "held": "hold",
    "builds": "build", "built": "build",
    "establishes": "establish", "established": "establish",
    "releases": "release", "released": "release",
    "surrounds": "surround", "surrounded": "surround",
    "contains": "contain", "contained": "contain",
    "has": "have", "had": "have",
    "hosts": "host", "hosted": "host",
}

_QA_LOCK = threading.Lock()
_QA_SINGLETON: Optional["ExtractiveQAReader"] = None


def _main_tail_match(text: str, main_has_do: bool):
    """Find the main-clause verb that leaked into a relative/prep part.

    For a "did" question the main verb is the first base-form verb followed by
    an object/determiner ("complete their studies", "receive his degree").
    For past-participle questions ("What year was X launched?") it is the last
    suitable verb at the end of the part.
    """
    matches = list(re.finditer(r"[A-Za-z][A-Za-z'’\-]*", text))
    candidates = []
    for pos, match in enumerate(matches):
        word = match.group(0).lower().strip("?,.;:")
        if word not in _QUESTION_VERBS:
            continue
        following = ""
        if pos + 1 < len(matches):
            following = matches[pos + 1].group(0).lower().strip("?,.;:")
        base = _VERB_BASE.get(word, word)
        if main_has_do:
            if base != word:
                continue
            if following and following not in (
                    "their", "his", "her", "its", "the", "a", "an", "this",
                    "that", "these", "those", "my", "our", "your"):
                continue
            return match
        if not following or following in (
                "their", "his", "her", "its", "the", "a", "an", "this",
                "that", "these", "those", "my", "our", "your"):
            candidates.append(match)
    return candidates[-1] if candidates else None


def _clean_focus(text: str, relation: str,
                 main_has_do: bool = False) -> str:
    """Text of one hop without the main-clause verb that leaked in."""
    t = norm_space(str(text or "")).strip(" ?")
    ws = t.split()
    if not ws:
        return ""
    verbs = [i for i, w in enumerate(ws)
             if w.lower().strip("?,.;:") in _QUESTION_VERBS]
    if relation == "prep":
        if ws[-1].lower().strip("?,.;:") in _QUESTION_VERBS:
            ws = ws[:-1]
    elif relation == "rel":
        tail = None
        if (re.match(r"(?i)^(?:that|which|who|whom|whose|where|when)\b", t)
                and (main_has_do or len(verbs) >= 2)):
            tail = _main_tail_match(t, main_has_do)
        if tail is not None:
            ws = t[:tail.start()].split()
        elif len(verbs) >= 2 and not main_has_do:
            # Fall back to the old rule for relative predicates when there is
            # no clear main-clause tail.
            ws = ws[:verbs[-1]]
    return " ".join(ws).strip(" ,;")


def _target_kind_and_noun(plan: HopPlan, idx: int) -> Tuple[str, str, str]:
    """(expected kind, target noun, cleaned focus) for one descriptor hop."""
    part = plan.parts[idx]
    main_text = plan.parts[main_index(plan)].text
    main_has_do = bool(re.search(r"\b(do|does|did)\b", main_text, re.I))
    focus = _clean_focus(part.text, part.relation, main_has_do)
    low = focus.lower()
    # "whose novel won ..." asks about the novel, not the possessor.
    if low.startswith("whose "):
        tail = focus[6:].strip()
        noun = words(tail)[0] if words(tail) else part.head
        return _kind_of_head(noun), noun, focus

    main_i = main_index(plan)
    next_i = idx - 1
    # A relative clause is about its antecedent, not the object inside the
    # clause: "the country that produces tea" asks for the country, not the tea.
    kind = part.expected
    noun = part.antecedent if (part.relation == "rel" and part.antecedent) else part.head
    next_is_prep = (0 <= next_i < len(plan.parts)
                    and plan.parts[next_i].relation == "prep")
    if next_i < len(plan.parts) and (
            part.relation == "prep"
            or (part.relation == "rel" and next_is_prep)):
        nxt = plan.parts[next_i]
        if next_i != main_i:
            if nxt.expected == part.expected:
                phrase = " ".join(content_words(nxt.text))
                noun = phrase or nxt.head or noun
                kind = nxt.expected
            elif part.expected in ("name", "number", "date", "money"):
                # "at the show" modifies the next descriptor's head
                # ("performer"); use that entity kind and noun.
                kind, noun = nxt.expected, nxt.head or noun
    if part.relation == "rel" and part.antecedent and idx > 0:
        previous = plan.parts[idx - 1].text
        matches = list(re.finditer(
            r"\b" + re.escape(part.antecedent) + r"\b",
            previous, re.I))
        if matches:
            start = matches[-1].start()
            tokens = re.findall(
                r"[A-Za-z0-9][A-Za-z0-9'’.\-]*", previous[:start])
            skip = {
                "the", "a", "an", "of", "in", "on", "at", "to", "for",
                "by", "with", "from", "that", "which", "who", "and", "or",
                "was", "were", "is", "are", "be", "been", "being", "as",
                "its", "their", "his", "her", "this", "these", "those",
                "it", "in", "into",
            }
            modifiers = [t for t in tokens[-3:] if t.lower() not in skip]
            if modifiers:
                noun = " ".join(modifiers[-2:] + [part.antecedent])
    return kind, (noun or "entity"), focus


def _pick_question_word(kind: str, noun: str) -> str:
    if kind == "person":
        return "Who"
    if kind == "place":
        return "Which " + (noun or "place")
    if kind == "org":
        return "Which " + (noun or "organization")
    if kind == "number":
        return "How many"
    if kind == "date":
        return "When"
    if kind == "money":
        return "How much"
    return "Which " + (noun or "item")


def _subject_before_last_verb(text: str) -> Tuple[str, str]:
    """Split "Kickstarter's CMO appointed in 2024 attended" into subject/verb."""
    ws = text.split()
    for i in range(len(ws) - 1, -1, -1):
        if ws[i].lower().strip("?,.;:") in _QUESTION_VERBS:
            verb = ws[i].strip("?,.;:")
            return " ".join(ws[:i]), _VERB_BASE.get(verb.lower(), verb)
    return "", ""


def _needs_subject_resolution(subject: str) -> bool:
    """A possessive/proper subject like "TIME's 2024 Person of the Year"."""
    s = norm_space(subject)
    if len(s.split()) < 2:
        return False
    first = s.split()[0].lower().strip("?,.;:")
    if first in _QUESTION_VERBS:
        return False
    if first in ("that", "which", "who", "whom", "whose", "where", "when"):
        return False
    if "'s" in s or "’s" in s or "'" in s:
        return True
    caps = [w for w in words(s) if w[:1].isupper()]
    return bool(caps and len(caps) < len(s.split()) + 1)


def _relative_subject(focus: str) -> Tuple[str, str]:
    """(subject, verb) for a relative clause that names a subject to resolve."""
    low = focus.lower()
    if low.startswith("where "):
        rest = focus[6:].strip()
    elif low.startswith(("that ", "which ")):
        rest = focus.split(" ", 1)[1].strip()
        passive = re.match(
            r"(?i)^(?:was|is|were|are|had been)\s+([a-z]+)\s+by\s+(.+)$",
            rest)
        if passive:
            subject = passive.group(2).strip()
            if subject and _needs_subject_resolution(subject):
                verb = _VERB_BASE.get(
                    passive.group(1).lower(), passive.group(1).lower())
                return subject, verb
    else:
        return "", ""
    subject, verb = _subject_before_last_verb(rest)
    if subject and _needs_subject_resolution(subject):
        return subject, verb
    return "", ""


def _subject_question(subject: str, last_entity: str = "",
                      last_kind: str = "") -> str:
    s = subject.strip()
    if last_entity and last_kind == "org":
        s = re.sub(
            r"\bof\s+(?:the\s+)?(?:[A-Za-z]+\s+)*"
            r"(?:company|organization|firm|studio|network)\b",
            "of " + last_entity, s, flags=re.I)
    s = re.sub(r"\s+(?:appointed|appointed in|in)\s+\d{4}$", "", s)
    s = re.sub(r"\s+(?:was|is|were|are|did|does|do)\s*$", "", s)
    return "Who is " + s + "?"


def _hop_question_with_subject(kind: str, noun: str, focus: str,
                               subject_answer: str,
                               verb_hint: str = "") -> str:
    low = focus.lower()
    if low.startswith("where "):
        rest = focus[6:].strip()
        _subject, verb = _subject_before_last_verb(rest)
        if verb_hint:
            verb = verb_hint
        if _subject and verb:
            if noun.lower() in ("hospital", "clinic", "medical center") \
                    and verb in ("born", "live", "die"):
                return "Which " + noun + " was " + subject_answer + " " \
                    + verb + " in?"
            if noun.lower() in ("university", "school", "college") \
                    and verb in ("attend", "study", "graduate"):
                return "Which " + noun + " did " + subject_answer \
                    + " " + verb + "?"
            if noun:
                return "Which " + noun + " did " + subject_answer \
                    + " " + verb + "?"
            return "Where did " + subject_answer + " " + verb + "?"
        if noun.lower() in ("university", "school", "college"):
            return "Which " + noun + " did " + subject_answer + " attend?"
        return "Where did " + subject_answer + " " + rest + "?"
    if low.startswith(("that ", "which ")):
        rest = focus.split(" ", 1)[1].strip()
        _subject, verb = _subject_before_last_verb(rest)
        if verb:
            return "Which " + noun + " did " + subject_answer + " " + verb + "?"
    return "Which " + noun + " did " + subject_answer + " attend?"


_PERSON_ROLE_WORDS = (
    "president", "wife", "husband", "author", "ceo", "cmo", "founder",
    "director", "chair", "mayor", "governor", "senator", "coach", "dean",
    "person of the year", "performer", "singer", "actor",
)


def _final_subject(question: str) -> str:
    """A person phrase in the final question that still needs resolution."""
    q = question.rstrip(" ?")
    subject = ""
    m = re.match(r"(?i)^where did (.+?) (?:earn|complete|attend|receive|get) ", q)
    if m:
        subject = m.group(1).strip()
    m = re.match(r"(?i)^in which country was (.+?) born$", q)
    if m:
        subject = m.group(1).strip()
    m = re.match(r"(?i)^how many .+? did (.+?) (?:win|have|play|score)$", q)
    if m:
        subject = m.group(1).strip()
    low = subject.lower()
    if subject and any(role in low for role in _PERSON_ROLE_WORDS):
        return subject
    return ""


def _subquestion(plan: HopPlan, idx: int, last_entity: str,
                 kind: str, noun: str, focus: str) -> str:
    """One natural-language subquestion for the next search/QA hop."""
    low = focus.lower().strip()
    if low.startswith("whose "):
        tail = focus[6:].strip()
        return "Which " + tail + "?"
    if last_entity:
        cw = content_words(focus)
        if kind == "person":
            return "Who is the " + " ".join(cw) + " of " + last_entity + "?"
        if kind == "place":
            if noun.lower() in ("birthplace",):
                return "Where was " + last_entity + " born?"
            if noun.lower() in ("state", "birth state"):
                return "What is the birth state of " + last_entity + "?"
            return "What is the " + (noun or "location") + " of " + last_entity + "?"
        if kind == "org":
            return "Which " + (noun or "organization") + " is " + last_entity + "?"
        if kind == "number":
            return "How many " + " ".join(cw) + " did " + last_entity + " have?"
        return "What is the " + " ".join(cw) + " of " + last_entity + "?"

    if low.startswith("where "):
        rest = focus[6:].strip()
        subject, _verb = _subject_before_last_verb(rest)
        if noun.lower() in ("university", "school", "college") and subject:
            return "Which " + noun + " did " + subject + " attend?"
        return "Where did " + rest + "?"
    if low.startswith(("that ", "which ")):
        rest = focus.split(" ", 1)[1].strip()
        subject, verb = _subject_before_last_verb(rest)
        if subject and verb:
            return "Which " + noun + " did " + subject + " " + verb + "?"
        return "Which " + noun + " " + rest + "?"
    if low.startswith(("who ", "when ")):
        return focus + "?"
    if kind == "person":
        if noun.lower() == "performer" and low.startswith("at "):
            return "Who headlined " + focus[3:] + "?"
        if low.startswith(("at ", "in ", "from ", "of ", "to ", "on ", "by ")):
            return "Who is the " + noun + " " + focus + "?"
        return "Who " + focus + "?"
    if kind == "place":
        if low.startswith(("that ", "which ")):
            return "Which " + noun + " " + focus.split(" ", 1)[1] + "?"
        return "Which " + noun + " " + focus + "?"
    return _pick_question_word(kind, noun) + " " + focus + "?"


def _query_for_hop(plan: HopPlan, idx: int, last_entity: str,
                   noun: str, focus: str) -> str:
    terms = []
    if last_entity:
        terms.append(last_entity)
    else:
        terms.extend(content_words(focus))
    if noun and noun.lower() not in {t.lower() for t in terms}:
        terms.append(noun)
    if last_entity:
        terms.extend(content_words(focus))
    # Keep the query focused: one entity, the relation words, no old pool.
    return " ".join(dict.fromkeys(t for t in terms if t))[:240]


def _multi_query_enabled() -> bool:
    return os.environ.get("REBAR_WEB_MULTI_QUERY", "0").strip().lower() not in (
        "0", "false", "off", "no", "")


def _merge_search_hits(hit_lists: Sequence[Sequence[Dict[str, Any]]],
                       limit: int, keep_original: int = 0,
                       ) -> List[Dict[str, Any]]:
    """Merge result lists, never displacing the original top hits.

    The first ``keep_original`` hits of the original query stay at the top
    (so recall is only ever added, not traded away); the rest is filled by
    interleaving the remaining original hits with every variant's hits.
    """
    merged: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()

    def push(hit: Dict[str, Any]) -> bool:
        key = (str(hit.get("url") or "").strip(),
               str(hit.get("title") or "").strip().lower())
        if key in seen:
            return False
        seen.add(key)
        merged.append(hit)
        return True

    original = list(hit_lists[0]) if hit_lists else []
    for hit in original[:max(0, keep_original)]:
        push(hit or {})
    rest = [original[max(0, keep_original):]] + [
        list(h) for h in hit_lists[1:]]
    depth = max((len(h) for h in rest), default=0)
    for rank in range(depth):
        for hits in rest:
            if rank >= len(hits):
                continue
            push(hits[rank] or {})
            if limit and len(merged) >= limit:
                return merged
    return merged


def _query_variants(query: str, plan: Optional[HopPlan] = None,
                    entity: str = "", noun: str = "",
                    limit: int = 4) -> List[str]:
    """Deterministic recall variants: original, keywords, entity, qualifiers.

    Qualifiers (the original question's modifiers, time anchors and
    descriptor content words) are carried into the entity-anchored variant so
    a resolved entity alone cannot drift to a namesake (El Capitan the
    supercomputer vs. the macOS release).  No model is called here.
    """
    variants = [query.strip()]
    seen = {query.strip().lower()}

    def add(value: Any) -> None:
        text = " ".join(str(value or "").split())[:240]
        if text and text.lower() not in seen and len(variants) < limit:
            seen.add(text.lower())
            variants.append(text)

    add(" ".join(content_words(query)))
    if entity:
        add(" ".join(dict.fromkeys([entity] + content_words(noun))))
        qualifiers: List[str] = []
        if plan is not None:
            for source in (list(getattr(plan, "modifiers", []) or [])
                           + list(getattr(plan, "time_anchors", []) or [])):
                qualifiers.extend(content_words(source))
            for part in (getattr(plan, "parts", []) or []):
                qualifiers.extend(content_words(getattr(part, "text", "")))
            qualifiers.extend(content_words(getattr(plan, "question", "")))
        entity_tokens = {w.lower() for w in words(entity)}
        query_tokens = {w.lower() for w in words(query)}
        picked: List[str] = []
        for term in qualifiers:
            low = term.lower()
            if low in entity_tokens or low in picked:
                continue
            picked.append(low)
        fresh = [t for t in picked if t not in query_tokens]
        selected = (fresh + picked)[:6]
        add(" ".join([entity] + selected))
    return variants


def _search_hits(query: str, search_fn: SearchFn, timeout_s: float,
                 search_results: int, plan: Optional[HopPlan] = None,
                 entity: str = "", noun: str = "",
                 keep_original: int = 0) -> List[Dict[str, Any]]:
    """Search once by default; with REBAR_WEB_MULTI_QUERY merge variants."""
    original = list(search_fn(query, timeout_s) or [])
    if not _multi_query_enabled():
        return original
    variants = _query_variants(query, plan, entity, noun)
    lists: List[List[Dict[str, Any]]] = [original]
    for variant in variants[1:]:
        try:
            lists.append(list(search_fn(variant, timeout_s) or []))
        except Exception:
            lists.append([])
    return _merge_search_hits(
        lists, max(1, search_results), keep_original=keep_original)


def _polish_final_question(plan: HopPlan, rewritten: str) -> str:
    rewritten = re.sub(r"\s+", " ", rewritten).strip()
    rewritten = rewritten.replace(" ?", "?")
    missing_anchors = [a for a in plan.time_anchors
                       if a and a.lower() not in rewritten.lower()]
    if missing_anchors:
        rewritten = "In " + " ".join(missing_anchors) + ", " + rewritten
    missing_mods = [m for m in plan.modifiers
                    if m and m.lower() not in rewritten.lower()]
    if missing_mods:
        body = rewritten.rstrip()
        addition = " (" + "; ".join(missing_mods) + ")"
        if body.endswith("?"):
            rewritten = body[:-1].rstrip() + addition + "?"
        else:
            rewritten = body + addition
    if "yyyy-mm-dd" in (plan.format_hint or "").lower():
        years = set(re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b",
                               plan.question or ""))
        if len(years) == 1:
            year = next(iter(years))
            if year not in rewritten:
                body = rewritten.rstrip("?").rstrip()
                rewritten = body + " in " + year + "?"
    return rewritten


def _final_qual_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_FINAL_QUAL", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _title_qualifier(passage: Any) -> str:
    title = str(getattr(passage, "title", "") or "").strip()
    m = re.search(r"\(([^()]{1,40})\)", title)
    if not m:
        return ""
    qual = " ".join(m.group(1).split())
    if not qual or "disambiguation" in qual.lower():
        return ""
    return qual


def _qualified_entity(entity: str, passage: Any) -> str:
    qual = _title_qualifier(passage)
    if not qual or qual.lower() in (entity or "").lower():
        return entity
    return "%s (%s)" % (entity, qual)


_FOCUS_PREPS = ("of", "in", "from", "at", "to", "on", "by", "with", "for")
_FOCUS_SKIP = {"the", "a", "an", "this", "these", "those"}
_FOCUS_STOP = {
    "in", "of", "at", "on", "from", "during", "after", "before", "where",
    "that", "which", "who", "whose", "with", "by", "for", "to", "as",
}
_FOCUS_STRONG_SUPERLATIVES = {
    "fastest", "largest", "highest", "oldest", "biggest", "longest",
    "tallest", "smallest", "richest", "greatest", "newest", "deepest",
    "widest", "heaviest", "lowest", "youngest", "latest", "earliest",
}
_FOCUS_SUPERLATIVES = {
    "fastest", "largest", "highest", "oldest", "biggest", "longest",
    "tallest", "smallest", "richest", "greatest", "newest", "oldest",
    "deepest", "widest", "heaviest", "best", "most", "least", "lowest",
    "youngest", "latest", "earliest", "first", "last", "top", "leading",
    "main", "major", "current",
}


def _focus_type_phrase(focus: str) -> str:
    """Short type noun phrase from a descriptor ('supercomputing system')."""
    toks = re.findall(r"[A-Za-z][A-Za-z'-]*", focus or "")
    out: List[str] = []
    for tok in toks:
        low = tok.lower()
        if low in _FOCUS_STOP:
            break
        if low in _FOCUS_SKIP:
            continue
        if low in _FOCUS_SUPERLATIVES:
            continue
        if low.endswith("'s") or low.endswith("\u2019s"):
            continue
        out.append(tok)
    if 1 <= len(out) <= 2:
        return " ".join(out)
    return ""


def _verbatim_final_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_FINAL_VERBATIM", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _verbatim_final_question(plan: HopPlan,
                             resolved: Sequence[str],
                             last_entity: str) -> str:
    """Keep the original question wording and append resolved entities.

    Qualifiers are never dropped (row 38 lost 'supercomputing', row 42 lost
    the league descriptor); resolved entities are added as a parenthetical.
    """
    base = (plan.ask or "").strip()
    entities: List[str] = []
    for value in list(resolved) + ([last_entity] if last_entity else []):
        ent = norm_space(str(value or "")).strip(" .,;:?")
        if not ent or len(ent.split()) > 5:
            continue
        if ent.lower() in base.lower():
            continue
        if ent.lower() not in [e.lower() for e in entities]:
            entities.append(ent)
    if entities:
        tail = "; ".join(entities[-2:])
        body = base.rstrip()
        if body.endswith("?"):
            body = body[:-1].rstrip() + " (" + tail + ")?"
        else:
            body = body + " (" + tail + ")"
        base = body
    return _polish_final_question(plan, base)


def _final_question(plan: HopPlan, order: Sequence[int],
                    focus_by_part: Dict[int, str],
                    last_part: Optional[int], last_entity: str) -> str:
    """Rewrite the ask with one resolved entity in the last descriptor slot."""
    if last_part is None or not last_entity:
        return plan.ask
    rewritten = plan.ask
    # Drop whole resolved relative/prepositional descriptors, not only their
    # head word.  Otherwise a replaced entity leaves a dangling "studied" or
    # "where ... was born" behind.
    main = main_index(plan)
    main_text = plan.parts[main].text
    main_has_lexical = any(
        w.lower().strip("?,.;:") in _QUESTION_VERBS
        for w in main_text.split())
    main_has_do = bool(re.search(r"\b(do|does|did)\b", main_text, re.I))
    preserve_tail = bool(
        not main_has_lexical
        and (main_has_do or (
            re.match(r"(?i)^(?:in which year|what year|when)\b", plan.ask)
            and re.search(r"\b(?:was|were)\b", main_text, re.I))))
    for idx in order:
        if idx == last_part or idx == main:
            continue
        part = plan.parts[idx]
        if part.relation not in ("rel", "prep"):
            continue
        if preserve_tail:
            tail = ""
            prefix = part.text
            match = _main_tail_match(part.text, main_has_do)
            if match is not None:
                prefix = part.text[:match.start()].strip()
                tail = part.text[match.start():].strip()
            if tail:
                if prefix:
                    rewritten = re.sub(
                        re.escape(prefix), "", rewritten, count=1,
                        flags=re.I)
                continue
        clause = norm_space(part.text).strip(" ?")
        if clause:
            rewritten = re.sub(
                re.escape(clause), "", rewritten, count=1, flags=re.I)
    for idx in order:
        if idx == last_part:
            continue
        focus = focus_by_part.get(idx, "")
        if focus:
            rewritten = rewritten.replace(focus, "", 1)
    focus = focus_by_part.get(last_part, "")
    if not focus:
        return plan.ask
    part = plan.parts[last_part]
    replaced = False
    if part.relation == "rel" and part.antecedent:
        # "the country that produces tea" -> "china", not "the country china".
        pattern = (r"(?i)\bthe\s+" + re.escape(part.antecedent)
                   + r"\s+" + re.escape(focus))
        rewritten, n = re.subn(pattern, last_entity, rewritten, count=1)
        if n:
            rewritten = re.sub(r"\s+", " ", rewritten).strip()
            rewritten = rewritten.replace(" ?", "?")
            replaced = True
    if (not replaced and part.relation == "rel" and part.antecedent
            and focus.lower() in rewritten.lower()):
        # The relative clause can be separated from its antecedent by the
        # main verb ("the university founded that was attended ...").
        candidate = re.sub(
            re.escape(focus), "", rewritten, count=1, flags=re.I)
        candidate, n = re.subn(
            r"(?i)\bthe\s+" + re.escape(part.antecedent) + r"\b",
            last_entity, candidate, count=1)
        if n:
            rewritten = re.sub(r"\s+", " ", candidate).strip()
            rewritten = rewritten.replace(" ?", "?")
            replaced = True
    if not replaced:
        first = focus.split()[0].lower() if focus.split() else ""
        prep = first if first in _FOCUS_PREPS else ""
        rest = focus[len(first):].strip() if prep else focus
        type_ph = ""
        if _final_qual_enabled():
            focus_words = {w.lower() for w in re.findall(r"[A-Za-z]+", focus)}
            if focus_words & _FOCUS_STRONG_SUPERLATIVES:
                type_ph = _focus_type_phrase(rest)
        if prep:
            replacement = " ".join(
                x for x in (prep, type_ph, last_entity) if x)
        else:
            replacement = " ".join(x for x in (type_ph, last_entity) if x)
        rewritten = rewritten.replace(focus, replacement, 1)
    rewritten = re.sub(r"\s+", " ", rewritten).strip()
    rewritten = rewritten.replace(" ?", "?")
    missing_anchors = [a for a in plan.time_anchors
                       if a and a.lower() not in rewritten.lower()]
    if missing_anchors:
        rewritten = "In " + " ".join(missing_anchors) + ", " + rewritten
    missing_mods = [m for m in plan.modifiers
                    if m and m.lower() not in rewritten.lower()]
    if missing_mods:
        body = rewritten.rstrip()
        addition = " (" + "; ".join(missing_mods) + ")"
        if body.endswith("?"):
            rewritten = body[:-1].rstrip() + addition + "?"
        else:
            rewritten = body + addition
    if "yyyy-mm-dd" in (plan.format_hint or "").lower():
        years = set(re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b",
                               plan.question or ""))
        if len(years) == 1:
            year = next(iter(years))
            if year not in rewritten:
                body = rewritten.rstrip("?").rstrip()
                rewritten = body + " in " + year + "?"
    return rewritten


_MONTH_NUM = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5,
    "june": 6, "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _date_parts(text: str) -> Optional[Tuple[Optional[int], int, int]]:
    text = text or ""
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    month_names = "|".join(sorted(_MONTH_NUM, key=len, reverse=True))
    m = re.search(
        r"\b(" + month_names + r")\s+(\d{1,2})(?:st|nd|rd|th)?"
        r"(?:,?\s+(\d{4}))?\b", text, re.I)
    if m:
        return (int(m.group(3)) if m.group(3) else None,
                _MONTH_NUM[m.group(1).lower()], int(m.group(2)))
    m = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(" + month_names + r")"
        r"(?:,?\s+(\d{4}))?\b", text, re.I)
    if m:
        return (int(m.group(3)) if m.group(3) else None,
                _MONTH_NUM[m.group(2).lower()], int(m.group(1)))
    return None


def _format_answer(answer: str, plan: HopPlan,
                   passages: Sequence[Passage]) -> str:
    """Honor an explicit YYYY-MM-DD request and complete a truncated date."""
    if not answer:
        return answer
    hint = (plan.format_hint or "").lower()
    answer_parts = _date_parts(answer)
    if answer_parts is None:
        return answer
    year, month, day = answer_parts
    if year is None:
        month_names = "|".join(sorted(_MONTH_NUM, key=len, reverse=True))
        for p in passages:
            text = p.text or ""
            for m in re.finditer(
                    r"\b(" + month_names + r")\s+(\d{1,2})(?:st|nd|rd|th)?"
                    r"(?:,?\s+(\d{4}))?\b", text, re.I):
                if (_MONTH_NUM[m.group(1).lower()] == month
                        and int(m.group(2)) == day):
                    if m.group(3):
                        year = int(m.group(3))
                        break
            if year is not None:
                break
    if year is None:
        years = set(re.findall(r"\b(1[5-9]\d{2}|20\d{2})\b",
                               plan.question or ""))
        if len(years) == 1:
            year = int(next(iter(years)))
    if year is None:
        return answer
    if "yyyy-mm-dd" in hint:
        return "%04d-%02d-%02d" % (year, month, day)
    if _date_parts(answer)[0] is None:
        month_name = next(
            (name.title() for name, num in _MONTH_NUM.items()
             if num == month and len(name) > 3), str(month))
        return "%s %d, %d" % (month_name, day, year)
    return answer


def _table_cells_enabled() -> bool:
    """Additive attribute-row reader contexts (default on; =0 disables)."""
    raw = os.environ.get("REBAR_WEB_TABLE_CELLS", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _answer_norm_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_ANSWER_NORM", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _empty_hop_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_EMPTY_HOP", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _hop_hygiene_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_HOP_HYGIENE", "1")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _normalize_emitted(text: str) -> str:
    """Lowercase, strip accents and collapse hyphen/space variants."""
    import unicodedata
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.replace("\u2019", "'").replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip().strip(" .,;:")
    return s.lower()


_JUNK_SPAN_RE = re.compile(
    r"(?i)(?:-\s*wikipedia\b|\bwikipedia\b|\bbaiduwiki\b|\breposted\b|"
    r"\bwiki\s*$)")
_JUNK_TOKENS = {
    "search", "search results", "schedule", "time", "home", "menu", "login",
    "wikipedia", "wiki", "reposted", "baiduwiki", "navigation", "contents",
}
_NATIONALITY_ADJ = {
    "british", "brazilian", "american", "chinese", "french", "german",
    "indian", "italian", "japanese", "spanish", "russian", "canadian",
    "australian", "mexican", "dutch", "swedish", "norwegian", "polish",
    "turkish", "korean", "vietnamese", "indonesian", "thai", "nigerian",
    "kenyan", "egyptian", "iranian", "iraqi", "israeli", "saudi",
    "argentine", "argentinian", "portuguese", "greek", "belgian", "swiss",
    "austrian", "czech", "hungarian", "romanian", "ukrainian", "filipino",
    "malaysian", "singaporean", "pakistani", "bangladeshi", "nepali",
    "moroccan", "algerian", "tunisian", "ethiopian", "ghanaian", "scottish",
    "welsh", "irish", "english", "danish", "finnish", "icelandic", "croatian",
    "serbian", "bulgarian", "slovak", "slovenian", "estonian", "latvian",
    "lithuanian", "colombian", "peruvian", "chilean", "venezuelan", "cuban",
    "dominican", "haitian", "jamaican", "trinidadian", "bahamian",
    "panamanian", "costa rican", "guatemalan", "honduran", "salvadoran",
    "nicaraguan", "paraguayan", "uruguayan", "bolivian", "ecuadorian",
    "puerto rican", "democratic", "republican", "socialist", "liberal",
    "conservative",
}


def _hop_gate_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_HOP_GATE", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _is_nationality(low: str) -> bool:
    if low in _NATIONALITY_ADJ:
        return True
    if " " not in low and len(low) > 5 and low.endswith(("ish", "ese")):
        return True
    return False


def _hop_effective_kind(kind: str, subq: str) -> str:
    q = (subq or "").lower()
    if kind in ("person", "name", "org") and re.search(
            r"\b(where|which country|what country|which city|what city|"
            r"come from|from which|was born)\b", q):
        return "place"
    if kind in ("place", "org", "name") and re.search(r"\b(who|whom)\b", q) \
            and not re.search(r"\b(where|which|what)\b", q):
        return "person"
    return kind


def _hop_answer_ok(answer: str, kind: str, subq: str) -> bool:
    """Reject junk spans and answers of the wrong entity type."""
    text = " ".join(str(answer or "").split())
    if not text:
        return False
    low = text.lower().strip(" .,;:")
    if _JUNK_SPAN_RE.search(text) or low in _JUNK_TOKENS:
        return False
    if text.count(",") >= 2:
        return False
    eff = _hop_effective_kind(kind, subq)
    if eff in ("place", "person", "org", "name") and _is_nationality(low):
        return False
    if eff == "person" and (" and " in low or len(text.split()) > 5):
        return False
    if eff == "place" and len(text.split()) > 6:
        return False
    return True


def _slot_gate_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_SLOT_GATE", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _original_query_ranker(ranker, question: str, k: int):
    """REBAR_WEB_ORIG_QUERY_RANK: rank the whole pool by the original question.

    Off by default, in which case the hop ranker is returned unchanged.  When
    on, the hop ranker is not consulted: the pool is scored against the user's
    question and the top ``k`` go to the reader.
    """
    from organ import web_orig_query_rerank as oqr
    if oqr.mode() == "0":
        return ranker

    def ranked(pool):
        return oqr.rerank(pool, question, k)
    return ranked


def _reader_passages(ranked: Sequence["Passage"],
                     pool: Sequence["Passage"]) -> List["Passage"]:
    """Reader view: ranked top-k plus full-pool table/dd rows when enabled."""
    if not _table_cells_enabled():
        return list(ranked)
    seen = {id(p) for p in ranked}
    extra = [p for p in pool
             if getattr(p, "kind", "") in ("table", "dd")
             and id(p) not in seen]
    return list(ranked) + extra[:16]


class ExtractiveQAReader:
    """Lazy MiniLM SQuAD2 reader over ranked passages."""

    def __init__(self, model_name: Optional[str] = None,
                 local_files_only: Optional[bool] = None) -> None:
        self.model_name = model_name or os.environ.get(
            "REBAR_WEB_QA_MODEL", _QA_MODEL_DEFAULT)
        if local_files_only is None:
            local_files_only = os.environ.get(
                "REBAR_WEB_QA_LOCAL_ONLY", "1").strip().lower() not in (
                    "0", "false", "no", "off")
        self.local_files_only = local_files_only
        self._lock = threading.Lock()
        self._tried = False
        self._tok: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._rust = False
        self.error = ""
        self.last_candidates: List[Dict[str, Any]] = []
        self.max_length = int(os.environ.get("REBAR_WEB_QA_MAX_LENGTH", "384"))
        self.min_margin = float(os.environ.get("REBAR_WEB_QA_MIN_MARGIN", "0.9"))

    def _ensure(self) -> bool:
        if self._tried:
            return self._rust or self._model is not None
        with self._lock:
            if self._tried:
                return self._rust or self._model is not None
            self._tried = True
            try:
                from organ import web_cpu_runtime as _rt
                use_rust = _rt.runtime() == "rust"
            except Exception:
                _rt = None
                use_rust = False
            qa_runtime = os.environ.get(
                "REBAR_WEB_QA_RUNTIME", "").strip().lower()
            if qa_runtime in ("torch", "python", "legacy"):
                use_rust = False
            if use_rust and _rt is not None:
                ok, reason = _rt.available()
                if ok:
                    self._rust = True
                    return True
                self.error = reason
                return False
            try:
                import torch
                from transformers import AutoModelForQuestionAnswering, AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(
                    self.model_name, local_files_only=self.local_files_only)
                self._model = AutoModelForQuestionAnswering.from_pretrained(
                    self.model_name, local_files_only=self.local_files_only)
                self._model.eval()
                self._torch = torch
            except Exception as exc:  # missing cache, transformers, etc.
                self.error = "%s: %s" % (type(exc).__name__, exc)
                self._model = None
            return self._model is not None

    def _span(self, question: str, context: str) -> Tuple[str, float]:
        enc = self._tok(question, context, return_tensors="pt",
                        truncation=True, max_length=self.max_length)
        with self._torch.no_grad():
            out = self._model(**enc)
        start = out.start_logits[0]
        end = out.end_logits[0]
        # SQuAD2 models put a no-answer score on [CLS]/the first token.
        null = float(start[0] + end[0])
        best_i = int(start.argmax())
        best_j = int(end.argmax())
        if best_j < best_i:
            best_j = best_i
        score = float(start[best_i] + end[best_j]) - null
        tokens = enc["input_ids"][0]
        answer = self._tok.decode(tokens[best_i:best_j + 1]).strip()
        if not answer or answer in self._tok.all_special_tokens:
            return "", score
        return answer, score

    def _spans(self, question: str,
               contexts: Sequence[str]) -> List[Optional[Tuple[str, float]]]:
        """Per-context spans: Rust runtime by default, torch when selected."""
        if self._rust:
            from organ import web_cpu_runtime as _rt
            got = _rt.qa_spans(question, list(contexts), self.max_length)
            out: List[Optional[Tuple[str, float]]] = []
            for i in range(len(contexts)):
                if i < len(got):
                    out.append((str(got[i][0] or ""), float(got[i][1])))
                else:
                    out.append(None)
            return out
        out = []
        for context in contexts:
            try:
                out.append(self._span(question, context))
            except Exception:
                out.append(None)
        return out

    def _contexts(self, passages: Sequence[Passage],
                  question: str = "") -> List[Tuple[str, Passage]]:
        """Individual top passages plus per-URL joined windows."""
        out: List[Tuple[str, Passage]] = []
        used: set[str] = set()
        n_out = 0
        quantity = bool(_QUANTITY_Q.search(question or ""))
        for p in passages:
            if n_out >= 10:
                break
            key = p.text.lower()
            if key in used:
                continue
            if getattr(p, "kind", "") in ("title", "table", "dd"):
                # Non-prose children are recall insurance for the pool;
                # keyword-dense headlines/table rows win the margin contest
                # when they enter reader contexts (m1u, guard rows 4/14/16).
                # Exception: a quantity question may read a table/dd row
                # that carries a digit ("Children | 1" answers "how many
                # children"); a prose sentence must not be displaced.
                if not (quantity and getattr(p, "kind", "") in ("table", "dd")
                        and re.search(r"\d", p.text or "")):
                    continue
                # A bare "Children | 1" row scores 0 in the SQuAD2 reader;
                # sentence-like "Title. Children: 1" scores high enough to
                # beat prose "Aged 22" decoys ("How many children ...").
                row = p.text
                title = (getattr(p, "title", "") or "").strip()
                if " | " in row:
                    key_col, _, rest = row.partition(" | ")
                    row = "%s: %s" % (key_col.strip(), rest.strip())
                ctx_text = ("%s. %s" % (title, row)) if title else row
                used.add(key)
                out.append((ctx_text, p))
                n_out += 1
                continue
            used.add(key)
            out.append((p.text, p))
            n_out += 1
        if _table_cells_enabled():
            n_tab = 0
            for p in passages:
                if n_tab >= 8:
                    break
                # Attribute rows only: multi-cell ranking/header/nav rows and
                # dd items (whose title span answered "baiduwiki") are noisy.
                if getattr(p, "kind", "") != "table":
                    continue
                if p.text.count(" | ") != 1:
                    continue
                key = p.text.lower()
                if key in used:
                    continue
                row = p.text
                title = (getattr(p, "title", "") or "").strip()
                if " | " in row:
                    key_col, _, rest = row.partition(" | ")
                    row = "%s: %s" % (key_col.strip(), rest.strip())
                # Strip site suffixes ("..._Baiduwiki"); a title token that is
                # not part of the question gets answered as a span.
                title = re.sub(r"_[A-Za-z][A-Za-z0-9]{0,20}$", "", title)
                # A row that just repeats the page title is header debris
                # (reader answers the title token itself).
                if title and title.lower() in p.text.lower():
                    continue
                use_title = bool(title) and " " in title
                ctx_text = ("%s. %s" % (title, row)) if use_title else row
                used.add(key)
                out.append((ctx_text, p))
                n_tab += 1
        by_url: Dict[str, List[Passage]] = {}
        for p in passages:
            if getattr(p, "kind", "") in ("title", "table", "dd"):
                continue
            by_url.setdefault(p.url, []).append(p)
        for _url, rows in list(by_url.items())[:4]:
            text = " ".join(r.text for r in rows[:5])
            if text.strip():
                out.append((text, rows[0]))
        return out

    def answer(self, question: str, passages: Sequence[Passage]
               ) -> Optional[Dict[str, Any]]:
        self.last_candidates = []
        if not passages or not self._ensure():
            return None
        contexts = self._contexts(passages, question)
        try:
            spans = self._spans(question, [text for text, _ in contexts])
        except Exception as exc:
            self.error = "%s: %s" % (type(exc).__name__, exc)
            return None
        best: Optional[Dict[str, Any]] = None
        for idx, (context, passage) in enumerate(contexts):
            pair = spans[idx] if idx < len(spans) else None
            if pair is None:
                continue
            answer, score = pair
            if not answer:
                continue
            self.last_candidates.append({
                "answer": answer,
                "score": score,
                "passage": passage,
            })
            if score < self.min_margin:
                continue
            if len(answer.split()) > 12:
                continue
            if best is None or score > best["score"]:
                best = {
                    "answer": answer,
                    "score": score,
                    "passage": passage,
                    "context": context,
                }
        if (best is None
                and os.environ.get(
                    "REBAR_WEB_LEARNED_READER", "0").strip().lower() not in (
                        "0", "false", "off", "no")):
            try:
                from organ.web_learned_reader import answer as generated_answer
                text = generated_answer(question, passages, max_chars=1800)
                norm_text = norm_space(text).lower()
                support = None
                if norm_text:
                    for passage in passages:
                        haystack = norm_space(
                            str(getattr(passage, "text", "") or "") + " "
                            + str(getattr(passage, "title", "") or "")).lower()
                        if norm_text in haystack:
                            support = passage
                            break
                if support is not None:
                    best = {
                        "answer": norm_space(text),
                        "score": 1.0,
                        "passage": support,
                        "context": getattr(support, "text", ""),
                        "source": "t5_reader",
                    }
            except Exception:
                pass
        return best

    def status(self) -> Dict[str, Any]:
        return {
            "model": self.model_name,
            "local_files_only": self.local_files_only,
            "loaded": self._rust or self._model is not None,
            "available": self._rust or self._model is not None or self._ensure(),
            "error": self.error,
        }


def get_qa_reader() -> ExtractiveQAReader:
    global _QA_SINGLETON
    if _QA_SINGLETON is None:
        with _QA_LOCK:
            if _QA_SINGLETON is None:
                _QA_SINGLETON = ExtractiveQAReader()
    return _QA_SINGLETON


def _skip_redundant(part: HopPart, last_entity: str, last_kind: str) -> bool:
    """A descriptor that only points back at the entity we already resolved."""
    if not last_entity:
        return False
    if part.relation != "prep":
        return False
    return bool(last_kind and part.expected == last_kind)


def _title_hit_passage(hit: Optional[Dict[str, Any]], question: str = "",
                       hop: int = 1) -> Optional[Passage]:
    if not hit:
        return None
    title = norm_space(str(hit.get("title") or ""))
    snippet = norm_space(str(hit.get("snippet") or ""))
    text = " — ".join(part for part in (title, snippet) if part)
    if not text:
        return None
    return Passage(
        text=text,
        url=str(hit.get("url") or ""),
        title=title,
        hop=hop,
        rank=0,
        score=100.0,
    )


def _title_winner_answer(query: str, hits: Sequence[Dict[str, Any]],
                         kind: str
                         ) -> Tuple[str, Optional[Dict[str, Any]]]:
    """A direct winner title ("Switzerland's Nemo wins ...") beats list QA."""
    if kind == "place":
        if not re.match(r"(?i)^which\s+(?:country|city|state|team|club)\b",
                        query):
            return "", None
    elif kind == "person":
        if not re.match(r"(?i)^who\b", query):
            return "", None
    elif kind == "org":
        if not re.match(
                r"(?i)^which\s+(?:company|organization|team|club|studio|network)\b",
                query):
            return "", None
    else:
        return "", None
    if not re.search(r"\b(?:won|wins|winner|champion|victor)\b", query, re.I):
        return "", None
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
    patterns = (
        r"^([A-Z][A-Za-z0-9 .&'’\-]{1,60}?)'s\s+"
        r"[A-Z][A-Za-z0-9 .&'’\-]{1,80}?\s+"
        r"(?:wins|won|is the winner|takes|took)\b",
        r"^([A-Z][A-Za-z0-9 .&'’\-]{1,60}?)\s+"
        r"(?:wins|won|is the winner|beats|defeats)\b",
        r"(?:^|[:\-–—|])\s*([A-Z][A-Za-z0-9 .&'’\-]{1,60}?)\s+"
        r"(?:wins|won|is the winner|beats|defeats)\b",
    )
    for hit in hits:
        title = norm_space(str(hit.get("title") or ""))
        if not title:
            continue
        if kind == "person":
            match = re.search(
                r"^([A-Z][A-Za-z.'’\-]+(?:\s+[A-Z][A-Za-z.'’\-]+){1,4})"
                r"\s*\|\s*(.+)$", title)
            if match:
                person = match.group(1).strip(" .,'’")
                award = match.group(2)
                words = [w for w in re.findall(r"[A-Za-z0-9]+", query.lower())
                         if len(w) > 2 and w not in {
                             "who", "won", "win", "wins", "winner", "the",
                             "for", "and", "was", "were", "is", "are", "of",
                             "in", "on", "at", "to", "a", "an"}]
                if (person.lower() not in _WH_PLACEHOLDERS
                        and (not words or any(w in title.lower()
                                             or w in award.lower()
                                             for w in words))):
                    return person, hit
        haystack = title + " " + str(hit.get("url") or "")
        if years and not any(y in haystack for y in years):
            continue
        for pattern in patterns:
            match = re.search(pattern, title, re.I)
            if match:
                candidate = match.group(1).strip(" .,'’")
                low = candidate.lower()
                if candidate and low not in _WH_PLACEHOLDERS:
                    return candidate, hit
    return "", None


def _title_org_answer(query: str,
                      hits: Sequence[Dict[str, Any]]) -> str:
    """Extract a company named as the actor in a release/launch title."""
    if not re.search(r"(?i)\bcompany\b", query):
        return ""
    if not re.search(
            r"(?i)\b(?:released|launched|developed|created|built|made|"
            r"achieved|reported)\b", query):
        return ""
    actor = r"(?:released|launched|developed|created|built|made|achieved|reported)"
    for hit in hits:
        title = norm_space(str(hit.get("title") or ""))
        if not title:
            continue
        match = re.search(
            r"(?i)\b(?:company|startup|firm)\s+"
            r"([A-Z][A-Za-z0-9&.'’\-]*(?:\s+[A-Z][A-Za-z0-9&.'’\-]*){0,3})"
            r"\s+" + actor + r"\b", title)
        if match:
            return match.group(1).strip(" .,'’")
        match = re.search(
            r"^([A-Z][A-Za-z0-9&.'’\-]*(?:\s+[A-Z][A-Za-z0-9&.'’\-]*){0,3})"
            r"[’']s\s+(?:release|launch|model|ai)\b", title)
        if match:
            return match.group(1).strip(" .,'’")
    return ""


def _title_person_action_answer(
        query: str, hits: Sequence[Dict[str, Any]]
        ) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Resolve 'who headlined/performed/hosted ...' from a person title."""
    if not re.match(r"(?i)^who\b", query or ""):
        return None
    if re.search(r"(?i)\b(?:won|wins|winner|champion|victor)\b", query):
        return None
    actions = (
        r"headlin(?:e|ed|es|ing)?|perform(?:s|ed|ing)?|"
        r"star(?:s|red|ring)?|appear(?:s|ed|ing)?|host(?:s|ed|ing)?|"
        r"play(?:s|ed|ing)?|direct(?:s|ed|ing)?|wrote|written|"
        r"creat(?:e|ed|es|ing)|found(?:ed|s)?|led|leads"
    )
    if not re.search(r"(?i)\b(?:%s)\b" % actions, query):
        return None
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query.lower())
             if len(w) > 2 and w not in {
                 "who", "the", "and", "was", "were", "is", "are", "does",
                 "did", "for", "with", "from", "that", "this", "into",
                 "headlined", "headline", "performed", "perform", "hosted",
                 "host", "starred", "star", "played", "play", "directed",
                 "direct", "wrote", "written", "created", "founded"}]
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
    pattern = (
        r"^([A-Z][A-Za-z.'’\-]+(?:\s+[A-Z][A-Za-z.'’\-]+){0,3}?)"
        r"\s+(?:is|was|to)\b(?:\s+[A-Za-z0-9'’.\-]+){0,8}")
    for hit in hits:
        title = norm_space(str(hit.get("title") or ""))
        if not title:
            continue
        haystack = title + " " + str(hit.get("url") or "")
        if years and not any(y in haystack for y in years):
            continue
        if words and not any(w in title.lower() or w in haystack.lower()
                             for w in words):
            continue
        match = re.search(pattern, title)
        if not match:
            continue
        candidate = match.group(1).strip(" .,'’")
        low = candidate.lower()
        if (not candidate or low in _WH_PLACEHOLDERS
                or len(candidate.split()) > 5):
            continue
        # The action must be near the candidate; the title prefix is enough
        # for common "Person is/to ... headliner/performer" constructions.
        if not re.search(r"(?i)\b(?:%s)\b" % actions, title):
            continue
        return candidate, hit
    return None


def _superlative_entity_answer(
        query: str, passages: Sequence[Passage]
        ) -> Optional[Tuple[str, Passage]]:
    """Resolve a ranking sub-question from the sentence that names the winner."""
    if not re.match(r"(?i)^(?:what|which)\b", query or ""):
        return None
    if not re.search(
            r"(?i)\b(?:tallest|largest|oldest|highest|longest|biggest|"
            r"smallest|shortest|most populous|least populous|richest|"
            r"poorest)\b", query):
        return None
    superlative = (
        r"(?<!-)(?:tallest|largest|oldest|highest|longest|biggest|"
        r"smallest|shortest|most populous|least populous|richest|poorest)\b")
    patterns = (
        # "Magnolias Waterfront Residences ... is Thailand's tallest building."
        r"([A-Z][A-Za-z0-9 .&'’()\-]{2,90}?"
        r"(?:,\s*(?:Inc|Ltd|LLC|Corp|Co)\.?)?)\s+(?:is|was)\s+"
        r"(?:[A-Za-z0-9'’.\-]+\s+){0,4}" + superlative,
        # "The tallest building ... is Magnolias Waterfront Residences."
        r"(?i)\b" + superlative + r"\s+[^.]{0,80}?\b(?:is|was)\s+"
        r"([A-Z][A-Za-z0-9 .&'’()\-]{2,90}"
        r"(?:,\s*(?:Inc|Ltd|LLC|Corp|Co)\.?)?)",
    )
    for passage in _prose_only(passages):
        text = norm_space(passage.text)
        for pattern in patterns:
            match = re.search(pattern, text)
            if not match:
                continue
            candidate = match.group(1).strip(" .,;:'’")
            candidate = re.sub(
                r"(?i)^(?:the\s+)?(?:tallest|largest|oldest|highest|"
                r"longest|biggest|smallest|shortest|most populous|"
                r"least populous|richest|poorest)\s+"
                r"(?:[A-Za-z0-9'’.-]+\s+){1,3}",
                "", candidate).strip(" .,;:'’")
            low = candidate.lower()
            if (not candidate or len(candidate.split()) > 12
                    or low in _WH_PLACEHOLDERS
                    or low in {"inc", "inc.", "ltd", "ltd.", "llc", "corp",
                               "corp.", "co", "co."}):
                continue
            return candidate, passage
    return None


def _title_superlative_answer(
        query: str, hits: Sequence[Dict[str, Any]]
        ) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Resolve a superlative question from the subject of a ranking title."""
    if not re.match(r"(?i)^(?:what|which)\b", query or ""):
        return None
    superlative = (
        r"(?<!-)(?:tallest|largest|oldest|highest|longest|biggest|"
        r"smallest|shortest|most populous|least populous|richest|poorest)\b")
    if not re.search(r"(?i)\b" + superlative, query):
        return None
    years = set(re.findall(r"\b(?:19|20)\d{2}\b", query))
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query.lower())
             if len(w) > 2 and w not in {
                 "the", "and", "for", "with", "from", "that", "this",
                 "had", "has", "have", "was", "were", "is", "are",
                 "which", "what", "company", "building", "city"}]
    patterns = (
        r"^(.+?)\s+(?:raises?|raised|secures?|secured|begins?|began|"
        r"starts?|started|wins?|won|is|was)\b.*?\b" + superlative,
        r"^([A-Z][A-Za-z0-9 .&'’()\-]{1,70}?),\s+(?:the\s+)?"
        + superlative,
    )
    for hit in hits:
        title = norm_space(str(hit.get("title") or ""))
        if not title:
            continue
        haystack = title + " " + str(hit.get("url") or "")
        if years and not any(y in haystack for y in years):
            continue
        if not re.search(r"(?i)\b" + superlative, title):
            continue
        if words and not any(w in title.lower() or w in haystack.lower()
                             for w in words):
            continue
        for pattern in patterns:
            match = re.search(pattern, title)
            if not match:
                continue
            candidate = match.group(1).strip(" .,;:'’")
            candidate = re.sub(
                r"(?i)^(?:[A-Za-z]+\s+){0,3}(?:giant|company|firm|"
                r"startup|maker|group)\s+", "", candidate).strip(" .,;:'’")
            low = candidate.lower()
            if (not candidate or len(candidate.split()) > 8
                    or low in _WH_PLACEHOLDERS
                    or " ipo" in low or low.endswith(" ipo")):
                continue
            return candidate, hit
    return None


def _prefer_passage_date(answer: str, question: str,
                         ranked: Sequence[Passage]) -> Tuple[str, Any]:
    """A 'last time' question's own time anchor is not the event date."""
    if not re.search(r"(?i)\blast time\b", question):
        return answer, None
    months = "|".join(sorted(_MONTH_NUM, key=len, reverse=True))

    def approx_date(text: str) -> Optional[Tuple[int, int, int]]:
        parsed = _date_parts(text)
        if parsed and parsed[0]:
            return (parsed[0], parsed[1], parsed[2] or 1)
        match = re.search(
            r"\b(" + months + r")\s+(\d{4})\b", text, re.I)
        if match:
            return (int(match.group(2)),
                    _MONTH_NUM[match.group(1).lower()], 1)
        return None

    anchor = approx_date(question)
    eligible = []
    for candidate in candidates_for(
            ranked, "date", question=question, target_hop=None):
        value = str(candidate.value).strip()
        if not value or value.lower() in question.lower():
            continue
        if re.fullmatch(r"\d{4}", value):
            continue
        date = approx_date(value)
        if anchor and date and date > anchor:
            continue
        eligible.append((float(candidate.score), date or (0, 0, 0),
                         value, candidate))
    if eligible:
        eligible.sort(key=lambda item: (item[0], item[1]), reverse=True)
        value, candidate = eligible[0][2], eligible[0][3]
        return value, candidate
    return answer, None


def _prose_only(passages: Sequence[Passage]) -> List[Passage]:
    """Deterministic resolvers and the margin reader consume prose only.

    Title/table/dd children stay in the pool for recall (the phase gate
    measures pool membership) and for the Phase 3 ranker, but entering
    reader contexts or candidate extraction let keyword-dense headlines
    win the margin contest (m1u; guard rows 4/14/16 in the chunk-store
    ablation).
    """
    return [p for p in passages
            if getattr(p, "kind", "") not in ("title", "table", "dd")]


def _surface_key(text: str) -> str:
    """Lowercase letters/digits only: "Finneas O'Connell" == "finneas o ' connell"."""
    return re.sub(r"[^a-z0-9]+", "", str(text or "").lower())


def _prefer_grounded_candidate(got: Optional[Dict[str, Any]],
                               ranked: Sequence[Passage], kind: str,
                               question: str,
                               modifiers: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Prefer a high-scoring span in top evidence over an unsupported QA span."""
    if _table_cells_enabled() and got is not None:
        support = got.get("passage")
        if support is not None and getattr(support, "kind", "") in (
                "table", "dd"):
            # QA span read from an attribute-row context that only entered
            # contexts under REBAR_WEB_TABLE_CELLS; it is grounded there.
            return got
    ranked = _prose_only(ranked)
    candidates = candidates_for(
        ranked, kind, question=question, target_hop=None)
    if not candidates:
        return got
    top = max(candidates, key=lambda c: c.score)
    answer = str((got or {}).get("answer") or "").strip()
    answer_key = _surface_key(answer)
    if top.value.lower() == answer.lower():
        return got
    qa_scores = [c.score for c in candidates
                 if c.value.lower() == answer.lower()
                 or (answer_key and _surface_key(c.value) == answer_key)]
    qa_score = max(qa_scores) if qa_scores else 0.0
    if top.score >= 1.4 and (not answer or top.score >= qa_score + 0.5):
        return {
            "answer": top.value,
            "score": top.score,
            "passage": top.support[0] if top.support else None,
        }
    return got


def _heuristic_answer(question: str, passages: Sequence[Passage],
                      kind: str, query: str) -> Optional[Candidate]:
    passages = _prose_only(passages)
    candidates = candidates_for(
        passages, kind, question=query, target_hop=None)
    return candidates[0] if candidates else None


def _prefer_founding_year(answer: str, question: str,
                          ranked: Sequence[Passage]) -> Tuple[str, Any]:
    """For "year founded", the earliest dated founding beats a later merger."""
    if not re.search(r"(?i)\byear\b", question):
        return answer, None
    if not re.search(
            r"(?i)\b(?:founded|founding|established|establishment)\b",
            question):
        return answer, None
    years = []
    for candidate in candidates_for(
            _prose_only(ranked), "date", question=question, target_hop=None):
        value = str(candidate.value).strip()
        match = re.fullmatch(r"(1[0-9]{3}|20[0-9]{2})", value)
        if not match:
            continue
        year = match.group(1)
        support = " ".join(p.text for p in (candidate.support or []))
        if not re.search(
                r"(?i)(?:founded|established)[^.]{0,80}" + year
                + r"|" + year + r"[^.]{0,80}(?:founded|established)",
                support):
            continue
        years.append((int(year), candidate))
    if not years:
        return answer, None
    years.sort(key=lambda item: item[0])
    earliest = years[0][1]
    answer_years = re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", answer)
    if answer_years and int(answer_years[0]) == int(earliest.value):
        return answer, None
    return str(earliest.value), earliest


def _infobox_field_answer(
        question: str, raw_hits: Sequence[Dict[str, Any]],
        fetch_fn: Optional[FetchFn], max_pages: int, timeout_s: float
        ) -> Optional[Tuple[str, Passage]]:
    """Read a founding-year or release-date value from a page infobox."""
    if fetch_fn is None:
        return None
    q = question or ""
    kind = ""
    fields: Tuple[str, ...] = ()
    if (re.search(r"(?i)\byear\b", q)
            and re.search(
                r"(?i)\b(?:founded|founding|established|establishment)\b", q)):
        kind = "year"
        fields = ("founded",)
    elif re.search(
            r"(?i)(?:\brelease date\b|\breleased\b|\baired\b|"
            r"\bpremier(?:ed|e)\b|\bpublication date\b|"
            r"\bpublished on\b|\bwhen was .* published\b)", q):
        kind = "date"
        fields = ("released", "release_date", "airdate", "first_aired",
                  "published")
    if not kind:
        return None
    field_alt = "|".join(re.escape(f) for f in fields)
    field_re = re.compile(
        r'"(' + field_alt + r')"\s*:\s*\{\s*"wt"\s*:\s*"([^"]{0,300})"',
        re.I)
    html_re = re.compile(
        r"(?is)<th[^>]*>\s*(?:Founded|Release date|Released|Aired|"
        r"First aired|Published)\s*</th>\s*<td[^>]*>(.*?)</td>")
    for hit in list(raw_hits)[:max(1, max_pages)]:
        url = str(hit.get("url") or "").strip()
        if not url:
            continue
        try:
            body = fetch_fn(url, timeout_s) or ""
        except Exception:
            continue
        values = [m.group(2) for m in field_re.finditer(body)]
        if not values:
            match = html_re.search(body)
            if match:
                values.append(re.sub(r"<[^>]+>", " ", match.group(1)))
        for value in values:
            text = norm_space(re.sub(r"<[^>]+>", " ", value))
            if kind == "year":
                match = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", text)
                if not match:
                    continue
                answer = match.group(1)
            else:
                answer = ""
                month = re.search(
                    r"(?i)\b(January|February|March|April|May|June|July|"
                    r"August|September|October|November|December)\.?\s+"
                    r"(\d{1,2}),?\s+(\d{4})\b", text)
                if month:
                    answer = "%s-%02d-%02d" % (
                        month.group(3),
                        _MONTH_NUM[month.group(1).lower()],
                        int(month.group(2)))
                else:
                    match = re.search(
                        r"\b(\d{1,2})\s+(January|February|March|April|May|"
                        r"June|July|August|September|October|November|"
                        r"December),?\s+(\d{4})\b", text)
                    if match:
                        answer = "%s-%02d-%02d" % (
                            match.group(3),
                            _MONTH_NUM[match.group(2).lower()],
                            int(match.group(1)))
                if not answer:
                    match = re.search(
                        r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
                    if match:
                        answer = match.group(0)
                if not answer:
                    continue
            passage = Passage(
                text=("Infobox: " + text)[:400],
                url=url,
                title=norm_space(str(hit.get("title") or "")),
                hop=1, rank=0, score=100.0)
            return answer, passage
    return None


def _title_match_rank(passages: Sequence[Passage], query: str, kind: str,
                      subject: str) -> List[Passage]:
    """Prefer passages whose title names the resolved subject."""
    ranked = rank_passages(passages, query, kind, final_stage=True)
    if not subject:
        return ranked
    tokens = {w.lower().strip(".,;:'\u2019") for w in words(subject)
              if len(w) > 2}
    if not tokens:
        return ranked

    def coverage(p: Passage) -> float:
        title = {w.lower().strip(".,;:'\u2019") for w in words(p.title)}
        return len(tokens & title) / len(tokens)

    if max((coverage(p) for p in ranked), default=0.0) <= 0.0:
        return ranked
    best = max(coverage(p) for p in ranked)
    if best >= 0.66:
        ranked = [p for p in ranked if coverage(p) >= best - 1e-9]
    ranked.sort(key=lambda p: (-coverage(p), -p.score, p.rank))
    return ranked


def _expand_single_name(answer: str, passages: Sequence[Passage]) -> str:
    """Turn a bare surname into the full name present in the evidence."""
    if len(answer.split()) != 1:
        return answer
    low = answer.lower()
    for p in passages:
        text = p.title + ". " + p.text
        tail = re.search(
            r"\b" + re.escape(answer)
            + r"\s+((?:[A-Z][A-Za-z'’.\-]*\s*){1,3})", text, re.I)
        if tail:
            suffix = tail.group(1).strip()
            full = (answer.capitalize() if answer.islower() else answer) \
                + " " + suffix
            if len(full.split()) <= 4 and full.lower() != low:
                return full
        m = re.search(
            r"((?:[A-Z][A-Za-z'’.\-]*\s+){1,4})" + re.escape(answer),
            text, re.I)
        if not m:
            continue
        prefix = m.group(1).strip()
        words_before = prefix.split()
        # Keep the nearest capitalized name tokens, dropping sentence starts
        # such as "The" or "Datar became".
        keep = []
        for w in words_before[-3:]:
            if w[:1].isupper() or w.endswith("."):
                keep.append(w)
            else:
                keep = []
        if keep:
            tail = answer.capitalize() if answer.islower() else answer
            full = " ".join(keep) + " " + tail
            if len(full.split()) <= 4 and full.lower() != low:
                return full
    return answer


_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}
_QUANTITY_Q = re.compile(
    r"(?i)\b(how many|how old|how much|what year|which year|in what year|"
    r"in which year|what number|how many|year of|number of)\b")


def _digits_for_number_word(answer: str, question: str) -> str:
    """Write a lone number-word answer as digits for a quantity question.

    The official checker compares standardized text, so "three" for a
    "How many ..." question is rejected when the answer key has "3".  This
    only rewrites an exact single number word and only when the question
    asks a quantity or a year; every other answer is untouched.
    """
    word = answer.strip().lower()
    if word not in _NUMBER_WORDS:
        return answer
    if not _QUANTITY_Q.search(question or ""):
        return answer
    return _NUMBER_WORDS[word]


def _normalize_place_answer(answer: str, passages: Sequence[Passage]) -> str:
    """Repair the common "lake Candlewood" -> "Candlewood Lake" span order."""
    parts = answer.split()
    if len(parts) == 2 and parts[0].lower() == "lake":
        needle = parts[1].lower()
        for p in passages:
            m = re.search(
                r"\b([A-Z][A-Za-z0-9'’.\-]*)\s+[Ll]ake\b", p.text)
            if m and m.group(1).lower() == needle:
                return m.group(1) + " Lake"
    return answer


def _collect_ircot(hits: Sequence[Dict[str, Any]], hop: int, max_pages: int,
                   fetch_fn: Optional[FetchFn], timeout_s: float
                   ) -> List[Passage]:
    """Collect passages and include the result title as evidence.

    Search snippets often state the answer only in the title (for example
    "Person of the Year 2024: Donald Trump - TIME").  The old reader discarded
    that signal; the QA reader gets it as an extra passage.
    """
    out: List[Passage] = []
    # Snippet mode (no fetch): the title often states the answer, so keep it.
    # Fetch mode: the page body is the evidence; adding title-only passages
    # distracts the reader and leaks around the no-snippet condition.
    if fetch_fn is None:
        for rank, hit in enumerate(list(hits)):
            title = norm_space(hit.get("title") or "")
            if not title:
                continue
            url = (hit.get("url") or "").strip()
            out.append(Passage(
                text=title, url=url, title=title, hop=hop, rank=rank))
        out.extend(_collect(hits, hop, len(hits), fetch_fn, timeout_s))
    else:
        out.extend(_collect(hits, hop, max_pages, fetch_fn, timeout_s))
    return out


def _page_rerank_enabled() -> bool:
    return os.environ.get("REBAR_WEB_PAGE_RERANK", "0").strip().lower() not in (
        "0", "false", "off", "no", "")


def collect_pages_reranked(query: str, hits: Sequence[Dict[str, Any]],
                           hop: int, max_pages: int,
                           fetch_fn: Optional[FetchFn],
                           timeout_s: float) -> List[Passage]:
    """Fetch-then-rank: fetch more hits, keep children of the best pages.

    Pages are scored by the ROI decision model (max logit over the page's
    ROI texts, or parent contexts when ROI metadata is absent).  Kept
    pages' children stay in search order; the downstream ranker orders
    them.  Falls back to the top max_pages hits when the model or extra
    pages are unavailable.
    """
    if fetch_fn is None or not _page_rerank_enabled():
        return _collect_ircot(hits, hop, max_pages, fetch_fn, timeout_s)
    try:
        max_fetch = int(os.environ.get("REBAR_WEB_PAGE_RERANK_FETCH", "8"))
    except ValueError:
        max_fetch = 8
    max_fetch = max(max_pages, max_fetch)
    pool = list(hits or [])[:max_fetch]
    try:
        passages = _collect_ircot(pool, hop, max_fetch, fetch_fn, timeout_s)
    except Exception:
        return _collect_ircot(hits, hop, max_pages, fetch_fn, timeout_s)
    groups: Dict[str, List[Passage]] = {}
    for p in passages:
        groups.setdefault(p.url or "", []).append(p)
    urls = [u for u in groups if u]
    if len(urls) <= max_pages:
        return passages
    texts: List[List[str]] = []
    for u in urls:
        rois = []
        for p in groups[u]:
            if getattr(p, "roi_text", ""):
                rois.append(p.roi_text)
            elif (getattr(p, "parent_text", "")
                  and getattr(p, "kind", "") not in ("title", "table", "dd")):
                rois.append(p.parent_text)
        if not rois:
            rois = [p.text for p in groups[u][:3]]
        texts.append(rois[:8])
    try:
        from organ.web_roi_ranker import score as roi_score
        scored = []
        for rois in texts:
            vals = roi_score(query, rois)
            scored.append(max(vals) if vals else -1e9)
    except Exception:
        keep = set(urls[:max_pages])
        return [p for p in passages if p.url in keep]
    order = sorted(range(len(urls)), key=lambda i: (-scored[i], i))
    keep = {urls[i] for i in order[:max_pages]}
    kept = [p for p in passages if p.url in keep]
    return kept or passages


_URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.I)
_SUMMARY_RE = re.compile(
    r"(?i)(?:^|[^a-z])(tl;?dr|tldr|summar(?:y|ize|ise)|key points?|"
    r"main points?|outline)(?:[^a-z]|$)")
_PAGE_REF_RE = re.compile(
    r"(?i)\b(?:this|that|the|above|linked|following)\s+"
    r"(?:page|article|post|blog(?:\s+post)?|site|webpage|website|link|url)\b")
_PAGE_HINT_RE = re.compile(
    r"(?i)\([^)]*(?:blog|post|article|page|link|website|url)[^)]*\)")
_PAYWALL_RE = re.compile(
    r"(?i)(?:subscribe to (?:continue|read)|sign in to (?:continue|read)|"
    r"create a (?:free )?account to (?:continue|read)|paid subscribers only|"
    r"premium content)")


def _extract_request_urls(question: str, urls: Optional[Sequence[str]] = None,
                          context: str = "") -> List[str]:
    found: List[str] = []
    for text in (question or "", context or ""):
        found.extend(m.group(0) for m in _URL_RE.finditer(text))
    found.extend(str(u) for u in (urls or []) if str(u).strip())
    out: List[str] = []
    for raw in found:
        url = raw.strip().strip(".,;:!?)]}>\"'")
        if not url.lower().startswith(("http://", "https://")):
            continue
        if url not in out:
            out.append(url)
    return out


def _digest_query(question: str) -> str:
    """Question text stripped of page/summary instructions and URLs."""
    q = _URL_RE.sub(" ", question or "")
    q = _PAGE_HINT_RE.sub(" ", q)
    q = re.sub(r"(?i)\b(?:please|can you|could you|give me|provide|write|"
               r"make|show me|get|create)\b", " ", q)
    q = re.sub(r"(?i)\b(?:the\s+)?(?:tl;?dr|tldr|summary|summarize|summarise|"
               r"overview|outline|key points|main points)\b"
               r"(?:\s+(?:of|for|about|on))?\s*:?", " ", q)
    q = _PAGE_REF_RE.sub(" ", q)
    q = re.sub(r"(?i)\b(?:say|says|discuss|cover|covers|contain|contains)\s+"
               r"about\b", " ", q)
    return norm_space(q).strip(" .,:;?!")


def _page_qa_query(question: str) -> str:
    q = _URL_RE.sub(" ", question or "")
    q = _PAGE_HINT_RE.sub(" ", q)
    return norm_space(q)


_TOPIC_STOP = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "from", "with",
    "by", "and", "or", "about", "into", "over", "under", "is", "are", "was",
    "were", "be", "been", "being", "do", "does", "did", "what", "which", "who",
    "whom", "whose", "where", "when", "why", "how", "can", "could", "should",
    "would", "will", "may", "might", "please", "give", "me", "tell", "show",
    "summary", "summarize", "summarise", "tldr", "tl;dr", "overview", "key",
    "points", "main", "guide", "guides", "tips", "best", "top", "ways",
    "explain", "explained", "article", "page", "post", "blog", "review",
})


def _topic_terms(text: str) -> List[str]:
    out = []
    for tok in re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", str(text or "").lower()):
        if tok in _TOPIC_STOP or len(tok) < 2:
            continue
        if tok not in out:
            out.append(tok)
    return out


def _topic_queries(question: str) -> List[str]:
    """2-3 simple topic wordings; no first-page feedback loop."""
    clean = _digest_query(question)
    if not clean:
        return []
    out = [clean]
    terms = " ".join(_topic_terms(clean))
    if terms and terms.lower() != clean.lower() and terms not in out:
        out.append(terms)
    if len(out) < 2 and not re.match(
            r"(?i)^(?:what|who|where|when|why|how|which|is|are|does|do|did|"
            r"can|should|will)\b", clean):
        out.append("what is " + clean)
    return out[:3]


def _url_domain(url: str) -> str:
    match = re.match(r"(?i)^https?://([^/]+)", str(url or "").strip())
    if not match:
        return ""
    host = match.group(1).lower()
    return host[4:] if host.startswith("www.") else host


def _select_topic_hits(hit_lists: Sequence[Sequence[Dict[str, Any]]],
                       max_pages: int) -> List[Dict[str, Any]]:
    """Round-robin query results, prefer distinct domains and URLs."""
    lists = [list(hl or []) for hl in hit_lists]
    if not lists:
        return []
    merged: List[Dict[str, Any]] = []
    seen_urls = set()
    for rank in range(max(len(hl) for hl in lists)):
        for hl in lists:
            if rank >= len(hl):
                continue
            hit = hl[rank]
            url = str(hit.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            merged.append(hit)
    out: List[Dict[str, Any]] = []
    used_urls = set()
    used_domains = set()
    for hit in merged:
        dom = _url_domain(str(hit.get("url") or ""))
        if dom and dom in used_domains:
            continue
        out.append(hit)
        used_urls.add(str(hit.get("url") or "").strip())
        if dom:
            used_domains.add(dom)
        if len(out) >= max_pages:
            return out[:max_pages]
    for hit in merged:
        url = str(hit.get("url") or "").strip()
        if url in used_urls:
            continue
        out.append(hit)
        used_urls.add(url)
        if len(out) >= max_pages:
            break
    return out[:max_pages]


class _DigestMetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self.description = ""
        self.headings: List[str] = []
        self._in_title = False
        self._heading = ""
        self._buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            data = {str(k).lower(): str(v or "") for k, v in attrs}
            key = (data.get("name") or data.get("property") or "").lower()
            if key in ("description", "og:description") and data.get("content"):
                if not self.description:
                    self.description = data["content"]
        elif tag in ("h1", "h2", "h3"):
            self._heading = tag
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        elif tag == self._heading:
            text = norm_space(unescape("".join(self._buf)))
            if text:
                self.headings.append(text)
            self._heading = ""
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._heading:
            self._buf.append(data)


def _digest_page_meta(body: str) -> Dict[str, Any]:
    meta = _DigestMetaParser()
    try:
        meta.feed(body or "")
    except Exception:
        pass
    return {
        "title": norm_space(unescape(meta.title)),
        "description": norm_space(unescape(meta.description)),
        "headings": [norm_space(unescape(h)) for h in meta.headings if h],
    }


def _extract_html_title(body: str, fallback: str = "") -> str:
    if not body:
        return fallback
    match = re.search(r"(?is)<title[^>]*>(.*?)</title>", body)
    if match:
        title = norm_space(re.sub(r"<[^>]+>", " ", match.group(1)))
        if title:
            return title
    return fallback


def _cached_fetcher(fetch_fn: Optional[FetchFn]) -> Optional[FetchFn]:
    """Per-run fetch dedupe: one underlying call per normalized URL."""
    if fetch_fn is None:
        return None
    cache: Dict[str, str] = {}

    def cached(url: str, timeout_s: float) -> str:
        key = str(url or "").strip()
        if not key:
            return ""
        if key in cache:
            return cache[key]
        try:
            body = fetch_fn(key, timeout_s) or ""
        except Exception:
            body = ""
        cache[key] = str(body)
        return cache[key]

    return cached


def _digest_abstain(question: str, mode: str, query: str, reason: str,
                    urls: Sequence[str] = ()) -> Dict[str, Any]:
    out = _no_evidence(question, reason)
    out["mode"] = mode
    out["abstain_reason"] = reason
    out["final_question"] = question
    out["final_query"] = query
    out["value"] = ""
    if urls:
        out["sources"] = [{"index": i, "url": u, "title": u}
                          for i, u in enumerate(urls, 1)]
    return out


def _route_web_request(question: str, urls: Optional[Sequence[str]] = None,
                       context: str = "", mode: Optional[str] = None
                       ) -> Tuple[str, List[str], bool, str]:
    """Rule-based request routing: page (seed URLs) / summary / qa."""
    requested = str(mode or "").strip().lower()
    seed_urls = _extract_request_urls(question, urls, context)
    summary_requested = bool(_SUMMARY_RE.search(question or ""))
    if requested in ("page", "summary"):
        route = requested
    elif requested == "qa":
        route = "qa"
    elif seed_urls:
        route = "page"
    elif summary_requested:
        route = "summary"
    else:
        route = "qa"
    return route, seed_urls, summary_requested, _digest_query(question)


def _digest_pages(
    hits: Sequence[Dict[str, Any]],
    fetch_fn: Optional[FetchFn],
    max_pages: int,
    timeout_s: float,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Fetch pages once each and clean them for document-level handoff.

    Includes title, meta description, and h1-h3 headings (deduped) before body
    paragraphs so summaries can use structure; page QA still ranks chunks.
    """
    from organ.web_reasoning import _clean_html
    from organ.web_research import chunk_page_text
    pages: List[Dict[str, Any]] = []
    paywall_seen = False
    for hit in list(hits)[:max(1, max_pages)]:
        url = str(hit.get("url") or "").strip()
        body = ""
        if fetch_fn is not None and url:
            try:
                body = fetch_fn(url, timeout_s) or ""
            except Exception:
                body = ""
        meta = _digest_page_meta(body) if body else {
            "title": "", "description": "", "headings": []}
        title = norm_space(str(hit.get("title") or "")) or meta["title"] or \
            _extract_html_title(body, url)
        text = (_clean_html(body) if "<" in body
                else str(body or "")).strip()
        if not text:
            text = norm_space(str(
                hit.get("snippet") or hit.get("content") or
                hit.get("description") or ""))
        blocked = bool(_PAYWALL_RE.search(body or "") or
                       _PAYWALL_RE.search(text or ""))
        paywall_seen = paywall_seen or blocked
        if not text:
            continue
        body_paragraphs: List[str] = []
        for line in (ln.strip() for ln in text.splitlines()):
            if not line:
                continue
            if len(line) <= 700:
                body_paragraphs.append(line)
            else:
                body_paragraphs.extend(chunk_page_text(line, max_chars=550))
        if not body_paragraphs:
            body_paragraphs = chunk_page_text(text, max_chars=550) or [text]
        body_joined = " ".join(body_paragraphs).lower()
        meta_lines: List[str] = []
        desc = norm_space(meta.get("description") or "")
        if desc and desc.lower() not in body_joined:
            meta_lines.append(desc)
        seen_heads = {title.lower()} if title else set()
        for heading in meta.get("headings") or []:
            low = heading.lower()
            if not heading or low in seen_heads or low in body_joined:
                continue
            seen_heads.add(low)
            meta_lines.append(heading)
            if len(meta_lines) >= 10:
                break
        paragraphs: List[str] = []
        if title:
            paragraphs.append(title)
        paragraphs.extend(meta_lines)
        paragraphs.extend(body_paragraphs)
        # drop exact duplicates while keeping first occurrence
        deduped: List[str] = []
        seen_text = set()
        for para in paragraphs:
            key = para.lower()
            if not para or key in seen_text:
                continue
            seen_text.add(key)
            deduped.append(para)
        paragraphs = deduped
        passages = [Passage(text=para, url=url, title=title, hop=1,
                            rank=i, kind="prose")
                    for i, para in enumerate(paragraphs) if para]
        if passages:
            pages.append({"url": url, "title": title, "text": text,
                          "blocked": blocked, "passages": passages})
    return pages, paywall_seen


def _run_digest_request(
    question: str,
    mode: str,
    urls: Sequence[str],
    query: str,
    summary: bool,
    search_fn: SearchFn,
    fetch_fn: Optional[FetchFn],
    max_pages: int,
    timeout_s: float,
    trace: Optional[Callable[[Dict[str, Any]], None]],
) -> Dict[str, Any]:
    """Fetch seed pages (or search for a topic) and return document evidence.

    The composer owns prose; this mode never forces a short extractive answer.
    Summaries keep document order; page QA adds lexical ranking.  Fetching is
    deduped by the entrypoint's per-run cache, so each URL is read once.
    """
    page_ref = bool(_PAGE_REF_RE.search(question or ""))
    if not urls and not query:
        return _digest_abstain(
            question, mode, query,
            "page reference without URL or context" if page_ref
            else "no page URL provided")
    hits: List[Dict[str, Any]] = []
    queries: List[str] = []
    if urls:
        for url in urls[:max(1, max_pages)]:
            hits.append({"title": "", "url": url, "snippet": ""})
    else:
        queries = _topic_queries(question) or ([query] if query else [])
        hit_lists: List[List[Dict[str, Any]]] = []
        for variant in queries:
            try:
                found = list(search_fn(variant, timeout_s) or [])
            except Exception:
                found = []
            hit_lists.append(found)
        if not any(hit_lists):
            return _digest_abstain(question, mode, query,
                                   "no search results", urls)
        hits = _select_topic_hits(hit_lists, max(1, max_pages))
    if not hits:
        return _digest_abstain(question, mode, query,
                               "no search results" if not urls
                               else "fetch failed or no readable text", urls)

    pages, paywall_seen = _digest_pages(
        hits, fetch_fn, max_pages, timeout_s)
    total_chars = sum(len(p["text"]) for p in pages)
    if paywall_seen and total_chars < 600:
        return _digest_abstain(question, mode, query,
                               "page blocked by paywall/login", urls)
    if not pages:
        return _digest_abstain(question, mode, query,
                               "fetch failed or no readable text", urls)

    page_lists = [p["passages"] for p in pages]
    if summary:
        per_cap = max(4, HANDOFF_CHUNK_LIMIT // max(1, len(page_lists)))
        ordered: List[Passage] = []
        for plist in page_lists:
            ordered.extend(plist[:per_cap])
        ordered = ordered[:HANDOFF_CHUNK_LIMIT]
        chunks = build_chunks(
            ordered, support=ordered[0], limit=HANDOFF_CHUNK_LIMIT,
            base_limit=HANDOFF_CHUNK_LIMIT)
    else:
        ordered = [p for plist in page_lists for p in plist]
        chunks = build_chunks(
            ordered, support=ordered[0], limit=HANDOFF_CHUNK_LIMIT,
            pool=ordered, query=_page_qa_query(question),
            base_limit=min(8, HANDOFF_CHUNK_LIMIT))

    sources: List[Dict[str, Any]] = []
    for c in chunks:
        _source_index(sources, str(c.get("url") or ""),
                      str(c.get("title") or ""))
    evidence: List[Dict[str, Any]] = []
    for c in chunks[:12]:
        citation = "S%d" % _source_index(
            sources, str(c.get("url") or ""), str(c.get("title") or ""))
        evidence.append({
            "text": str(c.get("text") or ""),
            "citation": citation,
            "url": str(c.get("url") or ""),
            "title": str(c.get("title") or ""),
        })
    kind = "summary" if summary else "page"
    try:
        format_hint = plan_question(question).format_hint
    except Exception:
        format_hint = ""
    if trace is not None:
        trace({
            "role": mode,
            "hop": 1,
            "part": None,
            "subquestion": question,
            "query": query,
            "expected": kind,
            "target": "",
            "passages": list(ordered),
            "ranked": list(ordered[:16]),
            "answer": "",
            "score": None,
            "kind": kind,
            "final": True,
        })
    return {
        "status": "done",
        "tool": "web_reasoning",
        "mode": mode,
        "question": question,
        "answer": "",
        "answer_raw": "",
        "kind": kind,
        "confidence": "medium",
        "evidence": evidence,
        "alternatives": [],
        "sources": sources,
        "hops": [{
            "index": 1,
            "role": mode,
            "subquestion": question,
            "query": query,
            "expected": kind,
            "resolved": [],
            "evidence": ordered[0].text,
            "sources": [src["index"] for src in sources],
        }],
        "resolved": [],
        "final_query": query,
        "queries": queries,
        "final_question": question,
        "plan": {"ask": question, "final_kind": kind, "parts": []},
        "error": "",
        "qa": {},
        "chunks": chunks,
        "candidates": [],
        "format_hint": format_hint,
        "abstain_recommended": False,
        "abstain_reason": "",
        "confidence_signals": {
            "all_hops_resolved": False,
            "hops_resolved": 0,
            "hops_expected": 0,
            "grounded": False,
            "reader_score": None,
            "n_candidates": 0,
            "n_chunks": len(chunks),
        },
        "value": "",
    }


def _direct_question_kind(question: str) -> str:
    """Yes/no and explicit A-or-B questions bypass multi-hop decomposition."""
    text = (question or "").strip()
    if re.match(
            r"(?i)^(?:are|were|is|was|do|does|did|can|could|has|have|had|"
            r"will|would|should|may|might)\b", text):
        return "yesno"
    low = text.lower()
    if (" or " in low and re.search(r"(?i)\b(?:who|which)\b", text)
            and re.search(
                r"(?i)\b(?:older|younger|more|less|higher|lower|larger|"
                r"smaller|bigger|better|worse|from|was|is|are|between|"
                r"earlier|later|first|last)\b", text)):
        return "choice"
    return ""


def _choice_options(question: str) -> List[str]:
    match = re.search(
        r"(?:,|:)\s*([^,?]+?)\s+or\s+([^,?]+?)\s*\??$",
        question or "", re.I)
    if not match:
        return []
    return [match.group(1).strip(), match.group(2).strip()]


_WH_PLACEHOLDERS = frozenset({
    "who", "what", "which", "where", "when", "why", "how",
})


def _invalid_resolved(resolved: Sequence[str]) -> bool:
    return any(
        str(value).strip(" ?,.;:").lower() in _WH_PLACEHOLDERS
        for value in resolved)


def _render_result_value(result: Dict[str, Any]) -> str:
    """Default to the grounded verbose card; allow the old brief renderer."""
    style = os.environ.get("REBAR_WEB_ANSWER_STYLE", "explain").strip().lower()
    if style == "brief" or not result.get("evidence"):
        return render_brief(result)
    if os.environ.get("REBAR_ANSWER_HEAD", "1").strip().lower() not in (
            "0", "false", "off", "no", ""):
        try:
            from organ.answer_head import compose_web_result
            composed = compose_web_result(result, style=style)
            if composed.prose:
                return composed.prose
        except Exception:
            pass
    if os.environ.get("REBAR_WEB_ANSWER_GENERATOR", "1").strip().lower() not in (
            "0", "false", "off", "no", ""):
        try:
            from organ.web_answer_generator import generate, project_short
            text = generate(
                str(result.get("final_question")
                    or result.get("question") or ""),
                str(result.get("answer") or ""),
                result.get("evidence") or [])
            text = str(text or "").strip()
            if _generated_answer_ok(text, result):
                from organ.web_answer_packet import render_answer_sources
                block = render_answer_sources(result)
                return (text + ("\n\n" + block if block else "")).strip()
        except Exception:
            pass
    from organ.web_answer_packet import render_answer_card
    return render_answer_card(result, style=style)


def _surface_loose(value: str) -> str:
    return " ".join("".join(ch if ch.isalnum() else " "
                            for ch in str(value or "").lower()).split())


def _generated_answer_ok(text: str, result: Dict[str, Any]) -> bool:
    """Only accept a generated answer that keeps the short answer and cites."""
    import re as _re
    if not text or not _re.search(r"\[S\d+\]", text):
        return False
    try:
        from organ.web_answer_generator import project_short
        projected = project_short(text)
    except Exception:
        return False
    answer = str(result.get("answer") or "")
    return _surface_loose(projected) == _surface_loose(answer)


def _direct_answers(question: str, search_fn: SearchFn,
                    fetch_fn: Optional[FetchFn], kind: str,
                    max_pages: int, timeout_s: float,
                    search_results: int, hop_passages: int,
                    qa: ExtractiveQAReader) -> Dict[str, Any]:
    """One search/read pass for questions the hop planner does not model."""
    query = question.strip()
    try:
        hits = list(search_fn(query, timeout_s) or [])[:max(1, search_results)]
    except Exception as exc:
        out = _no_evidence(question, "direct search failed")
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
        out["value"] = ""
        return out
    passages = collect_pages_reranked(
        question, hits, 1, max_pages, fetch_fn, timeout_s)
    final_kind = "bool" if kind == "yesno" else "name"
    ranked = rank_passages(passages, query, final_kind)[:hop_passages]
    got = qa.answer(query, _reader_passages(ranked, passages))
    answer = (got.get("answer") if got else "") or ""
    answer = answer.strip()
    options = _choice_options(question) if kind == "choice" else []
    if options:
        matched = next(
            (opt for opt in options
             if answer.lower() in opt.lower() or opt.lower() in answer.lower()),
            "")
        if not matched:
            counts = {}
            for opt in options:
                needle = opt.lower()
                counts[opt] = sum(
                    p.text.lower().count(needle) for p in ranked[:5])
            matched = max(options, key=lambda opt: counts.get(opt, 0))
        answer = matched
        got = {"answer": answer, "score": 1.0,
               "passage": got.get("passage") if got else None}
    if kind == "yesno" and answer.lower() not in ("yes", "no"):
        low = answer.lower()
        if re.search(r"\b(?:not|no|neither|different|differ)\b", low):
            answer = "no"
        elif re.search(r"\b(?:same|both|yes|agree|shared|common)\b", low):
            answer = "yes"
    if not answer:
        out = _no_evidence(question, "no answer in direct read")
        out["hops"] = [{
            "index": 1, "role": "direct", "subquestion": question,
            "query": query, "resolved": [], "sources": [],
        }]
        out["value"] = ""
        return out
    sources: List[Dict[str, Any]] = []
    support = got.get("passage") if got else None
    if support is None and ranked:
        support = ranked[0]
    evidence = []
    if support is not None:
        evidence.append({
            "text": support.text,
            "citation": _source_index(sources, support.url, support.title),
            "url": support.url,
            "title": support.title,
        })
    for p in ranked[:3]:
        if support is not None and p.text == support.text:
            continue
        evidence.append({
            "text": p.text,
            "citation": _source_index(sources, p.url, p.title),
            "url": p.url, "title": p.title,
        })
    result = {
        "status": "done",
        "mode": "qa",
        "question": question,
        "answer": answer,
        "kind": final_kind,
        "confidence": "medium",
        "evidence": evidence,
        "alternatives": [],
        "sources": sources,
        "hops": [{
            "index": 1, "role": "direct", "subquestion": question,
            "query": query, "expected": final_kind, "resolved": [answer],
            "evidence": support.text if support is not None else "",
            "sources": [src["index"] for src in sources],
        }],
        "resolved": [answer],
        "final_query": query,
        "final_question": question,
        "plan": {"ask": question, "final_kind": final_kind, "parts": []},
        "error": "",
        "abstain_reason": "",
        "qa": qa.status() if hasattr(qa, "status") else {},
    }
    attach_handoff(
        result, answer_surface=answer, got=got, ranked=ranked,
        passages=passages, pool=passages,
        qa_candidates=list(getattr(qa, "last_candidates", []) or []),
        format_hint="", resolved=[answer], hops_expected=1)
    result["value"] = _render_result_value(result)
    return result



def _hop_spec_enabled() -> bool:
    raw = os.environ.get("REBAR_WEB_HOP_SPEC", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def _hop_spec_run(
    question: str,
    plan: HopPlan,
    specs: Sequence[Any],
    search_fn: SearchFn,
    fetch_fn: Optional[FetchFn],
    qa_reader: ExtractiveQAReader,
    *,
    max_pages: int,
    hop_passages: int,
    search_results: int,
    timeout_s: float,
    trace: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Optional[Dict[str, Any]]:
    """Execute deterministic HopSpec queries; return None to fall back.

    Every hop must yield a fetched-passage reader answer that passes the
    deterministic type/chain gate.  A single failure aborts to the existing
    pipeline, so the guard set keeps its accepted behavior.
    """
    from organ.web_hop_spec import canonical_kind, validate_hop_answer
    structured: List[Dict[str, Any]] = []
    for spec in specs:
        structured.append(spec.to_dict())
    resolved: List[str] = []
    hops: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    ranked_all: List[Any] = []
    passages_all: List[Any] = []
    final_ranked: List[Any] = []
    final_passages: List[Any] = []
    final_got: Optional[Dict[str, Any]] = None
    final_support: Any = None
    final_answer = ""
    final_query = ""
    final_question = ""
    final_kind = plan.final_kind
    seen_queries: set[str] = set()

    for hi, spec in enumerate(specs):
        fallback_kind = plan.final_kind if spec.final else "name"
        kind = canonical_kind(spec.target_type, fallback_kind)
        query_tpl = str(spec.query or "")
        ask_tpl = str(getattr(spec, "ask", "") or "") or (
            query_tpl.rstrip("?") + "?")
        for ai, aval in enumerate(resolved):
            query_tpl = query_tpl.replace("{a%d}" % ai, str(aval))
            ask_tpl = ask_tpl.replace("{a%d}" % ai, str(aval))
        if resolved:
            query_tpl = query_tpl.replace("{anchor}", str(resolved[-1]))
            ask_tpl = ask_tpl.replace("{anchor}", str(resolved[-1]))
        if (not query_tpl.strip() or re.search(r"\{[^}]+\}", query_tpl)
                or re.search(r"\{[^}]+\}", ask_tpl)):
            return None
        query = " ".join(query_tpl.split()).strip()
        subq = " ".join(ask_tpl.split()).strip()
        if not subq.endswith("?"):
            subq += "?"
        if query.lower() in seen_queries:
            query = (query + " " + (resolved[-1] if resolved else "")).strip()
        seen_queries.add(query.lower())
        try:
            raw_hits = list(search_fn(query, timeout_s) or [])
        except Exception:
            return None
        hits = raw_hits[:max(1, search_results)]
        if not hits:
            return None
        try:
            passages = collect_pages_reranked(
                query, hits, hi + 1, max_pages, fetch_fn, timeout_s)
            ranked = rank_passages(passages, query, kind)[:hop_passages]
        except Exception:
            return None
        got = qa_reader.answer(subq, _reader_passages(ranked, passages))
        candidates: List[Dict[str, Any]] = []
        if got:
            candidates.append(got)
        candidates.extend(list(getattr(qa_reader, "last_candidates", []) or []))

        def pick_valid() -> Optional[Dict[str, Any]]:
            best = None
            best_score = -1e9
            seen = set()
            for cand in candidates:
                if not isinstance(cand, dict):
                    continue
                ans = " ".join(str(cand.get("answer") or "").split()).strip()
                if not ans or ans.lower() in seen:
                    continue
                seen.add(ans.lower())
                ok, _reason = validate_hop_answer(
                    ans, spec, resolved, fallback_kind)
                if not ok:
                    continue
                score = float(cand.get("score") or 0.0)
                if score > best_score:
                    best_score = score
                    best = dict(cand)
                    best["answer"] = ans
            return best

        chosen = pick_valid()
        if chosen is None and fetch_fn is not None and len(hits) > max_pages:
            try:
                extra = _collect_ircot(
                    hits[max_pages:], hi + 1, max_pages, fetch_fn, timeout_s)
            except Exception:
                extra = []
            if extra:
                passages = list(passages) + list(extra)
                ranked = rank_passages(passages, query, kind)[:hop_passages]
                got2 = qa_reader.answer(
                    subq, _reader_passages(ranked, passages))
                if got2:
                    candidates.append(got2)
                candidates.extend(list(
                    getattr(qa_reader, "last_candidates", []) or []))
                chosen = pick_valid()
        if chosen is None and fetch_fn is not None and hits:
            try:
                aux = _collect_aux(
                    hits, hi + 1, max_pages, fetch_fn, timeout_s)
            except Exception:
                aux = []
            if aux:
                passages = list(passages) + list(aux)
                ranked = rank_passages(passages, query, kind)[:hop_passages]
                got3 = qa_reader.answer(
                    subq, _reader_passages(ranked, passages))
                if got3:
                    candidates.append(got3)
                candidates.extend(list(
                    getattr(qa_reader, "last_candidates", []) or []))
                chosen = pick_valid()
        if chosen is None:
            return None
        answer = str(chosen.get("answer") or "").strip()
        if kind == "person":
            expanded = _expand_single_name(answer, ranked)
            if expanded and expanded != answer:
                ok_exp, _r = validate_hop_answer(
                    expanded, spec, resolved, fallback_kind)
                if ok_exp:
                    answer = expanded
        support = chosen.get("passage")
        if support is None and ranked:
            support = ranked[0]
        resolved.append(answer)
        ranked_all.extend(list(ranked))
        passages_all.extend(list(passages))
        hop_sources = []
        for passage in ranked[:2]:
            sid = _source_index(sources, passage.url, passage.title)
            hop_sources.append(sid)
        hops.append({
            "index": hi + 1,
            "part": None,
            "subquestion": subq,
            "query": query,
            "expected": kind,
            "target": spec.relation,
            "resolved": [answer],
            "score": round(float(chosen.get("score") or 0.0), 4),
            "evidence": getattr(support, "text", "") if support else "",
            "sources": sorted(set(hop_sources)),
        })
        if trace is not None:
            trace({
                "role": "final" if spec.final else "hop",
                "hop": hi + 1,
                "part": None,
                "subquestion": subq,
                "query": query,
                "expected": kind,
                "target": spec.relation,
                "passages": list(passages),
                "ranked": list(ranked),
                "answer": answer,
                "score": chosen.get("score"),
                "kind": kind,
                "final": bool(spec.final),
            })
        if spec.final:
            final_answer = answer
            final_got = chosen
            final_support = support
            final_ranked = list(ranked)
            final_passages = list(passages)
            final_query = query
            final_question = subq
            final_kind = kind

    if not final_answer:
        return None
    answer = final_answer
    if final_kind == "person":
        answer = _expand_single_name(answer, final_ranked)
    answer = _normalize_place_answer(answer, final_passages)
    answer = _format_answer(answer, plan, final_ranked)
    answer = _digits_for_number_word(answer, plan.question or final_question)
    answer = re.sub(r"(?<=\w)\s*-\s*(?=\w)", "-", answer)
    answer = re.sub(r"\s+", " ", answer).strip()
    final_spec = specs[-1]
    ok, _reason = validate_hop_answer(
        answer, final_spec, resolved[:-1], plan.final_kind)
    if not ok:
        return None
    answer_surface = answer
    if _answer_norm_enabled() and answer:
        answer = _normalize_emitted(answer)
    if not answer:
        return None
    evidence = []
    if final_support is not None:
        evidence.append({
            "text": final_support.text,
            "citation": _source_index(
                sources, final_support.url, final_support.title),
            "url": final_support.url,
            "title": final_support.title,
        })
    for passage in final_ranked[:3]:
        if final_support is not None and passage.text == final_support.text:
            continue
        evidence.append({
            "text": passage.text,
            "citation": _source_index(sources, passage.url, passage.title),
            "url": passage.url,
            "title": passage.title,
        })
    result: Dict[str, Any] = {
        "status": "done",
        "mode": "qa",
        "question": question,
        "answer": answer,
        "kind": plan.final_kind,
        "confidence": "high" if len(resolved) >= len(specs) else "medium",
        "evidence": evidence,
        "alternatives": [],
        "sources": sources,
        "hops": hops,
        "resolved": resolved,
        "final_query": final_query,
        "final_question": final_question,
        "plan": {
            "ask": plan.ask,
            "final_kind": plan.final_kind,
            "parts": [{"text": p.text, "relation": p.relation,
                       "head": p.head, "expected": p.expected}
                      for p in plan.parts],
        },
        "error": "",
        "abstain_reason": "",
        "qa": qa_reader.status() if hasattr(qa_reader, "status") else {},
        "hop_spec": {
            "specs": structured,
            "parsed_hops": len(specs),
        },
    }
    attach_handoff(
        result, answer_surface=answer_surface, got=final_got,
        ranked=list(ranked_all),
        passages=final_passages,
        pool=list(passages_all),
        qa_candidates=list(getattr(qa_reader, "last_candidates", []) or []),
        format_hint=plan.format_hint, resolved=resolved,
        hops_expected=max(1, len(specs)))
    result["value"] = _render_result_value(result)
    return result


def run_web_reasoning_ircot(
    question: str,
    search_fn: SearchFn,
    fetch_fn: Optional[FetchFn] = None,
    *,
    search_results: int = 10,
    hop_passages: int = 8,
    max_pages: int = 3,
    timeout_s: float = 8.0,
    max_hops: int = 3,
    qa: Optional[ExtractiveQAReader] = None,
    trace: Optional[Callable[[Dict[str, Any]], None]] = None,
    urls: Optional[Sequence[str]] = None,
    mode: Optional[str] = None,
    context: str = "",
) -> Dict[str, Any]:
    """Run the dynamic one-subquestion-per-hop web reader.

    ``mode`` defaults to routing: explicit seed URLs -> page mode (direct
    fetch, no search); summary/TLDR wording -> summary mode; otherwise the
    existing factual-QA path (BFCL-compatible).
    """
    fetch_fn = _cached_fetcher(fetch_fn)
    route, seed_urls, summary_requested, query = _route_web_request(
        question, urls, context, mode)
    if route in ("page", "summary"):
        digest_summary = summary_requested or str(mode or "").lower() == "summary"
        if route == "page" and not seed_urls:
            return _digest_abstain(
                question, "page", query, "no page URL provided")
        return _run_digest_request(
            question, route, seed_urls, query, digest_summary,
            search_fn, fetch_fn, max_pages, timeout_s, trace)
    plan = plan_question(question)
    order = descriptor_order(plan, max_hops)
    qa_reader = qa or get_qa_reader()
    direct_kind = _direct_question_kind(question)
    if direct_kind:
        return _direct_answers(
            question, search_fn, fetch_fn, direct_kind, max_pages,
            timeout_s, search_results, hop_passages, qa_reader)
    if _hop_spec_enabled():
        try:
            from organ.web_hop_spec import parse_hop_specs
            specs = parse_hop_specs(question)
        except Exception:
            specs = []
        if len(specs) >= 2:
            try:
                hop_spec_result = _hop_spec_run(
                    question, plan, specs, search_fn, fetch_fn, qa_reader,
                    max_pages=max_pages, hop_passages=hop_passages,
                    search_results=search_results, timeout_s=timeout_s,
                    trace=trace)
            except Exception:
                hop_spec_result = None
            if hop_spec_result is not None:
                return hop_spec_result
    hops: List[Dict[str, Any]] = []
    sources: List[Dict[str, Any]] = []
    resolved: List[str] = []
    last_entity, last_kind = "", ""
    last_entity_passage: Any = None
    last_resolved_part: Optional[int] = None
    focus_by_part: Dict[int, str] = {}
    seen_queries: set[str] = set()

    def emit(role: str, hop_no: int, part: Optional[int], subq: str,
             query: str, expected: str, target: str,
             passages: Sequence[Passage], ranked: Sequence[Passage],
             got: Optional[Dict[str, Any]], **extra: Any) -> None:
        if trace is None:
            return
        payload: Dict[str, Any] = {
            "role": role,
            "hop": hop_no,
            "part": part,
            "subquestion": subq,
            "query": query,
            "expected": expected,
            "target": target,
            "passages": list(passages),
            "ranked": list(ranked),
            "answer": ((got or {}).get("answer") or "") if got else "",
            "score": ((got or {}).get("score") if got else None),
            "kind": expected,
            "final": role == "final",
        }
        payload.update(extra)
        trace(payload)

    def read_with_retry(
            subq: str, hits: Sequence[Dict[str, Any]], hop_no: int,
            ranker: Callable[[Sequence[Passage]], List[Passage]]
    ) -> Tuple[List[Passage], List[Passage], Optional[Dict[str, Any]]]:
        ranker = _original_query_ranker(ranker, question, hop_passages)
        passages = collect_pages_reranked(
            subq, hits, hop_no, max_pages, fetch_fn, timeout_s)
        ranked = ranker(passages)
        got = qa_reader.answer(subq, _reader_passages(ranked, passages))
        if (got is None and fetch_fn is not None
                and len(hits) > max_pages):
            extra = _collect_ircot(
                hits[max_pages:], hop_no, max_pages, fetch_fn, timeout_s)
            if extra:
                passages = list(passages) + list(extra)
                ranked = ranker(passages)
                new_got = qa_reader.answer(
                    subq, _reader_passages(ranked, passages))
                if new_got is not None or got is None:
                    got = new_got
        if got is None and fetch_fn is not None and hits:
            aux = _collect_aux(
                hits, hop_no, max_pages, fetch_fn, timeout_s)
            if aux:
                aux_ranked = ranker(aux)
                got = qa_reader.answer(
                    subq, _reader_passages(aux_ranked, aux))
                if got is not None:
                    passages = list(passages) + list(aux)
                    ranked = list(ranked) + list(aux_ranked)
        return passages, ranked, got

    def apply_selector(got: Optional[Dict[str, Any]],
                       ranked: Sequence[Passage], question: str, kind: str,
                       modifiers: Sequence[str]
                       ) -> Optional[Dict[str, Any]]:
        if os.environ.get("REBAR_WEB_SELECTOR", "0").strip().lower() in (
                "0", "false", "no", "off", ""):
            return got
        try:
            from organ.web_candidate_selector import (
                build_candidate_pool, get_selector)
            selector = get_selector()
        except Exception:
            return got
        if selector is None:
            return got
        qa_candidates = list(
            getattr(qa_reader, "last_candidates", []) or [])
        pool = build_candidate_pool(
            ranked, question, kind, qa_candidates, modifiers)
        if not pool:
            return got
        chosen = selector.select(pool, question, kind, modifiers)
        if not chosen:
            return got
        min_prob = float(os.environ.get(
            "REBAR_WEB_SELECTOR_MIN_PROB", "0.0"))
        if float(chosen.get("_prob", 1.0)) < min_prob:
            return got
        support = list(chosen.get("support") or [])
        return {
            "answer": str(chosen.get("value") or ""),
            "score": float(chosen.get("_prob") or 0.0),
            "passage": support[0] if support else None,
            "source": "selector",
        }

    main_text = plan.parts[main_index(plan)].text
    main_has_do = bool(re.search(r"\b(do|does|did)\b", main_text, re.I))
    had_empty_hop = False
    handoff_ranked: List[Any] = []
    handoff_pool: List[Any] = []
    for hop_no, idx in enumerate(order, 1):
        part = plan.parts[idx]
        focus_by_part[idx] = _clean_focus(
            part.text, part.relation, main_has_do)
        if _skip_redundant(part, last_entity, last_kind):
            hops.append({
                "index": hop_no, "part": idx, "subquestion": "",
                "query": "", "expected": part.expected,
                "resolved": [last_entity], "skipped": "already-resolved",
                "sources": [],
            })
            continue
        kind, noun, focus = _target_kind_and_noun(plan, idx)
        focus_by_part[idx] = focus
        subject, _verb = _relative_subject(part.text)
        subject_answer = ""
        if subject:
            subject_q = _subject_question(subject, last_entity, last_kind)
            subject_query = subject_q.rstrip("?")[:240]
            seen_queries.add(subject_query.lower())
            try:
                subject_hits = _search_hits(
                    subject_query, search_fn, timeout_s,
                    max(1, search_results), plan, last_entity,
                    "person", keep_original=max_pages)[:max(1, search_results)]
            except Exception as exc:
                subject_hits = []
                subject_error = "%s: %s" % (type(exc).__name__, exc)
            else:
                subject_error = ""
            subject_passages, subject_ranked, subject_got = read_with_retry(
                subject_q, subject_hits, hop_no,
                lambda ps: rank_passages(
                    ps, subject_query, "person")[:hop_passages])
            handoff_ranked.extend(list(subject_ranked or [])[:hop_passages])
            handoff_pool.extend(list(subject_passages or []))
            subject_got = apply_selector(
                subject_got, subject_ranked, subject_q, "person", [])
            subject_answer = ((subject_got or {}).get("answer") or "").strip()
            emit("subject", hop_no, idx, subject_q, subject_query, "person",
                 "subject", subject_passages, subject_ranked, subject_got,
                 error=subject_error)
            if subject_answer:
                resolved.append(subject_answer)
            subject_sources = []
            for p in subject_ranked[:2]:
                sid = _source_index(sources, p.url, p.title)
                subject_sources.append(sid)
            hops.append({
                "index": hop_no, "part": idx, "role": "subject",
                "subquestion": subject_q, "query": subject_query,
                "expected": "person", "target": "subject",
                "resolved": [subject_answer] if subject_answer else [],
                "score": (round(float(subject_got.get("score", 0.0)), 4)
                          if subject_got else None),
                "error": subject_error,
                "evidence": (subject_got.get("passage").text
                             if subject_got and subject_got.get("passage") else ""),
                "sources": sorted(set(subject_sources)),
            })
        if subject_answer:
            subq = _hop_question_with_subject(
                kind, noun, focus, subject_answer, _verb)
            query = " ".join(content_words(subq))[:240]
        else:
            subq = _subquestion(plan, idx, last_entity, kind, noun, focus)
            query = _query_for_hop(plan, idx, last_entity, noun, focus)
        # Search with the natural subquestion.  Keyword-only queries lose the
        # relation ("performer" instead of "who headlined ...") and surface
        # irrelevant pages whose snippets poison the reader.
        if subq:
            query = subq.rstrip("?")[:240]
        if not query:
            query = subq.rstrip("?")
        template_info = None
        if _hop_hygiene_enabled():
            from organ.web_hop_hygiene import check_subquestion
            clean_sq, template_info = check_subquestion(
                subq, kind=kind, noun=noun, last_entity=last_entity,
                question=plan.question)
            if clean_sq != subq:
                subq = clean_sq
                query = (subq.rstrip("?")[:240] if subq
                         else _query_for_hop(
                             plan, idx, last_entity, noun, focus))
        if query.lower() in seen_queries:
            query = (query + " " + str(last_entity or "")).strip()
        seen_queries.add(query.lower())
        try:
            raw_hits = _search_hits(
                query, search_fn, timeout_s, max(1, search_results),
                plan, last_entity, noun, keep_original=max_pages)
        except Exception as exc:
            hops.append({
                "index": hop_no, "part": idx, "subquestion": subq,
                "query": query, "expected": kind, "resolved": [],
                "error": "%s: %s" % (type(exc).__name__, exc), "sources": [],
            })
            continue
        hits = raw_hits[:max(1, search_results)]
        passages, ranked, got = read_with_retry(
            subq, hits, hop_no,
            lambda ps: rank_passages(ps, query, kind)[:hop_passages])
        handoff_ranked.extend(list(ranked or [])[:hop_passages])
        handoff_pool.extend(list(passages or []))
        winner, winner_hit = _title_winner_answer(subq or query, raw_hits, kind)
        if not winner and kind == "person":
            person_action = _title_person_action_answer(
                subq or query, raw_hits)
            if person_action:
                winner, winner_hit = person_action
        if not winner and kind == "org":
            winner = _title_org_answer(subq or query, raw_hits)
            if winner:
                winner_hit = next(
                    (h for h in raw_hits
                     if winner.lower() in str(h.get("title") or "").lower()),
                    None)
        if not winner:
            title_superlative = _title_superlative_answer(
                subq or query, raw_hits)
            if title_superlative:
                winner, winner_hit = title_superlative
        if winner:
            got = {"answer": winner, "score": 100.0,
                   "passage": (_title_hit_passage(
                       winner_hit, subq or query, hop_no)
                       or (got.get("passage") if got else None))}
        else:
            superlative = _superlative_entity_answer(subq or query, ranked)
            if superlative:
                got = {"answer": superlative[0], "score": 100.0,
                       "passage": superlative[1]}
            else:
                got = _prefer_grounded_candidate(
                    got, ranked, kind, subq or query, plan.modifiers)
        got = apply_selector(got, ranked, subq, kind, plan.modifiers)
        answer = got["answer"] if got else ""
        if _hop_gate_enabled() and not _hop_answer_ok(answer, kind, subq):
            retry = _direct_answers(
                subq or query, search_fn, fetch_fn, kind, max_pages,
                timeout_s, search_results, hop_passages, qa_reader)
            candidate = str(retry.get("answer") or "").strip()
            if candidate and _hop_answer_ok(candidate, kind, subq):
                answer = candidate
                got = {"answer": answer, "score": 0.0, "passage": None}
            else:
                answer = ""
                got = None
        if _slot_gate_enabled():
            try:
                from organ.web_slot_types import (
                    slot_type as _slot_type, veto as _slot_veto,
                    hint as _slot_hint)
            except Exception:
                _slot_type = None
            if _slot_type is not None:
                slot = _slot_type(subq, kind, noun)
                if _slot_veto(answer, slot, subq):
                    hinted = "%s (answer type: %s)" % (
                        (subq or query).rstrip("?"), _slot_hint(slot))
                    retry = _direct_answers(
                        hinted, search_fn, fetch_fn, kind, max_pages,
                        timeout_s, search_results, hop_passages, qa_reader)
                    candidate = str(retry.get("answer") or "").strip()
                    if candidate and not _slot_veto(candidate, slot, subq):
                        answer = candidate
                        got = {"answer": answer, "score": 0.0,
                               "passage": None}
                    else:
                        answer = ""
                        got = None
        hygiene_info = None
        if _hop_hygiene_enabled():
            from organ.web_hop_hygiene import check_hop_answer
            context = ""
            if got:
                ctx = got.get("context")
                if isinstance(ctx, str):
                    context = ctx
                elif got.get("passage") is not None:
                    p = got["passage"]
                    context = "%s. %s" % (
                        getattr(p, "title", "") or "",
                        getattr(p, "text", "") or "")
            clean_ans, hygiene_info = check_hop_answer(
                answer, kind=_hop_effective_kind(kind, subq),
                noun=noun, subq=subq, question=plan.question,
                context=context, is_nationality=_is_nationality,
                junk_re=_JUNK_SPAN_RE, junk_tokens=_JUNK_TOKENS)
            if hygiene_info.get("reject"):
                answer = ""
                got = None
                # One clean retry per rejected hop, anchored on the last
                # valid entity (never on the rejected value or a list).
                if last_entity:
                    from organ.web_hop_hygiene import fallback_question
                    fb = fallback_question(
                        kind, noun, last_entity, plan.question)
                    fb_query = fb.rstrip("?")[:240]
                    if fb and fb_query.lower() not in seen_queries:
                        seen_queries.add(fb_query.lower())
                        try:
                            retry = _direct_answers(
                                fb, search_fn, fetch_fn, kind, max_pages,
                                timeout_s, search_results, hop_passages,
                                qa_reader)
                        except Exception:
                            retry = {}
                        cand = str(retry.get("answer") or "").strip()
                        clean2, info2 = check_hop_answer(
                            cand, kind=_hop_effective_kind(kind, fb),
                            noun=noun, subq=fb, question=plan.question,
                            context="", is_nationality=_is_nationality,
                            junk_re=_JUNK_SPAN_RE,
                            junk_tokens=_JUNK_TOKENS)
                        if (cand and not info2.get("reject")
                                and _hop_answer_ok(clean2, kind, fb)):
                            answer = clean2
                            got = {"answer": clean2,
                                   "score": float(
                                       retry.get("score") or 0.0),
                                   "passage": retry.get("passage")}
                            hygiene_info["retry"] = {
                                "question": fb, "answer": clean2,
                                "action": "recover"}
                        else:
                            hygiene_info["retry"] = {
                                "question": fb, "answer": cand,
                                "action": "reject2",
                                "reason": info2.get("reason")}
                    else:
                        hygiene_info["retry"] = {
                            "question": fb, "action": "seen"}
                else:
                    hygiene_info["retry"] = {
                        "action": "original_question_fallback"}
            elif clean_ans != answer:
                answer = clean_ans
                if got is not None:
                    got = dict(got)
                    got["answer"] = clean_ans
        emit("hop", hop_no, idx, subq, query, kind, noun,
             passages, ranked, got, hygiene=hygiene_info,
             template=template_info)
        resolved_value = answer.strip() if answer else ""
        if not resolved_value and _empty_hop_enabled():
            had_empty_hop = True
        if resolved_value:
            resolved.append(resolved_value)
            last_entity, last_kind = resolved_value, kind
            last_entity_passage = got.get("passage") if got else None
            last_resolved_part = idx
        hop_sources = []
        for p in ranked[:2]:
            sid = _source_index(sources, p.url, p.title)
            hop_sources.append(sid)
        hops.append({
            "index": hop_no, "part": idx, "subquestion": subq,
            "query": query, "expected": kind, "target": noun,
            "resolved": [resolved_value] if resolved_value else [],
            "score": round(float(got.get("score", 0.0)), 4) if got else None,
            "evidence": (got.get("passage").text
                         if got and got.get("passage") else ""),
            "sources": sorted(set(hop_sources)),
        })
        if not resolved_value and _empty_hop_enabled():
            # An unresolved anchor poisons the chain: later hops would only
            # build nonsense subquestions from a missing entity (e.g. "Which
            # university of the university?").  Stop here and let the final
            # direct fallback (had_empty_hop) answer from the original
            # question instead.
            break

    # Final ask: substitute the single resolved entity into the last
    # descriptor slot and drop the deeper descriptor fragments.
    slot = last_resolved_part
    for idx in order:
        if plan.parts[idx].expected == last_kind:
            slot = idx if slot is None else min(slot, idx)
    final_entity = last_entity
    if _verbatim_final_enabled():
        final_question = _verbatim_final_question(plan, resolved, final_entity)
    else:
        final_question = _final_question(
            plan, order, focus_by_part, slot, final_entity)
    final_subject = _final_subject(final_question)
    final_subject_answer = ""
    if final_subject:
        subject_q = _subject_question(final_subject, last_entity, last_kind)
        subject_query = subject_q.rstrip("?")[:240]
        try:
            subject_hits = _search_hits(
                subject_query, search_fn, timeout_s,
                max(1, search_results), plan, last_entity,
                "person", keep_original=max_pages)[:max(1, search_results)]
        except Exception as exc:
            subject_hits = []
            subject_error = "%s: %s" % (type(exc).__name__, exc)
        else:
            subject_error = ""
        subject_passages, subject_ranked, subject_got = read_with_retry(
            subject_q, subject_hits, len(order) + 1,
            lambda ps: rank_passages(
                ps, subject_query, "person")[:hop_passages])
        subject_got = apply_selector(
            subject_got, subject_ranked, subject_q, "person", [])
        final_subject_answer = ((subject_got or {}).get("answer") or "").strip()
        emit("final_subject", len(order) + 1, None, subject_q, subject_query,
             "person", "subject", subject_passages, subject_ranked,
             subject_got, error=subject_error)
        if final_subject_answer:
            resolved.append(final_subject_answer)
        subject_sources = []
        for p in subject_ranked[:2]:
            sid = _source_index(sources, p.url, p.title)
            subject_sources.append(sid)
        hops.append({
            "index": len(order) + 1, "role": "final_subject",
            "subquestion": subject_q, "query": subject_query,
            "expected": "person", "target": "subject",
            "resolved": [final_subject_answer] if final_subject_answer else [],
            "score": (round(float(subject_got.get("score", 0.0)), 4)
                      if subject_got else None),
            "error": subject_error,
            "evidence": (subject_got.get("passage").text
                         if subject_got and subject_got.get("passage") else ""),
            "sources": sorted(set(subject_sources)),
        })
        if final_subject_answer:
            final_question = re.sub(
                re.escape(final_subject), final_subject_answer,
                final_question, count=1, flags=re.I)
    # Resolve a still-unresolved destination noun before asking the final
    # predicate: "the most populous city of Switzerland" -> Zurich.
    if last_entity and plan.final_kind != "place":
        city_match = re.search(
            r"(?i)\bthe\s+((?:most populous|largest|capital)\s+city)\s+"
            r"(of|in)\s+" + re.escape(last_entity) + r"\b",
            final_question)
        if city_match:
            phrase = city_match.group(0)
            noun_phrase = city_match.group(1)
            subq = "What is the %s %s %s?" % (
                noun_phrase, city_match.group(2).lower(), last_entity)
            query = subq.rstrip("?")
            seen_queries.add(query.lower())
            try:
                city_hits = _search_hits(
                    query, search_fn, timeout_s, max(1, search_results),
                    plan, last_entity, noun_phrase,
                    keep_original=max_pages)[:max(1, search_results)]
            except Exception as exc:
                city_hits = []
                city_error = "%s: %s" % (type(exc).__name__, exc)
            else:
                city_error = ""
            city_passages, city_ranked, city_got = read_with_retry(
                subq, city_hits, len(order) + 1,
                lambda ps: rank_passages(ps, query, "place")[:hop_passages])
            city_got = apply_selector(
                city_got, city_ranked, subq, "place", [])
            city_answer = ((city_got or {}).get("answer") or "").strip()
            if city_answer:
                final_question = final_question.replace(
                    phrase, city_answer, 1)
                resolved.append(city_answer)
                last_entity = city_answer
                city_sources = []
                for p in city_ranked[:2]:
                    sid = _source_index(sources, p.url, p.title)
                    city_sources.append(sid)
                hops.append({
                    "index": len(order) + 1, "role": "superlative",
                    "subquestion": subq, "query": query,
                    "expected": "place", "target": noun_phrase,
                    "resolved": [city_answer],
                    "score": (round(float(city_got.get("score", 0.0)), 4)
                              if city_got else None),
                    "error": city_error,
                    "evidence": (city_got.get("passage").text
                                 if city_got and city_got.get("passage")
                                 else ""),
                    "sources": sorted(set(city_sources)),
                })
                emit("hop", len(order) + 1, None, subq, query,
                     "place", noun_phrase, city_passages, city_ranked,
                     city_got, error=city_error)
    if re.match(r"(?i)^in which country was .+ born\??$", final_question):
        final_question = re.sub(
            r"(?i)^in which country was", "Where was", final_question)
    final_query = final_question.rstrip("?")[:240]
    if re.match(r"(?i)^where was .+ born\??$", final_question):
        final_query = final_query + " birthplace"
    if not final_query:
        final_query = plan.ask[:240]
    try:
        raw_hits = _search_hits(
            final_query, search_fn, timeout_s, max(1, search_results),
            plan, last_entity, "", keep_original=max_pages)
    except Exception as exc:
        raw_hits = []
        hits = []
        final_error = "%s: %s" % (type(exc).__name__, exc)
    else:
        hits = raw_hits[:max(1, search_results)]
        final_error = ""
    passages, ranked, got = read_with_retry(
        final_question, hits, len(order) + 1,
        lambda ps: _title_match_rank(
            ps, final_query, plan.final_kind,
            final_subject_answer)[:hop_passages])
    winner, winner_hit = _title_winner_answer(
        final_question, raw_hits, plan.final_kind)
    if winner:
        got = {"answer": winner, "score": 100.0,
               "passage": (_title_hit_passage(
                   winner_hit, final_question, len(order) + 1)
                   or (got.get("passage") if got else None))}
    else:
        got = apply_selector(
            got, ranked, final_question, plan.final_kind, plan.modifiers)
        got = _prefer_grounded_candidate(
            got, passages, plan.final_kind, final_question, plan.modifiers)
    answer = got["answer"] if got else ""
    answer, date_candidate = _prefer_passage_date(
        answer, final_question, passages)
    if date_candidate is not None:
        got = {"answer": answer, "score": date_candidate.score,
               "passage": (date_candidate.support[0]
                           if date_candidate.support else None)}
    answer, founding_candidate = _prefer_founding_year(
        answer, final_question, ranked)
    if founding_candidate is not None:
        got = {"answer": answer, "score": founding_candidate.score,
               "passage": (founding_candidate.support[0]
                           if founding_candidate.support else None)}
    infobox_year = _infobox_field_answer(
        final_question, raw_hits, fetch_fn, max_pages, timeout_s)
    if infobox_year is not None:
        answer, infobox_passage = infobox_year
        got = {"answer": answer, "score": 100.0,
               "passage": infobox_passage}
    emit("final", len(order) + 1, None, final_question, final_query,
         plan.final_kind, "", passages, ranked, got, error=final_error)
    if answer and plan.final_kind == "person":
        answer = _expand_single_name(answer, passages)
    if answer:
        answer = _normalize_place_answer(answer, passages)
        answer = _format_answer(answer, plan, ranked)
        answer = _digits_for_number_word(answer, plan.question or final_question)
        # MiniLM decodes hyphenated names as "yoon dong - sup"; collapse the
        # spaces around the hyphen so the selected name is a normal span.
        answer = re.sub(r"(?<=\w)\s*-\s*(?=\w)", "-", answer)
        answer = re.sub(r"\s+", " ", answer).strip()
    qa_available = True
    try:
        qa_available = bool(qa_reader.status().get("available"))
    except Exception:
        qa_available = True
    if not answer:
        fallback = _heuristic_answer(final_question, ranked, plan.final_kind,
                                     final_query)
        min_score = float(os.environ.get(
            "REBAR_WEB_HEURISTIC_MIN_SCORE", "1.0"))
        if fallback and float(getattr(fallback, "score", 0.0)) >= min_score:
            answer = fallback.value
            got = {"answer": answer, "score": fallback.score,
                   "passage": fallback.support[0] if fallback.support else None}
    if (not answer or _invalid_resolved(resolved)
            or (_empty_hop_enabled() and had_empty_hop)):
        direct = _direct_answers(
            question, search_fn, fetch_fn, "plain", max_pages, timeout_s,
            search_results, hop_passages, qa_reader)
        if direct.get("answer"):
            if _answer_norm_enabled():
                direct["answer"] = _normalize_emitted(direct["answer"])
            return direct
    if not answer:
        out = _no_evidence(question, "no answer in final hop")
        out["mode"] = "qa"
        out["abstain_reason"] = "no answer in final hop"
        out["plan"] = {
            "ask": plan.ask, "final_kind": plan.final_kind,
            "parts": [{"text": p.text, "relation": p.relation,
                       "head": p.head, "expected": p.expected}
                      for p in plan.parts],
        }
        out["hops"] = hops
        out["resolved"] = resolved
        out["final_question"] = final_question
        out["final_query"] = final_query
        if ranked or handoff_ranked or passages:
            attach_handoff(
                out, answer_surface="", got=got,
                ranked=list(ranked or []) + handoff_ranked,
                passages=passages,
                pool=list(passages or []) + handoff_pool,
                qa_candidates=list(
                    getattr(qa_reader, "last_candidates", []) or []),
                format_hint=plan.format_hint, resolved=resolved,
                hops_expected=max(1, len(order)))
            evidence = []
            for c in (out.get("chunks") or [])[:8]:
                evidence.append({
                    "text": str(c.get("text") or ""),
                    "citation": "S%d" % _source_index(
                        sources, str(c.get("url") or ""),
                        str(c.get("title") or "")),
                    "url": str(c.get("url") or ""),
                    "title": str(c.get("title") or ""),
                })
            out["evidence"] = evidence
            out["sources"] = sources
            out["abstain_recommended"] = not bool(evidence)
            out["value"] = ""
        return out
    answer = answer.strip()
    answer_surface = answer
    if _answer_norm_enabled() and answer:
        answer = _normalize_emitted(answer)
    support = got.get("passage") if got else None
    if support is None and ranked:
        support = ranked[0]
    evidence = []
    if support is not None:
        evidence.append({
            "text": support.text,
            "citation": _source_index(sources, support.url, support.title),
            "url": support.url,
            "title": support.title,
        })
    for p in ranked[:3]:
        if support is not None and p.text == support.text:
            continue
        evidence.append({
            "text": p.text,
            "citation": _source_index(sources, p.url, p.title),
            "url": p.url, "title": p.title,
        })
    result = {
        "status": "done",
        "mode": "qa",
        "question": question,
        "answer": answer,
        "kind": plan.final_kind,
        "confidence": "high" if len(resolved) >= len(order) else "medium",
        "evidence": evidence,
        "alternatives": [],
        "sources": sources,
        "hops": hops,
        "resolved": resolved,
        "final_query": final_query,
        "final_question": final_question,
        "plan": {
            "ask": plan.ask, "final_kind": plan.final_kind,
            "parts": [{"text": p.text, "relation": p.relation,
                       "head": p.head, "expected": p.expected}
                      for p in plan.parts],
        },
        "error": final_error,
        "abstain_reason": "",
        "qa": qa_reader.status() if hasattr(qa_reader, "status") else {},
    }
    attach_handoff(
        result, answer_surface=answer_surface, got=got,
        ranked=list(ranked or []) + handoff_ranked,
        passages=passages,
        pool=list(passages or []) + handoff_pool,
        qa_candidates=list(getattr(qa_reader, "last_candidates", []) or []),
        format_hint=plan.format_hint, resolved=resolved,
        hops_expected=max(1, len(order)))
    result["value"] = _render_result_value(result)
    return result


__all__ = [
    "ExtractiveQAReader",
    "get_qa_reader",
    "run_web_reasoning_ircot",
    "render_brief",
]
