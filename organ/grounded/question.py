"""General deterministic question analysis.

No benchmark names or diagnostic rows. The plan is a typed proposal for the
router and later evidence checks; parsing failures never assert a relation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re

from organ.grounded.neural import tokenize


_OPENERS = {"what", "which", "who", "whom", "whose", "when", "where", "why", "how", "is", "are",
            "was", "were", "do", "does", "did", "can", "could", "will", "would", "should",
            "tell", "list", "show", "give", "define"}

_STOP = {
    "a", "an", "the", "of", "to", "in", "on", "at", "for", "from", "by", "with", "and", "or",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "has", "have",
    "had", "can", "could", "will", "would", "should", "what", "which", "who", "whom", "whose",
    "when", "where", "why", "how", "this", "that", "these", "those", "it", "its", "his", "her",
    "their", "there", "does", "much", "many", "old", "long", "often",
}

# General document-unit nouns. A structural question must name a unit (or have
# an explicit structural operation with one); otherwise "how many days" is a
# content quantity, not a document-structure count.
_UNIT_NOUNS = {
    "book", "chapter", "section", "part", "article", "verse", "entry", "row", "table",
    "column", "field", "heading", "title", "item", "group", "category", "unit", "page",
    "file", "folder", "record", "element", "component", "module", "line", "paragraph",
    "list", "step", "stage", "volume", "edition", "issue", "act", "scene",
}

_STRUCTURE_CUES = {
    "first", "last", "next", "previous", "follows", "follow", "precedes", "before", "after",
    "longest", "shortest", "largest", "smallest", "most", "fewest", "least", "count",
    "number", "total", "how many", "contains", "contains", "has", "have", "order",
    "property", "properties", "columns", "rows", "list",
}

_PREDICATES = {
    "father", "mother", "parent", "son", "daughter", "child", "brother", "sister",
    "wife", "husband", "spouse", "married", "marry", "born", "birth", "die", "died",
    "kill", "killed", "create", "created", "make", "made", "build", "built", "write",
    "wrote", "teach", "taught", "rule", "ruled", "lead", "led", "travel", "journey",
    "live", "lived", "work", "worked", "own", "owned", "give", "gave", "send", "sent",
    "speak", "spoke", "say", "said", "tell", "told", "carry", "carried", "find", "found",
    "discover", "discovered", "invent", "invented", "found", "establish", "founded",
    "happen", "happened", "mean", "means", "definition", "define", "apply", "applies",
    "obligation", "require", "requires", "govern", "governs", "locate", "located",
    "sit", "sits", "stand", "stands", "contain", "contains",
}

_GENERIC_ANCHOR_STOP = _OPENERS | _STOP | _UNIT_NOUNS | {
    "question", "answer", "following", "according", "document", "documents", "source",
    "sources", "text", "passage", "stated", "says", "say", "name", "names",
}


@dataclass(frozen=True)
class Relation:
    predicate: str | None = None
    subject: str | None = None
    object: str | None = None
    direction: str = "unknown"


@dataclass(frozen=True)
class Constraints:
    required_anchors: tuple[str, ...] = ()
    scope: str | None = None
    time: str | None = None
    completeness: str = "none"


@dataclass(frozen=True)
class QuestionPlan:
    operation: str = "retrieve"
    answer_role: str = "attribute"
    answer_type: str = "entity"
    relation: Relation = field(default_factory=Relation)
    constraints: Constraints = field(default_factory=Constraints)
    parse_status: str = "partial"
    evidence_span: tuple[int, int] | None = None

    def to_dict(self) -> dict:
        out = asdict(self)
        out["relation"] = asdict(self.relation)
        out["constraints"] = asdict(self.constraints)
        return out


def _anchors(question: str, words: list[str]) -> tuple[str, ...]:
    out = []
    for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]*|\d+", question):
        if word.lower() in _GENERIC_ANCHOR_STOP:
            continue
        if (word[:1].isupper() or any(ch.isdigit() for ch in word)) and word.lower() not in out:
            out.append(word.lower())
    for word in words:
        if (word not in _GENERIC_ANCHOR_STOP and len(word) > 2
                and word in {"obligation", "definition", "meaning"}):
            if word not in out:
                out.append(word)
    return tuple(out)


def _answer_type(question: str) -> tuple[str, str]:
    low = " " + question.lower().strip() + " "
    if re.search(r"\b(who|whom|whose)\b", low):
        return "person", "subject"
    if re.search(r"\bwhere\b", low):
        return "place", "place"
    if re.search(r"\bwhen\b|\bwhat (date|day|year|time)\b", low):
        return "time", "time"
    if re.search(r"\b(how many|how much|how old|how long|how far|how often)\b", low):
        return "quantity", "quantity"
    if re.search(r"\b(meaning|definition|define)\b", low):
        return "definition", "attribute"
    if re.search(r"\bwhy\b", low):
        return "event", "attribute"
    if re.search(r"\bhow\b", low):
        return "event", "attribute"
    if re.search(r"\bwhich\b", low):
        return "entity", "attribute"
    if re.search(r"\b(is|are|was|were|do|does|did|can|could|will|would|should)\b", low):
        return "boolean", "attribute"
    return "object", "object"


def _predicate(words: list[str], question: str) -> str | None:
    for word in words:
        if word in _PREDICATES:
            return word
        if word.endswith("s") and word[:-1] in _PREDICATES:
            return word[:-1]
    return None


def _is_unit(word: str) -> bool:
    if word in _UNIT_NOUNS:
        return True
    if word.endswith("ies") and word[:-3] + "y" in _UNIT_NOUNS:
        return True
    if word.endswith("s") and word[:-1] in _UNIT_NOUNS:
        return True
    return False


def parse_question(question: str) -> QuestionPlan:
    text = (question or "").strip()
    tokens = tokenize(text)
    words = [w for w in tokens if w not in _STOP and w not in _OPENERS]
    if not text or not tokens or "?" not in text:
        return QuestionPlan(parse_status="failed")
    answer_type, answer_role = _answer_type(text)
    low = " " + text.lower() + " "
    anchors = _anchors(text, words)
    predicate = _predicate(words, text)
    subject = anchors[0] if anchors else None
    objects = anchors[1:] if len(anchors) > 1 else ()
    obj = objects[0] if objects else None
    direction = "unknown"
    if answer_role in {"subject", "person", "quantity", "time", "place"}:
        direction = "subject_is_answer" if anchors else "unknown"
    elif answer_role == "object":
        direction = "object_is_answer" if anchors else "unknown"
    has_unit = any(_is_unit(w) for w in words)
    structure_cue = any(cue in low for cue in _STRUCTURE_CUES)
    operation = "structure" if (has_unit and structure_cue) else "retrieve"
    if re.search(r"\b(sum|total|combined|altogether|difference|minus|plus)\b", low):
        operation = "derive"
    completeness = "none"
    if re.search(r"\bhow many\b|\bexact(ly)?\b|\bnumber of\b", low):
        completeness = "exact_count"
    if re.search(r"\b(all|every|each|list|enumerate)\b", low):
        completeness = "all" if re.search(r"\b(all|every|each)\b", low) else "list"
    if re.search(r"\b(first|last|longest|shortest|largest|smallest|most|fewest|least)\b", low):
        completeness = "superlative"
    time = None
    m = re.search(r"\b(?:in|on|at|by|before|after|during)\s+(\d{4}|\d{1,2}:\d{2}|[A-Z][a-z]+\s+\d{1,2})\b", text)
    if m:
        time = m.group(1)
    constraints = Constraints(
        required_anchors=anchors,
        time=time,
        completeness=completeness,
    )
    relation = Relation(predicate=predicate, subject=subject if answer_role != "subject" else None,
                        object=obj, direction=direction)
    # An unrecognized predicate is never guessed: partial plans assert no
    # relation constraints.
    status = "parsed" if predicate else "partial"
    return QuestionPlan(operation=operation, answer_role=answer_role, answer_type=answer_type,
                        relation=relation, constraints=constraints, parse_status=status)


__all__ = ["Constraints", "QuestionPlan", "Relation", "parse_question"]
