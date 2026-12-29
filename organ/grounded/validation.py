"""Deterministic candidate validation over generic QuestionPlans.

Only confident violations veto: type/quantity mismatch, missing parsed
relation predicate, exact-count/list/superlative completeness, and conflicting
parsed relation frames. Unparsed plans never assert relation constraints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from organ.grounded import evidence
from organ.grounded.decision import DeterministicChecks
from organ.grounded.question import QuestionPlan, parse_question


_RELATION_ALTS = {
    "father": {"father", "begat", "begot", "sire"},
    "mother": {"mother", "bare", "bear"},
    "wife": {"wife", "married", "marry", "spouse", "wed"},
    "husband": {"husband", "married", "marry", "spouse", "wed"},
    "brother": {"brother", "sibling"},
    "sister": {"sister", "sibling"},
    "son": {"son", "child", "begat", "begot"},
    "daughter": {"daughter", "child"},
    "child": {"child", "son", "daughter"},
    "parent": {"parent", "father", "mother"},
    "married": {"married", "marry", "wife", "husband", "wed"},
    "kill": {"kill", "killed", "slew", "slain", "die", "died"},
    "create": {"create", "created", "made", "make", "build", "built"},
    "build": {"build", "built", "made", "make", "create", "created"},
    "make": {"make", "made", "build", "built", "create", "created"},
    "write": {"write", "wrote", "written"},
    "teach": {"teach", "taught"},
    "rule": {"rule", "ruled", "king", "govern", "governed"},
    "lead": {"lead", "led"},
    "travel": {"travel", "journey", "journeyed", "went", "go"},
    "live": {"live", "lived", "dwelt", "dwell"},
    "work": {"work", "worked", "wrought"},
    "own": {"own", "owned", "possess", "possessed"},
    "give": {"give", "gave", "given"},
    "send": {"send", "sent"},
    "speak": {"speak", "spoke", "said", "say"},
    "say": {"say", "said", "speak", "spoke"},
    "tell": {"tell", "told", "say", "said"},
    "carry": {"carry", "carried", "bore", "bear"},
    "find": {"find", "found", "discover", "discovered"},
    "happen": {"happen", "happened", "occur", "occurred"},
    "apply": {"apply", "applies", "applied", "obligation", "require", "requires"},
    "require": {"require", "requires", "required", "apply", "applies"},
    "mean": {"mean", "means", "meaning", "definition", "define"},
    "locate": {"locate", "located", "situated", "sit", "stands"},
}

_NUMBER_RE = re.compile(r"\b(?:\d[\d,.]*|one|two|three|four|five|six|seven|eight|nine|ten|"
                        r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|"
                        r"eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
                        r"eighty|ninety|hundred|thousand)\b", re.I)
_COUNT_RE = re.compile(r"\b\d[\d,.]*\b", re.I)


@dataclass(frozen=True)
class RelationFrame:
    predicate: str | None
    subject: str | None
    object: str | None
    direction: str
    values: tuple[str, ...] = ()
    anchors: tuple[str, ...] = ()
    parse_status: str = "failed"
    evidence: str = ""


@dataclass
class ValidationResult:
    checks: DeterministicChecks = field(default_factory=DeterministicChecks)
    frame: RelationFrame | None = None
    reasons: tuple[str, ...] = ()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _predicate_terms(predicate: str) -> set[str]:
    base = predicate.lower().strip()
    out = {base}
    if base.endswith("s") and len(base) > 3:
        out.add(base[:-1])
    if base.endswith("ed") and len(base) > 4:
        out.add(base[:-2])
    if base.endswith("ing") and len(base) > 5:
        out.add(base[:-3])
    out |= _RELATION_ALTS.get(base, set())
    return out


def _find_anchor(sentence: str, anchors: tuple[str, ...]) -> bool:
    words = set(_words(sentence))
    for anchor in anchors:
        low = anchor.lower()
        if low in words:
            return True
        if any(w.startswith(low) or low.startswith(w) for w in words if len(w) > 3 and len(low) > 3):
            return True
    return False


def extract_relation_frame(question: str, sentence: str,
                           plan: QuestionPlan | None = None) -> RelationFrame:
    plan = plan or parse_question(question)
    predicate = plan.relation.predicate
    if plan.parse_status == "failed" or not predicate:
        return RelationFrame(None, None, None, "unknown", parse_status="partial")
    words = _words(sentence)
    terms = _predicate_terms(predicate)
    matched_terms = [w for w in words if w in terms]
    anchors = plan.constraints.required_anchors
    anchor_ok = _find_anchor(sentence, anchors) if anchors else True
    values = tuple(
        v.lower().strip(".,;:!?")
        for v in evidence.extract_answer_values(question, sentence)
        if v.lower().strip(".,;:!?") not in {a.lower() for a in anchors}
    )
    status = "parsed" if matched_terms and anchor_ok and values else "partial"
    return RelationFrame(
        predicate=predicate,
        subject=anchors[0] if anchors else None,
        object=None,
        direction=plan.relation.direction,
        values=values,
        anchors=anchors,
        parse_status=status,
        evidence=matched_terms[0] if matched_terms else "",
    )


def _completeness_ok(question: str, sentence: str, plan: QuestionPlan,
                     values: tuple[str, ...]) -> bool:
    mode = plan.constraints.completeness
    if mode == "exact_count":
        return bool(_COUNT_RE.search(sentence) or _NUMBER_RE.search(sentence))
    if mode == "all":
        low = sentence.lower()
        return bool(re.search(r"\b(all|every|each|both)\b|[,;]\s*\w+.*\band\b", low)) or len(values) >= 2
    if mode == "list":
        low = sentence.lower()
        return bool(re.search(r"[,;]|\band\b|\bor\b|(^|\n)\s*[-*]", low)) or len(values) >= 2
    if mode == "superlative":
        low = sentence.lower()
        return bool(re.search(r"\b(first|last|most|least|fewest|largest|smallest|longest|shortest|"
                              r"best|worst|highest|lowest|oldest|youngest|earliest|latest|"
                              r"biggest|greatest|maximum|minimum)\b|\w+est\b", low))
    return True


def _answer_type_ok(answer_type: str, sentence: str, values: tuple[str, ...]) -> bool:
    if answer_type == "quantity":
        return bool(values) and bool(_NUMBER_RE.search(sentence) or _COUNT_RE.search(sentence))
    if answer_type == "time":
        return bool(_NUMBER_RE.search(sentence) or re.search(
            r"\b(january|february|march|april|may|june|july|august|september|october|"
            r"november|december|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
            r"dawn|noon|dusk|morning|evening|night|year|day|hour|minute)\b", sentence.lower()))
    if answer_type in {"person", "place", "object"}:
        return bool(values)
    return True


def validate_candidate(question: str, sentence: str, context: str | None = None,
                       plan: QuestionPlan | None = None) -> ValidationResult:
    plan = plan or parse_question(question)
    checks = DeterministicChecks()
    if plan.parse_status == "failed":
        return ValidationResult(checks=checks)
    if (plan.parse_status == "partial" and not plan.constraints.required_anchors
            and plan.relation.predicate is None):
        return ValidationResult(checks=checks)
    values = tuple(evidence.extract_answer_values(question, sentence))
    answer_type_ok = _answer_type_ok(plan.answer_type, sentence, values)
    completeness_ok = _completeness_ok(question, sentence, plan, values)
    frame = extract_relation_frame(question, sentence, plan)
    relation_ok = True
    if (plan.parse_status == "parsed" and plan.relation.predicate
            and plan.answer_type in {"person", "place", "time", "quantity"}):
        # Only veto a keyword/role question when the sentence contains neither
        # the parsed predicate nor a generic synonym, and it is not a definition.
        if plan.answer_type != "definition":
            relation_ok = frame.parse_status == "parsed"
    checks = DeterministicChecks(
        answer_type_ok=answer_type_ok,
        relation_ok=relation_ok,
        completeness_ok=completeness_ok,
    )
    reasons = []
    if not answer_type_ok:
        reasons.append("answer_type")
    if not relation_ok:
        reasons.append("relation")
    if not completeness_ok:
        reasons.append("completeness")
    return ValidationResult(checks=checks, frame=frame, reasons=tuple(reasons))


def relation_conflicts(question: str, sentences: list[str],
                       plan: QuestionPlan | None = None) -> dict:
    """Group parsed relation frames by predicate+anchors and detect disjoint values."""
    plan = plan or parse_question(question)
    groups: dict[tuple, dict] = {}
    for index, sentence in enumerate(sentences):
        frame = extract_relation_frame(question, sentence, plan)
        if frame.parse_status != "parsed":
            continue
        key = (frame.predicate, frame.anchors, plan.answer_type,
               plan.constraints.scope, plan.constraints.time)
        entry = groups.setdefault(key, {"values": set(), "indices": set(),
                                        "sentences": []})
        entry["values"].update(frame.values)
        entry["indices"].add(index)
        entry["sentences"].append(index)
    conflict = False
    values = set()
    sentence_groups: dict[str, set] = {}
    for entry in groups.values():
        vals = {v for v in entry["values"] if v}
        if len(vals) < 2:
            continue
        # Conflict only when at least two value groups are disjoint; shared
        # aliases avoid treating overlapping extractions as contradiction.
        disjoint = False
        vals_list = list(vals)
        for i, a in enumerate(vals_list):
            for b in vals_list[i + 1:]:
                if a == b or a in b or b in a:
                    continue
                disjoint = True
                break
            if disjoint:
                break
        if disjoint:
            conflict = True
            values.update(vals)
            for idx in entry["indices"]:
                sentence_groups[str(idx)] = vals
    return {"conflict": conflict, "values": sorted(values), "groups": sentence_groups}


__all__ = ["RelationFrame", "ValidationResult", "extract_relation_frame",
           "relation_conflicts", "validate_candidate"]
