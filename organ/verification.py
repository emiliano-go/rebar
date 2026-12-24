"""Verification & Calibration Organ: evidence checks and calibrated confidence.

This organ judges an answer against the evidence it cites, and calibrates a
confidence value so a reported number tracks the probability that the answer
is correct.  It verifies; it never generates:

* :func:`verify_answer` runs deterministic claim/evidence checks plus a
  lexical NLI-style entailment/contradiction/unknown score and an answer-type
  compatibility check, then returns a verdict with per-organ calibration.
* :func:`evidence_sufficiency` decides, before any answer is produced, whether
  the evidence even has the terms and numbers the question needs.
* :func:`calibrate_confidence` maps raw evidence strength onto a calibrated
  confidence in [0, 1], with a fallback when no history exists.

Everything is deterministic: the same question, answer and evidence give the
same verdict on every host.  No gold label, benchmark identity or model output
is consulted.  A weak or contradictory answer abstains rather than inventing a
value.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

#: Verdicts this organ can return.
VERDICT_PASS = "pass"
VERDICT_FAIL = "fail"
VERDICT_UNKNOWN = "unknown"
VERDICT_ABSTAIN = "abstain"

#: NLI-style relation labels.
ENTAILMENT = "entailment"
CONTRADICTION = "contradiction"
NEUTRAL = "neutral"

_STOP = frozenset("""
a an and are as at be been but by can could did do does for from had has have
how i if in into is it its just me my of on or our so that the their them then
there these they this to was we were what when where which who why will with
would you your
""".split())

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
_CURRENCY = re.compile(r"[$\u20ac\u00a3\u00a5\u20b9]")
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")
_DATE = re.compile(r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")


# ------------------------------------------------------------------- helpers
def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _content(text: str) -> List[str]:
    return [w for w in _tokens(text) if w not in _STOP]


def _numbers(text: str) -> List[str]:
    out = []
    for m in _NUM.findall(str(text or "")):
        m = m.replace(",", "").rstrip(".")
        if m:
            out.append(m)
    return out


def _is_number_answer(text: str) -> bool:
    t = str(text or "").strip()
    return bool(t) and bool(re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?%?", t))


def _asked_shape(question: str) -> str:
    q = str(question or "")
    if re.search(r"\bhow (?:many|much|long|old|often)\b|\bwhat (?:number|count|total)"
                 r"\b|\bcount\b", q, re.I):
        return "number"
    if re.search(r"\bwhen\b|\bwhat (?:year|date|time)\b", q, re.I):
        return "date"
    if re.search(r"\b(?:is|are|was|were|does|do|did|can|will)\b", q, re.I):
        return "boolean"
    return "text"


def _answer_shape(answer: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return "empty"
    if _is_number_answer(text) or _NUM.search(text):
        return "number"
    if _DATE.search(text):
        return "date"
    if text.lower() in ("yes", "no", "true", "false"):
        return "boolean"
    return "text"


# ---------------------------------------------------- deterministic NLI score
def _lexical_nli(evidence: str, claim: str) -> Dict[str, float]:
    """A deterministic entailment/contradiction/unknown score.

    No model: word overlap and number agreement over the evidence and the
    declarative claim.  Contradiction wins on a direct numeric/date conflict
    about the same subject; otherwise overlap size decides entailment vs
    neutral.
    """
    ev = str(evidence or "")
    cl = str(claim or "")
    e_toks = set(_content(ev))
    c_toks = set(_content(cl))
    e_nums = set(_numbers(ev))
    c_nums = set(_numbers(cl))

    # numeric contradiction: claim states a number/date the evidence never has
    if c_nums and e_nums and not (c_nums <= e_nums):
        overlap = c_nums & e_nums
        if not overlap:
            return {ENTAILMENT: 0.0, CONTRADICTION: 0.9, NEUTRAL: 0.1}
        if len(c_nums - e_nums) >= len(c_nums - overlap) and (c_nums - e_nums):
            return {ENTAILMENT: 0.2, CONTRADICTION: 0.6, NEUTRAL: 0.2}

    if not c_toks:
        return {ENTAILMENT: 0.0, CONTRADICTION: 0.0, NEUTRAL: 1.0}
    shared = c_toks & e_toks
    coverage = len(shared) / len(c_toks) if c_toks else 0.0

    # every claim token missing from evidence -> neutral (no support)
    if coverage == 0.0:
        return {ENTAILMENT: 0.0, CONTRADICTION: 0.0, NEUTRAL: 1.0}

    # a claim number that never appears -> no entailment, lean contradiction
    if c_nums and not (c_nums <= e_nums):
        return {ENTAILMENT: 0.05, CONTRADICTION: 0.55, NEUTRAL: 0.4}

    entail = min(0.99, 0.4 + 0.6 * coverage)
    return {ENTAILMENT: entail, CONTRADICTION: 0.05,
            NEUTRAL: 1.0 - entail - 0.05}


def nli_score(evidence: str, claim: str) -> Dict[str, float]:
    """NLI-style scores for a (premise, hypothesis) pair, always in [0,1]."""
    return _lexical_nli(evidence, claim)


# ----------------------------------------------------------- type compatibility
def _type_compatible(question: str, answer: str) -> Tuple[bool, str]:
    asked = _asked_shape(question)
    got = _answer_shape(answer)
    if got == "empty":
        return False, "empty_answer"
    if asked == "number" and got != "number":
        return False, "expected_number_got_%s" % got
    if asked == "date" and got not in ("date", "number"):
        return False, "expected_date_got_%s" % got
    if asked == "boolean" and got != "boolean":
        return False, "expected_boolean_got_%s" % got
    return True, ""


def _citation_grounded(answer: str, evidence_texts: Sequence[str]) -> float:
    """Fraction of answer content words present in any cited evidence."""
    ev = set()
    for e in evidence_texts or []:
        ev.update(_content(e))
    a_toks = _content(answer)
    if not a_toks:
        return 0.0
    return sum(1 for t in a_toks if t in ev) / len(a_toks)


# ---------------------------------------------------------------- report type
@dataclass(frozen=True)
class VerificationReport:
    """The verdict plus the scores and calibration behind it."""

    verdict: str
    score: float
    nli: Dict[str, float] = field(default_factory=dict)
    reason: str = ""
    type_compatible: bool = True
    citation_grounding: float = 0.0
    calibrated_confidence: float = 0.0
    per_organ: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {"verdict": self.verdict, "score": round(self.score, 4),
                "nli": {k: round(v, 4) for k, v in self.nli.items()},
                "reason": self.reason,
                "type_compatible": self.type_compatible,
                "citation_grounding": round(self.citation_grounding, 4),
                "calibrated_confidence": round(self.calibrated_confidence, 4),
                "per_organ": {k: round(v, 4)
                              for k, v in self.per_organ.items()}}


@dataclass(frozen=True)
class SufficiencyReport:
    """Whether the evidence can support an answer to the question."""

    sufficient: bool
    score: float
    reason: str = ""
    subject_coverage: float = 0.0
    has_number: bool = False
    has_subject: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {"sufficient": self.sufficient, "score": round(self.score, 4),
                "reason": self.reason,
                "subject_coverage": round(self.subject_coverage, 4),
                "has_number": self.has_number, "has_subject": self.has_subject}


# ---------------------------------------------------------------- verification
def verify_answer(question: str, answer: str,
                  evidence: Sequence[str] = (),
                  calibrated: bool = True) -> VerificationReport:
    """Verify an answer against cited evidence.

    Runs deterministic claim checks, the lexical NLI score, answer-type
    compatibility and citation grounding, then folds them into one score.  A
    contradiction, an incompatible answer type, or a claim the evidence cannot
    touch yields ``abstain``/``fail``; otherwise ``pass`` or ``unknown`` by
    the score.  Returns a :class:`VerificationReport`.  This organ never
    produces a value of its own: the ``answer`` is only judged.
    """
    question = str(question or "")
    answer = str(answer or "")
    evidence = list(evidence or [])

    type_ok, type_reason = _type_compatible(question, answer)
    if not type_ok:
        return VerificationReport(VERDICT_ABSTAIN, 0.0, {}, type_reason, False,
                                  0.0, 0.0, {})

    evidence_text = "\n".join(e for e in evidence if e)
    nli = _lexical_nli(evidence_text, answer)
    grounding = _citation_grounded(answer, evidence)

    # fold scores into one: entailment lifts, contradiction and low grounding
    # drag it down; neutral evidence is an unknown, not a pass.
    entail = nli.get(ENTAILMENT, 0.0)
    contra = nli.get(CONTRADICTION, 0.0)
    score = entail - contra
    score = score * (0.5 + 0.5 * grounding)

    if contra >= 0.5:
        verdict, reason = VERDICT_FAIL, "contradiction_with_evidence"
    elif not evidence_text:
        verdict, reason = VERDICT_ABSTAIN, "no_evidence"
    elif score >= 0.4 and grounding >= 0.5:
        verdict, reason = VERDICT_PASS, ""
    elif score >= 0.15:
        verdict, reason = VERDICT_UNKNOWN, "weak_support"
    else:
        verdict, reason = VERDICT_ABSTAIN, "insufficient_evidence"

    per_organ = {}
    conf = 0.0
    if calibrated:
        conf = calibrate_confidence(entail, contra, grounding)
        per_organ = _organ_confidences(nli, grounding)

    return VerificationReport(verdict, score, nli, reason, type_ok, grounding,
                              conf, per_organ)


def evidence_sufficiency(question: str,
                         evidence: Sequence[str] = ()) -> SufficiencyReport:
    """Decide whether the evidence has the terms and numbers the question needs.

    A question that asks for a number but whose evidence holds none is
    insufficient, as is a question whose subject terms never appear.  Returns
    a :class:`SufficiencyReport`.
    """
    question = str(question or "")
    evidence = list(evidence or [])
    ev = "\n".join(e for e in evidence if e)
    q_content = _content(question)

    has_number = bool(_numbers(ev)) or bool(_PERCENT.search(ev))
    has_subject = False
    coverage = 0.0
    if q_content and ev:
        e_toks = set(_tokens(ev))
        coverage = sum(1 for w in q_content if w in e_toks) / len(q_content)
        has_subject = coverage >= 0.3

    asks_number = bool(re.search(r"\bhow (?:many|much|long|old|often)\b"
                                 r"|\b(?:number|count|total)\b", question, re.I))
    reason = ""
    if not ev:
        sufficient, score = False, 0.0
        reason = "no_evidence"
    elif asks_number and not has_number:
        sufficient, score = False, 0.2
        reason = "number_asked_but_no_number_in_evidence"
    elif not has_subject and q_content:
        sufficient, score = False, 0.3
        reason = "question_subject_not_in_evidence"
    else:
        score = 0.6 + 0.4 * coverage
        sufficient, score = score >= 0.5, score
        if not sufficient:
            reason = "weak_subject_coverage"
    return SufficiencyReport(sufficient, score, reason, coverage,
                             has_number, has_subject)


# ---------------------------------------------------------------- calibration
def _logit(x: float) -> float:
    x = min(0.9999, max(0.0001, x))
    return math.log(x / (1.0 - x))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def calibrate_confidence(entailment: float = 0.0, contradiction: float = 0.0,
                         grounding: float = 0.0,
                         history: Optional[Sequence[Tuple[float, bool]]] = None
                         ) -> float:
    """Map evidence strength to a calibrated confidence in [0, 1].

    Base signal is a soft blend of entailment, grounding and (negated)
    contradiction.  When ``history`` of ``(confidence, correct_bool)`` pairs is
    given, a temperature fitted from its reliability shifts the logit so the
    reported confidence tracks observed accuracy.  With no history the
    temperature defaults to 1.0 (identity calibration).
    """
    ent = min(1.0, max(0.0, float(entailment)))
    con = min(1.0, max(0.0, float(contradiction)))
    grd = min(1.0, max(0.0, float(grounding)))
    raw = 0.45 * ent + 0.35 * grd - 0.2 * con
    raw = min(1.0, max(0.0, raw))
    temp = 1.0
    if history:
        temp = _fit_temperature(history)
    z = _logit(raw) / temp
    return round(_sigmoid(z), 6)


def _fit_temperature(history: Sequence[Tuple[float, bool]]) -> float:
    """Temperature that aligns mean confidence with observed accuracy."""
    clean = [(float(c), bool(y)) for c, y in history or []
             if 0.0 < float(c) < 1.0]
    if not clean:
        return 1.0
    mean_conf = sum(c for c, _ in clean) / len(clean)
    acc = sum(1 for _, y in clean if y) / len(clean)
    if acc <= 0.0 or acc >= 1.0 or mean_conf <= 0.0 or mean_conf >= 1.0:
        return 1.0
    # temp = logit(acc) / logit(mean_conf); clip to a sane range
    temp = _logit(acc) / _logit(mean_conf)
    return min(3.0, max(0.2, temp))


def _organ_confidences(nli: Dict[str, float], grounding: float) -> Dict[str, float]:
    """Per-organ calibrated confidence components (entail/ground/contradict)."""
    return {
        "entailment_organ": calibrate_confidence(nli.get(ENTAILMENT, 0.0), 0.0,
                                                 grounding),
        "grounding_organ": calibrate_confidence(0.0, 0.0, grounding),
        "contradiction_organ": calibrate_confidence(
            0.0, nli.get(CONTRADICTION, 0.0), grounding),
    }


def calibration_report(pairs: Sequence[Tuple[float, bool]],
                       n_bins: int = 10) -> Dict[str, Any]:
    """Reliability/ECE summary over ``[(confidence, correct_bool)]`` pairs."""
    clean = [(min(1.0, max(0.0, float(c))), bool(y)) for c, y in pairs or []]
    n = len(clean)
    if not n:
        return {"n": 0, "accuracy": None, "mean_confidence": None, "ece": None}
    acc = sum(1 for _, y in clean if y) / n
    mean_conf = sum(c for c, _ in clean) / n
    # equal-mass bins for ECE
    clean.sort(key=lambda x: x[0])
    ece = 0.0
    for i in range(max(1, min(n_bins, n))):
        lo = i * n // max(1, min(n_bins, n))
        hi = (i + 1) * n // max(1, min(n_bins, n))
        chunk = clean[lo:hi]
        if not chunk:
            continue
        mc = sum(c for c, _ in chunk) / len(chunk)
        ma = sum(1 for _, y in chunk if y) / len(chunk)
        ece += (len(chunk) / n) * abs(mc - ma)
    return {"n": n, "accuracy": round(acc, 4),
            "mean_confidence": round(mean_conf, 4), "ece": round(ece, 4)}
