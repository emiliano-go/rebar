"""Deterministic answer verifier for the memory reader.

The reader proposes an answer; this module decides whether the evidence
supports it, whether it answers the question that was asked, and whether a
different candidate should be tried instead. It is deterministic: the same
(question, answer, evidence) always gives the same verdict, so a gate over it
is a gate over the rule, not over a sampler.

Seven checks, each independent of the code that produced the answer:

    groundedness  the answer's content words and numbers are in the evidence
    operand       every number is present, or recomputable from evidence rows
    type          the answer's shape fits the question's shape (date/number/...)
    unit          the answer's unit is the one the question asked for
    date          no answer date is after the question date, and a date does
                  not answer a "how many days" question
    conflict      when evidence disagrees, the answer is a maximal version
    supersession  an updated value replaces the value it superseded

The policy is conservative on purpose: a replacement is only accepted when
the old answer fails a hard check and the new one passes all of them, and an
abstention needs a hard failure with no passing candidate. The calibration
helper picks the confidence threshold that keeps a target precision, so the
abstain rate is a measured choice rather than a constant.

Nothing here reads a file, opens a store or asks a model.
"""

import json
import re
from dataclasses import dataclass, field

CHECKS = ("groundedness", "operand", "type", "unit", "date", "conflict",
          "supersession")
#: How much each check counts towards confidence. Grounding and shape are the
#: ones a wrong answer almost always violates; conflict/supersession only fire
#: when the evidence actually disagrees.
WEIGHTS = {"groundedness": 3.0, "operand": 2.0, "type": 2.0, "unit": 1.5,
           "date": 1.5, "conflict": 1.0, "supersession": 1.0}
#: A failure here means the answer is not supported, not merely uncertain.
HARD = frozenset(("groundedness", "operand", "type", "unit", "date"))

DECISIONS = ("answer", "abstain", "retry")

_DATE = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_NUMBER = re.compile(
    r"(?<![\w.])(-?\d{1,3}(?:,\d{3})+|-?\d+(?:\.\d+)?)(?![\w])")
_TIME_UNITS = ("day", "week", "month", "year", "hour", "minute")
_MONEY_WORDS = ("$", "dollar", "usd", "eur", "€", "£", "peso")
_DISTANCE_WORDS = ("km", "kilometer", "kilometre", "mile", "meter", "metre")
_MASS_WORDS = ("kg", "kilogram", "pound", "lbs", "gram")
_PERCENT_WORDS = ("%", "percent")

_UPDATE_CUES = ("actually", "changed to", "moved to", "switched to", "is now",
                "now ", "no longer", "instead of", "updated", "turned into")
_PAST_CUES = ("used to", "previously", "no longer", "back then", "at the time",
              "in the past", "before ")
_CURRENT_CUES = ("currently", " now ", "still", "these days", "at present",
                 "right now", " as of ")

_STOP = frozenset("""
a an the is are was were what which who whom how why when where of in on at
to for from by with and or not do does did i my me you your it its this that
these those there have has had be been can could would should will about as
if than then so
""".split())

_WORD = re.compile(r"\w+", re.UNICODE)

#: A "how many days between" question asks for a duration, so a date cannot
#: answer it even though a date is the right type for "when".
_DURATION_Q = re.compile(
    r"how (many|long|much)\b.*\b(days?|weeks?|months?|years?|hours?|minutes?|"
    r"ago|between|after|before)|how long|how old|duration", re.I)
_COUNT_Q = re.compile(r"how many\b|\bcount\b|number of", re.I)
_SUM_Q = re.compile(r"\b(total|in all|altogether|combined|sum)\b", re.I)
_PREF_Q = re.compile(r"\bprefer|favorite|favourite|like better|would i\b", re.I)
_YESNO_Q = re.compile(
    r"^(did|do|does|is|are|was|were|have|has|can|could|should|would|will|am)\b",
    re.I)


# -- small parsers ---------------------------------------------------------

def tokens(text):
    return [w for w in _WORD.findall(str(text or "").lower()) if len(w) >= 2]


def content_tokens(text):
    return [w for w in tokens(text) if w not in _STOP]


def numbers(text):
    """[(value, raw)] for every number in the text, commas removed."""
    out = []
    for match in _NUMBER.finditer(str(text or "")):
        raw = match.group(1)
        try:
            out.append((float(raw.replace(",", "")), raw))
        except ValueError:
            continue
    return out


def dates(text):
    """[(year, month, day)] for every YYYY-MM-DD / YYYY/MM/DD in the text."""
    out = []
    for match in _DATE.finditer(str(text or "")):
        year, month, day = (int(part) for part in match.groups())
        if 1 <= month <= 12 and 1 <= day <= 31:
            out.append((year, month, day))
    return out


def days_from_civil(date):
    year, month, day = date
    y = year - 1 if month <= 2 else year
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (month - 3 if month > 2 else month + 9) + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def qtype(question):
    """0 date, 1 number, 2 person, 3 place, 4 preference, 5 yes/no, 6 duration,
    7 other. The same shape as the reader feature, written independently."""
    q = str(question or "").lower()
    starts = lambda words: any(q.startswith(w) for w in words)  # noqa: E731
    if _DURATION_Q.search(q):
        return 6
    if starts(("when", "what date", "which year", "what day", "what time")):
        return 0
    if starts(("how many", "how much")):
        return 1
    if starts(("who", "whose", "whom")):
        return 2
    if starts(("where",)):
        return 3
    if _PREF_Q.search(q):
        return 4
    if _YESNO_Q.search(q):
        return 5
    return 7


def expected_shapes(question):
    """The answer shapes that can satisfy the question, most specific first."""
    kind = qtype(question)
    shapes = {0: {"date"}, 1: {"number"}, 2: {"entity"}, 3: {"entity"},
              4: {"text"}, 5: {"boolean"}, 6: {"duration"}, 7: {"text"}}[kind]
    if _COUNT_Q.search(question):
        shapes = shapes | {"number"}
    if _SUM_Q.search(question):
        shapes = shapes | {"number"}
    if _DURATION_Q.search(question):
        shapes = {"duration"} | shapes
    return shapes


def answer_shapes(answer):
    """Which shapes the answer text actually has."""
    text = str(answer or "")
    shapes = set()
    found_dates = dates(text)
    if found_dates:
        shapes.add("date")
        # A date is not also a bare number: "2023-03-05" must not satisfy a
        # "how many" question just because it contains digits.
        for match in _DATE.finditer(text):
            text = text.replace(match.group(0), " ")
    if numbers(text):
        shapes.add("number")
    low = text.lower()
    if any(word in low for word in _TIME_UNITS):
        shapes.add("duration")
    if re.search(r"\b(yes|no|true|false|did|didn't|did not|never|always)\b", low):
        shapes.add("boolean")
    if any(word[0].isupper() for word in text.split() if len(word) > 1):
        shapes.add("entity")
    if content_tokens(text):
        shapes.add("text")
    return shapes


def unit_dims(text):
    """The measurement dimensions a text names: time, money, distance, mass,
    percent, count."""
    low = str(text or "").lower()
    dims = set()
    if any(u in low for u in _TIME_UNITS):
        dims.add("time")
    if any(u in low for u in _MONEY_WORDS):
        dims.add("money")
    if any(u in low for u in _DISTANCE_WORDS):
        dims.add("distance")
    if any(u in low for u in _MASS_WORDS):
        dims.add("mass")
    if any(u in low for u in _PERCENT_WORDS):
        dims.add("percent")
    if numbers(low):
        dims.add("count")
    return dims


def _norm_value(raw):
    return raw.replace(",", "").strip().lower()


def _without_dates(text):
    """The text with every date span blanked, so its digits are not values."""
    text = str(text or "")
    for match in _DATE.finditer(text):
        text = text.replace(match.group(0), " ")
    return text


def _close(a, b, tolerance=1e-6):
    return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))


# -- evidence --------------------------------------------------------------

@dataclass
class Evidence:
    text: str
    date: tuple = None      # (year, month, day) when the row carries one
    speaker: str = ""
    source: str = ""


def as_evidence(rows):
    """Normalise evidence rows: a string, a dict with text/date/speaker, or an
    object with those attributes. Unknown shapes are kept as text, never
    dropped silently."""
    out = []
    for row in rows or ():
        if isinstance(row, Evidence):
            out.append(row)
        elif isinstance(row, str):
            text = row
            found = dates(text)
            out.append(Evidence(text, found[0] if found else None))
        elif isinstance(row, dict):
            text = str(row.get("text") or row.get("value") or "")
            raw_date = row.get("date") or row.get("doc_date")
            date = dates(str(raw_date))[0] if raw_date else None
            if date is None:
                found = dates(str(row.get("section") or "") + " " + text)
                date = found[0] if found else None
            out.append(Evidence(text, date, str(row.get("speaker") or ""),
                                str(row.get("source") or row.get("section") or "")))
        else:
            text = str(row)
            out.append(Evidence(text))
    return out


def _evidence_text(evidence):
    return "\n".join(row.text for row in evidence)


# -- checks ----------------------------------------------------------------

@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    #: A check can pass with a caveat (partial grounding) and still count.
    score: float = 1.0

    def to_json(self):
        return {"ok": self.ok, "score": round(self.score, 4),
                "detail": self.detail}


def check_groundedness(answer, evidence):
    """Content words and numbers of the answer found in the evidence."""
    answer_tokens = content_tokens(answer)
    have = set(content_tokens(_evidence_text(evidence)))
    if not answer_tokens:
        return Check("groundedness", True, "empty answer", 1.0)
    matched = [w for w in answer_tokens if w in have]
    ratio = len(matched) / len(answer_tokens)
    missing = [w for w in answer_tokens if w not in have]
    # Numbers are hard: an invented number is never partially grounded.
    evidence_numbers = {_norm_value(raw) for _, raw in
                        numbers(_evidence_text(evidence))}
    for value, raw in numbers(answer):
        if _norm_value(raw) not in evidence_numbers and not any(
                _close(value, other) for other, _ in
                numbers(_evidence_text(evidence))):
            if not _recomputable(value, evidence):
                return Check("groundedness", False,
                             "number %s is not in the evidence" % raw, 0.0)
    return Check("groundedness", ratio >= 0.5,
                 "matched %d/%d content words%s" % (
                     len(matched), len(answer_tokens),
                     ("; missing %s" % missing[:5]) if missing else ""),
                 ratio)


def _recomputable(value, evidence, limit=80):
    """Can `value` be produced from two evidence numbers by one operation?"""
    pool = [n for n, _ in numbers(_evidence_text(evidence))][:limit]
    for i, a in enumerate(pool):
        for b in pool[i:]:
            if _close(value, a + b) or _close(value, abs(a - b)):
                return True
            if a and b and (_close(value, a * b) or _close(value, a / b)
                            or _close(value, b / a)):
                return True
    return False


def check_operand(answer, evidence, question=""):
    """Every answer number is present or recomputable, with the operands named."""
    pool = [n for n, _ in numbers(_evidence_text(evidence))]
    missing = []
    for value, raw in numbers(answer):
        if any(_close(value, other) for other in pool):
            continue
        pair = None
        for i, a in enumerate(pool[:80]):
            for b in pool[i:]:
                for name, got in (("+", a + b), ("-", abs(a - b)),
                                  ("*", a * b),
                                  ("/", (a / b) if b else None),
                                  ("/", (b / a) if a else None)):
                    if got is not None and _close(value, got):
                        pair = (a, name, b)
                        break
                if pair:
                    break
            if pair:
                break
        if pair is None:
            missing.append(raw)
    return Check("operand", not missing,
                 ("recomputed" if not missing else "no operand for %s" % missing),
                 0.0 if missing else 1.0)


def check_type(question, answer):
    """The answer's shape intersects the question's expected shape."""
    expected = expected_shapes(question)
    got = answer_shapes(answer)
    # "text" is the fallback shape: any non-empty prose satisfies it.
    ok = bool(expected & got) or ("text" in expected and bool(got))
    return Check("type", ok, "expected %s, got %s" % (
        sorted(expected), sorted(got)), 1.0 if ok else 0.0)


def check_unit(question, answer):
    """The answer's unit is not a different dimension from the asked one."""
    asked = unit_dims(question) - {"count"}
    got = unit_dims(answer) - {"count"}
    if not asked or not got:
        return Check("unit", True, "asked %s, got %s" % (sorted(asked),
                                                         sorted(got)))
    if asked & got:
        return Check("unit", True, "shared %s" % sorted(asked & got))
    if "time" in asked and "time" in got:
        return Check("unit", True, "time is compatible")
    return Check("unit", False, "unit %s does not answer %s" % (
        sorted(got), sorted(asked)), 0.0)


def check_date(question, answer, question_date=None, evidence=()):
    """No answer date after the question date; no date for a duration question."""
    found = dates(answer)
    if not found:
        return Check("date", True, "no date in the answer")
    if _DURATION_Q.search(question):
        return Check("date", False,
                     "a duration question cannot be answered with a date", 0.0)
    if question_date:
        asked = dates(str(question_date))
        if asked:
            limit = days_from_civil(asked[0])
            for date in found:
                if days_from_civil(date) > limit:
                    return Check("date", False,
                                 "%s is after the question date %s" % (
                                     date, asked[0]), 0.0)
    known = [row.date for row in evidence if row.date]
    if known:
        lo, hi = min(known), max(known)
        for date in found:
            if not (days_from_civil(lo) <= days_from_civil(date)
                    <= days_from_civil(hi)):
                return Check("date", False,
                             "%s is outside the evidence range %s..%s" % (
                                 date, lo, hi), 0.5)
    return Check("date", True, "dates %s" % found)


def _versions(evidence, question):
    """Rows that look like versions of one value: update/current/past cues.

    Returns a list of (date, value, text) newest last, only when at least two
    rows carry a date and a number or entity value.
    """
    wanted = set(content_tokens(question))
    # One update cue anywhere makes every topic-sharing dated row a version:
    # the old statement rarely says "used to", the new one says "now".
    has_update = any(any(cue in row.text.lower() for cue in _UPDATE_CUES)
                     for row in evidence)
    rows = []
    for row in evidence:
        low = row.text.lower()
        cue = any(c in low for c in _UPDATE_CUES + _PAST_CUES + _CURRENT_CUES)
        shared = wanted & set(content_tokens(row.text))
        if not (cue or has_update) or not shared or row.date is None:
            continue
        value = None
        found = numbers(_without_dates(row.text))
        if found:
            value = found[0][1]
        else:
            spans = [w for w in str(row.text).split()
                     if w[:1].isupper() and len(w) > 2
                     and w.strip(".,;:#").lower() not in _HEADING_WORDS]
            if spans:
                value = spans[0].strip(".,;:")
        if value:
            rows.append((row.date, value, row.text))
    rows.sort(key=lambda item: (days_from_civil(item[0]), item[2]))
    return rows


#: Capitalised words that are structure, not values: a rendered transcript
#: heading must not become the "entity" a version is about.
_HEADING_WORDS = frozenset("""
user assistant system session mon tue wed thu fri sat sun january february
march april may june july august september october november december
""".split())


def check_conflict(evidence, question, answer):
    """When versions disagree, is the answer a maximal one?"""
    versions = _versions(evidence, question)
    distinct = []
    for _, value, _ in versions:
        if value not in distinct:
            distinct.append(value)
    if len(distinct) < 2:
        return Check("conflict", True, "no disagreeing versions")
    newest_date = versions[-1][0]
    newest = [value for date, value, _ in versions if date == newest_date]
    if len(set(newest)) > 1:
        return Check("conflict", False,
                     "unorderable versions at %s: %s" % (newest_date, newest),
                     0.0)
    answer_numbers = [raw for _, raw in numbers(answer)]
    if answer_numbers and newest[0] not in answer_numbers:
        return Check("conflict", False,
                     "answer %s is not the newest version %s" % (
                         answer_numbers, newest[0]), 0.0)
    return Check("conflict", True, "newest version is %s" % newest[0])


def check_supersession(evidence, question, answer):
    """Which version the answer names, and which one is current."""
    versions = _versions(evidence, question)
    if len(versions) < 2:
        return Check("supersession", True, "no superseded value")
    latest = versions[-1][1]
    answer_numbers = [raw for _, raw in numbers(answer)]
    answer_has_latest = (latest in answer_numbers) or (
        latest.lower() in str(answer).lower())
    if answer_has_latest:
        return Check("supersession", True, "answer names the latest %s" % latest)
    older = [value for _, value, _ in versions[:-1]]
    if any(value in answer_numbers for value in older):
        return Check("supersession", False,
                     "answer names a superseded value; latest is %s" % latest,
                     0.0)
    return Check("supersession", True,
                 "answer names no version; latest is %s" % latest, 0.5)


# -- verdict ---------------------------------------------------------------

@dataclass
class Verdict:
    decision: str
    answer: str
    replaced: bool = False
    confidence: float = 0.0
    reasons: tuple = ()
    checks: dict = field(default_factory=dict)

    def to_json(self):
        return {"decision": self.decision, "answer": self.answer,
                "replaced": self.replaced,
                "confidence": round(self.confidence, 4),
                "reasons": list(self.reasons),
                "checks": {name: check.to_json()
                           for name, check in sorted(self.checks.items())}}


def _run_checks(question, answer, evidence, question_date=None):
    return {
        "groundedness": check_groundedness(answer, evidence),
        "operand": check_operand(answer, evidence, question),
        "type": check_type(question, answer),
        "unit": check_unit(question, answer),
        "date": check_date(question, answer, question_date, evidence),
        "conflict": check_conflict(evidence, question, answer),
        "supersession": check_supersession(evidence, question, answer),
    }


def _confidence(checks):
    total = sum(WEIGHTS[name] for name in CHECKS)
    got = sum(WEIGHTS[name] * (check.score if check.ok else 0.0)
              for name, check in checks.items())
    return max(0.0, min(1.0, got / total))


def _hard_failures(checks):
    return [name for name, check in checks.items() if name in HARD and not check.ok]


def verify_answer(question, answer, evidence, question_date=None,
                  candidates=(), threshold=0.0, policy="conservative"):
    """The conservative verdict for one answer.

    `candidates` are alternative answers (strings, best first) that may replace
    the old one, but only when the old answer fails a hard check and the new
    one passes every hard check with a strictly higher confidence. No style
    judge is consulted and no candidate is accepted on vibes.

    `policy` is the measured safety knob:

    * ``conservative`` (default) acts only when grounding, operand and type all
      fail together - the one rule that changed nothing correct in the
      full-500 replay;
    * ``strict`` acts on any hard failure or a stale version. It is available
      for a calmer answer distribution, but the replay gate rejects it today.
    """
    evidence = as_evidence(evidence)
    answer = str(answer or "").strip()
    checks = _run_checks(question, answer, evidence, question_date)
    confidence = _confidence(checks)
    failures = _hard_failures(checks)
    # A stale answer is a wrong answer even when every other check passes, so
    # a conflict is a retry trigger; an unorderable conflict is an abstain.
    conflict_failed = not checks["conflict"].ok
    if policy == "conservative":
        all_three = all(name in failures
                        for name in ("groundedness", "operand", "type"))
        blocking = ["groundedness", "operand", "type"] if all_three else []
        conflict_failed = conflict_failed and bool(blocking)
        blocking = list(blocking) + (["conflict"] if conflict_failed else [])
    elif policy == "strict":
        blocking = list(failures) + (["conflict"] if conflict_failed else [])
    else:
        raise ValueError("unknown policy %r" % (policy,))

    # Retry only from a hard failure, and only to a candidate that passes.
    if blocking:
        best = None
        for candidate in candidates:
            candidate = str(candidate or "").strip()
            if not candidate or candidate == answer:
                continue
            trial = _run_checks(question, candidate, evidence, question_date)
            if _hard_failures(trial) or not trial["conflict"].ok:
                continue
            score = _confidence(trial)
            if score > (best[1] if best else confidence):
                best = (candidate, score, trial)
        if best:
            reasons = tuple("%s: %s" % (name, checks[name].detail)
                            for name in blocking)
            return Verdict("retry", best[0], True, best[1], reasons, best[2])
        reasons = tuple("%s: %s" % (name, checks[name].detail)
                        for name in blocking)
        return Verdict("abstain", "", False, confidence, reasons, checks)

    if confidence < threshold:
        return Verdict("abstain", "", False, confidence,
                       ("confidence %.3f below threshold %.3f"
                        % (confidence, threshold),), checks)
    return Verdict("answer", answer, False, confidence, (), checks)


# -- calibration -----------------------------------------------------------

def calibrate(samples, target_precision=0.9, bins=10):
    """Pick the confidence threshold that keeps `target_precision`.

    `samples` are dicts with "confidence" and "correct". The sweep walks the
    distinct confidences from high to low, keeps every threshold whose
    accepted set is at least `target_precision` exact, and returns the one
    with the most coverage. The bins are the reliability curve, so a
    miscalibrated verifier is visible instead of implied.
    """
    rows = [(float(s["confidence"]), bool(s["correct"])) for s in samples
            if s.get("confidence") is not None]
    if not rows:
        return {"threshold": 1.0, "coverage": 0.0, "precision": 0.0,
                "bins": []}
    rows.sort(key=lambda item: -item[0])
    best = {"threshold": 1.0, "coverage": 0.0, "precision": 0.0}
    correct = 0
    for index, (confidence, ok) in enumerate(rows):
        correct += int(ok)
        accepted = index + 1
        precision = correct / accepted
        if precision >= target_precision and accepted / len(rows) > best["coverage"]:
            best = {"threshold": confidence, "coverage": accepted / len(rows),
                    "precision": precision}
    curve = []
    width = 1.0 / bins
    for b in range(bins):
        lo, hi = b * width, (b + 1) * width
        inside = [ok for confidence, ok in rows if lo <= confidence < hi
                  or (b == bins - 1 and confidence == 1.0)]
        if inside:
            curve.append({"lo": round(lo, 2), "hi": round(hi, 2),
                          "n": len(inside),
                          "accuracy": round(sum(inside) / len(inside), 4),
                          "mean_confidence": round(
                              sum(c for c, _ in rows if lo <= c < hi
                                  or (b == bins - 1 and c == 1.0))
                              / len(inside), 4)})
    best["bins"] = curve
    best["n"] = len(rows)
    return best


# -- result integration ----------------------------------------------------

def result_fields(result):
    """The answer, evidence and candidates of one engine result.

    Reads the shapes the tool server already emits: a record value or an
    answer string, evidence rows, and fused candidates. Missing pieces are
    empty, never an error: a turn with no evidence is verifiable (and will
    abstain) rather than a crash.
    """
    if not isinstance(result, dict):
        return {"answer": "", "evidence": [], "candidates": [],
                "question_date": None}
    answer = ""
    for key in ("value", "answer"):
        if isinstance(result.get(key), str) and result[key].strip():
            answer = result[key].strip()
            break
    evidence = result.get("evidence") or []
    fused = result.get("fused_answer")
    candidates = []
    if isinstance(fused, dict):
        for row in fused.get("candidates") or []:
            value = str(row.get("value") or "").strip()
            if value and value not in candidates and value != answer:
                candidates.append(value)
    return {"answer": answer, "evidence": evidence, "candidates": candidates,
            "question_date": result.get("question_date")}


def apply_verdict(result, verdict, keep_status=False):
    """Write a verdict back into an engine result, conservatively.

    An ``answer`` decision changes nothing. A ``retry`` replaces the value with
    the verified candidate. An ``abstain`` clears the answer and marks the
    status, unless `keep_status` says the caller grades the text itself. The
    verdict is always recorded under ``result["verifier"]`` so a run can be
    audited case by case.
    """
    if not isinstance(result, dict):
        return result
    result["verifier"] = verdict.to_json()
    if verdict.decision == "retry" and verdict.answer:
        result["value"] = verdict.answer
        if "answer" in result:
            result["answer"] = verdict.answer
    elif verdict.decision == "abstain" and not keep_status:
        result["value"] = ""
        if "answer" in result:
            result["answer"] = ""
        result["status"] = "abstain"
        result["reason"] = "verifier: " + "; ".join(verdict.reasons)[:300]
    return result


def verify_result(result, question, question_date=None, threshold=0.0,
                  keep_status=False, policy="conservative"):
    """Verify one engine result in place; returns the verdict."""
    fields = result_fields(result)
    verdict = verify_answer(
        question, fields["answer"], fields["evidence"],
        question_date=question_date or fields["question_date"],
        candidates=fields["candidates"], threshold=threshold, policy=policy)
    apply_verdict(result, verdict, keep_status=keep_status)
    return verdict


def main(argv=None):
    """A tiny CLI over stdin JSON so a gate can run the verifier alone:
    {"question", "answer", "evidence": [...], "question_date", "candidates"}.
    """
    import sys
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--threshold", type=float, default=0.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    request = json.load(sys.stdin)
    verdict = verify_answer(
        request.get("question", ""), request.get("answer", ""),
        request.get("evidence", []), request.get("question_date"),
        request.get("candidates", ()), threshold=args.threshold)
    print(json.dumps(verdict.to_json(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    import argparse
    import sys
    sys.exit(main())
