"""CAG prototype - commit-time admissibility gate with a coverage ledger.

This is the offline instantiation of the CAG candidate described in
``research/findings/2026-12/super-memory/README.md`` section 3.4, written to be
measured on saved LongMemEval rows before anything is wired into the answer
path (the implementation sketch in that document asks for exactly this
confusion matrix first).

The mechanism is kept in three separable pieces:

``QueryContract``
    ``{principal, purpose, intent, consumer_time}`` inferred from the question,
    its type and its date.  No benchmark label is read.

``eligibility``
    ``{principal, scope, sensitivity, valid_from/to, authority, provenance}``
    for one support record, derived from the session the record came from.

``gate``
    hard axes in CAG order (admissibility -> authority -> currency), then the
    relevance ranking; plus a commit check and the coverage ledger.

No function in the decision path reads the gold answer, the gold evidence
markers or the saved correctness fields.  ``ledger_record`` is the only place
that accepts them, and it is called after the decisions are fixed.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# small text helpers
# ---------------------------------------------------------------------------

_STOP = frozenset("""
a an the and or but if then else of to in on at for from by with about into
over after before between during is are was were be been being do does did
done have has had i me my you your it its this that these those there here
what which who whom whose when where why how many much more most some any
can could would should will shall may might must not no yes as than so such
also just only very really please tell remember know think said says say
""".split())


def content_words(text: str) -> list[str]:
    """Lower-cased content words, in first-seen order (deterministic)."""
    out, seen = [], set()
    for w in re.findall(r"[a-z0-9$%:._'-]+", str(text or "").lower()):
        w = w.strip("._'-")
        if len(w) < 2 or w in _STOP or w in seen:
            continue
        seen.add(w)
        out.append(w)
    return out


def parse_date(raw) -> dt.date | None:
    """``2023/04/10`` or ``2023-04-10`` -> date; anything else -> None."""
    m = re.search(r"(\d{4})[/-](\d{2})[/-](\d{2})", str(raw or ""))
    if not m:
        return None
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


_MONEY_RE = re.compile(r"(?:[$€£¥]\s?\d|\d\s?(?:dollars?|usd|eur|euros?|pounds?))")
_DURATION_RE = re.compile(
    r"(\d+\s*(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
    r"min|sec|hrs?)\b|\d{1,2}:\d{2}(?::\d{2})?)")
_DATE_RE = re.compile(
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*|"
    r"(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*(?:day)?)")
_NUMBER_WORDS = frozenset("""
zero one two three four five six seven eight nine ten eleven twelve thirteen
fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty
sixty seventy eighty ninety hundred thousand million half twice once
""".split())

_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\b(?:api[_-]?key|secret|password|passphrase)\s*[:=]\s*\S+", re.I),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),          # SSN shape
    re.compile(r"\b(?:\d[ -]?){13,16}\b"),          # card shape
)


def has_secret(text: str) -> bool:
    return any(p.search(text or "") for p in _SECRET_PATTERNS)


def answer_shape(text: str) -> str:
    """Coarse shape of an answer string: money/date/duration/number/text."""
    s = str(text or "")
    if _MONEY_RE.search(s):
        return "money"
    if _DATE_RE.search(s):
        return "date"
    if _DURATION_RE.search(s):
        return "duration"
    if re.search(r"\d", s) or any(w in _NUMBER_WORDS for w in s.lower().split()):
        return "number"
    return "text"


_VALUE_PATTERNS = {
    "money": _MONEY_RE,
    "duration": _DURATION_RE,
    "date": _DATE_RE,
    "number": re.compile(r"\b\d+(?:\.\d+)?\b"),
}


def values_of(text: str, shape: str) -> set[str]:
    """Shape-specific values stated in a text (used only for supersession)."""
    pat = _VALUE_PATTERNS.get(shape)
    if pat is None:
        pat = re.compile(r"\b\d+(?:\.\d+)?\b|%s|%s" % (
            _DURATION_RE.pattern, _DATE_RE.pattern))
    return {m.group(0).strip().lower() for m in pat.finditer(str(text or ""))}


def expected_shape(question: str) -> str:
    q = str(question or "").lower()
    # "how much" alone is not money: "how much water" is a quantity.
    if re.search(r"(\$|\bcost\b|\bprice\b|\bspend\b|\bsave\b|\bsaving\b|"
                 r"\bpay\b|\bpaid\b|\bbudget\b|\bdollars?\b|\beuros?\b|"
                 r"\bpounds?\b|\bexpensive\b|\bcheap\b)", q):
        return "money"
    if re.search(r"\b(how many days|how long|how many (minutes|hours|weeks|"
                 r"months|years)|duration|how much time)\b", q):
        return "duration"
    if re.search(r"\b(when|what date|which day|what day|how many days ago|"
                 r"what time)\b", q):
        return "date"
    if re.search(r"\b(how many|how often|how much|number of)\b", q):
        return "number"
    return "text"


# ---------------------------------------------------------------------------
# query contract
# ---------------------------------------------------------------------------

INTENT_BY_TYPE = {
    "knowledge-update": "current",
    "temporal-reasoning": "interval",
    "multi-session": "aggregate",
    "single-session-user": "single-fact",
    "single-session-assistant": "single-fact",
    "single-session-preference": "preference",
}
EXPECTED_ROLE = {
    "single-session-user": "user",
    "single-session-preference": "user",
    "single-session-assistant": "assistant",
}


@dataclass(frozen=True)
class QueryContract:
    principal: str
    purpose: str
    intent: str
    consumer_time: dt.date | None
    question: str
    qtype: str
    asked_key: tuple[str, ...]
    expects_role: str | None
    expected_shape: str

    def as_dict(self) -> dict:
        return {
            "principal": self.principal, "purpose": self.purpose,
            "intent": self.intent,
            "consumer_time": self.consumer_time.isoformat()
            if self.consumer_time else None,
            "asked_key": list(self.asked_key),
            "expects_role": self.expects_role,
            "expected_shape": self.expected_shape,
        }


def infer_contract(question: str, qtype: str, question_date) -> QueryContract:
    qdate = parse_date(question_date)
    return QueryContract(
        principal="user",
        purpose="recall",
        intent=INTENT_BY_TYPE.get(qtype, "single-fact"),
        consumer_time=qdate,
        question=str(question or ""),
        qtype=str(qtype or ""),
        asked_key=tuple(content_words(question)),
        expects_role=EXPECTED_ROLE.get(qtype),
        expected_shape=expected_shape(question),
    )


# ---------------------------------------------------------------------------
# record eligibility
# ---------------------------------------------------------------------------

@dataclass
class SessionView:
    """One support record as the gate sees it: provenance and turn text."""
    session_id: str
    date: dt.date | None
    score: float = 0.0
    rank: int = 0
    user_text: str = ""
    assistant_text: str = ""
    text: str = ""

    def role_hits(self, keys: Sequence[str]) -> tuple[int, int]:
        k = set(keys)
        u = len(k & set(content_words(self.user_text)))
        a = len(k & set(content_words(self.assistant_text)))
        return u, a


@dataclass
class Eligibility:
    principal: bool = True
    scope: bool = True
    sensitivity: bool = True
    valid_time: bool = True
    authority: bool = True
    provenance: bool = True
    currency: bool = True
    reasons: list[str] = field(default_factory=list)

    def admissible(self) -> bool:
        """The admissibility axes only (the hard pre-filter before ranking)."""
        return (self.principal and self.scope and self.sensitivity
                and self.valid_time and self.provenance)

    def passes_all(self) -> bool:
        return self.admissible() and self.authority and self.currency

    def axes(self) -> dict[str, bool]:
        return {"principal": self.principal, "scope": self.scope,
                "sensitivity": self.sensitivity, "valid_time": self.valid_time,
                "authority": self.authority, "provenance": self.provenance,
                "currency": self.currency}


def _superseded(view: SessionView, pool: Sequence[SessionView],
                keys: Sequence[str], shape: str = "text") -> bool:
    """True when a later session states a different value for the asked key.

    The asked key identifies "the same entity/aspect" and the value shape
    identifies "the same slot"; neither is a relevance score.  A later session
    that merely mentions the topic does not supersede an older record, so
    context-only sessions survive.  Only used for ``current`` intent.
    """
    k = set(keys)
    if not k or view.date is None:
        return False
    mine = len(k & set(content_words(view.text)))
    if mine == 0:
        return False
    my_values = values_of(view.text, shape)
    for other in pool:
        if other is view or other.date is None or other.date <= view.date:
            continue
        if len(k & set(content_words(other.text))) < mine:
            continue
        other_values = values_of(other.text, shape)
        if not other_values:
            continue
        if not my_values or other_values != my_values:
            return True
    return False


def evaluate(view: SessionView, contract: QueryContract,
             pool: Sequence[SessionView]) -> Eligibility:
    e = Eligibility()
    if not view.session_id:
        e.provenance = False
        e.reasons.append("provenance:no-session-id")
    if view.date is None:
        e.provenance = False
        e.reasons.append("provenance:undated")
    if has_secret(view.text):
        e.sensitivity = False
        e.reasons.append("sensitivity:secret-shape")
    if (contract.consumer_time and view.date
            and view.date > contract.consumer_time):
        e.valid_time = False
        e.reasons.append("valid_time:after-consumer-time")
    if contract.expects_role:
        u, a = view.role_hits(contract.asked_key)
        # Presence, not count: a verbose assistant turn must not outvote the
        # one user turn that actually states the fact.
        if contract.expects_role == "user" and u == 0 and a > 0:
            e.authority = False
            e.reasons.append("authority:no-user-support")
        elif contract.expects_role == "assistant" and a == 0 and u > 0:
            e.authority = False
            e.reasons.append("authority:no-assistant-support")
    if contract.intent == "current" and _superseded(
            view, pool, contract.asked_key, contract.expected_shape):
        e.currency = False
        e.reasons.append("currency:superseded")
    return e


# ---------------------------------------------------------------------------
# gate + ledger
# ---------------------------------------------------------------------------

@dataclass
class GatedSupport:
    view: SessionView
    eligibility: Eligibility

    @property
    def admitted(self) -> bool:
        return self.eligibility.passes_all()


@dataclass
class GateOutcome:
    supports: list[GatedSupport]
    contract: QueryContract
    order: str
    budget: int | None = None

    def admitted(self) -> list[GatedSupport]:
        return [s for s in self.supports if s.admitted]

    def ranked_admitted(self) -> list[GatedSupport]:
        return sorted(self.admitted(), key=lambda s: (-s.view.score,
                                                      s.view.rank))

    def ranked_all(self) -> list[GatedSupport]:
        return sorted(self.supports, key=lambda s: (-s.view.score, s.view.rank))

    def chosen(self) -> GatedSupport | None:
        """The support the policy commits to.

        ``prefilter`` gates first and ranks the survivors; ``postrank`` ranks
        first and pops to the first admissible.  With no budget they agree by
        construction; a budget is what separates them.
        """
        if self.order == "prefilter":
            pool = self.ranked_admitted()
            return pool[0] if pool else None
        pool = self.ranked_all()
        if self.budget is not None:
            pool = pool[: self.budget]
        for s in pool:
            if s.admitted:
                return s
        return None

    def ledger(self) -> dict:
        adm = self.ranked_admitted()
        return {
            "contract": self.contract.as_dict(),
            "order": self.order,
            "budget": self.budget,
            "n_supports": len(self.supports),
            "n_admitted": len(adm),
            "chosen": adm[0].view.session_id if adm else None,
            "excluded": [
                {"session": s.view.session_id, "axes": s.eligibility.axes(),
                 "reasons": s.eligibility.reasons}
                for s in self.supports if not s.admitted],
            "support_set": [s.view.session_id for s in adm],
        }


def gate(views: Iterable[SessionView], contract: QueryContract,
         order: str = "prefilter", budget: int | None = None) -> GateOutcome:
    pool = list(views)
    supports = [GatedSupport(v, evaluate(v, contract, pool)) for v in pool]
    return GateOutcome(supports=supports, contract=contract, order=order,
                       budget=budget)


def commit_currency(answer: str, supports: Sequence[SessionView],
                    contract: QueryContract) -> tuple[bool, list[str]]:
    """Is the committed answer value superseded by a newer session?

    Targeted version of the currency axis: it fires only when the answer's own
    value appears in an older session and a newer session for the same asked
    key states a different value.  A newer session that only adds context does
    not reject the answer.
    """
    if contract.intent != "current":
        return True, []
    vals = values_of(answer, contract.expected_shape)
    if not vals:
        return True, []
    lower = str(answer or "").lower()
    holders = [s for s in supports
               if s.date is not None and any(v in s.text.lower() for v in vals)]
    if not holders:
        return True, []
    last = max(holders, key=lambda s: s.date)
    keys = set(contract.asked_key)
    for other in supports:
        if other.date is None or other.date <= last.date:
            continue
        if not (keys & set(content_words(other.text))):
            continue
        other_vals = values_of(other.text, contract.expected_shape)
        if other_vals and not (other_vals & vals):
            return False, ["currency:answer-superseded"]
    return True, []


def commit_check(answer: str, chosen: GatedSupport | None,
                 contract: QueryContract,
                 supports: Sequence[SessionView] = ()) -> tuple[bool, list[str]]:
    """Re-evaluate the chosen support and the answer shape at answer time."""
    reasons = []
    ok = True
    if chosen is None or not chosen.admitted:
        ok = False
        reasons.append("support:inadmissible")
    cur_ok, cur_reasons = commit_currency(answer, supports, contract)
    if not cur_ok:
        ok = False
        reasons.extend(cur_reasons)
    shape = answer_shape(answer)
    exp = contract.expected_shape
    if str(answer or "").strip() and exp != "text":
        if exp == "money" and shape not in ("money", "number", "duration"):
            ok = False
            reasons.append("intent:expected-money")
        elif exp == "number" and shape not in ("number", "money", "duration"):
            ok = False
            reasons.append("intent:expected-number")
        elif exp == "date" and shape == "money":
            ok = False
            reasons.append("intent:expected-date")
    return ok, reasons


def ledger_record(outcome: GateOutcome, gold_sessions: set[str],
                  saved_correct: bool | None = None) -> dict:
    """Fill the ledger's *estimated gold among excluded* from labels.

    This is the only function that reads gold; it runs after every decision
    has been recorded.
    """
    rec = outcome.ledger()
    excluded = [e["session"] for e in rec["excluded"]]
    rec["gold_excluded"] = sorted(set(excluded) & gold_sessions)
    rec["gold_admitted"] = sorted(
        s.view.session_id for s in outcome.admitted()
        if s.view.session_id in gold_sessions)
    rec["saved_correct"] = saved_correct
    return rec
