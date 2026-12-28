"""Verified step controller: a typed step ledger, a verifier bus and a bounded planner.

The reasoning-blueprint organ is not a bigger decoder.  It is a controller around one: every step is recorded
in a typed ledger, every step's result is checked by a bus of deterministic
checks that can refute it and cannot be argued out of the refutation, and a
small policy decides whether to accept the step, repair it with a different
call, or stop.  A bounded planner spends at most three executed steps, counts
retries by semantic state instead of by phrasing, and orders retries by
counterfactual influence rather than by recency.

This module owns the data and the policy, not the tools:

``StepState``
    The ledger.  A slot is ``(value, source)`` and a source is mandatory -
    ``user_span``, ``record:<id>``, ``obs:<step>`` or ``fact:<id>``.  A value
    with no provenance is never admitted, which is the invariant that keeps a
    decoder from filling a slot with something it imagined.  An observation
    that is empty, malformed or an error never satisfies the step that made it.
``VerifierBus``
    An ordered list of checks.  Each returns ``pass``/``fail``/``unknown`` with
    the rule and the provenance of the constraint (schema, evidence,
    arithmetic, question, ledger).  A verdict is ``accept`` only when nothing
    failed and nothing is unknown; otherwise it is ``repair`` when a
    deterministic correction exists, ``ask`` when a required value is missing,
    and ``reject`` when a rule failed without a correction.
``Controller``
    The accept/repair/stop head.  It is a rule policy over the verdict plus a
    confidence: a definite refutation outranks a pass, a repair is only taken
    once per semantic state, and the third failed attempt stops with the
    completed prefix named instead of trying forever.
``BoundedPlanner``
    Best-first over candidates with a hard step cap.  Node identity is the
    semantic state ``(goal, resolved slots, pending slots)``, so two paraphrases
    of the same retry share one count; priority is
    ``influence x resolved-slot gain / cost``; a call key is never repeated.
``select_final``
    Final selection and allocation: score candidates by verified coverage and
    confidence, prefer the cheaper one on a tie, and hand the remaining budget
    to the family with the highest dispersion instead of duplicating votes.

Everything is opt-in.  ``REBAR_STEP_CONTROLLER=1`` enables it, ``..._MODE``
selects ``on`` / ``readonly`` (verify and trace, never change a result) /
``off``, ``..._ANSWER`` and ``..._ARGS`` scope the two integrations, and
``..._TRACE`` writes one JSONL record per decision.  With the switch off the
integrations return their input unchanged.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import re
from dataclasses import dataclass, field

# decisions
ACCEPT, REPAIR, STOP, ASK, REJECT = "accept", "repair", "stop", "ask", "reject"
# check outcomes
PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

ON, READONLY, OFF = "on", "readonly", "off"

_SOURCES = ("user_span", "record:", "obs:", "fact:", "tool:", "plan:")


# ------------------------------------------------------------------ switches

def _flag(name, default="0"):
    return os.environ.get(name, default).strip().lower()


def _truthy(v):
    return v in ("1", "true", "on", "yes")


def enabled(scope=None):
    """Whether the controller is on for one scope (``answer`` or ``args``).

    The master switch is ``REBAR_STEP_CONTROLLER``; ``REBAR_VERIFIER`` is
    honoured as an alias so an existing verifier-only deployment keeps
    working.  A scope switch (``REBAR_STEP_CONTROLLER_ANSWER`` /
    ``..._ARGS``) can turn one integration off for a paired ablation.
    """
    master = _truthy(_flag("REBAR_STEP_CONTROLLER")) or _truthy(
        _flag("REBAR_VERIFIER"))
    if not master:
        return False
    if scope:
        key = "REBAR_STEP_CONTROLLER_%s" % scope.upper()
        if key in os.environ and not _truthy(_flag(key)):
            return False
    return True


def mode():
    """``on`` (act), ``readonly`` (verify and trace only) or ``off``."""
    m = _flag("REBAR_STEP_CONTROLLER_MODE", "on")
    if m in (READONLY, "read-only", "read_only", "dry", "dry-run"):
        return READONLY
    if m in (OFF, "0", "false", "no"):
        return OFF
    return ON


def acting():
    """True only when a decision may change the caller's result."""
    return enabled() and mode() == ON


def repair_enabled():
    return _truthy(_flag("REBAR_STEP_CONTROLLER_REPAIR", "1"))


def abstain_enabled():
    return _truthy(_flag("REBAR_STEP_CONTROLLER_ABSTAIN", "0"))


def trace(record, path=None):
    """Append one JSONL decision record when a trace path is configured."""
    path = path or os.environ.get("REBAR_STEP_CONTROLLER_TRACE")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception:
        _fell_back()
        pass


# ------------------------------------------------------------------ ledger

def _canon(v):
    """A stable text form of a value, for call keys and semantic keys."""
    if isinstance(v, dict):
        return "{%s}" % ",".join("%s=%s" % (k, _canon(v[k]))
                                for k in sorted(v))
    if isinstance(v, (list, tuple)):
        return "[%s]" % ",".join(_canon(x) for x in v)
    return str(v)


def _norm(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


@dataclass(frozen=True)
class SlotValue:
    """One resolved slot: the value and where it came from (never optional)."""
    value: str
    source: str

    def __post_init__(self):
        if not str(self.value).strip():
            raise ValueError("an empty value cannot resolve a slot")
        if not str(self.source).strip():
            raise ValueError("a slot value needs a source")
        if not str(self.source).startswith(_SOURCES):
            raise ValueError("unknown slot source: %r" % (self.source,))

    def to_dict(self):
        return {"value": self.value, "source": self.source}


@dataclass
class Observation:
    """What a step returned, typed: ok / empty / malformed / error / inconsistent."""
    step: int
    kind: str = "ok"
    text: str = ""
    fields: dict = field(default_factory=dict)

    EMPTY = "empty"
    KINDS = ("ok", "empty", "malformed", "error", "inconsistent")

    def usable(self):
        """An observation counts only when it is ok and carries content."""
        if self.kind != "ok":
            return False
        return bool(str(self.text).strip() or self.fields)

    def to_dict(self):
        return {"step": self.step, "kind": self.kind, "text": self.text,
                "fields": self.fields}


@dataclass(frozen=True)
class Step:
    """One typed step: an operation, its arguments and its dependencies."""
    sid: int
    op: str
    args: tuple = ()
    depends_on: tuple = ()

    def arg_map(self):
        return dict(self.args)

    def call_key(self):
        return (self.op, _canon(dict(self.args)))

    def to_dict(self):
        return {"sid": self.sid, "op": self.op,
                "args": list(self.args), "depends_on": list(self.depends_on)}


class StepState:
    """The typed ledger of one plan execution.

    Invariants, all enforced here rather than by convention:

    * a slot resolves only with a non-empty value and a provenance source;
    * an unusable observation (empty, malformed, error, inconsistent) never
      resolves a slot and never completes a step;
    * a call key that already failed cannot be retried under a new phrasing -
      the attempt count is keyed by the canonical call, not by the step label;
    * the semantic key ignores step order and phrasing, so paraphrases of one
      retry share one count.
    """

    def __init__(self, goal="", plan=None, step=0, resolved=None, pending=None,
                 last_obs=None, attempts=None, history=None):
        self.goal = str(goal or "")
        self.plan = list(plan or [])
        self.step = int(step)
        self.resolved = dict(resolved or {})
        self.pending = list(pending or [])
        self.last_obs = last_obs
        self.attempts = dict(attempts or {})
        self.history = list(history or [])

    # -- slots ---------------------------------------------------------
    def resolve(self, slot, value, source):
        """Resolve one slot; refuses empty values and missing provenance."""
        sv = SlotValue(str(value), str(source))
        self.resolved[str(slot)] = sv
        if slot in self.pending:
            self.pending.remove(slot)
        return sv

    def slot(self, name):
        return self.resolved.get(name)

    def unresolved(self):
        return [s for s in self.pending if s not in self.resolved]

    def coverage(self):
        """Resolved fraction over the slots the plan declared."""
        total = len(self.resolved) + len(self.unresolved())
        return (len(self.resolved) / total) if total else 1.0

    # -- observations --------------------------------------------------
    def observe(self, step, kind, text="", fields=None):
        """Record one observation, downgrading an ok-but-empty result."""
        fields = dict(fields or {})
        if kind == "ok" and not str(text).strip() and not fields:
            kind = Observation.EMPTY
        obs = Observation(step=step, kind=kind, text=str(text), fields=fields)
        self.last_obs = obs
        self.history.append({"step": step, "kind": kind,
                             "text": str(text)[:500]})
        return obs

    def observation_ok(self):
        return bool(self.last_obs and self.last_obs.usable())

    # -- attempts ------------------------------------------------------
    def attempt(self, step):
        key = _canon(step.call_key())
        self.attempts[key] = self.attempts.get(key, 0) + 1
        return self.attempts[key]

    def tries(self, step):
        return self.attempts.get(_canon(step.call_key()), 0)

    def seen(self, step):
        return _canon(step.call_key()) in self.attempts

    # -- identity ------------------------------------------------------
    def semantic_key(self):
        """State identity for dedupe: goal and slot sets, not step order."""
        return (
            _norm(self.goal),
            tuple(sorted((k, v.value) for k, v in self.resolved.items())),
            tuple(sorted(self.unresolved())),
        )

    def key_with(self, resolves=(), pending=None):
        """The semantic key this state would have after a candidate step."""
        resolved = dict(self.resolved)
        pend = list(self.unresolved() if pending is None else pending)
        for name in resolves:
            resolved[name] = SlotValue("<candidate>", "plan:0")
            if name in pend:
                pend.remove(name)
        return (_norm(self.goal),
                tuple(sorted((k, v.value) for k, v in resolved.items())),
                tuple(sorted(pend)))

    # -- rendering and serialization -----------------------------------
    def render(self, limit=8):
        """A compact prompt block: goal, resolved with provenance, pending."""
        lines = ["goal: %s" % self.goal[:200]]
        for k in list(self.resolved)[:limit]:
            v = self.resolved[k]
            lines.append("  %s = %s  [%s]" % (k, v.value[:80], v.source))
        left = self.unresolved()
        if left:
            lines.append("  pending: %s" % ", ".join(left[:limit]))
        if self.last_obs is not None:
            lines.append("  last observation: %s %s" % (
                self.last_obs.kind, self.last_obs.text[:120]))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "goal": self.goal,
            "plan": [s.to_dict() if isinstance(s, Step) else s
                     for s in self.plan],
            "step": self.step,
            "resolved": {k: v.to_dict() for k, v in self.resolved.items()},
            "pending": list(self.pending),
            "last_obs": self.last_obs.to_dict() if self.last_obs else None,
            "attempts": dict(self.attempts),
            "history": list(self.history[-20:]),
        }

    @classmethod
    def from_dict(cls, d):
        resolved = {k: SlotValue(**v)
                    for k, v in (d.get("resolved") or {}).items()}
        obs = d.get("last_obs")
        return cls(goal=d.get("goal", ""),
                   plan=d.get("plan") or [], step=d.get("step", 0),
                   resolved=resolved, pending=d.get("pending") or [],
                   last_obs=Observation(**obs) if obs else None,
                   attempts=d.get("attempts") or {},
                   history=d.get("history") or [])


# --------------------------------------------------------------- verifier bus

@dataclass(frozen=True)
class Check:
    """One rule's outcome, carrying the provenance of the constraint.

    ``repair`` is the deterministic correction a failing rule can force; it
    is the only way a value ever changes, and the verdict carries it up.
    """
    rule: str
    target: str
    status: str
    detail: str = ""
    provenance: str = ""
    repair: object = None

    def to_dict(self):
        return {"rule": self.rule, "target": self.target,
                "status": self.status, "detail": self.detail,
                "provenance": self.provenance}


@dataclass
class BusVerdict:
    """The bus's decision on one step or answer."""
    decision: str
    checks: list = field(default_factory=list)
    repair: object = None
    reason: str = ""
    confidence: float = 0.0

    def counts(self):
        out = {PASS: 0, FAIL: 0, UNKNOWN: 0}
        for c in self.checks:
            out[c.status] = out.get(c.status, 0) + 1
        return out

    def failures(self):
        return [c for c in self.checks if c.status == FAIL]

    def to_dict(self):
        return {"decision": self.decision, "reason": self.reason,
                "repair": self.repair, "confidence": self.confidence,
                "counts": self.counts(),
                "checks": [c.to_dict() for c in self.checks]}


def _confidence(checks):
    """Deterministic evidence weighs more than a heuristic one.

    exact checks (schema, arithmetic, evidence, ledger) carry full weight;
    question-derived and answer-derived heuristics carry half.  Confidence is
    the weighted pass fraction, and a failure caps it at 0.25 so a refuted
    step is never selected over a passing one.
    """
    if not checks:
        return 0.0
    weight = {"schema": 1.0, "arithmetic": 1.0, "evidence": 1.0,
              "ledger": 1.0, "tool": 1.0, "question": 0.5, "answer": 0.5}
    num = den = 0.0
    for c in checks:
        w = weight.get(c.provenance, 0.5)
        den += w
        if c.status == PASS:
            num += w
        elif c.status == UNKNOWN:
            num += 0.25 * w
    conf = num / den if den else 0.0
    if any(c.status == FAIL for c in checks):
        conf = min(conf, 0.25)
    return round(conf, 4)


class VerifierBus:
    """Ordered deterministic checks over a step, an answer or a tool call.

    The bus is refutation-only: a check may fail a step or propose a
    deterministic correction, but no check may invent a value that was not
    already forced by the evidence.  Checks are registered by name so an
    ablation can drop one and measure it.
    """

    def __init__(self, checks=None):
        self.checks = dict(checks or {})

    def register(self, name, fn):
        self.checks[name] = fn
        return self

    def without(self, *names):
        """A copy with named checks removed (the ablation arm)."""
        return VerifierBus({k: v for k, v in self.checks.items()
                            if k not in names})

    def verify(self, target, **kw):
        checks = []
        for name in self.checks:
            try:
                out = self.checks[name](target, **kw) or []
            except Exception as exc:  # a check must never break the pipeline
                _fell_back()
                out = [Check(name, "-", UNKNOWN, "check error: %s" % exc,
                             "ledger")]
            checks.extend(out)
        return _verdict(checks)

    # -- the standard checks ------------------------------------------
    def verify_step(self, state, step, obs):
        """Checks over one executed step: observation contract and ledger."""
        checks = []
        if obs is None:
            checks.append(Check("observation", step.op, FAIL,
                                "no observation", "ledger"))
        elif not obs.usable():
            checks.append(Check("observation", step.op, FAIL,
                                "unusable observation: %s" % obs.kind,
                                "ledger"))
        else:
            checks.append(Check("observation", step.op, PASS, "", "ledger"))
        if state.tries(step) > 2:
            checks.append(Check("retry-cap", step.op, FAIL,
                                "call key repeated %d times"
                                % state.tries(step), "ledger"))
        if state.step >= BoundedPlanner.MAX_STEPS:
            checks.append(Check("step-cap", step.op, FAIL,
                                "step cap reached", "ledger"))
        return _verdict(checks)


def _verdict(checks):
    """Fold checks into one verdict: fail > unknown > pass."""
    fails = [c for c in checks if c.status == FAIL]
    unknown = [c for c in checks if c.status == UNKNOWN]
    repair = next((c.repair for c in checks if c.repair is not None), None)
    if fails:
        decision = REPAIR if repair is not None else REJECT
        reason = fails[0].detail or fails[0].rule
    elif unknown:
        decision, reason = ASK, unknown[0].detail or "undecidable"
    else:
        decision, reason = ACCEPT, ""
    return BusVerdict(decision, checks, repair=repair, reason=reason,
                      confidence=_confidence(checks))


# ------------------------------------------------------------------ controller

@dataclass
class Decision:
    """The controller's choice: accept, repair, stop or ask."""
    action: str
    reason: str = ""
    repair: object = None
    confidence: float = 0.0

    def to_dict(self):
        return {"action": self.action, "reason": self.reason,
                "repair": self.repair, "confidence": self.confidence}


class Controller:
    """The accept/repair/stop head as a rule policy over a bus verdict.

    Order of precedence, from the evidence:

    1. a definite refutation with a deterministic correction -> repair, once
       per semantic state (a second identical repair is a loop, not a retry);
    2. a definite refutation without one -> stop (abstain or keep the prefix),
       because the verifier cannot be argued out of a failure;
    3. an undecidable verdict -> ask when a required value is missing,
       otherwise accept the step but lower its confidence;
    4. a pass with pending slots -> accept and continue; with none -> stop.
    """

    MAX_REPAIRS = 2

    def __init__(self, max_steps=3, abstain=None, trace_path=None):
        self.max_steps = max_steps
        self.abstain = abstain
        self.trace_path = trace_path
        self.repairs = {}

    def decide(self, state, verdict, done=None):
        done = (not state.unresolved()) if done is None else bool(done)
        action, reason, repair = None, verdict.reason, None
        if verdict.decision in (REJECT, REPAIR) and verdict.repair is not None:
            key = _canon(verdict.repair)
            n = self.repairs.get(key, 0)
            if n < self.MAX_REPAIRS:
                self.repairs[key] = n + 1
                action, repair = REPAIR, verdict.repair
            else:
                action, reason = STOP, "repair repeated: %s" % reason
        elif verdict.decision in (REJECT, REPAIR):
            action = STOP
        elif verdict.decision == ASK:
            action = ASK if state.unresolved() else ACCEPT
        else:
            action = STOP if done else ACCEPT
        if state.step >= self.max_steps and action in (ACCEPT,):
            action = STOP
            reason = reason or "step cap"
        dec = Decision(action, reason, repair, verdict.confidence)
        self._record(state, verdict, dec)
        return dec

    def _record(self, state, verdict, dec):
        if not self.trace_path:
            return
        trace({"goal": state.goal, "step": state.step,
               "semantic_key": list(state.semantic_key())[:2],
               "verdict": verdict.to_dict(), "decision": dec.to_dict(),
               "ledger": state.to_dict()}, self.trace_path)


# ------------------------------------------------------------------ planner

@dataclass
class Candidate:
    """One admissible next step, with what it would resolve and its cost.

    ``influence`` is the counterfactual influence of the step: how much the
    outcome changes if this step is replaced by an admissible alternative.
    It is measured by :meth:`BoundedPlanner.influence`, not guessed from
    position, so a recent-but-inert step does not outrank an old pivotal one.
    """
    op: str
    args: dict = field(default_factory=dict)
    resolves: tuple = ()
    cost: float = 1.0
    influence: float = 0.0
    repair: object = None

    def step(self, sid=0, depends_on=()):
        return Step(sid, self.op, tuple(sorted(self.args.items())),
                    tuple(depends_on))

    def call_key(self):
        return (self.op, _canon(self.args))

    def priority(self):
        gain = len(self.resolves) or 0.25
        return (self.influence * gain) / max(self.cost, 1e-6)


class BoundedPlanner:
    """Best-first over candidates with a hard 3-step cap and semantic dedupe."""

    MAX_STEPS = 3
    MAX_PER_STATE = 2
    MAX_PROBES = 2

    def __init__(self, max_steps=3, max_per_state=2, max_probes=2):
        self.max_steps = max_steps
        self.max_per_state = max_per_state
        self.max_probes = max_probes

    def influence(self, state, cand, alternatives, probe):
        """Counterfactual influence of ``cand``: fraction of alternatives
        whose probed outcome differs from this candidate's.

        ``probe(candidate)`` returns a hashable outcome (an answer text, a
        resolved-slot tuple).  Probing is capped, and with no alternatives the
        influence is 0 - a step nobody can replace is not pivotal by default.
        """
        if not alternatives or self.max_probes <= 0:
            return 0.0
        try:
            base = probe(cand)
        except Exception:
            _fell_back()
            return 0.0
        diff = n = 0
        for alt in alternatives[:self.max_probes]:
            if alt.call_key() == cand.call_key():
                continue
            try:
                out = probe(alt)
            except Exception:
                _fell_back()
                continue
            n += 1
            diff += 1 if out != base else 0
        return (diff / n) if n else 0.0

    def prioritize(self, state, candidates):
        """Order candidates, dropping repeats and over-expanded states."""
        per_state = {}
        out = []
        for c in sorted(candidates, key=lambda c: (-c.priority(), c.op,
                                                  _canon(c.args))):
            if state.seen(c.step()):
                continue                      # no call key is repeated
            key = state.key_with(c.resolves)
            if per_state.get(key, 0) >= self.max_per_state:
                continue                      # the state is already covered
            per_state[key] = per_state.get(key, 0) + 1
            out.append(c)
        return out

    def run(self, state, candidates, execute, bus, controller, done=None,
            search=False, success=None):
        """Execute at most ``max_steps`` prioritized steps and return the log.

        ``execute(cand, state)`` returns ``(kind, text, fields, resolved)``;
        each executed step is observed, verified and decided.  In the default
        (commit) mode a stop decision ends the run.  In ``search`` mode a
        refuted branch is abandoned and the next candidate is tried, because
        the point of the loop is to recover from a bad observation - but the
        step cap and the no-repeated-call-key rule still bound it.
        """
        log = []
        while state.step < self.max_steps:
            prio = self.prioritize(state, candidates)
            if not prio:
                break
            cand = prio[0]
            step = cand.step(sid=state.step)
            state.attempt(step)
            kind, text, fields, resolved = execute(cand, state)
            obs = state.observe(state.step, kind, text, fields)
            for slot in resolved or ():
                if slot in state.pending:
                    state.resolve(slot, text or _canon(fields), "obs:%d"
                                  % state.step)
            verdict = bus.verify_step(state, step, obs)
            dec = controller.decide(state, verdict, done=done)
            log.append({"step": state.step, "cand": cand.op,
                        "verdict": verdict.to_dict(),
                        "decision": dec.to_dict()})
            state.step += 1
            candidates = [c for c in candidates
                          if c.call_key() != cand.call_key()]
            if success is not None and success(obs):
                break
            if dec.action in (STOP, ASK):
                if not (search and candidates):
                    break
                continue
            if dec.action == REPAIR and dec.repair is not None:
                # the repair becomes the only next candidate: a different
                # call, never the same key again
                candidates = [Candidate(op="repair", args={"to": dec.repair},
                                        resolves=cand.resolves, cost=1.0,
                                        influence=1.0, repair=dec.repair)]
        return log


# ------------------------------------------------------- selection/allocation

@dataclass
class Scored:
    """One final candidate with the evidence for its score."""
    value: object
    label: str = ""
    checks: list = field(default_factory=list)
    coverage: float = 0.0
    cost: float = 1.0
    dispersion: float = 0.0

    def score(self):
        """Verified coverage first, confidence second, cost last."""
        return (self.coverage, _confidence(self.checks), -self.cost)


def select_final(candidates):
    """Pick one final candidate; ties go to the cheaper, then the label.

    This is the outcome side of the split: the process checks localize and
    repair, but the final answer is chosen by the strongest verified
    candidate, not by a vote among paraphrases.
    """
    if not candidates:
        return None
    return sorted(candidates,
                  key=lambda c: (-c.score()[0], -c.score()[1],
                                 c.cost, c.label))[0]


def allocate(candidates, budget):
    """Split a retry budget by dispersion, not evenly.

    Siblings of one state are near-duplicates, so the family with the
    highest dispersion (the most different outcomes so far) gets the next
    unit; a family that has not been tried gets a first unit before any
    family gets a second.  Returns ``[(candidate, units)]``.
    """
    out = []
    left = max(0, int(budget))
    ordered = sorted(candidates, key=lambda c: (-c.dispersion, c.cost,
                                               c.label))
    if left and ordered:
        for c in ordered:
            if left <= 0:
                break
            out.append((c, 1))
            left -= 1
    while left > 0 and ordered:
        out[0] = (out[0][0], out[0][1] + 1)
        left -= 1
    return out


# ------------------------------------------------------------ LME adapter

def answer_evidence(ctx, limit=20):
    """The retrieved text an answer was read from: spans first, package after."""
    ctx = ctx or {}
    out = []
    doc = ctx.get("doc")
    if isinstance(doc, (bytes, bytearray)):
        doc = doc.decode("latin-1", "ignore")
    if doc is not None:
        for sp in ctx.get("spans") or []:
            try:
                s0, s1 = int(sp[0]), int(sp[1])
            except (TypeError, ValueError, IndexError):
                if isinstance(sp, str) and sp.strip():
                    out.append(sp)
                continue
            text = str(doc)[s0:s1]
            if text.strip():
                out.append(text)
    pkg = ctx.get("_context_package") or {}
    for e in pkg.get("evidence") or []:
        if isinstance(e, dict) and e.get("excerpt"):
            out.append(str(e["excerpt"]))
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
        if len(uniq) >= limit:
            break
    return uniq


def _bus_for_answer():
    """The answer bus: the symbolic verifier's grounding/arithmetic/count/date
    checks plus the ledger's own provenance check."""
    bus = VerifierBus()

    def symbolics(target, **kw):
        try:
            from . import verifier as V
        except ImportError:
            import verifier as V
        v = V.verify_answer(kw.get("question", ""), target,
                            kw.get("evidence") or [],
                            question_date=kw.get("question_date"))
        out = []
        for c in v.checks:
            status = {V.PASS: PASS, V.FAIL: FAIL}.get(c.status, UNKNOWN)
            out.append(Check(c.rule, c.target, status, c.detail,
                             c.provenance))
        if v.repair is not None:
            out.append(Check("repair", "answer", FAIL,
                             "deterministic candidate %s" % v.repair,
                             "arithmetic", repair=v.repair))
        return out

    def provenance(target, **kw):
        src = kw.get("source")
        if not src:
            return [Check("provenance", "answer", FAIL,
                          "answer has no source", "ledger")]
        return [Check("provenance", "answer", PASS, str(src), "ledger")]

    bus.register("symbolic", symbolics)
    bus.register("provenance", provenance)
    return bus


def _answer_with_verdict(question, answer, evidence, source, question_date,
                         bus):
    # The bus is refutation-only: the only repair it can return is the one
    # deterministic candidate the symbolic checks forced.
    return bus.verify(answer, question=question, evidence=evidence,
                      source=source, question_date=question_date)


def control_answer(question, ctx, result, *, bus=None, state=None,
                   controller=None, trace_path=None, retry=None):
    """Verify one consumer answer through the ledger, the bus and the planner.

    ``result`` is the consumer's ``(kind, value, spans)`` triple.  With the
    controller off the result is returned unchanged.  With it on:

    1. an answer is step 0 in the ledger and the bus checks grounding /
       arithmetic / count / date / provenance;
    2. a deterministic repair replaces the answer when one is forced;
    3. when the answer is refuted - or the result is already a refusal - and
       a ``retry`` reading is available, the bounded planner spends at most
       one more step on it, deduped against the original by answer identity,
       and only a bus-accepted retry is selected;
    4. a final refutation becomes an abstention only when
       ``REBAR_STEP_CONTROLLER_ABSTAIN=1``.

    ``retry()`` returns another ``(kind, value, spans)`` triple or None; it is
    the caller's alternate reading, never a generator owned by this module.
    """
    if not enabled("answer") or not isinstance(result, tuple) or len(result) < 2:
        return result
    is_answer = result[0] in ("answer", "conflict")
    if not is_answer and retry is None:
        return result
    value = str(result[1]) if is_answer else ""
    evidence = answer_evidence(ctx)
    qdate = (ctx or {}).get("base_date") or os.environ.get("REBAR_BASE_DATE")
    bus = bus or _bus_for_answer()
    controller = controller or Controller(trace_path=trace_path)
    state = state or StepState(goal=question,
                               pending=[] if is_answer else ["answer"])
    planner = BoundedPlanner()
    results = {value: result} if is_answer else {}
    verdicts = {}

    def verify(val, source):
        v = _answer_with_verdict(question, val, evidence, source, qdate, bus)
        verdicts[val] = v
        return v

    def execute(cand, ledger):
        if cand.op == "retry":
            if retry is None:
                return ("empty", "", {}, ())
            rr = retry()
            if (not isinstance(rr, tuple) or len(rr) < 2
                    or rr[0] not in ("answer", "conflict")):
                return ("empty", "", {}, ())
            val, source = str(rr[1]), "retry"
            if val in results:
                return ("empty", "same answer", {}, ())
            results[val] = rr
        else:
            val, source = cand.args["value"], "consumer"
        v = verify(val, source)
        ok = v.decision == ACCEPT
        meta = {"value": val, "decision": v.decision, "reason": v.reason}
        return ("ok" if ok else "inconsistent", val, meta,
                ("answer",) if ok else ())

    cands = []
    if is_answer:
        cands.append(Candidate(op="verify", args={"value": value},
                               resolves=("answer",), cost=1.0, influence=1.0))
    if (retry is not None and acting()
            and _truthy(_flag("REBAR_STEP_CONTROLLER_RETRY_ANSWER", "0"))):
        # A different reading is a different call, but it resolves the same
        # slot: influence 0.5 keeps a cheap direct check first when there is
        # one, and still lets the retry run once.
        cands.append(Candidate(op="retry", args={"reading": "alternate"},
                               resolves=("answer",), cost=1.5,
                               influence=0.5))
    if not cands:
        return result
    planner.run(state, cands, execute, VerifierBus(), controller,
                search=True, success=lambda obs: obs.usable())

    scored = [Scored(value=val,
                     label=("retry" if val != value else "direct"),
                     checks=verdicts[val].checks,
                     coverage=(1.0 if verdicts[val].decision == ACCEPT
                               else 0.0),
                     cost=(1.0 if val == value else 1.5))
              for val in results if val in verdicts]
    best = select_final(scored)
    last = verdicts.get(scored[-1].value) if scored else None
    if last is None and value in verdicts:
        last = verdicts[value]
    dec = controller.decide(state, last or BusVerdict(REJECT), done=True)
    record = {"question": question, "answer": value, "mode": mode(),
              "decision": dec.to_dict(),
              "verdict": (verdicts[value].to_dict() if value in verdicts
                          else None),
              "n_evidence": len(evidence),
              "candidates": {v: {"decision": verdicts[v].decision,
                                 "confidence": verdicts[v].confidence}
                             for v in verdicts}}
    if not acting():
        record["applied"] = False
        trace(record, trace_path)
        return result
    if dec.action == REPAIR and dec.repair is not None and repair_enabled():
        new = str(dec.repair)
        if new and new != value:
            record["applied"] = "repair"
            trace(record, trace_path)
            return (result[0], new) + tuple(result[2:])
    if (best is not None and best.coverage >= 1.0 and best.value != value
            and best.value in results):
        record["applied"] = "retry"
        trace(record, trace_path)
        return results[best.value]
    if dec.action in (STOP, ASK) and abstain_enabled():
        record["applied"] = "abstain"
        trace(record, trace_path)
        return ("abstain", dec.reason or "answer not verified", None)
    record["applied"] = False
    trace(record, trace_path)
    return result


# ----------------------------------------------------------- BFCL adapter

def control_args(name, parameters, args, *, bus=None, state=None,
                 controller=None, planner=None, veto=False, trace_path=None,
                 stats=None):
    """Verify and repair one bound tool call through the bounded planner.

    ``parameters`` is the function's JSON Schema and ``args`` the bound
    arguments.  The planner has three admissible steps - verify as bound,
    apply the deterministic schema repair, re-verify the repaired call - and
    stops at the first accepted state.  With ``veto`` a call that is still
    rejected after repair is dropped (``None``), because an invalid call is
    evidence about the irrelevance question too.  Off by default.
    """
    if not enabled("args") or not isinstance(args, dict):
        return args
    try:
        from . import verifier as V
    except ImportError:
        import verifier as V
    controller = controller or Controller(trace_path=trace_path)
    state = state or StepState(goal="bind %s" % (name or "tool"),
                               pending=["call"])
    bus = bus or VerifierBus()
    if "schema" not in bus.checks:
        def schema(target, **kw):
            v = V.verify_arguments(kw.get("parameters") or {}, target,
                                   name=kw.get("name"))
            out = [Check(c.rule, c.target,
                         {V.PASS: PASS, V.FAIL: FAIL}.get(c.status, UNKNOWN),
                         c.detail, c.provenance) for c in v.checks]
            if v.repair is not None:
                out.append(Check("repair", "call", FAIL,
                                 "deterministic schema repair", "schema",
                                 repair=v.repair))
            return out
        bus.register("schema", schema)

    outcomes = []

    def run_step(cand, st):
        """Execute one planner candidate; returns the observation tuple."""
        call = dict(cand.repair) if cand.op == "repair" else dict(cand.args)
        v = V.verify_arguments(parameters, call, name=name)
        outcomes.append((cand.op, call, v))
        kind = "ok" if v.decision != V.REJECT else "inconsistent"
        fields = {"decision": v.decision, "reason": v.reason,
                  "repair": v.repair, "args": call}
        return (kind, json.dumps(fields, default=str), fields, ["call"])

    v0 = V.verify_arguments(parameters, args, name=name)
    cands = [Candidate(op="verify", args=dict(args), resolves=("call",),
                       cost=1.0, influence=1.0)]
    if v0.repair is not None and v0.repair != args:
        # A repair that changes the call has full counterfactual influence:
        # it is a different call key, not a paraphrase of the same one.
        cands.append(Candidate(op="repair", args=dict(args),
                               resolves=("call",), cost=1.0, influence=1.0,
                               repair=v0.repair))
    planner = planner or BoundedPlanner()
    log = planner.run(state, cands, run_step, bus, controller, done=True)

    # Final selection over what the planner actually produced: an accepted
    # call wins by verified coverage, then by confidence, then by fewer
    # changed fields (the cheaper candidate on a tie).
    scored = []
    for op, call, v in outcomes:
        checks = [Check(c.rule, c.target,
                        {V.PASS: PASS, V.FAIL: FAIL}.get(c.status, UNKNOWN),
                        c.detail, c.provenance) for c in v.checks]
        changed = sum(1 for k in call
                      if args.get(k) != call[k]) + len(set(args) - set(call))
        scored.append(Scored(value=call, label=op, checks=checks,
                             coverage=1.0 if v.decision == V.ACCEPT else 0.0,
                             cost=1.0 + changed))
    best = select_final(scored)
    final = dict(best.value) if best is not None else dict(args)
    accepted = bool(best is not None and best.coverage >= 1.0)
    if stats is not None:
        stats["calls"] = stats.get("calls", 0) + 1
        stats["accepted"] = stats.get("accepted", 0) + int(accepted)
        stats["changed"] = stats.get("changed", 0) + int(final != args)
        stats["repaired"] = stats.get("repaired", 0) + int(
            final != args and accepted)
        stats["steps"] = stats.get("steps", 0) + len(log)
        for entry in log:
            act = (entry.get("decision") or {}).get("action")
            stats[act] = stats.get(act, 0) + 1
    trace({"tool": name, "args_in": args, "args_out": final,
           "accepted": accepted, "veto": veto, "steps": len(log),
           "decision": log[-1]["decision"] if log else None}, trace_path)
    if not acting():
        return args
    if veto and not accepted:
        return None
    return final


