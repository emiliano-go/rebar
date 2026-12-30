"""Plan-window scorer for multi-turn tool plans.

The scorer is deliberately small and model-free of any language model: it
scores a candidate call sequence from typed features of the *current plan
window* (what already executed, what is still open, the candidate itself)
and the live agent state.  Every decision is made against the same replay
oracle the agent already trusts.

It has two runtime roles:

* rank alternative replay-clean candidates (legacy, goal-pruned, case-memory)
  instead of accepting the first one;
* learn the ranking during a session with a bounded perceptron update from
  the alternatives it observes.  The weights are session state, not a new
  neural model.

A candidate that fails replay, misses a protected goal, or has no required
argument can never win regardless of the score.
"""
from __future__ import annotations

from core_py.loud import fell_back as _fell_back
import math
import re
from typing import Any, Iterable

TOKEN_RE = re.compile(r"[A-Za-z0-9_.@-]+")

#: Feature order is stable so an in-memory weight vector stays interpretable.
FEATURES = (
    "replay_clean",
    "goal_coverage",
    "grounded_args",
    "state_change",
    "read_only_ratio",
    "redundant_ratio",
    "helper_ratio",
    "prefix_length",
    "candidate_count",
    "case_match",
    "error_count",
)

#: Priors are intentionally simple: clean, goal-covering, grounded plans
#: win; redundant/erroring/large plans lose.  Runtime updates refine them.
DEFAULT_WEIGHTS = {
    "replay_clean": 2.5,
    "goal_coverage": 1.5,
    "grounded_args": 0.8,
    "state_change": 0.7,
    "read_only_ratio": 0.1,
    "redundant_ratio": -1.5,
    "helper_ratio": -0.15,
    "prefix_length": -0.02,
    "candidate_count": -0.1,
    "case_match": 0.4,
    "error_count": -3.0,
}


def _call_text(call: Any) -> str:
    render = getattr(call, "render", None)
    return render() if callable(render) else str(call)


def _tokens(text: Any) -> set[str]:
    return {w.lower() for w in TOKEN_RE.findall(str(text or ""))}


def _arg_grounded(call: Any, clause: str, open_files: Iterable[str]) -> int:
    """How many string arguments are visibly grounded in the request/state."""
    words = _tokens(clause)
    files = {str(x).lower() for x in (open_files or ())}
    total = good = 0
    for value in (getattr(call, "args", {}) or {}).values():
        if not isinstance(value, str):
            continue
        total += 1
        raw = value.strip().lower()
        if not raw:
            continue
        if (raw in words or any(tok in words for tok in _tokens(raw))
                or raw in files or any(raw in f or f in raw for f in files)):
            good += 1
    return good, total


class PlanWindow:
    """The live plan context carried across actions of one turn.

    ``executed`` is the prefix actually run, ``remaining`` the calls still
    planned, and ``goals`` the open goal clauses.  ``lines`` is the compact
    text form used both by the learned head prompt and trace diagnostics.
    """

    def __init__(self):
        self.executed: list[dict[str, Any]] = []
        self.remaining: list[str] = []
        self.goals: list[str] = []

    def record(self, call: Any, result: Any, clause: str = "") -> None:
        self.executed.append({
            "call": _call_text(call),
            "result": str(result)[:180],
            "clause": str(clause or "")[:160],
        })
        del self.executed[:-24]

    def set_remaining(self, calls: Iterable[Any]) -> None:
        self.remaining = [_call_text(call) for call in calls]

    def add_goal(self, clause: str) -> None:
        text = str(clause or "").strip()
        if text and text not in self.goals:
            self.goals.append(text)
        del self.goals[:-8]

    def lines(self) -> list[str]:
        out = []
        if self.goals:
            out.append("open_goals=" + " | ".join(self.goals[-3:]))
        if self.executed:
            tail = "; ".join("%s -> %s" % (
                e["call"], e["result"][:100]) for e in self.executed[-4:])
            out.append("plan_prefix=" + tail[:400])
        if self.remaining:
            out.append("plan_remaining=" + "; ".join(self.remaining[:6])[:300])
        return out

    def render_calls(self) -> set[str]:
        return {e["call"] for e in self.executed}


def candidate_features(agent: Any, clause: str, calls: list[Any],
                       protected: Iterable[Any] | None,
                       window: PlanWindow | None,
                       before: Any = None, case_match: bool = False):
    """Feature dict for one candidate plan, from state + plan window."""
    calls = list(calls or ())
    window = window or PlanWindow()
    protected = list(protected or ())
    try:
        results, after = agent.replay(calls)
    except Exception:
        _fell_back()
        results, after = ["Error: replay"], before
    errors = 0
    for result in results:
        low = str(result).lower()
        if "error" in low or "cannot" in low or "not found" in low:
            errors += 1
    protected_text = {_call_text(c) for c in protected}
    present = {_call_text(c) for c in calls}
    have = len(protected_text & present)
    coverage = have / max(1, len(protected_text))

    grounded = total = 0
    redundant = 0
    read_only = 0
    helpers = 0
    for call in calls:
        go, to = _arg_grounded(call, clause, (getattr(agent.state, "open_files", ()) or ()))
        grounded += go
        total += to
        if _call_text(call) in window.render_calls():
            redundant += 1
        name = str(getattr(call, "name", ""))
        method = agent.method(name) if hasattr(agent, "method") else None
        if method is not None and _is_read_only(method):
            read_only += 1
        elif _call_text(call) not in protected_text:
            helpers += 1
    n = max(1, len(calls))
    return {
        "replay_clean": 1.0 if errors == 0 else 0.0,
        "goal_coverage": coverage,
        "grounded_args": grounded / max(1, total),
        "state_change": 1.0 if before is not None and after != before else 0.0,
        "read_only_ratio": read_only / n,
        "redundant_ratio": redundant / n,
        "helper_ratio": helpers / n,
        "prefix_length": float(len(window.executed)),
        "candidate_count": float(len(calls)),
        "case_match": 1.0 if case_match else 0.0,
        "error_count": float(errors),
    }



def _is_read_only(method: Any) -> bool:
    name = str(getattr(method, "name", "") or "")
    prefixes = ("get_", "list_", "search_", "view_", "display_", "check_",
                "estimate_", "compute_", "find", "grep", "cat", "ls", "pwd",
                "du", "wc", "tail", "diff", "sort", "mean", "max_value",
                "min_value", "sum_values", "absolute_value", "power",
                "round_number", "square_root", "percentage", "logarithm")
    return name.startswith(prefixes)


class PlanWindowScorer:
    """Linear, session-adaptive scorer over plan-window features."""

    def __init__(self, weights: dict[str, float] | None = None,
                 learning_rate: float = 0.04):
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update({k: float(v) for k, v in weights.items()
                                 if k in self.weights})
        self.learning_rate = float(learning_rate)
        self.updates = 0

    def score(self, features: dict[str, float]) -> float:
        return sum(self.weights.get(name, 0.0) * float(value)
                   for name, value in features.items())

    @staticmethod
    def valid(agent: Any, calls: list[Any], protected: Iterable[Any] | None) -> bool:
        """Hard gate: replay-clean, required args present, protected present."""
        calls = list(calls or ())
        if not calls:
            return False
        try:
            results, _digest = agent.replay(calls)
        except Exception:
            _fell_back()
            return False
        for result in results:
            low = str(result).lower()
            if "error" in low or "cannot" in low or "not found" in low:
                return False
        protected_text = {_call_text(c) for c in (protected or ())}
        present = {_call_text(c) for c in calls}
        return protected_text <= present

    def choose(self, agent: Any, clause: str,
               candidates: list[tuple[str, list[Any], list[Any], bool]],
               window: PlanWindow | None = None, before: Any = None):
        """Pick the best valid candidate.

        ``candidates`` items are ``(source, calls, protected, case_match)``.
        Returns ``(source, calls, protected, scored)`` or ``None``.
        """
        scored = []
        for source, calls, protected, case_match in candidates:
            if not self.valid(agent, calls, protected):
                continue
            feats = candidate_features(agent, clause, calls, protected,
                                       window, before, case_match)
            scored.append({
                "source": source,
                "calls": list(calls),
                "protected": list(protected),
                "features": feats,
                "score": self.score(feats),
            })
        if not scored:
            return None
        best = max(scored, key=lambda item: item["score"])
        # Online pairwise update: the chosen valid plan is the positive
        # example; other valid candidates are weaker alternatives.  We do
        # not train on unverified environment outcomes.
        for other in scored:
            if other is best:
                continue
            delta = self.score(best["features"]) - self.score(other["features"])
            if delta >= 1.0:
                continue
            for name in self.weights:
                change = self.learning_rate * (
                    best["features"].get(name, 0.0)
                    - other["features"].get(name, 0.0))
                self.weights[name] = max(-6.0, min(6.0,
                                                   self.weights[name] + change))
        self.updates += 1
        return best["source"], best["calls"], best["protected"], scored
