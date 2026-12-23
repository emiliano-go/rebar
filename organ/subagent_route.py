"""subagent_route: does this request need subagents, and which shape?

Why this exists
---------------
The orchestrator can run one worker, several parallel crates, or a set of
research lanes, but nothing decided which one a request actually needs.  A
router that always fans out spends a bounded budget on a one-line question; a
router that never does defeats the orchestrator.  This organ reads general
signals from the request itself - independent subgoals, target trees,
breadth and multi-source language, multi-hop language, context size, risk and
verification needs - and returns one of four decisions plus the evidence for
it.

It is deliberately a *router*, not a planner: it names the shape, a
suggested fan-out and a bounded cost/latency estimate, and the caller may
override any of it.  Explicit subtasks always win; the router is consulted
only when the caller has not already decided.

No model is called.  The same request and inputs produce the same decision,
score and digest, which is what makes a routing benchmark reproducible.

Decisions:

* ``no_subagents`` - one trivial turn (small talk, a single fact).
* ``single_worker`` - one bounded task: a small edit, one focused question.
* ``parallel_subagents`` - several independent tasks, edit shaped.
* ``research_lanes`` - breadth, several sources or several hops, research
  shaped.

Cost is expressed in workers, turns and estimated wall seconds, never in
currency: this repository has no price list for the Rebar service a
deployment runs.  The constants below are an explicit estimate basis, not a
measurement.
"""
from __future__ import annotations

import math
import re

from .subagent_plan import digest, lease_prefix

SCHEMA_VERSION = 1

DECISIONS = ("no_subagents", "single_worker", "parallel_subagents",
             "research_lanes")

MAX_REQUEST = 8000
MAX_TARGETS = 64

#: Estimate basis for the cost/latency block.  A worker is one bounded Rebar
#: turn (one crate); a research lane does ``rounds`` turns.  These are
#: planning constants, not measured latencies - the benchmark reports
#: measured wall time separately.
PER_WORKER_SECONDS = 30
PER_RESEARCH_ROUND_SECONDS = 45
MAX_SUGGESTED_TASKS = 8
MAX_SUGGESTED_CONCURRENCY = 4

_SMALLTALK = re.compile(
    r"^\s*(?:hi|hello|hey|thanks|thank\s+you|good\s+(?:morning|evening)|"
    r"bye|ok(?:ay)?)\b[\s!.?]*$", re.I)
#: A short wh-question with no other signal is one fact, answered in place.
_FACT = re.compile(r"^\s*(?:what|who|when|where|which)\b", re.I)
_RESEARCH = re.compile(
    r"\b(?:research|investigate|survey|literature|sources?|citations?|"
    r"compare|comparison|evidence|studies|study|deep\s+dive|overview|"
    r"state\s+of\s+the\s+art|pros?\s+and\s+cons?|trade-?offs?|benchmarks?|"
    r"across|multi-?source|report\s+on|background|landscape|taxonomy|"
    r"alternatives?|versus|vs\.?)\b", re.I)
_MULTIHOP = re.compile(
    r"\b(?:then|after\s+that|based\s+on|given\s+that|which\s+.*\s+and|"
    r"how\s+does\s+.*\s+affect|why|consequences?|follow[-\s]?up|"
    r"what\s+changed|afterwards?|as\s+a\s+result)\b", re.I)
_EDIT = re.compile(
    r"\b(?:add|fix|rename|refactor|update|change|remove|delete|implement|"
    r"write|edit|patch|migrate|bump|document|create|split|move|replace)\b",
    re.I)
_RISK = re.compile(
    r"\b(?:security|auth|password|secret|token|delete|drop|migrate|deploy|"
    r"production|money|payment|irreversible|force|permission|privacy)\b", re.I)
_VERIFY = re.compile(
    r"\b(?:test|tests|verify|check|lint|compile|reproduce|benchmark|"
    r"regression|coverage)\b", re.I)
_PARALLEL = re.compile(
    r"\b(?:and\s+also|independently|separately|in\s+parallel|both|each|"
    r"per\b|for\s+each)\b", re.I)
_QUESTION = re.compile(r"\?")


def _clauses(request):
    """Independent subgoals as a deterministic count, capped at 8."""
    count = 1
    for line in request.splitlines():
        if re.match(r"^\s*(?:[-*]|\d+[.)])\s+", line):
            count += 1
    count += len([part for part in re.split(r";", request) if part.strip()]) - 1
    count += len(re.findall(r"\s+and\s+", request, re.I))
    count += len(re.findall(r"\s+then\s+", request, re.I))
    count += max(0, request.count("?") - 1)
    return max(1, min(count, 8))


def _target_trees(targets):
    return len({lease_prefix(path) for path in (targets or [])})


def _reason(name, value, weight, note):
    return {"signal": name, "value": value, "weight": weight, "note": note}


def _bounded_request(request):
    if request is None:
        request = ""
    if not isinstance(request, str):
        raise ValueError("request must be a string")
    return request[:MAX_REQUEST]


def assess(request, targets=None, context_chars=None, sources=None,
           verify=None):
    """Route one request to a subagent shape with reasons and a cost bound.

    Args:
        request: the user's words (bounded to MAX_REQUEST).
        targets: paths the work may touch, if the caller knows them.
        context_chars: size of attached context (documents, files, prior turns).
        sources: how many sources the caller already expects to consult.
        verify: verification checks the caller intends to run.

    Returns a bounded JSON-able assessment; it never raises for an odd but
    well-typed request, and it never calls a model.
    """
    request = _bounded_request(request)
    targets = targets or []
    if not isinstance(targets, list) or not all(isinstance(path, str)
                                                for path in targets):
        raise ValueError("targets must be a list of strings")
    if len(targets) > MAX_TARGETS:
        raise ValueError("targets has %d entries, max %d"
                         % (len(targets), MAX_TARGETS))
    if context_chars is None:
        context_chars = len(request)
    if isinstance(context_chars, bool) or not isinstance(context_chars, int) \
            or context_chars < 0:
        raise ValueError("context_chars must be a non-negative integer")
    if sources is None:
        sources = 0
    if isinstance(sources, bool) or not isinstance(sources, int) \
            or sources < 0:
        raise ValueError("sources must be a non-negative integer")
    verify = verify or []
    if not isinstance(verify, list):
        raise ValueError("verify must be a list of checks")

    words = len(request.split())
    subgoals = _clauses(request)
    trees = _target_trees(targets)
    research_hits = len(_RESEARCH.findall(request))
    breadth = research_hits + (1 if words > 80 else 0) \
        + (1 if sources >= 3 else 0) + (1 if len(targets) > 4 else 0)
    wh_words = len(re.findall(r"\b(?:which|what|how|why|who|where|when)\b",
                              request, re.I))
    hops = len(_MULTIHOP.findall(request)) + (1 if wh_words >= 2 else 0)
    risk = len(_RISK.findall(request))
    verification = len(_VERIFY.findall(request)) + len(verify)
    edit_hits = len(_EDIT.findall(request))
    parallel_hits = len(_PARALLEL.findall(request))
    context_heavy = context_chars >= 4000
    quiet = (subgoals == 1 and not targets and breadth == 0 and hops == 0
             and risk == 0 and verification == 0)
    simple_fact = bool(_FACT.match(request)) and quiet and words <= 12
    trivial = (words <= 6 and quiet) or simple_fact

    research_score = (2 * breadth + 2 * hops + (1 if context_heavy else 0)
                      + (1 if _QUESTION.search(request) and edit_hits == 0
                         else 0)
                      + (1 if words > 40 else 0)
                      + (2 if research_hits and not edit_hits else 0)
                      + (2 if wh_words >= 2 else 0))
    edit_score = (2 * subgoals + 2 * trees + risk + verification
                  + (2 if edit_hits else 0) + (1 if parallel_hits else 0))
    parallel_ready = ((subgoals >= 2 or trees >= 2)
                      and bool(edit_hits or trees))

    reasons = [
        _reason("subgoals", subgoals, 2,
                "independent clauses, bullets or questions"),
        _reason("target_trees", trees, 2,
                "distinct top-level trees among the target paths"),
        _reason("breadth", breadth, 2,
                "multi-source / comparison / survey language"),
        _reason("multi_hop", hops, 2,
                "language that chains one answer into the next"),
        _reason("context_chars", context_chars, 1 if context_heavy else 0,
                "attached context size"),
        _reason("risk", risk, 1, "consequence-bearing words"),
        _reason("verification", verification, 1,
                "checks the caller wants to run"),
        _reason("edit_shape", edit_hits, 2 if edit_hits else 0,
                "edit verbs"),
    ]

    if trivial:
        decision = "no_subagents"
    elif research_score >= 6:
        decision = "research_lanes"
    elif parallel_ready and edit_score >= research_score:
        decision = "parallel_subagents"
    elif research_score >= 4:
        decision = "research_lanes"
    elif parallel_ready:
        decision = "parallel_subagents"
    else:
        decision = "single_worker"

    scores = {"no_subagents": 8 if trivial else 0,
              "single_worker": 3,
              "parallel_subagents": edit_score,
              "research_lanes": research_score}
    ordered = sorted(scores.items(), key=lambda row: (-row[1], row[0]))
    margin = ordered[0][1] - ordered[1][1]
    confidence = round(min(0.95, 0.55 + 0.04 * max(0, margin)
                           + 0.01 * min(5, len(reasons))), 2)

    if decision == "no_subagents":
        tasks, concurrency, rounds = 0, 0, 0
    elif decision == "single_worker":
        tasks, concurrency, rounds = 1, 1, 1
    elif decision == "parallel_subagents":
        tasks = max(2, min(subgoals, trees or subgoals,
                          MAX_SUGGESTED_TASKS))
        concurrency = min(MAX_SUGGESTED_CONCURRENCY, tasks)
        rounds = 1
    else:
        tasks = max(3, min(2 + breadth + hops, MAX_SUGGESTED_TASKS))
        concurrency = min(MAX_SUGGESTED_CONCURRENCY, tasks)
        rounds = 2

    per_task = (PER_RESEARCH_ROUND_SECONDS * rounds
                if decision == "research_lanes" else PER_WORKER_SECONDS)
    waves = math.ceil(tasks / concurrency) if tasks and concurrency else 0
    wall = waves * per_task
    assessment = {
        "schema": SCHEMA_VERSION,
        "decision": decision,
        "confidence": confidence,
        "scores": scores,
        "reasons": reasons,
        "signals": {
            "words": words, "subgoals": subgoals, "target_trees": trees,
            "breadth": breadth, "multi_hop": hops,
            "context_chars": context_chars, "risk": risk,
            "verification": verification, "edit_verbs": edit_hits,
            "trivial": trivial,
        },
        "suggested": {"subtasks": tasks, "max_concurrency": concurrency,
                      "rounds": rounds,
                      "max_seconds": max(60, wall) if tasks else 60},
        "cost": {"workers": tasks, "turns": tasks * rounds,
                 "max_concurrency": concurrency,
                 "est_wall_seconds": wall, "est_usd": None,
                 "basis": {"per_worker_seconds": PER_WORKER_SECONDS,
                           "per_research_round_seconds":
                               PER_RESEARCH_ROUND_SECONDS,
                           "note": "estimate, not a measurement; this "
                                   "deployment has no price list"}},
        "latency": {"est_seconds": wall,
                    "low": int(wall * 0.6), "high": int(wall * 1.8)},
        "inputs": {"request": request[:500], "targets": targets[:16],
                   "context_chars": context_chars, "sources": sources,
                   "verify": len(verify)},
    }
    assessment["digest"] = digest(assessment)
    return assessment


def needs_subagents(assessment):
    """True when the decision asks for more than one bounded worker."""
    return assessment.get("decision") in ("parallel_subagents",
                                          "research_lanes")
