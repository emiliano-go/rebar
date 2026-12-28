"""Routes the BFCL multi-turn agent through the graph (organ/graph/multi_turn.py).

The agent still plans. Every call it executes becomes a graph node, and after its pass
the decision organ may send a step back into the graph. Modes:
  route     graph nodes and traces only (control: must score like the baseline)
  repair    plus retry/fix of failed calls
  continue  plus verified calls for requested actions that have none
  planner   the neural next-step loop plans every call itself (organ/graph/loop_planner.py)
"""
from __future__ import annotations

import json

from organ.graph.loop_planner import run_turn
from organ.graph.multi_turn import DecisionOrgan, TurnLoop, failure_of
from organ.graph.store import EvidenceStore
from organ.graph.trace import TraceLog
from organ.internal.next_step import State
from organ.internal.next_step_train import load

_RANKER = []


def ranker():
    import torch
    if not _RANKER:
        _RANKER.append(load("cuda" if torch.cuda.is_available() else "cpu"))
    return _RANKER[0]

MODES = ("route", "repair", "continue", "planner")


def install(mode: str, trace: TraceLog, category_of) -> None:
    """Replace the multi-turn agent class with the graph-routed one."""
    if mode not in MODES:
        raise SystemExit("unknown multi-turn mode %r" % mode)
    import bfcl_mt_agent as A
    import mt_default_agent as D
    base = getattr(D, "_BaseAgent", D.MTDefaultAgent)
    D._BaseAgent = base

    class GraphAgent(base):
        def __init__(self, entry, category, func_docs, holdout=None):
            super().__init__(entry, category, func_docs, holdout)
            self.graph_store = EvidenceStore()
            self.graph_loop = None
            self._raw_execute = self.env.execute
            self.env.execute = self._graph_execute

        def _graph_execute(self, calls):
            if self.graph_loop is None:  # calls made while setting up
                return self._raw_execute(calls)
            return [self.graph_loop.call(text) for text in calls]

        def turn(self, user_text, injected=False):
            key = "%s:%s:t%d" % (category_of(), self.entry["id"], self.turn_no + 1)
            span = trace.turn(key, category=category_of(), episode=self.entry["id"],
                              request=str(user_text)[:2000], injected=injected)
            self.graph_loop = TurnLoop(lambda text: self._raw_execute([text])[0], key,
                                       trace=span, store=self.graph_store)
            try:
                if mode == "planner":
                    steps = self._planner_turn(str(user_text or ""), span)
                    span.close(outcome="done" if steps else "no_call", answer=str(steps)[:2000])
                    return steps
                steps = super().turn(user_text, injected)
                span.decision("planner", "plan_calls", [c for s in steps for c in s])
                request = str(getattr(self, "turn_text", "") or user_text or "")
                if mode != "route":
                    extra = self.graph_loop.settle(request, self._organ(A, mode))
                    steps = list(steps) + extra
                    if extra and self.states:
                        self.states[-1].steps = steps
                span.close(outcome="done" if steps else "no_call",
                           answer=str(steps)[:2000])
                return steps
            except Exception as exc:
                span.close(outcome="error", answer=type(exc).__name__)
                raise
            finally:
                self.graph_loop = None

        def _planner_turn(self, text, span):
            """One call per step, each result fed into the next decision."""
            if not hasattr(self, "nn_state"):
                self.nn_state, self.turn_no = State(), 0
            self.turn_no += 1
            self.trace = []  # the runner reads agent.trace after every turn
            if not text.strip():  # new functions arrived: finish the previous request
                text = self.nn_state.requests[-1] if self.nn_state.requests else ""
            if not text:
                return []
            tools = [{"name": m.name, "description": m.description,
                      "parameters": {"type": "object", "properties": m.properties,
                                     "required": m.required}}
                     for m in self.catalogue.values()]
            steps = []

            def execute(name, args):
                rendered = "%s(%s)" % (name, ", ".join("%s=%r" % kv for kv in args.items()))
                result = self.graph_loop.call(rendered)
                steps.append([rendered])
                try:
                    value = json.loads(result)
                except (TypeError, ValueError):
                    value = str(result)
                return value, bool(failure_of(result))

            run_turn(ranker(), self.nn_state, text, tools, execute, trace=span)
            return steps

        def _organ(self, A, mode):
            def repair(text, result):
                name = text.split("(", 1)[0]
                args = _parse_args(text)
                try:
                    fixes = self._repair(A.Call(name, args), result)
                    return [c.render() for c in fixes
                            if not any(isinstance(v, A.Ref) for v in c.args.values())]
                except Exception:
                    return []

            def uncovered(request, attempts):
                done = set()
                for a in attempts:
                    if not a.failure:
                        method = self.method(a.name)
                        done |= A.stems(a.name.replace("_", " ") + " " + a.text + " "
                                        + (method.description if method else ""))
                return [clause for clause in A.split_clauses(request)
                        if not A.is_statement(clause) and not A._looks_like_chatter(clause)
                        and len(A.content_words(clause)) >= 2
                        and not (A.stems(clause) & done)]

            def candidates(clause):
                try:
                    calls = self._mt_verified_candidate_calls(clause, limit=6)
                except Exception:
                    return []
                words = A.stems(clause)
                return [c.render() for c in calls[:1]
                        if words & A.stems(c.name.replace("_", " "))]

            if mode == "repair":
                return DecisionOrgan(repair)
            return DecisionOrgan(repair, uncovered, candidates)

    D.MTDefaultAgent = GraphAgent


def _parse_args(text):
    from organ.graph.multi_turn import parse_call
    return parse_call(text)[1]
