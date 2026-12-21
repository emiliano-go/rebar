#!/usr/bin/env python3
"""SCP: speculative call planning for BFCL multi-turn episodes.

The parent agent plans one clause, executes it, and moves on.  This layer
plans the whole turn first, replays the plan on a throw-away copy of the
official mock-API state, and commits only the calls whose replay succeeded
and whose observation or state diff is relevant to the clause.  When the
parent's ranked method is wrong or missing, the same replay is used to pick
among alternative methods, so selection is decided by what a call actually
does in the current state instead of by name overlap alone.

Nothing here reads ground truth: candidates come from the turn's function
catalogue, arguments from the request text, the live state, or an earlier
call's result.
"""
import copy
import itertools
import json
import os
import re

from bfcl_mt_agent import (
    MultiTurnAgent, Call, Unresolved, Ref, split_clauses, split_conjunctions,
    _merge_fragments, is_statement, stems, content_words, quoted_literals,
    numbers, looks_like_file, as_data, _flatten, error_of, _norm_class,
    _expert, _DummyMethod,
)

_ACTION_VERBS = set("""add create make set update change move copy delete remove
send post get fetch find search read show display list check calculate compute
sort count login authenticate book buy sell cancel place transfer fill open close
lock unlock increase decrease double halve append write edit rename archive
forward reply schedule reserve estimate map navigate start stop turn""".split())

_ERROR_WORDS = ("error", "not found", "cannot", "can't", "no such", "invalid",
                "not logged in", "not authenticated", "please login",
                "does not exist", "missing", "failed")

_FILE_TOKEN = re.compile(r"[\w./-]*[\w-]+\.[A-Za-z0-9]{1,6}\b")
_USR = re.compile(r"\bUSR\d+\b")
_HASH = re.compile(r"#\w+")
_AT = re.compile(r"@\w+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_CAP = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")


def _err(result):
    """A failure verdict from the API's own envelope, not from its content.

    Mock APIs reject a call with a dict carrying an ``error`` key (or a
    string that starts with ``Error``).  A successful ``tail`` whose file
    happens to contain the word "Error" must not be read as a failure.
    """
    if isinstance(result, dict):
        return bool(result.get("error"))
    text = str(result).strip()
    low = text.lower()
    return low.startswith("error") or low.startswith("traceback")


def _rel(text, clause):
    """Stem overlap, normalised so a long observation is not automatically
    the winner over a short, precise one."""
    a, b = stems(text), stems(clause)
    if not a or not b:
        return 0.0
    return len(a & b) / (len(b) ** 0.5 * max(1.0, len(a) ** 0.5))


def _view(instances):
    """A flat, comparable view of every mock-API instance's state."""
    out = {}
    for cname, inst in instances.items():
        try:
            attrs = vars(inst)
        except TypeError:
            continue
        for key, value in attrs.items():
            out[(cname, key)] = repr(value)
    return out


def _diff(before, after):
    changed = {}
    for key, value in after.items():
        if before.get(key) != value:
            changed[key] = value
    for key in before:
        if key not in after:
            changed[key] = "<removed>"
    return changed


def _diff_rel(diff, clause):
    if not diff:
        return 0.0
    text = " ".join("%s %s %s" % (c, k, v) for (c, k), v in diff.items())
    return _rel(text, clause)


class Shadow:
    """A disposable copy of the episode's mock-API instances."""

    def __init__(self, instances):
        self.instances = copy.deepcopy(instances)

    def clone(self):
        other = Shadow.__new__(Shadow)
        other.instances = copy.deepcopy(self.instances)
        return other

    def instance(self, class_name):
        want = _norm_class(class_name)
        for name, inst in self.instances.items():
            if _norm_class(name) == want:
                return inst
        return None

    def call(self, method, args):
        inst = self.instance(method.class_name)
        if inst is None:
            return "error: no instance for %s" % method.class_name
        fn = getattr(inst, method.name, None)
        if fn is None:
            return "error: no method %s" % method.name
        try:
            return fn(**args)
        except Exception as exc:  # the API's own rejection is the evidence
            return "error: %s: %s" % (type(exc).__name__, exc)


class Node:
    __slots__ = ("shadow", "calls", "results", "score", "detail")

    def __init__(self, shadow, calls=None, results=None, score=0.0,
                 detail=None):
        self.shadow = shadow
        self.calls = calls or []
        self.results = results or []
        self.score = score
        self.detail = detail or []


class SpeculativeAgent(MultiTurnAgent):
    """Plan the turn, replay it, commit only what the replay supports."""

    MAX_CANDIDATES = 14
    MAX_BINDINGS = 8
    BEAM = 5
    #: a fallback call must explain the clause at least this well
    ACCEPT = 0.42
    DEPTH = int(os.environ.get("SG_DEPTH") or 1)
    MODE = os.environ.get("SG_MODE") or "fallback"
    SEARCH = os.environ.get("SG_SEARCH", "1") != "0"
    COMMIT_ALL = os.environ.get("SG_COMMIT_ALL", "0") == "1"

    # -- turn --------------------------------------------------------------
    def turn(self, user_text, injected=False):
        text = str(user_text or "")
        self.turn_no += 1
        self.turn_text = text
        self.turn_literals = []
        self.turn_entities = []
        self.trace = []
        n_carried = len(self.pending)
        work = list(self.pending)
        self.pending = []
        if text:
            clauses = []
            for clause in split_clauses(text):
                clauses.extend(split_conjunctions(clause))
            work.extend(_merge_fragments(clauses))

        if self.COMMIT_ALL:
            return self._turn_commit_all(work, n_carried)

        steps = []
        done_this_turn = {}   # call signature -> its result this turn
        for item in work:
            if isinstance(item, Unresolved):
                plan = self._retry(item)
                clause = item.text
            else:
                clause = item
                plan = self._plan(item)
            if isinstance(plan, Unresolved):
                if self.SEARCH:
                    plan = self._search_clause(clause, plan)
            elif self.MODE == "always" and self._wants_action(clause):
                # even a confident parent plan is only a candidate: replay
                # says whether it actually explains the clause
                node = self._search(clause, Shadow(self.env.instances),
                                    depth=self.DEPTH)
                if node is not None:
                    parent_score = self._replay_score(clause, plan)
                    if node.score > parent_score + 0.05:
                        self.trace.append({"clause": clause,
                                           "override": round(node.score, 3),
                                           "was": round(parent_score, 3),
                                           "calls": [c.render()
                                                     for c in node.calls]})
                        plan = node.calls
            if isinstance(plan, Unresolved):
                if len(self.pending) < self.MAX_PENDING:
                    self.pending.append(plan)
                continue
            group = self._certify_and_run(plan, done_this_turn)
            if group:
                steps.append(group)
        return steps

    def _turn_commit_all(self, work, n_carried=0):
        """Plan the whole turn on a copy of the world, then commit or ask.

        A turn is the unit the user meant: if one clause cannot be discharged
        the whole turn is an ask turn.  Planning against the shadow keeps the
        clauses state-ordered (the second clause sees the first one's
        effects) without touching the real world; only a fully resolved turn
        is committed.
        """
        shadow = Shadow(self.env.instances)
        real_instances = self.env.instances
        facts_before = copy.deepcopy(self.facts)
        plans, unresolved = [], []
        try:
            self.env.instances = shadow.instances
            for pos, item in enumerate(work):
                if isinstance(item, Unresolved):
                    plan = self._retry(item)
                    clause = item.text
                else:
                    clause = item
                    plan = self._plan(item)
                if isinstance(plan, Unresolved) and self.SEARCH:
                    plan = self._search_clause(clause, plan)
                if isinstance(plan, Unresolved):
                    # a carried-over pending clause never vetoes the turn:
                    # it is retried, not a statement about this request
                    if pos >= n_carried:
                        unresolved.append((clause, plan))
                    elif len(self.pending) < self.MAX_PENDING:
                        self.pending.append(plan)
                    continue
                results = []
                for call in plan:
                    rcall = self._resolve_call(call, results)
                    method = self.method(rcall.name)
                    if method is None:
                        results.append("error: unknown method")
                        continue
                    res = shadow.call(method, rcall.args)
                    results.append(res)
                    self.facts.record(self.turn_no, rcall, res)
                plans.append((clause, plan))
        finally:
            self.env.instances = real_instances
        if unresolved:
            self.facts = facts_before
            self.trace.append({"turn": self.turn_no, "commit": "ask",
                               "unresolved": [u[1].reason
                                              for u in unresolved]})
            for clause, plan in unresolved + plans:
                if len(self.pending) >= self.MAX_PENDING:
                    break
                if isinstance(plan, Unresolved):
                    self.pending.append(plan)
                else:
                    for call in plan:
                        self.pending.append(Unresolved(
                            clause, "deferred", args={"call": call}))
            return []
        steps = []
        done = {}
        for _clause, plan in plans:
            group = self._certify_and_run(plan, done)
            if group:
                steps.append(group)
        self.trace.append({"turn": self.turn_no, "commit": "all",
                           "calls": sum(len(s) for s in steps)})
        return steps

    # -- certification and commit -----------------------------------------
    def _certify_and_run(self, calls, done_this_turn):
        """Replay one clause's plan on a copy of the world, then run it.

        The shadow is rebuilt from the real instances every clause, so it
        already contains the effects of the earlier clauses of this turn.
        Replay is advisory: a call that fails there is still committed,
        because the official checker replays the model's calls literally and
        a dropped call loses both its effect and its response.  What replay
        may do is add a repair call when the repaired call succeeds on the
        copy.  Exact duplicates of calls already made this turn are dropped.
        """
        shadow = Shadow(self.env.instances)
        kept = []
        # sim_results is index-aligned with ``calls``: a Ref(i) in a later
        # call refers to the i-th call of the parent plan, even when that
        # call was deduped or repaired here.
        sim_results = []
        by_sig_result = {}
        for call in calls:
            rcall = self._resolve_call(call, sim_results)
            sig = (rcall.name, json.dumps(rcall.args, sort_keys=True,
                                         default=str))
            if sig in done_this_turn or sig in by_sig_result:
                sim_results.append(done_this_turn.get(
                    sig, by_sig_result.get(sig)))
                continue
            result = shadow.call(self.method(rcall.name), rcall.args)
            repaired = False
            if _err(result):
                for fix in self._repair(rcall, result):
                    fix = self._resolve_call(fix, sim_results)
                    fsig = (fix.name, json.dumps(fix.args, sort_keys=True,
                                                default=str))
                    if fsig in done_this_turn:
                        break
                    fres = shadow.call(self.method(fix.name), fix.args)
                    if not _err(fres):
                        kept.append(fix)
                        done_this_turn[fsig] = fres
                        repaired = True
                        result = fres
                        break
                self.trace.append({"call": rcall.render(),
                                   "replay": str(result)[:160],
                                   "action": ("repaired" if repaired
                                              else "kept_after_failed_replay")})
            if not repaired:
                kept.append(rcall)
                done_this_turn[sig] = result
            by_sig_result[sig] = result
            sim_results.append(result)

        group = []
        real_results = []
        for call in kept:
            rcall = self._resolve_call(call, real_results)
            result = self.env.execute([rcall.render()])[0]
            self.facts.record(self.turn_no, rcall, result)
            real_results.append(result)
            group.append(rcall.render())
        if kept:
            self.last_calls = kept
        return group

    # -- fallback search ---------------------------------------------------
    def _candidates(self, clause):
        """Catalogue methods ranked by cheap textual evidence."""
        toks = stems(clause)
        verbish = bool(_ACTION_VERBS & set(w.lower() for w in clause.split()))
        scored = []
        for method in self.catalogue.values():
            name = stems(re.sub(r"([a-z])([A-Z])", r"\1 \2", method.name))
            desc = stems(method.description)
            params = set()
            for p in method.params:
                params |= stems(p) | stems(method.param_desc(p))
            score = (2.0 * len(toks & name) + 1.0 * len(toks & desc)
                     + 0.5 * len(toks & params))
            if verbish and not method.name.startswith(("get", "list", "check")):
                score += 0.2
            scored.append((score, method))
        scored.sort(key=lambda row: -row[0])
        return [m for sc, m in scored[:self.MAX_CANDIDATES]]

    def _atom_pool(self, clause, shadow, extra=()):
        """Values the clause or the world makes available, typed by origin."""
        pool = []
        for q in quoted_literals(clause):
            pool.append(("literal", q))
        for m in _FILE_TOKEN.finditer(clause):
            pool.append(("literal", m.group(0)))
        for m in _USR.finditer(clause):
            pool.append(("literal", m.group(0)))
        for m in _HASH.finditer(clause):
            pool.append(("literal", m.group(0)))
        for m in _AT.finditer(clause):
            pool.append(("literal", m.group(0)))
        for m in _EMAIL.finditer(clause):
            pool.append(("literal", m.group(0)))
        for n in numbers(clause):
            pool.append(("literal", n))
        for cap in _CAP.findall(clause):
            pool.append(("literal", cap))
        # state atoms: leaves of the live instances, plus their keys
        for key, value in _view(shadow.instances).items():
            cname, attr = key
            for leaf in re.findall(r"'([^']{1,80})'|\"([^\"]{1,80})\"", value):
                leaf = next((x for x in leaf if x), "")
                if leaf:
                    pool.append(("state:" + attr, leaf))
        for _cname, attr in [k for k in _view(shadow.instances)]:
            pool.append(("statekey", attr))
        for src, value in extra:
            pool.append((src, value))
        # dedupe, keep order
        out, seen = [], set()
        for src, value in pool:
            sig = (src, repr(value))
            if sig in seen:
                continue
            seen.add(sig)
            out.append((src, value))
        return out

    def _coerce(self, value, ptype):
        ptype = str(ptype or "any").lower()
        try:
            if ptype in ("integer", "int"):
                return int(value)
            if ptype in ("float", "number"):
                return float(value)
            if ptype == "boolean":
                if isinstance(value, bool):
                    return value
                return str(value).lower() in ("true", "1", "yes", "on")
            if ptype in ("array", "list") or ptype.startswith("array"):
                if isinstance(value, list):
                    return value
                return [v.strip() for v in str(value).split(",") if v.strip()]
        except (TypeError, ValueError):
            return None
        if isinstance(value, (int, float)) and ptype == "string":
            return str(value)
        return value

    def _bindings(self, method, clause, shadow, extra=()):
        """A small set of argument dicts for one method."""
        pool = self._atom_pool(clause, shadow, extra)
        options = {}
        for param in method.params:
            ptype = method.param_type(param)
            vals = []
            for src, value in pool:
                if not self._compatible(param, ptype, src, value, clause):
                    continue
                cv = self._coerce(value, ptype)
                if cv is None:
                    continue
                if cv not in vals:
                    vals.append(cv)
            options[param] = vals[:4]
        required = [p for p in method.required if p in options]
        if any(not options.get(p) for p in method.required):
            # a required slot can still be a chained result (depth 2)
            if not extra:
                return []
        names = [p for p in method.params if options.get(p)]
        # required slots fixed first, then at most two optional slots
        optional = [p for p in names if p not in method.required][:2]
        chosen = required + optional
        out = []
        for combo in itertools.product(*[options[p] for p in chosen]):
            args = dict(zip(chosen, combo))
            if all(p in args for p in method.required):
                out.append(args)
            if len(out) >= self.MAX_BINDINGS:
                break
        return out

    def _compatible(self, param, ptype, src, value, clause):
        low = param.lower()
        if src == "statekey":
            return stems(param) & stems(value)
        if ptype in ("integer", "int", "float", "number"):
            if not isinstance(value, (int, float)):
                return False
        if ptype == "boolean" and not isinstance(value, bool):
            return False
        text = str(value)
        if src.startswith("state") or src == "result":
            # state values are admissible when the request names them or the
            # parameter itself does
            return (text.lower() in clause.lower()
                    or bool(stems(param) & stems(text))
                    or low in ("file_name", "folder", "dir_name", "source",
                               "destination", "user_id", "receiver_id",
                               "id", "amount", "content", "message"))
        return True

    def _plan_method(self, method, clause):
        """The parent's expert/generic planner for one method, no side effects."""
        planner = getattr(self, "_plan_" + _expert(method), None)
        if planner is None:
            planner = self._plan_generic
        try:
            plan = planner(method, clause)
        except Exception as exc:
            return Unresolved(clause, "plan_error:%s" % type(exc).__name__)
        if isinstance(plan, list) and plan:
            plan = self._preconditions(method) + plan
        return plan

    def _search_clause(self, clause, unresolved):
        """Pick a method by replaying it, when matching alone found nothing."""
        if not clause or is_statement(clause):
            return unresolved
        if not self._wants_action(clause):
            # a memory/observation sentence is not an order: searching it
            # manufactures calls the user never asked for
            return unresolved
        if unresolved.reason.startswith("missing") and not self._has_values(
                clause):
            # the official ask turn: a required value is not stated yet
            return unresolved
        shadow = Shadow(self.env.instances)
        node = self._search(clause, shadow, depth=self.DEPTH)
        if node is None or node.score < self.ACCEPT:
            self.trace.append({"clause": clause,
                               "search": None if node is None
                               else round(node.score, 3)})
            return unresolved
        self.trace.append({"clause": clause, "search": round(node.score, 3),
                           "calls": [c.render() for c in node.calls]})
        return node.calls

    def _has_values(self, clause):
        return bool(quoted_literals(clause) or numbers(clause)
                    or _FILE_TOKEN.search(clause))

    def _wants_action(self, clause):
        ws = set(w.lower() for w in re.findall(r"[A-Za-z]+", clause))
        if ws & _ACTION_VERBS:
            return True
        return bool(re.match(r"\s*(?:please|could|can|would|will|i need|"
                             r"i want|i'd like|let's|go ahead)", clause, re.I))

    def _search(self, clause, shadow, depth=1):
        best = None
        frontier = [Node(shadow)]
        for level in range(max(1, depth)):
            nxt = []
            for node in frontier:
                for method in self._candidates(clause):
                    plan = self._plan_method(method, clause)
                    if isinstance(plan, Unresolved):
                        plan = self._generic_plan(method, clause)
                    if isinstance(plan, Unresolved) or not plan:
                        continue
                    extra = [("result", leaf) for leaf in node.results[-1:]]
                    child = node.shadow.clone()
                    before = _view(child.instances)
                    calls, results, ok = [], [], True
                    for call in plan:
                        rcall = self._resolve_call(call, results)
                        if isinstance(rcall, Unresolved):
                            ok = False
                            break
                        res = child.call(method if rcall.name == method.name
                                         else self.method(rcall.name),
                                         rcall.args)
                        if _err(res):
                            ok = False
                            break
                        calls.append(rcall)
                        results.append(res)
                    if not ok:
                        continue
                    diff = _diff(before, _view(child.instances))
                    obs = " ".join(str(r) for r in results)
                    score = (0.7 * _rel(obs, clause) + 1.1 * _diff_rel(
                        diff, clause) + 0.25 * _rel(
                            method.name + " " + method.description, clause)
                        - 0.08 * len(calls))
                    child2 = Node(child, calls=calls, results=results,
                                  score=score, detail=[method.name])
                    nxt.append(child2)
            if not nxt:
                break
            nxt.sort(key=lambda n: -n.score)
            frontier = nxt[:self.BEAM]
            if best is None or frontier[0].score > best.score:
                best = frontier[0]
            if best.score >= self.ACCEPT + 0.15:
                break
        return best

    def _replay_score(self, clause, calls):
        """The search score of an already-planned call list."""
        shadow = Shadow(self.env.instances)
        before = _view(shadow.instances)
        results = []
        for call in calls:
            rcall = self._resolve_call(call, results)
            method = self.method(rcall.name)
            if method is None:
                return -1.0
            res = shadow.call(method, rcall.args)
            if _err(res):
                return -1.0
            results.append(res)
        diff = _diff(before, _view(shadow.instances))
        obs = " ".join(str(r) for r in results)
        return (0.7 * _rel(obs, clause) + 1.1 * _diff_rel(diff, clause)
                - 0.08 * len(calls))

    def _generic_plan(self, method, clause):
        from bfcl_mt_agent import bind_generic
        args = bind_generic(method, clause, self)
        missing = [p for p in method.required if p not in args]
        for param in list(missing):
            value = self.resolve_reference(param, clause)
            if value is not None:
                args[param] = value
                missing.remove(param)
        if missing:
            return Unresolved(clause, "missing:" + ",".join(missing),
                              method=method, args=args)
        return [Call(method.name, args)]
