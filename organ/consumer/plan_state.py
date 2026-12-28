"""Hierarchical, editable plan state for an executing agent.

A plan that is only a list of steps and a log of results cannot say three
things an agent needs: which subtask a result belongs to, what a later
result *invalidated*, and whether a failure was the plan's fault or the
tool's.  This module is the typed state that can:

``CapabilityIndex``
    The executor's capabilities, organised as a hierarchy (a group such as
    ``filesystem`` containing ``read``/``write``/``list``).  A goal is
    resolved against the capabilities that are *available right now*, so a
    plan never decomposes into a subtask no owner can satisfy and never
    hides a tool that was needed (the tool-awareness failure of flat
    selectors).
``PlanNode`` / ``PlanState``
    An authoritative tree of typed nodes - goal, owner, preconditions,
    postconditions, status, verified value, evidence - with an audit trail.
    A value is *revised*, never overwritten: the old value moves to
    ``revisions`` so a later reader can see what was believed and why it
    changed.
``PlanState.decompose``
    Splits a node along capability boundaries, and only when no single
    available capability can satisfy its postconditions (the over-
    decomposition gate).  Each child is owned by an available capability.
``PlanState.replan``
    Rebuilds a failed subtree from verified facts instead of appending a
    retry.  It is gated on a *verified* contradiction, not on low confidence.
``PlanState.reflect``
    A typed reflection record (diagnosis, error kind, responsible node,
    admissible repairs) triggered only by a verified failure, capped, and
    requiring a new fact or a changed plan before the node continues.
``PlanState.credit``
    Attributes a failure to plan / execution / environment before anything
    is written to memory, and ``remember_*`` keeps verified facts durable
    while abstractions stay scoped to the task that synthesised them
    (anti-persistence: a plausible rule must not outlive its evidence).
``PlanState.working_set`` / ``diff``
    Render only the active node, its dependency values and the last k raw
    observations - never the whole ledger - and report the changes since a
    revision stamp so a small model reads the affected span, not the log.

The module is deterministic, stdlib-only, and knows nothing about a
benchmark, a dataset or a model: a caller supplies capabilities, checks and
rewards, and the state machine supplies the discipline.
"""
from core_py.loud import fell_back as _fell_back
import copy
import json

SCHEMA = 1

#: Node lifecycle.  ``superseded`` is terminal and only reached through
#: ``replan``: the node is kept for audit, never executed again.
STATUSES = ("pending", "active", "done", "failed", "blocked", "superseded")

#: Failure attribution used by ``credit``.  A plan error means the step was
#: wrong (missing operand, unverified precondition); an execution error means
#: the plan was right and the owner returned something else; an environment
#: error means neither the plan nor the owner could have known.
CREDIT_KINDS = ("plan", "execution", "environment")

#: Memory record classes.  ``fact`` is durable and verified; ``abstraction``
#: is a rule synthesised for the current task and expires with it.
MEMORY_KINDS = ("fact", "abstraction")

#: Fields every serialized node carries.
NODE_FIELDS = ("id", "goal", "owner", "op", "args", "preconditions",
               "postconditions", "status", "value", "evidence", "parent",
               "children", "depends_on", "depth", "attempts", "revision",
               "revisions", "observations", "reflect", "failure_kind",
               "reason", "check", "created_rev", "updated_rev")


#: Function words carry no capability signal; a standard IR stoplist, not a
#: domain vocabulary.  They are dropped from matching only - every token is
#: still kept in the records and the rendered text.
_STOP = frozenset((
    "the", "a", "an", "of", "to", "for", "in", "on", "with", "and", "or",
    "it", "its", "is", "are", "be", "was", "were", "do", "does", "did", "my",
    "me", "i", "you", "we", "they", "he", "she", "this", "that", "these",
    "those", "from", "by", "as", "at", "into", "over", "under", "about"))


def _tokens(text):
    """Lower-case alphanumeric tokens; the only matching primitive used."""
    out, cur = [], []
    for ch in str(text or "").lower():
        if ch.isalnum():
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    return out


class Capability:
    """One thing an executor can do, and the effects it can establish.

    ``provides`` and ``requires`` are effect tags, not prose: a capability
    that computes a day count provides ``day_count`` and requires two
    ``date`` values.  ``group`` is its place in the capability hierarchy.
    """

    def __init__(self, name, group=None, provides=(), requires=(), ops=(),
                 cost=1.0, description=""):
        self.name = str(name)
        self.group = str(group or "")
        self.provides = tuple(dict.fromkeys(str(x) for x in provides))
        self.requires = tuple(dict.fromkeys(str(x) for x in requires))
        self.ops = tuple(str(x) for x in ops)
        self.cost = float(cost)
        self.description = str(description or "")

    def matches(self, op=None, goal="", idf=None):
        """Relevance score of this capability to an op/goal, 0 when none.

        The op is a hard signal (a capability that declares no ops is a
        general one and still matches), the goal contributes token overlap
        so two capabilities for the same op are ordered by what was asked.
        With ``idf`` (term -> document frequency over the index) a shared
        word such as "the" or "directory" counts less than the distinctive
        verb that separates two capabilities of the same group.
        """
        score = 0.0
        if op is not None:
            if self.ops and str(op) not in self.ops:
                return 0.0
            if str(op) in self.ops:
                score += 2.0
        words = set(_tokens(goal)) - _STOP
        own = set(_tokens(" ".join((self.name, self.group,
                                    self.description)))) - _STOP
        if words and own:
            shared = words & own
            if idf:
                def _w(tok):
                    return 1.0 / (1.0 + idf.get(tok, 0))
                total = sum(_w(t) for t in words)
                score += (sum(_w(t) for t in shared) / total) if total else 0.0
            else:
                score += len(shared) / float(len(words))
        if not self.ops and op is None and not words:
            score += 0.1
        return score

    def to_dict(self):
        return {"name": self.name, "group": self.group,
                "provides": list(self.provides),
                "requires": list(self.requires), "ops": list(self.ops),
                "cost": self.cost, "description": self.description}

    @classmethod
    def from_dict(cls, data):
        return cls(data.get("name"), group=data.get("group"),
                   provides=data.get("provides") or [],
                   requires=data.get("requires") or [],
                   ops=data.get("ops") or [], cost=data.get("cost") or 1.0,
                   description=data.get("description") or "")


class CapabilityIndex:
    """The capability hierarchy an executor currently offers.

    Two views matter during a plan: the *level* (which capabilities belong
    to the group the active subtask is in) and the *available* set (what the
    host actually exposed this turn).  ``resolve`` intersects them, so a
    planned child is always owned by something that can run, and a missing
    capability is named instead of being silently skipped.
    """

    def __init__(self, capabilities=None):
        self._caps = {}
        self._df = None
        for cap in capabilities or []:
            self.add(cap)

    def add(self, cap):
        if not isinstance(cap, Capability):
            cap = Capability.from_dict(cap)
        self._caps[cap.name] = cap
        self._df = None
        return cap

    def _idf(self):
        """Term -> number of capabilities whose text contains it."""
        if self._df is None:
            df = {}
            for cap in self._caps.values():
                for tok in set(_tokens(" ".join((cap.name, cap.group,
                                                 cap.description)))):
                    df[tok] = df.get(tok, 0) + 1
            self._df = df
        return self._df

    def get(self, name):
        return self._caps.get(name)

    def names(self):
        return sorted(self._caps)

    def groups(self):
        out = {}
        for name in sorted(self._caps):
            out.setdefault(self._caps[name].group, []).append(name)
        return out

    def level(self, group=None):
        """Capabilities of one group (all groups when group is None)."""
        if group is None:
            return [self._caps[n] for n in sorted(self._caps)]
        return [self._caps[n] for n in sorted(self._caps)
                if self._caps[n].group == group]

    def resolve(self, op=None, goal="", offered=None):
        """[(score, capability)] best first, filtered to what is offered.

        ``offered`` is an iterable of capability names available now; None
        means everything in the index.  A non-matching capability is
        dropped, so an empty list is a real answer: nothing available can
        do this, and the caller must decompose or block.
        """
        allowed = None if offered is None else {str(x) for x in offered}
        idf = self._idf()
        out = []
        for name in sorted(self._caps):
            if allowed is not None and name not in allowed:
                continue
            cap = self._caps[name]
            score = cap.matches(op=op, goal=goal, idf=idf)
            if score > 0:
                out.append((score, cap))
        out.sort(key=lambda pair: (-pair[0], pair[1].name))
        return out

    def can_satisfy(self, effects, offered=None):
        """One capability that provides every effect tag, or None.

        This is the decomposition gate: when one available capability can
        establish all the effects, splitting the node adds calls without
        adding capability.
        """
        effects = [str(e) for e in (effects or []) if e]
        if not effects:
            return None
        allowed = None if offered is None else {str(x) for x in offered}
        for name in sorted(self._caps):
            if allowed is not None and name not in allowed:
                continue
            cap = self._caps[name]
            if all(e in cap.provides for e in effects):
                return cap
        return None

    def providers(self, effect, offered=None):
        """Capabilities that provide one effect, best first."""
        allowed = None if offered is None else {str(x) for x in offered}
        out = []
        for name in sorted(self._caps):
            if allowed is not None and name not in allowed:
                continue
            cap = self._caps[name]
            if str(effect) in cap.provides:
                out.append(cap)
        return out

    def to_dict(self):
        return {"capabilities": [self._caps[n].to_dict()
                                 for n in sorted(self._caps)]}

    @classmethod
    def from_dict(cls, data):
        caps = (data or {}).get("capabilities") or []
        return cls([Capability.from_dict(c) for c in caps])


class PlanNode:
    """One subtask of a plan: what it must establish, who can, what it has.

    The fields are the contract a planner and an executor share:

    ``goal``          what the subtask is for, in words.
    ``owner``         the capability (organ/tool/op) responsible for it.
    ``preconditions`` effect tags that must hold before it may run.
    ``postconditions`` effect tags it must establish to be done.
    ``status``        one of :data:`STATUSES`.
    ``value``         the latest verified result - the only value a reader
                      sees.
    ``evidence``      opaque evidence handles supporting ``value``.
    ``depends_on``    node ids consumed by this node.
    ``revisions``     superseded (value, reason, evidence, rev) records.
    ``observations``  (status, value, reason, complete) in arrival order.
    ``reflect``       typed reflection records for this node.
    """

    def __init__(self, nid, goal="", owner=None, op=None, args=None,
                 preconditions=None, postconditions=None, parent=None,
                 depends_on=None, depth=0, check=None):
        self.id = str(nid)
        self.goal = str(goal or "")
        self.owner = owner
        self.op = op
        self.args = dict(args or {})
        self.preconditions = list(preconditions or [])
        self.postconditions = list(postconditions or [])
        self.status = "pending"
        self.value = None
        self.evidence = []
        self.parent = parent
        self.children = []
        self.depends_on = [str(d) for d in (depends_on or [])]
        self.depth = int(depth)
        self.attempts = 0
        self.revision = 0
        self.revisions = []
        self.observations = []
        self.reflect = []
        self.failure_kind = None
        self.reason = None
        self.check = check
        self.created_rev = 0
        self.updated_rev = 0
        #: Set by ``replan``: the superseded node this one replaces.
        self.replanned_from = None
        #: Budget units charged to this node.
        self.spent = 0

    # -- derived -------------------------------------------------------
    @property
    def terminal(self):
        return self.status in ("done", "failed", "blocked", "superseded")

    @property
    def verified(self):
        return self.status == "done" and self.value is not None

    def current(self):
        """The value a reader may act on: never a superseded one."""
        return self.value

    def blockers(self, state):
        """Dependency ids that are not done yet."""
        return [d for d in self.depends_on
                if d in state.nodes and state.nodes[d].status != "done"]

    def to_dict(self):
        out = {f: getattr(self, f) for f in NODE_FIELDS}
        out["replanned_from"] = self.replanned_from
        out["spent"] = self.spent
        return copy.deepcopy(out)

    @classmethod
    def from_dict(cls, data):
        node = cls(data.get("id"), goal=data.get("goal"),
                   owner=data.get("owner"), op=data.get("op"),
                   args=data.get("args") or {},
                   preconditions=data.get("preconditions") or [],
                   postconditions=data.get("postconditions") or [],
                   parent=data.get("parent"),
                   depends_on=data.get("depends_on") or [],
                   depth=data.get("depth") or 0,
                   check=data.get("check"))
        for field in NODE_FIELDS:
            if field in data and hasattr(node, field):
                setattr(node, field, copy.deepcopy(data[field]))
        node.replanned_from = data.get("replanned_from")
        node.spent = int(data.get("spent") or 0)
        return node


class PlanState:
    """The authoritative, editable state of one plan execution.

    Construction takes the executor's capabilities and the limits of the
    run; every later operation is a typed transition that records why it
    happened.  ``checks`` maps a postcondition name to a deterministic
    predicate ``fn(value, node) -> bool`` - the only thing that may mark a
    node done, so a model's opinion that it succeeded is never evidence.
    """

    def __init__(self, owner=None, capabilities=None, root_goal="",
                 max_depth=3, max_breadth=4, budget=None,
                 max_reflections=2, stop_floor=0.25, stop_ceiling=0.85,
                 checks=None, task_id=None):
        self.owner = owner or None
        self.capabilities = (capabilities if isinstance(capabilities,
                                                       CapabilityIndex)
                             else CapabilityIndex(capabilities))
        self.max_depth = int(max_depth)
        self.max_breadth = int(max_breadth)
        self.budget = dict(budget) if budget else None
        if self.budget is not None:
            self.budget.setdefault("limit", 0)
            self.budget.setdefault("spent", 0)
            self.budget.setdefault("unit", "calls")
        self.max_reflections = int(max_reflections)
        self.stop_floor = float(stop_floor)
        self.stop_ceiling = float(stop_ceiling)
        self.checks = dict(checks or {})
        self.task_id = task_id or "task"
        self.nodes = {}
        self.order = []
        self.root = None
        self.rev = 0
        self.changes = []
        self.facts = {}
        self.abstractions = {}
        self.ended_tasks = []
        self.stats = {"created": 0, "done": 0, "failed": 0, "blocked": 0,
                      "revised": 0, "replans": 0, "reflections": 0,
                      "credits": {k: 0 for k in CREDIT_KINDS},
                      "facts": 0, "abstractions": 0, "expired": 0,
                      "refused": 0}
        if root_goal or not self.order:
            self.add_node(root_goal or "root")

    # -- bookkeeping ---------------------------------------------------
    def _tick(self):
        self.rev += 1
        return self.rev

    def _change(self, node, field, old, new, reason=""):
        self.changes.append({"rev": self._tick(), "node": node.id,
                             "field": field, "old": _brief(old),
                             "new": _brief(new), "reason": reason})
        node.updated_rev = self.rev

    def node(self, nid):
        return self.nodes.get(str(nid))

    def children(self, nid):
        node = self.node(nid)
        return [self.nodes[c] for c in (node.children if node else [])
                if c in self.nodes]

    def leaves(self):
        return [self.nodes[n] for n in self.order if not self.nodes[n].children]

    def offered(self):
        """Capability names available to this state (tool awareness)."""
        return set(self.capabilities.names())

    # -- construction --------------------------------------------------
    def add_node(self, goal, op=None, args=None, parent=None,
                 depends_on=None, preconditions=None, postconditions=None,
                 owner=None, check=None, offered=None, scan_args=True):
        """Create a node under ``parent`` (or as the root) and return its id.

        Enforces the tree limits and capability alignment: when an owner is
        not named, the best available capability for the op/goal owns the
        node; when none is available the node is created *blocked* with the
        missing capability named, which the caller can surface as a question
        instead of executing a subtask nobody can do.
        """
        parent_id = str(parent) if parent is not None else None
        if parent_id is not None and parent_id not in self.nodes:
            raise ValueError("unknown parent %r" % (parent_id,))
        depth = (self.nodes[parent_id].depth + 1) if parent_id else 0
        if depth > self.max_depth:
            raise ValueError("plan depth %d exceeds cap %d"
                             % (depth, self.max_depth))
        if parent_id is not None and len(self.nodes[parent_id].children) >= self.max_breadth:
            raise ValueError("plan breadth exceeds cap %d" % self.max_breadth)
        deps = [str(d) for d in (depends_on or [])]
        if scan_args:
            for value in (args or {}).values():
                if isinstance(value, str) and value.startswith("$"):
                    ref = value[1:]
                    if ref not in deps:
                        deps.append(ref)
        for dep in deps:
            if dep not in self.nodes:
                raise ValueError("dependency %r is not a node" % (dep,))
        if owner is None:
            ranked = self.capabilities.resolve(op=op, goal=goal,
                                               offered=offered)
            owner = ranked[0][1].name if ranked else None
        nid = "%s%d" % ("n" if parent_id is None else parent_id + ".", 
                        len(self.order) + 1 if parent_id is None
                        else len(self.nodes[parent_id].children) + 1)
        while nid in self.nodes:                       # ids stay unique
            nid += "'"
        node = PlanNode(nid, goal=goal, owner=owner, op=op, args=args,
                        preconditions=preconditions,
                        postconditions=postconditions, parent=parent_id,
                        depends_on=deps, depth=depth, check=check)
        if parent_id is None and self.root is None:
            self.root = nid
        elif parent_id is None:
            raise ValueError("a plan has one root")
        else:
            self.nodes[parent_id].children.append(nid)
        missing = self._missing_capabilities(node, offered)
        if missing:
            node.status = "blocked"
            node.reason = "no available capability provides " + ",".join(missing)
        node.created_rev = node.updated_rev = self._tick()
        self.nodes[nid] = node
        self.order.append(nid)
        self.stats["created"] += 1
        self.changes.append({"rev": self.rev, "node": nid, "field": "created",
                             "old": None, "new": _brief(goal),
                             "reason": "capability %s" % (owner,)})
        return nid

    def _missing_capabilities(self, node, offered=None):
        if not node.postconditions:
            return []
        if not self.capabilities.names():
            return []                     # no index: nothing to align against
        have = set()
        for _score, cap in self.capabilities.resolve(op=node.op,
                                                     goal=node.goal,
                                                     offered=offered):
            have.update(cap.provides)
        if node.owner and self.capabilities.get(node.owner):
            have.update(self.capabilities.get(node.owner).provides)
        return [e for e in node.postconditions if e not in have]

    def decompose(self, nid, specs, offered=None):
        """Split a node into capability-aligned children; [] when refused.

        Refused when the node is terminal, when one available capability can
        already establish all its postconditions (the over-decomposition
        gate), or when a spec names no available owner.  Each spec is a dict
        with ``goal`` and optionally ``op``, ``owner``, ``args``,
        ``depends_on`` (sibling spec ids), ``preconditions``,
        ``postconditions``, ``check``.  Returns the child ids.
        """
        node = self.node(nid)
        if node is None or node.status in ("done", "superseded"):
            return []
        single = self.capabilities.can_satisfy(node.postconditions,
                                               offered=offered)
        if single is not None:
            node.reason = ("single capability %s satisfies the postcondition; "
                           "not decomposing" % single.name)
            return []
        if len(specs) > self.max_breadth:
            raise ValueError("decomposition of %d exceeds breadth cap %d"
                             % (len(specs), self.max_breadth))
        if node.depth + 1 > self.max_depth:
            return []
        made = {}
        for i, spec in enumerate(specs):
            key = str(spec.get("id") or ("s%d" % (i + 1)))
            deps = []
            for d in spec.get("depends_on") or []:
                if str(d) in made:
                    deps.append(made[str(d)])
                elif str(d) in self.nodes:
                    deps.append(str(d))
            owner = spec.get("owner")
            if owner is not None and offered is not None and owner not in set(offered):
                owner = None
            cid = self.add_node(
                spec.get("goal") or key, op=spec.get("op"),
                args=spec.get("args"), parent=nid, depends_on=deps,
                preconditions=spec.get("preconditions"),
                postconditions=spec.get("postconditions"), owner=owner,
                check=spec.get("check"), offered=offered)
            made[key] = cid
        if not made:
            return []
        node.status = "active"
        self._change(node, "status", "pending", "active",
                     "decomposed into %d" % len(made))
        return [made[k] for k in made]

    def auto_decompose(self, nid, offered=None):
        """Decompose from the capability index alone; [] when it cannot.

        Effects the node must establish become children; a capability's
        ``requires`` tags become dependencies between those children, and an
        effect no available capability provides becomes a blocked child that
        names the gap.  This is the general form of the planner: it has no
        knowledge beyond the declared capabilities.
        """
        node = self.node(nid)
        if node is None:
            return []
        effects = list(node.postconditions)
        if not effects:
            return []
        if self.capabilities.can_satisfy(effects, offered=offered):
            return []
        specs = []
        by_effect = {}
        for effect in effects[:self.max_breadth]:
            providers = self.capabilities.providers(effect, offered=offered)
            cap = providers[0] if providers else None
            spec = {"id": effect,
                    "goal": "%s via %s" % (effect, cap.name if cap else "?"),
                    "owner": cap.name if cap else None,
                    "postconditions": [effect]}
            if cap is not None:
                spec["depends_on"] = [r for r in cap.requires
                                      if r in effects and r != effect]
            by_effect[effect] = spec
            specs.append(spec)
        if not specs:
            return []
        return self.decompose(nid, specs, offered=offered)

    # -- execution -----------------------------------------------------
    def ready(self):
        """Pending nodes whose dependencies are all done, in plan order."""
        return [self.nodes[n] for n in self.order
                if self.nodes[n].status == "pending"
                and not self.nodes[n].blockers(self)]

    def activate(self, nid):
        node = self.node(nid)
        if node is None or node.status != "pending":
            return False
        missing = node.blockers(self)
        if missing:
            node.reason = "waiting on " + ",".join(missing)
            return False
        self._change(node, "status", "pending", "active", "ready")
        node.status = "active"
        return True

    def observe(self, nid, status, value=None, evidence=None, complete=True,
                reason=None):
        """Record one execution result and advance the node.

        ``status`` is the executor's word (found/missing/error/budget/...).
        A node becomes ``done`` only when the result is complete AND its
        named postcondition check accepts the value.  An incomplete result
        keeps the node active (there may be more evidence); a failed check
        or a failed status moves it to ``failed`` with a credited failure
        kind.  Returns the resulting node status.
        """
        node = self.node(nid)
        if node is None:
            return None
        node.attempts += 1
        node.observations.append({"status": status, "value": _brief(value),
                                  "reason": reason, "complete": bool(complete),
                                  "rev": self._tick()})
        ok_status = str(status) in ("found", "done", "ok")
        if ok_status and complete:
            check = node.check
            passed = True
            if check is not None:
                fn = self.checks.get(check) if isinstance(check, str) else check
                if fn is not None:
                    try:
                        passed = bool(fn(value, node))
                    except Exception as exc:      # a check that raises is a no
                        _fell_back()
                        node.observations[-1]["check_error"] = repr(exc)
                        passed = False
                else:
                    node.observations[-1]["check_error"] = (
                        "unknown check %r" % (check,))
                    passed = False
            if passed:
                old = node.value
                node.value = value
                node.evidence = list(evidence or [])
                node.status = "done"
                node.reason = reason
                self.stats["done"] += 1
                self._change(node, "value", old, value, "verified")
                self._change(node, "status", "active", "done", reason or "")
                self._propagate(node)
                return node.status
            node.reason = "postcondition %r rejected %r" % (check, _brief(value))
            self._fail(node, "execution" if ok_status else "plan",
                       node.reason)
            return node.status
        if ok_status and not complete:
            node.status = "active"
            node.reason = reason or "incomplete result"
            self._change(node, "status", "active", "active", node.reason)
            return node.status
        if str(status) == "budget":
            kind = "environment"
        elif str(status) == "error":
            kind = "environment"
        elif str(status) == "conflict":
            kind = "plan"
        else:
            kind = "plan"
        self._fail(node, kind, reason or str(status))
        return node.status

    def _fail(self, node, kind, reason):
        node.status = "failed"
        node.failure_kind = kind
        node.reason = reason
        self.stats["failed"] += 1
        self.stats["credits"][kind] += 1
        self._change(node, "status", "active", "failed", "%s: %s" % (kind, reason))

    def block(self, nid, reason):
        node = self.node(nid)
        if node is None or node.terminal:
            return False
        old = node.status
        node.status = "blocked"
        node.reason = reason
        self.stats["blocked"] += 1
        self._change(node, "status", old, "blocked", reason)
        return True

    def _propagate(self, node):
        """AND semantics: a parent completes when all its children do."""
        parent = self.node(node.parent) if node.parent else None
        while parent is not None and parent.children:
            kids = [self.nodes[c] for c in parent.children
                    if c in self.nodes]
            if not kids or any(k.status != "done" for k in kids):
                break
            covered = set()
            for kid in kids:
                covered.update(kid.postconditions)
            if parent.postconditions and not set(parent.postconditions) <= covered:
                parent.reason = ("children do not cover " +
                                 ",".join(sorted(set(parent.postconditions)
                                                 - covered)))
                break
            if parent.status in ("done", "superseded"):
                break
            parent.status = "done"
            parent.reason = "all %d children verified" % len(kids)
            if parent.value is None:
                parent.value = kids[-1].value
                parent.evidence = [e for k in kids for e in k.evidence]
            self.stats["done"] += 1
            self._change(parent, "status", "active", "done", parent.reason)
            node = parent
            parent = self.node(parent.parent) if parent.parent else None

    def revise(self, nid, value, reason, evidence=None):
        """Supersede a node's value with a better one, keeping the old.

        Used when later evidence contradicts an earlier result.  The old
        value moves to ``revisions`` and is never rendered again; the node
        stays done (the new value must still pass the same check).
        """
        node = self.node(nid)
        if node is None:
            return False
        if node.value is None:
            return False
        check = node.check
        if check is not None:
            fn = self.checks.get(check) if isinstance(check, str) else check
            if fn is not None and not fn(value, node):
                return False
        node.revisions.append({"value": node.value, "reason": reason,
                               "evidence": list(node.evidence),
                               "rev": self.rev})
        node.revision += 1
        old = node.value
        node.value = value
        node.evidence = list(evidence or [])
        self.stats["revised"] += 1
        self._change(node, "value", old, value, "revise: " + str(reason))
        return True

    def replan(self, nid, reason, repairs=None, offered=None):
        """Replace a failed node with a revised one; returns the new id.

        Only a *verified* contradiction may trigger a replan: the node must
        be failed/blocked (a check or the executor rejected it), never merely
        low-confidence.  ``repairs`` is a dict of changed args/owner/
        postconditions applied to the replacement, so the retry is a
        different attempt, not a replay.  The old node becomes superseded
        and keeps its subtree for audit; done descendants remain in the
        state (and in memory) as verified facts.
        """
        node = self.node(nid)
        if node is None:
            return None
        if node.status not in ("failed", "blocked"):
            raise ValueError("replan needs a verified failure, node is %s"
                             % node.status)
        if self.budget is not None and self.budget.get("limit") and \
                self.budget.get("spent", 0) >= self.budget["limit"]:
            node.reason = "replan refused: budget exhausted"
            return None
        repairs = dict(repairs or {})
        parent = node.parent
        try:
            nid2 = self.add_node(
                goal=repairs.get("goal", node.goal),
                op=repairs.get("op", node.op),
                args=repairs.get("args", node.args),
                parent=parent, depends_on=repairs.get("depends_on",
                                                     node.depends_on),
                preconditions=repairs.get("preconditions",
                                          node.preconditions),
                postconditions=repairs.get("postconditions",
                                           node.postconditions),
                owner=repairs.get("owner", node.owner),
                check=repairs.get("check", node.check), offered=offered)
        except ValueError as exc:      # no room in the tree: keep the failure
            node.reason = "replan refused: %s" % (exc,)
            return None
        node.status = "superseded"
        node.reason = "replanned: " + str(reason)
        self._change(node, "status", "failed", "superseded", reason)
        if self.budget is not None:
            self.budget["spent"] = self.budget.get("spent", 0) + 1
        new = self.nodes[nid2]
        new.replanned_from = nid
        new.revision = node.revision + 1
        self.stats["replans"] += 1
        self._change(new, "replanned_from", None, nid, reason)
        return nid2

    # -- reflection ----------------------------------------------------
    def reflect(self, nid, diagnosis, repairs=None, cost=1):
        """Record a typed reflection on a verified failure; None if refused.

        Refused without a failure signal (a low confidence is not one),
        when the per-node cap is reached, or when the budget cannot pay.
        The record is ``{diagnosis, error_kind, responsible_node,
        admissible_repairs, expected_cost, rev}`` - a decision the executor
        can act on, not prose.  After a reflection the node continues only
        when a new fact arrived or the plan changed (``can_continue``).
        """
        node = self.node(nid)
        if node is None:
            return None
        if node.status not in ("failed", "blocked") and node.failure_kind is None:
            return None
        if len(node.reflect) >= self.max_reflections:
            return None
        if self.budget is not None and self.budget.get("limit") and \
                self.budget.get("spent", 0) + int(cost) > self.budget["limit"]:
            return None
        if self.budget is not None:
            self.budget["spent"] = self.budget.get("spent", 0) + int(cost)
        rec = {"diagnosis": str(diagnosis),
               "error_kind": node.failure_kind or "plan",
               "responsible_node": nid,
               "admissible_repairs": [str(r) for r in (repairs or [])],
               "expected_cost": int(cost), "rev": self._tick(),
               "requires_change": True}
        node.reflect.append(rec)
        self.stats["reflections"] += 1
        self._change(node, "reflect", None, diagnosis, "reflection")
        return rec

    def can_continue(self, nid):
        """A reflected node continues only after a new fact or plan change."""
        node = self.node(nid)
        if node is None or not node.reflect:
            return True
        last = node.reflect[-1]
        if not last.get("requires_change"):
            return True
        changed = (node.revision > 0
                   or any(c["node"] == nid and c["rev"] > last["rev"]
                          and c["field"] in ("value", "args", "status",
                                             "replanned_from")
                          for c in self.changes))
        fresh = any(c["rev"] > last["rev"] for c in self.changes
                    if c["field"] in ("value", "facts"))
        return bool(changed or fresh)

    # -- memory --------------------------------------------------------
    def credit(self, nid, outcome="failed"):
        """Attribute an outcome before writing memory; returns the kind.

        A failure with an unmet dependency is a *plan* error; one where the
        owner was reached but returned a rejected value or errored is
        *execution*; one caused by retrieval/budget/timeout is
        *environment*.  Success is credited to the verified postcondition and
        writes a fact, never an abstraction.
        """
        node = self.node(nid)
        if node is None:
            return None
        if outcome == "done" and node.verified:
            self.remember_fact(node.id, node.value, node.evidence, node)
            return "execution"
        if node.blockers(self):
            kind = "plan"
        elif node.failure_kind in CREDIT_KINDS:
            kind = node.failure_kind
        elif node.status == "blocked":
            kind = "plan"
        else:
            kind = "execution"
        node.failure_kind = kind
        self.stats["credits"][kind] += 1
        return kind

    def remember_fact(self, key, value, evidence=None, node=None):
        """Write a durable fact; only a verified postcondition may."""
        if node is not None and not node.verified:
            self.stats["refused"] += 1
            return False
        owner = self.owner
        self.facts[str(key)] = {"value": value, "evidence": list(evidence or []),
                                "node": node.id if node else None,
                                "owner": owner, "task": self.task_id,
                                "kind": "fact", "rev": self._tick()}
        self.stats["facts"] += 1
        return True

    def remember_abstraction(self, key, rule, evidence=None, node=None):
        """Write a task-scoped rule; it expires with the task.

        This is the anti-persistence boundary: a synthesis is useful for the
        task that produced its evidence, and reusing it elsewhere is how a
        wrong trajectory propagates.  Facts stay; rules do not.
        """
        self.abstractions[str(key)] = {
            "value": rule, "evidence": list(evidence or []),
            "node": node.id if node else None, "owner": self.owner,
            "task": self.task_id, "kind": "abstraction", "rev": self._tick()}
        self.stats["abstractions"] += 1
        return True

    def recall(self, entity=None, tool=None, node=None):
        """Causal recall: exact keys first, then this task's abstractions."""
        out = []
        for key in (entity, tool, node):
            if key is None:
                continue
            rec = self.facts.get(str(key))
            if rec is not None:
                out.append(dict(rec, key=str(key)))
        for key, rec in sorted(self.abstractions.items()):
            if rec.get("task") != self.task_id:
                continue
            if entity is None and tool is None and node is None:
                out.append(dict(rec, key=key))
                continue
            blob = "%s %s" % (key, _brief(rec.get("value")))
            if any(str(x) and str(x) in blob for x in (entity, tool, node)):
                out.append(dict(rec, key=key))
        return out

    def end_task(self):
        """Expire every abstraction of this task; facts are kept."""
        n = len(self.abstractions)
        self.abstractions = {}
        self.stats["expired"] += n
        self.ended_tasks.append(self.task_id)
        return n

    def pollution(self):
        """What memory currently holds, by kind and scope."""
        return {"facts": len(self.facts),
                "abstractions": len(self.abstractions),
                "abstraction_tasks": sorted({r.get("task") for r in
                                             self.abstractions.values()}),
                "task": self.task_id,
                "unverified_facts": sum(1 for r in self.facts.values()
                                        if not r.get("evidence")),
                "expired": self.stats["expired"]}

    # -- budget and stopping ------------------------------------------
    def spend(self, nid=None, amount=1):
        """Charge the run budget; False when it is exhausted."""
        if self.budget is None or not self.budget.get("limit"):
            if nid is not None and nid in self.nodes:
                self.nodes[nid].spent += int(amount)
            return True
        if self.budget.get("spent", 0) + int(amount) > self.budget["limit"]:
            return False
        self.budget["spent"] = self.budget.get("spent", 0) + int(amount)
        if nid is not None and nid in self.nodes:
            self.nodes[nid].spent += int(amount)
        return True

    def remaining(self):
        if self.budget is None or not self.budget.get("limit"):
            return None
        return max(0, self.budget["limit"] - self.budget.get("spent", 0))

    def progress(self):
        leaves = self.leaves()
        if not leaves and self.root and self.root in self.nodes:
            leaves = [self.nodes[self.root]]
        total = len(leaves)
        done = sum(1 for n in leaves if n.status == "done")
        return {"nodes": len(self.nodes), "leaves": total, "done": done,
                "ratio": (done / float(total)) if total else 0.0}

    def success_estimate(self):
        """Share of leaf postconditions verified (a conservative progress)."""
        return self.progress()["ratio"]

    def stop(self):
        """The stopping decision under the current state and budget.

        Two thresholds: a high one for "the goal is established" and a low
        one for "this plan cannot establish it".  Between them the plan
        continues (or replans).  A budget stop is named, never silent.
        """
        if self.root is not None and self.nodes[self.root].status == "done":
            return {"action": "done", "reason": "root postcondition verified"}
        if self.rev and self.root is not None and \
                self.nodes[self.root].status == "superseded":
            return {"action": "replan", "reason": "root was superseded"}
        if self.remaining() == 0:
            return {"action": "exhausted", "reason": "budget spent",
                    "budget": dict(self.budget or {})}
        ready = [n for n in self.ready()
                 if n.id != self.root or not n.children]
        failed = [n for n in self.nodes.values() if n.status == "failed"]
        if ready:
            return {"action": "continue", "reason": "%d ready" % len(ready)}
        if failed:
            return {"action": "replan",
                    "reason": "failed without a ready repair: " +
                              ",".join(n.id for n in failed[:3])}
        est = self.success_estimate()
        if est < self.stop_floor:
            return {"action": "blocked",
                    "reason": "success estimate %.2f below floor %.2f"
                              % (est, self.stop_floor)}
        active = [n.id for n in self.nodes.values()
                  if n.status == "active" and n.blockers(self)]
        if active:
            return {"action": "continue", "reason": "active waiting on deps"}
        return {"action": "blocked", "reason": "nothing ready"}

    # -- reading -------------------------------------------------------
    def working_set(self, nid=None, last_k=3, offered=None):
        """The compact view a model should see - not the ledger.

        Only the active node (or the given one), the current values of its
        dependencies, its capability level, the last ``last_k`` raw
        observations, budget and stopping decision.  Superseded values are
        excluded by construction.
        """
        node = self.node(nid) if nid is not None else next(
            (n for n in self.nodes.values() if n.status == "active"),
            self.nodes.get(self.root))
        if node is None:
            return {"active": None, "budget": self.budget, "stop": self.stop()}
        group = (self.capabilities.get(node.owner).group
                 if node.owner and self.capabilities.get(node.owner) else None)
        deps = []
        for dep in node.depends_on:
            d = self.nodes.get(dep)
            if d is not None:
                deps.append({"id": d.id, "status": d.status,
                             "value": _brief(d.current())})
        return {"active": {"id": node.id, "goal": node.goal,
                           "owner": node.owner, "op": node.op,
                           "status": node.status,
                           "preconditions": list(node.preconditions),
                           "postconditions": list(node.postconditions),
                           "attempts": node.attempts,
                           "revision": node.revision},
                "dependencies": deps,
                "capabilities": [c.name for c in
                                 self.capabilities.level(group)
                                 if offered is None or c.name in set(offered)],
                "observations": node.observations[-int(last_k):] if last_k else [],
                "reflections": len(node.reflect),
                "budget": (dict(self.budget) if self.budget else None),
                "remaining": self.remaining(),
                "stop": self.stop()}

    def render(self, nid=None, last_k=3, offered=None):
        """``working_set`` as a few typed lines, for a small model."""
        ws = self.working_set(nid, last_k=last_k, offered=offered)
        act = ws.get("active") or {}
        lines = ["PLAN %s [%s] owner=%s rev=%d" % (
            act.get("id"), act.get("status"), act.get("owner"),
            act.get("revision") or 0)]
        if act.get("goal"):
            lines.append("GOAL %s" % act["goal"])
        if act.get("postconditions"):
            lines.append("POST %s" % ",".join(act["postconditions"]))
        for dep in ws.get("dependencies") or []:
            lines.append("DEP %s=%s" % (dep["id"], _brief(dep.get("value"))))
        for obs in ws.get("observations") or []:
            lines.append("OBS %s %s" % (obs.get("status"),
                                        _brief(obs.get("value"))))
        if ws.get("capabilities"):
            lines.append("CAP %s" % ",".join(ws["capabilities"]))
        stop = ws.get("stop") or {}
        lines.append("STOP %s %s" % (stop.get("action"), stop.get("reason")))
        return "\n".join(lines)

    def diff(self, since=0):
        """Typed changes after a revision stamp (for an editable re-render)."""
        return [dict(c) for c in self.changes if c["rev"] > int(since)]

    def summary(self):
        return {"nodes": len(self.nodes), "rev": self.rev,
                "progress": self.progress(), "stop": self.stop(),
                "credit": dict(self.stats["credits"]),
                "replans": self.stats["replans"],
                "reflections": self.stats["reflections"],
                "revised": self.stats["revised"],
                "memory": self.pollution(),
                "budget": dict(self.budget) if self.budget else None}

    # -- serialization -------------------------------------------------
    def to_dict(self):
        return {"schema": SCHEMA, "owner": self.owner, "task": self.task_id,
                "root": self.root, "order": list(self.order),
                "nodes": [self.nodes[n].to_dict() for n in self.order],
                "capabilities": self.capabilities.to_dict(),
                "max_depth": self.max_depth, "max_breadth": self.max_breadth,
                "budget": self.budget, "max_reflections": self.max_reflections,
                "stop_floor": self.stop_floor,
                "stop_ceiling": self.stop_ceiling,
                "rev": self.rev, "changes": list(self.changes),
                "facts": copy.deepcopy(self.facts),
                "abstractions": copy.deepcopy(self.abstractions),
                "ended_tasks": list(self.ended_tasks),
                "stats": copy.deepcopy(self.stats)}

    @classmethod
    def from_dict(cls, data, checks=None):
        """Load a serialized state; a newer schema is a named error.

        ``checks`` is supplied by the caller because a postcondition
        predicate is code, not data: the state restores the check *name*
        and the caller restores what that name means.
        """
        if data is None:
            return cls(checks=checks)
        if not isinstance(data, dict):
            raise ValueError("plan state is not an object")
        schema = int(data.get("schema") or 1)
        if schema > SCHEMA:
            raise ValueError("plan state schema %d is newer than %d"
                             % (schema, SCHEMA))
        st = cls(owner=data.get("owner"),
                 capabilities=CapabilityIndex.from_dict(
                     data.get("capabilities") or {}),
                 root_goal="", max_depth=data.get("max_depth") or 3,
                 max_breadth=data.get("max_breadth") or 4,
                 budget=data.get("budget"),
                 max_reflections=data.get("max_reflections") or 2,
                 stop_floor=data.get("stop_floor", 0.25),
                 stop_ceiling=data.get("stop_ceiling", 0.85),
                 checks=checks, task_id=data.get("task"))
        st.root = data.get("root")
        st.order = list(data.get("order") or [])
        st.nodes = {}
        for nd in data.get("nodes") or []:
            node = PlanNode.from_dict(nd)
            st.nodes[node.id] = node
        st.rev = int(data.get("rev") or 0)
        st.changes = list(data.get("changes") or [])
        st.facts = copy.deepcopy(data.get("facts") or {})
        st.abstractions = copy.deepcopy(data.get("abstractions") or {})
        st.ended_tasks = list(data.get("ended_tasks") or [])
        stats = data.get("stats") or {}
        for key, value in stats.items():
            st.stats[key] = copy.deepcopy(value)
        return st

    def dumps(self):
        return json.dumps(self.to_dict(), sort_keys=True)


def _brief(value, cap=160):
    """A short, lossless-enough rendering for a trace field."""
    if value is None:
        return None
    if isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, str):
        return value if len(value) <= cap else value[:cap] + "..."
    if isinstance(value, (list, tuple)):
        return [_brief(v, cap) for v in list(value)[:6]]
    if isinstance(value, dict):
        return {k: _brief(value[k], cap)
                for k in list(value)[:8]}
    return str(value)[:cap]
