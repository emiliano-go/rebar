"""LedgerAgent: the typed ledger wired into the BFCL multi-turn driver.

Subclass only; no product code changes.  The base agent already keeps a flat
``Facts`` table of last values, so the ledger is installed *as* that table: the
experts keep reading ``agent.facts.get(...)`` and a typed fallback answers when
the flat table has nothing.  Three additions on top:

1. ``turn`` resolves the request's anaphora against the typed stacks before
   the base planner splits it into clauses;
2. ``resolve_reference`` asks the ledger for a typed slot before the base
   hand-written rules;
3. ``_retry`` fills a pending obligation's missing parameters from a typed
   follow-up (``"the file is 'x'"``, ``"it should be 20 lines"``).

Everything the ledger sees comes from the user's turns and from calls the
agent executed.  No ground truth is read.

Ablation switch: ``PL_MODE`` in ``off | slots | pending | rewrite | full`` (default
``full``); ``off`` keeps the subclass but disables every ledger read.
"""
import os

from bfcl_mt_agent import Call, Facts, MultiTurnAgent, Ref, Unresolved

from prefix_ledger import TypedLedger

#: Aggregate counters, reset by the runner between categories.
STATS = {}


def reset_stats():
    STATS.clear()
    STATS.update({"turns": 0, "rewrites": 0, "slot_hits": 0,
                  "fact_fallbacks": 0, "pending_seen": 0,
                  "pending_filled": 0, "pending_labeled": 0,
                  "pending_typed": 0, "repair_seen": 0,
                  "repair_filled": 0, "ledger_entries": 0,
                  "ledger_calls": 0, "ledger_failures": 0})


reset_stats()


class LedgerFacts(Facts):
    """The base fact table with a typed ledger behind it."""

    def __init__(self):
        super().__init__()
        self.ledger = TypedLedger()
        self._seen = (0, 0, 0)
        self.fallback = True

    def record(self, turn, call, result):
        super().record(turn, call, result)
        self.ledger.ingest_call(turn, call, result)
        now = (len(self.ledger.entries), len(self.ledger.calls),
               len(self.ledger.failures))
        for key, before, after in zip(
                ("ledger_entries", "ledger_calls", "ledger_failures"),
                self._seen, now):
            STATS[key] += after - before
        self._seen = now

    def get(self, *keys):
        value = super().get(*keys)
        if value is not None or not self.fallback:
            return value
        value = self.ledger.slot_any(keys)
        if value is not None:
            STATS["fact_fallbacks"] += 1
        return value


class LedgerAgent(MultiTurnAgent):
    """The multi-turn agent with a typed state ledger."""

    def __init__(self, entry, category, func_docs, holdout=None):
        super().__init__(entry, category, func_docs, holdout)
        self.facts = LedgerFacts()
        self.ledger = self.facts.ledger
        self.mode = (os.environ.get("PL_MODE") or "full").strip().lower()
        if self.mode not in ("off", "slots", "pending", "rewrite", "repair",
                             "full"):
            self.mode = "full"
        self.features = set()
        if self.mode in ("slots", "full"):
            self.features.add("slots")
        if self.mode in ("pending", "full"):
            self.features.add("pending")
        if self.mode in ("rewrite", "full"):
            self.features.add("rewrite")
        if self.mode in ("repair", "full"):
            self.features.add("repair")
        # the typed fallback behind Facts.get is part of the "slots" ablation
        self.facts.fallback = "slots" in self.features
        self.rewrites = []

    # -- episode surface ---------------------------------------------------
    def turn(self, user_text, injected=False):
        text = str(user_text or "")
        turn = self.turn_no + 1
        STATS["turns"] += 1
        resolved = text
        if "rewrite" in self.features and not injected:
            resolved = self.ledger.resolve_text(text)
        if resolved != text:
            STATS["rewrites"] += 1
            self.rewrites.append({"turn": turn, "before": text,
                                  "after": resolved})
        self.ledger.ingest_user(turn, text)
        return super().turn(resolved, injected=injected)

    # -- typed slot reads --------------------------------------------------
    def resolve_reference(self, param, clause=""):
        if "slots" in self.features:
            value = self.ledger.slot(param, clause)
            if value is not None:
                STATS["slot_hits"] += 1
                return value
        return super().resolve_reference(param, clause)

    def _plan(self, clause):
        """Plan a clause; on a state miss, complete it from the typed ledger.

        The base planner runs first, so a clause it can already handle is
        untouched.  Only when it returns an ``Unresolved`` whose missing
        parameters the ledger can supply unambiguously does the ledger turn
        the clause into an executable call.
        """
        plan = super()._plan(clause)
        if "repair" not in self.features or not isinstance(plan, Unresolved):
            return plan
        method = getattr(plan, "method", None)
        if method is None:
            return plan
        STATS["repair_seen"] += 1
        reason = str(getattr(plan, "reason", "") or "")
        # a Ref points into a plan that never executed, so it cannot be resolved
        args = {k: v for k, v in (getattr(plan, "args", None) or {}).items()
                if not isinstance(v, Ref)}
        if reason.startswith("missing:"):
            missing = [p for p in reason.split(":", 1)[1].split(",") if p]
        else:
            missing = [p for p in method.required if p not in args]
        filled = {}
        for param in missing:
            value = self.ledger.slot_confident(param)
            if value is not None:
                filled[param] = value
        if not filled:
            return plan
        args.update(filled)
        if any(p not in args for p in method.required):
            return plan
        STATS["repair_filled"] += len(filled)
        self.trace.append({"clause": clause, "plan": "ledger_repair",
                           "method": method.name, "filled": sorted(filled)})
        return self._preconditions(method) + [Call(method.name, args)]

    def _retry(self, unresolved):
        if "pending" in self.features:
            STATS["pending_seen"] += 1
        plan = super()._retry(unresolved)
        if not isinstance(plan, Unresolved) or "pending" not in self.features:
            return plan
        strict = (os.environ.get("PL_PENDING_STRICT", "0").strip() == "1")
        cue = (os.environ.get("PL_PENDING_CUE", "0").strip() == "1")
        filled = self.ledger.pending_fill(unresolved, self.turn_text,
                                          strict=strict, cue=cue)
        method = getattr(unresolved, "method", None)
        if not filled or method is None:
            return plan
        args = dict(getattr(unresolved, "args", None) or {})
        args.update(filled)
        missing = [p for p in method.required if p not in args]
        if missing:
            return plan
        STATS["pending_filled"] += 1
        STATS["pending_labeled"] += self.ledger.last_fill["labeled"]
        STATS["pending_typed"] += self.ledger.last_fill["typed"]
        self.trace.append({"clause": unresolved.text, "plan": "ledger_fill",
                           "method": method.name, "args": sorted(args)})
        return self._preconditions(method) + [Call(method.name, args)]
