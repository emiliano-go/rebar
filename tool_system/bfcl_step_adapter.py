"""Benchmark-only schema repair adapter for bound BFCL calls.

The generic typed step controller lives in ``organ.consumer.step_controller``;
this adapter applies it to one bound call for the BFCL harness.  Production
code does not import this module.
"""
from __future__ import annotations

import json

SC = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'step_controller')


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
    if not SC.enabled("args") or not isinstance(args, dict):
        return args
    try:
        from . import verifier as V
    except ImportError:
        import verifier as V
    controller = controller or SC.Controller(trace_path=trace_path)
    state = state or SC.StepState(goal="bind %s" % (name or "tool"),
                                  pending=["call"])
    bus = bus or SC.VerifierBus()
    if "schema" not in bus.checks:
        def schema(target, **kw):
            v = V.verify_arguments(kw.get("parameters") or {}, target,
                                   name=kw.get("name"))
            out = [SC.Check(c.rule, c.target,
                            {V.PASS: SC.PASS, V.FAIL: SC.FAIL}.get(
                                c.status, SC.UNKNOWN),
                            c.detail, c.provenance) for c in v.checks]
            if v.repair is not None:
                out.append(SC.Check("repair", "call", SC.FAIL,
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
    cands = [SC.Candidate(op="verify", args=dict(args), resolves=("call",),
                          cost=1.0, influence=1.0)]
    if v0.repair is not None and v0.repair != args:
        cands.append(SC.Candidate(op="repair", args=dict(args),
                                  resolves=("call",), cost=1.0,
                                  influence=1.0, repair=v0.repair))
    planner = planner or SC.BoundedPlanner()
    log = planner.run(state, cands, run_step, bus, controller, done=True)

    scored = []
    for op, call, v in outcomes:
        checks = [SC.Check(c.rule, c.target,
                           {V.PASS: SC.PASS, V.FAIL: SC.FAIL}.get(
                               c.status, SC.UNKNOWN),
                           c.detail, c.provenance) for c in v.checks]
        changed = sum(1 for k in call
                      if args.get(k) != call[k]) + len(set(args) - set(call))
        scored.append(SC.Scored(value=call, label=op, checks=checks,
                                coverage=1.0 if v.decision == V.ACCEPT else 0.0,
                                cost=1.0 + changed))
    best = SC.select_final(scored)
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
    SC.trace({"tool": name, "args_in": args, "args_out": final,
              "accepted": accepted, "veto": veto, "steps": len(log),
              "decision": log[-1]["decision"] if log else None}, trace_path)
    if not SC.acting():
        return args
    if veto and not accepted:
        return None
    return final
