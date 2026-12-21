#!/usr/bin/env python3
"""Test super-decode finding 11 on the local BFCL simple subset, CPU only.

Finding: ``research/findings/2026-12/super-decode/11-authority-typed-structured-decode.md``
(provenance-typed FSM: compile the argument ledger into the grammar).

What is real here
-----------------
* The tool layer is the shipped in-process ``rebartools.tool_ctl.ToolCtl``
  (the same class the MCP server wraps), driven exactly like BFCL's official
  protocol: one instance, its own function list injected as the registry.
* Spec derivation, the official-style loop and the scorer are ``bfcl_run``'s
  own helpers (``_instance_specs``, ``_grade_call``, ``gold_map``,
  ``load_instances``).  No model, no decoder, no GPU, no server: the intent
  decoder is off (``REBAR_DECODER=0``), so extraction is Rebar's deterministic
  CPU path.
* The provenance FSM is ``provenance_fsm.py`` in this directory.

Policies measured on every instance
-----------------------------------
  baseline     Rebar's call as returned.
  posthoc      the copy gate's per-slot membership test applied after decode
               (``organ.grounding.value_passes_gate``): a rejected required
               slot forces an ask, a rejected optional slot is dropped.
  fsm_strict   the provenance-typed FSM over byte-exact source spans.
  fsm_tolerant the same FSM with the normal form the gate tolerates
               (case/space, numeric spelling, unit suffixes).

The gold file is read only by the scorer (``bfcl_run._grade_call``) and by a
post-decision coverage diagnostic.  No policy ever sees it.
"""
import argparse
import json
import os
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
# An optional extra site-packages (a worktree has no .venv; the shipped
# tool layer lives in the checkout's venv).  When this is run with that
# venv's python nothing is needed.
VENV = os.environ.get("REBAR_VENV_SITE")
if VENV and os.path.isdir(VENV) and VENV not in sys.path:
    sys.path.insert(0, VENV)

os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_DECODER", "0")
os.environ.setdefault("REBAR_CONSTRAIN", "0")

# Import the shipped tool layer before tool_system joins sys.path: the
# worktree's tool_system/rebartools is the MCP proxy, and this test is
# deliberately in-process (no server).
import rebartools.tool_ctl as tool_ctl  # noqa: E402

for p in (os.path.join(ROOT, "model"), os.path.join(ROOT, "training"),
          os.path.join(ROOT, "tool_system"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import bfcl_run as B  # noqa: E402
from organ import grounding  # noqa: E402
import provenance_fsm as P  # noqa: E402

DATA = os.environ.get("BFCL_DATA") or "/data/bfcl_v3"
WORK = os.path.join(os.environ.get("TMPDIR") or "/tmp", "provenance-fsm")

WORD = re.compile(r"[a-z0-9]+(?:[._:/+-][a-z0-9]+)*")
NUM = re.compile(r"-?\d+(?:\.\d+)?")
ARG_TOK = re.compile(r"[a-z0-9:/]+")


def field_kind(field_type):
    """Slot kind from the spec's field type: number@x is digits, else word."""
    return "digits" if str(field_type).split("@", 1)[0] == "number" else "word"


def source_spans(text, kind, max_words=8):
    """The user-text spans a slot may be filled from.

    Word slots read contiguous word runs (a span is a meaningful source unit,
    not an arbitrary substring).  Number slots read every maximal number in
    the text (``10cm`` supplies 10, ``5C`` supplies 5, ``$2,000,000`` supplies
    one span 2000000); a digit buried inside a longer digit run is not a
    source, so ``0`` inside ``2,000,000`` is not the number zero.
    """
    low = text.lower()
    if kind == "digits":
        return [m.group(0) for m in NUM.finditer(low)]
    toks = WORD.findall(low)
    out = []
    for i in range(len(toks)):
        for j in range(i + 1, min(len(toks), i + max_words) + 1):
            out.append(" ".join(toks[i:j]))
    return out


def build_ledger(text, spec, arg_map):
    """The argument ledger for one call: sources per field.

    kind: user text spans, the schema's enum, the schema's default.  Tool
    results and prior turns do not exist in single-turn BFCL.
    """
    led = P.ArgumentLedger()
    fields = spec.get("fields") or {}
    meta = spec.get("field_meta") or {}
    for arg, field in arg_map.items():
        kind = field_kind(fields.get(field, "value@x"))
        for span in source_spans(text, kind):
            led.add(field, span, P.USER_TEXT)
        fm = meta.get(field) or {}
        for ev in fm.get("enum") or ():
            led.add(field, ev, P.SCHEMA_ENUM)
        if fm.get("default") is not None:
            led.add(field, fm["default"], P.SCHEMA_DEFAULT)
    return led


def required_fields(spec, arg_map, dropped):
    req = set((spec.get("parameters") or {}).get("required") or ())
    out = set()
    for arg in req:
        if arg in dropped:
            continue
        out.add(arg_map.get(arg, arg))
    return out


def apply_posthoc(text, record, kind_of, required):
    """The copy gate's membership test, after decode."""
    low = text.lower()
    toks = set(ARG_TOK.findall(low))
    kept, rejected = {}, []
    for field, value in record.items():
        if field == "id":
            kept[field] = value
            continue
        kind = kind_of.get(field, "word")
        probe = P._num_canon(value) if kind == "digits" else str(value)
        ok = grounding.value_passes_gate(
            probe, "digits" if kind == "digits" else "any", low, toks)
        if ok:
            kept[field] = value
        else:
            rejected.append({"field": field, "value": value,
                             "required": field in required})
    return kept, rejected


def apply_fsm(ledger, record, kind_of, required, normalizing,
              require_complete=False):
    """Generate every bound value through its provenance-typed FSM.

    ``require_complete`` is the grammar's own termination rule: a call cannot
    end while a required slot is unfilled, so the only transitions left are
    ``ask`` (the finding's forced-question branch).
    """
    kept, rejected, span_ids = {}, [], {}
    for field, value in record.items():
        if field == "id":
            kept[field] = value
            continue
        fsm = P.SlotFSM(ledger, field, kind_of.get(field, "word"),
                        normalizing=normalizing)
        outcome, ids, reason = fsm.check(value)
        if outcome == P.ACCEPT:
            kept[field] = value
            span_ids[field] = ids
            for sid in ids[:1]:
                ledger.commit(field, sid, value)
        else:
            rejected.append({"field": field, "value": value,
                             "required": field in required,
                             "outcome": outcome, "reason": reason,
                             "empty_source_set": fsm.empty()})
    if require_complete:
        for field in sorted(required - set(record)):
            fsm = P.SlotFSM(ledger, field, kind_of.get(field, "word"),
                            normalizing=normalizing)
            rejected.append({"field": field, "value": None,
                             "required": True, "outcome": P.ASK,
                             "reason": "missing_required",
                             "empty_source_set": fsm.empty()})
    return kept, rejected, span_ids


def grade(bfcl_name, inst_id, q, r, arg_map, dropped, gold):
    return B._grade_call(bfcl_name, inst_id, q, r, arg_map, dropped, gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK, exist_ok=True)

    simple = B.load_instances(os.path.join(DATA, "BFCL_v3_simple.json"))
    if args.limit:
        simple = simple[:args.limit]
    gold = B.gold_map(os.path.join(DATA, "gold_simple.json"))

    policies = ("baseline", "posthoc", "fsm_strict", "fsm_tolerant",
                "fsm_tolerant_req")
    agg = {p: Counter() for p in policies}
    rejects = {p: Counter() for p in policies}
    reject_rows = defaultdict(list)
    reject_sets = {p: set() for p in policies}
    reasons = Counter()
    fallback_steps = Counter()
    gold_cov = Counter()
    gold_blocked_rows = []
    missing_req = Counter()
    wrong_diag = {p: Counter() for p in ("posthoc", "fsm_strict",
                                        "fsm_tolerant")}
    per_instance = []
    t0 = time.time()

    for idx, inst in enumerate(simple):
        bfcl_name = inst["function"][0]["name"]
        specs = B._instance_specs(inst["function"])
        if bfcl_name not in specs:
            continue
        spec, arg_map, dropped = specs[bfcl_name]
        ctl = tool_ctl.ToolCtl(
            user="bfcl", data=os.path.join(WORK, str(idx)),
            registry={"tools": [v[0] for v in specs.values()]})
        q = inst["question"][0][0]["content"]
        r = ctl.handle(q)

        for step in r.get("fallback_trace") or ():
            fallback_steps[str(step.get("step"))] += 1

        row = {"id": inst["id"], "fn": bfcl_name, "q": q,
               "status": r.get("status"), "reason": r.get("reason"),
               "policies": {}}
        executed = (r.get("status") == "done" and r.get("action") == "create"
                    and isinstance(r.get("record"), dict))
        for p in policies:
            agg[p]["total"] += 1
            if not executed:
                agg[p]["abstain"] += 1
                if p == "baseline":
                    agg[p]["baseline_abstain"] += 1
                row["policies"][p] = {"executed": False, "ok": False,
                                     "abstain": True}
                continue
            rec = dict(r["record"])
            kind_of = {f: field_kind(t) for f, t in (spec.get("fields") or {}).items()}
            required = required_fields(spec, arg_map, dropped)
            forced_ask = False
            rejected = []
            if p == "baseline":
                final = rec
            elif p == "posthoc":
                final, rejected = apply_posthoc(q, rec, kind_of, required)
                forced_ask = any(x["required"] for x in rejected)
            else:
                ledger = build_ledger(q, spec, arg_map)
                final, rejected, _ids = apply_fsm(
                    ledger, rec, kind_of, required,
                    normalizing=(p != "fsm_strict"),
                    require_complete=(p == "fsm_tolerant_req"))
                forced_ask = any(x["required"] for x in rejected)

            for x in rejected:
                rejects[p]["rejected"] += 1
                rejects[p]["required" if x["required"] else "optional"] += 1
                if x["required"] and x.get("empty_source_set"):
                    rejects[p]["required_empty_source_set"] += 1
                reject_sets[p].add((inst["id"], x["field"], str(x["value"])))
                reject_rows[p].append({"id": inst["id"], "fn": bfcl_name,
                                       **x})
            if forced_ask:
                agg[p]["forced_ask"] += 1
                agg[p]["abstain"] += 1
                ok = False
                row["policies"][p] = {
                    "executed": False, "ok": False, "abstain": True,
                    "forced_ask": True,
                    "rejected": rejected}
            else:
                agg[p]["executed"] += 1
                rr = dict(r, record=final)
                ok, _unt, _miss = grade(bfcl_name, inst["id"], q, rr,
                                        arg_map, dropped, gold)
                if ok:
                    agg[p]["args_ok"] += 1
                row["policies"][p] = {
                    "executed": True, "ok": ok, "abstain": False,
                    "rejected": rejected}

        # -- did the FSM catch a wrong call, or cost a right one? -----------
        if executed:
            base_ok = row["policies"]["baseline"].get("ok")
            for p in ("posthoc", "fsm_strict", "fsm_tolerant"):
                n = len(row["policies"][p].get("rejected") or ())
                wrong_diag[p]["calls_%s" % ("ok" if base_ok else "wrong")] += 1
                if n:
                    wrong_diag[p]["rejected_%s_args" % (
                        "ok" if base_ok else "wrong")] += 1

        # -- post-decision diagnostics (gold is read here only) -------------
        if executed:
            rec = r["record"]
            gts = gold.get(inst["id"]) or []
            if gts and list(gts[0])[0] == bfcl_name:
                ledger = build_ledger(q, spec, arg_map)
                kind_of = {f: field_kind(t) for f, t in (spec.get("fields") or {}).items()}
                required = required_fields(spec, arg_map, dropped)
                gold_by_field = {arg_map.get(a, a): v
                                 for a, v in gts[0][bfcl_name].items()}
                for arg, vals in gts[0][bfcl_name].items():
                    if arg in dropped:
                        continue
                    field = arg_map.get(arg, arg)
                    fsm = P.SlotFSM(ledger, field, kind_of.get(field, "word"),
                                    normalizing=True)
                    gold_cov["args"] += 1
                    if fsm.gold_admissible(vals):
                        gold_cov["admissible"] += 1
                    else:
                        gold_cov["blocked"] += 1
                        gold_cov["blocked_" + kind_of.get(field, "word")] += 1
                        if len(gold_blocked_rows) < 60:
                            gold_blocked_rows.append(
                                {"id": inst["id"], "fn": bfcl_name,
                                 "field": field, "gold": vals,
                                 "kind": kind_of.get(field, "word")})
                    if fsm.empty():
                        gold_cov["empty_source_set"] += 1
                for field in sorted(required - set(rec)):
                    fsm = P.SlotFSM(ledger, field, kind_of.get(field, "word"),
                                    normalizing=True)
                    missing_req["missing_required"] += 1
                    if fsm.empty():
                        missing_req["empty_source_set"] += 1
                    if fsm.gold_admissible(gold_by_field.get(field, [])):
                        missing_req["gold_admissible"] += 1
        if args.verbose:
            print(idx, inst["id"], bfcl_name, row["policies"])
        per_instance.append(row)

    elapsed = time.time() - t0
    summary = {
        "dataset": os.path.join(DATA, "BFCL_v3_simple.json"),
        "instances_scored": agg["baseline"]["total"],
        "elapsed_s": round(elapsed, 2),
        "decoder_env": os.environ.get("REBAR_DECODER"),
        "tool_ctl": tool_ctl.__file__,
        "policies": {},
        "rejections": {},
        "rejection_reasons": dict(reasons),
        "fallback_steps": dict(fallback_steps),
        "gold_source_coverage": dict(gold_cov),
        "missing_required": dict(missing_req),
        "gold_blocked_rows": gold_blocked_rows,
        "wrong_args_diagnostic": {p: dict(c) for p, c in wrong_diag.items()},
        "reject_rows": {p: reject_rows[p][:200] for p in policies},
        "per_instance": per_instance,
    }
    for p in policies:
        a = agg[p]
        total = max(1, a["total"])
        summary["policies"][p] = {
            "args_ok": a["args_ok"],
            "total": a["total"],
            "args_pct": round(100.0 * a["args_ok"] / total, 2),
            "executed": a["executed"],
            "args_ok_given_executed": round(
                100.0 * a["args_ok"] / max(1, a["executed"]), 2),
            "abstain": a["abstain"],
            "forced_ask": a["forced_ask"],
        }
        summary["rejections"][p] = dict(rejects[p])
    if "fsm_tolerant" in summary["rejections"]:
        summary["posthoc_rejection_delta"] = (
            summary["rejections"]["fsm_tolerant"].get("rejected", 0)
            - summary["rejections"]["posthoc"].get("rejected", 0))
        summary["args_accuracy_delta"] = (
            summary["policies"]["fsm_tolerant"]["args_ok"]
            - summary["policies"]["posthoc"]["args_ok"])
        for p in ("fsm_strict", "fsm_tolerant"):
            summary.setdefault("rejection_set_delta", {})[p] = {
                "both": len(reject_sets["posthoc"] & reject_sets[p]),
                "posthoc_only": len(reject_sets["posthoc"] - reject_sets[p]),
                "fsm_only": len(reject_sets[p] - reject_sets["posthoc"]),
            }

    with open(args.json, "w") as fh:
        json.dump(summary, fh, indent=1)

    print("instances=%d elapsed=%.1fs tool_ctl=%s"
          % (summary["instances_scored"], elapsed, tool_ctl.__file__))
    for p in policies:
        s = summary["policies"][p]
        print("%-12s args %3d/%-3d = %5.1f%%  exec %3d  args|exec %5.1f%%  "
              "abstain %3d (forced ask %d)  reject %s"
              % (p, s["args_ok"], s["total"], s["args_pct"], s["executed"],
                 s["args_ok_given_executed"], s["abstain"], s["forced_ask"],
                 summary["rejections"][p] or "{}"))
    print("gold source coverage:", dict(gold_cov))
    print("missing required slots:", dict(missing_req))
    print("wrong-args diagnostic:", {p: dict(c) for p, c in wrong_diag.items()})
    print("fallback steps:", dict(fallback_steps))
    print("rejection set delta:", summary.get("rejection_set_delta"))
    print("wrote", args.json)


if __name__ == "__main__":
    main()
