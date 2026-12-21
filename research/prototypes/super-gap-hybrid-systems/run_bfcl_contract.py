#!/usr/bin/env python3
"""Measure contract-carrying argument binding on the 400 BFCL v3 simple instances.

Policies (all CPU, no model, no server; the shipped tool layer is not needed
for the contract itself, only the reproduced baseline is read from a prior run):
  contract        every field bound by contract_bind, always emit a call
  contract_merge  baseline record when the baseline executed, contract fills
                  missing fields and replaces a field only when the baseline
                  value is not a certified derivation and the contract is C0
  baseline        the recorded deterministic Rebar extraction (results_repro.json)

Gold is read only by the scorer and by the post-decision diagnostics.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
for p in (os.path.join(ROOT, "tool_system"), ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import bfcl_run as B  # noqa: E402
import contract_bind as C  # noqa: E402

DATA = os.environ.get("BFCL_DATA") or "/data/bfcl_v3"


def merge(baseline_rec: dict, contract_rec: dict, certs: dict) -> dict:
    out = dict(contract_rec)
    for f, v in (baseline_rec or {}).items():
        if f == "id":
            out[f] = v
            continue
        c = certs.get(f) or {}
        if f not in out or (c.get("level") not in ("C0", "C1")
                            and isinstance(v, (str, int, float, bool))):
            out[f] = v
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=os.path.join(HERE, "results_repro.json"))
    ap.add_argument("--json", default=os.path.join(HERE, "contract_results.json"))
    args = ap.parse_args()
    simple = B.load_instances(os.path.join(DATA, "BFCL_v3_simple.json"))
    gold = B.gold_map(os.path.join(DATA, "gold_simple.json"))
    base = {}
    if os.path.exists(args.baseline):
        rep = json.load(open(args.baseline))
        for row in rep.get("per_instance") or ():
            base[row["id"]] = row

    agg = defaultdict(Counter)
    cert_acc = defaultdict(Counter)   # level -> right/wrong bound fields
    field_stat = defaultdict(Counter)  # field -> hit/miss/extra
    misses = defaultdict(list)
    per_inst = []
    arg_hits = defaultdict(Counter)
    for inst in simple:
        fn = inst["function"][0]["name"]
        specs = B._instance_specs(inst["function"])
        if fn not in specs:
            continue
        spec, arg_map, dropped = specs[fn]
        q = inst["question"][0][0]["content"]
        rec, certs = C.bind(q, spec, num_mode=os.environ.get("CONTRACT_NUM_MODE", "anchored"))
        for pol in ("contract", "contract_merge", "baseline"):
            agg[pol]["total"] += 1
        row = base.get(inst["id"]) or {}
        bpol = (row.get("policies") or {}).get("baseline") or {}
        baseline_exec = bool(bpol.get("executed"))
        baseline_ok = bool(bpol.get("ok"))
        if baseline_exec:
            agg["baseline"]["executed"] += 1
            agg["baseline"]["args_ok"] += int(baseline_ok)
        for pol, rec2 in (
                ("contract", rec),
                ("contract_merge",
                 merge(row.get("record") or {}, rec, certs) if baseline_exec else rec)):
            r = {"status": "done", "action": "create", "record": rec2}
            ok, _unt, miss = B._grade_call(fn, inst["id"], q, r, arg_map, dropped, gold)
            agg[pol]["executed"] += 1
            agg[pol]["args_ok"] += int(ok)
            if miss:
                misses[pol].append({"id": inst["id"], "fn": fn,
                                    "gold": miss[1], "rec": miss[2]})
            per_inst.append({"id": inst["id"], "policy": pol, "ok": bool(ok)})
        # certificate calibration against gold, per bound field
        gts = gold.get(inst["id"]) or []
        if gts and list(gts[0])[0] == fn:
            gv = gts[0][fn]
            for arg, vals in gv.items():
                if arg in dropped:
                    continue
                f = arg_map.get(arg, arg)
                got = rec.get(f)
                hit = any(
                    (v == "" and got in (None, ""))
                    or (isinstance(v, (int, float)) and isinstance(got, (int, float))
                        and abs(float(got) - float(v)) < 1e-6)
                    or (isinstance(v, str) and v != "" and isinstance(got, str)
                        and got.strip().lower() == v.strip().lower())
                    for v in vals)
                cert_acc[(certs.get(f) or {}).get("level", "?")]["hit" if hit else "miss"] += 1
                arg_hits["contract"]["hit" if hit else "miss"] += 1
                field_stat[f]["hit" if hit else "miss"] += 1
    print(f"instances {agg['contract']['total']}")
    for pol in ("baseline", "contract", "contract_merge"):
        a = agg[pol]
        n = a["total"] or 1
        print(f"{pol:15s} args {a['args_ok']:3d}/{n} = {100*a['args_ok']/n:5.1f}%  "
              f"exec {a['executed']:3d}  args|exec "
              f"{100*a['args_ok']/max(1,a['executed']):5.1f}%")
    union = len({r["id"] for r in per_inst if r["ok"]})
    print(f"\nunion oracle (either policy correct): {union}/{agg['contract']['total']}")
    print("arg-level recall (gold args hit):", {k: dict(v) for k, v in arg_hits.items()})
    print("\ncertificate calibration (bound fields vs gold):")
    for lvl in sorted(cert_acc):
        c = cert_acc[lvl]
        n = c["hit"] + c["miss"]
        print(f"  {lvl}: {n:4d} fields, hit {c['hit']:4d} = {100*c['hit']/max(1,n):5.1f}%")
    print("\nworst fields (miss>=3):")
    for f, c in sorted(field_stat.items(), key=lambda kv: -kv[1]["miss"])[:12]:
        n = c["hit"] + c["miss"]
        print(f"  {f:22s} {c['hit']:3d}/{n:3d} = {100*c['hit']/max(1,n):5.1f}%")
    out = {"instances": agg["contract"]["total"],
           "policies": {p: dict(c) for p, c in agg.items()},
           "certificate_calibration": {k: dict(v) for k, v in cert_acc.items()},
           "field_stats": {k: dict(v) for k, v in field_stat.items()},
           "misses": {k: v[:30] for k, v in misses.items()},
           "union_oracle": union,
           "arg_level": {k: dict(v) for k, v in arg_hits.items()}}
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
