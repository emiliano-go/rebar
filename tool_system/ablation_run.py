#!/usr/bin/env python3
"""Permanent ablation runner (roadmap Phase 0).

Runs agent_bench under a fixed matrix of env variants and prints the
headline metrics side by side, so a change can be priced before it is
believed. Variants are env overlays only — no code edits:

  base           shipped defaults (MCP turn layer, Rust fastpaths)
  fastpath_off   REBAR_FASTPATH=0 (Python route paths)
  torch_decoder  REBAR_DECODER_BACKEND=torch
  pool_off       RB_POOL=0 (serial Rust decoder pool)

Run: python3 ablation_run.py [--suites mcp] [--out ablation.json]
     python3 ablation_run.py --suites mcp,bench
The default suite set is mcp only (fast, deterministic); bench/bfcl
variants multiply the runtime accordingly.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

VARIANTS = [
    ("base", {}),
    ("fastpath_off", {"REBAR_FASTPATH": "0"}),
    ("torch_decoder", {"REBAR_DECODER_BACKEND": "torch"}),
    ("pool_off", {"RB_POOL": "0"}),
]


def _headline(report):
    subsets = report.get("subsets") or {}
    mcp = subsets.get("mcp") or {}
    atlas = subsets.get("mcp_atlas") or {}
    return {
        "discovery": mcp.get("discovery"),
        "pick": mcp.get("pick"),
        "args": mcp.get("args"),
        "exec": mcp.get("exec"),
        "refuse_ok": mcp.get("refuse_ok"),
        "latency_med_ms": mcp.get("latency_med_ms"),
        "atlas_discovery_any": atlas.get("discovery_any"),
        "atlas_pick_first": atlas.get("pick_first"),
    }


def run_variant(name, extra, suites):
    env = dict(os.environ)
    env.update(extra)
    out = os.path.join(tempfile.mkdtemp(), "ablation_%s.json" % name)
    p = subprocess.run(
        [sys.executable, os.path.join(HERE, "agent_bench.py"),
         "--only", suites, "--out", out],
        cwd=HERE, env=env, capture_output=True, text=True, timeout=3600)
    if not os.path.exists(out):
        raise RuntimeError("variant %s produced no report (rc=%s): %s"
                           % (name, p.returncode, p.stdout[-400:]))
    report = json.load(open(out))
    return {"env": extra, "headline": _headline(report),
            "subsets": report.get("subsets")}


def _frac(pair):
    if not pair:
        return "-"
    return "%d/%d" % (pair[0], pair[1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suites", default="mcp",
                    help="agent_bench subsets per variant (default mcp)")
    ap.add_argument("--out", default=os.path.join(HERE, "ablation_report.json"))
    args = ap.parse_args(argv)
    results = {}
    print("%-16s %-12s %-10s %-10s %-10s %-10s %s"
          % ("variant", "discovery", "pick", "args", "exec", "refuse",
             "latency_med_ms"))
    for name, extra in VARIANTS:
        r = run_variant(name, extra, args.suites)
        results[name] = r
        h = r["headline"]
        print("%-16s %-12s %-10s %-10s %-10s %-10s %s"
              % (name, _frac(h["discovery"]), _frac(h["pick"]),
                 _frac(h["args"]), _frac(h["exec"]), _frac(h["refuse_ok"]),
                 h["latency_med_ms"]))
    with open(args.out, "w") as fh:
        json.dump({"suites": args.suites, "variants": results}, fh,
                  indent=1, default=str)
    print("wrote %s" % args.out)
    print("ABLATION-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
