#!/usr/bin/env python3
"""Semantic-head autotrain cost probe: backend x device, wall + gates.

Runs the real ``organ.semantic_autotrain.retrain`` on a copy of the shipped
artifact with one synthetic tool ("gadgets") added to the live registry, and
reports per configuration:

  * total retrain wall time and the feature-extraction / head-fit / scoring
    breakdown (the three phases that can move),
  * the gate outcome and the accuracy numbers the gates decide on
    (new-tool held-out top-1 / recall@3, old val top-1 and conditional top-1),
  * peak RSS of the process.

Backends are the ones ``semantic_autotrain`` can select: ``rust`` (core-rs
``rb_train_head``), ``numpy``, ``torch`` (CPU) and ``torch-gpu`` (CUDA when the
interpreter sees a device, CPU otherwise). ``--feature-devices`` chooses the
decoder device for live embedding.

Every run copies the artifact into a temp dir; the shipped head is never
touched. Requires the checkpoint, the feature cache and the tool registry
(the same assets the autotrain test suite needs).

From the repo root:

    TMPDIR=/data/agent-work/tmp .venv/bin/python perf/bench_autotrain.py \
        --backends rust,numpy,torch --repeat 3 \
        --json-out /data/agent-work/tmp/autotrain.json

On the CUDA host, the GPU rows use the GPU interpreter:

    TMPDIR=/data/agent-work/tmp /home/eclipse/.venvs/rebar-gpu/bin/python \
        perf/bench_autotrain.py --backends rust,torch,torch-gpu \
        --feature-devices cpu,cuda --repeat 3
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import resource
import shutil
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from organ import semantic_autotrain as at  # noqa: E402


def _gadgets_registry(base_tools):
    """The live registry plus one synthetic tool the artifact does not know."""
    tools = copy.deepcopy(base_tools)
    base = copy.deepcopy(tools.get("shopping") or next(iter(tools.values())))
    spec = copy.deepcopy(base)
    spec.update({
        "name": "gadgets",
        "archive": "gadgets.json",
        "id_prefix": "zz",
        "keywords": ["gadget", "gadgets", "sprocket", "widget"],
        "strong_keywords": ["gadget", "gadgets"],
        "nouns": {"specific": ["sprocket", "widget", "lever"],
                  "generic": ["gadget", "device"]},
        "actions": ["create", "query"],
        "phrasing": [["add {item} to my gadgets", {"place": "in {v}"}],
                     ["what is in my gadgets", {}]],
        "description": "Gadgets owned, with a name.",
        "fields": {"item": "keyword", "place": "place"},
        "hard_fields": [],
    })
    spec.pop("verbs", None)
    spec.pop("locked", None)
    if isinstance(spec.get("capability"), dict):
        spec["capability"] = dict(spec["capability"], actions=["create", "query"])
    tools["gadgets"] = spec
    return tools


def _instrument():
    """Time the phases of retrain by wrapping them; returns (timings, counts)."""
    timings, counts = {}, {}

    def wrap(name):
        orig = getattr(at, name)

        def f(*a, **k):
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                timings[name] = timings.get(name, 0.0) + time.perf_counter() - t
                counts[name] = counts.get(name, 0) + 1
        setattr(at, name, f)

    for name in ("_embed_texts", "_fit_head", "_select_policy", "_metrics_for"):
        wrap(name)
    return timings, counts


def _rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def run_one(tools, artifact, backend, feature_device, out_root):
    """One retrain on a fresh artifact copy; returns its measured row."""
    run_dir = tempfile.mkdtemp(prefix="autotrain_bench_", dir=out_root)
    art = os.path.join(run_dir, "semantic_head.npz")
    shutil.copyfile(artifact, art)
    out = os.path.join(run_dir, "out")
    timings, counts = _instrument()
    cfg = {"train_backend": backend, "feature_device": feature_device}
    t0 = time.perf_counter()
    res = at.retrain(tools, artifact_path=art, out_dir=out, gate_config=cfg)
    wall = time.perf_counter() - t0
    gates = res.get("gates") or {}
    val = (gates.get("val") or {}).get("candidate") or {}
    row = {
        "backend": backend,
        "feature_device": feature_device,
        "wall_s": round(wall, 2),
        "status": res.get("status"),
        "gates_passed": gates.get("passed"),
        "reasons": res.get("reasons") or gates.get("reasons") or [],
        "train_backend_used": res.get("train_backend"),
        "feature_device_used": res.get("feature_device"),
        "new_tool_top1": (gates.get("new_tool") or {}).get("top1"),
        "new_tool_recall3": (gates.get("new_tool") or {}).get("recall@3"),
        "val_all_top1": val.get("all_top1"),
        "val_conditional_top1": val.get("conditional_top1"),
        "val_false_route": val.get("false_route_rate"),
        "val_abstain_pos": val.get("abstention_rate_positives"),
        "cv": {k: (res.get("cv") or {}).get(k)
               for k in ("tau", "margin_tau", "recall@3")},
        "phase_s": {k: round(v, 2) for k, v in sorted(
            timings.items(), key=lambda kv: -kv[1])},
        "calls": counts,
        "peak_rss_mb": _rss_mb(),
    }
    shutil.rmtree(run_dir, ignore_errors=True)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backends", default="rust,numpy,torch",
                    help="comma list of rust,numpy,torch,torch-gpu")
    ap.add_argument("--feature-devices", default="cpu",
                    help="comma list of cpu,cuda")
    ap.add_argument("--repeat", type=int, default=1,
                    help="runs per configuration; the table reports the median")
    ap.add_argument("--artifact", default=at.DEFAULT_ARTIFACT)
    ap.add_argument("--tools", default=None, help="registry JSON (default: live)")
    ap.add_argument("--work", default=None, help="scratch dir (default: mkdtemp)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    if not os.path.exists(at.DEFAULT_CKPT):
        print("skip: no checkpoint at %s" % at.DEFAULT_CKPT)
        return 0
    if not os.path.exists(at.FEATURE_CACHE):
        print("skip: no feature cache at %s" % at.FEATURE_CACHE)
        return 0
    base = at.load_tools(args.tools) if args.tools else at.load_tools()
    tools = _gadgets_registry(base)
    work = args.work or tempfile.mkdtemp(prefix="autotrain_probe_")
    os.makedirs(work, exist_ok=True)

    rows = []
    for backend in [b.strip() for b in args.backends.split(",") if b.strip()]:
        for dev in [d.strip() for d in args.feature_devices.split(",") if d.strip()]:
            runs = []
            for _ in range(max(1, args.repeat)):
                runs.append(run_one(tools, args.artifact, backend, dev, work))
            med = dict(runs[0])
            med["wall_s"] = round(statistics.median(r["wall_s"] for r in runs), 2)
            phases = sorted({k for r in runs for k in r["phase_s"]})
            med["phase_s"] = {
                k: round(statistics.median(
                    [r["phase_s"].get(k, 0.0) for r in runs]), 2)
                for k in phases
            }
            med["runs"] = [r["wall_s"] for r in runs]
            rows.append(med)
            print(json.dumps({k: med[k] for k in (
                "backend", "feature_device", "wall_s", "runs", "status",
                "gates_passed", "train_backend_used", "feature_device_used",
                "new_tool_top1", "val_all_top1", "val_conditional_top1",
                "phase_s", "peak_rss_mb")}))
    out = {"artifact": args.artifact, "tools": len(tools),
           "torch_cuda": _cuda_available(), "rows": rows}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print("wrote %s" % args.json_out)
    return 0 if all(r["gates_passed"] for r in rows) else 1


def _cuda_available():
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
