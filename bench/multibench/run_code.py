#!/usr/bin/env python3
"""Pillar 7: SWE-bench Lite localization and Ruff/AST bug suite."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

from common import (ROOT, configure_env, latency_summary, load_prepared,
                    write_json)

DIFF_FILE = re.compile(r"^diff --git a/(\S+) b/\S+", re.M)
HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def parse_patch(patch):
    files = []
    hunks = {}
    current = None
    for line in (patch or "").splitlines():
        m = DIFF_FILE.match(line)
        if m:
            current = m.group(1)
            if current not in files:
                files.append(current)
            hunks.setdefault(current, [])
            continue
        if current:
            h = HUNK.match(line)
            if h:
                start = int(h.group(1))
                count = int(h.group(2)) if h.group(2) is not None else 1
                hunks[current].append((start, start + max(1, count) - 1))
    return files, hunks


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args],
                          capture_output=True, text=True)


def run_swe(limit):
    configure_env()
    import glob
    paths = glob.glob("/data/agent-work/tmp/multibench-prepared/swebench_local_*.json")
    if not paths:
        raise SystemExit("SWE-bench prepared slice missing")
    data = json.load(open(paths[0]))
    rows = data["rows"][:limit] if limit else data["rows"]
    binary = os.environ.get("REBAR_ORGAN_RS_BIN") or os.path.join(
        ROOT, "organ-rs/target/release/rebar-organ")
    original = {}
    for repo in sorted({r["local_repo"] for r in rows}):
        h = git(repo, "rev-parse", "HEAD")
        original[repo] = h.stdout.strip()
    out, lat, errors = [], [], 0
    for i, inst in enumerate(rows, 1):
        repo = inst["local_repo"]
        t0 = time.perf_counter()
        co = git(repo, "checkout", "--quiet", "--force", inst["base_commit"])
        if co.returncode != 0:
            errors += 1
            out.append({"instance_id": inst["instance_id"], "error": co.stderr[-300:]})
            continue
        idx = tempfile.mktemp(prefix="mbswe_", suffix=".idx")
        try:
            r = subprocess.run([binary, "code-index", repo, "--index", idx, "--json"],
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-300:])
            r = subprocess.run([binary, "code-search", repo, inst["problem_statement"],
                                "--index", idx, "--k", "10", "--json"],
                               capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                raise RuntimeError(r.stderr[-300:])
            hits = (json.loads(r.stdout or "{}").get("results") or [])
        except Exception as exc:  # noqa: BLE001
            errors += 1
            out.append({"instance_id": inst["instance_id"], "error": str(exc)[:300]})
            continue
        finally:
            try:
                os.unlink(idx)
            except OSError:
                pass
        gold_files, gold_hunks = parse_patch(inst["patch"])
        paths = []
        for h in hits:
            if h.get("path") and h["path"] not in paths:
                paths.append(h["path"])
        file_hit = next((i + 1 for i, p in enumerate(paths) if p in gold_files), None)
        line_hit = None
        for i, h in enumerate(hits):
            p, ln = h.get("path"), int(h.get("line") or 0)
            if p in gold_files and any(a <= ln <= b for a, b in gold_hunks.get(p, [])):
                line_hit = i + 1
                break
        ms = (time.perf_counter() - t0) * 1000.0
        lat.append(ms)
        out.append({
            "instance_id": inst["instance_id"], "repo": inst["repo"],
            "gold_files": gold_files,
            "retrieved_paths": paths[:10],
            "file_recall_at_5": bool(file_hit and file_hit <= 5),
            "file_recall_at_10": file_hit is not None,
            "file_rank": file_hit,
            "line_recall_at_5": bool(line_hit and line_hit <= 5),
            "line_rank": line_hit,
            "ms": round(ms, 2),
        })
        if i % 20 == 0:
            print("swe %d/%d" % (i, len(rows)), flush=True)
    for repo, ref in original.items():
        git(repo, "checkout", "--quiet", "--force", ref)
    scored = [r for r in out if "error" not in r]
    return {
        "dataset": "princeton-nlp/SWE-bench_Lite",
        "slice": "local repos available on the host: %s" % ", ".join(data["repos"]),
        "n": len(out),
        "scored": len(scored),
        "errors": errors,
        "file_recall_at_5": round(
            sum(r["file_recall_at_5"] for r in scored) / max(1, len(scored)), 4),
        "file_recall_at_10": round(
            sum(r["file_recall_at_10"] for r in scored) / max(1, len(scored)), 4),
        "line_recall_at_5": round(
            sum(r["line_recall_at_5"] for r in scored) / max(1, len(scored)), 4),
        "latency_ms": latency_summary(lat),
        "results": out[:30],
    }


def run_codeverify():
    configure_env()
    r = subprocess.run(
        [sys.executable,
         os.path.join(ROOT, "tool_system/codeverify_bench.py")],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
        env=dict(os.environ, PYTHONPATH=ROOT, REBAR_TOTEM="0"))
    payload = None
    for line in (r.stdout or "").splitlines():
        if line.startswith("JSON "):
            payload = json.loads(line[5:])
    if payload is None:
        return {"error": (r.stderr or r.stdout)[-1000:], "returncode": r.returncode}
    payload["returncode"] = r.returncode
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/multibench-results/code.json")
    ap.add_argument("--swe-limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    result = {
        "pillar": "7. Code Understanding & Bug Finding",
        "swebench_lite_localization": run_swe(args.swe_limit),
        "codeverify_bug_suite": run_codeverify(),
        "seconds": round(time.time() - t0, 1),
    }
    write_json(args.out, result)
    print("CODE-DONE %.1fs" % result["seconds"])


if __name__ == "__main__":
    main()
