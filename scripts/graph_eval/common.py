"""Shared plumbing for graph-routed benchmark runs: env, run directory, progress log.

Run artifacts live outside the repo under /data/agent-work/graph-eval/<run>/:
  trace/                 graph-trace-YYYY-MM-DD.jsonl (organ/graph/trace.py)
  journal/<category>/    one executor journal JSONL per row
  results/<category>.json  finished category results (resume unit)
  progress.log           timestamped progress lines
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN_ROOT = Path("/data/agent-work/graph-eval")

BASELINE_ENV = {
    "REBAR_FASTPATH_LIB": "/home/eclipse/Documents/GitHub/rebar/core-rs/target/release/librebar_core.so",
    "REBAR_BFCL_FUNCTION_PLANNER": "1",
    "REBAR_BFCL_SCHEMA_DECODER_MODE": "fallback",
    "REBAR_FUNCTION_PLANNER_CKPT": "/data/agent-work/tmp/function_planner_gpu2.pt",
    "BFCL_OFFICIAL_DATA": "/data/gorilla/berkeley-function-call-leaderboard/bfcl_eval/data",
}


def setup_env() -> None:
    """Baseline env (as in v4_core.md) and import paths; existing values win."""
    for key, value in BASELINE_ENV.items():
        os.environ.setdefault(key, value)
    for sub in ("tool_system", "."):
        path = str(REPO / sub)
        if path not in os.sys.path:
            os.sys.path.insert(0, path)


class Progress:
    def __init__(self, run_dir: Path) -> None:
        self._path = run_dir / "progress.log"
        run_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, message: str) -> None:
        line = time.strftime("%Y-%m-%dT%H:%M:%S ") + message
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        print(line, flush=True)


def run_dir_for(name: str) -> Path:
    if not name or "/" in name or name.startswith("."):
        raise SystemExit("run name must be a plain directory name")
    return RUN_ROOT / name


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=str)
    os.replace(tmp, path)
