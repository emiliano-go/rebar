"""Measure call tracing on/off while confirming identical grounded QA output.

Run once with tracing skipped (off) and once with tracing on in isolated
subprocesses, then compare the QA answers and report latency and trace bytes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QUESTION = "Who was Adam's wife?"


def run_once(trace_dir: str | None) -> tuple[dict, float, int, int]:
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env["REBAR_GRAPH_TRACE_CALLS"] = "0"
    env.pop("REBAR_GRAPH_TRACE_DIR", None)
    if trace_dir:
        env.update({
            "REBAR_GRAPH_TRACE_CALLS": "1",
            "REBAR_GRAPH_TRACE_DIR": trace_dir,
            "REBAR_GRAPH_TRACE_MAX_BYTES": "131072",
        })
    code = r'''
import json
from organ.grounded import engine
from organ.grounded.quote import spans

doc = "### doc\nAnd Adam called his wife's name Eve; because she was the mother of all living."
search = lambda q, k: [(doc, "doc")]
out = engine.answer_question("Who was Adam's wife?", search)
print(json.dumps({"status": out.get("status"), "value": out.get("value"), "grounded": out.get("grounded")}, sort_keys=True))
'''
    t0 = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=120)
    elapsed = time.perf_counter() - t0
    if result.returncode != 0:
        raise RuntimeError(result.stderr[-2000:])
    answer = json.loads(result.stdout.strip().splitlines()[-1])
    total_bytes, files = 0, 0
    if trace_dir:
        for path in Path(trace_dir).glob("calls-*.jsonl"):
            files += 1
            total_bytes += path.stat().st_size
    return answer, elapsed, total_bytes, files


def main():
    off, off_time, _, _ = run_once(None)
    with tempfile.TemporaryDirectory(prefix="rebar-calltrace-bench-") as tmp:
        on, on_time, total_bytes, files = run_once(tmp)
        rows = [json.loads(line) for line in
                (Path(tmp) / next(Path(tmp).glob("calls-*.jsonl")).name).read_text().splitlines()
                if line.strip()] if files else []
    assert off == on, (off, on)
    result = {
        "question": QUESTION,
        "answers_identical": True,
        "off": {"seconds": round(off_time, 4), "answer": off},
        "on": {"seconds": round(on_time, 4), "answer": on},
        "trace": {"files": files, "bytes": total_bytes, "records": len(rows),
                  "cap_bytes": 131072},
        "overhead_seconds": round(on_time - off_time, 4),
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    out = Path("/data/agent-work/grounded_training/calltrace_benchmark.json")
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
