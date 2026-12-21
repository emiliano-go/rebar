"""Drive the Rust unified row stream with the finding-36 step counters.

Usage (the matrix in COMMANDS.md):
  RB_STEP_COUNTERS=1 RB_STEP_COUNTERS_OUT=steps-n64-r1.jsonl \
    python serving_bench.py --sessions 64 --cap 64 --seconds 8

Each batch of `--sessions` requests runs through decode_many with
REBAR_SERVE_BATCH=1; fresh batches are submitted until `--seconds` elapse, so
the counters see steady request churn (prefill + decode), not one cold batch.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/data/agent-work/wt-impl-serving")
sys.path.insert(0, HERE)
os.environ.setdefault("RB_THREADS", "1")
os.environ.setdefault(
    "REBAR_DECODER_RS_LIB",
    "/data/agent-work/tmp/serving-target/release/librebar_decoder.so")
os.environ["REBAR_SERVE_BATCH"] = "1"

from step_counters import StepTimer          # noqa: E402
from organ import decoder                  # noqa: E402
from organ import decoder_decode           # noqa: E402

WORDS = ["milk", "timer", "weather", "docs", "paper", "expenses", "meeting",
         "ring buffer", "calendar", "spanish", "shopping", "premix", "band",
         "summary", "prefix", "queue", "kernel", "rows"]


def batch(n, tag):
    return ["%s %s %d %s rows" % (WORDS[(tag + i) % len(WORDS)],
                                 WORDS[(tag + 2 * i) % len(WORDS)],
                                 tag * 100 + i,
                                 WORDS[(tag + 3 * i) % len(WORDS)])
            for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=64)
    ap.add_argument("--cap", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--max-new", type=int, default=32)
    a = ap.parse_args()

    st = decoder._rust()
    pool = st.serving(cap=a.cap)
    if pool is None or not pool.can_batch():
        raise SystemExit("row-stream serving is not available")
    decoder_decode._SERVE_PROBE = lambda **kw: StepTimer(**kw)

    t0 = time.perf_counter()
    tag = 0
    while time.perf_counter() - t0 < a.seconds:
        decoder.decode_many(batch(a.sessions, tag), max_new=a.max_new)
        tag += 1
    wall = time.perf_counter() - t0
    stats = decoder_decode._SERVE_STATS
    print("sessions=%d cap=%d seconds=%.2f batches=%d rows=%d steps=%d "
          "rows_per_step=%.2f rows_per_s=%.0f"
          % (a.sessions, a.cap, wall, tag, stats.get("rows", 0),
             stats.get("steps", 0),
             stats.get("rows", 0) / max(1, stats.get("steps", 0)),
             stats.get("rows", 0) / wall))


if __name__ == "__main__":
    main()
