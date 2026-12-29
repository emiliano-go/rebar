#!/usr/bin/env python3
"""What the big loop has been doing: a summary of one or more turn_graphs.jsonl files.

    loop_report.py FILE... [--hours N]

Prints counts, times and codes only, never a request or a reply."""
from __future__ import annotations

import argparse
import collections
import json
import time


def pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else 0.0


def report(turns: list[dict]) -> str:
    status = collections.Counter(t["status"].split(":")[0] for t in turns)
    moves = collections.defaultdict(lambda: {"ms": [], "out": collections.Counter(), "tries": 0})
    stops, refusals, late = collections.Counter(), collections.Counter(), collections.Counter()
    for turn in turns:
        for e in turn.get("loop", ()):
            if "stop" in e:
                stops[e["stop"]] += 1
                continue
            m = moves[e["move"]]
            m["out"][e["outcome"]] += 1
            if "ms" in e:
                m["ms"].append(e["ms"])
            m["tries"] = max(m["tries"], e.get("attempt", 0))
            for j in e.get("judged", ()):
                if j["outcome"] not in ("done", "accepted"):
                    refusals[(e["move"], j["way"], j["stage"] or j["decision"])] += 1
            if e.get("action") == "finish" and e["outcome"] == "done":
                late[(e["move"], e.get("attempt", 1))] += 1
    took = [t["ms"] for t in turns if "ms" in t]
    out = ["turns %d  %s" % (len(turns), "  ".join("%s=%d" % x for x in status.most_common())),
           "turn time ms  p50 %.0f  p95 %.0f  max %.0f" % (pct(took, .5), pct(took, .95), max(took, default=0)),
           "", "%-12s %5s %8s %8s %5s  outcomes" % ("move", "runs", "p50 ms", "p95 ms", "tries")]
    for name, m in sorted(moves.items(), key=lambda x: -sum(x[1]["ms"])):
        out.append("%-12s %5d %8.0f %8.0f %5d  %s" % (
            name, sum(m["out"].values()), pct(m["ms"], .5), pct(m["ms"], .95), m["tries"],
            " ".join("%s=%d" % x for x in m["out"].most_common())))
    for title, counts in (("parts stopped on", stops), ("answered at (move, try)", late),
                          ("refused (move, reading, why)", refusals)):
        out += ["", title] + ["  %4d  %s" % (n, key) for key, n in counts.most_common(12)]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--hours", type=float, default=0, help="only turns this recent")
    args = ap.parse_args()
    since = time.time() - args.hours * 3600 if args.hours else 0
    turns = []
    for path in args.files:
        with open(path, encoding="utf-8") as lines:
            turns += [t for t in map(json.loads, lines) if t.get("ts", 0) >= since]
    print(report(turns))


if __name__ == "__main__":
    main()
