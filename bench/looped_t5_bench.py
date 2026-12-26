#!/usr/bin/env python3
"""CPU latency / RSS harness for the looped T5 Rust runtime (f16 vs int8)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rss_kb(pid: int, field: str = "VmRSS") -> int:
    try:
        for line in open("/proc/%d/status" % pid):
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except Exception:
        pass
    return 0


class Server:
    def __init__(self, weights: str, tok: str, int8: bool):
        env = dict(os.environ)
        env["REBAR_T5_INT8"] = "1" if int8 else "0"
        self.t0 = time.time()
        self.p = subprocess.Popen(
            [str(ROOT / "web-rs/target/release/web_serve"), "--no-qa",
             "--t5-weights", weights, "--t5-tokenizer", tok],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=env)
        self.call({"op": "tokenize", "text": "x"})
        self.load_s = time.time() - self.t0

    def call(self, payload):
        self.p.stdin.write(json.dumps(payload) + "\n")
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        return json.loads(line) if line else {}

    def close(self):
        try:
            self.p.terminate()
        except Exception:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tokenizer", default="models/web_runtime/t5/tokenizer.json")
    ap.add_argument("--sources", default="data/answer_head_pairs_pilot/val.jsonl")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--loops", default="1,2,3,4")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = []
    with open(args.sources) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if len(rows) >= args.n:
                    break
    sources = [r["prompt"] for r in rows]
    loops_list = [int(x) for x in args.loops.split(",") if x.strip()]
    result = {"weights": args.weights, "n": len(sources), "runs": {}}
    for int8 in (False, True):
        name = "int8" if int8 else "f16"
        srv = Server(args.weights, args.tokenizer, int8)
        load_s = srv.load_s
        rss_load = rss_kb(srv.p.pid)
        per = {}
        for k in loops_list:
            ms = []
            words = []
            texts = []
            for src in sources:
                r = srv.call({"op": "gen", "source": src, "loops": k})
                ms.append(float(r.get("ms", 0.0)))
                text = r.get("text", "")
                words.append(len(text.split()))
                texts.append(text)
            per[str(k)] = {
                "median_ms": round(statistics.median(ms), 1),
                "min_ms": round(min(ms), 1),
                "max_ms": round(max(ms), 1),
                "words_mean": round(statistics.mean(words), 1),
            }
            result["runs"].setdefault(name, {})["texts_k%d" % k] = texts
        result["runs"][name].update({
            "load_s": round(load_s, 2),
            "rss_load_mb": round(rss_load / 1024.0, 1),
            "rss_hwm_mb": round(rss_kb(srv.p.pid, "VmHWM") / 1024.0, 1),
            "loops": per,
        })
        srv.close()
        print(name, "load_s", round(load_s, 2), "rss_load_mb", result["runs"][name]["rss_load_mb"],
              "hwm_mb", result["runs"][name]["rss_hwm_mb"])
        for k in loops_list:
            print("  k=%d %s" % (k, per[str(k)]))
    # agreement between f16 and int8
    if "f16" in result["runs"] and "int8" in result["runs"]:
        for k in loops_list:
            a = result["runs"]["f16"].get("texts_k%d" % k, [])
            b = result["runs"]["int8"].get("texts_k%d" % k, [])
            same = sum(1 for x, y in zip(a, b) if x == y)
            result["runs"].setdefault("agreement", {})[str(k)] = "%d/%d" % (same, len(a))
    if args.out:
        json.dump(result, open(args.out, "w"), indent=2)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
