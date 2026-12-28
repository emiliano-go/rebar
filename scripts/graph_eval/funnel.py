"""Where does the right answer get lost?  A tracer for any checkout, no product edits.

Every Python function of the engine is watched.  For each question it records whether the
known answer appeared in what went in and in what came out.  Only names, counts and
yes/no are written down: never the question, the answer or any page text.

  funnel.py gaia --repo CHECKOUT --data metadata.parquet --limit 20 --out DIR
  funnel.py web --repo CHECKOUT --limit 40 --out DIR
  funnel.py report --out DIR
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

PARTS = ("tool_system", "organ", "core_py", "model")
INSPECTIONS = 400  # per function and question; later calls are only counted


def texts(value: Any, budget: list[int], depth: int = 0):
    """Strings inside a value, up to a size budget."""
    if budget[0] <= 0 or depth > 4:
        return
    if isinstance(value, str):
        budget[0] -= len(value)
        yield value
    elif isinstance(value, bytes):
        budget[0] -= len(value)
        yield value.decode("utf-8", "ignore")
    elif isinstance(value, dict):
        for item in list(value.values())[:200]:
            yield from texts(item, budget, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value[:400]:
            yield from texts(item, budget, depth + 1)
    else:
        for name in ("title", "text", "snippet", "content", "answer"):
            item = getattr(value, name, None) if hasattr(value, "__dict__") else None
            if isinstance(item, str):
                yield from texts(item, budget, depth + 1)


class Funnel:
    def __init__(self, repo: Path) -> None:
        self.roots = tuple(str(repo / p) + "/" for p in PARTS)
        self.lock = threading.Lock()
        self.reset("")

    def reset(self, answer: str) -> None:
        answer = answer.strip().lower()
        self.pattern = (re.compile(r"(?<![a-z0-9])" + re.escape(answer) + r"(?![a-z0-9])")
                        if answer else None)
        self.seen: dict[str, dict[str, Any]] = {}
        self.order = 0
        self.started: dict[int, float] = {}

    def has(self, value: Any) -> bool:
        if self.pattern is None:
            return False
        return any(self.pattern.search(t.lower()) for t in texts(value, [2_000_000]))

    def profile(self, frame, event: str, arg: Any) -> None:
        if event not in ("call", "return"):
            return
        code = frame.f_code
        if not code.co_filename.startswith(self.roots) or code.co_name.startswith("<"):
            return
        key = f"{Path(code.co_filename).stem}.{code.co_qualname}"
        with self.lock:
            row = self.seen.get(key)
            if row is None:
                self.order += 1
                row = self.seen[key] = {"at": self.order, "calls": 0, "ms": 0.0,
                                        "in": False, "out": False, "empty": 0}
        if event == "call":
            row["calls"] += 1
            self.started[id(frame)] = time.perf_counter()
            if row["calls"] <= INSPECTIONS and not row["in"]:
                names = code.co_varnames[:code.co_argcount + code.co_kwonlyargcount]
                row["in"] = self.has([frame.f_locals.get(n) for n in names if n != "self"])
            return
        began = self.started.pop(id(frame), None)
        if began is not None:
            row["ms"] += (time.perf_counter() - began) * 1000
        if arg is None or (isinstance(arg, (str, list, tuple, dict)) and not arg):
            row["empty"] += 1
        elif row["calls"] <= INSPECTIONS and not row["out"]:
            row["out"] = self.has(arg)

    def __enter__(self) -> "Funnel":
        threading.setprofile(self.profile)
        sys.setprofile(self.profile)
        return self

    def __exit__(self, *exc: Any) -> None:
        sys.setprofile(None)
        threading.setprofile(None)


def run_gaia(args: argparse.Namespace) -> None:
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo / "bench" / "gaia_full"))
    import common
    import pandas as pd
    from gaia_scorer import question_scorer

    common.preflight()
    engine = common.bootstrap_engine()
    frame = pd.read_parquet(args.data)
    rows = [r for i, (_, r) in enumerate(frame.iterrows())
            if i % 2 == (0 if args.parity == "even" else 1)
            and not str(r.get("file_name") or "").strip()
            and str(r["Level"]) in args.levels][:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    funnel = Funnel(repo)
    with open(out / "funnel.jsonl", "w") as log:
        for n, row in enumerate(rows, 1):
            data = out / "work" / row["task_id"]
            data.mkdir(parents=True, exist_ok=True)
            gold = str(row["Final answer"])
            funnel.reset(gold)
            with funnel:
                trace = common.run_gaia_task(engine(user="funnel", data=str(data)),
                                             row["Question"], row["task_id"])
            record = {"task": row["task_id"][:8], "weak_answer": len(gold.strip()) <= 3,
                      "correct": bool(common.score_trace(trace, gold, question_scorer)
                                      .get("strict")),
                      "turns": [{"tool": t.get("tool"), "status": t.get("status"),
                                 "ms": t.get("latency_ms")} for t in trace["turns"]],
                      "functions": funnel.seen}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(f"[{n}/{len(rows)}] {record['task']}", flush=True)


def run_web(args: argparse.Namespace) -> None:
    """BFCL web_search, one question at a time. Same environment as the graph runs."""
    import os

    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common
    for key, value in common.BASELINE_ENV.items():
        os.environ.setdefault(key, value)
    sys.path[:0] = [str(repo), str(repo / "tool_system")]
    from organ.head_registry import apply_defaults
    apply_defaults()
    import bfcl_v4_official as bench

    category = "web_search_no_snippet"
    entries = bench.load_category(category)[:args.limit]
    answers = bench.load_possible_list(category)[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    funnel = Funnel(repo)
    with open(out / "funnel.jsonl", "w") as log:
        for n, (entry, gold) in enumerate(zip(entries, answers), 1):
            first = str(gold[0] if isinstance(gold, (list, tuple)) else gold)
            funnel.reset(first)
            began = time.time()
            with funnel:
                result = bench.run_web_search(category, [entry], [gold], 0)
            record = {"task": str(n), "weak_answer": len(first.strip()) <= 3,
                      "correct": bool(result["rows"][0]["valid"]),
                      "turns": [{"ms": round((time.time() - began) * 1000)}],
                      "functions": funnel.seen}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(f"[{n}/{len(entries)}] correct={record['correct']}", flush=True)


def report(path: Path) -> None:
    """Per question stage: how many still hold the answer after it."""
    rows = [json.loads(line) for line in open(path)]
    strong = [r for r in rows if not r["weak_answer"]]
    print(f"questions {len(rows)}, correct {sum(r['correct'] for r in rows)}, "
          f"answers long enough to track {len(strong)}")
    total: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 10**9])
    for row in strong:
        for name, seen in row["functions"].items():
            entry = total[name]
            entry[0] += 1
            entry[1] += seen["in"]
            entry[2] += seen["out"]
            entry[3] = min(entry[3], seen["at"])
    print(f"{'function (in call order)':52s} ran  answer-in  answer-out")
    for name, (ran, inside, outside, _) in sorted(total.items(), key=lambda kv: kv[1][3]):
        if inside or outside:
            print(f"{name:52s} {ran:3d} {inside:10d} {outside:11d}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bench", choices=["gaia", "web", "report"])
    parser.add_argument("--repo")
    parser.add_argument("--data")
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--levels", default="123")
    parser.add_argument("--parity", default="even", choices=["even", "odd"])
    args = parser.parse_args()
    if args.bench == "report":
        report(Path(args.out) / "funnel.jsonl")
        return
    {"gaia": run_gaia, "web": run_web}[args.bench](args)
    report(Path(args.out) / "funnel.jsonl")


if __name__ == "__main__":
    main()
