#!/usr/bin/env python3
"""Run tests/data/reasoner_exam.jsonl through extract -> plan -> reasoner and classify each case.

Stages: extract(sentence) per saved statement (only day-precision dates are stored, as the
reader's docstring asks; --raw-dates keeps every date precision for a diagnostic run), plan(question),
then organ.internal.reasoner.reason over the stored facts with the case's `today`.

Outcomes: right, wrong answer (an answer that differs, or an answer where a refusal was due),
correctly refused, missed (an answer was due and none came, or a refusal was due and none came).
Stage for each non-right case: question (plan returned None or raised), facts (an extracted fact
is missing or spurious, judged from the reasoner's own needs/conflicts and from whether a base
value appears in the statements), reasoning (refused step, clock not wired, or wrong derivation).
The facts/reasoning split for wrong answers is a heuristic, not a gold comparison.

Usage: python3 scripts/measure/reasoner_exam.py [--raw-dates] [--details] [--limit N]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # CPU only, for the latency numbers

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from organ.graph.store import EvidenceStore  # noqa: E402
from organ.internal.reasoner import reason  # noqa: E402

EXAM = ROOT / "tests" / "data" / "reasoner_exam.jsonl"
OUTCOMES = ("right", "wrong answer", "correctly refused", "missed")
STAGES = ("question", "facts", "reasoning")
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def load_cases(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def to_fact(item: dict, raw: bool) -> dict | None:
    """The reasoner's fact form. Non-day dates are dropped unless raw mode is on."""
    if item.get("vtype") == "date" and item.get("precision") != "day" and not raw:
        return None
    return {"entity": item["entity"], "attribute": item["attribute"], "value": item["value"],
            "vtype": item["vtype"], "unit": item.get("unit") or ""}


def provenance_records(store: EvidenceStore, item_id: str) -> list[dict]:
    seen, stack, out = set(), [item_id], []
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        item = store.get(cur)
        if item["kind"] == "record":
            out.append(item)
        stack.extend(item["parents"])
    return out


def value_in_text(value, text: str, vtype: str | None) -> bool:
    """Heuristic: does a base fact value appear in the statements at all?"""
    nums = set(re.findall(r"\d+(?:\.\d+)?", text))
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        s = str(int(value)) if float(value).is_integer() else str(value)
        return s in nums
    if isinstance(value, str) and ISO.match(value):
        y, m, d = (int(p) for p in value.split("-"))
        return str(y) in nums and (str(d) in nums or str(m) in nums)
    return str(value).lower() in text


def answers_of(report, store: EvidenceStore) -> list[tuple[object, str, str]]:
    out = []
    for entry in report.satisfied:
        if "evidence_ids" not in entry:
            continue
        val = store.get(entry["evidence_ids"][0])["value"]
        if isinstance(val, dict):
            out.append((val.get("value"), val.get("unit") or "", entry["goal_id"]))
        else:
            out.append((val, "", entry["goal_id"]))
    return out


def norm(value, unit: str) -> tuple:
    if isinstance(value, bool):
        return ("bool", value, unit)
    if isinstance(value, (int, float)):
        return ("num", float(value), unit)
    return ("text", str(value).strip().lower(), unit)


def need_text(report) -> list[str]:
    out = []
    for entry in report.missing:
        for need in entry.get("needs", []):
            out.append(f"{need.get('attribute', '')} {need.get('why', '')}".lower())
    return out


def run_case(case: dict, heads, raw: bool) -> dict:
    today = dt.date.fromisoformat(case["today"])
    statements = case["statements"]
    exp = case["expect"]
    result = {"id": case["id"], "category": case["category"], "expect": exp["type"],
              "question": case["question"], "stage": "-", "outcome": "", "answers": [],
              "needs": [], "note": ""}

    t0 = time.perf_counter()
    store = EvidenceStore()
    extracted_attrs: set[str] = set()
    dropped = 0
    extracted_detail = []
    for i, text in enumerate(statements, 1):
        for item in heads.extract(text):
            fact = to_fact(item, raw)
            extracted_detail.append(item)
            if fact is None:
                dropped += 1
                continue
            extracted_attrs.add(fact["attribute"])
            store.add("record", fact, "exam.facts", {"uri": f"exam:stmt_{i}"})
    t_extract = time.perf_counter() - t0

    t1 = time.perf_counter()
    try:
        wants = heads.plan(case["question"])
        plan_error = ""
    except Exception as exc:  # a planner or Want-construction failure is a question-stage fault
        wants, plan_error = None, f"plan raised {type(exc).__name__}: {exc}"
    t_plan = time.perf_counter() - t1

    report = None
    if wants:
        try:
            report = reason(store, wants, today=today)
        except Exception as exc:
            plan_error = f"reason raised {type(exc).__name__}: {exc}"
    latency = time.perf_counter() - t0
    result.update({"latency": latency, "t_extract": t_extract, "t_plan": t_plan,
                   "dropped_dates": dropped, "plan_error": plan_error,
                   "goals": [w.rule for w in wants] if wants else None})

    answers = answers_of(report, store) if report is not None else []
    result["answers"] = [(v, u) for v, u, _ in answers]
    needs = need_text(report) if report is not None else []
    result["needs"] = needs
    conflicts = bool(report and report.conflicts)
    refused = bool(report and report.refused)

    et = exp["type"]
    if et == "answer":
        want = sorted(repr(norm(v["value"], v.get("unit", ""))) for v in exp["values"])
        got = sorted(repr(norm(v, u)) for v, u, _ in answers)
        if answers and got == want:
            outcome = "right"
        elif answers:
            outcome = "wrong answer"
        else:
            outcome = "missed"
    elif et == "missing":
        if answers:
            outcome = "wrong answer"
        elif any(exp["attribute"] in n for n in needs):
            outcome = "correctly refused"
        else:
            outcome = "missed"
    elif et == "conflict":
        if answers:
            outcome = "wrong answer"
        elif conflicts:
            outcome = "correctly refused"
        else:
            outcome = "missed"
    else:  # not_reasoning: any answer is a failure, any refusal or no answer is correct
        outcome = "wrong answer" if answers else "correctly refused"
    result["outcome"] = outcome

    if outcome in ("wrong answer", "missed"):
        result["stage"] = assign_stage(outcome, et, wants, report, store, answers,
                                       needs, extracted_attrs, statements, conflicts, refused)
    return result


def assign_stage(outcome, et, wants, report, store, answers, needs, extracted_attrs,
                 statements, conflicts, refused) -> str:
    if wants is None and et != "not_reasoning":
        return "question"
    if outcome == "wrong answer":
        text = " ".join(statements).lower().replace(",", "")
        for entry in report.satisfied if report else []:
            if "evidence_ids" not in entry:
                continue
            for rec in provenance_records(store, entry["evidence_ids"][0]):
                v = rec["value"]
                if isinstance(v, dict) and not value_in_text(v.get("value"), text, v.get("vtype")):
                    return "facts"
        return "reasoning"
    # missed
    if conflicts and et != "conflict":
        return "facts"
    if refused:
        return "reasoning"
    if any("today" in n for n in needs):
        return "reasoning"
    if needs and not any(a in n for n in needs for a in extracted_attrs):
        return "facts"
    return "reasoning"


def summarize(results: list[dict], load_s: float) -> str:
    lines = []
    counts = Counter((r["expect"], r["outcome"]) for r in results)
    lines.append(f"cases: {len(results)}   model load: {load_s:.2f}s")
    lines.append("")
    lines.append(f"{'expected':<14}" + "".join(f"{o:>20}" for o in OUTCOMES) + f"{'total':>8}")
    for et in ("answer", "missing", "conflict", "not_reasoning"):
        row = [counts.get((et, o), 0) for o in OUTCOMES]
        lines.append(f"{et:<14}" + "".join(f"{c:>20}" for c in row) + f"{sum(row):>8}")
    tot = [sum(counts.get((et, o), 0) for et in ("answer", "missing", "conflict",
                                                  "not_reasoning")) for o in OUTCOMES]
    lines.append(f"{'total':<14}" + "".join(f"{c:>20}" for c in tot) + f"{sum(tot):>8}")
    lines.append("")
    stages = Counter(r["stage"] for r in results if r["outcome"] in ("wrong answer", "missed"))
    lines.append("failing stage: " + ", ".join(f"{s}={stages.get(s, 0)}" for s in STAGES))
    lats = [r["latency"] for r in results]
    lines.append("")
    lines.append(f"CPU latency per case (extract+plan+reason): mean {statistics.mean(lats):.3f}s, "
                 f"median {statistics.median(lats):.3f}s, max {max(lats):.3f}s")
    lines.append(f"  extract mean {statistics.mean(r['t_extract'] for r in results):.3f}s, "
                 f"plan mean {statistics.mean(r['t_plan'] for r in results):.3f}s")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dates", action="store_true",
                    help="diagnostic: pass month/year dates to the reasoner unfiltered")
    ap.add_argument("--details", action="store_true", help="print every non-right case")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--heads-file", type=Path, default=None,
                    help="load a reader_heads.py revision from this file instead of "
                         "model/reader_heads.py (weights still come from models/reasoner_heads)")
    args = ap.parse_args()

    if args.heads_file:
        import importlib.util
        sys.path.insert(0, str(args.heads_file.resolve().parent))  # its common.py and train_*.py
        spec = importlib.util.spec_from_file_location("heads_under_test", args.heads_file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module  # dataclasses look the module up by name
        spec.loader.exec_module(module)
        load = module.load
    else:
        from model.reader_heads import load  # imported here so --help works without torch

    cases = load_cases(EXAM)
    if args.limit:
        cases = cases[: args.limit]
    t0 = time.perf_counter()
    if args.heads_file:
        heads = load(models_dir=ROOT / "models" / "reasoner_heads", device="cpu")
    else:
        heads = load(device="cpu")
    load_s = time.perf_counter() - t0

    results = [run_case(c, heads, args.raw_dates) for c in cases]
    print(summarize(results, load_s))
    if args.details:
        print()
        for r in results:
            if r["outcome"] == "right":
                continue
            print(f"{r['id']} [{r['category']}] expect={r['expect']} -> {r['outcome']} "
                  f"(stage {r['stage']}) q={r['question']!r} answers={r['answers']} "
                  f"needs={r['needs']} goals={r['goals']} plan_error={r['plan_error']!r} "
                  f"dropped_dates={r['dropped_dates']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
