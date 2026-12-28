"""Say why each benchmark row failed, from the run's own decision log.

    python scripts/graph_eval/diagnose.py <run folder>

Writes failures.jsonl next to the results (row id, turn id, cause, detail; no questions) and
prints the causes by count. It reads the answers to explain a failure, never to tune anything.
"""
from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

TAKEN = {"math": "math organ", "schedule": "schedule organ", "memory": "memory organ",
         "assistant": "assistant organ", "business": "business organ", "input_act": "input head"}


def turns_of(run: Path) -> list[list[dict]]:
    events: list[dict] = []
    for name in sorted(glob.glob(str(run / "trace" / "graph-trace-*.jsonl"))):
        with open(name, encoding="utf-8") as fh:
            events += [json.loads(line) for line in fh if line.strip()]
    turns: dict[str, list[dict]] = {}
    for event in sorted(events, key=lambda e: e["ts"]):
        if not str(event.get("turn", "")).endswith(":shadow"):
            turns.setdefault(event["turn"], []).append(event)
    return list(turns.values())


def offered(turn: list[dict]) -> set[str]:
    """Tool names the planner showed it was choosing between, if it got that far."""
    names = set()
    for event in turn:
        if event.get("what") == "next_step":
            names |= set(event.get("candidates") or []) - {"finish"}
    return names


def outcome(turn: list[dict]) -> str:
    return next((e.get("outcome") or "" for e in turn if e.get("type") == "turn_end"), "")


def binding(expected: list[dict], made: list[dict]) -> list[str]:
    """What differs between the calls made and the first accepted answer."""
    notes: list[str] = []
    want = [next(iter(c.items())) for c in expected if isinstance(c, dict) and c]
    got = [next(iter(c.items())) for c in made if isinstance(c, dict) and c]
    if len(got) < len(want):
        notes.append("too few calls")
    elif len(got) > len(want):
        notes.append("too many calls")
    left = list(got)
    for name, params in want:
        hit = next((g for g in left if g[0] == name), None)
        if hit is None:
            if got and name not in {g[0] for g in got}:
                notes.append("wrong tool")
            continue
        left.remove(hit)
        have = hit[1] if isinstance(hit[1], dict) else {}
        for key, accepted in params.items():
            if key not in have:
                if "" not in accepted:
                    notes.append("value missing")
            elif have[key] not in accepted and str(have[key]) not in [str(a) for a in accepted]:
                notes.append("value wrong")
        if any(key not in params for key in have):
            notes.append("value not asked for")
    return sorted(set(notes)) or ["differs only in form"]


def parameters(instance: dict) -> dict[str, str]:
    """``tool.parameter`` and ``parameter`` to the declared type."""
    types: dict[str, str] = {}
    for function in instance["function"]:
        for key, spec in (function.get("parameters", {}).get("properties") or {}).items():
            types[f"{function['name']}.{key}"] = types[key] = str(spec.get("type"))
    return types


def bad_values(expected: list, made: list) -> list[tuple[str, str]]:
    """(``missing`` or ``wrong``, ``tool.parameter``) for calls that found their tool."""
    bad = []
    left = [next(iter(c.items())) for c in made if isinstance(c, dict) and c]
    for call in expected:
        if not (isinstance(call, dict) and call):
            continue
        name, params = next(iter(call.items()))
        hit = next((g for g in left if g[0] == name), None)
        if hit is None:
            continue
        left.remove(hit)
        have = hit[1] if isinstance(hit[1], dict) else {}
        for key, accepted in params.items():
            if key not in have and "" not in accepted:
                bad.append(("missing", f"{name}.{key}"))
            elif key in have and str(have[key]) not in [str(a) for a in accepted] \
                    and have[key] not in accepted:
                bad.append(("wrong", f"{name}.{key}"))
    return bad


def explain(category: str, row: dict, turn: list[dict], expected: list) -> tuple[str, str]:
    end = outcome(turn)
    if "irrelevance" in category:
        return "called a tool when none fits", ""
    if row.get("error"):
        return "error", row["error"][:80]
    if end in TAKEN:
        return f"{TAKEN[end]} answered a tool request", ""
    steps = [e for e in turn if e.get("organ") == "decision"]
    skipped = [str(e.get("reason")) for e in steps if e.get("what") == "skip"]
    if not row.get("calls"):
        if any(e.get("what") == "blocked" for e in steps):
            return "call blocked as not asked for", ""
        if skipped:
            return "no call: a required value was not found", skipped[0][:60]
        first = next((e for e in steps if e.get("what") == "next_step"), None)
        if first is not None and first.get("chosen") == "finish":
            return "no call: ranker chose to finish before doing anything", ""
        if first is not None:
            return "no call: a tool was chosen but no call came out", str(first.get("chosen"))
        return "no call: planner never ran", end
    notes = binding(expected, row["calls"])
    head = next((n for n in ("wrong tool", "too few calls", "value missing", "value wrong",
                             "value not asked for", "too many calls") if n in notes), notes[0])
    return f"call made: {head}", ", ".join(notes)


def main(run: Path) -> None:
    common.setup_env()
    import bfcl_v4_official as V4

    files = sorted((p for p in run.glob("*.jsonl") if p.stem != "failures" and p.stat().st_size),
                   key=lambda p: p.stat().st_mtime)
    turns = turns_of(run)
    at, rows_seen, unmatched = 0, 0, 0
    causes: dict[str, collections.Counter] = {}
    by_type: collections.Counter = collections.Counter()
    out_path = run / "failures.jsonl"
    with open(out_path, "w", encoding="utf-8") as out:
        for path in files:
            category = path.stem
            instances = {i["id"]: i for i in V4.load_category(category)}
            names = {k: {f["name"] for f in i["function"]} for k, i in instances.items()}
            answers = V4.load_possible_answers(category) if "irrelevance" not in category else {}
            rows = [json.loads(line) for line in path.open(encoding="utf-8")]
            if not rows:
                continue
            # one client, one request at a time: rows and turns run in the same order. The first
            # turn that offers this category's tools fixes where the category starts.
            for i in range(at, len(turns)):
                if offered(turns[i]) and offered(turns[i]) <= names[rows[0]["id"]]:
                    at = i
                    break
            for row in rows:
                if at >= len(turns):
                    break
                turn, at = turns[at], at + 1
                rows_seen += 1
                if offered(turn) - names[row["id"]]:
                    unmatched += 1
                if row["ok"]:
                    continue
                cause, detail = explain(category, row, turn, answers.get(row["id"], []))
                causes.setdefault(category, collections.Counter())[cause] += 1
                types = parameters(instances[row["id"]])
                wrong = [(kind, key, types.get(key, "?")) for kind, key in
                         bad_values(answers.get(row["id"], []), row.get("calls") or [])]
                if cause.startswith("no call: a required value"):
                    wrong = [("not found", detail, types.get(detail, "?"))]
                by_type.update((kind, type_) for kind, _, type_ in wrong)
                out.write(json.dumps({"id": row["id"], "turn": turn[0]["turn"], "cause": cause,
                                      "detail": detail, "values": wrong}) + "\n")
    total = sum(causes.values(), collections.Counter())
    print(f"rows {rows_seen}, failed {sum(total.values())}, rows whose turn does not match {unmatched}")
    for cause, n in total.most_common():
        print(f"{n:5d}  {100 * n / max(1, sum(total.values())):4.1f}%  {cause}")
    print("bad values by declared type:")
    for (kind, type_), n in by_type.most_common(12):
        print(f"{n:5d}  {kind:9s} {type_}")
    print("by category:")
    for category, counter in causes.items():
        print(f"  {category}: " + "; ".join(f"{n} {c}" for c, n in counter.most_common(3)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
