"""The call head: the input head's design, trained on function calls. One score per offered
tool (does it fit this request, "none" being all below zero) and a span per value.

    python -m training.understand.train_call --data DIR --rows 40000 --steps 12000 [--out SCRATCH]

Trained by train-rs, scored through the serving path on tools never trained on. Without --out it
replaces the served model.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

from safetensors.numpy import load_file

from model.input_rust import RustInput
from organ.graph.call_head import FOLDER
from training import rust_fit
from training.understand import batches
from training.understand.batches import token_span

PER_ROW = 6
LOOPS, RANK = 3, 16
WEIGHTS = (0.3, 0.6, 1.0)  # every pass is graded, the last one most


def tool_line(tool: dict) -> str:
    return f"{tool['name']}: {tool['description'][:200]}"


def value_line(tool: str, param: dict, k: int = 1) -> str:
    nth = f"for call {k}, " if k > 1 else ""
    return nth + (f"which words give the {param['name'].replace('_', ' ')} ({param['type']}: "
            f"{param['description'][:100]}) for {tool}?")


def load_rows(data: Path, limit: int) -> tuple[list[dict], list[dict]]:
    train = [json.loads(x) for x in (data / "xlam_train.jsonl").read_text().splitlines()]
    test = [json.loads(x) for x in (data / "xlam_test.jsonl").read_text().splitlines()]
    random.Random(3).shuffle(train)
    return train[:limit] if limit else train, test


def span_items(row: dict) -> list[tuple[str, str, int, int]]:
    params = {(t["name"], p["name"]): p for t in row["tools"] for p in t["params"]}
    return [(value_line(tool, params[tool, name], *k), row["text"], start, end)
            for tool, name, start, end, *k in row["values"] if (tool, name) in params]


def gap_rows(data: Path, tools: dict) -> list[dict]:
    """Dory's rows in the same shape: our record tools offered to the call head."""
    path = data / "gaps.jsonl"
    rng, out = random.Random(4), []
    cards = {n: {"name": n, "description": t.description,
                 "params": [{"name": f, "type": k.split("@")[0], "description": "",
                             "optional": f not in ("title", "item")} for f, k in t.fields.items()]}
             for n, t in tools.items()}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        name = row["tool"]
        if name is not None and name not in cards:
            continue
        offered = ([cards[name]] if name else []) + \
            rng.sample([c for n, c in cards.items() if n != name], 5)
        rng.shuffle(offered)
        values = []
        for field, value in row["values"].items():
            at = row["text"].lower().find(value.lower())
            if at >= 0:
                values.append([name, field, at, at + len(value)])
        out.append({"job": row["job"], "text": row["text"], "tools": offered,
                    "called": [name] if name else [], "values": values})
    return out


def look_rows(data: Path) -> tuple[list[dict], list[dict]]:
    """Messages in the middle of a chat over tools that look alike (lookalike_data): (train, held out)."""
    path = data / "look.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    return [r for r in rows if not r["held"]], [r for r in rows if r["held"]]


def evaluate(model: RustInput, rows: list[dict]) -> dict:
    tally = {k: [0, 0] for k in ("tool set", "no tool fits", "value", "not said", "whole call")}

    def count(key, ok):
        tally[key][0] += bool(ok)
        tally[key][1] += 1

    for row in rows:
        texts = [row["text"]] * len(row["tools"])
        if not texts:
            continue
        scores = model.scores(texts, [tool_line(t) for t in row["tools"]]).tolist()
        chosen = sorted({t["name"] for t, s in zip(row["tools"], scores) if s > 0})
        ok = chosen == row["called"]
        count("tool set" if row["called"] else "no tool fits", ok)
        items, whole = span_items(row), ok
        if items:
            start, end, offsets, sides = model.spans([i[0] for i in items], [i[1] for i in items])
            for k, (_, _, gold_start, gold_end) in enumerate(items):
                gold = token_span(offsets[k], sides[k], gold_start, gold_end)
                if gold_start >= 0 and gold == (0, 0):
                    continue  # cut off by the length limit
                first = int(start[k].argmax())
                last = first + int(end[k][first:first + 30].argmax()) if first else 0
                right = (first, last) == gold
                count("value" if gold_start >= 0 else "not said", right)
                whole = whole and right
        if row["called"]:
            count("whole call", whole)
    return {k: (round(a / b, 3) if b else None, b) for k, (a, b) in tally.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--out", type=Path, help="scratch directory (default: replace the served model)")
    ap.add_argument("--start", type=Path, help="a model folder to start from")
    a = ap.parse_args()
    rng = random.Random(2)
    from training.understand.train import tools_by_name
    train, test = load_rows(a.data, a.rows)
    gaps = gap_rows(a.data, tools_by_name())
    random.Random(5).shuffle(gaps)
    jobs = sorted({g["job"] for g in gaps})
    exam_jobs = set(random.Random(6).sample(jobs, len(jobs) // 10))  # by job: siblings stay together
    gap_test = [g for g in gaps if g["job"] in exam_jobs]
    train = train + [g for g in gaps if g["job"] not in exam_jobs]
    look, look_test = look_rows(a.data)
    print(f"== look-alike train={len(look)} test={len(look_test)}", flush=True)
    print(f"== data train={len(train)} test={len(test)} gap_test={len(gap_test)}", flush=True)
    if a.start:
        state = rust_fit.from_serving(a.start)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            batches.start_weights(Path(tmp) / "start.safetensors", LOOPS, RANK, 2)
            state = load_file(Path(tmp) / "start.safetensors")

    def one_step():
        firsts, seconds, labels = [], [], []
        for row in rng.sample(train, 4 if look else 6) + rng.sample(look, min(2, len(look))):
            gold = [t for t in row["tools"] if t["name"] in row["called"]]
            rest = [t for t in row["tools"] if t["name"] not in row["called"]]
            offered = gold[:PER_ROW] + rng.sample(rest, min(len(rest), PER_ROW - len(gold[:PER_ROW])))
            firsts += [row["text"]] * len(offered)
            seconds += [tool_line(t) for t in offered]
            labels += [float(t["name"] in row["called"]) for t in offered]
        spans = []
        while len(spans) < 24:
            spans += span_items(rng.choice(look if look and rng.random() < 0.25 else train))
        return [{"kind": "binary", "head": "match", "gold": labels, "rows": batches.rows(firsts, seconds)},
                batches.spans(rng.sample(spans, 24))]

    state = rust_fit.fit(state, (one_step() for _ in range(a.steps)), encoder_lr=4e-5, head_lr=1e-3,
                         steps=a.steps, clip=1.0, divide=sum(WEIGHTS), weights=WEIGHTS)
    model = RustInput(rust_fit.publish(state, FOLDER, a.out))
    print(f"== result unseen_tools {json.dumps(evaluate(model, test[:2000]))}", flush=True)
    print(f"== result our_tools {json.dumps(evaluate(model, gap_test[:2000]))}", flush=True)
    if look_test:
        print(f"== result look_alike {json.dumps(evaluate(model, look_test))}", flush=True)
        if a.start:
            print(f"== before look_alike {json.dumps(evaluate(RustInput(a.start), look_test))}", flush=True)
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
