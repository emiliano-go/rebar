"""xLAM function-calling rows as training rows for the call head: which offered tools fit, and
which words of the request give each value.

    python -m training.understand.call_data --out DIR

A value is labelled only when its text stands in the request. One that does not is left
unlabelled (not taught as "not said"). Whole tools are held out for the test set. Rows that share
a question or a function name with BFCL v3/v4 are dropped, so the benchmark stays unseen.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

try:
    from training.eval_guard import bfcl_eval_function_names, bfcl_eval_questions
except ImportError:  # direct script invocation
    from eval_guard import bfcl_eval_function_names, bfcl_eval_questions

XLAM = Path("/data/agent-work/xlam/xlam_function_calling_60k.json")


def norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def held(name: str) -> bool:
    return int(hashlib.sha1(name.encode()).hexdigest(), 16) % 10 == 0


def benchmark_marks(data=None) -> tuple[set[str], set[str]]:
    """BFCL v3+v4 question/name marks from the shared eval guard."""
    names = {str(name).lower() for name in bfcl_eval_function_names(data)}
    return bfcl_eval_questions(data), names


def row_is_benchmark(row: dict, questions: set[str], names: set[str]) -> bool:
    used = {str(call.get("name", "")).lower()
            for call in json.loads(row.get("answers") or "[]")}
    return norm(row.get("query", "")) in questions or bool(used & names)


def locate(value, text: str):
    """(start, end) of the value's own words in the request, or None."""
    if isinstance(value, str) and value.lstrip().startswith("["):
        try:
            value = json.loads(value)       # some answers write a list as text
        except ValueError:
            pass
    if isinstance(value, list):
        return locate_list(value, text)
    if isinstance(value, (bool, dict)) or value is None:
        return None
    forms = [str(value)]
    if isinstance(value, float) and value.is_integer():
        forms.append(str(int(value)))
    if isinstance(value, int) and abs(value) >= 1000:
        forms.append(f"{value:,}")
    for form in forms:
        if not form.strip():
            continue
        left = r"(?<![A-Za-z0-9])" if form[0].isalnum() else ""
        right = r"(?![A-Za-z0-9])" if form[-1].isalnum() else ""
        found = re.search(left + re.escape(form) + right, text, re.IGNORECASE)
        if found:
            return found.start(), found.end()
    return None


# what may stand between two items of a list: punctuation, brackets, quotes, a joining word
_BETWEEN = re.compile(r"[\s,;&/\"'\[\]()]*(?:\b(?:and|or|to|then)\b)?[\s,;&/\"'\[\]()]*", re.IGNORECASE)


def locate_list(items: list, text: str):
    """(start, end) from the first item to the last, when the request lists them in a row."""
    if not items or any(isinstance(x, (list, dict)) for x in items):
        return None
    for first in range(len(text)):
        spot = locate(items[0], text[first:])
        if spot is None:
            return None
        start, end = first + spot[0], first + spot[1]
        for item in items[1:]:
            gap = _BETWEEN.match(text, end)
            after = locate(item, text[gap.end():])
            if after is None or after[0] != 0:
                break
            end = gap.end() + after[1]
        else:
            return start, end
        first = start
    return None


def tool_of(raw: dict) -> dict:
    params = []
    for name, spec in (raw.get("parameters") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        kind = str(spec.get("type", ""))
        params.append({"name": name, "type": kind.split(",")[0].strip(),
                       "description": str(spec.get("description", "")),
                       "optional": "default" in spec or "optional" in kind.lower()})
    return {"name": raw["name"], "description": str(raw.get("description", "")), "params": params}


def convert(row: dict, rng: random.Random, pool: list[dict]) -> dict:
    tools = [tool_of(t) for t in json.loads(row["tools"])]
    calls = json.loads(row["answers"])
    called = [c["name"] for c in calls]
    offered = {t["name"]: t for t in tools}
    values = []  # [tool, param, start, end, k]; start -1 is "not said"; k counts calls of a tool
    for name in set(called):
        mine = [c for c in calls if c["name"] == name]
        if name not in offered:
            continue
        labelled = []
        for call in mine:
            given = call.get("arguments") or {}
            found = []
            for param in offered[name]["params"]:
                if param["name"] in given:
                    span = locate(given[param["name"]], row["query"])
                    if span:
                        found.append([name, param["name"], *span])
                elif param["optional"]:
                    found.append([name, param["name"], -1, -1])
            labelled.append(found)
        # calls of one tool are numbered in the order their own values appear in the request
        spans_of = [{(v[2], v[3]) for v in found if v[2] >= 0} for found in labelled]
        shared = set.intersection(*spans_of) if len(mine) > 1 and all(spans_of) else set()
        own = [min((a for a, b in s - shared), default=None) for s in spans_of]
        if len(mine) > 1 and any(o is None for o in own):
            continue   # two calls that cannot be told apart by their words
        order = sorted(range(len(mine)), key=lambda i: own[i] or 0)
        for k, i in enumerate(order, 1):
            values += [v + [k] for v in labelled[i]]
        # and one more call than there is: the head has to learn to say there is none
        if rng.random() < 0.6:
            values += [[name, p, -1, -1, len(mine) + 1] for p in dict.fromkeys(v[1] for v in labelled[0])]
    # half the offered sets get other rows' tools as well, so that a lone tool is not a giveaway
    extra = [t for t in rng.sample(pool, 4) if t["name"] not in offered] if rng.random() < 0.5 \
        else []
    kept = tools + extra
    if rng.random() < 0.15:  # nothing fits: the right tools are taken away
        kept = [t for t in kept if t["name"] not in called]
        kept += [t for t in rng.sample(pool, 3) if t["name"] not in called]
        called, values = [], []
    rng.shuffle(kept)
    return {"job": f"xlam-{row['id']}", "text": row["query"], "tools": kept,
            "called": sorted(set(called)), "values": values}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads(XLAM.read_text())
    questions, names = benchmark_marks()
    rng = random.Random(11)
    clean, dropped = [], 0
    for row in rows:
        if row_is_benchmark(row, questions, names):
            dropped += 1
        else:
            clean.append(row)
    pool = {}
    for row in clean:
        for t in json.loads(row["tools"]):
            if not held(t["name"]) and t["name"].lower() not in names:
                pool[t["name"]] = tool_of(t)
    pool = list(pool.values())
    counts = {"train": 0, "test": 0}
    files = {k: (out / f"xlam_{k}.jsonl").open("w") for k in counts}
    for row in clean:
        gold = [c["name"] for c in json.loads(row["answers"])]
        part = "test" if any(held(n) for n in gold) else "train"
        if part == "train":
            row = dict(row, tools=json.dumps([t for t in json.loads(row["tools"])
                                             if not held(t["name"])]))
        files[part].write(json.dumps(convert(row, rng, pool)) + "\n")
        counts[part] += 1
    for fh in files.values():
        fh.close()
    print(f"== converted {counts} dropped_as_benchmark={dropped} of {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
