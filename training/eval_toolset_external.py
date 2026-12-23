#!/usr/bin/env python3
"""External generalisation check: the set organ on BFCL's tool menus.

BFCL is *not* training data and nothing here trains: the model is the one
trained on MCP-Atlas, and this only asks whether its joint set ranking finds
the gold tools in a different catalogue, written by different people, with
different naming styles.  Same metrics as the held-out report, plus the
lexical baseline over the identical tokenisation.

Run (with bfcl_eval importable):
    python training/eval_toolset_external.py --model models/toolset/toolset.bin
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ.toolset_select import (  # noqa: E402
    ToolSetSelector, spec_tokens, text_tokens,
)

CATEGORIES = ("simple", "multiple", "parallel", "parallel_multiple",
              "live_multiple")


def data_dir():
    try:
        import bfcl_eval
        return os.path.join(os.path.dirname(bfcl_eval.__file__), "data")
    except Exception:
        return os.environ.get("BFCL_DATA", "")


def load_json(path):
    """JSON array, or the JSONL the official BFCL files use."""
    with open(path) as f:
        text = f.read()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def user_text(inst):
    turns = inst.get("question") or []
    text = ""
    for turn in turns:
        if isinstance(turn, dict) and turn.get("role") == "user":
            text = turn.get("content") or text
    return text


def gold_names(possible):
    out = []
    for call in possible or []:
        if isinstance(call, dict):
            for name in call:
                if name not in out:
                    out.append(name)
    return out


def recall_at(names, gold, k):
    top = set(names[:k])
    return sum(1 for g in gold if g in top) / max(1, len(gold))


def mrr(names, gold):
    gs = set(gold)
    for i, n in enumerate(names):
        if n in gs:
            return 1.0 / (i + 1)
    return 0.0


def lexical_rank(q, specs, tokens):
    qset = set(q)
    scored = []
    for name in specs:
        toks = tokens[name]
        overlap = sum(1 for t in toks if t in qset)
        scored.append((name, overlap / math.sqrt(max(1, len(toks)))))
    scored.sort(key=lambda x: -x[1])
    return [n for n, _s in scored]


def run_category(path, possible_path, sel, limit=0):
    instances = load_json(path)
    possible = {d["id"]: d["ground_truth"] for d in load_json(possible_path)} \
        if os.path.exists(possible_path) else {}
    if limit:
        instances = instances[:limit]
    rows = {"tasks": 0, "r1": 0.0, "r4": 0.0, "r6": 0.0, "mrr": 0.0,
            "exact": 0, "lex_r1": 0.0, "lex_r4": 0.0, "lex_mrr": 0.0,
            "lat_rank_ms": [], "lat_select_ms": []}
    for inst in instances:
        gold = gold_names(possible.get(inst["id"]))
        funcs = inst.get("function") or []
        if not gold or not funcs:
            continue
        q = text_tokens(user_text(inst))
        ids, name_of, tokens = [], {}, {}
        for fn in funcs:
            name = fn.get("name")
            if not name:
                continue
            toks = spec_tokens(fn)
            tid = sel.intern_tool(toks)
            ids.append(tid)
            name_of[tid] = name
            tokens[name] = toks
        if not ids:
            continue
        rows["tasks"] += 1
        t0 = time.perf_counter()
        ranked = sel.rank(q, ids, k=min(4, max(1, len(gold))), beam=8)
        rows["lat_rank_ms"].append((time.perf_counter() - t0) * 1000)
        names = [name_of[t] for t, _s in ranked]
        rows["r1"] += recall_at(names, gold, 1)
        rows["r4"] += recall_at(names, gold, 4)
        rows["r6"] += recall_at(names, gold, 6)
        rows["mrr"] += mrr(names, gold)
        t0 = time.perf_counter()
        sets = sel.select(q, ids, k=max(1, len(gold)), top_n=1)
        rows["lat_select_ms"].append((time.perf_counter() - t0) * 1000)
        if sets and set(name_of[t] for t in sets[0][0]) == set(gold):
            rows["exact"] += 1
        lex = lexical_rank(q, list(tokens), tokens)
        rows["lex_r1"] += recall_at(lex, gold, 1)
        rows["lex_r4"] += recall_at(lex, gold, 4)
        rows["lex_mrr"] += mrr(lex, gold)
    n = max(1, rows["tasks"])
    def med(xs):
        xs = sorted(xs)
        return round(xs[len(xs) // 2], 4) if xs else 0.0
    return {
        "tasks": rows["tasks"],
        "recall@1": round(rows["r1"] / n, 4),
        "recall@4": round(rows["r4"] / n, 4),
        "recall@6": round(rows["r6"] / n, 4),
        "mrr": round(rows["mrr"] / n, 4),
        "set_exact": round(rows["exact"] / n, 4),
        "lexical_recall@1": round(rows["lex_r1"] / n, 4),
        "lexical_recall@4": round(rows["lex_r4"] / n, 4),
        "lexical_mrr": round(rows["lex_mrr"] / n, 4),
        "rank_ms_median": med(rows["lat_rank_ms"]),
        "select_ms_median": med(rows["lat_select_ms"]),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "toolset", "toolset.bin"))
    ap.add_argument("--data", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    data = args.data or data_dir()
    if not data or not os.path.isdir(data):
        print("ERROR: BFCL data not found; pass --data")
        return 2
    sel = ToolSetSelector(path=args.model)
    out = {}
    for cat in CATEGORIES:
        path = os.path.join(data, "BFCL_v3_%s.json" % cat)
        poss = os.path.join(data, "possible_answer", "BFCL_v3_%s.json" % cat)
        if not os.path.exists(path):
            continue
        out[cat] = run_category(path, poss, sel, args.limit)
        print("%-18s %s" % (cat, json.dumps(out[cat], sort_keys=True)))
    sel.close()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
