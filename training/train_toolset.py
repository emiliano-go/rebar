#!/usr/bin/env python3
"""Train and evaluate the set-level tool selector on open data.

Training data is the public MCP-Atlas task set (prompt + enabled tool menu +
a trajectory).  Each trajectory contributes one co-invocation hyperedge (the
distinct tools it called) and one example (query, menu, gold set).  Nothing
here reads BFCL or any other benchmark: a tool is its own schema text and a
set is whatever was called together.

Splits are by task hash (20% held out), so the held-out number measures
generalisation to unseen tasks.  A second report stratifies by whether the
gold set contains a tool never called in training - the zero-shot case the
hashed token representation is supposed to carry.

Run: python3 training/train_toolset.py [--epochs 20] [--out models/toolset/toolset.bin]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from organ.toolset_select import (  # noqa: E402
    ToolSetSelector, text_tokens, spec_tokens, rust_available,
)

ATLAS = os.environ.get("MCP_ATLAS_DATA", "/data/mcp-atlas-dataset/MCP-Atlas.parquet")
ATLAS_TOOLS = os.environ.get("MCP_ATLAS_TOOLS", "/data/mcp-atlas-dataset/tools_list.json")


def _is_holdout(task_id):
    return int(hashlib.sha1(str(task_id).encode()).hexdigest()[:2], 16) % 5 == 0


def load_rows():
    import pandas as pd
    df = pd.read_parquet(ATLAS)
    return df


def tool_specs():
    try:
        with open(ATLAS_TOOLS) as f:
            specs = json.load(f)
    except OSError:
        return {}
    out = {}
    for spec in specs:
        name = spec.get("name")
        if name:
            out[name] = spec
    return out


def parse_row(row, specs):
    """(query tokens, menu names, gold names, all called names)."""
    menu = json.loads(row["ENABLED_TOOLS"])
    menu = [str(m) for m in menu]
    called = []
    try:
        traj = json.loads(row["TRAJECTORY"])
    except Exception:
        traj = []
    for msg in traj if isinstance(traj, list) else []:
        for call in (msg.get("tool_calls") or []) if isinstance(msg, dict) else []:
            fn = (call or {}).get("function") or {}
            name = fn.get("name")
            if name:
                called.append(str(name))
    menu_set = set(menu)
    gold = []
    for name in called:
        if name in menu_set and name not in gold:
            gold.append(name)
    return text_tokens(row["PROMPT"]), menu, gold, called


def lexical_rank(q, menu, id_to_name, tokens_by_id):
    """Token-overlap baseline over the same tokenisation, for a fair read."""
    qset = set(q)
    scored = []
    for tid in menu:
        toks = tokens_by_id.get(tid, ())
        overlap = sum(1 for t in toks if t in qset)
        denom = math.sqrt(max(1, len(toks)))
        scored.append((id_to_name[tid], overlap / denom))
    scored.sort(key=lambda x: -x[1])
    return scored


def recall_at(ranked_names, gold, k):
    top = set(ranked_names[:k])
    return sum(1 for g in gold if g in top) / max(1, len(gold))


def mrr(ranked_names, gold):
    gs = set(gold)
    for i, name in enumerate(ranked_names):
        if name in gs:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(sel, examples, id_to_name, label, py_sel=None, tokens_by_id=None):
    """Rank/set metrics for one split.  ``examples``: (q, menu ids, gold ids)."""
    n = len(examples)
    if n == 0:
        return {"split": label, "tasks": 0}
    r1 = r4 = r6 = 0.0
    m = 0.0
    exact = 0
    lex_r1 = lex_r4 = lex_r6 = 0.0
    lex_m = 0.0
    lex_exact = 0
    lat_rank = []
    lat_select = []
    py_delta = []
    for q, menu, gold in examples:
        gold_names = [id_to_name[g] for g in gold]
        t0 = time.perf_counter()
        ranked = sel.rank(q, menu, k=max(1, len(gold)), beam=8)
        lat_rank.append(time.perf_counter() - t0)
        names = [id_to_name[t] for t, _s in ranked]
        r1 += recall_at(names, gold_names, 1)
        r4 += recall_at(names, gold_names, 4)
        r6 += recall_at(names, gold_names, 6)
        m += mrr(names, gold_names)
        t0 = time.perf_counter()
        sets = sel.select(q, menu, k=max(1, len(gold)), top_n=1)
        lat_select.append(time.perf_counter() - t0)
        if sets and set(id_to_name[t] for t in sets[0][0]) == set(gold_names):
            exact += 1
        if py_sel is not None:
            py_delta.append(abs(py_sel.score_set(q, gold) - sel.score_set(q, gold)))
        lex = [name for name, _s in lexical_rank(q, menu, id_to_name, tokens_by_id or {})]
        lex_r1 += recall_at(lex, gold_names, 1)
        lex_r4 += recall_at(lex, gold_names, 4)
        lex_r6 += recall_at(lex, gold_names, 6)
        lex_m += mrr(lex, gold_names)
        if set(lex[:len(gold_names)]) == set(gold_names):
            lex_exact += 1
    def med(xs):
        xs = sorted(xs)
        return xs[len(xs) // 2] if xs else 0.0
    out = {
        "split": label,
        "tasks": n,
        "recall@1": round(r1 / n, 4),
        "recall@4": round(r4 / n, 4),
        "recall@6": round(r6 / n, 4),
        "mrr": round(m / n, 4),
        "set_exact": round(exact / n, 4),
        "lexical_recall@1": round(lex_r1 / n, 4),
        "lexical_recall@4": round(lex_r4 / n, 4),
        "lexical_recall@6": round(lex_r6 / n, 4),
        "lexical_mrr": round(lex_m / n, 4),
        "lexical_set_exact": round(lex_exact / n, 4),
        "rank_ms_median": round(med(lat_rank) * 1000, 4),
        "select_ms_median": round(med(lat_select) * 1000, 4),
    }
    if py_delta:
        out["python_parity_max_abs"] = round(max(py_delta), 6)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--beta", type=float, default=0.3)
    ap.add_argument("--l2", type=float, default=1e-4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "toolset", "toolset.bin"))
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    if not rust_available():
        print("ERROR: librebar_organ.so with the toolset ABI is not built")
        return 2
    specs = tool_specs()
    rows = load_rows()
    if args.limit:
        rows = rows.head(args.limit)
    sel = ToolSetSelector(backend="rust")
    id_to_name = {}
    name_to_id = {}
    tokens_by_id = {}
    train_ex = []
    held_ex = []
    seen_tools = set()
    tasks = 0
    for _, row in rows.iterrows():
        q, menu, gold, _called = parse_row(row, specs)
        if not gold or not menu:
            continue
        tasks += 1
        menu_ids = []
        for name in menu:
            if name not in name_to_id:
                toks = spec_tokens(specs.get(name, {"name": name}))
                tid = sel.intern_tool(toks)
                name_to_id[name] = tid
                id_to_name[tid] = name
                tokens_by_id[tid] = toks
            menu_ids.append(name_to_id[name])
        gold_ids = [name_to_id[g] for g in gold]
        if _is_holdout(row["TASK"]):
            held_ex.append((q, menu_ids, gold_ids))
        else:
            train_ex.append((q, menu_ids, gold_ids))
            sel.add_hyperedge(gold_ids)
            sel.add_example(q, menu_ids, gold_ids)
            seen_tools.update(gold_ids)
    print("tasks=%d train=%d held=%d tools=%d hyperedges=%d"
          % (tasks, len(train_ex), len(held_ex), sel.stats()[0], sel.stats()[1]))
    report = sel.train(epochs=args.epochs, lr=args.lr, seed=args.seed,
                       beta=args.beta, l2=args.l2)
    print("train rc=%s" % report)
    sel.save(args.out)
    print("saved %s (%d bytes)" % (args.out, os.path.getsize(args.out)))
    py_sel = ToolSetSelector(backend="python", path=args.out)
    results = [evaluate(sel, held_ex, id_to_name, "heldout", py_sel=py_sel, tokens_by_id=tokens_by_id)]
    zero = [(q, m, g) for (q, m, g) in held_ex if any(t not in seen_tools for t in g)]
    seen = [(q, m, g) for (q, m, g) in held_ex if all(t in seen_tools for t in g)]
    if zero:
        results.append(evaluate(sel, zero, id_to_name, "heldout_zero_shot_gold", tokens_by_id=tokens_by_id))
    if seen:
        results.append(evaluate(sel, seen, id_to_name, "heldout_all_gold_seen", tokens_by_id=tokens_by_id))
    for r in results:
        print(json.dumps(r, sort_keys=True))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1, sort_keys=True)
    sel.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
