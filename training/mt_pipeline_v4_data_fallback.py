"""Local fallback generator for retrieval-matched V4 pipeline data."""
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

from organ.mt_retrieval import retrieve_specs
from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name
from training.mt_pipeline_data import _task


def _load(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _library(rows, exclude):
    lib = {}
    for r in rows:
        for fn in r.get("functions") or []:
            if isinstance(fn, dict) and fn.get("name") and str(fn["name"]) not in exclude:
                lib.setdefault(str(fn["name"]), fn)
    return list(lib.values())


def _real_rows(inputs, exclude, max_tools=10):
    rows = []
    fallback = total = 0
    for path in inputs:
        for r in _load(path):
            if r.get("mode") != "call":
                continue
            calls = [c for c in (r.get("calls") or [])
                     if isinstance(c, dict) and c.get("name")]
            if not (1 <= len(calls) <= 4):
                continue
            funcs = [f for f in (r.get("functions") or [])
                     if isinstance(f, dict) and f.get("name")]
            names = {str(f["name"]) for f in funcs}
            if names & exclude or {sanitize_tool_name(x) for x in names} & {sanitize_tool_name(x) for x in exclude}:
                continue
            target = [str(c["name"]) for c in calls]
            specs = {str(f["name"]): f for f in funcs}
            if any(t not in specs for t in target):
                continue
            got = retrieve_specs(str(r.get("query") or ""), specs, top_k=max_tools)
            for t in target:
                if t not in got:
                    # insert target, replacing a non-target candidate if full
                    if len(got) >= max_tools:
                        for k in list(got)[::-1]:
                            if k not in target:
                                del got[k]
                                break
                    got[t] = specs[t]
                    fallback += 1
            total += 1
            used = [c for c in target if c in got]
            plan = [{"tool": t, "deps": []} for t in used]
            rows.append({"query": str(r.get("query") or ""),
                         "functions": list(got.values()), "plan": plan,
                         "mode": "real"})
    return rows, {"real_rows": total, "target_fallbacks": fallback}


def build(train_in, valid_in, out_train, out_valid, eval_data="",
          n_train=6000, n_valid=700, seed=123):
    exclude = set(bfcl_eval_function_names(eval_data)) if eval_data else set()
    tr_rows, tr_stats = _real_rows(train_in, exclude)
    va_rows, va_stats = _real_rows(valid_in, exclude)
    all_raw = list(_load(train_in[0]))
    library = _library(all_raw, exclude)
    rng = random.Random(seed)
    for split_rows, n, min_multi, out_path, stats in [
            (tr_rows, n_train, 0.60, out_train, tr_stats),
            (va_rows, n_valid, 0.30, out_valid, va_stats)]:
        rows = list(split_rows)
        target_multi = int(min_multi * n)
        multi = sum(len(r["plan"]) >= 2 for r in rows)
        while len(rows) < n or multi < target_multi:
            k = rng.choices([1, 2, 3, 4], weights=[1, 3, 3, 3])[0]
            k = min(k, 4, len(library))
            target = rng.sample(library, k)
            others = [f for f in library if f["name"] not in {t["name"] for t in target}]
            pool = list(target) + rng.sample(others, min(20, len(others)))
            rng.shuffle(pool)
            base = _task(rng, target, pool)
            specs = {str(f["name"]): f for f in pool}
            got = retrieve_specs(base["query"], specs, top_k=10)
            for t in target:
                if str(t["name"]) not in got:
                    if len(got) >= 10:
                        for kk in list(got)[::-1]:
                            if kk not in {str(x["name"]) for x in target}:
                                del got[kk]
                                break
                    got[str(t["name"])] = t
            plan = base["plan"]
            rows.append({"query": base["query"], "functions": list(got.values()),
                         "plan": plan, "mode": "synthetic"})
            if len(plan) >= 2:
                multi += 1
        seen = set(); uniq = []
        for r in rows:
            key = (r["query"], tuple(c["tool"] for c in r["plan"]))
            if key in seen:
                continue
            seen.add(key); uniq.append(r)
        rows = uniq
        out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats.update({
            "rows": len(rows),
            "plans": dict(Counter(len(r["plan"]) for r in rows)),
            "multi_fraction": round(sum(len(r["plan"]) >= 2 for r in rows) / max(1, len(rows)), 3),
            "out": str(out),
        })
    return {"train": tr_stats, "valid": va_stats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-in", nargs="+", required=True)
    ap.add_argument("--valid-in", nargs="+", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-valid", required=True)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-valid", type=int, default=700)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    print(json.dumps(build(args.train_in, args.valid_in, args.out_train,
                           args.out_valid, args.eval_data, args.n_train,
                           args.n_valid), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
