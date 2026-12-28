"""Build V4 retrieval-matched pipeline blueprints (real + synthetic, no BFCL data).

Real rows come from the open controller dataset (mode == "call", 1-4 calls).
For every row the offered functions are the top-10 lexical retrieval matches
over that row's full function list; target tools are forced into the set by
replacing the lowest-ranked non-target candidate when the top-10 is full
(fallbacks are counted and reported).  Synthetic rows are generated from the
same open tool schemas/descriptions with schema-language queries and random
dependency plans, retrieved against the offered pool.  BFCL eval function
names are excluded through training.eval_guard; no BFCL episodes or gold
calls are ever read.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from training.eval_guard import bfcl_eval_function_names, sanitize_tool_name

TOP_K = 10
MAX_CALLS = 4


# ---------------------------------------------------------------- retrieval
def _tokens(text):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def score_tool(query, spec):
    q = _tokens(query)
    name = str(spec.get("name") or "")
    params = spec.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    text = " ".join([name, str(spec.get("description") or ""),
                     " ".join(str(k) for k in (props or {}).keys())])
    overlap = len(q & _tokens(text))
    exact = 3 if name and name.lower() in str(query or "").lower() else 0
    return float(overlap + exact)


def retrieve_topk(query, specs, top_k=TOP_K):
    """Top-k (name, spec) pairs by lexical/schema overlap, deterministic."""
    items = list(specs.items())
    ranked = sorted(items, key=lambda kv: (-score_tool(query, kv[1]), kv[0]))
    return ranked[:max(0, int(top_k))]


def offered_with_targets(query, specs, target, top_k=TOP_K, stats=None):
    """Top-k candidates with every target tool forced in; returns list[spec]."""
    got = retrieve_topk(query, specs, top_k)
    got_names = [name for name, _ in got]
    missing = [t for t in target if t not in got_names]
    if stats is not None:
        for t in target:
            stats["targets_total"] += 1
            if t in got_names:
                stats["targets_in_topk"] += 1
    if missing:
        kept = [(n, s) for n, s in got if n not in missing]
        for t in missing:
            if len(kept) >= top_k:
                # replace the lowest-ranked non-target candidate
                kept.pop()
            kept.append((t, specs[t]))
            if stats is not None:
                stats["fallbacks"] += 1
        kept.sort(key=lambda kv: (-score_tool(query, kv[1]), kv[0]))
        got = kept[:top_k]
    return [spec for _n, spec in got]


# ------------------------------------------------------------------ loading
def _rows(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _eval_excluded(eval_data):
    names = bfcl_eval_function_names(eval_data) if eval_data else set()
    return names, {sanitize_tool_name(n) for n in names}


def _clean(funcs, eval_names, eval_rev):
    out = []
    for fn in funcs or []:
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        name = str(fn["name"])
        if name in eval_names or sanitize_tool_name(name) in eval_rev:
            continue
        out.append(fn)
    return out


def real_rows(path, eval_names, eval_rev, stats=None):
    """Blueprints from open controller rows: mode call, 1-4 calls, deps []."""
    rows = []
    for r in _rows(path):
        if r.get("mode") != "call":
            continue
        calls = [c for c in (r.get("calls") or [])
                 if isinstance(c, dict) and c.get("name")]
        if not (1 <= len(calls) <= MAX_CALLS):
            continue
        funcs = _clean(r.get("functions"), eval_names, eval_rev)
        specs = {str(f["name"]): f for f in funcs}
        if len(specs) < 1:
            continue
        target = [str(c["name"]) for c in calls]
        if any(t not in specs for t in target):
            continue
        target = list(dict.fromkeys(target))
        query = str(r.get("query") or "")
        offered = offered_with_targets(query, specs, target, stats=stats)
        rows.append({"query": query, "functions": offered,
                     "plan": [{"tool": t, "deps": []} for t in target],
                     "mode": "real"})
    return rows


def open_library(path, eval_names, eval_rev):
    """Open tool specs (name -> spec) from controller function lists."""
    lib = {}
    for r in _rows(path):
        for fn in _clean(r.get("functions"), eval_names, eval_rev):
            lib.setdefault(str(fn["name"]), fn)
    return lib


# ---------------------------------------------------------------- synthetic
def _short_desc(fn, limit=140):
    text = " ".join(str(fn.get("description") or fn.get("name") or "").split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0]
    return text


def _param_names(fn):
    params = fn.get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else {}
    return [str(k) for k in (props or {}).keys() if k]


def _synth_query(rng, target):
    """Realistic schema-language query built from descriptions + parameters."""
    descs = [_short_desc(fn) for fn in target]
    paras = _param_names(target[0])
    lead = rng.choice(("I need to", "Help me", "Please", "Can you"))
    if len(target) == 1:
        q = "%s %s" % (lead, descs[0])
        if paras and rng.random() < 0.6:
            q += ", filling in the %s field" % rng.choice(paras)
        return q + "."
    parts = ["%s %s" % (lead, descs[0])]
    for i, fn in enumerate(target[1:], start=1):
        p2 = _param_names(fn)
        if rng.random() < 0.5:
            step = "then use the previous result to %s" % descs[i]
        else:
            step = "and afterwards %s" % descs[i]
        if p2 and rng.random() < 0.4:
            step += " (check the %s field)" % rng.choice(p2)
        parts.append(step)
    return " ".join(parts) + "."


def _synth_deps(rng, k, parallel):
    deps = [[] for _ in range(k)]
    if parallel or k < 2:
        return deps
    for i in range(1, k):
        if rng.random() < 0.6:
            deps[i].append(i - 1)
        if i >= 2 and rng.random() < 0.25:
            deps[i].append(rng.randrange(i))
        deps[i] = sorted(set(d for d in deps[i] if 0 <= d < i))
    return deps


def synth_rows(rng, library, n_multi, n_single, stats=None, pool_extra=12):
    """Synthetic blueprints: plans of length 1-4 with deps, retrieval on pool.

    ``n_multi`` rows have 2-4 calls (mix), ``n_single`` rows have 1 call.
    """
    by_len = {2: 0, 3: 0, 4: 0}
    if n_multi > 0:
        lens = [2, 3, 4]
        counts = [n_multi // 3] * 3
        for i in range(n_multi - 3 * (n_multi // 3)):
            counts[i] += 1
        by_len = dict(zip(lens, counts))
    out = []
    specs_pool = list(library.values())
    if len(specs_pool) < MAX_CALLS:
        raise RuntimeError("open tool library too small")
    plan = ([(k, True) for k, c in by_len.items() for _ in range(c)] +
            [(1, False)] * n_single)
    rng.shuffle(plan)
    for k, parallel in plan:
        target = rng.sample(specs_pool, k)
        tnames = {str(f["name"]) for f in target}
        others = [f for f in specs_pool if str(f["name"]) not in tnames]
        offered_pool = list(target) + rng.sample(
            others, min(pool_extra, len(others)))
        rng.shuffle(offered_pool)
        specs = {str(f["name"]): f for f in offered_pool}
        query = _synth_query(rng, target)
        deps = _synth_deps(rng, k, parallel)
        offered = offered_with_targets(query, specs, [str(f["name"]) for f in target],
                                       stats=stats)
        out.append({"query": query, "functions": offered,
                    "plan": [{"tool": f["name"], "deps": deps[i]}
                             for i, f in enumerate(target)],
                    "mode": "synthetic"})
    return out


# ------------------------------------------------------------------- build
def _dedupe(rows):
    seen = set()
    uniq = []
    for r in rows:
        key = (r["query"], tuple(c["tool"] for c in r["plan"]))
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq


def build_split(real, library, out_path, n_target, min_multi_frac, seed,
                eval_names, eval_rev, stats):
    """Compose the split to hit ``min_multi_frac``: real rows first, synthetic
    multi-call rows fill the multi quota, then singles (real, then synthetic)."""
    rng = random.Random(seed)
    real = _dedupe(real)
    real_multi = [r for r in real if len(r["plan"]) >= 2]
    real_single = [r for r in real if len(r["plan"]) == 1]
    n = int(n_target)
    # small margin so dedupe cannot drop the fraction below the floor
    multi_needed = max(len(real_multi),
                       -(-int((min_multi_frac + 0.01) * n) // 1))
    synth_multi_n = max(0, multi_needed - len(real_multi))
    singles_n = max(0, n - len(real_multi) - synth_multi_n)
    synth_single_n = max(0, singles_n - len(real_single))
    synth = synth_rows(rng, library, synth_multi_n, synth_single_n, stats=stats)
    rows = _dedupe(real_multi + real_single[:singles_n] + synth)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    plans = dict(Counter(len(r["plan"]) for r in rows))
    multi = sum(len(r["plan"]) >= 2 for r in rows)
    names = {str(f["name"]) for r in rows for f in r["functions"]}
    overlap = sorted((names & eval_names) |
                     ({sanitize_tool_name(x) for x in names} &
                      {sanitize_tool_name(x) for x in eval_names}))
    return {"rows": len(rows), "plans": plans,
            "multi_fraction": round(multi / max(1, len(rows)), 4),
            "real": sum(1 for r in rows if r["mode"] == "real"),
            "synthetic": sum(1 for r in rows if r["mode"] == "synthetic"),
            "eval_name_overlap": len(overlap), "out": str(out)}


def build(train_in, valid_in, out_train, out_valid, eval_data="",
          n_train=6000, n_valid=700, min_multi_train=0.5, min_multi_valid=0.5,
          seed=141):
    eval_names, eval_rev = _eval_excluded(eval_data)
    stats_train = Counter({"targets_total": 0, "targets_in_topk": 0, "fallbacks": 0})
    stats_valid = Counter({"targets_total": 0, "targets_in_topk": 0, "fallbacks": 0})
    lib = open_library(train_in, eval_names, eval_rev)
    real_tr = real_rows(train_in, eval_names, eval_rev, stats=stats_train)
    real_va = real_rows(valid_in, eval_names, eval_rev, stats=stats_valid)
    report = {"train": build_split(real_tr, lib, out_train, n_train,
                                   min_multi_train, seed, eval_names, eval_rev,
                                   stats_train),
              "valid": build_split(real_va, lib, out_valid, n_valid,
                                   min_multi_valid, seed + 1, eval_names,
                                   eval_rev, stats_valid),
              "library_tools": len(lib)}
    for split, st in (("train", stats_train), ("valid", stats_valid)):
        report[split]["retrieval"] = {
            "target_in_top10_rate": round(
                st["targets_in_topk"] / max(1, st["targets_total"]), 4),
            "targets_total": st["targets_total"],
            "target_fallbacks": st["fallbacks"],
        }
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-in", required=True)
    ap.add_argument("--valid-in", required=True)
    ap.add_argument("--out-train", required=True)
    ap.add_argument("--out-valid", required=True)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-valid", type=int, default=700)
    ap.add_argument("--min-multi-train", type=float, default=0.5)
    ap.add_argument("--min-multi-valid", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=141)
    ap.add_argument("--eval-data", "--exclude-bfcl-names-from",
                    dest="eval_data", default=None,
                    help="Optional BFCL directory used only to exclude function names.")
    args = ap.parse_args()
    print(json.dumps(build(
        args.train_in, args.valid_in, args.out_train, args.out_valid,
        eval_data=args.eval_data, n_train=args.n_train, n_valid=args.n_valid,
        min_multi_train=args.min_multi_train, min_multi_valid=args.min_multi_valid,
        seed=args.seed), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
