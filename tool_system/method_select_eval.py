#!/usr/bin/env python3
"""Method-selection evaluation: BFCL multi-turn clauses and BFCL selection.

Two held-out surfaces for the supervised method selector
(``organ/method_select.py``), neither of which is a Savant training source:

* **multi-turn clauses** - each user turn of a BFCL multi-turn instance is
  split into clauses the way ``bfcl_mt_agent`` plans them, the turn's
  function catalogue is the candidate set, and the gold methods of that
  turn's ground-truth calls decide the hit.  Reported per ranker: top-1,
  all-gold@6 and MRR.
* **selection** - BFCL single-call categories (``live_multiple`` by
  default): the instance's own function list is the candidate set and the
  gold function comes from ``possible_answer``.

Rankers compared: the hand-weighted matcher in the multi-turn agent
(``parent``), BM25, the CQ tool head's cosine, and the trained selector.

Usage::

    BFCL_OFFICIAL_DATA=<bfcl_eval>/data python tool_system/method_select_eval.py \\
        --mt-limit 100 --selection live_multiple \\
        --weights organ/method_select.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

import numpy as np  # noqa: E402

from organ.method_select import (  # noqa: E402
    MethodSelector,
    _BM25,
    _method_fields,
    _normalise,
    _text_tokens,
)

MT_CATEGORIES = ("multi_turn_base", "multi_turn_miss_func",
                 "multi_turn_miss_param", "multi_turn_long_context")


def _data_dir():
    env = os.environ.get("BFCL_OFFICIAL_DATA")
    if env:
        return env
    import bfcl_eval
    return os.path.join(os.path.dirname(os.path.abspath(bfcl_eval.__file__)),
                        "data")


def _load_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _gold_map(path):
    return {d["id"]: d["ground_truth"] for d in _load_jsonl(path)}


def _spec_from_method(m):
    return {"name": m.name, "description": m.description,
            "parameters": {"properties": m.properties,
                           "required": m.required}}


def _method_specs(catalogue):
    return {name: _spec_from_method(m) for name, m in catalogue.items()}


class _Stats:
    def __init__(self):
        self.n = 0
        self.top1 = 0
        self.top6 = 0
        self.first1 = 0
        self.any6 = 0
        self.n_gold = 0
        self.rr = 0.0

    def add(self, order, gold):
        """Score one clause: per-gold recall@1/@6 and first-candidate top-1.

        A clause may need several methods (a parallel call), so each gold
        method is scored on its own rank: top1/gold@6 are shares over gold
        methods, first1 is the share of clauses whose first candidate is one
        of them (the number the earlier probe reported).
        """
        self.n += 1
        self.first1 += 1 if order and order[0] in gold else 0
        self.any6 += 1 if gold & set(order[:6]) else 0
        position = {name: i + 1 for i, name in enumerate(order)}
        for name in gold:
            rank = position.get(name)
            self.n_gold += 1
            if rank is None:
                continue
            self.rr += 1.0 / rank
            self.top1 += 1 if rank == 1 else 0
            self.top6 += 1 if rank <= 6 else 0

    def line(self, label):
        n = max(1, self.n)
        g = max(1, self.n_gold)
        return ("%-8s clauses=%4d gold=%4d top1=%5.1f%% gold@6=%5.1f%% "
                "first1=%5.1f%% any@6=%5.1f%% ceil_top1=%5.1f%% MRR=%.3f"
                % (label, self.n, self.n_gold, 100.0 * self.top1 / g,
                   100.0 * self.top6 / g, 100.0 * self.first1 / n,
                   100.0 * self.any6 / n, 100.0 * self.any6 / g,
                   self.rr / g))


def _rank(selector, query, specs, mode, extra):
    names = list(specs)
    if mode == "parent":
        method = extra["agent"].match_method(query)
        return ([method.name] if method else []) + \
            [n for n in names if not method or n != method.name]
    if mode == "bm25":
        fields = {n: _method_fields(specs[n]) for n in names}
        bm = _BM25({n: (f["name"] + f["desc"] + f["params"] + f["pdesc"])
                    for n, f in fields.items()})
        scores = _normalise(bm.scores(_text_tokens(query)))
        return sorted(names, key=lambda n: (-scores[n], n))
    if mode == "cq":
        cq = selector._cq_scores(query, specs) or {}
        return sorted(names, key=lambda n: (-cq.get(n, 0.0), n))
    if mode in ("selector", "hybrid"):
        extra["agent"].match_method(query)
        prior = {name: score
                 for score, name in getattr(extra["agent"], "last_ranked", [])}
        ranked = [n for n, _s in selector.rank(query, specs, prior=prior)]
        if mode == "selector":
            return ranked
        # hybrid: the selector decides WHICH methods are plausible (its
        # top k), the hand matcher decides their order
        k = int(os.environ.get("BFCL_EVAL_HYBRID_K") or 6)
        top = ranked[:k]
        top.sort(key=lambda n: (-prior.get(n, 0.0), ranked.index(n)))
        return top + ranked[6:]
    return [n for n, _s in selector.rank(query, specs)]


def eval_multiturn(selector, limit=0, categories=MT_CATEGORIES, with_cq=True):
    """Clause-level method selection on the first user turn of each instance."""
    import bfcl_mt_agent as MT

    data_dir = _data_dir()
    modes = (("parent", "bm25", "cq", "selector", "hybrid")
             if with_cq else ("parent", "bm25"))
    stats = {cat: {m: _Stats() for m in modes} for cat in categories}
    for cat in categories:
        path = os.path.join(data_dir, "BFCL_v3_%s.json" % cat)
        if not os.path.exists(path):
            print("MISSING %s" % path)
            continue
        instances = _load_jsonl(path)
        if limit:
            instances = instances[:limit]
        answers = _gold_map(os.path.join(data_dir, "possible_answer",
                                        "BFCL_v3_%s.json" % cat))
        for entry in instances:
            funcs, _holdout = _multi_turn_functions(entry, data_dir)
            catalogue = MT.build_catalogue(funcs)
            gold_turns = answers.get(entry["id"]) or []
            if not gold_turns:
                continue
            gold = {str(c).split("(")[0].strip() for c in gold_turns[0]}
            gold &= set(catalogue)
            if not gold:
                continue
            user = entry["question"][0][-1].get("content", "") if entry["question"] else ""
            clauses = []
            for clause in MT.split_clauses(user):
                clauses.extend(MT.split_conjunctions(clause))
            clauses = MT._merge_fragments(clauses)
            agent = _agent(entry, catalogue)
            specs = _method_specs(catalogue)
            for clause in clauses:
                if not isinstance(clause, str) or not _text_tokens(clause):
                    continue
                for mode in modes:
                    order = _rank(selector, clause, specs, mode,
                                  {"agent": agent})
                    stats[cat][mode].add(order, gold)
    for cat in categories:
        for mode in modes:
            if stats[cat][mode].n:
                print("%-20s %s" % (cat, stats[cat][mode].line(mode)))
    print("-- aggregate over multi-turn categories --")
    for mode in modes:
        agg = _Stats()
        for cat in categories:
            s = stats[cat][mode]
            agg.n += s.n
            agg.top1 += s.top1
            agg.top6 += s.top6
            agg.first1 += s.first1
            agg.any6 += s.any6
            agg.n_gold += s.n_gold
            agg.rr += s.rr
        if agg.n:
            print(agg.line("MT/" + mode))
    return stats


def _multi_turn_functions(entry, data_dir):
    """Every function doc of the entry's classes (holdouts are not removed:
    the turn-0 catalogue is what the first user turn sees)."""
    from bfcl_eval.constants.category_mapping import (
        MULTI_TURN_FUNC_DOC_FILE_MAPPING)
    funcs = []
    for class_name in entry["involved_classes"]:
        doc = MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name]
        path = os.path.join(data_dir, "multi_turn_func_doc", doc)
        if os.path.exists(path):
            funcs.extend(_load_jsonl(path))
    return funcs, {}


def _agent(entry, catalogue):
    """The parent matcher with the state it needs and no environment."""
    import bfcl_mt_agent as MT

    class _Agent(MT.MultiTurnAgent):
        def __init__(self):
            self.catalogue = catalogue
            self.classes = list(entry.get("involved_classes") or [])
            self.turn_text = ""
            self.facts = MT.Facts()
            self.state = MT.TurnState(turn=0, text="")
            self.last_ranked = []

        def available(self):
            return self.catalogue

    return _Agent()


def eval_selection(selector, category="live_multiple", limit=0):
    """Top-1/top-4 method selection on a BFCL single-call category."""
    import bfcl_run as _bf

    data_dir = _data_dir()
    instances = _load_jsonl(os.path.join(data_dir, "BFCL_v3_%s.json" % category))
    if limit:
        instances = instances[:limit]
    answers = _gold_map(os.path.join(data_dir, "possible_answer",
                                    "BFCL_v3_%s.json" % category))
    modes = ("lex", "cq", "selector")
    stats = {m: _Stats() for m in modes}
    for inst in instances:
        specs_t = _bf._instance_specs(inst["function"])
        specs = {orig: _spec_from_entry(spec) for orig, (spec, _a, _d)
                 in specs_t.items()}
        offered = {orig: specs_t[orig][0]["name"] for orig in specs_t}
        gold = set()
        for item in answers.get(inst["id"]) or []:
            gold |= set(item)
        target = {offered[g] for g in gold if g in offered}
        if not target:
            continue
        query = [m.get("content", "") for m in inst["question"][0]
                 if m.get("role") == "user"][-1]
        from core_py.schema_surface import bounded_shortlist
        lex = bounded_shortlist(query, [specs_t[o][0] for o in specs_t],
                                k=len(specs_t), expand_to=len(specs_t))
        lex_scores = lex.get("scores") or {}
        cq = selector._cq_scores(query, specs) or {}
        sel = selector.scores(query, specs)
        for mode, scores in (("lex", lex_scores), ("cq", cq),
                             ("selector", sel)):
            order = sorted(specs, key=lambda n: (-scores.get(n, 0.0), n))
            stats[mode].add(order, target)
    for mode in modes:
        print("%-20s %s" % (category, stats[mode].line(mode)))
    return stats


def _cache_embeddings(selector, path):
    """Persist CQ embeddings across runs: the same MT methods every time.

    The CQ head caches in-process only, so a repeated evaluation would
    re-embed the whole catalogue; this keeps a plain npz of vectors keyed by
    the text hash instead.
    """
    head = selector._head()
    cache = {}
    if path.is_file():
        data = np.load(path, allow_pickle=True)
        cache = {k: data[k] for k in data.files}
    from organ.function_call_head import _schema_text

    def key(kind, text):
        return hashlib.sha1((kind + text).encode("utf-8")).hexdigest()

    def embed_query(text):
        k = key("q", text)
        if k not in cache:
            cache[k] = np.asarray(head_orig_query(text), dtype=np.float32)
        return cache[k]

    def embed_tool(name, entry):
        k = key("t", _schema_text(name, entry))
        if k not in cache:
            cache[k] = np.asarray(head_orig_tool(name, entry), dtype=np.float32)
        return cache[k]

    head_orig_query, head_orig_tool = head.embed_query, head.embed_tool
    head.embed_query, head.embed_tool = embed_query, embed_tool
    import atexit

    def _save():
        np.savez(path, **cache)

    atexit.register(_save)


def _spec_from_entry(entry):
    fn = entry[0] if isinstance(entry, (tuple, list)) else entry
    return {"name": fn.get("name"), "description": fn.get("description"),
            "parameters": fn.get("parameters") or {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mt-limit", type=int, default=100)
    ap.add_argument("--mt", action="store_true", default=True)
    ap.add_argument("--no-mt", dest="mt", action="store_false")
    ap.add_argument("--selection", action="append", default=[])
    ap.add_argument("--selection-limit", type=int, default=0)
    ap.add_argument("--weights", default="")
    ap.add_argument("--no-cq", action="store_true")
    ap.add_argument("--embed-cache", default="")
    args = ap.parse_args()
    selector = MethodSelector.from_weights(
        Path(args.weights) if args.weights else None)
    if args.embed_cache:
        _cache_embeddings(selector, Path(args.embed_cache))
    if args.no_cq:
        selector._cq_scores = lambda query, specs: None
    if args.mt:
        eval_multiturn(selector, limit=args.mt_limit, with_cq=not args.no_cq)
    for cat in args.selection:
        eval_selection(selector, category=cat, limit=args.selection_limit)


if __name__ == "__main__":
    main()
