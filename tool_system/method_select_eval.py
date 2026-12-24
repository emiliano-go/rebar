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


def _orders(selector, query, specs, agent, with_cq=True):
    """Every ranker's order for one clause, computed once.

    The union rankers are the candidate-recall experiment: a method that only
    one ranker finds is still available to the final order when the pool is
    the union of their top-N.
    """
    names = list(specs)
    agent.match_method(query)
    prior = {name: score
             for score, name in getattr(agent, "last_ranked", [])}
    parent = list(prior) + [n for n in names if n not in prior]

    fields = {n: _method_fields(specs[n]) for n in names}
    bm = _BM25({n: (f["name"] + f["desc"] + f["params"] + f["pdesc"])
                for n, f in fields.items()})
    bm_scores = _normalise(bm.scores(_text_tokens(query)))
    bm25 = sorted(names, key=lambda n: (-bm_scores[n], n))

    from core_py.schema_surface import bounded_shortlist
    from organ.function_call_head import _schema_text
    lex = bounded_shortlist(query, list(specs.values()),
                            k=len(specs), expand_to=len(specs))
    lex_scores = lex.get("scores") or {}
    lexical = sorted(names, key=lambda n: (-lex_scores.get(n, 0.0), n))

    sel_scored = selector.rank(query, specs, prior=prior,
                               demote_auxiliary=True)
    sel = [n for n, _s in sel_scored]
    sel_norm = _normalise(dict(sel_scored))
    prior_norm = _normalise(prior)
    orders = {"parent": parent, "bm25": bm25, "lex": lexical, "selector": sel}
    if with_cq:
        cq = selector._cq_scores(query, specs) or {}
        orders["cq"] = sorted(names, key=lambda n: (-cq.get(n, 0.0), n))
    k = int(os.environ.get("BFCL_EVAL_HYBRID_K") or 6)
    orders["hybrid"] = (sorted(sel[:k], key=lambda n: (-prior.get(n, 0.0),
                                                       sel.index(n)))
                        + sel[k:])
    pool = set(parent[:6]) | set(sel[:8]) | set(bm25[:8]) | set(lexical[:8])
    if with_cq:
        pool |= set(orders["cq"][:8])
    rest = [n for n in sel if n not in pool]
    voters = (parent, sel, bm25, lexical) + (
        (orders["cq"],) if with_cq else ())
    votes = {}
    for order in voters:
        for n in order[:8]:
            votes[n] = votes.get(n, 0) + 1
    orders["union"] = (sorted(pool, key=lambda n: (-votes.get(n, 0),
                                                   sel.index(n))) + rest)
    orders["unionp"] = (sorted(pool, key=lambda n: (-prior.get(n, 0.0),
                                                    sel.index(n))) + rest)
    orders["blend"] = sorted(
        names, key=lambda n: (-(0.5 * sel_norm.get(n, 0.0)
                                + 0.5 * prior_norm.get(n, 0.0)), n))
    # reciprocal-rank fusion of the independent rankers: no single ranker has
    # to be right about the scale, only about the neighbourhood
    rrf = {}
    for order in voters + (sel,):
        for rank, n in enumerate(order):
            rrf[n] = rrf.get(n, 0.0) + 1.0 / (10.0 + rank)
    orders["rrf"] = sorted(names, key=lambda n: (-rrf.get(n, 0.0), n))
    # class expansion: a method that fits the request often shares its mock
    # API with one that already ranked; add the whole class, then order it
    classes = {agent.catalogue[m].class_name for m in parent[:6]
               if m in agent.catalogue and agent.catalogue[m].class_name}
    class_pool = [n for n in names
                  if agent.catalogue[n].class_name in classes]
    class_pool += [n for n in pool if n not in class_pool]
    orders["classp"] = (sorted(class_pool, key=lambda n: (-prior.get(n, 0.0),
                                                          sel.index(n)))
                        + [n for n in sel if n not in class_pool])
    return orders, pool


def held_out_names(entry, turn=0):
    """Function names still withheld from the catalogue at ``turn``.

    BFCL ``multi_turn_miss_func`` releases a function at the turn index it
    is keyed under (``missed_function = {"3": ["sort"]}`` means turn 3 adds
    ``sort``).  Before that turn the function is not offered, so a selector
    must not see it as a substitutable candidate.
    """
    out = set()
    for index, names in (entry.get("missed_function") or {}).items():
        try:
            release = int(index)
        except (TypeError, ValueError):
            continue
        if release > turn:
            out.update(str(name) for name in (names or ()))
    return out


def eval_multiturn(selector, limit=0, categories=MT_CATEGORIES, with_cq=True,
                   all_turns=False, query_mode="clause"):
    """Clause-level method selection on the first user turn of each instance."""
    import bfcl_mt_agent as MT

    data_dir = _data_dir()
    modes = (("parent", "bm25", "lex", "cq", "selector", "hybrid",
              "union", "unionp", "blend", "rrf", "classp")
             if with_cq else ("parent", "bm25"))
    pool_stats = {}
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
            gold_turns = answers.get(entry["id"]) or []
            if not gold_turns:
                continue
            turns = range(len(entry["question"])) if all_turns else (0,)
            seen_calls = []
            for turn_no in turns:
                if turn_no >= len(gold_turns):
                    break
                funcs, _holdout = _multi_turn_functions(entry, data_dir,
                                                        turn_no if all_turns
                                                        else 0)
                catalogue = MT.build_catalogue(funcs)
                specs = _method_specs(catalogue)
                agent = _agent(entry, catalogue)
                gold = {str(c).split("(")[0].strip()
                        for c in gold_turns[turn_no]}
                gold &= set(catalogue)
                turn_msgs = entry["question"][turn_no] or []
                if gold and turn_msgs:
                    user = turn_msgs[-1].get("content", "")
                    if all_turns and seen_calls:
                        # teacher-forced conversation state: what the agent
                        # would have executed before this turn
                        context = "Previous calls: " + "; ".join(
                            seen_calls[-6:])
                        user = context + "\nUser: " + user
                    clauses = []
                    for clause in MT.split_clauses(user):
                        clauses.extend(MT.split_conjunctions(clause))
                    clauses = MT._merge_fragments(clauses)
                    for clause in clauses:
                        if not isinstance(clause, str) or not _text_tokens(clause):
                            continue
                        # query_mode "turn" gives every clause the whole turn
                        # as context: the gold set is the turn's call set, so
                        # this is the fair test of how much is retrieval and
                        # how much is attribution
                        q_text = user if query_mode == "turn" else clause
                        orders, pool = _orders(selector, q_text, specs, agent,
                                               with_cq=with_cq)
                        for mode in modes:
                            stats[cat][mode].add(orders[mode], gold)
                        ps = pool_stats.setdefault(cat, [0, 0])
                        ps[0] += len(gold & pool)
                        ps[1] += len(gold)
                seen_calls.extend(str(c) for c in gold_turns[turn_no])
    for cat in categories:
        for mode in modes:
            if stats[cat][mode].n:
                print("%-20s %s" % (cat, stats[cat][mode].line(mode)))
        if cat in pool_stats and pool_stats[cat][1]:
            print("%-20s pool recall (gold in the union): %5.1f%%"
                  % (cat, 100.0 * pool_stats[cat][0] / pool_stats[cat][1]))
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


def _multi_turn_functions(entry, data_dir, turn=0):
    """Function docs offered at ``turn``: held-out functions are withheld."""
    from bfcl_eval.constants.category_mapping import (
        MULTI_TURN_FUNC_DOC_FILE_MAPPING)
    held = held_out_names(entry, turn)
    funcs = []
    for class_name in entry["involved_classes"]:
        doc = MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name]
        path = os.path.join(data_dir, "multi_turn_func_doc", doc)
        if os.path.exists(path):
            funcs.extend(f for f in _load_jsonl(path)
                         if str(f.get("name")) not in held)
    return funcs, held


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
    ap.add_argument("--turns", choices=("first", "all"), default="first")
    ap.add_argument("--query", choices=("clause", "turn"), default="clause")
    ap.add_argument("--embed-cache", default="")
    args = ap.parse_args()
    selector = MethodSelector.from_weights(
        Path(args.weights) if args.weights else None)
    if args.embed_cache:
        _cache_embeddings(selector, Path(args.embed_cache))
    if args.no_cq:
        selector._cq_scores = lambda query, specs: None
    if args.mt:
        eval_multiturn(selector, limit=args.mt_limit, with_cq=not args.no_cq,
                       all_turns=(args.turns == "all"),
                       query_mode=args.query)
    for cat in args.selection:
        eval_selection(selector, category=cat, limit=args.selection_limit)


if __name__ == "__main__":
    main()
