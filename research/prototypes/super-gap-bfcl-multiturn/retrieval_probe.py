#!/usr/bin/env python3
"""Method-retrieval probe on turn 0 of BFCL multi-turn.

Compares three rankers over the turn's function catalogue, scoring each
clause against the methods the ground-truth call uses (gold is read here for
evaluation only):

  parent   the existing hand-weighted overlap in bfcl_mt_agent.match_method
  bm25     Okapi BM25 over name + description + parameter names/descriptions
  tfidf    cosine over the same fields with sublinear term frequency

Reported per clause: top-1 accuracy, MRR, and recall@3.  Recall@3 is the
interesting number for a speculative planner: it is the share of clauses
where a replay-based verifier has the right candidate available at all.

  SG_CATEGORY=multi_turn_base SG_LIMIT=200 python retrieval_probe.py
"""
import json
import math
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, HERE)

import bfcl_official as BO            # noqa: E402
import bfcl_mt_agent as MT            # noqa: E402


def _tok(text):
    return MT.stems(text)


def _doc(method):
    parts = [method.name, method.description]
    for p in method.params:
        parts.append(p)
        parts.append(method.param_desc(p))
    return _tok(" ".join(parts))


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.avg = sum(len(d) for d in docs.values()) / max(1, len(docs))
        self.df = Counter()
        for d in docs.values():
            for t in set(d):
                self.df[t] += 1
        self.n = len(docs)

    def score(self, q, doc):
        s = 0.0
        counts = Counter(doc)
        for t in q:
            if t not in counts:
                continue
            idf = math.log(1 + (self.n - self.df[t] + 0.5) /
                           (self.df[t] + 0.5))
            tf = counts[t]
            s += idf * tf * (self.k1 + 1) / (
                tf + self.k1 * (1 - self.b + self.b * len(doc) / self.avg))
        return s


class TFIDF:
    def __init__(self, docs):
        self.docs = docs
        self.df = Counter()
        for d in docs.values():
            for t in set(d):
                self.df[t] += 1
        self.n = len(docs)

    def score(self, q, doc):
        counts = Counter(doc)
        s = 0.0
        for t in q:
            if t not in counts:
                continue
            idf = math.log((1 + self.n) / (1 + self.df[t])) + 1
            s += idf * (1 + math.log(counts[t]))
        return s / (len(doc) ** 0.5 or 1)


def main():
    BO._prepare_bfcl()
    data_dir = BO._data_dir()
    category = os.environ.get("SG_CATEGORY") or "multi_turn_base"
    limit = int(os.environ.get("SG_LIMIT") or 0)
    instances = BO.load_instances(
        os.path.join(data_dir, "BFCL_v3_%s.json" % category))
    if limit:
        instances = instances[:limit]
    possible = BO.load_possible_answers(data_dir, category)
    stats = {name: {"top1": 0, "rr": 0.0, "r3": 0, "n": 0}
             for name in ("parent", "bm25", "tfidf")}
    for entry in instances:
        funcs, _hold = BO._multi_turn_functions(entry, data_dir)
        catalogue = MT.build_catalogue(funcs)
        gold_turns = possible.get(entry["id"]) or []
        if not gold_turns:
            continue
        user = BO.user_text({"question": [entry["question"][0]]})
        gold_methods = set()
        for call in gold_turns[0]:
            gold_methods.add(call.split("(")[0].strip())
        if not gold_methods:
            continue
        clauses = []
        for clause in MT.split_clauses(user):
            clauses.extend(MT.split_conjunctions(clause))
        clauses = MT._merge_fragments(clauses)
        docs = {name: _doc(m) for name, m in catalogue.items()}
        bm, tf = BM25(docs), TFIDF(docs)
        agent = _Agent(entry, category, funcs)
        for clause in clauses:
            if not isinstance(clause, str):
                continue
            q = _tok(clause)
            if not q:
                continue
            ranked = {}
            best = agent.match_method(clause)
            ranked["parent"] = [best.name] if best else []
            ranked["bm25"] = [n for n in sorted(
                docs, key=lambda n: -bm.score(q, docs[n]))]
            ranked["tfidf"] = [n for n in sorted(
                docs, key=lambda n: -tf.score(q, docs[n]))]
            for name, order in ranked.items():
                st = stats[name]
                st["n"] += 1
                hit = next((i for i, m in enumerate(order)
                            if m in gold_methods), None)
                if hit is not None:
                    st["rr"] += 1.0 / (hit + 1)
                    st["r3"] += 1 if hit < 3 else 0
                    st["top1"] += 1 if hit == 0 else 0
    for name, st in stats.items():
        n = max(1, st["n"])
        print("%-7s n=%4d top1=%5.1f%%  MRR=%.3f  recall@3=%5.1f%%"
              % (name, st["n"], 100.0 * st["top1"] / n, st["rr"] / n,
                 100.0 * st["r3"] / n))


class _Agent(MT.MultiTurnAgent):
    """Only the matcher is used; the environment is never executed."""

    def __init__(self, entry, category, funcs):
        self.catalogue = MT.build_catalogue(funcs)
        self.classes = list(entry.get("involved_classes") or [])
        self.turn_text = ""
        self.facts = MT.Facts()
        self.env = _NoEnv()

    def available(self):
        return self.catalogue


class _NoEnv:
    instances = {}


if __name__ == "__main__":
    main()
