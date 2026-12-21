#!/usr/bin/env python3
"""Attribution probe: substitute ground-truth calls at selected turns and see
whether the episode then passes the official checker.

This is a diagnostic only (it reads the possible_answer file to locate the
gate); no rule in the agent ever sees it.

  SG_CATEGORY=multi_turn_base SG_LIMIT=40 python oracle_probe.py
"""
import ast
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
while not os.path.isdir(os.path.join(ROOT, "tool_system")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, HERE)

import bfcl_official as BO            # noqa: E402
import bfcl_mt_agent as MT            # noqa: E402
from bfcl_mt_agent import Call        # noqa: E402


class OracleAgent(MT.MultiTurnAgent):
    """The parent agent, with ground-truth calls at a chosen set of turns."""

    def __init__(self, entry, category, func_docs, holdout=None,
                 oracle_turns=(), gold=None, namespace=""):
        super().__init__(entry, category, func_docs, holdout)
        self.oracle_turns = set(oracle_turns)
        self.gold = gold or []
        if namespace:
            # the official executor keeps instances in module globals keyed
            # by model name; a variant needs its own namespace or it inherits
            # the state of the variant that ran before it
            self.env.model_name = "mt_agent_%s_%s" % (
                MT.snake(entry["id"]), namespace)
            self.env.execute([])

    def turn(self, user_text, injected=False):
        idx = self.turn_no
        if idx not in self.oracle_turns:
            return super().turn(user_text, injected)
        self.turn_no += 1
        self.turn_text = str(user_text or "")
        self.trace = []
        calls = (self.gold[idx] if idx < len(self.gold) else []) or []
        for text in calls:
            node = ast.parse(text, mode="eval").body
            name = node.func.id
            args = {}
            for kw in node.keywords:
                try:
                    args[kw.arg] = ast.literal_eval(kw.value)
                except Exception:
                    args[kw.arg] = None
            result = self.env.execute([text])[0]
            self.facts.record(self.turn_no, Call(name, args), result)
        return [list(calls)] if calls else []


def main():
    BO._prepare_bfcl()
    BO._setup_work()
    data_dir = BO._data_dir()
    category = os.environ.get("SG_CATEGORY") or "multi_turn_base"
    limit = int(os.environ.get("SG_LIMIT") or 0)
    instances = BO.load_instances(
        os.path.join(data_dir, "BFCL_v3_%s.json" % category))
    if limit:
        instances = instances[:limit]
    possible = BO.load_possible_answers(data_dir, category)
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker)

    variants = {"baseline": set(), "oracle_all": {0, 1, 2, 3, 4, 5, 6, 7}}
    max_turns = max(len(e["question"]) for e in instances)
    for t in range(max_turns):
        variants["oracle_t%d" % t] = {t}
        variants["gold_prefix_%d" % t] = set(range(t + 1))
    counts = {k: 0 for k in variants}
    for entry in instances:
        gold = possible.get(entry["id"]) or []
        for name, turns in variants.items():
            funcs, holdout = BO._multi_turn_functions(entry, data_dir)
            agent = OracleAgent(entry, category, funcs, holdout,
                                oracle_turns=turns, gold=gold,
                                namespace=name)
            decoded = []
            for turn_idx in range(len(entry["question"])):
                if turn_idx in holdout:
                    agent.add_functions(holdout[turn_idx])
                    query = ""
                else:
                    query = BO.user_text(
                        {"question": [entry["question"][turn_idx]]})
                decoded.append(agent.turn(query, injected=turn_idx in holdout))
            check = multi_turn_checker(decoded, gold, entry, category,
                                       "%s_%s" % (BO.MODEL_NAME, name))
            counts[name] += 1 if check.get("valid") else 0
    total = len(instances)
    for name, count in counts.items():
        print("%-16s %4d/%4d = %6.2f%%" % (name, count, total,
                                          100.0 * count / max(1, total)))
    out = os.environ.get("SG_JSON") or os.path.join(
        os.environ.get("TMPDIR") or "/tmp", "oracle-probe.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"category": category, "total": total, "counts": counts}, fh)
    print("PROBE_JSON", out)


if __name__ == "__main__":
    main()
