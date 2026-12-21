#!/usr/bin/env python3
"""One-episode diagnostic: run an agent, print its calls and the full official
checker verdict (the driver keeps only error_type)."""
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
from sg_agent import SpeculativeAgent  # noqa: E402


def run(agent_cls, entry, category, data_dir):
    funcs, holdout = BO._multi_turn_functions(entry, data_dir)
    agent = agent_cls(entry, category, funcs, holdout)
    decoded = []
    traces = []
    for turn_idx in range(len(entry["question"])):
        if turn_idx in holdout:
            agent.add_functions(holdout[turn_idx])
            query = ""
        else:
            query = BO.user_text({"question": [entry["question"][turn_idx]]})
        decoded.append(agent.turn(query, injected=turn_idx in holdout))
        traces.append({"turn": turn_idx, "query": query,
                       "trace": list(getattr(agent, "trace", []))[-8:]})
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker)
    possible = BO.load_possible_answers(data_dir, category)
    check = multi_turn_checker(decoded, possible.get(entry["id"], []), entry,
                               category, BO.MODEL_NAME)
    return decoded, check, traces


def main():
    BO._prepare_bfcl()
    BO._setup_work()
    data_dir = BO._data_dir()
    category = os.environ.get("SG_CATEGORY") or "multi_turn_base"
    want = os.environ.get("SG_ID") or "multi_turn_base_1"
    instances = BO.load_instances(
        os.path.join(data_dir, "BFCL_v3_%s.json" % category))
    entry = next(e for e in instances if e["id"] == want)
    # one agent per process: the official executor keeps mock instances in
    # module globals keyed by model name, so two agents in one process would
    # share (and mutate) the same state
    which = os.environ.get("SG_AGENT") or "speculative"
    cls = {"baseline": MT.MultiTurnAgent,
           "speculative": SpeculativeAgent}[which]
    decoded, check, traces = run(cls, entry, category, data_dir)
    print("=====", which, "valid=", check.get("valid"),
          check.get("error_type"), check.get("error_message"))
    print("calls:", json.dumps(decoded)[:2000])
    for tr in traces:
        print("turn", tr["turn"], "QUERY:", tr["query"][:200])
        for item in tr["trace"]:
            print("   ", str(item)[:300])
    if check.get("details"):
        print("details:", str(check["details"])[:3000])


if __name__ == "__main__":
    main()
