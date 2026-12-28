"""Draft then verify, for the graph loop: can the ranker name a turn's whole chain of tools
before any result exists?  A high match rate would let the loop draft ahead and check in bulk.
"""
from __future__ import annotations

import copy
import random

from organ.graph.loop_planner import PER_PART, asks, choose_tool, run_turn
from organ.internal import goals, observe
from organ.internal.next_step import FINISH, Done, State
from organ.internal.next_step_train import load
from training.decision.world import HELDOUT, TRAIN, episode, ops_episode


def draft(model, state: State, request: str, tools) -> list[str]:
    """Tool names chosen step by step with every earlier call assumed to have worked."""
    state = copy.deepcopy(state)
    state.requests.append(request)
    state.turn_start = len(state.done)
    listing = observe.observer(tools)
    offered = [t for t in tools if t["name"] != listing]
    out: list[str] = []
    parts = goals.split(request)
    for part in parts:
        if len(parts) > 1 and not asks(model, request, part):
            continue
        state.focus = part
        for _ in range(PER_PART):
            name = choose_tool(model, state, offered)[0][1]
            if name == FINISH or len(out) >= 10:
                break
            out.append(name)
            state.done.append(Done(name, {}, "ok"))
    return out


def main() -> None:
    model = load("cpu")
    for label, domains in (("seen domains", TRAIN), ("unseen domains", HELDOUT), ("file tasks", "ops")):
        rng = random.Random(99)
        turns = same = accepted = steps = 0
        for _ in range(60):
            ep = ops_episode(rng) if domains == "ops" else episode(rng, domains)
            state = State()
            for request in ep.turns:
                guess = draft(model, state, request, ep.tools)
                made = [n for n, _ in run_turn(model, state, request, ep.tools, ep.execute)]
                prefix = 0
                while prefix < min(len(guess), len(made)) and guess[prefix] == made[prefix]:
                    prefix += 1
                turns += 1
                same += guess == made
                accepted += prefix
                steps += len(made)
        print(f"== draft {label}: whole turn matches {same / turns:.2f}, "
              f"steps kept before first mismatch {accepted / max(1, steps):.2f} "
              f"({turns} turns, {steps} steps)", flush=True)


if __name__ == "__main__":
    main()
