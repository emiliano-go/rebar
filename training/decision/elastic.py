"""Is the loop worth having? Success against step budget, with and without failing tools.

Like a looped model's elastic compute: more steps must buy more solved tasks, and a
transient failure must be something the loop gets past.
"""
from __future__ import annotations

import random

from organ.graph.loop_planner import run_turn
from organ.internal.next_step import State
from organ.internal.next_step_train import load
from training.decision.world import HELDOUT, TRAIN, episode

BUDGETS = (1, 2, 4, 8, 12)


def solve_rate(model, domains, budget: int, flaky: float, episodes: int = 120) -> float:
    rng, noise = random.Random(99), random.Random(7)
    solved = 0
    for _ in range(episodes):
        ep = episode(rng, domains)
        state, ok = State(), True

        def execute(name, args):
            if noise.random() < flaky:
                return {"error": "service temporarily unavailable, try again"}, True
            return ep.execute(name, args)

        for turn, request in enumerate(ep.turns):
            run_turn(model, state, request, ep.tools, execute, max_steps=budget)
            ok = ep.solved(turn) and ok
        solved += ok
    return solved / episodes


def main() -> None:
    model = load("cuda")
    for split, domains in (("seen", TRAIN), ("unseen", HELDOUT)):
        for flaky in (0.0, 0.2):
            row = "  ".join(f"{b}:{solve_rate(model, domains, b, flaky):.2f}" for b in BUDGETS)
            print(f"== elastic {split} flaky={flaky} budget->solved  {row}", flush=True)


if __name__ == "__main__":
    main()
