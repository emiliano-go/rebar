"""Train the next-step ranker on synthetic tasks, then measure it end to end in the loop.

  python -m training.decision.train [--steps N]     train on GPU, then evaluate on CPU
  python -m training.decision.train --eval-only
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from model import rust_encoder

from organ.graph.loop_planner import asks, bind, choose_tool, look, run_turn
from organ.internal import goals, observe
from organ.internal.next_step import (ENCODER, FINISH, FOLDER, HEADS, MAX_LEN, Done, Ranker, State,
                                      Value, fits, tool_text, value_candidates, value_text)
from training import rust_fit
from training.decision import toolace
from training.decision.world import HELDOUT, TRAIN, WORDING, episode, ops_episode

CHATTER = Path(__file__).with_name("chatter.json")


def parts_of(ep):
    """(turn, part, goals that part asks for); part None marks the start of a turn."""
    for turn, request in enumerate(ep.turns):
        yield turn, None, []
        low = [p.lower() for p in ep.phrases[turn]]
        for part in goals.split(request):
            text = part.lower()
            yield turn, part, [g for g, phrase in zip(ep.goals[turn], low)
                               if phrase.strip(" .,").lower() in text or text in phrase]


def part_samples(seed: int, count: int) -> list[tuple[str, list[str], list[int], str]]:
    """(part, [request], [0] when it asks for something, "asks"). Half ask, half do not."""
    rng = random.Random(seed)
    chatter = json.loads(CHATTER.read_text())
    asking = [x for v in WORDING.values() for x in v.get("requests") or []]
    out: list[tuple[str, list[str], list[int], str]] = []
    while len(out) < count:
        ep = episode(rng, TRAIN)
        found: dict[int, list[tuple[str, bool]]] = {}
        for turn, part, wanted in parts_of(ep):
            if part is not None:
                create = "creat" in part.lower() and not wanted  # covered by the move itself
                found.setdefault(turn, []).append((part, bool(wanted) and not create))
        for turn, parts in found.items():
            for part, yes in parts:
                out.append((part, [ep.turns[turn]], [0] if yes else [], "asks"))
        # worded requests and remarks glued together, as people write them
        ask = rng.choice(asking).strip(" .!?")
        ask = ask.replace("X", rng.choice(["notes.txt", "the invoice", "Falcon"])).replace(
            "Y", rng.choice(["archive", "Ana", "Q3"]))
        remark = rng.choice(chatter).strip(" .!?")
        whole = ". ".join(rng.sample([ask, remark], 2))
        out += [(ask, [whole], [0], "asks"), (remark, [whole], [], "asks")]
    return out[:count]


_CALL = re.compile(r"^call ([^(]+)\((.*?)\) (\[[^\]]*\])?\s*: (.*)$", re.DOTALL)


def blur(rows: list, seed: int, share: float = 0.12) -> list:
    """Hide the name, or the description, of some candidates: the ranker must be able to
    judge a tool from either, not from the wording of the names it was trained on."""
    rng = random.Random(seed)

    def one(text: str) -> str:
        found, roll = _CALL.match(text), rng.random()
        if not found or roll >= 2 * share:
            return text
        name, params, notes, desc = found.groups()
        if roll < share and desc:
            name = f"tool_{rng.randrange(40)}"
        else:
            desc = ""
        return f"call {name}({params}) {notes or ''}: {desc}"

    return [(s, [one(c) for c in cands], right, head) if head == "tool" else (s, cands, right, head)
            for s, cands, right, head in rows]


def samples(seed: int, count: int, policy: Ranker | None = None
            ) -> list[tuple[str, list[str], list[int], str]]:
    """(state text, candidate texts, correct indexes, head) from expert-driven episodes.

    The expert takes the correct calls in random order. Sometimes it skips the login first,
    so the failure and the recovery are in the training data too.
    """
    rng = random.Random(seed)
    out: list[tuple[str, list[str], list[int], str]] = []
    while len(out) < count:
        ep = episode(rng, TRAIN)
        state = State()
        listing = observe.observer(ep.tools)
        offered = [t for t in ep.tools if t["name"] != listing]
        stale = bool(listing)
        for turn, part, wanted_goals in parts_of(ep):
            if part is None:  # a new turn begins
                state.requests.append(ep.turns[turn])
                state.turn_start = len(state.done)
                continue
            state.focus = part
            for _ in range(8):
                if stale:
                    look(state, listing, ep.execute)
                stale = False
                gold = ep.next_calls(wanted_goals, turn) if wanted_goals else []
                if (gold and ep.needs_login and not ep.logged_in and rng.random() < 0.3
                        and not any(d.failed for d in state.done)):
                    probe = next((t for t in ep.tools if ep.meta[t["name"]][0] == "find"
                                  and any(g.domain == ep.meta[t["name"]][1]
                                          for g in wanted_goals)), None)
                    if probe:
                        goal = next(g for g in wanted_goals
                                    if g.domain == ep.meta[probe["name"]][1])
                        args = {"name": goal.name}
                        result, failed = ep.execute(probe["name"], args)
                        state.done.append(Done(probe["name"], args, result, failed))
                        stale = bool(listing)
                        continue
                tools = offered + [{"name": FINISH}]
                wanted = {name for name, _ in gold} or {FINISH}
                keep = [t for t in tools if t["name"] in wanted]
                rest = [t for t in tools if t["name"] not in wanted and t["name"] != FINISH]
                if policy is None:
                    picked = rng.sample(rest, min(len(rest), 11 - len(keep)))
                else:  # hard negatives: what the current model would be tempted by
                    ranked = [n for _, n in choose_tool(policy, state, offered)]
                    # below the fit bar the list holds only finish; unlisted tools rank last
                    rest.sort(key=lambda t: ranked.index(t["name"]) if t["name"] in ranked else len(ranked))
                    picked = rest[:6] + rng.sample(rest[6:], min(len(rest[6:]), max(0, 5 - len(keep))))
                cands = keep + picked
                if FINISH not in wanted:
                    cands.append({"name": FINISH})
                rng.shuffle(cands)
                out.append((state.text(), [tool_text(t, state) for t in cands],
                            [i for i, t in enumerate(cands) if t["name"] in wanted], "tool"))
                model_call = None
                if policy is not None and rng.random() < 0.7:  # follow the model's own move
                    top = choose_tool(policy, state, offered)[0][1]
                    if top != FINISH and top not in wanted:
                        tool = next(t for t in ep.tools if t["name"] == top)
                        bound, missing = bind(policy, state, tool)
                        if not missing:
                            model_call = (top, bound)
                if model_call:
                    result, failed = ep.execute(*model_call)
                    ep.note(*model_call, failed)
                    state.done.append(Done(model_call[0], model_call[1], result, failed))
                    stale = bool(listing)
                    continue
                if not gold:
                    break
                name, args = rng.choice(gold)
                tool = next(t for t in ep.tools if t["name"] == name)
                for param, value in args.items():
                    spec = tool["parameters"]["properties"][param]
                    options = [c for c in value_candidates(state) if fits(c.value, spec)[0]]
                    if state.seen is not None and observe.must_exist(name, param):
                        options = [c for c in options if str(c.value) in state.seen]
                    right = [c for c in options if str(c.value) == str(value)]
                    if not right:
                        continue
                    wrong = [c for c in options if str(c.value) != str(value)]
                    pick: list[Value] = right[:1] + rng.sample(wrong, min(len(wrong), 9))
                    rng.shuffle(pick)
                    out.append((state.text(), [value_text(tool, param, c) for c in pick],
                                [i for i, c in enumerate(pick) if str(c.value) == str(value)],
                                "value"))
                result, failed = ep.execute(name, args)
                ep.note(name, args, failed)
                state.done.append(Done(name, args, result, failed))
                stale = bool(listing)
    return out[:count]


def train(steps: int, batch: int = 6, seed: int = 1, resume: bool = False,
          out_dir: Path | None = None) -> Path:
    """Train in `train-rs` and save the model folder (and its ONNX export unless `out_dir`)."""
    # DAgger: states visited by the current model, labelled by the expert
    visited = samples(seed + 1000, steps * batch // 4, policy=Ranker(FOLDER)) if resume else []
    print(f"== data own-rollouts {len(visited)}", flush=True)
    real = toolace.samples(seed, steps * batch * 2 // 5)
    print(f"== data real conversations {len(real)}", flush=True)
    other = toolace.samples(seed, steps * batch // 8, source="glaive")
    print(f"== data glaive {len(other)}", flush=True)
    checks = part_samples(seed, steps * batch // 12)
    used = visited + real + other + checks
    data = blur(used + samples(seed, steps * batch - len(used)), seed)
    random.Random(seed).shuffle(data)
    tokens = rust_fit.Tokens(MAX_LEN, truncation="only_first")
    if resume:  # earlier weights
        state = rust_fit.from_serving(FOLDER)
    else:
        rng = np.random.default_rng(seed)
        state = rust_fit.base_weights(ENCODER)
        for head in HEADS:
            state.update(rust_fit.new_head(head, 384, 1, rng))

    def batches():
        for step in range(steps):
            chunk = data[step * batch:(step + 1) * batch]
            parts = []
            for head in HEADS:
                rows = [r for r in chunk if r[3] == head]
                if rows:  # "value" scores are not calibrated; "asks" has no softmax
                    parts.append({"kind": "sets", "head": head,
                                  "rows": [tokens.row(r[0], c) for r in rows for c in r[1]],
                                  "sizes": [len(r[1]) for r in rows], "right": [r[2] for r in rows],
                                  "softmax": head != "asks", "bce": 2.0 if head != "value" else 0.0})
            yield parts

    state = rust_fit.fit(state, batches(), encoder_lr=5e-5, head_lr=1e-3, steps=steps,
                         clip=1.0, divide=batch)
    return rust_fit.publish(state, FOLDER, out_dir)


def evaluate(model: Ranker, domains: tuple[str, ...], count: int, seed: int,
             use_context: bool, max_steps: int = 10, recover: bool = True) -> dict[str, Any]:
    rng = random.Random(seed)
    solved = turns_ok = turns = 0
    multi = multi_ok = 0
    for _ in range(count):
        ep = ops_episode(rng) if domains == "ops" else episode(rng, domains)
        state = State()
        ok = True
        for turn, request in enumerate(ep.turns):
            run_turn(model, state, request, ep.tools, ep.execute, use_context=use_context,
                     max_steps=max_steps, recover=recover)
            good = ep.solved(turn)
            turns += 1
            turns_ok += good
            ok = ok and good
        solved += ok
        if len(ep.turns) > 1 or sum(len(g) for g in ep.goals) > 1:
            multi += 1
            multi_ok += ok
    return {"episodes": count, "solved": solved / count, "turns_right": turns_ok / turns,
            "multi_step_solved": multi_ok / max(1, multi), "multi_episodes": multi}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--out", type=Path, help="scratch directory (default: replace the served model)")
    args = parser.parse_args()
    folder = FOLDER
    if args.eval_only and args.out:  # score an earlier scratch run
        folder = args.out / "models" / FOLDER.name
        rust_encoder.ONNX_ROOT = args.out / "onnx"
    if not args.eval_only:
        folder = train(args.steps, seed=2 if args.resume else 1, resume=args.resume, out_dir=args.out)
    model = Ranker(folder)
    report = {}
    held = toolace.samples(7, 2000, held=True)
    right = {"tool": [0, 0], "value": [0, 0]}
    for state_text, cands, good, head in held:
        right[head][0] += int(model(state_text, cands, head).argmax()) in good
        right[head][1] += 1
    report["real_held_out"] = {k: v[0] / max(1, v[1]) for k, v in right.items()}
    checks = part_samples(12345, 2000)
    report["asks"] = sum(asks(model, c[0], s) == bool(g) for s, c, g, _ in checks) / len(checks)
    print(f"== result part_check accuracy={report['asks']:.3f} n={len(checks)}", flush=True)
    print(f"== result real_held_out next_step={report['real_held_out']['tool']:.3f} "
          f"value={report['real_held_out']['value']:.3f} n={right['tool'][1]}+{right['value'][1]}", flush=True)
    for split, domains in (("seen_domains", TRAIN), ("unseen_domains", HELDOUT), ("file_ops", "ops")):
        for name, kwargs in (("loop_with_context", {"use_context": True}),
                             ("loop_without_context", {"use_context": False}),
                             ("single_step", {"use_context": True, "max_steps": 1})):
            report[f"{split}/{name}"] = out = evaluate(model, domains, args.episodes, 99, **kwargs)
            print(f"== result {split} {name}: solved={out['solved']:.3f} "
                  f"multi={out['multi_step_solved']:.3f} turns={out['turns_right']:.3f}", flush=True)
    (folder / "report.json").write_text(json.dumps(report, indent=1))
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
