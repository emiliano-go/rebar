"""One input head for records and operations, graded after every pass.

    python -m training.understand.train_ops --loops 3 --rank 16 --out models/understand/x.pt

The two option sets stay apart: record tools against "none", operations against "none". Each
domain learns the other's messages as "none". Records are measured on tools held out of
training; operations on the hand-written exam (never trained on).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from organ.graph import input_model as im, reason_route, understand as u
from training.understand.data import HELD_TOOLS, OUT
from training.understand.train import (evaluate_records, massive, real_requests, token_span,
                                       tools_by_name, span_rows)

OPS_DATA = Path("/data/agent-work/understand/operations.jsonl")
WEIGHT = {1: (1.0,), 2: (0.4, 1.0), 3: (0.3, 0.6, 1.0), 4: (0.2, 0.4, 0.7, 1.0)}
ENTROPY = torch.nn.functional.cross_entropy


def op_rows():
    rows = [json.loads(x) for x in OPS_DATA.read_text().splitlines()]
    spans = []
    ops = {t.name: t for t in reason_route.operation_tools()}
    for r in rows:
        low = r["text"].lower()
        for slot, kind in ops[r["op"]].fields.items():
            value = r["slots"][slot]
            at = low.find(value.lower())
            spans.append((u.slot_text(r["op"], slot, kind), r["text"], at, at + len(value)))
    return ops, rows, spans


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--loops", type=int, default=3)
    args.add_argument("--rank", type=int, default=16)
    args.add_argument("--steps", type=int, default=4000)
    args.add_argument("--seed", type=int, default=2)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--extra", type=Path, help="more record requests (gaps.jsonl)")
    args.add_argument("--open", type=Path, help="open function calls (call_data's xlam_train.jsonl)")
    a = args.parse_args()
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    tools = tools_by_name()
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    seen = [r for r in rows if r["tool"] not in HELD_TOOLS]
    random.Random(2).shuffle(seen)  # the same exam for every variant
    exam = {"seen tools": seen[: len(seen) // 10],
            "new tools": [r for r in rows if r["tool"] in HELD_TOOLS]}
    train = seen[len(seen) // 10:]
    if a.extra:  # added after the split: the exam stays the one earlier heads sat
        more = [json.loads(x) for x in a.extra.read_text().splitlines()]
        train += [r for r in more if r["tool"] and r["tool"] not in HELD_TOOLS
                  and r["tool"] in tools and r["action"] in tools[r["tool"]].actions]
    # messages that need no tool: without them the head leans to a tool it knows
    no_tool = [r["text"] for r in (more if a.extra else []) if not r["tool"]]
    none, human_spans = massive(rng)
    ops, op_train, op_spans = op_rows()
    writes = [r["text"] for r in train if r["action"] in ("create", "edit", "delete")]
    records = [(r["text"], (r["tool"], r["action"])) for r in train] + real_requests() \
        + [(t, None) for t in none] \
        + [(r["text"], None) for r in rng.sample(op_train, min(len(op_train), 1200))]
    sums = [(r["text"], (r["op"], "run")) for r in op_train] \
        + [(t, None) for t in rng.sample(none, 1000) + rng.sample(writes, 1000)]
    records += [(t, None) for t in no_tool]
    spans = span_rows(train, tools, rng) + human_spans
    # open data: thousands of other tools, so that a tool is matched by what it says it does
    open_rows, open_spans = [], []
    if a.open:
        open_rows = [json.loads(x) for x in a.open.read_text().splitlines()]
        for r in open_rows:
            kinds = {(t["name"], p["name"]): p["type"] for t in r["tools"] for p in t["params"]}
            open_spans += [(u.slot_text(tool, name, kinds[tool, name]), r["text"], a0, b0)
                           for tool, name, a0, b0, *k in r["values"]
                           if a0 >= 0 and (tool, name) in kinds and (not k or k[0] == 1)]
        print(f"== open rows={len(open_rows)} spans={len(open_spans)} no-tool records={len(no_tool)}", flush=True)
    print(f"== data records={len(records)} operations={len(sums)} loops={a.loops} "
          f"rank={a.rank}", flush=True)
    pool = [n for n in tools if n not in HELD_TOOLS] + [None]
    model = im.InputModel(a.loops, a.rank if a.loops > 1 else 0).to("cuda").train()
    weights = WEIGHT[a.loops]
    optim = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 4e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
         "lr": 1e-3}])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, [4e-5, 1e-3], total_steps=a.steps,
                                                   pct_start=0.1, anneal_strategy="linear")

    def choose(chunk, catalogue, names):
        """Which one: the right option against eleven others, at every pass."""
        firsts, seconds = [], []
        for text, gold in chunk:
            name = gold[0] if gold else None
            options = [name] + rng.sample([o for o in names if o != name], 11)
            firsts += [text] * 12
            seconds += [u.tool_text(catalogue[o] if o else None) for o in options]
        enc, _, _ = model.batch(firsts, seconds)
        target = torch.zeros(len(chunk), dtype=torch.long, device="cuda")
        return sum(w * ENTROPY(model.pooled(h, enc).view(len(chunk), 12), target)
                   for w, h in zip(weights, model.passes(enc)))

    def line(t):
        return u.tool_text(u.Tool(t["name"], t["description"][:200], {}, ()))

    def choose_open(chunk):
        """The same choice over tools the head will mostly never see again."""
        firsts, seconds, golds = [], [], []
        for row in chunk:
            right = [t for t in row["tools"] if t["name"] in row["called"]][:1]
            others = [t for t in row["tools"] if t["name"] not in row["called"]]
            while len(others) < 11:
                others += [t for t in rng.choice(open_rows)["tools"] if t["name"] not in row["called"]]
            options = (right or [None]) + rng.sample(others, 10) + ([None] if right else [others[-1]])
            firsts += [row["text"]] * 12
            seconds += [line(o) if o else u.tool_text(None) for o in options]
        enc, _, _ = model.batch(firsts, seconds)
        target = torch.zeros(len(chunk), dtype=torch.long, device="cuda")
        return sum(w * ENTROPY(model.pooled(h, enc).view(len(chunk), 12), target)
                   for w, h in zip(weights, model.passes(enc)))

    started = time.time()
    for step in range(a.steps):
        chunk = rng.sample(records, 4)
        optim.zero_grad(set_to_none=True)
        total = 0.0

        def back(part):
            """Backpropagate one part at a time: the graph of each is freed before the next."""
            nonlocal total
            (part / sum(weights)).backward()
            total += float(part.detach()) / sum(weights)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            back(choose(chunk, tools, pool))
            back(choose(rng.sample(sums, 4), ops, [*ops, None]))
            loss = 0.0
        firsts, seconds, sizes, right = [], [], [], []
        for text, gold in chunk:  # which action of that tool
            if gold:
                tool = tools[gold[0]]
                firsts += [text] * len(tool.actions)
                seconds += [u.action_text(tool, x) for x in tool.actions]
                sizes.append(len(tool.actions))
                right.append(tool.actions.index(gold[1]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
          if sizes:
            enc, _, _ = model.batch(firsts, seconds)
            for w, hidden in zip(weights, model.passes(enc)):
                scores, at = model.pooled(hidden, enc), 0
                for size, gold_at in zip(sizes, right):
                    loss = loss + w * (torch.logsumexp(scores[at:at + size], 0)
                                       - scores[at + gold_at]) / len(sizes)
                    at += size
        if sizes:
            back(loss)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if open_rows:
                back(choose_open(rng.sample(open_rows, 4)))
        loss = 0.0
        batch = rng.sample(spans, 16) + rng.sample(op_spans, 16) \
            + (rng.sample(open_spans, 8) if open_spans else [])
        enc, offsets, sides = model.batch([b[0] for b in batch], [b[1] for b in batch],
                                          offsets=True)
        gold = [token_span(offsets[i].tolist(), sides[i], b[2], b[3]) for i, b in enumerate(batch)]
        keep = [i for i, b in enumerate(batch) if not (b[2] >= 0 and gold[i] == (0, 0))]  # cut off
        for w, hidden in zip(weights, model.passes(enc)):
            for logits, at in zip(model.bounds(hidden, sides), (0, 1)):
                loss = loss + 0.5 * w * ENTROPY(
                    logits[keep], torch.tensor([gold[i][at] for i in keep], device="cuda"))
        back(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        schedule.step()
        if (step + 1) % 250 == 0:
            print(f"== step {step + 1} loss {total:.3f} {time.time() - started:.0f}s",
                  flush=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, a.out)
    if a.loops > 1:
        print(f"== step size {model.step.abs().mean(1).tolist()}", flush=True)
    del model, optim
    torch.cuda.empty_cache()
    evaluate_records(tools, exam, im.from_file(a.out))
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
