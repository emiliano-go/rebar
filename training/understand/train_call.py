"""The call head: the input head's design, trained on function calls. One score per offered
tool (does it fit this request, "none" being all below zero) and a span per value.

    python -m training.understand.train_call --data DIR --rows 40000 --steps 12000 --out x.pt

Saves every 1000 steps and resumes from that file. Tested on tools never trained on.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from organ.graph import input_model as im
from training.understand.train import token_span

PER_ROW = 6


def tool_line(tool: dict) -> str:
    return f"{tool['name']}: {tool['description'][:200]}"


def value_line(tool: str, param: dict, k: int = 1) -> str:
    nth = f"for call {k}, " if k > 1 else ""
    return nth + (f"which words give the {param['name'].replace('_', ' ')} ({param['type']}: "
            f"{param['description'][:100]}) for {tool}?")


def load_rows(data: Path, limit: int) -> tuple[list[dict], list[dict]]:
    train = [json.loads(x) for x in (data / "xlam_train.jsonl").read_text().splitlines()]
    test = [json.loads(x) for x in (data / "xlam_test.jsonl").read_text().splitlines()]
    random.Random(3).shuffle(train)
    return train[:limit] if limit else train, test


def span_items(row: dict) -> list[tuple[str, str, int, int]]:
    params = {(t["name"], p["name"]): p for t in row["tools"] for p in t["params"]}
    return [(value_line(tool, params[tool, name], *k), row["text"], start, end)
            for tool, name, start, end, *k in row["values"] if (tool, name) in params]


def gap_rows(data: Path, tools: dict) -> list[dict]:
    """Dory's rows in the same shape: our record tools offered to the call head."""
    path = data / "gaps.jsonl"
    if not path.is_file():
        return []
    rng, out = random.Random(4), []
    cards = {n: {"name": n, "description": t.description,
                 "params": [{"name": f, "type": k.split("@")[0], "description": "",
                             "optional": f not in ("title", "item")} for f, k in t.fields.items()]}
             for n, t in tools.items()}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        name = row["tool"]
        if name is not None and name not in cards:
            continue
        offered = ([cards[name]] if name else []) + \
            rng.sample([c for n, c in cards.items() if n != name], 5)
        rng.shuffle(offered)
        values = []
        for field, value in row["values"].items():
            at = row["text"].lower().find(value.lower())
            if at >= 0:
                values.append([name, field, at, at + len(value)])
        out.append({"job": row["job"], "text": row["text"], "tools": offered,
                    "called": [name] if name else [], "values": values})
    return out


@torch.inference_mode()
def evaluate(model: im.InputModel, rows: list[dict]) -> dict:
    tally = {k: [0, 0] for k in ("tool set", "no tool fits", "value", "not said", "whole call")}

    def count(key, ok):
        tally[key][0] += bool(ok)
        tally[key][1] += 1

    for row in rows:
        texts = [row["text"]] * len(row["tools"])
        if not texts:
            continue
        scores = model.scores(texts, [tool_line(t) for t in row["tools"]]).tolist()
        chosen = sorted({t["name"] for t, s in zip(row["tools"], scores) if s > 0})
        ok = chosen == row["called"]
        count("tool set" if row["called"] else "no tool fits", ok)
        items, whole = span_items(row), ok
        if items:
            start, end, offsets, sides = model.spans([i[0] for i in items], [i[1] for i in items])
            for k, (_, _, gold_start, gold_end) in enumerate(items):
                gold = token_span(offsets[k].tolist(), sides[k], gold_start, gold_end)
                if gold_start >= 0 and gold == (0, 0):
                    continue  # cut off by the length limit
                first = int(start[k].argmax())
                last = first + int(end[k][first:first + 30].argmax()) if first else 0
                right = (first, last) == gold
                count("value" if gold_start >= 0 else "not said", right)
                whole = whole and right
        if row["called"]:
            count("whole call", whole)
    return {k: (round(a / b, 3) if b else None, b) for k, (a, b) in tally.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--start", type=Path, help="a trained input head to start from")
    a = ap.parse_args()
    rng = random.Random(2)
    torch.manual_seed(2)
    from training.understand.train import tools_by_name
    train, test = load_rows(a.data, a.rows)
    gaps = gap_rows(a.data, tools_by_name())
    random.Random(5).shuffle(gaps)
    jobs = sorted({g["job"] for g in gaps})
    exam_jobs = set(random.Random(6).sample(jobs, len(jobs) // 10))  # by job: siblings stay together
    gap_test = [g for g in gaps if g["job"] in exam_jobs]
    train = train + [g for g in gaps if g["job"] not in exam_jobs]
    print(f"== data train={len(train)} test={len(test)} gap_test={len(gap_test)}", flush=True)
    model = im.InputModel(3, 16)
    if a.start:
        model.load_state_dict(torch.load(a.start, map_location="cpu", weights_only=True))
    model.to("cuda").train()
    weights = (0.3, 0.6, 1.0)
    optim = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 4e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
         "lr": 1e-3}])
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, [4e-5, 1e-3], total_steps=a.steps,
                                                   pct_start=0.1, anneal_strategy="linear")
    state_path, first_step = a.out.with_suffix(".ckpt"), 0
    if state_path.is_file():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optim"])
        schedule.load_state_dict(state["schedule"])
        first_step = state["step"]
        print(f"== resumed at step {first_step}", flush=True)
    started = time.time()
    for step in range(first_step, a.steps):
        firsts, seconds, labels = [], [], []
        for row in rng.sample(train, 6):
            gold = [t for t in row["tools"] if t["name"] in row["called"]]
            rest = [t for t in row["tools"] if t["name"] not in row["called"]]
            offered = gold[:PER_ROW] + rng.sample(rest, min(len(rest), PER_ROW - len(gold[:PER_ROW])))
            firsts += [row["text"]] * len(offered)
            seconds += [tool_line(t) for t in offered]
            labels += [float(t["name"] in row["called"]) for t in offered]
        enc, _, _ = model.batch(firsts, seconds)
        target = torch.tensor(labels, device="cuda")
        loss = sum(w * F.binary_cross_entropy_with_logits(model.pooled(h, enc), target)
                   for w, h in zip(weights, model.passes(enc)))
        spans = []
        while len(spans) < 24:
            spans += span_items(rng.choice(train))
        spans = rng.sample(spans, 24)
        enc, offsets, sides = model.batch([s[0] for s in spans], [s[1] for s in spans],
                                          offsets=True)
        gold = [token_span(offsets[i].tolist(), sides[i], s[2], s[3]) for i, s in enumerate(spans)]
        keep = torch.tensor([not (s[2] >= 0 and g == (0, 0)) for s, g in zip(spans, gold)],
                            device="cuda")
        for w, hidden in zip(weights, model.passes(enc)):
            for logits, at in zip(model.bounds(hidden, sides), (0, 1)):
                wanted = torch.tensor([g[at] for g in gold], device="cuda")
                loss = loss + 0.5 * w * F.cross_entropy(logits[keep], wanted[keep])
        loss = loss / sum(weights)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        schedule.step()
        if (step + 1) % 250 == 0 or step == first_step + 19:
            print(f"== step {step + 1} loss {float(loss):.3f} {time.time() - started:.0f}s",
                  flush=True)
        if (step + 1) % 1000 == 0:
            torch.save({"model": model.state_dict(), "optim": optim.state_dict(),
                        "schedule": schedule.state_dict(), "step": step + 1}, state_path)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, a.out)
    state_path.unlink(missing_ok=True)
    model.eval()
    sample = test[:2000]
    print(f"== result unseen_tools {json.dumps(evaluate(model, sample))}", flush=True)
    if gap_test:
        print(f"== result our_tools {json.dumps(evaluate(model, gap_test[:2000]))}", flush=True)
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
