"""Train the input head and compare it with today's keyword router.

  python -m training.understand.train
"""
from __future__ import annotations

import json
import random
import re
import sys
import tempfile
import time
from pathlib import Path

import torch

from organ.graph import input_model as im, understand as u
from training.understand.data import HELD_TOOLS, OUT, REGISTRY

MASSIVE = Path("/data/agent-work/multilang/massive/1.1/data/en-US.jsonl")
# MASSIVE scenarios that have nothing to do with the records: they teach "none"
OTHER = ("weather", "music", "iot", "play", "audio", "news", "takeaway", "transport", "social")
_SLOT = re.compile(r"\[(\w+) : ([^\]]+)\]")


def tools_by_name() -> dict[str, u.Tool]:
    registry = json.loads(Path(REGISTRY).read_text())
    rows = registry["tools"] if isinstance(registry, dict) and "tools" in registry else registry
    if isinstance(rows, dict):
        rows = [dict(v, name=k) for k, v in rows.items()]
    return {t.name: t for t in u.from_registry(rows)}


# human messages for our tools: (MASSIVE intent) -> (tool, action, words it must contain)
MAPPED = {"calendar_set": ("meetings", "create", ""), "calendar_query": ("meetings", "query", ""),
          "calendar_remove": ("meetings", "delete", ""),
          "alarm_set": ("reminders", "create", ""), "alarm_query": ("reminders", "query", ""),
          "alarm_remove": ("reminders", "delete", ""),
          "lists_createoradd": ("shopping", "create", r"shop|grocer"),
          "lists_query": ("shopping", "query", r"shop|grocer"),
          "lists_remove": ("shopping", "delete", r"shop|grocer"),
          "email_addcontact": ("contacts", "create", "")}


def real_requests() -> list[tuple[str, tuple[str, str]]]:
    out = []
    with MASSIVE.open() as fh:
        for line in fh:
            row = json.loads(line)
            found = MAPPED.get(row["intent"])
            if row["partition"] == "train" and found and re.search(found[2], row["utt"]):
                out.append((row["utt"], (found[0], found[1])))
    return out


def massive(rng: random.Random):
    """Human utterances: unrelated ones for "none", and their marked spans for the span head."""
    none, spans = [], []
    with MASSIVE.open() as fh:
        for line in fh:
            row = json.loads(line)
            if row["partition"] != "train":
                continue  # test and dev are the multilingual exam
            if row["scenario"] in OTHER:
                none.append(row["utt"])
            for name, value in _SLOT.findall(row["annot_utt"]):
                at = row["utt"].find(value)
                if at >= 0:
                    spans.append((u.slot_text("assistant", name, name), row["utt"], at,
                                  at + len(value)))
    return rng.sample(none, min(len(none), 1500)), rng.sample(spans, min(len(spans), 5000))


def span_rows(rows, tools, rng):
    out = []
    for r in rows:
        tool = tools[r["tool"]]
        for name, kind in tool.fields.items():
            value = r["values"].get(name)
            if value is None and rng.random() > 0.25:
                continue
            at = r["text"].lower().find(value.lower()) if value else -1
            out.append((u.slot_text(tool.name, name, kind), r["text"], at,
                        at + len(value) if value else -1))
    return out


def token_span(offsets, sides, start: int, end: int) -> tuple[int, int]:
    if start < 0:
        return 0, 0
    inside = [i for i, s in enumerate(sides) if s == 1
              and offsets[i][0] < end and offsets[i][1] > start]
    return (inside[0], inside[-1]) if inside else (0, 0)


def main(loops: int) -> None:
    print(f"== variant loops={loops}", flush=True)
    rng = random.Random(2)
    torch.manual_seed(2)
    tools = tools_by_name()
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    seen = [r for r in rows if r["tool"] not in HELD_TOOLS]
    rng.shuffle(seen)
    exam = {"seen tools": seen[: len(seen) // 10],
            "new tools": [r for r in rows if r["tool"] in HELD_TOOLS]}
    train = seen[len(seen) // 10:]
    none, human_spans = massive(rng)
    real = real_requests()
    matches = [(r["text"], (r["tool"], r["action"])) for r in train] + real \
        + [(t, None) for t in none]
    print(f"== data phrased={len(train)} human={len(real)} none={len(none)}", flush=True)
    spans = span_rows(train, tools, rng) + human_spans
    pool = [n for n in tools if n not in HELD_TOOLS] + [None]
    if "--reuse" in sys.argv and im.path_for(loops).is_file():  # trained already: only measure
        evaluate(tools, exam, loops)
        return
    model = im.InputModel(loops).to("cuda").train()
    optim = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 4e-5},
        {"params": [p for n, p in model.named_parameters() if not n.startswith("encoder.")],
         "lr": 1e-3}])
    steps = 2500
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, [4e-5, 1e-3], total_steps=steps,
                                                   pct_start=0.1, anneal_strategy="linear")
    started = time.time()
    for step in range(steps):
        firsts, seconds = [], []
        chunk = rng.sample(matches, 6)
        for text, gold in chunk:  # which tool: the right one against eleven others
            name = gold[0] if gold else None
            options = [name] + rng.sample([o for o in pool if o != name], 11)
            firsts += [text] * 12
            seconds += [u.tool_text(tools[o] if o else None) for o in options]
        first_zero = torch.zeros(6, dtype=torch.long, device="cuda")
        loss = torch.nn.functional.cross_entropy(
            model.scores(firsts, seconds).view(6, 12), first_zero)
        firsts, seconds, sizes, right = [], [], [], []
        for text, gold in chunk:  # which action of that tool
            if not gold:
                continue
            tool = tools[gold[0]]
            firsts += [text] * len(tool.actions)
            seconds += [u.action_text(tool, a) for a in tool.actions]
            sizes.append(len(tool.actions))
            right.append(tool.actions.index(gold[1]))
        if sizes:
            scores, at = model.scores(firsts, seconds), 0
            for size, gold_at in zip(sizes, right):
                loss = loss + (torch.logsumexp(scores[at:at + size], 0)
                               - scores[at + gold_at]) / len(sizes)
                at += size
        batch = rng.sample(spans, 24)
        start, end, offsets, sides = model.spans([b[0] for b in batch], [b[1] for b in batch])
        gold = [token_span(offsets[i].tolist(), sides[i], b[2], b[3]) for i, b in enumerate(batch)]
        for logits, at in ((start, 0), (end, 1)):
            loss = loss + 0.5 * torch.nn.functional.cross_entropy(
                logits, torch.tensor([g[at] for g in gold], device="cuda"))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        schedule.step()
        if (step + 1) % 250 == 0:
            print(f"== step {step + 1} loss {float(loss):.3f} {time.time() - started:.0f}s",
                  flush=True)
    u.MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, im.path_for(loops))
    del model, optim
    torch.cuda.empty_cache()
    evaluate(tools, exam, loops)


def rss_mb() -> int:
    line = next(x for x in Path("/proc/self/status").read_text().splitlines() if "VmRSS" in x)
    return int(line.split()[1]) // 1024


def evaluate_records(tools, exam, model, router=None) -> None:
    """Tool, action and values on messages neither the head nor the router was fitted to."""
    from rebar_mcp_server.testing import engine_ctl
    router = router or engine_ctl(user="exam", data=tempfile.mkdtemp())
    for name, rows in exam.items():
        head_tool = head_both = values = router_tool = asked = 0
        began = time.time()
        for r in rows:
            got = u.understand(model, r["text"], list(tools.values()))
            head_tool += got.tool == r["tool"]
            right = got.tool == r["tool"] and got.action == r["action"]
            head_both += right
            values += right and {k: v.lower().strip(" .'\"") for k, v in got.values.items()} == \
                {k: v.lower().strip(" .'\"") for k, v in r["values"].items()}
            asked += got.ask
        spent = (time.time() - began) / max(1, len(rows))
        for r in rows:
            router_tool += router.route(r["text"]) == r["tool"]
        n = max(1, len(rows))
        print(f"== result {name} n={len(rows)} head_tool={head_tool / n:.3f} "
              f"head_tool_action={head_both / n:.3f} head_all_values={values / n:.3f} "
              f"router_tool={router_tool / n:.3f} asked={asked / n:.3f} cpu_s={spent:.3f}",
              flush=True)


def evaluate(tools, exam, loops) -> None:
    """Input head against the keyword router, on CPU, on messages neither was fitted to."""
    from rebar_mcp_server.testing import engine_ctl
    torch.set_num_threads(4)
    model = im.load("cpu", loops)
    router = engine_ctl(user="exam", data=tempfile.mkdtemp())
    small = torch.ao.quantization.quantize_dynamic(im.load("cpu", loops), {torch.nn.Linear},
                                                   dtype=torch.qint8)
    sample = [r["text"] for r in next(iter(exam.values()))[:40]]
    for label, variant in (("fp32", model), ("int8", small)):
        same, began = 0, time.time()
        for text in sample:
            got = u.understand(variant, text, list(tools.values()))
            same += got.tool == u.understand(model, text, list(tools.values())).tool \
                if label == "int8" else 1
        took = (time.time() - began) / len(sample) / (2 if label == "int8" else 1)
        print(f"== result speed {label} sec={took:.3f} same_tool={same / len(sample):.3f} "
              f"process_rss_mb={rss_mb()}", flush=True)
    evaluate_records(tools, exam, model, router)
    print(f"== DONE loops={loops}", flush=True)


if __name__ == "__main__":
    for variant in (1, 3):  # same data and seed: the only difference is the loop
        main(variant)
