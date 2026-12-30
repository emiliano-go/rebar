"""Records-only recipe of the input head, trained by train-rs.

  python -m training.understand.train --out models/understand/x.safetensors
      [--extra gaps.jsonl] [--none-scenarios cooking qa general datetime recommendation]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import tempfile
import time
from pathlib import Path

from organ.graph import meaning, refer, understand as u
from training.understand import batches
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


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--loops", type=int, default=3)
    args.add_argument("--steps", type=int, default=2500)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--extra", type=Path, help="more record requests (gaps.jsonl)")
    args.add_argument("--next", type=Path, help="what a message does with the steps before it (next_data)")
    args.add_argument("--meaning", type=Path, help="examples of each meaning (meaning_data)")
    args.add_argument("--compose", type=Path, help="how sentences are put together (compose_data)")
    args.add_argument("--when", type=Path, help="how people say when (when_data)")
    args.add_argument("--follow", type=Path, help="follow-up questions and what they leave unsaid (follow_data)")
    args.add_argument("--none-scenarios", nargs="*", default=[], help="more MASSIVE rows that need no tool")
    a = args.parse_args()
    rng = random.Random(2)
    tools = tools_by_name()
    rows = [json.loads(x) for x in OUT.read_text().splitlines()]
    seen = [r for r in rows if r["tool"] not in HELD_TOOLS]
    rng.shuffle(seen)
    train = seen[len(seen) // 10:]
    gaps = []
    if a.extra:
        graded = {r["text"] for r in rows}
        gaps = [r for r in map(json.loads, a.extra.read_text().splitlines())
                if r["text"] not in graded and r["tool"] not in HELD_TOOLS]
    good = [r for r in gaps if r["tool"] in tools and r["action"] in tools[r["tool"]].actions]
    none, human_spans = massive(rng)
    if a.none_scenarios:
        none += [r["utt"] for r in map(json.loads, MASSIVE.open())
                 if r["partition"] == "train" and r["scenario"] in a.none_scenarios]
    none += [r["text"] for r in gaps if not r["tool"]]
    real = real_requests() + [(r["text"], (r["tool"], r["action"])) for r in good]
    matches = [(r["text"], (r["tool"], r["action"])) for r in train] + real + [(t, None) for t in none]
    print(f"== data phrased={len(train)} human={len(real)} none={len(none)}", flush=True)
    spans = span_rows(train + good, tools, rng) + human_spans
    found = []              # the things of a message, one after the other, and what is said of each
    links = []              # which thing a stated part belongs to
    by_meaning = {}         # (set, label) -> texts, so that each meaning is seen as often as the next
    for r in map(json.loads, a.meaning.read_text().splitlines()) if a.meaning else ():
        if not r["held"]:
            by_meaning.setdefault((r["set"], r["label"]), []).append(meaning.words(r["text"], r["before"]))
    goes_on = []            # (the message after its steps, the steps, which one it goes on from)
    for r in map(json.loads, a.next.read_text().splitlines()) if a.next else ():
        if not r["held"]:
            said = meaning.after(r["text"], r["steps"])
            by_meaning.setdefault(("next", r["label"]), []).append(said)
            if r["step"] is not None and len(r["steps"]) > 1:
                goes_on.append((said, r["steps"], r["step"]))
    print("== goes on from", len(goes_on), flush=True)
    for r in map(json.loads, a.compose.read_text().splitlines()) if a.compose else ():
        if r["held"]:
            continue
        low, order = r["text"].lower(), sorted(r["rows"], key=lambda x: r["text"].lower().find(x["thing"].lower()))

        def marked(question, part):
            at = low.find(part.lower()) if part else -1
            return question, r["text"], at, at + len(part) if part else -1
        chain = [marked(meaning.first(), order[0]["thing"])] + [
            marked(meaning.following(x["thing"]), y["thing"] if y else "") for x, y in zip(order, order[1:] + [None])]
        found.extend(chain)
        for row in r["rows"]:
            have = dict(row["parts"])
            found.extend(marked(meaning.said_of(row["thing"], role), part) for role, part in have.items())
            # a role this thing does not have, best one that another thing in the message does have
            others = [x for y in r["rows"] for x, _ in y["parts"] if x not in have] or [x for x in meaning.ROLE if x not in have]
            found.append(marked(meaning.said_of(row["thing"], rng.choice(others)), ""))
            by_meaning.setdefault(("status", row["status"]), []).append(meaning.about(row["thing"], r["text"]))
            at = r["text"].lower().find(row["thing"].lower())
            for role, part in row["parts"]:
                by_meaning.setdefault(("role", role), []).append(meaning.about(part, r["text"]))
                links.append((meaning.link(part), r["text"], at, at + len(row["thing"])))
    for r in map(json.loads, a.when.read_text().splitlines()) if a.when else ():
        said = r["when"]
        if r["held"]:
            continue
        by_meaning.setdefault(("shape", said["shape"]), []).append(r["text"])
        if said["shape"] in ("once", "stretch"):
            by_meaning.setdefault(("side", said["side"]), []).append(r["text"])
            by_meaning.setdefault(("from", said["counted"]), []).append(r["text"])
    follows = []            # each question with both of its marks, so that the two are learnt together
    for r in map(json.loads, a.follow.read_text().splitlines()) if a.follow else ():
        rows = [(refer.POINTS, r["question"], r["points"]), (refer.asks(r["question"]), refer.before(r["earlier"]), r["subject"])]
        follows.append([(q, t, *(span if span[1] else (-1, -1))) for q, t, span in rows])
    print("== links", len(links), "follow-ups", len(follows), flush=True)
    print("== meanings", {"/".join(k): len(v) for k, v in by_meaning.items()}, flush=True)
    pool = [n for n in tools if n not in HELD_TOOLS] + [None]

    def one_step():
        firsts, seconds = [], []
        chunk = rng.sample(matches, 6)
        for text, gold in chunk:  # which tool: the right one against eleven others
            name = gold[0] if gold else None
            options = [name] + rng.sample([o for o in pool if o != name], 11)
            firsts += [text] * 12
            seconds += [u.tool_text(tools[o] if o else None) for o in options]
        parts = [{"kind": "choice", "n": 12, "rows": batches.rows(firsts, seconds)}]
        firsts, seconds, sizes, right = [], [], [], []
        for text, gold in chunk:  # which action of that tool
            if not gold:
                continue
            tool = tools[gold[0]]
            firsts += [text] * len(tool.actions)
            seconds += [u.action_text(tool, x) for x in tool.actions]
            sizes.append(len(tool.actions))
            right.append(tool.actions.index(gold[1]))
        if sizes:
            parts.append({"kind": "groups", "sizes": sizes, "gold": right,
                          "rows": batches.rows(firsts, seconds)})
        firsts, seconds, sizes, right = [], [], [], []
        for which, label in rng.sample(sorted(by_meaning), min(8, len(by_meaning))):
            options = meaning.SETS[which]
            firsts += [rng.choice(by_meaning[which, label])] * len(options)
            seconds += list(options.values())
            sizes.append(len(options))
            right.append(list(options).index(label))
        for said, steps, at in rng.sample(goes_on, min(4, len(goes_on))):
            firsts += [said] * len(steps)
            seconds += [meaning.from_step(s) for s in steps]
            sizes.append(len(steps))
            right.append(at)
        if sizes:
            parts.append({"kind": "groups", "sizes": sizes, "gold": right, "rows": batches.rows(firsts, seconds)})
        parts.append(batches.spans(rng.sample(spans, 24) + rng.sample(links, min(8, len(links)))
                                   + rng.sample(found, min(16, len(found)))
                                   + [x for pair in rng.sample(follows, min(6, len(follows))) for x in pair]))
        return parts

    weights = [0.0] * (a.loops - 1) + [1.0]  # only the last pass is graded
    plan = {"weights": weights, "divide": 1.0, "clip": 0.0, "encoder_lr": 4e-5,
            "head_lr": 1e-3, "steps": a.steps, "warm": 0.1}
    batches.train(a.out, (one_step() for _ in range(a.steps)), plan, a.loops, 0, 2)
    print("== DONE", flush=True)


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


if __name__ == "__main__":
    main()
