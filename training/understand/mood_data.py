"""What a sentence does with what it says, written by local Dory: it GIVES information, it WANTS
information, or it WANTS something DONE. The words of the thing do not tell which; the way the
sentence is put together does.

Dory first writes ordinary facts, freely. Each fact is then said again as a question of somebody who
does not know it, and as a request about the same thing, so that only the shape differs. Code draws
the topic, the form and the style. Two blind readings of each sentence alone, with the choices in
another order, must find what it does; a fact is kept only with at least two of its three.

Never trained on, for the exam: HELD_TOPICS and HELD_FORMS.

    python -m training.understand.mood_data --out FILE --hours 1.5 --server URL --avoid TEST...
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

from training.understand import gaps_data as g
from training.understand.compose_data import HELD_TOPICS, TOPICS
from training.understand.meaning_data import STYLES, plain

MOOD = {"gives": "the writer tells something the reader did not know",
        "wants": "the writer wants to be told something",
        "done": "the writer wants the reader to do something"}
FORMS = {       # how each can be put, with one example about a thing that is never drawn
    "gives": {"plain": ("a full statement", "the kite is in the hall cupboard"),
              "fragment": ("a statement cut down to a few words", "kite in hall cupboard"),
              "aside": ("the statement in passing, inside a longer remark", "long day, oh and the kite is in the hall cupboard now"),
              "opens like a question": ("a statement that begins with where, what, when or how", "where the kite lives now is the hall cupboard")},
    "wants": {"plain": ("a question", "Where is the kite?"),
              "no mark": ("a lowercase question with no question mark", "where did i put the kite"),
              "fragment": ("a question cut down to a few words", "kite, where?"),
              "worded as a statement": ("a question built like a statement", "the kite is in the cupboard, right?"),
              "wish": ("a statement that they do not know it", "I can't remember where the kite is")},
    "done": {"plain": ("an order", "Put the kite on my packing list"),
             "polite question": ("a request put as a question", "Could you add the kite to my packing list?"),
             "need": ("a statement that they need it done", "I need the kite on my packing list"),
             "fragment": ("an order cut down to a few words", "kite on packing list pls")},
}
HELD_FORMS = {("gives", "opens like a question"), ("wants", "worded as a statement"), ("done", "need")}
ACTS = ["note it down", "change what was noted", "remove it from their notes", "remind them of it", "send it to somebody", "look into it",
        "work something out with it", "write a text about it", "put it on a list", "cancel it"]
WRITER = "You write what ordinary people type to their assistant. Real, specific, natural. One message per line, no numbering, no quotes, never answer."
EACH = 5


def facts(rng: random.Random, topic: str) -> list[str]:
    whose = rng.choice(["from their own life", "from their own life", "about a person or animal they know", "about the world, true for anybody"])
    got = g.lines(g.chat(WRITER, "Write %d different everyday facts to do with %s, %s. Short plain sentences, each with one clear detail "
                         "such as a day, place, price, number, name or habit." % (EACH, topic, whose), temperature=1.0, tokens=200))
    return [x for x in dict.fromkeys(got) if 10 <= len(x) <= 120 and not x.endswith("?")][:EACH]


def reworded(told: list[str], mood: str, form: str, style: str, act: str) -> list[str]:
    what, example = FORMS[mood][form]
    does = {"gives": "The person tells the assistant this fact.",
            "wants": "The person does not have this fact and wants the assistant to tell them the detail. Never give the detail away.",
            "done": "The person already knows this and wants the assistant to %s." % act}[mood]
    got = g.lines(g.chat(WRITER, "Facts:\n%s\n\n%s For each fact, in the same order, write that message as %s, for example: %s\n"
                         "Keep the fact's own word for the thing. Style: %s. Exactly %d lines." % (
                             "\n".join("%d. %s" % x for x in enumerate(told, 1)), does, what, example, style, len(told)), temperature=0.9, tokens=300))
    got = [x for x in got if x]
    return got if len(got) == len(told) else []


def blind(text: str, order: list[str]) -> str:
    said = g.chat("You read one message somebody typed to their assistant and pick what it does. Answer with its number only.",
                  "Message: %s\n%s" % (text, "\n".join("%d. %s" % (i, MOOD[m]) for i, m in enumerate(order, 1))), temperature=0.0, tokens=6)
    n = re.search(r"\d", said)
    return order[int(n.group()) - 1] if n and 1 <= int(n.group()) <= len(order) else ""


def make(seed: int) -> tuple[int, Counter, list[dict]]:
    rng, seen, out = random.Random(seed), Counter(), []
    topic, style = rng.choice(TOPICS), rng.choice(STYLES[1:11])
    told = facts(rng, topic)
    if len(told) < 2:
        return seed, Counter({"no facts": 1}), []
    sets: list[list[dict]] = [[] for _ in told]
    for mood in MOOD:
        form = rng.choice(list(FORMS[mood]))
        for at, text in enumerate(reworded(told, mood, form, style, rng.choice(ACTS))):
            if not 4 <= len(text) <= 240 or "kite" in text.lower():
                continue
            seen["written"] += 1
            first = rng.sample(list(MOOD), 3)
            if any(blind(text, order) != mood for order in (first, first[::-1])):
                seen["read another way: %s, %s" % (mood, form)] += 1
                continue
            sets[at].append({"text": text, "job": seed, "fact": at, "mood": mood, "form": form, "topic": topic,
                             "held": "topic" if topic in HELD_TOPICS else "form" if (mood, form) in HELD_FORMS else ""})
    for same in sets:
        if len({r["mood"] for r in same}) >= 2:
            out += same
    seen["kept"] += len(out)
    return seed, seen, out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--hours", type=float, default=1.5)
    args.add_argument("--jobs", type=int, default=10 ** 6)
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--server", default=g.SERVER)
    args.add_argument("--avoid", type=Path, nargs="*", default=[], help="files whose sentences may not appear")
    a = args.parse_args()
    g.SERVER = a.server
    tests = plain(" ".join(p.read_text() for p in a.avoid))
    old = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    known, start, total, end = {plain(r["text"]) for r in old}, max((r["job"] for r in old), default=-1) + 1, Counter(), time.time() + a.hours * 3600
    with cf.ThreadPoolExecutor(a.workers) as pool, a.out.open("a") as sink:
        for at in range(start, start + a.jobs, 4 * a.workers):
            if time.time() > end:
                break
            for _, seen, rows in pool.map(make, range(at, min(at + 4 * a.workers, start + a.jobs))):
                total += seen
                for r in rows:
                    p = plain(r["text"])
                    if p not in known and not (len(p.split()) > 3 and p in tests):
                        known.add(p)
                        sink.write(json.dumps(r, ensure_ascii=False) + "\n")
            sink.flush()
            print("== to", at, dict(total), flush=True)
    print("== DONE", len(known), flush=True)


if __name__ == "__main__":
    main()
