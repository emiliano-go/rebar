"""Examples of each meaning in organ.graph.meaning, written by local Dory: what is wanted comes from
the description, the topic and the manner from code. A message is kept only if a second, blind
reading of it picks the same meaning. Messages of our own tests are thrown out.

    python -m training.understand.meaning_data --out FILE --rounds 40 --server URL --avoid TEST...
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
from pathlib import Path

from organ.graph import meaning
from training.understand import gaps_data as g

STYLES = ["in 2 to 5 words", "casual, lowercase, no punctuation", "with a typo or two", "in one full polite sentence",
          "with slang", "as part of a longer remark", "indirectly, without the obvious words for it", "blunt",
          "like an older person", "like a teenager", "with a reason given", "as a question if that is natural"]
KEEPS = ["what they spent", "bills and subscriptions", "a shopping list", "meetings and appointments", "trips",
         "reminders", "days off work", "contacts", "medicines", "facts about family", "books", "things in the cupboard",
         "tasks", "invoices they sent", "what they are owed", "a garden diary", "gym sessions", "car repairs"]
HELD_KEEPS = {"car repairs", "books", "gym sessions"}        # never trained on: the exam's topics
CONTEXT = {"reply", "refer"}


def blind(lead: str, text: str, options: dict[str, str], order: list[str]) -> str:
    """The meaning a second reading gives it, with the choices in this order."""
    menu = "\n".join(f"{i}. {options[name]}" for i, name in enumerate(order, 1))
    read = g.chat("You read one message and pick the one description that fits it best. Answer with its number only.",
                  f"{lead}The person typed: \"{text}\"\nThe person:\n{menu}", temperature=0.0, tokens=6)
    number = re.search(r"\d+", read)
    at = int(number.group()) if number else 0
    return order[at - 1] if 1 <= at <= len(order) else ""


def make(job) -> list[dict]:
    which, label, keep, style, seed = job
    rng = random.Random(seed)
    options = meaning.SETS[which]
    before = ""
    if which in CONTEXT and label != "missing" and not (which == "refer" and label == "named" and rng.random() < 0.5):
        ask = ("asks a yes or no question before it adds, changes or removes one specific entry"
               if which == "reply" else "confirms or tells one specific entry")
        got = g.lines(g.chat("You write what an assistant says. One line, no quotes.", f"The assistant keeps {keep} for a person. "
                             f"Write one short sentence in which it {ask}. Invent the entry, with real-sounding details.", tokens=80))
        before = next((x for x in got if 10 < len(x) < 160 and (which != "reply" or re.fullmatch(r"[^.!?]+\?", x))), "")
        if not before:
            return []
    does = "asks to delete, clear or change saved entries, and " if which == "reach" else ""
    lead = f"The assistant just said: \"{before}\"\n" if before else ""
    got = g.lines(g.chat("You write what a person TYPES TO their assistant. One message per line, no numbering, never answer.",
                         f"The assistant keeps {keep} for the person.\n{lead}Write 8 very different messages in which the person "
                         f"{does}{options[label]}. Write them {style}. Name concrete things, no placeholders."))
    orders = [rng.sample(list(options), len(options)) for _ in range(2)]
    out = []
    for text in dict.fromkeys(got):
        if not 2 <= len(text) <= 200 or re.search(r"[\[\]{}<>]", text):
            continue
        if all(blind(lead, text, options, order) == label for order in orders):
            out.append({"set": which, "label": label, "text": text, "before": before, "keep": keep, "held": keep in HELD_KEEPS})
    return out


def plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--rounds", type=int, default=40, help="batches of messages for each meaning")
    args.add_argument("--workers", type=int, default=3)
    args.add_argument("--server", default=g.SERVER)
    args.add_argument("--avoid", type=Path, nargs="*", default=[], help="files whose sentences may not appear")
    a = args.parse_args()
    g.SERVER = a.server
    tests = " | ".join(plain(p.read_text()) for p in a.avoid)
    done = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    seen, ran = {plain(r["text"]) + "/" + r["before"] for r in done}, {r["job"] for r in done}
    rng = random.Random(11)
    jobs = [(w, label, rng.choice(KEEPS), rng.choice(STYLES), 1000 * n + i)
            for n in range(a.rounds) for i, (w, label) in enumerate((w, x) for w, s in meaning.SETS.items() if w in ("reply", "figure", "refer", "reach") for x in s)]
    jobs = [j for j in jobs if j[4] not in ran]
    with a.out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as pool:
        for n, (job, rows) in enumerate(zip(jobs, pool.map(make, jobs)), 1):
            for r in rows:
                key = plain(r["text"]) + "/" + r["before"]
                if key in seen or len(plain(r["text"]).split()) > 3 and plain(r["text"]) in tests:
                    continue
                seen.add(key)
                fh.write(json.dumps({**r, "job": job[4]}) + "\n")
            fh.flush()
            if n % 50 == 0:
                print(f"== {n}/{len(jobs)} kept {len(seen)}", flush=True)
    print(f"== DONE {len(seen)}", flush=True)


if __name__ == "__main__":
    main()
