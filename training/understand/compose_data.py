"""How sentences are put together, written by local Dory: which thing each stated part belongs to,
what it says about that thing, and how the thing stands. No store of ours is named.

Code asks for a structure (a topic, one to four things, what is said of each, how it stands) so
that all of them come up; Dory writes the message as a person would. What the message then really
says is marked by two separate readings that see only the message, each with the choices in its own
order. It is kept if both mark the same things, parts and standings, every part stands in it once
and no figure is left unmarked. Code then puts other figures in, so that no figure goes with a role
by habit.

Never trained on, for the exam: HELD_TOPICS, HELD_ROLES (two roles on one thing) and four things at once.

    python -m training.understand.compose_data --out FILE --hours 2 --server URL --avoid TEST...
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

from organ.graph.meaning import ROLE, STATUS
from training.understand import gaps_data as g
from training.understand.meaning_data import STYLES, plain

TOPICS = ["clothes", "food and drink", "tools and repairs", "pets", "a garden", "school", "an office", "health", "sport",
          "music", "a wedding", "a car", "a house move", "travel", "children", "electronics", "furniture", "a small shop",
          "hobbies", "bills", "a farm", "a hospital", "cooking for guests", "a holiday"]
HELD_TOPICS = {"a wedding", "a farm", "music"}
HELD_ROLES = {frozenset(("paid", "many")), frozenset(("who", "long"))}
FITS = {"happened": ("paid", "many", "when", "long", "who", "where"), "planned": ("paid", "many", "when", "long", "who", "where"),
        "needed": ("many", "when", "who", "paid"), "holds": ("many", "paid", "where", "mark", "who", "long")}
ASKED = {        # the same roles and standings as a writer is asked for them
    "paid": "what it cost or brought in", "many": "how many", "when": "the day or time", "long": "how long it takes or took",
    "who": "who with, for or from", "where": "the place", "mark": "its code, number or label",
    "happened": "something done or over", "planned": "something arranged for later", "needed": "something still to get or do",
    "holds": "how something is these days"}
SHOWN = [       # how people type, and how to mark it; topics that are never drawn
    ("two things: something done or over, with what it cost or brought in; something still to get or do, with how many",
     {"status": ["happened", "needed"], "message": "finally got the kite, 14 quid. still need 6 candles tho",
      "things": [{"name": "kite", "paid": "14"}, {"name": "candles", "many": "6"}]}),
    ("one thing: something arranged for later, with the day or time, who with, for or from",
     {"status": ["planned"], "message": "Seeing Priya about the choir thing on Thursday", "things": [{"name": "choir thing", "when": "Thursday", "who": "Priya"}]}),
    ("two things: something done or over, with how many, the day or time; something done or over, with what it cost or brought in",
     {"status": ["happened", "happened"], "message": "Sold 9 raffle tickets this morning and made 35 on the cake stall",
      "things": [{"name": "raffle tickets", "many": "9", "when": "this morning"}, {"name": "cake stall", "paid": "35"}]}),
    ("one thing: how something is these days, with its code, number or label, the place",
     {"status": ["holds"], "message": "the bike lock is 4471, it hangs in the hallway", "things": [{"name": "bike lock", "mark": "4471", "where": "hallway"}]}),
]


def scene(rng: random.Random) -> dict:
    rows = []
    for _ in range(rng.choice([1, 2, 2, 2, 3, 3, 4])):
        status = rng.choice(list(STATUS))
        rows.append({"status": status, "roles": rng.sample(FITS[status], rng.choice([1, 1, 2]))})
    return {"topic": rng.choice(TOPICS), "rows": rows}


def asked(rows: list[dict]) -> str:
    return "%s thing%s: %s" % (["one", "two", "three", "four"][len(rows) - 1], "s" * (len(rows) > 1), "; ".join(
        "%s, with %s" % (ASKED[r["status"]], ", ".join(ASKED[x] for x in r["roles"])) for r in rows))


def other_figures(text: str, rows: list[dict], rng: random.Random) -> tuple[str, list[dict]]:
    """The message with other figures of the same length in it, the same ones in its marked parts."""
    fresh: dict[str, str] = {}
    for row in rows:
        for role, part in row["parts"]:
            if role in ("paid", "many", "mark") and part.isdigit():
                size = len(part) if role == "mark" else rng.choice([1, 2, 2])       # one habit for prices and counts
                fresh[part] = str(rng.randint(2 if size == 1 else 10 ** (size - 1), 10 ** size - 1))
    if len(set(fresh.values())) < len(fresh) or set(fresh.values()) & set(re.findall(r"\d+", text)):
        return text, rows
    for old in fresh:
        text = re.sub(r"(?<![\w.,])%s(?!\w|[.,]\d)" % old, fresh[old], text)
    return text, [{**r, "parts": [[role, fresh.get(p, p)] for role, p in r["parts"]]} for r in rows]


def echoes(text: str) -> bool:
    """Four words in a row out of our own descriptions: written to the label, not by a person."""
    words = plain(text).split()
    ours = " | ".join(plain(x) for x in [*ROLE.values(), *STATUS.values(), *ASKED.values()])
    return any(" ".join(words[i:i + 4]) in ours for i in range(len(words) - 3))


def held(sc: dict) -> str:
    if sc["topic"] in HELD_TOPICS:
        return "topic"
    if len(sc["rows"]) == 4:
        return "four things"
    return "roles" if any(frozenset(r for r, _ in row["parts"]) in HELD_ROLES for row in sc["rows"]) else ""


def once(part: str, text: str) -> bool:
    return len(re.findall(r"(?<![\w.,])%s(?!\w|[.,]\d)" % re.escape(part), text, re.I)) == 1


def reading(text: str, rng: random.Random) -> list[dict] | None:
    """What the message tells, marked by a reader that knows nothing of what was asked for."""
    roles, states = rng.sample(list(ROLE), len(ROLE)), rng.sample(list(STATUS), len(STATUS))
    examples = "\n\n".join("Message: %s\n%s" % (b["message"], json.dumps({"things": [
        {"name": t["name"], "status": st, **{k: v for k, v in t.items() if k != "name"}} for t, st in zip(b["things"], b["status"])]}))
        for _, b in rng.sample(SHOWN, 3))
    said = g.chat("You mark what a message tells. Answer with one JSON object and nothing else.",
                  "List the things the message tells about, in order. A thing is what is bought, done, arranged, needed or described, never a "
                  "person, place or time. For each give \"name\", \"status\" and every detail the message states of it, copied exactly.\n"
                  "status:\n%s\ndetails:\n%s\n\n%s\n\nMessage: %s" % (
                      "\n".join("- %s: it %s" % (x, STATUS[x]) for x in states), "\n".join("- %s: %s" % (r, ASKED[r]) for r in roles),
                      examples, text), temperature=0.0, tokens=300)
    try:
        things = json.loads(said[said.index("{"):said.rindex("}") + 1])["things"]
        rows = [{"thing": str(t["name"]).strip(), "status": t["status"],
                 "parts": sorted([r, str(t[r]).strip()] for r in ROLE if t.get(r) not in (None, "", []))} for t in things]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    return rows if rows and all(r["status"] in STATUS for r in rows) else None


def make(seed: int) -> tuple[int, Counter, list[dict]]:
    rng = random.Random(seed)
    sc, seen, out = scene(rng), Counter(), []
    examples = "\n".join("%s -> %s" % (a, b["message"]) for a, b in rng.sample(SHOWN, 3))
    said = g.lines(g.chat("You invent messages people type to their assistant to tell it things. Real, ordinary, specific. One message a "
                          "line, no numbering, never answer.",
                          "%s\n\n%s ->\nWrite 6 of these about %s, %s. They differ in things, figures, verbs and word order." % (
                              examples, asked(sc["rows"]), sc["topic"], rng.choice(STYLES[1:11])), temperature=1.0, tokens=500))
    for text in dict.fromkeys(said):
        if not 8 <= len(text) <= 300 or "->" in text or echoes(text):
            continue
        seen["written"] += 1
        rows = reading(text, rng)
        words = [w for r in rows or () for w in [r["thing"], *(p for _, p in r["parts"])]]
        if not rows or len(rows) > 4 or len({w.lower() for w in words}) < len(words) or not all(w and once(w, text) for w in words):
            seen["not marked word for word"] += 1
        elif g.digits(text) != g.digits(" ".join(words)):
            seen["a figure left out"] += 1
        elif reading(text, rng) != rows:
            seen["two readings differ"] += 1
        else:
            text, rows = other_figures(text, rows, rng)
            whole = {"topic": sc["topic"], "rows": rows}
            out.append({"text": text, "job": seed, "held": held(whole), **whole})
    return seed, seen, out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--hours", type=float, default=2.0)
    args.add_argument("--jobs", type=int, default=10 ** 6)
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--server", default=g.SERVER)
    args.add_argument("--avoid", type=Path, nargs="*", default=[], help="files whose sentences may not appear")
    a = args.parse_args()
    g.SERVER = a.server
    tests = " | ".join(plain(p.read_text()) for p in a.avoid)
    done = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    seen, seed = {plain(r["text"]) for r in done}, max((r["job"] for r in done), default=0) + 1
    end, tally, kept, last = time.time() + a.hours * 3600, Counter(), 0, seed + a.jobs
    with a.out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as workers:
        while time.time() < end and seed < last:
            batch = range(seed, min(seed + 6, last))
            seed = batch.stop
            for _, n, rows in workers.map(make, batch):
                tally += n
                for r in rows:
                    if plain(r["text"]) not in seen and plain(r["text"]) not in tests:
                        seen.add(plain(r["text"]))
                        kept += 1
                        fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"== jobs to {seed} kept {kept}, {len(seen)} in all; {dict(tally)}", flush=True)
    print(f"== DONE {len(seen)}", flush=True)


if __name__ == "__main__":
    main()
