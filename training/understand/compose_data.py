"""How sentences are put together, written by local Dory: which thing each stated part belongs to,
what it says about that thing, and how the thing stands. No store of ours is named.

Code draws only the structure (a topic, one to four things, what is said of each, how it stands);
Dory invents the things and writes the message as a person would, marking its own parts. Then code
puts other figures in, so that no figure goes with a role by habit. A message is kept only if every
marked part stands in it once, no figure is unmarked, it does not echo our descriptions, and a blind
reading, given the choices in random order, recovers the whole scene.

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
     {"message": "finally got the kite, 14 quid. still need 6 candles tho",
      "things": [{"name": "kite", "paid": "14"}, {"name": "candles", "many": "6"}]}),
    ("one thing: something arranged for later, with the day or time, who with, for or from",
     {"message": "Seeing Priya about the choir thing on Thursday", "things": [{"name": "choir thing", "when": "Thursday", "who": "Priya"}]}),
    ("two things: something done or over, with how many; something done or over, with what it cost or brought in",
     {"message": "Sold 9 raffle tickets this morning and made 35 on the cake stall",
      "things": [{"name": "raffle tickets", "many": "9"}, {"name": "cake stall", "paid": "35"}]}),
    ("one thing: how something is these days, with its code, number or label, the place",
     {"message": "the bike lock is 4471, it hangs in the hallway", "things": [{"name": "bike lock", "mark": "4471", "where": "hallway"}]}),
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


def marked(made: dict, sc: dict) -> list[dict] | None:
    """What Dory marked, if it is the structure that was asked for."""
    things = made.get("things")
    if not isinstance(things, list) or len(things) != len(sc["rows"]):
        return None
    out = []
    for got, want in zip(things, sc["rows"]):
        if not isinstance(got, dict) or set(got) - {"name"} != set(want["roles"]) or not all(isinstance(v, (str, int, float)) for v in got.values()):
            return None
        out.append({"thing": str(got["name"]).strip(), "status": want["status"], "parts": [[r, str(got[r]).strip()] for r in want["roles"]]})
    return out


def held(sc: dict) -> str:
    if sc["topic"] in HELD_TOPICS:
        return "topic"
    if len(sc["rows"]) == 4:
        return "four things"
    return "roles" if any(frozenset(row["roles"]) in HELD_ROLES for row in sc["rows"]) else ""


def once(part: str, text: str) -> bool:
    return len(re.findall(r"(?<![\w.,])%s(?!\w|[.,]\d)" % re.escape(part), text, re.I)) == 1


def recovered(text: str, sc: dict, rng: random.Random) -> bool:
    """A blind reading of the message finds the same scene; the choices come in a random order."""
    things = rng.sample([r["thing"] for r in sc["rows"]], len(sc["rows"]))
    roles, states = rng.sample(list(ROLE), len(ROLE)), rng.sample(list(STATUS), len(STATUS))
    parts = [(v, r["thing"], role) for r in sc["rows"] for role, v in r["parts"]]
    rng.shuffle(parts)
    menu = "Things:\n" + "\n".join("%s. %s" % ("ABCD"[i], x) for i, x in enumerate(things))
    read = g.chat("You read one message closely. Answer only in the asked form.",
                  "Message: \"%s\"\n%s\nWhat a part can say:\n%s\nParts:\n%s\nFor each part, one line: <part number> <letter of the "
                  "thing it is about> <number of what it says>." % (
                      text, menu, "\n".join("%d. it %s" % (i, ROLE[r]) for i, r in enumerate(roles, 1)),
                      "\n".join("%d. \"%s\"" % (i, v) for i, (v, _, _) in enumerate(parts, 1))), temperature=0.0, tokens=80)
    got = {int(a): (b.upper(), int(c)) for a, b, c in re.findall(r"^\W*(\d+)\W+([A-Da-d])\W+(\d+)", read, re.M)}
    if any(got.get(i) != ("ABCD"[things.index(t)], roles.index(r) + 1) for i, (_, t, r) in enumerate(parts, 1)):
        return False
    read = g.chat("You read one message closely. Answer only in the asked form.",
                  "Message: \"%s\"\n%s\nHow a thing can stand:\n%s\nFor each thing, one line: <letter of the thing> <number of how it "
                  "stands>." % (text, menu, "\n".join("%d. it %s" % (i, STATUS[x]) for i, x in enumerate(states, 1))),
                  temperature=0.0, tokens=60)
    stands = {a.upper(): int(b) for a, b in re.findall(r"^\W*([A-Da-d])\W+(\d+)", read, re.M)}
    return all(stands.get("ABCD"[things.index(r["thing"])]) == states.index(r["status"]) + 1 for r in sc["rows"])


def written(text: str) -> list[dict]:
    """The JSON objects in what Dory answered, one a line."""
    out = []
    for line in text.splitlines():
        try:
            row = json.loads(line.strip().rstrip(","))
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("message"), str):
            out.append(row)
    return out


def make(seed: int) -> tuple[int, Counter, list[dict]]:
    rng = random.Random(seed)
    sc, seen, out = scene(rng), Counter(), []
    examples = "\n\n".join("Wanted: %s\n%s" % (a, json.dumps(b)) for a, b in rng.sample(SHOWN, 3))
    said = g.chat("You invent messages people type to their assistant to tell it things. Real, ordinary, specific. Answer with one JSON "
                  "object a line and nothing else. Every marked part is copied exactly from the message.",
                  "%s\n\nWanted: %s\nAbout: %s. Written %s. Write 5 messages that differ in things, verbs and word order. In each, the "
                  "things keep the order given, and there are no figures except the marked ones." % (
                      examples, asked(sc["rows"]), sc["topic"], rng.choice(STYLES[1:11])), temperature=1.0, tokens=700)
    for made in written(said):
        seen["written"] += 1
        text, rows = made["message"].strip(), marked(made, sc)
        words = [w for r in rows or () for w in [r["thing"], *(p for _, p in r["parts"])]]
        if not rows or not 6 <= len(text) <= 400 or len({w.lower() for w in words}) < len(words) or not all(w and once(w, text) for w in words):
            seen["badly marked"] += 1
            continue
        if g.digits(text) != g.digits(" ".join(words)) or echoes(text):
            seen["stray figure or echo"] += 1
            continue
        text, rows = other_figures(text, rows, rng)
        whole = {"topic": sc["topic"], "rows": rows}
        if not recovered(text, whole, rng):
            seen["read otherwise"] += 1
            continue
        out.append({"text": text, "job": seed, "held": held(sc), **whole})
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
            batch = range(seed, min(seed + 20, last))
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
