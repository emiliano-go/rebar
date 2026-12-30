"""How sentences are put together, written by local Dory: which thing each stated part belongs to,
what it says about that thing, and how the thing stands. No store of ours is named: a scene is
one to four everyday things with attributes, all drawn by code, and Dory says it as one message.

Every scene is written twice, the second time with the same words in other roles (12 paid for it
against 12 of it), so that only the sentence tells them apart. A message is kept only if every part
stands in it once, no other figure appears, and a blind reading recovers the whole scene.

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
SWAPS = {"paid": "many", "many": "paid"}        # the same bare figure reads either way


def value(rng: random.Random, role: str, pools: dict) -> str:
    if role == "paid":
        n = rng.choice([rng.randint(2, 60), rng.randint(2, 60), round(rng.uniform(1, 90), 2)])
        return rng.choice(["{}", "{}", "{}", "${}", "{} euros"]).format(n)
    if role == "many":
        return str(rng.randint(2, 60))
    if role == "long":
        return "%d %s" % (rng.randint(2, 12), rng.choice(["minutes", "hours", "days", "weeks", "months"]))
    if role == "mark":
        return rng.choice(["%d%s" % (rng.randint(100, 9999), rng.choice("ABKX")), str(rng.randint(10000, 999999))])
    if role == "when":
        return g.value(rng, rng.choice(["date", "date", "time"]), {"bare": True})
    return rng.choice(pools["people" if role == "who" else "places"])


def scene(rng: random.Random, pools: dict) -> dict:
    topic = rng.choice(TOPICS)
    many = rng.choice([1, 2, 2, 2, 3, 3, 4])
    rows = []
    for thing in rng.sample(pools["things"][topic], many):
        status = rng.choice(list(STATUS))
        roles = rng.sample(FITS[status], rng.choice([1, 1, 2]))
        rows.append({"thing": thing, "status": status, "parts": [[r, value(rng, r, pools)] for r in roles]})
    return {"topic": topic, "rows": rows}


def swapped(sc: dict) -> dict | None:
    """The same things and words, each bare figure in the other role."""
    rows, changed = [], False
    for row in sc["rows"]:
        parts = []
        for role, v in row["parts"]:
            other = SWAPS.get(role)
            if other and v.isdigit() and other in FITS[row["status"]] and other not in [r for r, _ in row["parts"]]:
                role, changed = other, True
            parts.append([role, v])
        rows.append({**row, "parts": parts})
    return {**sc, "rows": rows} if changed else None


def held(sc: dict) -> str:
    if sc["topic"] in HELD_TOPICS:
        return "topic"
    if len(sc["rows"]) == 4:
        return "four things"
    return "roles" if any(frozenset(r for r, _ in row["parts"]) in HELD_ROLES for row in sc["rows"]) else ""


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


def make(job) -> tuple[int, int, list[dict]]:
    seed, pools = job
    rng = random.Random(seed)
    first = scene(rng, pools)
    tried, out = 0, []
    for sc in filter(None, (first, swapped(first))):
        words = [v for r in sc["rows"] for _, v in r["parts"]] + [r["thing"] for r in sc["rows"]]
        if len({w.lower() for w in words}) < len(words):
            continue
        facts = "\n".join("- %s: it %s; %s" % (r["thing"], STATUS[r["status"]], "; ".join(
            '"%s" %s' % (v, ROLE[role]) for role, v in r["parts"])) for r in sc["rows"])
        for text in dict.fromkeys(g.lines(g.chat(
                "You write what a person TYPES TO their assistant. One message per line, no numbering, never answer.",
                "The person tells all of this in one message:\n%s\nWrite 4 very different messages, %s. Vary the order and the verbs. "
                "Use the quoted words and the names of the things exactly, and no other figures." % (facts, rng.choice(STYLES[1:11])),
                tokens=500))):
            if not 6 <= len(text) <= 400 or not all(once(w, text) for w in words):
                continue
            if g.digits(text) != g.digits(" ".join(words)):
                continue
            tried += 1
            if recovered(text, sc, rng):
                out.append({"text": text, "job": seed, "held": held(sc), **sc})
    return seed, tried, out


def pools_of(path: Path) -> dict:
    if path.is_file():
        return json.loads(path.read_text())
    def varied(asks: list[str]) -> list[str]:
        """A few from each list: one long list from Dory runs down the alphabet."""
        return [x for ask in asks for x in g.pool(ask, 2)[:14] if not re.search(r"\d", x)]

    pools = {"people": varied(["15 everyday first names of women, as different as possible", "15 everyday first names of men, as different as possible",
                               "15 first names from Asia, Africa and Latin America, mixed", "15 relatives, each as: my aunt",
                               "15 people one deals with, each as: my landlord, the plumber"]),
             "places": varied(["15 well-known cities, from different countries", "15 small towns in different countries",
                               "15 rooms or corners of a home, each as: the garage", "15 kinds of shop or public building, each as: the library"]),
             "things": {t: [x.lower() for x in g.pool(f"30 things, errands or events people mention when they talk about {t}: short noun "
                                                      "phrases of 1 to 3 words, no numbers.", 3) if not re.search(r"\d", x)] for t in TOPICS}}
    path.write_text(json.dumps(pools))
    return pools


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
    pools = pools_of(a.out.with_suffix(".pools.json"))
    tests = " | ".join(plain(p.read_text()) for p in a.avoid)
    done = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    seen, seed = {plain(r["text"]) for r in done}, max((r["job"] for r in done), default=0) + 1
    end, tried, kept, last = time.time() + a.hours * 3600, 0, 0, seed + a.jobs
    print("== pools", {t: len(x) for t, x in pools["things"].items()}, flush=True)
    with a.out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as workers:
        while time.time() < end and seed < last:
            batch = range(seed, min(seed + 20, last))
            seed = batch.stop
            for _, n, rows in workers.map(make, [(i, pools) for i in batch]):
                tried += n
                for r in rows:
                    if plain(r["text"]) not in seen and plain(r["text"]) not in tests:
                        seen.add(plain(r["text"]))
                        kept += 1
                        fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"== jobs to {seed} kept {kept} of {tried} read, {len(seen)} in all", flush=True)
    print(f"== DONE {len(seen)}", flush=True)


if __name__ == "__main__":
    main()
