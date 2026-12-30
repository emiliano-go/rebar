"""How people say when, written by local Dory: the same words of time in every sense they can have.

Code draws only the bare words ("5 weeks", "Sunday", "May", "week") and Dory writes freely around
them, asked for a different sense each time but never told which: nothing of ours can leak into the
text, and no label rests on what we meant. What a sentence says is what two blind readings find in
it, each picking among all the meanings those words can have ("5 weeks from now", "5 weeks ago",
"every 5 weeks", "not a time", ...), in its own order. Code lists the meanings and checks the figures.

Kept out of training, for the exam: HELD_ABOUT topics, and HELD (structures never shown).

    python -m training.understand.when_data --out FILE --hours 1 --server URL --avoid TEST...
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import time
from dataclasses import asdict
from pathlib import Path

from organ.graph.when import SIDE, UNITS, When
from training.understand import gaps_data as g
from training.understand.meaning_data import STYLES, plain

ABOUT = ["a visit", "a payment", "a class", "a repair", "a trip", "a delivery", "a medicine", "a match", "a deadline", "a birthday",
         "a phone call", "a shift at work", "cleaning", "a course", "an interview", "a rent", "a show", "a swim"]
HELD_ABOUT = {"a show", "a repair", "a swim"}
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = "January February March April May June July August September October November December".split()
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
EACH = 6
# left to itself Dory hardly ever writes these: what the messages are about is then said, never how to word it
LEAN = {"repeat": "done again and again, and the message tells how often or on which day it comes round", "length": "and the message tells how much time it takes or lasts, not when it is",
        "none": "somebody or something with that name: a friend, a cat, a street, a song. The message tells what they are like or did, and no day or month is meant"}


def held(w: When) -> bool:
    """Structures the training never shows: counting back from a named day, and repeating every few months."""
    return w.counted == "stated" and w.side == "back" or w.shape == "repeat" and w.unit == "month" and (w.amount or 1) > 1


def draw(rng: random.Random) -> tuple[str, list[When]]:
    """The bare words, and every meaning they can have."""
    unit = rng.choice(UNITS)
    n = rng.randint(2, {"day": 25, "week": 9, "month": 8, "year": 6}[unit])
    named = rng.choice([dict(weekday=rng.randrange(7)), dict(month=rng.randint(1, 12), day=rng.randint(1, 28))])
    kind = rng.random()
    if kind < 0.4:
        return "%d %ss" % (n, unit), [When(s, side, "now", n, unit) for s in ("once", "stretch") for side in ("ahead", "back")] + [
            When("repeat", "ahead", "now", n, unit), When("length", "ahead", "now", n, unit)]
    if kind < 0.6:
        return called(**named), [When("once", s, "itself", **named) for s in ("ahead", "back")] + [When("repeat", "ahead", "itself", **named), When("none")]
    if kind < 0.7:
        return "%d %ss" % (n, unit) + '", and elsewhere in it, joined by a relation, "' + called(**named), [When("once", s, "stated", n, unit, **named) for s in ("ahead", "back")]
    if kind < 0.85:
        unit = rng.choice(UNITS[1:])
        return unit, [When("stretch", s, "now", None, unit) for s in SIDE] + [When("once", s, "now", 1, unit) for s in ("ahead", "back")] + [
            When("repeat", "ahead", "now", 1, unit), When("length", "ahead", "now", 1, unit)]
    month = rng.randint(1, 12)
    return called(month=month), [When("stretch", s, "itself", month=month) for s in ("ahead", "back")] + [When("none")]


def called(weekday: int | None = None, month: int | None = None, day: int | None = None) -> str:
    return DAYS[weekday] if weekday is not None else "%d %s" % (day, MONTHS[month - 1]) if day else MONTHS[month - 1]


def plainly(w: When) -> str:
    """One meaning, in words that can stand in a list beside the others."""
    amount = "%d %s%s" % (w.amount, w.unit, "s" * (w.amount > 1)) if w.amount else ""
    named = called(w.weekday, w.month, w.day) if w.weekday is not None or w.month else ""
    if w.shape == "none":
        return "not a time: the word is a name or means something else"
    if w.shape == "length":
        return "something takes or lasts %s, without saying when" % amount
    if w.shape == "repeat":
        return "again and again, every %s" % (amount or named)
    if w.counted == "stated":
        return "%s %s %s" % (amount, "after" if w.side == "ahead" else "before", named)
    if w.amount:
        return ("all along or somewhere during the %s %s" % ("coming" if w.side == "ahead" else "past", amount) if w.shape == "stretch"
                else "at one moment, %s %s" % (amount, "from now" if w.side == "ahead" else "ago"))
    return "%s, %s" % (named or {"ahead": "next ", "back": "last ", "here": "this "}[w.side] + w.unit,
                       {"ahead": "still to come", "back": "already over", "here": "going on now"}[w.side])


def says(w: When, text: str) -> bool:
    """The exact part, by code: the same amount, the same named day, no other figure."""
    low = text.lower()
    figures = [int(x) for x in re.findall(r"\d+", low)] + [NUMBERS.index(x) for x in re.findall(r"[a-z]+", low) if x in NUMBERS[2:]]
    names = [i for i, d in enumerate(DAYS) if re.search(r"\b(?:%s|%s)s?\b" % (d[:3].lower(), d.lower()), low)]
    return sorted(figures) == sorted(([w.amount] if (w.amount or 1) > 1 else []) + ([w.day] if w.day else [])) and names == ([] if w.weekday is None else [w.weekday]) \
        and (w.month is None or MONTHS[w.month - 1][:3].lower() in low)


# senses a time can also have that the head has no place for: a reader must be able to say so
BEYOND = ("a limit: by, before, until or since then", "how old, how far or how much, not when", "counted from some other event", "two separate times, neither counted from the other",
          "how long something goes on, from or up to a day", "none of these, or unclear")


def reading(text: str, among: list[When], rng: random.Random) -> When | None:
    """Which of the meanings a reader finds that sees only the message."""
    order = rng.sample([*among, *BEYOND], len(among) + len(BEYOND))
    said = g.chat("You read one message and pick what it says about the time. Answer with its number only.",
                  "Message: \"%s\"\n%s" % (
                      text, "\n".join("%d. %s" % (i, w if isinstance(w, str) else plainly(w)) for i, w in enumerate(order, 1))), temperature=0.0, tokens=6)
    n = re.search(r"\d+", said)
    found = order[int(n.group()) - 1] if n and 1 <= int(n.group()) <= len(order) else None
    return found if isinstance(found, When) else None


def make(seed: int, lean: list[str] = []) -> tuple[int, int, list[dict]]:
    rng = random.Random(seed)
    (words, among), about = draw(rng), rng.choice(ABOUT)
    shape = rng.choice(lean) if lean else None
    while shape and shape not in {w.shape for w in among}:
        words, among = draw(rng)
    subject = "%s, %s" % (about, LEAN[shape]) if shape in ("repeat", "length") else LEAN[shape] if shape else about
    got = g.lines(g.chat("You write what ordinary people type to their assistant. Real, natural. One message per line, no numbering, never answer.",
                         "Write %d messages about %s, %s. Every one has \"%s\" in it, %s: vary what "
                         "stands around it, the tense and the verb. No other times, dates or numbers." % (
                             EACH, subject, rng.choice(STYLES[1:11]), words, "each worded in its own way" if shape else "and each time in a different sense"),
                         temperature=1.0, tokens=260))
    out, tried = [], 0
    for text in dict.fromkeys(got):
        if not 6 <= len(text) <= 200:
            continue
        tried += 1
        w = reading(text, among, rng)
        if w and w == reading(text, among, rng) and (w.shape == "none" or says(w, text)):
            out.append({"text": text, "job": seed, "about": about, "when": asdict(w),
                        "held": "topic" if about in HELD_ABOUT else "structure" if held(w) else ""})
    return seed, tried, out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--hours", type=float, default=1.0)
    args.add_argument("--lean", nargs="*", default=[], choices=LEAN, help="ask for messages where these senses are likely")
    args.add_argument("--jobs", type=int, default=10 ** 6)
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--server", default=g.SERVER)
    args.add_argument("--avoid", type=Path, nargs="*", default=[], help="files whose sentences may not appear")
    a = args.parse_args()
    g.SERVER = a.server
    tests = " | ".join(plain(p.read_text()) for p in a.avoid)
    done = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    seen, seed = {plain(r["text"]) for r in done}, max((r["job"] for r in done), default=0) + 1
    end, tried, kept, last = time.time() + a.hours * 3600, 0, 0, seed + a.jobs
    with a.out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as workers:
        while time.time() < end and seed < last:
            batch = range(seed, min(seed + 4, last))
            seed = batch.stop
            for _, n, rows in workers.map(lambda s: make(s, a.lean), batch):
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
