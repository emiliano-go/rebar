"""How people say when, written by local Dory. Code draws what is meant (a `When`), so the label is
exact; Dory only words it. Each amount is written in every role it can have ("in 5 days", "5 days
ago", "every 5 days", "for 5 days", "the last 5 days"), so that only the wording tells them apart.
A message is kept only if a blind reading picks the same shape, side and starting point.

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

from organ.graph.when import SETS, SIDE, UNITS, When
from training.understand import gaps_data as g
from training.understand.meaning_data import STYLES, plain

ABOUT = ["a visit", "a payment", "a class", "a repair", "a trip", "a delivery", "a medicine", "a match", "a deadline", "a birthday",
         "a phone call", "a shift at work", "cleaning", "a course", "an interview", "a rent", "a show", "a swim"]
HELD_ABOUT = {"a show", "a repair", "a swim"}
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = "January February March April May June July August September October November December".split()
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()


# words that also name a day or a month, in the sense that does not
OTHERWISE = ["may (is allowed to, or perhaps)", "march (to walk, or a protest)", "sat (past of sit)", "sun (in the sky)", "mar (to spoil)",
             "wed (to marry)", "august (dignified)", "april (a woman's name)", "june (a woman's name)", "may (a woman's name)",
             "second (the one after the first)", "mon (a name)", "jan (a man's name)", "friday (the name of a pet)"]


def held(w: When) -> bool:
    """Structures the training never shows: counting back from a named day, and repeating every few months."""
    return w.counted == "stated" and w.side == "back" or w.shape == "repeat" and w.unit == "month" and (w.amount or 1) > 1


def draw(rng: random.Random) -> list[When]:
    """One amount, or one day, in each of the ways it can be meant."""
    unit = rng.choice(UNITS)
    n = rng.randint(2, {"day": 25, "week": 9, "month": 8, "year": 6}[unit])
    day = rng.choice([dict(weekday=rng.randrange(7)), dict(month=rng.randint(1, 12), day=rng.randint(1, 28)), dict(day=rng.randint(1, 28))])
    kind = rng.random()
    if kind < 0.45:
        return [When("once", "ahead", "now", n, unit), When("once", "back", "now", n, unit), When("stretch", "ahead", "now", n, unit),
                When("stretch", "back", "now", n, unit), When("repeat", "ahead", "now", n, unit), When("length", "ahead", "now", n, unit)]
    if kind < 0.7:
        return [When("once", "ahead", "itself", **day), When("once", "back", "itself", **day), When("repeat", "ahead", "itself", **day),
                When("once", "ahead", "stated", n, unit, **day), When("once", "back", "stated", n, unit, **day)]
    if kind < 0.85:
        return [When("stretch", s, "now", None, unit if unit != "day" else "week") for s in SIDE]
    month = rng.randint(1, 12)
    return [When("stretch", "ahead", "itself", month=month), When("stretch", "back", "itself", month=month)]


def meant(w: When) -> str:
    """The situation in plain, unidiomatic words: Dory finds the idiom."""
    amount = "%d %ss" % (w.amount, w.unit) if w.amount else ""
    named = (DAYS[w.weekday] if w.weekday is not None else "%d %s" % (w.day, MONTHS[w.month - 1]) if w.month and w.day
             else MONTHS[w.month - 1] if w.month else "day number %d of the month" % w.day if w.day else "")
    if w.shape == "length":
        return "it takes %s; they do not say when it is" % amount
    if w.shape == "repeat":
        return "it comes back again and again, one time per %s" % (amount or {True: "week, on " + named}.get(
            w.weekday is not None, ("year, on " if w.month else "month, on ") + named))
    if w.counted == "itself":
        return "it %s %s, the %s one from today" % ("falls in" if w.shape == "stretch" else "is on", named,
                                                    "nearest past" if w.side == "back" else "nearest coming")
    if w.shape == "once":
        return "it is %s %s %s" % (amount, "later than" if w.side == "ahead" else "earlier than", "today" if w.counted == "now" else named)
    if w.amount:
        return "it goes on during the whole time from today until %s from now" % amount if w.side == "ahead" else \
            "it went on during the whole time from %s back until today" % amount
    return "it falls in the %s that %s" % (w.unit, {"ahead": "comes after the present one", "back": "came before the present one",
                                                   "here": "is going on now"}[w.side])


SHOWN = [       # what is meant -> how people put it; about things that are never drawn
    ("it is 3 days later than today", "picking up the kite in 3 days"),
    ("it is 10 weeks earlier than today", "we got the piano 10 weeks ago"),
    ("it comes back again and again, one time per 3 days", "the ferns get watered every 3 days"),
    ("it takes 2 hours; they do not say when it is", "the ferry ride takes 2 hours"),
    ("it went on during the whole time from 6 months back until today", "haven't touched the piano these past 6 months"),
    ("it goes on during the whole time from today until 2 weeks from now", "I'm looking after the parrot for the next 2 weeks"),
    ("it is 2 days later than 3 May", "the kite festival is 2 days after 3 May"),
    ("it is on Tuesday, the nearest past one from today", "the parrot got out on Tuesday"),
    ("it falls in the month that came before the present one", "sold the piano last month"),
]


def echoes(text: str, w: When) -> bool:
    """Four words in a row out of the situation as we worded it: written to the label, not by a person."""
    words, ours = plain(text).split(), " | ".join(plain(x) for x in [meant(w), *(d for o in SETS.values() for d in o.values())])
    return any(" ".join(words[i:i + 4]) in ours for i in range(len(words) - 3))


def says(w: When, text: str) -> bool:
    """Do the closed words of the message match: the same amount, the same named day, no other figure?"""
    low = text.lower()
    figures = [int(x) for x in re.findall(r"\d+", low)] + [NUMBERS.index(x) for x in re.findall(r"[a-z]+", low) if x in NUMBERS[2:]]
    want = [x for x in (w.amount, w.day) if x]
    if sorted(figures) != sorted(want):
        return False
    named = [i for i, d in enumerate(DAYS) if re.search(r"\b%s" % d[:3].lower(), low)]
    return named == ([] if w.weekday is None else [w.weekday]) and (w.month is None or MONTHS[w.month - 1][:3].lower() in low)


def blind(text: str, w: When, rng: random.Random) -> bool:
    gold = {"shape": w.shape, "side": w.side, "from": w.counted}
    for which, options in SETS.items():
        if w.shape in ("length", "repeat", "none") and which != "shape":
            continue
        order = rng.sample(list(options), len(options))
        read = g.chat("You read one message and pick the one description that fits it best. Answer with its number only.",
                      "The person typed: \"%s\"\nThe time they mention:\n%s" % (
                          text, "\n".join("%d. %s" % (i, options[o]) for i, o in enumerate(order, 1))), temperature=0.0, tokens=6)
        found = re.search(r"\d+", read)
        if not found or not 1 <= int(found.group()) <= len(order) or order[int(found.group()) - 1] != gold[which]:
            return False
    return True


def lookalikes(rng: random.Random, seed: int) -> tuple[int, int, list[dict]]:
    word, about = rng.choice(OTHERWISE), rng.choice(ABOUT)
    got = g.lines(g.chat("You write what a person TYPES TO their assistant. One message per line, no numbering, never answer.",
                         "Write 6 very different messages, %s, that mention %s and use the word %s in exactly that sense. They say nothing "
                         "about when anything is: no day, date, month or time." % (rng.choice(STYLES[1:11]), about, word)))
    w = When("none")
    keep = [t for t in dict.fromkeys(got) if 6 <= len(t) <= 200 and re.search(r"\b%s" % word.split()[0], t, re.I)]
    return seed, len(keep), [{"text": t, "job": seed, "about": about, "when": asdict(w), "held": "topic" if about in HELD_ABOUT else ""}
                             for t in keep if blind(t, w, rng) and blind(t, w, rng)]


def make(seed: int) -> tuple[int, int, list[dict]]:
    rng = random.Random(seed)
    if rng.random() < 0.3:
        return lookalikes(rng, seed)
    about, style, tried, out = rng.choice(ABOUT), rng.choice(STYLES[1:11]), 0, []
    for w in draw(rng):
        got = g.lines(g.chat("You write what a person TYPES TO their assistant. One message per line, no numbering, never answer.",
                             "%s\n\nMeant: %s\nWrite 5 very different messages like the ones above about %s, %s. Say the time the way people "
                             "really say it, never the way it is worded here. No other times, dates or numbers." % (
                                 "\n".join("Meant: %s\nTyped: %s" % x for x in rng.sample(SHOWN, 4)), meant(w), about, style)))
        for text in dict.fromkeys(got):
            text = re.sub(r"^Typed:\s*", "", text)
            if 6 <= len(text) <= 200 and says(w, text) and not echoes(text, w):
                tried += 1
                if blind(text, w, rng) and blind(text, w, rng):        # the choices in another order each time
                    out.append({"text": text, "job": seed, "about": about, "when": asdict(w),
                                "held": "topic" if about in HELD_ABOUT else "structure" if held(w) else ""})
    return seed, tried, out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--hours", type=float, default=1.0)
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
            for _, n, rows in workers.map(make, batch):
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
