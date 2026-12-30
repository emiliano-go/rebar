"""What a message does with the steps already done in a chat, and which step it goes on from:
examples of meaning.NEXT. The past is given as steps of the loop graph, written by the code that
writes them when the head is used (chat_graph.Step.line), never as replies. Local Dory invents the entries and words the messages; code decides beforehand what each
message is to do and with which step. One is kept only when two blind readings find the same.

    python -m training.understand.next_data --out FILE --hours 1 --server URL --avoid TEST...
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import re
import time
from pathlib import Path

from organ.graph import chat_graph, meaning
from training.understand import gaps_data as g
from training.understand.meaning_data import HELD_KEEPS, KEEPS, STYLES, plain

TOPICS = [*KEEPS, "a flat that is being renovated", "a sports team", "a small shop's stock", "a choir's concerts", "houseplants", "a road trip",
          "a school class", "recipes", "a patient's notes", "a film collection", "a building site", "sheep and other animals", "loans to friends"]
HELD = HELD_KEEPS | {"recipes", "a building site"}      # never trained on: the exam's
SORTS = ("saved", "found", "read", "worked out", "changed", "removed", "called")
FIELDS = [("title", "amount"), ("title", "day", "time"), ("title", "day"), ("title", "count"), ("title", "place", "day"), ("title", "person", "day"),
          ("title", "amount", "day"), ("title", "note")]
NUMBERS = [("title", "amount"), ("title", "count"), ("title", "amount", "day")]
NEEDS = {"change": ["saved", "changed"], "undo": ["saved", "changed"], "again": [s for s in SORTS if s not in ("changed", "removed")], "more": ["saved", "found", "read", "called"], "work": ["saved", "found", "worked out"]}


def sum_(rng: random.Random) -> dict:
    a, b = rng.randint(3, 400), rng.randint(2, 40)
    sign, value = rng.choice([("+", a + b), ("-", a - b), ("*", a * b)])
    return {"of": f"{a} {sign} {b}", "result": value}


def past(sort: str, entry: dict) -> chat_graph.Step:
    """The entry as the step the loop would have left for it."""
    if sort == "read":
        return chat_graph.Step("", "document", asked=entry["question"], found=(entry["answer"],))
    if sort == "worked out":
        return chat_graph.Step("", "calculation", "calculator", after=entry)
    if sort == "found":
        return chat_graph.Step("", "query", "x", rows=(entry,))
    if sort == "called":
        rest = {k: v for k, v in entry.items() if k not in ("verb", "kind", "title")}
        return chat_graph.Step("", "%s_%s" % (entry["verb"], entry["kind"]), chat_graph.CLIENT, before={"name": entry["title"]}, after=rest)
    if sort == "removed":
        return chat_graph.Step("", "delete", "x", "k", before=entry)
    return chat_graph.Step("", "edit" if sort == "changed" else "create", "x", "k", after=entry)


def step(topic: str, sort: str, fields: tuple[str, ...], others: list[dict]) -> dict:
    """One entry: code says its fields, Dory what stands in them."""
    if sort == "read":
        fields = ("question", "answer")
    if sort == "called":
        fields = ("kind", *fields)
    said = g.chat("You invent realistic everyday data, in English. You answer with one flat JSON object only.",
                  f"One real-life entry about {topic} with exactly these fields: {', '.join(fields)}. Values the way people say them, short, concrete, never empty; the title is what the thing is called, 1 to 4 words; amount is a number of money, count a number."
                  + (" The question is one a person would ask of a document; the answer is the sentence in it that says so." if sort == "read" else "")
                  + (" The kind is one common noun in lower case for what sort of thing it is." if sort == "called" else "")
                  + (" Not one of these: " + " | ".join(str(o.get(fields[0])) for o in others) if others else ""), temperature=1.1, tokens=70)
    found = re.search(r"\{[^{}]*\}", said, re.S)
    try:
        entry = json.loads(found.group()) if found else {}
    except ValueError:
        return {}
    good = set(entry) == set(fields) and all(isinstance(v, (str, int, float)) and 0 < len(str(v)) <= (140 if sort == "read" else 60) for v in entry.values()) and all(
        re.search(r"\d", str(entry[f])) for f in ("amount", "count", "time") if f in entry) and all(str(v).isascii() for v in entry.values())
    if good and sort == "called" and not re.fullmatch(r"[a-z]{3,14}", str(entry["kind"])):
        return {}
    return {f: entry[f] for f in fields} if good else {}


SAID = {"saved": "the assistant saved: ", "found": "the assistant looked up: ", "read": "the assistant read in a document: ",
        "worked out": "the assistant worked out: ", "changed": "the assistant changed an entry to: ",
        "removed": "the assistant deleted: ", "called": "the assistant used a tool and got: "}


def reads(text: str, steps: list[str], order: list[str]) -> str:
    menu = "\n".join(f"{i}. {meaning.NEXT[name]}" for i, name in enumerate(order, 1))
    said = g.chat("You read one message and pick the one description that fits it best. Answer with its number only.",
                  "Steps done so far, oldest first:\n" + "\n".join(f"- {s}" for s in steps) + f"\nNow the person typed: \"{text}\"\nThe person:\n{menu}",
                  temperature=0.0, tokens=6)
    number = re.search(r"\d+", said)
    at = int(number.group()) if number else 0
    return order[at - 1] if 1 <= at <= len(order) else ""


def points(text: str, steps: list[str]) -> str:
    """The one step a blind reader thinks it is about, or "" for none or several."""
    menu = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
    said = g.chat("You say which earlier step a message is about. Answer with its number only; 0 if it is about none or about several.",
                  f"Steps, oldest first:\n{menu}\nNow the person typed: \"{text}\"", temperature=0.0, tokens=6)
    number = re.search(r"\d+", said)
    at = int(number.group()) if number else 0
    return steps[at - 1] if 1 <= at <= len(steps) else ""


def make(job) -> list[dict]:
    label, topic, style, seed = job
    rng = random.Random(seed)
    sorts = [rng.choice(list(SORTS)) for _ in range(rng.choice([1, 1, 2, 3]) if label != "work" else rng.choice([1, 2, 3]))]
    at = len(sorts) - 1 if rng.random() < 0.7 else rng.randrange(len(sorts))     # mostly the last one
    if label in NEEDS:
        sorts[at] = rng.choice(NEEDS[label])
        if label == "work":
            sorts = [sorts[at]] * len(sorts)
    fields, entries = rng.choice(NUMBERS if label == "work" else FIELDS), []
    for sort in sorts:
        entries.append(sum_(rng) if sort == "worked out" else step(topic, sort, fields, entries))
    if not all(entries):
        return []
    for sort, entry in zip(sorts, entries):
        if sort == "called":
            entry["verb"] = rng.choice(("get", "find", "check", "add", "create", "update"))
    steps = [past(s, e).line for s, e in zip(sorts, entries)]
    told = [SAID[s] + ", ".join(str(v) for k, v in e.items() if k != "verb") for s, e in zip(sorts, entries)]      # no field names: they would be copied
    if len(set(steps)) < len(steps):
        return []
    whole = label in ("work", "new", "react")           # about all of them, or none
    about = "The person goes on from the result shown.\n" if label == "work" and len(steps) == 1 else "" if whole else f"The step meant is this one: {told[at]}\n" + (
        "It was the last, so the person need not say which.\n" if at == len(steps) - 1 else "It was not the last, so the person gives a hint which, in few words.\n")
    got = g.lines(g.chat("You write what a person TYPES TO their assistant in the middle of a chat, in plain English. One message per line, no numbering, never answer.",
                         "So far, oldest first:\n" + "\n".join(f"- {s}" for s in told) + f"\n{about}Write 8 very different next messages in which "
                         f"the person {meaning.NEXT[label]}. People do not repeat what was just done; they point back at it or leave it out. "
                         f"Write them {rng.choice([style, style, 'short, as typed on a phone in a hurry, but a whole thought'])}. "
                         + ("Each says the new value itself. " if label == "change" else "") + "Name concrete things where something new is said, no placeholders."))
    out = []
    for text in dict.fromkeys(got):
        if not 2 <= len(text) <= 200 or re.search(r"[\[\]{}<>]", text):
            continue
        orders = [rng.sample(list(meaning.NEXT), len(meaning.NEXT)) for _ in range(2)]
        if any(reads(text, steps, order) != label for order in orders):
            continue
        if not whole and len(steps) > 1 and points(text, steps) != steps[at]:
            continue
        out.append({"set": "next", "label": label, "text": text, "before": "", "steps": steps, "step": None if whole else at,
                    "keep": topic, "held": topic in HELD})
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--hours", type=float, default=1)
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--server", default=g.SERVER)
    args.add_argument("--avoid", type=Path, nargs="*", default=[])
    a = args.parse_args()
    g.SERVER = a.server
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tests = " | ".join(plain(p.read_text()) for p in a.avoid)
    done = [json.loads(x) for x in a.out.read_text().splitlines()] if a.out.exists() else []
    seen, seed = {plain(r["text"]) + str(r["steps"]) for r in done}, max((r["job"] for r in done), default=0) + 1
    end, labels = time.time() + 3600 * a.hours, list(meaning.NEXT)
    with a.out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as pool:
        while time.time() < end:
            jobs = [(labels[s % len(labels)], random.Random(s).choice(TOPICS), random.Random(-s).choice(STYLES), s) for s in range(seed, seed + 14)]
            seed += len(jobs)
            work = {pool.submit(make, job): job for job in jobs}
            for ready in cf.as_completed(work):
                for r in ready.result():
                    key = plain(r["text"]) + str(r["steps"])
                    if key in seen or len(plain(r["text"]).split()) > 3 and plain(r["text"]) in tests:
                        continue
                    seen.add(key)
                    fh.write(json.dumps({**r, "job": work[ready][3]}) + "\n")
                fh.flush()
            print(f"== {time.strftime('%T')} jobs to {seed - 1} kept {len(seen)}", flush=True)


if __name__ == "__main__":
    main()
