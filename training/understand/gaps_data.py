"""What the open data lacks, written by local Dory: requests about our record tools, and
messages that need no tool. Values come from code; a message is kept only if its values stand in
it word for word, no other number appears, and a second, blind reading agrees on the tool.

    python -m training.understand.gaps_data --out DIR --hours 3.5     (Dory on 127.0.0.1:8810)
    ... --bare --server http://127.0.0.1:8080/v1/chat/completions

--bare writes what people type when they never name the list: "groceries 45 yesterday", "my sister
lives in Porto", "how much went on petrol", and requests that leave out what they are about.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from organ.graph.understand import from_registry
from training.understand.data import HELD_TOOLS, MEAN, REGISTRY

SERVER = "http://127.0.0.1:8810/v1/chat/completions"
STYLES = ["casual, lowercase", "short and blunt", "polite full sentences", "with slang",
          "as part of a longer remark", "like a busy parent", "like a small business owner",
          "without naming the list itself"]
BARE = ["in 2 to 6 lowercase words", "with typos and missing punctuation", "casual, lowercase",
        "as a passing remark about the day", "in one plain sentence", "with no verb like add, save, show or list"]
# how each action sounds from somebody who does not think in lists
SAYS = {"create": "states what happened, is planned or is true, so that the assistant keeps it",
        "edit": "says that something it already keeps is different now, or was wrong",
        "delete": "says that something it keeps is over, cancelled or no longer wanted",
        "query": "wants to be told something it keeps", "total": "asks what it comes to altogether, or how many there are"}
OWN = ("facts contacts expenses reminders meetings tasks shopping meds leave travel subscriptions inventory "
       "books notes goals invoices").split()     # what a person keeps; the rest is an office's
OTHER = ["a greeting or goodbye", "thanks or a compliment", "a question about the world",
         "a how-to question", "asking for advice or a recommendation", "asking to explain an idea",
         "asking to draft or reword a text", "a complaint or a feeling", "small talk",
         "a question about what the assistant can do"]
MONTHS = "January February March April May June July August September October November December"


def chat(system: str, prompt: str, temperature: float = 1.1, tokens: int = 400) -> str:
    body = json.dumps({"messages": [{"role": "system", "content": system},
                                    {"role": "user", "content": prompt}],
                       "temperature": temperature, "max_tokens": tokens,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(SERVER, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as out:
        return json.load(out)["choices"][0]["message"]["content"]


def lines(text: str) -> list[str]:
    return [re.sub(r"^[\s\-*\d.)]+(?=\D)", "", x).strip().strip('"') for x in text.splitlines()]


def pool(prompt: str, rounds: int = 4) -> list[str]:
    found: dict[str, None] = {}
    for _ in range(rounds):
        for item in lines(chat("You list items, one per line, nothing else.", prompt)):
            if 2 <= len(item) <= 40:
                found[item] = None
    return list(found)


def value(rng: random.Random, kind: str, pools: dict) -> str:
    if kind == "person":
        return rng.choice(pools["people"])
    if kind == "place":
        return rng.choice(pools["places"])
    if kind == "money":
        n = rng.choice([rng.randint(2, 99), rng.randint(100, 4000),
                        round(rng.uniform(1, 90), 2)])
        return rng.choice(["{}", "${}", "{} dollars", "{} euros", "€{}", "{} bucks"]).format(n)
    if kind == "number":
        return str(rng.randint(2, 60))
    if kind == "date":
        if pools.get("bare") and rng.random() < 0.6:
            return rng.choice(["yesterday", "today", "tonight", f"on {rng.choice(['mon', 'tues', 'fri', 'sun'])}day",
                               f"on the {rng.choice(['1st', '3rd', '12th', '20th', '28th'])}", "this week", "last week",
                               f"last {rng.choice(['monday', 'thursday', 'saturday'])}", "this month", "next month"])
        day = dt.date(2027, 1, 1) + dt.timedelta(rng.randint(0, 364))
        return rng.choice([f"{day.day} {day:%B}", f"{day:%B} {day.day}", day.isoformat(),
                           f"next {day:%A}", f"{day:%A}", "today", "tomorrow",
                           f"in {rng.randint(2, 20)} days"])
    if kind == "time":
        h, m = rng.randint(1, 12), rng.choice([0, 15, 30, 45])
        return rng.choice([f"{h}:{m:02d}", f"{h}pm", f"{h} am", f"{h} in the morning",
                           f"{h} tonight", "noon", f"in {h} hours", f"at {h}", f"{rng.randint(13, 22)}:{m:02d}"])
    return rng.choice(pools["values"])


def sample(rng: random.Random, tool, pools: dict) -> dict:
    action = rng.choice(tool.actions)
    values: dict[str, str] = {}
    if pools.get("bare") and tool.name == "facts" and action in ("create", "edit"):
        topic, what = rng.choice(pools["facts"])
        return {"tool": "facts", "action": action, "values": {"title": topic, "value": what}}
    if pools.get("bare") and rng.random() < 0.08:       # nothing said about which one: no words to mark
        return {"tool": tool.name, "action": action, "values": {}}
    for name, kind in tool.fields.items():
        kind = kind.split("@")[0]
        main = name in ("title", "item")
        if pools.get("bare") and kind in ("value", "source") and not main:
            continue        # a made-up status or code is not something people say
        if kind == "boolean" or not ((main and action != "total") or rng.random() < 0.3
                                     or (action == "create" and name == "amount")):
            continue
        values[name] = rng.choice(pools["items"][tool.name]) if main else value(rng, kind, pools)
    return {"tool": tool.name, "action": action, "values": values}


def digits(text: str) -> list[str]:
    return sorted(re.findall(r"\d+(?:[.,]\d+)*", text))


def job(args) -> list[dict]:
    seed, tools, pools, menu = args
    rng = random.Random(seed)
    if rng.random() < 0.18:
        kind = rng.choice(OTHER)
        made = lines(chat("You write what a person TYPES TO their assistant. One message per "
                          "line, never answer.", f"Write 8 very different messages that are "
                          f"{kind}, {rng.choice(STYLES[:6])}. None asks to save, change or look "
                          "up anything in their own lists."))
        request = {"tool": None, "action": None, "values": {}}
    else:
        tool = rng.choice(tools)
        request = sample(rng, tool, pools)
        words = ", ".join(f"'{v}'" for v in request["values"].values())
        include = f" Each message must contain these exact words: {words}." if words else ""
        wants = (f"The person wants to {MEAN[request['action']]} their {tool.name} list ({tool.description}).{include}")
        style = rng.choice(STYLES)
        if pools.get("bare"):
            wants = (f"The assistant keeps the person's {tool.name} ({tool.description}). The person "
                     f"{SAYS[request['action']]}.{include or ' They forget to say which one or what.'} They never mention a list.")
            style = rng.choice(BARE)
        made = lines(chat("You write what a person TYPES TO their assistant. One message per "
                          "line, no numbering, never answer.", f"{wants} Write 6 very different messages, {style}."))
    expected = digits(" ".join(request["values"].values()))
    made = [m for m in made if 4 <= len(m) <= 220
            and all(v.lower() in m.lower() for v in request["values"].values())
            and (request["tool"] is None or digits(m) == expected)]
    if not made:
        return []
    numbered = "\n".join(f"{i + 1}. {m}" for i, m in enumerate(made))
    answer = chat("Each numbered message was typed to a personal assistant. For each, name the "
                  "one list it asks to read or change, or none. Lists:\n" + menu +
                  "\nReply with one line per message: <number> <list name or none>.",
                  numbered, temperature=0.0, tokens=200)
    read = dict((int(n), name.lower()) for n, name in re.findall(r"(\d+)[.:)]?\s+([A-Za-z_]+)",
                                                                  answer))
    want = request["tool"] or "none"
    return [{**request, "job": f"dory-{seed}", "text": m} for i, m in enumerate(made)
            if read.get(i + 1) == want]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=3.5)
    ap.add_argument("--rows", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--server", default=SERVER)
    ap.add_argument("--registry", type=Path, default=Path(REGISTRY))
    ap.add_argument("--bare", action="store_true")
    a = ap.parse_args()
    globals()["SERVER"] = a.server
    a.out.mkdir(parents=True, exist_ok=True)
    registry = json.loads(a.registry.read_text())
    rows = registry["tools"] if isinstance(registry, dict) and "tools" in registry else registry
    if isinstance(rows, dict):
        rows = [dict(v, name=k) for k, v in rows.items()]
    tools = [t for t in from_registry(rows) if not a.bare or t.name in OWN and t.name not in HELD_TOOLS]
    cache = a.out / "pools.json"
    if cache.is_file():
        pools = json.loads(cache.read_text())
    else:
        pools = {"people": pool("40 ways people refer to someone: first names from many countries, "
                                "relatives, job roles like my landlord."),
                 "places": pool("40 places someone might mention in a diary or errand."),
                 "values": pool("40 short field values: statuses, priorities, codes, colours, "
                                "categories, carriers."),
                 "items": {t.name: pool(f"25 short entries someone might keep in a {t.name} list "
                                        f"({t.description}). Names only.", 3) for t in tools}}
        if a.bare:
            asked = pool("60 facts a person tells an assistant about themselves, their family, home, pets, car or "
                         "work, each as: topic = value. Like: shoe size = 43.", 8)
            pools["facts"] = [[x.strip() for x in f.split("=", 1)] for f in asked if f.count("=") == 1]
            pools["bare"] = True
        cache.write_text(json.dumps(pools))
    print("== pools ready", flush=True)
    menu = "\n".join(f"{t.name}: {t.description[:80]}" for t in tools)
    out = a.out / "gaps.jsonl"
    seen = set()
    if out.is_file():
        seen = {json.loads(x)["text"].lower() for x in out.read_text().splitlines()}
    deadline, seed, failures = time.time() + a.hours * 3600, a.seed + len(seen), 0
    began, reported = time.time(), 0
    with out.open("a") as fh, cf.ThreadPoolExecutor(a.workers) as workers:
        while time.time() < deadline and len(seen) < a.rows:
            batch = [(seed + i, tools, pools, menu) for i in range(40)]
            seed += 40
            for future in cf.as_completed([workers.submit(job, j) for j in batch]):
                try:
                    got = future.result()
                except OSError as exc:  # the server, not the data: stop if it keeps failing
                    failures += 1
                    print(f"== request failed: {exc}", flush=True)
                    if failures > 20:
                        raise
                    continue
                for row in got:
                    if row["text"].lower() not in seen:
                        seen.add(row["text"].lower())
                        fh.write(json.dumps(row) + "\n")
            fh.flush()
            if len(seen) - reported >= 1000:
                reported = len(seen)
                print(f"== gaps {len(seen)} rows, {time.time() - began:.0f}s", flush=True)
    print(f"== GAPS DONE {len(seen)}", flush=True)


if __name__ == "__main__":
    main()
