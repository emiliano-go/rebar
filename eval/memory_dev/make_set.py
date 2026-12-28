"""A memory question set of our own (never a public benchmark): facts planted by code among
chat filler, in the voice of one user; Dory (local, DORY_URL) writes the wording.

Gold values are computed here. A wording is kept only if the planted value survives it.
Usage: make_set.py OUT_DIR SPLIT   (SPLIT is "dev" or "test": disjoint seeds)
"""
import json
import os
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

DORY = os.environ.get("DORY_URL", "http://127.0.0.1:8810/v1/chat/completions")
SEED = {"dev": 11, "test": 23}
NAMES = "Ana Tom Priya Lucia Ken Marta Omar Ines Rafa Yuki Nadia Pavel Sofia Deniz Hugo Mei".split()
PLACES = "Lisbon Ghent Porto Leeds Turin Bergen Malmo Cusco Tartu Galway Brno Cadiz".split()

# (kind, the fact, the question, the values it can take)
ACTIVITIES = ["go for a run", "call my parents", "water the plants", "start my shift", "walk the dog",
              "practice the cello", "review the budget", "go swimming", "pick up the bakery order",
              "join the team stand-up", "switch off my laptop", "feed the cats"]
THINGS = ["spare keys", "passport", "tax folder", "camping stove", "old hard drive", "warranty papers",
          "sewing kit", "film negatives", "bike lock", "first aid box"]
SPOTS = ["in the hall cupboard", "under the stairs", "in the blue drawer", "behind the bookshelf",
         "in the car boot", "on the top shelf of the wardrobe", "in the desk at work", "in the shed"]
ITEMS = ["seats", "licences", "crates of paint", "chairs", "raffle tickets", "seedlings", "hard hats", "tablets"]
VALUES = ["patience", "curiosity", "honesty", "focus", "humor", "courage", "empathy", "rigor", "humility"]
FIELDS = ["running a shop", "teaching", "research", "parenting", "gardening", "leading a team"]
TOPICS = ["the weather lately", "a film they half liked", "cooking experiments", "a slow commute",
          "a book they are reading", "a neighbour's noise", "weekend plans in general", "work feeling busy",
          "a podcast", "trying to sleep better", "a family visit", "a broken appliance"]


def dory(system, user, temperature=0.8):
    body = {"model": "dory2", "temperature": temperature, "max_tokens": 160,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request(DORY, json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=600))
    return out["choices"][0]["message"].get("content", "").strip().strip('"').strip()


def worded(system, user, must, question=False, tries=4):
    for _ in range(tries):
        text = dory(system, user)
        low = text.lower()
        if "\n" not in text and all(m.lower() in low for m in must) and (not question or "?" in text):
            return text
    return None


SAY = ("You are a person chatting with an assistant. Write one casual first-person sentence that "
       "states the given fact, keeping every time, number and name exactly as written. Output only it.")
ASK = ("A person asks their assistant about something they said weeks ago. Write that one question "
       "in first person, with different wording from the fact. Do not state the answer. Output only it.")


def plan(rng):
    facts = []

    def add(kind, fact, ask, gold, must, shape=""):
        facts.append({"kind": kind, "fact": fact, "ask": ask, "gold": gold, "must": must, "shape": shape})

    for act in rng.sample(ACTIVITIES, 8):
        hour, half = rng.choice([(h, "am") for h in (5, 6, 7, 8, 9)] + [(h, "pm") for h in (1, 3, 4, 6, 8)])
        minute = rng.choice(["", ":15", ":30", ":45"])
        said = f"{hour}{minute} {half.upper()}" if rng.random() < .5 else (
            f"{hour}{minute} in the {'morning' if half == 'am' else 'afternoon' if hour < 6 else 'evening'}")
        add("time", f"I usually {act} at {said}.", f"when I {act}", f"{hour:02d}{minute or ':00'} {half.upper()}",
            [said], " Return the time in the format HH:MM AM/PM (e.g. 01:30 AM).")
    for thing in rng.sample(THINGS, 6):
        spot = rng.choice(SPOTS)
        add("place", f"I keep the {thing} {spot}.", f"where I keep the {thing}", spot.split(" ", 1)[1], [spot])
    for item in rng.sample(ITEMS, 5):
        n, who = rng.randrange(12, 400), rng.choice(NAMES)
        add("number", f"I ordered {n} {item} for {who}'s event.", f"how many {item} I ordered", str(n), [str(n), who])
    for who in rng.sample(NAMES, 5):
        place = rng.choice(PLACES)
        add("name", f"My cousin {who} just moved to {place}.", f"which city my cousin {who} moved to", place, [who, place])
        role = rng.choice(["dentist", "landlord", "mentor", "vet", "accountant", "physio"])
        other = rng.choice([n for n in NAMES if n != who])
        add("name", f"My new {role} is called {other}.", f"what my {role} is called", other, [role, other])
    for field in rng.sample(FIELDS, 3):
        three = rng.sample(VALUES, 3)
        add("list", f"For {field} it comes down to three things: {three[0]}, {three[1]}, and {three[2]}.",
            f"which three things matter to me for {field}",
            ", ".join(w.capitalize() for w in sorted(three)), three,
            " List them in alphabetical order as 'a, b, c'.")
    return facts


def build(split, out_dir):
    rng = random.Random(SEED[split])
    scenarios = []
    with ThreadPoolExecutor(4) as pool:
        for s in range(3):
            facts = plan(rng)
            said = list(pool.map(lambda f: worded(SAY, f"Fact: {f['fact']}", f["must"]), facts))
            asked = list(pool.map(lambda f: worded(ASK, f"Ask {f['ask']}.", [], True), facts))
            filler = list(pool.map(lambda i: dory(
                "Write three casual first-person chat sentences about the topic, with no times, "
                "numbers or names. Output only the sentences.", f"Topic: {TOPICS[i % len(TOPICS)]} ({i})", 1.1),
                range(130)))
            messages = [re.sub(r"\s+", " ", t) for t in filler if t]
            items = []
            for fact, sentence, question in zip(facts, said, asked):
                if not sentence or not question:
                    continue
                messages.insert(rng.randrange(len(messages) + 1), sentence)
                items.append({"kind": fact["kind"], "q": question + fact["shape"], "gold": fact["gold"],
                              "said": sentence})
            scenarios.append({"messages": messages, "items": items})
    with open(os.path.join(out_dir, f"{split}.json"), "w") as fh:
        json.dump(scenarios, fh, indent=1, ensure_ascii=False)
    print(split, [len(x["items"]) for x in scenarios], "items")


if __name__ == "__main__":
    build(sys.argv[2], sys.argv[1])
