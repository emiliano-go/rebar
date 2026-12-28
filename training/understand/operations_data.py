"""Training messages for the operations: code picks the operation and the slot words, a local
model rewords the sentence, and a rewording is kept only if every slot survives word for word
and no number appears from nowhere.

    python training/understand/operations_data.py 2400   # needs the local server on 8810
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

from organ.graph.operations import OPS

OUT = Path("/data/agent-work/understand/operations.jsonl")
SERVER = "http://127.0.0.1:8810/v1/chat/completions"

PEOPLE = ["Ana", "Marta", "Joao", "Priya", "Sam", "my mum", "my dad", "my boss", "Lucia", "Ken",
          "me", "my cousin", "Tariq", "Olga", "my son", "Nina"]
EVENTS = ["we moved to Leeds", "the wedding", "I joined the company", "the lease ends",
          "my visa expires", "Sam was born", "the launch", "I bought the car", "graduation",
          "the trip to Japan", "my surgery", "the contract renewal", "Ana's birthday",
          "we got the dog", "the exam", "I quit smoking", "the deadline", "my last checkup"]
THINGS = ["invoice", "expense", "quote"]


def money(rng):
    n = rng.choice([rng.randint(2, 99), rng.randint(100, 999), rng.randint(2, 90) * 100])
    return rng.choice(["{}", "{}", "${}", "{} euros", "€{}", "{:,}"]).format(n)


def rate(rng):
    n = rng.choice([2, 5, 6, 8, 10, 12, 15, 18, 20, 21, 23, 25, 30, 40, 50, 60])
    return rng.choice(["{}%", "{}%", "{} percent", "{} %"]).format(n)


def record(rng):
    month = rng.choice("January March May June September October November December".split())
    who = rng.choice(["Acme", "Globex", "Northwind", "Initech", "the gym", "Ana"])
    return rng.choice([
        f"my average {rng.choice(THINGS)}", f"my total expenses in {month}",
        f"what I spent in {month}", f"what {who} owes", "my outstanding invoices",
        "my overdue invoices", "my biggest expense", f"the total I spent last month",
        f"my {month} expenses", f"my unpaid invoices over {rng.randint(1, 9) * 100}",
        "my rent", "my salary", "my phone bill", "the deposit"])


def amount(rng, depth=0):
    roll = rng.random()
    if roll < 0.22:
        return record(rng)
    if depth == 0 and roll < 0.30:
        return rng.choice([f"{record(rng)} after a {rate(rng)} discount",
                           f"{money(rng)} plus {rate(rng)} tax",
                           f"{money(rng)} minus {money(rng)}"])
    return money(rng)


def count(rng, slot):
    if slot == "months":
        return rng.choice([f"{rng.choice([6, 12, 18, 24, 36, 48, 60])} months",
                           f"{rng.choice([2, 3, 4, 5, 10, 15, 25, 30])} years"])
    return f"{rng.choice([2, 3, 4, 5, 7, 10, 20])} years"


# one plain phrasing per operation: the local model supplies the variety
SEEDS = {
    "percent_of": "what is {rate} of {base}?",
    "add_tax": "add {rate} tax to {net}",
    "remove_tax": "{gross} already includes {rate} tax, what is it without tax?",
    "discount": "what do I pay for {price} with {rate} off?",
    "before_discount": "I paid {final} after {rate} off, what was the original price?",
    "margin": "it costs me {cost} and I sell it for {price}, what is my margin?",
    "price_for_margin": "my cost is {cost}, what price gives me a {margin} margin?",
    "price_for_markup": "what should I charge to mark up {cost} by {markup}?",
    "change": "it went from {old} to {new}, what is the percentage change?",
    "break_even": "fixed costs are {fixed}, I sell at {price} and each unit costs {unit_cost}, "
                  "how many units to break even?",
    "loan": "monthly payment on a loan of {principal} at {rate} over {months}?",
    "compound": "{principal} saved at {rate} compound interest for {years}, what is it worth?",
    "add": "what is {a} and {b} together?",
    "subtract": "take {b} away from {a}, what is left?",
    "multiply": "what do {a} items at {b} each cost?",
    "divide": "split {a} between {b} people",
    "older": "who is older, {a} or {b}?",
    "younger": "who is younger, {a} or {b}?",
    "age_gap": "what is the age difference between {a} and {b}?",
    "age_at": "how old was {who} when {event}?",
    "between": "how long was it between {a} and {b}?",
    "since": "how long has it been since {event}?",
    "until": "how long until {event}?",
    "first": "which came first, {a} or {b}?",
}
STYLES = ["casual, lowercase", "short and blunt", "as a little story about their day",
          "as a non-native English speaker", "with slang", "polite and wordy",
          "without using the words of the original where possible"]


def fill(rng, name):
    op = OPS[name]
    slots = {}
    for slot, kind in op.slots.items():
        for _ in range(20):
            if kind == "rate":
                value = rate(rng)
            elif kind == "who":
                value = rng.choice(PEOPLE)
            elif kind == "event":
                value = rng.choice(EVENTS)
            elif kind == "count":
                value = count(rng, slot)
            elif name in ("multiply", "divide") and slot == ("a" if name == "multiply" else "b"):
                value = str(rng.randint(2, 12))
            else:
                value = amount(rng)
            if value not in slots.values():
                break
        slots[slot] = value
    return slots


def digits(text):
    return sorted(re.findall(r"\d+(?:[.,]\d+)*", text))


def keep(line, slots, seed):
    low = line.lower()
    return 8 <= len(line) <= 220 and all(v.lower() in low for v in slots.values()) \
        and digits(line) == digits(seed)


def chat(prompt):
    body = json.dumps({"messages": [
        {"role": "system", "content": "You reword a question a person types to their assistant. "
         "One rewording per line, no numbering, never answer it."},
        {"role": "user", "content": prompt}], "temperature": 1.1, "max_tokens": 400,
        "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(SERVER, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as out:
        text = json.load(out)["choices"][0]["message"]["content"]
    return [re.sub(r"^[\s\-*\d.)]+(?=\D)", "", x).strip().strip('"') for x in text.splitlines()]


def one(job):
    name, slots, style = job
    seed = SEEDS[name].format(**slots)
    words = ", ".join(f"'{v}'" for v in slots.values())
    lines = chat(f"Question: {seed}\nWrite 6 rewordings that ask for exactly the same thing, "
                 f"{style}. Change the sentence structure completely each time and use different verbs. "
                 f"Each must contain these exact words: {words}.")
    rows = [{"op": name, "slots": slots, "text": seed}]
    rows += [{"op": name, "slots": slots, "text": x} for x in lines if keep(x, slots, seed)]
    return rows


def main(total: int) -> None:
    rng = random.Random(5)
    names = list(OPS)
    jobs = [(names[i % len(names)], fill(rng, names[i % len(names)]), rng.choice(STYLES))
            for i in range(total)]
    seen, kept = set(), 0
    with OUT.open("w") as fh, cf.ThreadPoolExecutor(4) as pool:
        for n, rows in enumerate(pool.map(one, jobs), 1):
            for row in rows:
                if row["text"].lower() not in seen:
                    seen.add(row["text"].lower())
                    fh.write(json.dumps(row) + "\n")
                    kept += 1
            if n % 200 == 0:
                print(f"== worded {n}/{total} kept {kept}", flush=True)
    print(f"== PHRASED {kept}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
