"""Reasoning questions with gold answers computed in code. Wording is templated (no Dory server
was up); each item is a list of user turns, the gold answer, and a kind.

    python eval/reason_e2e/gen.py --seed 1 --n 150 --out <jsonl>
"""
import argparse
import datetime as dt
import json
import random

FIRST = ["Ana", "Ben", "Chloe", "Dev", "Ella", "Farid", "Gia", "Hugo", "Iris", "Jonas", "Kira", "Leo",
         "Maya", "Nico", "Olga", "Pedro", "Rhea", "Sami", "Tara", "Uri", "Vera", "Wen", "Yusuf", "Zoe"]
LAST = ["Abbott", "Brandt", "Castell", "Duarte", "Eriksen", "Fischer", "Galvan", "Hollis", "Ivanov",
        "Jansen", "Kapoor", "Lindqvist", "Moreau", "Novak", "Okonkwo", "Petrov", "Quinn", "Rossi"]
NAMES = []  # replaced per item by fresh unique full names so facts told earlier cannot leak
ITEMS = ["apples", "marbles", "stickers", "books", "pens", "cards", "coins", "eggs"]


_USED = set()


def fresh(r, k=1):
    out = []
    while len(out) < k:
        nm = f"{r.choice(FIRST)} {r.choice(LAST)}"
        if nm not in _USED:
            _USED.add(nm)
            out.append(nm)
    return out if k > 1 else out[0]


def arithmetic(r):
    a, b = r.randint(12, 999), r.randint(12, 99)
    op = r.choice(["times", "plus", "minus", "divided"])
    if op == "times":
        return [f"What is {a} times {b}?"], a * b, "arith1"
    if op == "plus":
        return [f"What's {a} plus {b * 7}?"], a + b * 7, "arith1"
    if op == "minus":
        return [f"What is {b * 9} minus {a % 500}?"], b * 9 - a % 500, "arith1"
    q = b * r.randint(2, 20)
    return [f"What is {q} divided by {b}?"], q // b, "arith1"


def percent(r):
    p, n = r.choice([5, 10, 15, 20, 25, 40, 75]), r.choice([80, 120, 240, 360, 600])
    return [f"What is {p} percent of {n}?"], p * n / 100, "arith1"


def word_multi(r):
    n, per, gone = r.randint(3, 12), r.randint(4, 15), r.randint(1, 20)
    item, nm = r.choice(ITEMS), fresh(r)
    total = n * per
    text = (f"{nm} packs {n} boxes with {per} {item} in each box. Then {nm} gives away {gone} "
            f"of them. How many {item} does {nm} have left?")
    return [text], total - gone, "multi"


def word_chain(r):
    nm1, nm2 = fresh(r, 2)
    a, b, c = r.randint(5, 50), r.randint(1, 20), r.randint(2, 9)
    item = r.choice(ITEMS)
    text = (f"{nm1} has {a} {item}. {nm1} gives {b} to {nm2}, then {nm2} doubles what they got "
            f"and gives {c} back to {nm1}. How many {item} does {nm1} have now?")
    # nm1 keeps a-b, nm2 holds 2b and sends c back: nm1 ends with a-b+c
    return [text], a - b + c, "multi"


def dates(r):
    base = dt.date(2026, 1, 1) + dt.timedelta(days=r.randint(0, 700))
    kind = r.choice(["weekday", "diff", "add"])
    if kind == "weekday":
        return [f"What day of the week is {base.isoformat()}?"], base.strftime("%A").lower(), "date"
    other = base + dt.timedelta(days=r.randint(3, 400))
    if kind == "diff":
        return [f"How many days are there from {base.isoformat()} to {other.isoformat()}?"], \
            (other - base).days, "date"
    k = r.randint(10, 120)
    return [f"What date is {k} days after {base.isoformat()}? Answer in YYYY-MM-DD."], \
        (base + dt.timedelta(days=k)).isoformat(), "date"


def compare(r):
    nm1, nm2 = fresh(r, 2)
    a, b = r.randint(18, 80), r.randint(18, 80)
    if a == b:
        b += 1
    win, lose = (nm1, nm2) if a > b else (nm2, nm1)
    # gold is "winner|loser": a reply must name the winner and not the loser
    return [f"{nm1} is {a} years old and {nm2} is {b} years old. Who is older?"], \
        f"{win.lower()}|{lose.lower()}", "compare"


def told(r):
    nm = fresh(r)
    kind = r.choice(["age", "room", "count"])
    if kind == "age":
        age = r.randint(20, 90)
        return [f"My neighbour {nm} is {age} years old.",
                f"How old is my neighbour {nm}?"], age, "told"
    if kind == "room":
        room = f"{r.randint(1, 40)}{r.choice('ABCD')}"
        return [f"The team meeting is in room {room} on the third floor.",
                "Which room is the team meeting in?"], room.lower(), "told"
    a, b = r.randint(3, 20), r.randint(2, 15)
    return [f"{nm} has {a} {ITEMS[0]} in the car.",
            f"Then {nm} brings {b} more from the shop.",
            f"How many {ITEMS[0]} does {nm} have in total now?"], a + b, "told"


def told_multi(r):
    nm = fresh(r)
    price, n = r.randint(3, 40), r.randint(2, 9)
    return [f"{nm} bought {n} tickets at {price} dollars each.",
            f"How much did {nm} spend on the tickets?"], price * n, "told"


GEN = [arithmetic, percent, word_multi, word_chain, dates, compare, told, told_multi, arithmetic, word_multi, word_chain, dates]


def build(seed, n):
    r = random.Random(seed)
    out, seen = [], set()
    while len(out) < n:
        f = r.choice(GEN)
        turns, gold, kind = f(r)
        key = json.dumps(turns)
        if key in seen:
            continue
        seen.add(key)
        out.append({"id": f"{seed}-{len(out):03d}", "kind": kind, "turns": turns, "gold": gold})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w") as f:
        for row in build(a.seed, a.n):
            f.write(json.dumps(row) + "\n")
