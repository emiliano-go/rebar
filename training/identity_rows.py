"""The control the validation corpus is missing: rows that already say the target.

`intent_data` builds pairs that reward rewriting - a paraphrase goes in, a
canonical command comes out - and that is the skill this product sells. It is also
why the corpus cannot tell canonicalising from echoing: 197 of the first 200
validation rows have to be rewritten, so a model that copies whatever it is
handed scores with the same authority as one that reads what it is for.

These rows ask the other question. Each one hands the model a canonical command as
its own text, so the right answer is the same bytes back. A checkpoint that holds
up here *and* on the paraphrase rows is canonicalising. One that scores high on
one column and near zero on the other is doing something narrower than the
product needs, and a change to the attention window is exactly the kind of work
that can trade one for the other without moving the average much.

The sentences are drawn from `intent_data`'s own canonicals and argument lists
rather than from a fresh corpus build, because the corpus is the reference the
ladder is measured against: regenerating it would move every number at once,
including the two rungs already recorded.
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import intent_data  # noqa: E402


def sentence(canon, rng):
    """Fill a canonical's slots the way the corpus fills them."""
    words = {}
    if "{a}" in canon:
        words["a"] = rng.choice(intent_data.SHOPPING_ITEMS)
    if "{n}" in canon:
        words["n"] = rng.randrange(3, 250)
    if "{b}" in canon:
        words["b"] = rng.choice(intent_data.EXPENSE_ITEMS)
    if "{p}" in canon:
        words["p"] = rng.choice(intent_data.PEOPLE)
    if "{d}" in canon:
        words["d"] = rng.choice(intent_data.DAYS)
    if "{t}" in canon:
        words["t"] = rng.choice(intent_data.TIMES)
    if "{m}" in canon:
        words["m"] = rng.choice(intent_data.MEDS)
    if "{bk}" in canon:
        words["bk"] = rng.choice(intent_data.BOOKS)
    if "{c}" in canon:
        # a fact is a pair, and half of one is not a sentence
        words["c"], words["v"] = rng.choice(intent_data.FACTS)
    return canon.format(**words)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=160, help="how many rows to write")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--out",
                    default="/data/ornith-byte/intent/val_identity.jsonl")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    canonicals = [canon for canon, _ in intent_data.CANONICALS]
    seen, rows, tries = set(), [], 0
    while len(rows) < a.n and tries < a.n * 200:
        tries += 1
        text = sentence(rng.choice(canonicals), rng)
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text, "target": text, "kind": "identity"})

    with open(a.out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print("identity: %d rows -> %s" % (len(rows), a.out))
    for row in rows[:3]:
        print("  %r" % row["text"])


if __name__ == "__main__":
    main()
