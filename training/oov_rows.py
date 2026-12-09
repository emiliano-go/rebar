"""Rows whose value is one the corpus never taught.

Every slot in the intent corpus is filled from a closed list, and it has to be:
a target has to be executable, and an example has to be checkable. The side
effect is that the only values the model was ever asked to produce are the ones
it saw, so a value from outside those lists does not come back as itself.
`add miel to my shopping list` is decoded as `add milk to my shopping list`, and
`schedule a meeting with isla` as `with Ravi`. The organ's copy gate then refuses
the proposal, which is safe and useless: the person asked for honey and got a
refusal instead of honey.

Nothing here is out of vocabulary. The model is byte-level; every byte of `miel`
is in its alphabet. It was simply never taught to copy bytes it had not
memorised as a value, because no example required it.

These rows require it. Same canonicals, same paraphrase bases, same messiness
families - only the varying slot comes from a pool deliberately outside the
trained lists. Each row is admitted only when `verify_combo` shows the doorman
itself accepts the target with that exact stored field, so nothing is asked of
the model that the product would refuse. Multi-word and accented values are in
the pool on purpose: the arbiter drops the ones the engine cannot take, and what
survives is what a person could really have typed.

Two pools, and they do not overlap. `--pool eval` is the small set used to score
a checkpoint; `--pool train` is a larger disjoint set used to build the training
mix. Training on the eval values would turn a copying test into a memorisation
test, which is exactly the confusion this control exists to avoid.

Two shapes come out of one row. `--identity-frac` of them are the canonical said
to the model as its own text (copy the value, change nothing else); the rest are
a paraphrase that must be canonicalised while the value survives byte for byte.
`eval_intent` separates the two by itself, because it buckets on whether the text
already says the target.
"""
import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import intent_data as D  # noqa: E402

# The scoring pool: values a person really would type, none of which the training
# corpus contains.
EVAL = {
    "a": ["miel", "harina", "tofu", "paneer", "azafrán", "membrillo",
          "chickpeas", "quinoa", "tempeh", "olive oil"],
    "b": ["gym fees", "vet", "train ticket", "medicine", "the dentist"],
    "p": ["isla", "Kwame", "ingrid", "yusuf", "aoife", "tomás", "zoë", "priya",
          "Rafa", "esme", "léa", "søren", "amara", "Kenji"],
    "m": ["fluoxetine", "atorvastatin", "levothyroxine", "amlodipine"],
    "bk": ["piranesi", "kindred", "the overstory", "the dispossessed"],
}

# The training pool: disjoint from EVAL, so a gain here is copying rather than
# recall. Kept away from leading articles for titles, which the doorman reads as
# grammar rather than as part of a name.
TRAIN = {
    "a": ["bulgur", "kefir", "tahini", "miso", "ghee", "sriracha", "seitan",
          "rye", "sardines", "molasses", "orzo", "harissa"],
    "b": ["tolls", "car wash", "laundry", "shoes", "the plumber"],
    "p": ["rivka", "Olusegun", "frieda", "hiroshi", "nuala", "mirela",
          "Tobias", "sunita", "abbas", "greta", "kwabena", "lucia", "fergal",
          "mei", "anouk", "Dmitri", "zainab", "ottilie"],
    "m": ["gabapentin", "furosemide", "ramipril", "cetirizine"],
    "bk": ["beloved", "gilead", "tinkers", "solaris"],
}

# The corpus's own list for each slot, so a generated value can be checked
# against it rather than hoped over.
TRAINED = {"a": D.SHOPPING_ITEMS, "b": D.EXPENSE_ITEMS, "p": D.PEOPLE,
           "m": D.MEDS, "bk": D.BOOKS}

# Syllables, so an ablation can ask for hundreds of distinct values. A dozen
# real words let a model memorise a dozen values; memorising a value is not the
# skill this measures, and a value nobody wrote cannot be memorised.
ONSETS = ["b", "br", "d", "dr", "f", "fl", "g", "gr", "k", "kr", "l", "m", "n",
          "p", "pr", "r", "s", "sk", "t", "tr", "v", "z", "ch", "sh", "th"]
NUCLEI = ["a", "e", "i", "o", "u", "ai", "ea", "ie", "oa", "ou"]
CODAS = ["", "l", "m", "n", "r", "s", "t", "x", "ck", "nd", "rk"]


def word(rng):
    """One pronounceable word of two or three syllables."""
    out = []
    for _ in range(rng.randrange(2, 4)):
        out.append(rng.choice(ONSETS) + rng.choice(NUCLEI) + rng.choice(CODAS))
    return "".join(out)


def expand(pool, slot, count, rng):
    """`count` values that no trained list and neither pool contains.

    A generated value is there to be copied, so it must not be a word the model
    could recognise, nor a day or a time that the meeting template would read as
    its own field. Names get their capital half the time, because the product is
    asked both ways and case is part of what has to survive.
    """
    avoid = {v.lower() for v in TRAINED[slot]} \
        | {v.lower() for v in pool[slot]} \
        | {v.lower() for v in EVAL[slot]} | {v.lower() for v in TRAIN[slot]}
    for values in (D.SHOPPING_ITEMS, D.EXPENSE_ITEMS, D.PEOPLE, D.MEDS,
                   D.BOOKS, D.DAYS, D.TIMES):
        avoid |= {v.lower() for v in values}
    made, seen = [], set()
    while len(made) < count:
        value = word(rng)
        if slot == "p" and rng.random() < 0.5:
            value = value.capitalize()
        if value.lower() in avoid or value.lower() in seen:
            continue
        seen.add(value.lower())
        made.append(value)
    return made


# Facts vary as a pair, so they get their own pool shape.
FACTS = {
    "eval": [("boiler", "vaillant eco"), ("bike lock", "4471"),
             ("router", "fritz box"), ("landlord", "Mrs Okafor")],
    "train": [("heating", "ideal logic"), ("car", "vw polo"),
              ("wifi password", "kestrel 42"), ("vet", "Dr Owen"),
              ("alarm code", "7781"), ("plumber", "Ravi Patel")],
}


def fill(canon, rng, oov_slot, pool, where):
    """Arguments for one canonical, with `oov_slot` drawn from outside."""
    kw = {}
    if "{a}" in canon:
        kw["a"] = rng.choice(pool["a"] if oov_slot == "a"
                             else D.SHOPPING_ITEMS)
    if "{n}" in canon:
        kw["n"] = rng.randrange(3, 250)
    if "{b}" in canon:
        kw["b"] = rng.choice(pool["b"] if oov_slot == "b"
                             else D.EXPENSE_ITEMS)
    if "{p}" in canon:
        kw["p"] = rng.choice(pool["p"] if oov_slot == "p" else D.PEOPLE)
    if "{d}" in canon:
        kw["d"] = rng.choice(D.DAYS)
    if "{t}" in canon:
        kw["t"] = rng.choice(D.TIMES)
    if "{m}" in canon:
        kw["m"] = rng.choice(pool["m"] if oov_slot == "m" else D.MEDS)
    if "{bk}" in canon:
        kw["bk"] = rng.choice(pool["bk"] if oov_slot == "bk" else D.BOOKS)
    if "{c}" in canon and "{v}" in canon:
        kw["c"], kw["v"] = rng.choice(FACTS[where])
    return kw


def oov_slot_of(canon):
    """The one slot this canonical gets to vary, or None when it has none."""
    for slot in ("a", "b", "p", "m", "bk"):
        if "{%s}" % slot in canon:
            return slot
    return None


def _draw(cands, want, rng, pool, where, identity_frac, verdicts, seen, dropped):
    """`want` admitted rows drawn from `cands`, or as many as the arbiter allows."""
    rows, attempts = [], 0
    while len(rows) < want and attempts < max(4000, want * 40):
        attempts += 1
        canon, bases, slot = rng.choice(cands)
        kw = fill(canon, rng, slot, pool, where)
        target = canon.format(**kw)
        if target.lower() in seen:
            continue
        verdict = verdicts.get((canon, slot, kw[slot]))
        if verdict is None:
            try:
                verdict = bool(D.verify_combo(canon, kw))
            except Exception:
                verdict = False
            verdicts[(canon, slot, kw[slot])] = verdict
        if not verdict:
            dropped[target] = dropped.get(target, 0) + 1
            continue
        seen.add(target.lower())
        if rng.random() < identity_frac:
            text = target
        else:
            text = D.messy(rng.choice(bases).format(**kw), rng)
        rows.append({"text": text, "target": target, "kind": "oov"})
    return rows


def build(n, seed, identity_frac, where, values=0, balance=False):
    pool = TRAIN if where == "train" else EVAL
    rng = random.Random(seed)
    if values:
        # An ablation asks for hundreds of distinct values per slot, so a model
        # cannot pass by memorising the handful of real words above.
        pool = {slot: list(vals) + expand(pool, slot, values, rng)
                for slot, vals in pool.items()}
    candidates = [(canon, bases, oov_slot_of(canon))
                  for canon, bases in D.CANONICALS]
    candidates = [c for c in candidates if c[2] is not None]
    rows, seen, dropped = [], set(), {}
    # The engine is the arbiter, and it is asked once per (canonical, value):
    # whether the doorman takes `miel` as a shopping item does not depend on
    # which day the meeting in some other row falls on. Asking per row instead
    # would spend twenty minutes re-proving the same fifty facts.
    verdicts = {}
    if not balance:
        rows = _draw(candidates, n, rng, pool, where, identity_frac, verdicts,
                     seen, dropped)
        return rows, dropped
    # Drawing uniformly over canonicals lets the meeting shapes take half the
    # corpus, because several of them exist and their targets are almost all
    # admitted, while an edit of an item that is not on the list is refused.
    # That would make "can it copy" a question about names only. So each slot
    # gets a quota rather than a turn: the arbiter is asked until that slot's
    # share is filled, and a slot that cannot fill it stays thin rather than
    # being topped up with somebody else's rows.
    by_slot = {}
    for cand in candidates:
        by_slot.setdefault(cand[2], []).append(cand)
    per = max(1, n // len(by_slot))
    for slot in sorted(by_slot):
        rows += _draw(by_slot[slot], per, rng, pool, where, identity_frac,
                      verdicts, seen, dropped)
    rng.shuffle(rows)
    return rows, dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=160)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--identity-frac", type=float, default=0.35)
    ap.add_argument("--pool", choices=("eval", "train"), default="eval")
    ap.add_argument("--values", type=int, default=0,
                    help="extra generated values per slot, for an ablation")
    ap.add_argument("--balance", action="store_true",
                    help="give every varying slot equal weight in the mix")
    ap.add_argument("--out", default="/data/ornith-byte/intent/val_oov.jsonl")
    a = ap.parse_args()
    rows, dropped = build(a.n, a.seed, a.identity_frac, a.pool, a.values,
                          a.balance)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    identity = sum(1 for r in rows if r["text"] == r["target"])
    print("oov(%s): %d rows (%d identity, %d paraphrase) -> %s"
          % (a.pool, len(rows), identity, len(rows) - identity, a.out))
    for bad, count in sorted(dropped.items(), key=lambda kv: -kv[1])[:6]:
        print("  refused by the doorman (%dx): %s" % (count, bad))
    if rows:
        print("  sample: %r -> %r" % (rows[0]["text"], rows[0]["target"]))


if __name__ == "__main__":
    main()
