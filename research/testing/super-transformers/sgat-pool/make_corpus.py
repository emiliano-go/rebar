#!/usr/bin/env python3
"""Build a real byte corpus for the SGAT-Pool validation without the doorman.

The repository's intent generator (training/intent_data.py) needs a live
doorman to verify canonical targets, and the doorman in this worktree needs a
Rust fastpath library plus clean pending state. Neither is needed to obtain
real text: this script imports the generator's own CANONICALS, argument pools
and `messy` transform, formats canonical user turns, mixes in the frozen
paraphrase battery, and adds repository documentation as general text.

Split:
  val   - the 188 frozen paraphrase-battery items (the arm's eval family);
  train - canonical turns (clean + messy) and repository prose.

Writes <out>/train.txt, <out>/val.txt and <out>/meta.json.
"""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for p in (WT, os.path.join(WT, "training"), os.path.join(WT, "model"),
          os.path.join(WT, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("REBAR_TOTEM", "0")
import intent_data as I  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/agent-work/tmp/intent-corpus"


def canonical_turns(rng, n=600):
    rows, seen = [], set()
    for _ in range(n * 20):
        canon, bases = rng.choice(I.CANONICALS)
        kw = {}
        for key, pool in (("a", I.SHOPPING_ITEMS), ("b", I.EXPENSE_ITEMS),
                          ("p", I.PEOPLE), ("d", I.DAYS), ("t", I.TIMES),
                          ("m", I.MEDS), ("bk", I.BOOKS)):
            if "{%s}" % key in canon:
                kw[key] = rng.choice(pool)
        if "{n}" in canon:
            kw["n"] = rng.randrange(3, 250)
        if "{c}" in canon:
            kw["c"], kw["v"] = rng.choice(I.FACTS)
        base = rng.choice(bases).format(**kw)
        text = base if rng.random() < 0.5 else I.messy(base, rng)
        text = text.strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            rows.append(text + " >> " + canon.format(**kw))
        if len(rows) >= n:
            break
    return rows


def repo_prose(limit=240_000):
    parts, total = [], 0
    for root in ("docs", "model", "training", "tool_system"):
        for dirpath, dirnames, names in os.walk(os.path.join(WT, root)):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", "data")]
            for name in sorted(names):
                if not name.endswith((".md", ".py")):
                    continue
                path = os.path.join(dirpath, name)
                try:
                    text = open(path, encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                parts.append(text)
                total += len(text)
                if total >= limit:
                    return "\n\n".join(parts)[:limit]
    return "\n\n".join(parts)[:limit]


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(20261220)
    battery = json.load(open(os.path.join(WT, "tool_system", "paraphrase_battery.json")))
    val = [it["text"] + " >> " + str(it["gold"]) for it in battery["items"]]
    train = canonical_turns(rng) + [repo_prose()]
    with open(os.path.join(OUT, "val.txt"), "w") as fh:
        fh.write("\n".join(val) + "\n")
    with open(os.path.join(OUT, "train.txt"), "w") as fh:
        fh.write("\n".join(train) + "\n")
    meta = {"val_items": len(val), "train_chars": sum(len(t) for t in train),
            "val_source": "tool_system/paraphrase_battery.json",
            "train_source": "intent_data.CANONICALS + messy + repository docs",
            "seed": 20261220}
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
