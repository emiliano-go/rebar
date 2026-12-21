#!/usr/bin/env python3
"""Build the byte streams this validation needs, from the repository's own
intent generator and prose.

Streams are the trainer's format, not raw text:

    [EOT] <text> \\n tool> <canonical> \\n

because the shipped arm was trained on exactly that framing (see
training/train_intent.py). Scoring raw text instead measures an out-of-
distribution input: the same arm reads 10.07 bits/byte on raw val text and
1.42 on the framed stream.

Splits, by turn:
  write  80%  memory tables are written from these only
  gate   10%  used to fit the memory's gate scalars
  test   10%  held out, never written and never used to fit anything

The 188 frozen paraphrase-battery items are a separate family-shift set: their
text is scored in the same [EOT] <text> \\n tool> framing with the target
unknown, so only the text bytes carry the loss.

Outputs (default /data/agent-work/tmp/memfirst-data):
  intent.jsonl   one row per turn: {"text","canon","split"}
  stream.npy     int16 id stream of the framed turns, split blocks in meta
  repo.npy       int16 id stream of repository prose (memory-only text)
  battery.jsonl  the 188 battery items
  meta.json      sizes, split boundaries, sources, seed
"""
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
for p in (WT, os.path.join(WT, "training"), os.path.join(WT, "model"),
          os.path.join(WT, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("REBAR_TOTEM", "0")

import intent_data as I  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "/data/agent-work/tmp/memfirst-data"
SEED = 777
N_TURNS = int(os.environ.get("MEMFIRST_TURNS", "4000"))
REPO_BYTES = int(os.environ.get("MEMFIRST_REPO_BYTES", "8000000"))
EOT = 256
PREFIX = b"\ntool> "


def gen_turns(rng, n):
    rows, seen = [], set()
    pools = (("a", I.SHOPPING_ITEMS), ("b", I.EXPENSE_ITEMS),
             ("p", I.PEOPLE), ("d", I.DAYS), ("t", I.TIMES),
             ("m", I.MEDS), ("bk", I.BOOKS))
    tries = 0
    while len(rows) < n and tries < n * 40:
        tries += 1
        canon, bases = rng.choice(I.CANONICALS)
        kw = {}
        for key, pool in pools:
            if "{%s}" % key in canon:
                kw[key] = rng.choice(pool)
        if "{n}" in canon:
            kw["n"] = rng.randrange(3, 250)
        if "{c}" in canon:
            kw["c"], kw["v"] = rng.choice(I.FACTS)
        try:
            base = rng.choice(bases).format(**kw)
            target = canon.format(**kw)
        except (KeyError, IndexError):
            continue
        text = base if rng.random() < 0.5 else I.messy(base, rng)
        text = text.strip()
        key = (text.lower(), target)
        if text and key not in seen:
            seen.add(key)
            rows.append((text, target))
    return rows


def framed(text, canon):
    return ([EOT] + list(text.encode()) + list(PREFIX)
            + list(canon.encode()) + [10])


def repo_prose(limit):
    parts, total = [], 0
    for root in ("docs", "model", "training", "tool_system", "core_py"):
        top = os.path.join(WT, root)
        for dirpath, dirnames, names in os.walk(top):
            dirnames[:] = [d for d in dirnames
                           if d not in ("__pycache__", "data", "target")]
            for name in sorted(names):
                if not name.endswith((".md", ".py", ".txt", ".json")):
                    continue
                try:
                    text = open(os.path.join(dirpath, name),
                                encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                parts.append(text)
                total += len(text)
                if total >= limit:
                    return "\n\n".join(parts)[:limit]
    return "\n\n".join(parts)[:limit]


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(SEED)
    turns = gen_turns(rng, N_TURNS)
    rng.shuffle(turns)
    n = len(turns)
    w, g = int(n * 0.8), int(n * 0.9)
    splits = [("write", turns[:w]), ("gate", turns[w:g]), ("test", turns[g:])]
    rows, bounds, stream = [], {}, []
    for name, part in splits:
        bounds[name] = [len(stream), len(stream)]
        for text, canon in part:
            ids = framed(text, canon)
            rows.append({"text": text, "canon": canon, "split": name})
            stream.extend(ids)
        bounds[name][1] = len(stream)
    with open(os.path.join(OUT, "intent.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    np.save(os.path.join(OUT, "stream.npy"), np.array(stream, dtype=np.int16))
    repo = np.array(list(repo_prose(REPO_BYTES).encode()), dtype=np.int16)
    np.save(os.path.join(OUT, "repo.npy"), repo)
    battery = json.load(open(os.path.join(WT, "tool_system",
                                         "paraphrase_battery.json")))
    with open(os.path.join(OUT, "battery.jsonl"), "w") as fh:
        for it in battery["items"]:
            fh.write(json.dumps({"id": it["id"], "kind": it["kind"],
                                 "text": it["text"], "gold": it["gold"]}) + "\n")
    meta = {"turns": n, "split_bounds": bounds, "stream_ids": len(stream),
            "repo_ids": int(len(repo)), "battery_items": len(battery["items"]),
            "seed": SEED, "eot": EOT, "prefix": PREFIX.decode(),
            "format": "[EOT] text '\\ntool> ' canon '\\n'"}
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
