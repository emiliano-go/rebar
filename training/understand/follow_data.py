"""Follow-up questions and what they leave unsaid, from QReCC (CC BY 3.0): real conversations in which
each question also stands rewritten so that it can be asked alone. The difference between the two is
the label. Kept: rewrites that change one place, by words that were said in the last turns.

    python -m training.understand.follow_data QRECC.json OUT.jsonl
"""
from __future__ import annotations

import difflib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

from organ.graph import refer

MOST = 12000


def row(r: dict) -> dict | None:
    question, whole, talk = r["Question"].strip(), r["Rewrite"].strip(), r["Context"]
    earlier = list(zip(talk[::2], talk[1::2]))
    if not earlier or not 5 <= len(question) <= 200:
        return None
    said = refer.before(earlier)
    a, b = ([(m.start(), m.end(), re.sub(r"['\u2019]s$", "", m.group().lower())) for m in re.finditer(r"[\w'\u2019-]+", t)] for t in (question, whole))
    changes = [c for c in difflib.SequenceMatcher(None, [w for *_, w in a], [w for *_, w in b], autojunk=False).get_opcodes() if c[0] != "equal"]
    out = {"question": question, "whole": whole, "earlier": [list(t) for t in earlier[-refer.TURNS:]], "points": [0, 0], "subject": [0, 0]}
    if not changes:
        return out
    if len(changes) != 1 or changes[0][0] == "delete":
        return None
    kind, a1, a2, b1, b2 = changes[0]
    words = [w for *_, w in b[b1:b2]]
    while words and words[0] in ("the", "a", "an", "of", "in", "for", "by", "to", "about", "on", "with", "from", "at"):
        words = words[1:]           # the little words around a name belong to the question, not to it
    if not words:
        return None
    found = re.search(r"(?<!\w)" + r"[\s,]+".join(map(re.escape, words)) + r"(?!\w)", said, re.IGNORECASE)
    if not found:
        return None
    out["subject"] = list(found.span())
    if kind == "replace":
        out["points"] = [a[a1][0], a[a2 - 1][1]]
    return out


def main() -> None:
    source, target = map(Path, sys.argv[1:])
    rows = [x for x in map(row, json.loads(source.read_text())) if x]
    kinds = {"says it all": [], "points back": [], "leaves it out": []}
    for x in rows:
        kinds["says it all" if x["subject"] == [0, 0] else "points back" if x["points"][1] else "leaves it out"].append(x)
    rng = random.Random(6)
    kept = [x for of in kinds.values() for x in rng.sample(of, min(len(of), MOST // 3))]
    rng.shuffle(kept)
    target.write_text("".join(json.dumps(x) + "\n" for x in kept))
    print("== found", {k: len(v) for k, v in kinds.items()}, "kept", len(kept), flush=True)
    print("== words that point back", Counter(x["question"][slice(*x["points"])].lower() for x in kept if x["points"][1]).most_common(14))


if __name__ == "__main__":
    main()
