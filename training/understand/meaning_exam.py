"""Does the head know what is meant? Scored on topics it never trained on.

    python -m training.understand.meaning_exam MODEL FILE [--before OLD_MODEL]

For each set of meanings: right answers, and right answers of each meaning averaged, so that a head
which always says one thing gets no credit. `--before` puts the installed head beside it.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from organ.graph import meaning
from training.understand.compose_exam import model_of


def score(model, rows: list[dict]) -> tuple[str, list[str]]:
    hit, all_, wrong = Counter(), Counter(), []
    for r in rows:
        said = meaning.choose(model, r["set"], meaning.words(r["text"], r["before"]))[0]
        all_[r["label"]] += 1
        hit[r["label"]] += said == r["label"]
        if said != r["label"]:
            wrong.append("%s: meant %s, read %s" % (r["text"][:100], r["label"], said))
    each = sum(hit[k] / n for k, n in all_.items()) / len(all_)
    return "%d/%d, each meaning %.3f, worst %s" % (sum(hit.values()), len(rows), each, min(all_, key=lambda k: hit[k] / all_[k])), wrong


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("model", type=Path)
    args.add_argument("file", type=Path)
    args.add_argument("--before", type=Path)
    a = args.parse_args()
    sets = defaultdict(list)
    for r in map(json.loads, a.file.read_text().splitlines()):
        if r["held"]:
            sets[r["set"]].append(r)
    model, before = model_of(a.model), model_of(a.before) if a.before else None
    for name, rows in sorted(sets.items()):
        said, wrong = score(model, rows)
        print("== %-10s head %s%s" % (name, said, "  before %s" % score(before, rows)[0] if before else ""), flush=True)
        print("\n".join("   wrong: " + w for w in wrong[:4]), flush=True)


if __name__ == "__main__":
    main()
