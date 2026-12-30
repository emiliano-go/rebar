"""Does the input head find what a follow-up leaves unsaid? Beside the code it is to replace.

    python -m training.understand.follow_exam MODEL FILE [--most 600]

FILE holds conversations never trained on. Right means: a question that says it all is left as it
is; any other gets a subject that shares its main word with the true one. Nothing is fitted here.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from organ.graph import context, refer
from training.understand.compose_exam import model_of


def words(text: str) -> set[str]:
    return {w.removesuffix("'s") for w in re.findall(r"[\w'-]+", text.lower())} - {"the", "a", "an", "of", "and"}


def right(question: str, got: str, subject: str) -> bool:
    if not subject:
        return got == question
    return bool((words(got) - words(question)) & words(subject))


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("model", type=Path)
    args.add_argument("file", type=Path)
    args.add_argument("--most", type=int, default=600)
    a = args.parse_args()
    model, score, total = model_of(a.model), Counter(), Counter()
    rows = [json.loads(x) for x in a.file.read_text().splitlines()]
    for r in random.Random(4).sample(rows, min(a.most, len(rows))):
        earlier, question = [tuple(t) for t in r["earlier"]], r["question"]
        subject = refer.before(earlier)[slice(*r["subject"])]
        kind = "says it all" if not subject else "points back" if r["points"][1] else "leaves it out"
        total[kind] += 1
        asked = question if question.endswith("?") else question + "?"      # the code reads nothing else
        score["head", kind] += right(question, refer.complete(model, question, earlier), subject)
        score["code", kind] += right(asked, (context.meanings(asked, earlier) or [asked])[0], subject)
    for kind, n in total.items():
        print("== %-14s n=%-4d head %.3f  code %.3f" % (kind, n, score["head", kind] / n, score["code", kind] / n), flush=True)


if __name__ == "__main__":
    main()
