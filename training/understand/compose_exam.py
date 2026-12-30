"""How well the input head reads sentences put together in ways it was never trained on.

    python -m training.understand.compose_exam MODEL FILE [--most 150]

Four groups: `seen` is the training kind of message (a check that it learnt at all); the others were
kept out: a new topic, a pair of roles never seen on one thing, four things at once. Nothing is fitted here.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from safetensors.numpy import load_file

from model.input_rust import FOLDER, RustInput
from organ.graph import compose, meaning
from training import rust_fit


def model_of(folder: Path) -> RustInput:
    if folder.suffix == ".safetensors":     # straight from the trainer: written out the way serving reads it
        folder = rust_fit.publish(load_file(folder), FOLDER, folder.with_suffix(".serve"))
    return RustInput(folder)


def scene_right(model, r: dict) -> bool:
    """The whole scene from the words alone, as serving reads it: every thing, its standing and its parts."""
    got = {t.name.lower(): (t.status, {k: v.lower() for k, v in t.parts.items()}) for t in compose.read(model, r["text"])}
    return got == {x["thing"].lower(): (x["status"], {k: v.lower() for k, v in x["parts"]}) for x in r["rows"]}


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("model", type=Path)
    args.add_argument("file", type=Path)
    args.add_argument("--most", type=int, default=150, help="messages of each group")
    a = args.parse_args()
    model = model_of(a.model)
    groups = defaultdict(list)
    for r in map(json.loads, a.file.read_text().splitlines()):
        groups[r["held"] or "seen"].append(r)
    for name, rows in sorted(groups.items()):
        tally, wrong = Counter(), []
        for r in random.Random(4).sample(rows, min(a.most, len(rows))):
            text, whole = r["text"], True
            for row in r["rows"]:
                ok = meaning.choose(model, "status", meaning.about(row["thing"], text))[0] == row["status"]
                tally["status", ok] += 1
                whole &= ok
                for role, part in row["parts"]:
                    ok = meaning.choose(model, "role", meaning.about(part, text))[0] == role
                    start, end, offsets, _ = model.spans([meaning.link(part)], [text])
                    x = int(start[0].argmax())
                    y = x + int(end[0][x:x + 12].argmax())
                    linked = text[int(offsets[0][x][0]):int(offsets[0][y][1])].strip().lower() == row["thing"].lower()
                    tally["role", ok] += 1
                    tally["link", linked] += 1
                    whole &= ok and linked
            tally["whole message", whole] += 1
            tally["read from words alone", scene_right(model, r)] += 1
            if not whole:
                wrong.append(text)
        print("== %-12s" % name, "  ".join("%s %d/%d" % (k, tally[k, True], tally[k, True] + tally[k, False])
                                            for k in ("link", "role", "status", "whole message", "read from words alone")), flush=True)
        print("\n".join("   wrong: " + w[:160] for w in wrong[:4]), flush=True)


if __name__ == "__main__":
    main()
