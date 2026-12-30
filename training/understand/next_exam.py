"""Does the head know what a message does with the earlier loops, and which it goes on from? On
topics it never trained on.   python -m training.understand.next_exam MODEL FILE"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from organ.graph import meaning
from training.understand.compose_exam import model_of


def main() -> None:
    model = model_of(Path(sys.argv[1]))
    rows = [r for r in map(json.loads, Path(sys.argv[2]).read_text().splitlines()) if r["held"]]
    hit, all_, mixed, step = Counter(), Counter(), Counter(), [0, 0]
    for r in rows:
        said = meaning.after(r["text"], r["steps"])
        got = meaning.choose(model, "next", said)[0]
        all_[r["label"]] += 1
        hit[r["label"]] += got == r["label"]
        if got != r["label"]:
            mixed[r["label"] + " read as " + got] += 1
        if r["step"] is not None and len(r["steps"]) > 1:
            scores = model.scores([said] * len(r["steps"]), [meaning.from_step(s) for s in r["steps"]])
            step[0] += int(scores.argmax()) == r["step"]
            step[1] += 1
    print("== next %d/%d" % (sum(hit.values()), len(rows)), {k: "%d/%d" % (hit[k], n) for k, n in all_.items()}, flush=True)
    print("== which step %d/%d" % tuple(step), "most mixed up", mixed.most_common(5), flush=True)


if __name__ == "__main__":
    main()
