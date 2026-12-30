"""Does the head know when people mean? Scored on the calendar's answer, on messages kept out of training.

    python -m training.understand.when_exam MODEL FILE [--most 200]

`table` is the phrase-pattern reader being replaced (organ/internal/timex.py), on the same messages.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from organ.graph import meaning
from organ.graph.when import Days, When, read, resolve
from organ.internal import timex
from training.understand.compose_exam import model_of

NOW = datetime(2026, 12, 30, 10, tzinfo=timezone.utc)


def table(text: str) -> Days:
    got = timex.read_when(text, NOW)
    if got.repeat:
        kind = got.repeat.split(":")[0]
        return Days(got.day, None, (1, {"daily": "day", "weekly": "week", "monthly": "month"}.get(kind, kind)))
    if got.day and got.day_stated:
        return Days(got.day, got.day)
    span = timex.read_period(text, NOW)
    return Days(span.start, span.end) if isinstance(span, timex.Period) else Days()


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("model", type=Path)
    args.add_argument("file", type=Path)
    args.add_argument("--most", type=int, default=200)
    a = args.parse_args()
    model = model_of(a.model)
    groups = defaultdict(list)
    for r in map(json.loads, a.file.read_text().splitlines()):
        groups[r["held"] or "seen"].append(r)
    for name, rows in sorted(groups.items()):
        tally, wrong = Counter(), []
        rows = random.Random(4).sample(rows, min(a.most, len(rows)))
        for r in rows:
            gold = resolve(When(**r["when"]), NOW.date()) if r["when"]["shape"] != "none" else Days()
            said = read(lambda which, text: meaning.choose(model, which, text)[0], r["text"])
            head = resolve(said, NOW.date()) if said else Days()
            tally["head"] += head == gold
            tally["table"] += table(r["text"]) == gold
            if head != gold:
                wrong.append("%s -> %s" % (r["text"][:110], said and (said.shape, said.side, said.counted)))
        print("== %-10s head %d/%d  table %d/%d" % (name, tally["head"], len(rows), tally["table"], len(rows)), flush=True)
        print("\n".join("   wrong: " + w for w in wrong[:4]), flush=True)


if __name__ == "__main__":
    main()
