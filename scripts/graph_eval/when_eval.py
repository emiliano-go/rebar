"""Date questions in LongMemEval answered by organ/internal/when.py, without the engine.

  python -m scripts.graph_eval.when_eval dev|heldout
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date

sys.path.insert(0, "tool_system")
from longmemeval_run import heldout  # noqa: E402

from organ.internal.when import answer  # noqa: E402

DATA = "/data/longmemeval/data/longmemeval_oracle.json"


def main() -> None:
    want_heldout = sys.argv[1] == "heldout"
    asked = right = 0
    total = 0
    for case in json.load(open(DATA)):
        if heldout(case["question_id"]) != want_heldout:
            continue
        total += 1
        text = "\n".join(
            f"## {stamp}\n" + "\n".join(m["content"] for m in session if m["role"] == "user")
            for stamp, session in zip(case["haystack_dates"], case["haystack_sessions"]))
        today = date(*map(int, re.findall(r"\d+", case["question_date"])[:3]))
        got = answer(case["question"], text, today)
        if got is None:
            continue
        asked += 1
        norm = lambda s: " ".join(w for w in re.findall(r"[a-z0-9]+", str(s).lower())
                                  if w not in ("the", "a", "an", "my"))
        gold, said = norm(case["answer"]), norm(got.text)
        ok = bool(said) and (said in gold or gold in said)
        if said.split()[:1] and said.split()[0].isdigit():
            ok = said.split()[0] == (re.findall(r"\d+", gold) or [""])[0]
        right += ok
    print(f"== when {sys.argv[1]}: {total} questions, answered {asked}, right {right}", flush=True)


if __name__ == "__main__":
    main()
