"""Input head checkpoints on the same exam as training/understand/train_ops.py (seed 2 split):
'seen tools' = a tenth of the rows for tools in training, 'new tools' = the two held-out tools.
Reports, per checkpoint and exam: tool, tool+action and all-values accuracy; wrong actions (the
head would act on a wrong tool/action, or on a chat message, with sure >= UNSURE); asks.

    python eval/input_head/compare.py <name>=<path.pt> ...
"""
import json
import random
import sys
from pathlib import Path

import torch

from organ.graph import input_model as im, understand as u
from training.understand.data import HELD_TOOLS, OUT
from training.understand.train import tools_by_name

torch.set_num_threads(4)
exam_rows = [json.loads(x) for x in OUT.read_text().splitlines()]
seen = [r for r in exam_rows if r["tool"] not in HELD_TOOLS]
random.Random(2).shuffle(seen)
EXAM = {"seen tools": seen[: len(seen) // 10],
        "new tools": [r for r in exam_rows if r["tool"] in HELD_TOOLS]}


def norm(values):
    return {k: v.lower().strip(" .'\"") for k, v in values.items()}


def score(model, tools, rows):
    c = {"n": len(rows), "tool": 0, "tool_action": 0, "values": 0, "wrong_act": 0, "asked": 0,
         "none_rows": 0, "chat_act": 0}
    for r in rows:
        got = u.understand(model, r["text"], list(tools.values()))
        c["tool"] += got.tool == r["tool"]
        right = got.tool == r["tool"] and got.action == r["action"]
        c["tool_action"] += right
        c["values"] += right and norm(got.values) == norm(r["values"])
        acting = not got.ask and got.tool != u.NONE
        c["wrong_act"] += acting and not right
        c["asked"] += got.ask
        if r["tool"] == u.NONE:
            c["none_rows"] += 1
            c["chat_act"] += acting
    return c


def main():
    tools = tools_by_name()
    for spec in sys.argv[1:]:
        name, path = spec.split("=", 1)
        model = im.from_file(Path(path), "cpu")
        for exam, rows in EXAM.items():
            c = score(model, tools, rows)
            n = c["n"]
            print(f"== {name:18s} {exam:10s} n={n} tool={c['tool']/n:.3f} "
                  f"tool_action={c['tool_action']/n:.3f} values={c['values']/n:.3f} "
                  f"wrong_act={c['wrong_act']} asked={c['asked']} "
                  f"chat_rows={c['none_rows']} chat_acted={c['chat_act']}", flush=True)


if __name__ == "__main__":
    main()
