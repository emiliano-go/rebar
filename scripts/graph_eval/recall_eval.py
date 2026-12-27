"""Long-memory questions answered from the sessions, comparing ways of reading them.

  python -m scripts.graph_eval.recall_eval dev 80
"""
from __future__ import annotations

import collections
import json
import random
import sys
import time

sys.path.insert(0, "tool_system")
from longmemeval_run import em_f1, heldout, norm  # noqa: E402

from organ.consumer import memory_concise as mc  # noqa: E402
from organ.internal import when  # noqa: E402
from organ.internal.carry import newest, names  # noqa: E402
from organ.internal.looks import look  # noqa: E402

DATA = "/data/longmemeval/data/longmemeval_oracle.json"


def document(case) -> str:
    return "\n".join(
        f"## {stamp}\n" + "\n".join(m["content"] for m in session)
        for stamp, session in zip(case["haystack_dates"], case["haystack_sessions"]))


def read(reader, question: str, sentences: list[str]) -> str:
    """The best span the extractive reader finds in these sentences, or ""."""
    ctx = [mc._third_person(s) for s in sentences]
    got = reader(mc._third_person(question), ctx)
    spans = [(g.margin, g.text) for g, s in zip(got, sentences) if g and g.text and g.text in s]
    return max(spans)[1] if spans else ""


def main() -> None:
    split, count = sys.argv[1], int(sys.argv[2])
    cases = [c for c in json.load(open(DATA))
             if heldout(c["question_id"]) == (split == "heldout")]
    random.Random(5).shuffle(cases)
    cases = cases[:count]
    reader = mc.load_reader()
    score = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0, 0]))
    began = time.time()
    for n, case in enumerate(cases, 1):
        question, doc = case["question"], document(case)
        found = look(question, doc, top=6)
        sentences = [f.text for f in found]
        latest = newest(found, names(question))[0].text if found else ""
        preds = {
            "best sentence": sentences[0] if sentences else "",
            "span from 6": read(reader, question, sentences) if sentences else "",
            "span, newest": read(reader, question, [latest]) if latest else "",
            "span from 3": read(reader, question, sentences[:3]) if sentences else "",
        }
        computed = when.answer(question, doc)
        preds["span from 6 + dates"] = computed.text if computed else preds["span from 6"]
        preds["gold seen"] = " ".join(sentences)
        gold = str(case["answer"])
        for name, pred in preds.items():
            for group in ("all", case["question_type"]):
                row = score[name][group]
                if name == "gold seen":
                    row[0] += f" {norm(gold)} " in f" {norm(pred)} "
                else:
                    em, f1 = em_f1(pred, [gold])[:2]
                    row[0] += em
                    row[1] += f1
                row[2] += 1
        if n % 20 == 0:
            print(f".. {n}/{len(cases)} {time.time() - began:.0f}s", flush=True)
    for name, groups in score.items():
        em, f1, total = groups["all"]
        kinds = " ".join(f"{k.split('-')[0][:6]}{'2' if k.endswith('assistant') else ''}="
                         f"{v[0] / v[2]:.2f}" for k, v in sorted(groups.items()) if k != "all")
        print(f"== recall {split} {name:22s} EM {em / total:.3f} F1 {f1 / total:.3f} | {kinds}",
              flush=True)


if __name__ == "__main__":
    main()
