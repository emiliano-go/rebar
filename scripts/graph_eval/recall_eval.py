"""Long-memory questions, two systems on the same cases and the same scoring.

  python -m scripts.graph_eval.recall_eval cases 80 OUT.json     write the dev subset
  python -m scripts.graph_eval.recall_eval read OUT.json PREDS.json
  python -m scripts.graph_eval.recall_eval score PREDS.json [ENGINE_results.json]
"""
from __future__ import annotations

import collections
import json
import random
import sys
import time

sys.path.insert(0, "tool_system")
from longmemeval_run import (  # noqa: E402
    contains_gold, em_f1, gold_refs, heldout, is_abstention, is_refusal, question_date)

DATA = "/data/longmemeval/data/longmemeval_oracle.json"


def subset(count: int) -> list[dict]:
    cases = [c for c in json.load(open(DATA)) if not heldout(c["question_id"])]
    random.Random(5).shuffle(cases)
    return cases[:count]


def document(case) -> str:
    """The sessions as text. Only the user's own "I" is reworded, never the assistant's."""
    from organ.consumer import memory_concise as mc
    return "\n".join(
        f"## {stamp}\n" + "\n".join(
            mc._third_person(m["content"]) if m["role"] == "user" else m["content"]
            for m in session)
        for stamp, session in zip(case["haystack_dates"], case["haystack_sessions"]))


def read(reader, question: str, contexts: list[str]) -> str:
    """The best span the extractive reader finds in these contexts, or ""."""
    spans = [(g.margin, g.text) for g in reader(question, contexts) if g and g.text]
    return max(spans)[1] if spans else ""


def widen(text: str, found) -> list[str]:
    """Each found sentence with the one before and after it."""
    from organ.internal.looks import sentences
    parts = sentences(text)
    at = {start: i for i, (start, _) in enumerate(parts)}
    return [" ".join(s for _, s in parts[max(0, at[f.start] - 1):at[f.start] + 2])
            for f in found]


def run(cases: list[dict], out: str) -> None:
    from datetime import date
    from organ.consumer import memory_concise as mc
    from organ.internal import when
    from organ.internal.carry import current, names, newest
    from organ.internal.looks import look

    reader = mc.load_reader()
    rows, began = [], time.time()
    for n, case in enumerate(cases, 1):
        question, doc = mc._third_person(case["question"]), document(case)
        found = look(case["question"], doc, top=6)
        said = [f.text for f in found]
        latest = newest(found, names(case["question"]))[0].text if found else ""
        preds = {"span from 6": read(reader, question, said) if said else "",
                 "span from 3": read(reader, question, said[:3]) if said else "",
                 "span, newest": read(reader, question, [latest]) if latest else "",
                 "span, with neighbours": read(reader, question, widen(doc, found))
                 if found else ""}
        today = question_date(case)
        computed = when.answer(case["question"], doc,
                               today=date.fromisoformat(today) if today else None)
        preds["span from 6 + dates"] = computed.text if computed else preds["span from 6"]
        wide = widen(doc, found) if found else []
        spans = [(g.margin, f.start, g.text)
                 for g, f in zip(reader(question, wide), found) if g] if wide else []
        preds["neighbours + newest"] = current(case["question"], spans)
        preds["neighbours + newest + dates"] = (computed.text if computed
                                                else preds["neighbours + newest"])
        rows.append({"qid": case["question_id"], "type": case["question_type"],
                     "gold": str(case["answer"]), "preds": preds, "sentences": said})
        rows_dated = computed.text if computed else None
        rows[-1]["computed"] = rows_dated
        if n % 10 == 0:
            print(f".. {n}/{len(cases)} {time.time() - began:.0f}s", flush=True)
    json.dump(rows, open(out, "w"))


def grade(pred: str, gold: str, qid: str) -> tuple[float, float, bool]:
    """Exact, F1 and "gold is in the reply". An abstention case wants no answer."""
    if is_abstention(qid):
        right = not pred.strip() or is_refusal(pred)
        return float(right), float(right), right
    em, f1 = em_f1(pred, gold_refs(gold))
    return em, f1, contains_gold(pred, gold)


def score(preds_path: str, engine_path: str | None) -> None:
    rows = json.load(open(preds_path))
    systems: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for row in rows:
        for name, pred in row["preds"].items():
            systems[name][row["qid"]] = pred
    if engine_path:
        for row in json.load(open(engine_path))["rows"]:
            systems["current engine"][row["base_qid"]] = row["pred"]
    for name, preds in systems.items():
        total, kinds = [0.0, 0.0, 0], collections.defaultdict(lambda: [0.0, 0])
        for row in rows:
            em, f1, has = grade(preds[row["qid"]], row["gold"], row["qid"])
            total = [total[0] + em, total[1] + f1, total[2] + has]
            kind = "abstain" if is_abstention(row["qid"]) else row["type"]
            kinds[kind][0] += em
            kinds[kind][1] += 1
        detail = " ".join(f"{k}={v[0]:.0f}/{v[1]}" for k, v in sorted(kinds.items()))
        print(f"== {name:22s} EM {total[0] / len(rows):.3f} F1 {total[1] / len(rows):.3f} "
              f"gold-in-reply {total[2]}/{len(rows)} | {detail}")
    seen = sum(contains_gold(" ".join(r["sentences"]), r["gold"]) for r in rows
               if not is_abstention(r["qid"]))
    asked = sum(not is_abstention(r["qid"]) for r in rows)
    print(f"== answer words present in the sentences read: {seen}/{asked}")


def main() -> None:
    what = sys.argv[1]
    if what == "cases":
        json.dump(subset(int(sys.argv[2])), open(sys.argv[3], "w"))
    elif what == "read":
        run(json.load(open(sys.argv[2])), sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)


if __name__ == "__main__":
    main()
