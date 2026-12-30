"""One encoder that reads a request once and answers four questions about it: what kind of answer it
asks for, whether it is about the person's own things, whether they asked for an outside search, and
whether it leaves unsaid who or what it means. These replace the phrase tables in
organ/consumer/episodic_scoring.py, memory_evidence.py and organ/graph/scope.py, context.py.

  python -m training.request.train OUT --ask A.jsonl... --scope S.jsonl...

OUT is a scratch folder. The real questions are only scored at the end, beside the tables being
replaced: nothing is fitted to them or chosen by them.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from training import rust_fit

ROOT = Path(__file__).resolve().parents[2]
ANSWER = ("date", "duration", "money", "count", "person", "place", "phone", "email", "role", "org", "name",
          "color", "yesno", "preference", "choice", "other")
HEADS = {"answer": ANSWER, "own": (False, True), "asked_out": (False, True), "referent": ("closed", "person", "thing")}
VIEWS = {       # the words each table being replaced has for our labels
    "qtype": lambda k: {"date": "when", "person": "who", "place": "where"}.get(
        k, k if k in ("duration", "money", "count", "preference", "choice", "yesno") else "what"),
    "want": lambda k: "what" if k in ("choice", "other") else k,
    "memory": lambda k: {"count": "num", "duration": "num", "money": "num", "date": "date", "person": "who",
                         "place": "where"}.get(k, "what"),
}
BATCH = 32


def load(paths) -> list[dict]:
    return [json.loads(line) for p in paths for line in Path(p).read_text().splitlines() if line.strip()]


def key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def scope_rows(paths) -> list[dict]:
    out: dict[str, dict] = {}
    for r in load(paths):
        row = out.setdefault(r["text"], {"text": r["text"], "held": r.get("held", False)})
        kind = r.get("kind")
        if kind in ("own", "world"):
            row["own"], row["asked_out"] = kind == "own", False
        elif kind == "chat":
            row["asked_out"] = False
        elif kind == "closed":
            row["referent"] = "closed"
        row.update({k: r[k] for k in ("own", "asked_out", "referent") if k in r})
    return list(out.values())


def noisy(text: str, rng: random.Random) -> str:
    """The way people really type: no capitals, no marks."""
    if rng.random() < 0.4:
        text = text.lower()
    if rng.random() < 0.4:
        text = text.rstrip(" ?.!")
    return text.replace("'", "") if rng.random() < 0.15 else text


def tables(text: str) -> dict:
    from organ.consumer import episodic_scoring as es, memory_evidence as me
    from organ.graph import context, scope

    referent = "person" if context.unnamed(text) else "thing" if context._PRONOUN.search(text) and not context.names(text) else "closed"
    return {"qtype": es._qtype(text), "want": es._want(text), "memory": me._qtype(text),
            "own": scope.own(text), "asked_out": scope.asked_out(text), "referent": referent}


def balanced(pairs: list[tuple]) -> dict:
    """Right answers of each label, averaged over the labels: a head that always says one thing gets no credit."""
    by = Counter(g for g, _ in pairs)
    hit = Counter(g for g, s in pairs if g == s)
    return {"n": len(pairs), "right": round(sum(hit.values()) / len(pairs), 3), "balanced": round(float(np.mean([hit[g] / by[g] for g in by])), 3)}


def compare(name: str, rows: list[dict], state: dict, tokens) -> dict:
    said = {}
    for head, labels in HEADS.items():
        if any(head in r for r in rows):
            got = rust_fit.predict(state, [tokens.row(r["text"]) for r in rows], head).argmax(-1)
            said[head] = [labels[i] for i in got]
    old = [tables(r["text"]) for r in rows]
    out = {}
    for head, given in said.items():
        for view, turn in (VIEWS.items() if head == "answer" else ((head, lambda x: x),)):
            have = [i for i, r in enumerate(rows) if head in r]
            gold = [turn(rows[i][head]) for i in have]
            new, before = [(g, turn(given[i])) for g, i in zip(gold, have)], [(g, old[i][view]) for g, i in zip(gold, have)]
            # questions only one of the two gets right: is the gain more than chance?
            won = sum(a == b and c != d for (a, b), (c, d) in zip(new, before))
            lost = sum(a != b and c == d for (a, b), (c, d) in zip(new, before))
            out[view] = {"head": balanced(new), "table": balanced(before), "only head": won, "only table": lost}
            print("== %-14s %-10s head %.3f / %.3f  table %.3f / %.3f  only head %d only table %d of %d" % (
                name, view, out[view]["head"]["right"], out[view]["head"]["balanced"], out[view]["table"]["right"],
                out[view]["table"]["balanced"], won, lost, len(have)), flush=True)
    return out


def main() -> None:
    args = argparse.ArgumentParser()
    args.add_argument("out", type=Path)
    args.add_argument("--ask", type=Path, nargs="+", required=True)
    args.add_argument("--scope", type=Path, nargs="+", required=True)
    args.add_argument("--epochs", type=float, default=3.0)
    a = args.parse_args()
    rng, seed = random.Random(5), np.random.default_rng(5)
    real = [{"text": r["text"], "answer": r["kind"]} for r in load([ROOT / "training/ask/real.jsonl"])]
    hard = [{"text": r["text"], "answer": r["kind"]} for r in load([ROOT / "training/ask/exam_en.jsonl"])]
    scope_real, scope_hand = (load([ROOT / "eval/scope" / f]) for f in ("real.jsonl", "hand_exam.jsonl"))
    banned = {key(r["text"]) for r in real + hard + scope_real + scope_hand}
    from training.ask_topics import HELD_FORM, HELD_TOPICS
    rows = [{"text": r["text"], "answer": r["kind"], "held": r["topic"] in HELD_TOPICS or r["form"] == HELD_FORM} for r in load(a.ask)]
    rows += scope_rows(a.scope)
    rows = list({key(r["text"]) + str(sorted(k for k in r if k in HEADS)): r for r in rows if key(r["text"]) not in banned}.values())
    held, train = [r for r in rows if r["held"]], [r for r in rows if not r["held"]]
    pools = {h: {label: [r["text"] for r in train if r.get(h, None) == label and h in r] for label in labels} for h, labels in HEADS.items()}
    print("== TRAIN", len(train), "held", len(held), {h: {str(k): len(v) for k, v in p.items()} for h, p in pools.items()}, flush=True)
    tokens = rust_fit.Tokens(64)
    state = rust_fit.base_weights()
    for h, labels in HEADS.items():
        state.update(rust_fit.new_head(h, 384, len(labels), seed))
    steps = int(a.epochs * sum(1 for r in train if "answer" in r) // BATCH)

    def part(head: str, size: int) -> dict:
        labels = [i for i, x in enumerate(HEADS[head]) if pools[head][x]]
        gold = [rng.choice(labels) for _ in range(size)]        # each label as often as the next
        return {"kind": "class", "head": head, "gold": gold, "classes": [1.0] * len(HEADS[head]),
                "rows": [tokens.row(noisy(rng.choice(pools[head][HEADS[head][y]]), rng)) for y in gold]}

    started = time.time()
    state = rust_fit.fit(state, ([part("answer", BATCH), part("own", 10), part("asked_out", 10), part("referent", 12)]
                                 for _ in range(steps)), encoder_lr=4e-5, head_lr=1e-3, steps=steps, weights=(1.0,))
    a.out.mkdir(parents=True, exist_ok=True)
    save_file(state, a.out / "request.safetensors")
    print("== SAVED %d steps %.0fs" % (steps, time.time() - started), flush=True)
    report = {n: compare(n, r, state, tokens) for n, r in (("held topics", rng.sample(held, min(1500, len(held)))), ("real asks", real),
                                                           ("hard asks", hard), ("real scope", scope_real), ("hand scope", scope_hand))}
    (a.out / "report.json").write_text(json.dumps(report, indent=1))
    print("== DONE", flush=True)


if __name__ == "__main__":
    main()
