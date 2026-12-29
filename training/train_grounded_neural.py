#!/usr/bin/env python3
"""Train the small regex-free neural heads used by grounded selection and maps.

Usage:
    .venv/bin/python training/train_grounded_neural.py

Datasets are generated deterministically here (no benchmark/test text).  The
artifacts are written to organ/grounded/artifacts/neural and are intentionally
small enough to keep in the repository.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from organ.grounded import neural  # noqa: E402
from organ.grounded.examples import CALIB, DEV, NAMES, PLACES, TEST  # noqa: E402

OUT = neural.ARTIFACT_DIR
SEED = 20261228

MONEY_VALUES = ["50 euros", "250 dollars", "12 pounds", "€40", "$12", "17 euros"]
TIME_VALUES = ["10:30", "8:00", "14:15", "noon", "midnight", "9 am"]
COUNT_VALUES = ["7", "seven", "42", "forty-two", "12", "twelve", "21", "sixty-five"]
DATE_VALUES = ["3 May", "14 June", "Monday", "Wednesday", "2024-05-03",
               "today", "tomorrow", "10 May", "22 July", "1 January", "30 December"]
PLACE_VALUES = PLACES + ["Room 12", "the clinic", "New York", "Lisbon"]
VALUE_POOLS = {
    "money": MONEY_VALUES,
    "time": TIME_VALUES,
    "count": COUNT_VALUES,
    "date": DATE_VALUES,
    "person": NAMES,
    "place": PLACE_VALUES,
}

EXTRA_QUESTIONS = {
    "money": ["How much does {id} cost?", "What is the price of {id}?",
              "What is the total for {id}?", "How much was {id}?",
              "What did {id} cost?", "What is the fee for {id}?",
              "What is the rent for {id}?"],
    "time": ["What time does {id} start?", "What time does {id} open?",
             "What time does {id} leave?", "At what time is {id}?",
             "What time is the meeting for {id}?"],
    "count": ["How many items are in {id}?", "How many boxes are in {id}?",
              "What number is {id}?", "Which gate does {id} use?",
              "How many people are invited to {id}?",
              "How many books does {id} allow?"],
    "date": ["When is {id} due?", "What day is {id}?",
             "What is the date of {id}?", "When does {id} end?",
             "When did {id} arrive?", "What year is {id}?"],
    "person": ["Who approved {id}?", "Who is responsible for {id}?",
               "Who sent {id}?", "Who is the owner of {id}?",
               "Who teaches {id}?", "Who issued {id}?"],
    "place": ["Where is {id}?", "Where does {id} land?",
              "Where is {id} held?", "Which city is {id} in?",
              "Where is {id} located?", "Where was {id} sent from?"],
    "other": ["Why did {id} happen?", "Describe {id}.",
              "How does {id} work?", "Tell me about {id}."],
}

EXTRA_SENTENCES = {
    "money": ["The cost is {v} euros.", "It costs {v} dollars.",
              "The total is {v} pounds.", "The price is {v} euros.",
              "The fee was {v} euros.", "The amount is {v} euros."],
    "time": ["It starts at {v}.", "It leaves at {v}.",
             "The office opens at {v}.", "The meeting is at {v}.",
             "It closes at {v}."],
    "count": ["It contains {v} boxes.", "There are {v} items.",
              "It has {v} people invited.", "The number is {v}.",
              "The gate is number {v}."],
    "date": ["It is due on {v}.", "It takes place on {v}.",
             "It arrives on {v}.", "The date is {v}.",
             "It happened yesterday.", "It will happen tomorrow.",
             "It was approved yesterday.", "It was approved last week.",
             "It was approved on Monday.", "The meeting was yesterday.",
             "Document 1 is on {v}.", "The event is on {v}.",
             "It is on {v}.", "The report is dated {v}."],
    "person": ["It was approved by {v}.", "The owner is {v}.",
               "It was sent by {v}.", "{v} approved the invoice.",
               "The teacher is {v}.", "The notes are taken by {v}.",
               "{v} is the owner.", "The manager is {v}.",
               "{v} gave the approval."],
    "place": ["It lands in {v}.", "It takes place in {v}.",
              "It is located in {v}.", "The goods were sent to {v}.",
              "It ships from {v}.", "It is held in Room 12.",
              "{v} is the destination.", "{v} is the city.",
              "The destination is {v}.", "The city is {v}.",
              "The office is in {v}.", "The meeting is in {v}."],
    "other": ["Because it rained.", "The report explains the process.",
              "It works by combining two parts.",
              "This is a general note about the topic.",
              "The document describes the background."],
}

PAIR_SENTENCES = {
    "money": ["The amount is {v}.", "It costs {v}.", "The total is {v}."],
    "time": ["It starts at {v}.", "It leaves at {v}.", "The meeting is at {v}."],
    "count": ["It contains {v} boxes.", "There are {v} boxes.",
              "It has {v} items."],
    "date": ["It is due on {v}.", "It takes place on {v}.",
             "It arrives on {v}."],
    "person": ["It was approved by {v}.", "The owner is {v}.",
               "It was sent by {v}."],
    "place": ["It lands in {v}.", "It is located in {v}.",
              "It takes place in {v}."],
}

NUMERIC_SENTENCES = [
    "It contains {n} boxes.",
    "There are {n} items in the room.",
    "Order A12 has {n} items.",
    "{n}. item number {n}.",
    "item number {n}",
    "The item number is {n}.",
    "Chapter {n}",
    "Section {n}",
    "It has {n} entries.",
    "There are {n} people.",
    "The total is {n}.",
    "Invoice A1 is from Ana.",
    "It is due on {n} May.",
    "It leaves at {n}:30.",
    "The amount is {n} euros.",
    "Chapter {n} begins here.",
    "The number is {n}.",
    "Room {n} is open.",
    "It contains {n} boxes and {n2} bags.",
    "on the third day",
    "A12 has no items.",
]
NUMERIC_FORMS = [
    "42", "1,000", "7", "5", "3", "9", "seven", "sixty-five", "twenty two",
    "one hundred and five", "12", "twelve", "IV", "XII", "three",
]
NON_NUMBER_SENTENCES = [
    "The report explains the process clearly.",
    "Marta approved the request.",
    "Porto is a city in the north.",
    "This paragraph contains no quantity at all.",
    "The meeting was useful and everyone agreed.",
    "Ana sent the file yesterday.",
]

WORDS = (
    "document report section chapter result process system value item model "
    "method table figure note summary background introduction conclusion "
    "analysis example case question answer record entry field group order "
    "invoice flight meeting parcel library event subscription delivery clinic "
    "course rental review warranty policy draft final revised general local "
    "public private current previous next first second third new old"
).split()

LANGUAGES_MARKERS = [
    "Chapter", "CHAPTER", "Chapitre", "Kapitel", "Capítulo", "CAPÍTULO",
    "Book", "BOOK", "Part", "PART", "Section", "SECTION", "Appendix",
    "APPENDIX", "Table", "TABLE", "Figure", "Unit", "Lesson", "Module",
    "Article", "Annex", "Volume", "Introduction", "Preface", "Contents",
    "Abstract", "Summary", "Conclusion", "References", "Bibliography",
    "Notes", "Index", "Glossary", "Acknowledgements", "Methods", "Results",
    "Discussion",
]


def map_kind(kind: str) -> str:
    return {"name": "person", "room": "place"}.get(kind, kind)


def sample_value(kind: str, rng: random.Random) -> str:
    return rng.choice(VALUE_POOLS[kind])


def type_rows(rng: random.Random) -> tuple[list, list]:
    qrows: list[tuple[str, str]] = []
    srows: list[tuple[str, str]] = []
    for topic in (DEV, CALIB, TEST):
        for _topic_name, (opening, facts) in topic.items():
            for kind, statement, questions in facts:
                label = map_kind(kind)
                for q in questions:
                    qrows.append((q, label))
                srows.append((statement, label))
            if "{name}" in opening:
                srows.append((opening, "person"))
            elif "{place}" in opening:
                srows.append((opening, "place"))
            else:
                srows.append((opening, "other"))
    ids = ["A12", "A1", "B2", "B7", "Parcel 12", "Invoice 3", "Order 8",
           "Flight B2", "Room 4", "Card 9", "Event 2", "Plan 15"]
    for _ in range(900):
        for label in ("money", "time", "count", "date", "person", "place"):
            q = rng.choice(EXTRA_QUESTIONS[label]).format(id=rng.choice(ids))
            qrows.append((q, label))
            if label in ("money", "time", "count", "date"):
                tmpl = rng.choice(EXTRA_SENTENCES[label])
                if "{v}" in tmpl and label in ("money", "time", "count", "date"):
                    val = sample_value(label, rng)
                    if label == "money" and (
                            "euros" in tmpl or "dollars" in tmpl or "pounds" in tmpl):
                        val = str(rng.randrange(10, 900))
                    if label == "count" and tmpl in (
                            "The gate is number {v}.", "The number is {v}."):
                        val = str(rng.randrange(1, 60))
                    s = tmpl.format(v=val)
                else:
                    s = tmpl
            else:
                val = sample_value(label, rng)
                s = rng.choice(EXTRA_SENTENCES[label]).format(v=val)
            srows.append((s, label))
    for label in ("other",):
        for _ in range(300):
            qrows.append((rng.choice(EXTRA_QUESTIONS[label]).format(id=rng.choice(ids)), label))
            srows.append((rng.choice(EXTRA_SENTENCES[label]), label))
    # topic statement values
    for _ in range(1200):
        for topic in (DEV, CALIB, TEST):
            _name, (opening, facts) = rng.choice(list(topic.items()))
            for kind, statement, questions in facts:
                label = map_kind(kind)
                val = sample_value(label, rng)
                if "{v}" in statement:
                    srows.append((statement.format(v=val), label))
                qrow = rng.choice(questions).format(
                    id=rng.choice(ids), name=rng.choice(NAMES),
                    place=rng.choice(PLACES))
                qrows.append((qrow, label))
    return qrows, srows


def build_type_arrays(qrows, srows):
    xq = np.stack([neural.hash_features(q) for q, _ in qrows]) if qrows else np.empty((0, neural.TEXT_DIM), np.float32)
    yq = [neural.TYPE_LABELS.index(l) for _, l in qrows]
    xs = np.stack([neural.hash_features(s) for s, _ in srows]) if srows else np.empty((0, neural.TEXT_DIM), np.float32)
    ys = [neural.TYPE_LABELS.index(l) for _, l in srows]
    return xq, np.array(yq, np.int64), xs, np.array(ys, np.int64)


def conflict_rows(rng: random.Random):
    qs_by = {label: [] for label in VALUE_POOLS}
    for topic in (DEV, CALIB, TEST):
        for _name, (_opening, facts) in topic.items():
            for kind, _statement, questions in facts:
                label = map_kind(kind)
                if label in qs_by:
                    for q in questions:
                        qs_by[label].append(q)
    for label in qs_by:
        qs_by[label].extend(EXTRA_QUESTIONS.get(label, []))
    rows = []
    ids = ["A12", "A1", "B2", "B7", "Invoice 3", "Order 8", "Room 4"]
    labels = ["money", "time", "count", "date", "person", "place"]
    for _ in range(5000):
        label = rng.choice(labels)
        q = rng.choice(qs_by[label]).format(id=rng.choice(ids))
        tmpl1 = rng.choice(PAIR_SENTENCES[label])
        tmpl2 = rng.choice(PAIR_SENTENCES[label])
        v1 = sample_value(label, rng)
        if rng.random() < 0.5:
            same = True
            if label == "count":
                pairs = [("7", "seven"), ("12", "twelve"), ("42", "forty-two"),
                         ("21", "twenty-one"), ("65", "sixty-five")]
                a, b = rng.choice(pairs)
                if rng.random() < 0.5:
                    a, b = b, a
                v1, v2 = a, b
            else:
                v2 = v1
        else:
            same = False
            v2 = sample_value(label, rng)
            while v2 == v1:
                v2 = sample_value(label, rng)
        s1 = tmpl1.format(v=v1)
        s2 = tmpl2.format(v=v2)
        rows.append((q, s1, s2, 1.0 if same else 0.0))
    return rows


def build_conflict_arrays(rows):
    x = np.stack([neural.pair_features(q, a, b) for q, a, b, _ in rows]) if rows else np.empty((0, neural.CONFLICT_DIM * 5), np.float32)
    y = np.array([y for *_, y in rows], np.float32)
    return x, y


def _mark_numbers(text: str, expressions: list[str]) -> list[int]:
    tokens = neural.tokens_with_spans(text)
    spans = []
    for expr in expressions:
        if not expr:
            continue
        start = 0
        while True:
            at = text.find(expr, start)
            if at < 0:
                break
            spans.append((at, at + len(expr)))
            start = at + len(expr)
    out = []
    for _tok, a, b in tokens:
        hit = any(a < e and b > s for s, e in spans)
        out.append(1 if hit else 0)
    return out


def number_rows(rng: random.Random):
    rows = []
    for _ in range(2500):
        tmpl = rng.choice(NUMERIC_SENTENCES)
        seen = set()
        while tmpl.count("{n}") > 1 and tmpl.count("{n2}") and tmpl.count("{n}") > 1:
            tmpl = "It contains {n} boxes and {n2} bags."
            break
        form = (str(rng.randrange(1, 1000)) if rng.random() < 0.5
                else rng.choice(NUMERIC_FORMS))
        if "{n2}" in tmpl:
            text = tmpl.format(n=form, n2=rng.choice(NUMERIC_FORMS))
            exprs = [text.split("contains ", 1)[1].split(" boxes", 1)[0],
                     text.split(" and ", 1)[1].split(" bags", 1)[0]]
        elif "{n}" in tmpl:
            text = tmpl.format(n=form)
            exprs = [form]
        else:
            text = tmpl
            exprs = []
        labels = _mark_numbers(text, exprs)
        tokens = neural.tokens_with_spans(text)
        if not tokens:
            continue
        feats = []
        for i in range(len(tokens)):
            prev = neural.token_features(tokens[i - 1][0]) if i > 0 else np.zeros(neural.TOKEN_DIM, np.float32)
            cur = neural.token_features(tokens[i][0])
            nxt = neural.token_features(tokens[i + 1][0]) if i + 1 < len(tokens) else np.zeros(neural.TOKEN_DIM, np.float32)
            feats.append(np.concatenate([prev, cur, nxt]))
        rows.append((np.stack(feats), np.array(labels, np.float32)))
    for _ in range(400):
        text = rng.choice(NON_NUMBER_SENTENCES)
        tokens = neural.tokens_with_spans(text)
        labels = [0] * len(tokens)
        feats = []
        for i in range(len(tokens)):
            prev = neural.token_features(tokens[i - 1][0]) if i > 0 else np.zeros(neural.TOKEN_DIM, np.float32)
            cur = neural.token_features(tokens[i][0])
            nxt = neural.token_features(tokens[i + 1][0]) if i + 1 < len(tokens) else np.zeros(neural.TOKEN_DIM, np.float32)
            feats.append(np.concatenate([prev, cur, nxt]))
        rows.append((np.stack(feats), np.array(labels, np.float32)))
    return rows


def build_number_arrays(rows):
    xs = []
    ys = []
    for x, y in rows:
        xs.append(x)
        ys.append(y)
    if not xs:
        return np.empty((0, neural.TOKEN_DIM * 3), np.float32), np.empty((0,), np.float32)
    return np.concatenate(xs), np.concatenate(ys)


def _title_words(rng, count=3):
    return " ".join(w.capitalize() for w in rng.sample(WORDS, count))


def line_rows(rng: random.Random):
    rows = []
    numbers = ["1", "2", "3", "12", "IV", "VII", "XII", "One", "Two", "Three", "B"]
    for _ in range(2500):
        kind = rng.randrange(3)
        if kind == 2:
            marker = rng.choice(LANGUAGES_MARKERS)
            num = rng.choice(numbers)
            title = _title_words(rng, rng.randrange(0, 5))
            style = rng.randrange(7)
            if style == 0:
                text = f"{marker} {num}" + (f": {title}" if title else "")
            elif style == 1:
                text = f"{marker} {num} {title}".strip()
            elif style == 2:
                text = f"# {marker} {num}" + (f" {title}" if title else "")
            elif style == 3:
                text = f"{num}. {marker}" + (f" {title}" if title else "")
            elif style == 4:
                marks = "#" * rng.randrange(2, 5)
                text = f"{marks} {marker} {num}" + (f" {title}" if title else "")
            elif style == 5:
                marks = "#" * rng.randrange(1, 5)
                text = f"{marks} {rng.randrange(1, 30)}:{rng.randrange(1, 30)}"
            else:
                text = f"{marker}"
            rows.append((text, 2))
        elif kind == 1:
            marker = rng.choice(["-", "*", "•", "–", "—", "‣"])
            body = " ".join(rng.sample(WORDS, rng.randrange(2, 12)))
            style = rng.randrange(11)
            if style == 0:
                text = f"{marker} {body}"
            elif style == 1:
                text = f"{rng.randrange(1, 30)}. {body}"
            elif style == 2:
                text = f"{rng.randrange(1, 30)}) {body}"
            elif style == 3:
                text = f"({rng.choice('abcde')}) {body}"
            elif style == 4:
                a = rng.choice(WORDS)
                b = rng.choice(WORDS)
                text = f"1. The {a} {b} is a longer list item that explains something."
            elif style == 5:
                n = rng.randrange(1, 30)
                text = f"{n}. item number {n}."
            elif style == 6:
                n = rng.randrange(1, 30)
                text = f"{n}. {rng.choice(WORDS)} number {n}."
            else:
                n = rng.randrange(1, 30)
                text = f"- item {rng.choice(WORDS)} {n}."
            rows.append((text, 1))
        else:
            style = rng.randrange(8)
            a = rng.choice(WORDS)
            b = rng.choice(WORDS)
            c = rng.choice(WORDS)
            if style == 0:
                text = f"The {a} explains how the {b} process works."
            elif style == 1:
                text = f"Chapter {rng.choice(numbers)} explains why the {a} changed."
            elif style == 2:
                text = f"This is a plain sentence about the {a} and the {b}."
            elif style == 3:
                text = f'"{rng.choice(WORDS)} {rng.choice(WORDS)}," she said.'
            elif style == 4:
                text = f"The {a}, {b}, and {c} were recorded."
            elif style == 5:
                text = f"When the {a} arrived, the {b} had already started."
            elif style == 6:
                text = f"The {a} {b} is a longer prose line that explains something."
            elif style == 7:
                text = " ".join(rng.sample(WORDS, rng.randrange(4, 14)))
            elif style == 8:
                text = (" ".join(rng.sample(WORDS, rng.randrange(3, 10)))
                        + ", and then the " + rng.choice(WORDS))
            elif style == 9:
                text = ('"' + " ".join(rng.sample(WORDS, rng.randrange(2, 9)))
                        + '," she said.')
            else:
                text = f"{rng.choice(LANGUAGES_MARKERS)} {rng.choice(numbers)} explains the {a} result."
            rows.append((text, 0))
    return rows


def build_line_arrays(rows):
    x = np.stack([neural.line_features(t) for t, _ in rows]) if rows else np.empty((0, neural.LINE_DIM), np.float32)
    y = np.array([label for _, label in rows], np.int64)
    return x, y


def train(name: str, x: np.ndarray, y: np.ndarray, *, hidden: int, labels: list[str] | None,
          binary: bool, epochs: int = 140, lr: float = 0.02, seed: int = SEED,
          batch: int = 256) -> dict:
    import torch
    from torch import nn

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    split = max(1, int(len(x) * 0.9))
    train_idx, val_idx = order[:split], order[split:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    xt = torch.tensor(x[train_idx], dtype=torch.float32, device=device)
    xv = torch.tensor(x[val_idx], dtype=torch.float32, device=device)
    if binary:
        yt = torch.tensor(y[train_idx], dtype=torch.float32, device=device).unsqueeze(1)
        yv = torch.tensor(y[val_idx], dtype=torch.float32, device=device).unsqueeze(1)
        loss_fn = nn.BCEWithLogitsLoss()
        out_dim = 1
    else:
        yt = torch.tensor(y[train_idx], dtype=torch.long, device=device)
        yv = torch.tensor(y[val_idx], dtype=torch.long, device=device)
        loss_fn = nn.CrossEntropyLoss()
        out_dim = len(labels or [])
    model = nn.Sequential(nn.Linear(x.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, out_dim)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_state = None
    best_val = -1.0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        for start in range(0, len(xt), batch):
            idx = perm[start:start + batch]
            opt.zero_grad()
            logits = model(xt[idx])
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(xv)
            if binary:
                pred = (logits[:, 0] >= 0).float()
                acc = float((pred == yv[:, 0]).float().mean().item())
            else:
                pred = logits.argmax(dim=1)
                acc = float((pred == yv).float().mean().item())
        if acc > best_val:
            best_val = acc
            best_state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    w1 = best_state["0.weight"].astype(np.float32)
    b1 = best_state["0.bias"].astype(np.float32)
    w2 = best_state["2.weight"].astype(np.float32)
    b2 = best_state["2.bias"].astype(np.float32)
    arrays = {"W1": w1, "b1": b1, "W2": w2, "b2": b2}
    if labels is not None:
        arrays["labels"] = np.array(labels)
    if binary:
        arrays["threshold"] = np.array(0.5, np.float32)
    path = OUT / f"{name}.npz"
    np.savez(path, **arrays)
    return {
        "train_n": int(len(train_idx)),
        "val_n": int(len(val_idx)),
        "val_accuracy": round(best_val, 4),
        "dim": int(x.shape[1]),
        "hidden": int(hidden),
        "out": int(out_dim),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    qrows, srows = type_rows(rng)
    xq, yq, xs, ys = build_type_arrays(qrows, srows)
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "generator": "training/train_grounded_neural.py",
        "runtime": "organ/grounded/neural.py",
        "models": {},
        "types": list(neural.TYPE_LABELS),
        "line_labels": list(neural.LINE_LABELS),
        "split_policy": (
            "synthetic topic/template data only; deterministic 90/10 split; "
            "no benchmark questions, book text, or test sets loaded"),
    }
    manifest["models"]["question_type.npz"] = train(
        "question_type", xq, yq, hidden=64, labels=list(neural.TYPE_LABELS),
        binary=False, seed=SEED + 1)
    manifest["models"]["sentence_type.npz"] = train(
        "sentence_type", xs, ys, hidden=64, labels=list(neural.TYPE_LABELS),
        binary=False, seed=SEED + 2)
    crows = conflict_rows(rng)
    xc, yc = build_conflict_arrays(crows)
    manifest["models"]["conflict.npz"] = train(
        "conflict", xc, yc, hidden=64, labels=None, binary=True, seed=SEED + 3)
    nrows = number_rows(rng)
    xn, yn = build_number_arrays(nrows)
    manifest["models"]["number_tag.npz"] = train(
        "number_tag", xn, yn, hidden=40, labels=None, binary=True, seed=SEED + 4)
    lrows = line_rows(rng)
    xl, yl = build_line_arrays(lrows)
    manifest["models"]["line_role.npz"] = train(
        "line_role", xl, yl, hidden=56, labels=list(neural.LINE_LABELS),
        binary=False, seed=SEED + 5)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
