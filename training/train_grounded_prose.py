#!/usr/bin/env python3
"""Train grounded question/sentence type heads with open prose rows plus synthetic data.

The open prose rows are Dory's generated grounded calibration rows; no benchmark
or Bible TEST text is used. Output goes to a staging directory so runtime
artifacts are only promoted after verification.
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import train_grounded_neural as base  # noqa: E402
from organ.grounded import neural  # noqa: E402

DORY = Path("/data/agent-work/open_mt/natural_dev/dory/grounded_calib.jsonl")
DORY_REPEAT = 25
SENTENCE_REPEAT = 15

MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
}
MONEY_WORDS = {
    "dollar", "dollars", "euro", "euros", "pound", "pounds", "cent", "cents",
    "price", "cost", "costs", "paid", "fee", "fees", "salary", "wage", "amount",
    "money", "budget", "balance", "payment", "payments", "tax", "taxes",
    "shekel", "shekels", "talent", "talents", "denarius", "denarii", "pence",
}
TIME_WORDS = {
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
    "night", "nights", "week", "weeks", "month", "months", "year", "years",
    "morning", "evening", "noon", "midnight", "today", "yesterday", "tomorrow",
    "o'clock", "age", "ages", "century", "centuries",
}
PLACE_NOUNS = {
    "river", "city", "town", "village", "country", "land", "mountain", "mount",
    "hill", "sea", "lake", "island", "region", "place", "nation", "kingdom",
    "world", "house", "home", "road", "way", "path", "valley", "garden",
    "wilderness", "desert", "field", "temple", "church", "tomb", "well",
    "countryside", "province", "state", "park", "street", "address", "airline",
    "company", "bank", "organization", "store", "school", "office",
}
DATE_NOUNS = {"date", "year", "month", "day", "week", "time", "hour", "age", "when"}
MONEY_NOUNS = {
    "price", "cost", "amount", "money", "salary", "wage", "fee", "tax", "balance",
    "budget", "payment", "value", "total",
}
PERSON_NOUNS = {
    "man", "woman", "person", "people", "king", "queen", "father", "mother",
    "brother", "sister", "son", "daughter", "child", "children", "prophet",
    "disciple", "apostle", "leader", "owner", "president", "manager", "author",
    "name", "husband", "wife", "friend", "enemy",
}
COUNT_NOUNS = {"number", "count", "amount", "many", "much", "years", "days", "children", "sons"}


def _gold_type(gold: list[str]) -> str | None:
    text = " ".join(gold).strip()
    if not text:
        return None
    low = text.lower()
    words = neural.tokenize(low)
    if any(c in text for c in "$€£") or any(w in MONEY_WORDS for w in words):
        return "money"
    if any(w in MONTHS for w in words):
        return "date"
    has_number = any(ch.isdigit() for ch in text) or any(
        w in neural._UNITS or w in neural._TENS or w in neural._MULT for w in words)
    if has_number:
        if any(w in TIME_WORDS for w in words):
            return "time"
        return "count"
    return None


def _label_question(question: str, gold: list[str]) -> str:
    words = neural.tokenize(question)
    if not words:
        return "other"
    lead = words[0]
    if lead in ("who", "whom", "whose"):
        return "person"
    if lead == "where":
        return "place"
    if lead == "when":
        return "date"
    if lead == "why":
        return "other"
    if lead == "how":
        second = words[1] if len(words) > 1 else ""
        if second == "much":
            return "money"
        if second in ("many", "old", "far", "often"):
            return "count"
        if second == "long":
            return "time"
        return "other"
    if lead in ("what", "which"):
        for word in words[1:5]:
            if word in PLACE_NOUNS:
                return "place"
            if word in DATE_NOUNS:
                return "date"
            if word in MONEY_NOUNS:
                return "money"
            if word in PERSON_NOUNS:
                return "person"
            if word in COUNT_NOUNS:
                return "count"
        inferred = _gold_type(gold)
        return inferred or "other"
    return "other"


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        start = 0
        for i, ch in enumerate(line):
            if ch in ".!?" and i + 1 < len(line) and line[i + 1].isspace():
                part = line[start:i + 1].strip()
                if part:
                    out.append(part)
                start = i + 1
        part = line[start:].strip()
        if part:
            out.append(part)
    return out


def prose_rows():
    qrows: list[tuple[str, str]] = []
    srows: list[tuple[str, str]] = []
    rows = [json.loads(line) for line in DORY.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        question = str(row.get("question") or "").strip()
        if not question:
            continue
        gold = [str(x) for x in (row.get("gold") or [])]
        label = _label_question(question, gold)
        qrows.extend([(question, label)] * DORY_REPEAT)
        context = str(row.get("context") or "")
        gold_low = [g.lower() for g in gold if g.strip()]
        for sentence in _sentences(context):
            low = sentence.lower()
            if any(g in low for g in gold_low):
                slabel = _gold_type(gold) or label
                srows.extend([(sentence, slabel)] * SENTENCE_REPEAT)
            else:
                srows.append((sentence, "other"))
    return qrows, srows


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
        "/data/agent-work/grounded_training/prose_v2")
    out.mkdir(parents=True, exist_ok=True)
    source = neural.ARTIFACT_DIR
    for name in ("conflict.npz", "number_tag.npz", "line_role.npz"):
        shutil.copy2(source / name, out / name)

    rng = random.Random(base.SEED)
    qrows, srows = base.type_rows(rng)
    pq, ps = prose_rows()
    qrows.extend(pq)
    srows.extend(ps)
    rng.shuffle(qrows)
    rng.shuffle(srows)
    xq, yq, xs, ys = base.build_type_arrays(qrows, srows)

    base.OUT = out
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest["generator"] = "training/train_grounded_prose.py"
    manifest["models"]["question_type.npz"] = base.train(
        "question_type", xq, yq, hidden=64, labels=list(neural.TYPE_LABELS),
        binary=False, seed=base.SEED + 1)
    manifest["models"]["sentence_type.npz"] = base.train(
        "sentence_type", xs, ys, hidden=64, labels=list(neural.TYPE_LABELS),
        binary=False, seed=base.SEED + 2)
    manifest["prose"] = {
        "source": str(DORY),
        "rows": len(pq) // DORY_REPEAT,
        "question_rows": len(pq),
        "sentence_rows": len(ps),
        "question_repeat": DORY_REPEAT,
        "sentence_repeat": SENTENCE_REPEAT,
        "contains_benchmark_or_bible_text": False,
    }
    manifest["split_policy"] = (
        "synthetic topic/template data plus open Dory-generated grounded prose rows; "
        "deterministic 90/10 split; no benchmark questions, Bible text, or test sets loaded")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "question_rows": len(qrows),
                      "sentence_rows": len(srows), "manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
