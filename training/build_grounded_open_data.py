#!/usr/bin/env python3
"""Build open-domain grounded-QA data with gold spans and domain-held-out splits.

No Bible/benchmark text or questions are read. Sources are deterministic open
domain templates, the open Dory grounded rows, and public-domain prose sentences
loaded only as unlabeled distractor/negative text.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SEED = 20261229
DORY = Path("/data/agent-work/open_mt/natural_dev/dory/grounded_calib.jsonl")
CORPUS = Path("/data/agent-work/open_grounded_corpus")

PEOPLE = [
    "Marta", "Ana", "Luis", "Priya", "Daniel", "Helen", "Omar", "Sofia",
    "Moses", "Eleanor", "Arthur", "Beatrice", "Clara", "Edwin", "Florence",
    "George", "Hannah", "Isaac", "Julia", "Kenneth", "Lydia", "Martin",
]
PLACES = [
    "Porto", "Lisbon", "Madrid", "Paris", "London", "Boston", "Austin",
    "Harbor", "Valley", "Riverside", "Northfield", "Westbridge", "Easton",
]
DEVICES = [
    "drill press", "water pump", "boiler", "generator", "conveyor", "valve",
    "compressor", "furnace", "turbine", "pump", "sensor", "lathe",
]
MATERIALS = ["lubricant", "coolant", "fuel", "sealant", "solvent", "oil", "grease"]
UNITS = ["litres", "gallons", "millilitres", "kilograms", "grams", "metres", "feet"]
TIME_UNITS = ["days", "weeks", "months", "hours", "minutes"]
MONTHS = [
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
]
ACTIONS = [
    "inspect the seal and tighten the housing", "drain the tank and flush the line",
    "test the pressure and record the reading", "replace the gasket and lubricate the shaft",
    "shut the intake valve and notify the supervisor",
]
DEFS = [
    ("warranty", "a written promise to repair a covered defect"),
    ("depreciation", "the gradual loss of an asset's value over time"),
    ("retention", "the continued possession of records for a required period"),
    ("indemnity", "protection against loss or damage from a specified event"),
    ("diligence", "careful and persistent attention to a duty"),
]
VERBS = ["maintain", "inspect", "replace", "repair", "calibrate", "transport", "examine"]
OBJECTS = ["ledger", "compass", "lantern", "package", "letter", "camera", "toolbox"]
YEARS = [1842, 1877, 1891, 1904, 1918, 1926, 1953, 1978]
COUNTS = ["three", "five", "seven", "eight", "ten", "twelve", "fifteen", "twenty"]


def _add_span(context: str, text: str) -> dict | None:
    start = context.find(text)
    if start < 0:
        return None
    return {"text": text, "start": start, "end": start + len(text)}


def _row(question, context, span, answer_type, domain, split, source="synthetic"):
    row = {
        "question": question,
        "context": context,
        "gold_spans": [],
        "answer_type": answer_type,
        "domain": domain,
        "split": split,
        "source": source,
    }
    if span:
        found = _add_span(context, span)
        if found:
            row["gold_spans"].append(found)
    return row


def _manual(rng, split, n):
    out = []
    for _ in range(n):
        p = rng.choice(PEOPLE)
        d = rng.choice(DEVICES)
        place = rng.choice(PLACES)
        material = rng.choice(MATERIALS)
        amount = f"{rng.choice([2, 3, 4, 5, 6, 8, 11, 15])} {rng.choice(UNITS)}"
        interval = f"{rng.choice([2, 3, 5, 7, 10, 14])} {rng.choice(TIME_UNITS)}"
        month = rng.choice(MONTHS)
        day = rng.choice([3, 5, 9, 12, 18, 21, 27])
        year = rng.choice([1998, 2004, 2011, 2015, 2019, 2022])
        action = rng.choice(ACTIONS)
        defect = rng.choice(["seal", "valve", "gasket", "sensor", "bearing"])
        context = (
            f"{p} is responsible for maintaining the {d} at the {place} facility. "
            f"The {d} requires {amount} of {material} every {interval}. "
            f"The {d} was installed on {month} {day}, {year}. "
            f"Before replacing the {defect}, {action}."
        )
        facts = [
            (f"Who is responsible for maintaining the {d}?", p, "person"),
            (f"Where is the {d} maintained?", place, "place"),
            (f"How much {material} does the {d} require?", amount, "count"),
            (f"How often does the {d} require {material}?", interval, "time"),
            (f"When was the {d} installed?", f"{month} {day}, {year}", "date"),
            (f"What must be done before replacing the {defect}?", action, "action"),
            (f"What does the {d} require every {interval}?", amount, "count"),
        ]
        for q, span, typ in rng.sample(facts, k=min(len(facts), 5)):
            out.append(_row(q, context, span, typ, "manual", split))
    return out


def _legal(rng, split, n):
    out = []
    for _ in range(n):
        p = rng.choice(PEOPLE)
        section = rng.choice([4, 7, 12, 18, 23, 31, 44, 57])
        days = rng.choice([5, 7, 10, 14, 21, 30])
        action = rng.choice([
            "submit the signed notice", "produce the requested records",
            "notify the affected party", "file the amended report",
            "preserve the relevant documents",
        ])
        doc = rng.choice(["application", "notice", "report", "claim", "record"])
        place = rng.choice(PLACES)
        context = (
            f"Section {section} provides that {p} must {action} within {days} days "
            f"after receiving the {doc}. The obligation applies at the {place} office. "
            f"A late {doc} may be rejected under Section {section + 1}."
        )
        facts = [
            (f"Who must {action}?", p, "person"),
            (f"What must {p} do after receiving the {doc}?", action, "action"),
            (f"How many days does {p} have to {action}?", f"{days} days", "time"),
            (f"Where does the obligation apply?", f"{place} office", "place"),
            (f"Which section provides this requirement?", f"Section {section}", "count"),
        ]
        for q, span, typ in rng.sample(facts, k=min(len(facts), 4)):
            out.append(_row(q, context, span, typ, "legal", split))
    return out


def _literature(rng, split, n):
    out = []
    for _ in range(n):
        p = rng.choice(PEOPLE)
        p2 = rng.choice([x for x in PEOPLE if x != p])
        origin = rng.choice(PLACES)
        dest = rng.choice([x for x in PLACES if x != origin])
        obj = rng.choice(OBJECTS)
        year = rng.choice(YEARS)
        month = rng.choice(MONTHS)
        count = rng.choice(COUNTS)
        context = (
            f"In {month} of {year}, {p} departed from {origin} and traveled to {dest}. "
            f"{p} carried a {obj} and {count} sealed letters for {p2}. "
            f"After {count} days on the road, {p} met {p2} near the {dest} bridge."
        )
        facts = [
            (f"Who traveled to {dest} in {year}?", p, "person"),
            (f"Where did {p} travel after leaving {origin}?", dest, "place"),
            (f"When did {p} depart from {origin}?", f"{month} of {year}", "date"),
            (f"What did {p} carry?", f"a {obj}", "other"),
            (f"How many sealed letters did {p} carry?", f"{count} sealed letters", "count"),
            (f"Who did {p} meet near the bridge?", p2, "person"),
        ]
        for q, span, typ in rng.sample(facts, k=min(len(facts), 5)):
            out.append(_row(q, context, span, typ, "literature", split))
    return out


def _archaic(rng, split, n):
    out = []
    for _ in range(n):
        p = rng.choice(PEOPLE)
        place = rng.choice(PLACES)
        verb = rng.choice(VERBS)
        obj = rng.choice(OBJECTS)
        year = rng.choice(YEARS)
        count = rng.choice(COUNTS)
        context = (
            f"In the year {year}, {p} did journey unto {place} with a {obj}. "
            f"There {p} did {verb} the {obj} and did tarry {count} days. "
            f"A certain {p} spake unto the keepers of {place}, saying, "
            f"Behold, the {obj} hath been kept in the house of {p}."
        )
        facts = [
            (f"Who did journey unto {place}?", p, "person"),
            (f"Whither did {p} journey?", place, "place"),
            (f"In what year did {p} journey?", str(year), "date"),
            (f"What did {p} carry?", f"a {obj}", "other"),
            (f"How many days did {p} tarry?", f"{count} days", "time"),
            (f"Who hath kept the {obj}?", p, "person"),
        ]
        for q, span, typ in rng.sample(facts, k=min(len(facts), 5)):
            out.append(_row(q, context, span, typ, "archaic", split))
    return out


def _definitions(rng, split, n):
    out = []
    for _ in range(n):
        term, definition = rng.choice(DEFS)
        p = rng.choice(PEOPLE)
        place = rng.choice(PLACES)
        context = (
            f"In the {place} handbook, {p} explains that {term} means {definition}. "
            f"The handbook gives {term} as an example for new staff. "
            f"According to {p}, {term} should be documented in the register."
        )
        facts = [
            (f"What is the definition of {term}?", definition, "definition"),
            (f"What does {term} mean?", definition, "definition"),
            (f"Who explains {term}?", p, "person"),
            (f"Where is the handbook kept?", place, "place"),
        ]
        for q, span, typ in rng.sample(facts, k=len(facts)):
            out.append(_row(q, context, span, typ, "definition", split))
    return out


def _unanswerable(rng, split, n):
    out = []
    for _ in range(n):
        p = rng.choice(PEOPLE)
        place = rng.choice(PLACES)
        d = rng.choice(DEVICES)
        context = (
            f"The {d} is kept at the {place} workshop. "
            f"{p} signed the inspection sheet on {rng.choice(MONTHS)} {rng.choice([4, 9, 17])}. "
            f"The workshop follows a routine maintenance schedule."
        )
        q = rng.choice([
            f"What is the annual budget of the {place} workshop?",
            f"Who manufactures the {d}?",
            f"How many employees work at the {place} workshop?",
            f"What color is the {d}?",
            f"What is the serial number of the {d}?",
        ])
        out.append(_row(q, context, None, "unanswerable", "manual", split))
    return out


def _dory_rows():
    out = []
    if not DORY.exists():
        return out
    rows = [json.loads(line) for line in DORY.read_text().splitlines() if line.strip()]
    for i, row in enumerate(rows):
        gold = [str(x) for x in (row.get("gold") or []) if str(x).strip()]
        split = "train" if i % 4 else "calib"
        r = {
            "question": str(row.get("question") or ""),
            "context": str(row.get("context") or ""),
            "gold_spans": [],
            "answer_type": "unanswerable" if not gold else "other",
            "domain": "dory",
            "split": split,
            "source": "dory_open",
        }
        for g in gold:
            found = _add_span(r["context"], g)
            if found:
                r["gold_spans"].append(found)
        out.append(r)
    return out


def _prose_sentences(corpus: Path) -> list[dict]:
    out = []
    if not corpus.exists():
        return out
    for path in sorted(corpus.glob("*/*.txt")):
        domain = path.parent.name
        text = path.read_text(encoding="utf-8", errors="ignore")
        start = text.find("*** START OF")
        if start >= 0:
            text = text[text.find("\n", start) + 1:]
        end = text.find("*** END OF")
        if end >= 0:
            text = text[:end]
        count = 0
        buf: list[str] = []
        chunks: list[str] = []
        for line in text.splitlines():
            line = " ".join(line.split())
            if not line:
                if buf:
                    chunks.append(" ".join(buf))
                    buf = []
                continue
            buf.append(line)
            if len(" ".join(buf)) >= 140:
                chunks.append(" ".join(buf))
                buf = []
            if len(chunks) >= 400:
                break
        if buf and len(chunks) < 400:
            chunks.append(" ".join(buf))
        stop = False
        for chunk in chunks:
            # Sampled sentence-like segments from the joined paragraph.
            for sent in chunk.replace("?", ".").replace("!", ".").split("."):
                sent = sent.strip()
                if 60 <= len(sent) <= 360:
                    out.append({"text": sent + ".", "domain": domain})
                    count += 1
                    if count >= 120:
                        stop = True
                        break
            if stop:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/data/agent-work/grounded_training/open_data_v2.jsonl"))
    ap.add_argument("--prose-out", type=Path, default=None)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    ap.add_argument("--n", type=int, default=350)
    args = ap.parse_args()
    rng = random.Random(SEED)
    rows = []
    for split, n in (("train", args.n), ("calib", max(80, args.n // 3))):
        rows.extend(_manual(rng, split, n))
        rows.extend(_literature(rng, split, n))
        rows.extend(_archaic(rng, split, max(120, n // 2)))
        rows.extend(_definitions(rng, split, max(60, n // 4)))
        rows.extend(_unanswerable(rng, split, max(40, n // 6)))
    # Domain-held-out legal rows (never used for fitting).
    rows.extend(_legal(rng, "holdout", args.n))
    rows.extend(_dory_rows())
    rng.shuffle(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts = {}
    for row in rows:
        counts[(row["split"], row["domain"])] = counts.get((row["split"], row["domain"]), 0) + 1
    print("rows", len(rows), "counts", {f"{k[0]}:{k[1]}": v for k, v in sorted(counts.items())})
    prose_path = args.prose_out or args.out.with_name("open_prose_sentences.jsonl")
    prose = _prose_sentences(args.corpus)
    with prose_path.open("w", encoding="utf-8") as fh:
        for row in prose:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("prose_sentences", len(prose), "->", prose_path)


if __name__ == "__main__":
    main()
