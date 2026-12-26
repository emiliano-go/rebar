#!/usr/bin/env python3
"""Build next-subquestion training data for the open-web planner.

Sources are only open HotpotQA teacher chains, the synthetic subagent file if
present, and programmatic synthetic nested-question templates.  No BFCL row is
read.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
from typing import Any, Dict, List


def load_json_rows(pattern: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("rows") or []
        rows.extend(data)
    return rows


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    if not os.path.isfile(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


FIRST = [
    "Maya", "Daniel", "Amina", "Lucas", "Sofia", "Ethan", "Priya", "Noah",
    "Elena", "Omar", "Clara", "Mateo", "Nadia", "Jonas", "Leila", "Hugo",
    "Iris", "Samir", "Tessa", "Victor", "Nora", "Felix", "Anika", "Rafael",
]
LAST = [
    "Okafor", "Bennett", "Haddad", "Kim", "Silva", "Mensah", "Novak",
    "Reyes", "Fischer", "Lopez", "Patel", "Turner", "Brooks", "Hughes",
    "Ali", "Sato", "Duarte", "Khan", "Martin", "Nolan", "Weber", "Chen",
]
ORG_STEMS = [
    "Northstar", "Helix", "Cobalt", "Aurora", "Meridian", "Verdant",
    "Summit", "Orchid", "Redwood", "Delta", "Harbor", "Quartz",
]
ORG_TYPES = ["Therapeutics", "Motors", "Media", "Labs", "University",
             "Airlines", "Foods", "Energy"]
DRUGS = [
    "Valcorin", "Nexavol", "Lumafex", "Cortiva", "Tradone", "Selvira",
    "Marvex", "Velora", "Orbaxin", "Zentra",
]
DRUG_DESCS = [
    "breakthrough of the year in science in 2024",
    "the most promising new treatment for resistant infections in 2024",
    "the first disease-modifying therapy approved in 2024",
    "the landmark drug discovery of 2024",
]
MOVIES = [
    "Blue Horizon", "The Last Lantern", "Paper Kingdoms", "Silver Harbor",
    "Northbound", "The Quiet Atlas", "Glass Orchard", "Midnight Relay",
]
MOVIE_DESCS = [
    "highest-grossing movie of 2024",
    "best-reviewed animated film of 2024",
    "top-grossing adventure film of 2024",
    "most successful family movie of 2024",
]
CITIES = [
    "Larkspur", "Meerhold", "Valsen", "Brindle", "Alderport", "Kestrel",
    "Marrow Bay", "Tamsin",
]
RECORDS = [
    "most words on a postage stamp",
    "largest mosaic made of coins",
    "longest chain of paper lanterns",
    "most signatures on a single postcard",
]
UNIVERSITIES = [
    "Calder University", "Lakeside College", "St. Rowan University",
    "Westmere Institute", "Harrowgate College", "Pinehurst University",
]
YEARS = ["1992", "1987", "2003", "1976", "2011", "1999", "1984", "2008"]
EV_DESCS = [
    "best-selling electric vehicle in 2024",
    "most popular electric car in 2024",
    "top-selling electric vehicle worldwide in 2024",
]
COMPANY_DESCS = [
    "Chinese company that released a low-cost large language model in 2025",
    "European automaker that led electric vehicle sales in 2024",
    "American technology company that launched a social platform in 2024",
    "Japanese electronics company that introduced a new chip in 2024",
]


def _name(rng: random.Random) -> str:
    return rng.choice(FIRST) + " " + rng.choice(LAST)


def _org(rng: random.Random) -> str:
    return rng.choice(ORG_STEMS) + " " + rng.choice(ORG_TYPES)


def templates(rng: random.Random, n: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i in range(n):
        kind = i % 5
        drug = rng.choice(DRUGS)
        drug_desc = rng.choice(DRUG_DESCS)
        company = _org(rng)
        ceo = _name(rng)
        uni = rng.choice(UNIVERSITIES)
        if kind == 0:
            q = ("Where did the CEO of the company that developed the drug "
                 "recognized as the %s complete their undergraduate studies?"
                 % drug_desc)
            subqs = [
                "What is the drug recognized as the %s?" % drug_desc,
                "Which company developed %s?" % drug,
                "Who is the CEO of %s?" % company,
                "Where did %s complete their undergraduate studies?" % ceo,
            ]
            answers = [drug, company, ceo, uni]
        elif kind == 1:
            movie = rng.choice(MOVIES)
            movie_desc = rng.choice(MOVIE_DESCS)
            director = _name(rng)
            q = ("What year was the company where the director of the %s "
                 "first started working launched?" % movie_desc)
            subqs = [
                "What is the %s?" % movie_desc,
                "Who is the director of %s?" % movie,
                "Where did %s first start working?" % director,
                "What year was %s launched?" % company,
            ]
            answers = [movie, director, company, rng.choice(YEARS)]
        elif kind == 2:
            city = rng.choice(CITIES)
            record = rng.choice(RECORDS)
            mayor = _name(rng)
            q = ("Which university did the mayor attend in the city where "
                 "the %s was set in 2024?" % record)
            subqs = [
                "What is the city where the %s was set in 2024?" % record,
                "Who is the mayor of %s?" % city,
                "Which university did %s attend?" % mayor,
            ]
            answers = [city, mayor, uni]
        elif kind == 3:
            ev = rng.choice(EV_DESCS)
            cfo = _name(rng)
            q = ("Where did the chief financial officer of the company that "
                 "produced the %s receive his/her bachelor's degree?" % ev)
            subqs = [
                "What is the %s?" % ev,
                "Which company produces %s?" % ev,
                "Who is the chief financial officer of %s?" % company,
                "Where did %s receive his/her bachelor's degree?" % cfo,
            ]
            answers = [ev, company, cfo, uni]
        else:
            company_desc = rng.choice(COMPANY_DESCS)
            q = ("In which year was the university founded that was attended "
                 "by the CEO of the %s?" % company_desc)
            subqs = [
                "Which company is the %s?" % company_desc,
                "Who is the CEO of %s?" % company,
                "Which university did %s attend?" % ceo,
                "In which year was %s founded?" % uni,
            ]
            answers = [company, ceo, uni, rng.choice(YEARS)]
        out.append({
            "id": "tpl_%04d" % i,
            "question": q,
            "subquestions": subqs,
            "intermediate": answers[:-1],
            "final_answer": answers[-1],
            "synthetic": True,
            "source": "template",
        })
    return out


def chain_examples(chain: Dict[str, Any], chain_id: str):
    subqs = [str(s) for s in (chain.get("subquestions") or [])]
    interm = [str(a) for a in (chain.get("intermediate") or [])]
    final = str(chain.get("final_answer") or "")
    q = str(chain.get("question") or "")
    if not q or not subqs:
        return []
    out = []
    for hop, subq in enumerate(subqs):
        prev = interm[:hop]
        inp = "question: %s || resolved: %s" % (
            q, "; ".join(prev) if prev else "none")
        out.append({
            "chain_id": chain_id,
            "hop": hop,
            "input": inp,
            "target": subq,
        })
    if final and subqs:
        resolved = interm[:len(subqs) - 1] + [final]
        inp = "question: %s || resolved: %s" % (q, "; ".join(resolved))
        out.append({
            "chain_id": chain_id,
            "hop": len(subqs),
            "input": inp,
            "target": "<DONE>",
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--teacher",
        default="bench/web_rerun/teacher_open_dev_*.json")
    ap.add_argument(
        "--extra-teacher",
        default="bench/web_rerun/teacher_open_dev2_*.json")
    ap.add_argument(
        "--subagent",
        default="data/open_plan/synthetic_object_relative_subagent.jsonl")
    ap.add_argument("--synthetic", type=int, default=400)
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--out", default="data/open_plan/planner_train.jsonl")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    chains: List[Dict[str, Any]] = []
    for row in load_json_rows(args.teacher) + load_json_rows(args.extra_teacher):
        chains.append({
            "id": "open_%s_%s" % (row.get("index"), row.get("id")),
            "question": row.get("question"),
            "subquestions": row.get("subquestions") or [],
            "intermediate": row.get("intermediate") or [],
            "final_answer": row.get("final_answer") or "",
            "synthetic": False,
            "source": "open_teacher",
        })
    chains.extend(load_jsonl(args.subagent))
    chains.extend(templates(rng, args.synthetic))
    examples: List[Dict[str, Any]] = []
    for i, chain in enumerate(chains):
        cid = str(chain.get("id") or ("chain_%04d" % i))
        examples.extend(chain_examples(chain, cid))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print("WROTE %s chains=%d examples=%d (teacher=%d subagent=%d template=%d)"
          % (args.out, len(chains), len(examples),
             sum(1 for c in chains if c.get("source") == "open_teacher"),
             sum(1 for c in chains if c.get("source") == "subagent"),
             sum(1 for c in chains if c.get("source") == "template")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
