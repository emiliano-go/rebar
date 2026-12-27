#!/usr/bin/env python3
"""Build state-conditioned query-rewriter training data from MuSiQue chains.

Open data only (MuSiQue decompositions); no BFCL content.  Each example is
one looped-search step: state = (original question, hop index, previous
queries, resolved answers, one evidence sentence per completed hop) and the
target is the next natural-language search query with #k placeholders
substituted by resolved answers.

No <DONE> target: the runtime stops by attempting the original question over
the accumulated pool after every hop (reader-confidence stop gate), so the
rewriter only ever needs to propose the next query.  A DONE target at a high
rate measurably hurt the previous planner (0% vs 10% on dev rows 20-39).
"""
from __future__ import annotations

import argparse
import json
import random
import re
from typing import Any, Dict, List

SUB_RE = re.compile(r"#(\d+)")

RELATION_TEMPLATES = {
    "father": "Who is the father of {X}?",
    "mother": "Who is the mother of {X}?",
    "spouse": "Who is the spouse of {X}?",
    "child": "Who is the child of {X}?",
    "employer": "Who employs {X}?",
    "educated at": "Where was {X} educated?",
    "member of": "What organization is {X} a member of?",
    "country": "In which country is {X} located?",
    "country of citizenship": "What is the citizenship of {X}?",
    "place of birth": "Where was {X} born?",
    "place of death": "Where did {X} die?",
    "founded": "When was {X} founded?",
    "inception": "When was {X} created?",
    "owned by": "Who owns {X}?",
    "distributed by": "Which company distributed {X}?",
    "record label": "What is the record label of {X}?",
    "publisher": "Who is the publisher of {X}?",
    "author": "Who is the author of {X}?",
    "director": "Who is the director of {X}?",
    "composer": "Who is the composer of {X}?",
    "producer": "Who is the producer of {X}?",
    "lyrics by": "Who wrote the lyrics of {X}?",
    "instrument": "What instrument does {X} play?",
    "instance of": "What type of thing is {X}?",
    "languages spoken, written or signed": "What language does {X} speak?",
    "located in the administrative territorial entity":
        "Where is {X} located?",
    "field of work": "What field does {X} work in?",
    "family": "What family does {X} belong to?",
    "conflict": "What conflict did {X} participate in?",
    "manufacturer": "Which company manufactures {X}?",
    "mouth of the watercourse": "Where is the mouth of {X}?",
}


def rel_question(head: str, relation: str) -> str:
    template = RELATION_TEMPLATES.get(relation.strip().lower())
    if template:
        return template.format(X=head.strip())
    return "What is the %s of %s?" % (relation.strip(), head.strip())


def substitute(text: str, resolved: List[str]) -> str:
    def rep(match: "re.Match[str]") -> str:
        k = int(match.group(1))
        if 0 < k <= len(resolved):
            return resolved[k - 1]
        return match.group(0)
    return SUB_RE.sub(rep, text)


def hop_query(dec: Dict[str, Any], index: int,
              resolved: List[str]) -> str:
    raw = str(dec.get("question") or "").strip()
    # Substitute #k answer references first, then convert any ">> relation"
    # meta-question (first hop heads are literal entities; later hops are
    # "#1 >> relation") into a natural query.
    raw = substitute(raw, resolved)
    if ">>" in raw:
        head, relation = raw.split(">>", 1)
        return rel_question(head, relation)
    return raw


def evidence_sentence(paragraphs: List[Dict[str, Any]],
                      support_idx: Any, answer: str) -> str:
    """First supporting-paragraph sentence containing the hop answer."""
    try:
        idx = int(support_idx)
    except (TypeError, ValueError):
        return ""
    if not isinstance(paragraphs, list) or not (0 <= idx < len(paragraphs)):
        return ""
    text = str(paragraphs[idx].get("paragraph_text") or "")
    sent = ""
    for candidate in re.split(r"(?<=[.!?])\s+", text):
        candidate = candidate.strip()
        if not candidate:
            continue
        if not sent:
            sent = candidate
        if answer and answer.lower() in candidate.lower():
            return candidate[:240]
    return sent[:240] if sent else ""


def build_input(question: str, hop: int, queries: List[str],
                answers: List[str], evidences: List[str]) -> str:
    return (
        "question: %s || hop: %d || queries: %s || resolved: %s "
        "|| evidence: %s" % (
            question.strip(),
            hop,
            " | ".join(queries) or "none",
            " | ".join(answers) or "none",
            " || ".join(evidences) or "none",
        ))


def chain_examples(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    dec = row.get("question_decomposition") or []
    if len(dec) < 2:
        return []
    answers = [str((h.get("answer") or "")).strip() for h in dec]
    if not all(answers):
        return []
    question = str(row.get("question") or "").strip()
    if not question:
        return []
    paragraphs = row.get("paragraphs") or []
    if isinstance(paragraphs, str):
        try:
            paragraphs = json.loads(paragraphs)
        except Exception:
            paragraphs = []
    out: List[Dict[str, Any]] = []
    queries: List[str] = []
    evidences: List[str] = []
    for i, step in enumerate(dec):
        resolved = answers[:i]
        target = hop_query(step, i, resolved)
        if not target:
            continue
        out.append({
            "chain_id": row.get("id"),
            "hop": i + 1,
            "input": build_input(question, i + 1, queries, resolved,
                                 evidences),
            "target": target,
        })
        queries.append(target)
        evidences.append(evidence_sentence(
            paragraphs, step.get("paragraph_support_idx"), answers[i]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/open_musique/chains_train.jsonl")
    ap.add_argument("--out",
                    default="data/open_plan/rewriter_train.jsonl")
    ap.add_argument("--max-examples", type=int, default=15000)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    args = ap.parse_args()
    rng = random.Random(31)
    chains = []
    with open(args.data) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("answerable") is not True:
                continue
            ex = chain_examples(row)
            if ex:
                chains.append(ex)
    rng.shuffle(chains)
    n_val = max(1, int(len(chains) * args.val_fraction))
    val_chains = chains[:n_val]
    train_chains = chains[n_val:]
    n_train = 0
    n_val = 0
    with open(args.out, "w") as f:
        for ex in train_chains:
            for item in ex:
                if n_train >= args.max_examples:
                    break
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                n_train += 1
            if n_train >= args.max_examples:
                break
    with open(args.out.replace(".jsonl", "_val.jsonl"), "w") as f:
        for ex in val_chains:
            for item in ex:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                n_val += 1
    print("WROTE %s chains=%d train=%d val=%d" % (
        args.out, len(chains), n_train, n_val))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())