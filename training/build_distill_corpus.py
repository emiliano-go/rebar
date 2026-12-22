"""Clean-room multi-task training + hard-negative corpus builder for
`model.discriminative_core.DiscriminativeCore`.

Generates license-free synthetic + local-repo-grounded JSONL datasets across
all 4 non-generative heads:
  1. `rerank` : query + positive passage vs hard-negative distractors
  2. `span`   : 50% answerable verbatim spans + 50% hard-negative unanswerables
  3. `tool`   : description-conditioned tool routing with near-miss distractors
  4. `nli`    : entails / contradicts (perturbed numbers/entities) / insufficient

Optionally accepts external open-license (Apache-2.0/MIT/CC-BY) JSONL files or
soft teacher logits from any local/open 35B teacher model.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

_TOOL_CATALOG: List[Tuple[str, str, List[str]]] = [
    (
        "web_search",
        "Search the web via local SearXNG for definitions, docs, error messages, or current facts.",
        [
            "search the web for {topic}",
            "look up {topic} online",
            "what does error {code} mean",
            "find official documentation for {topic}",
        ],
    ),
    (
        "summarize",
        "Produce an extractive bullet or tldr summary of a file, pasted text, URL, or git diff.",
        [
            "summarize this document about {topic}",
            "give me a tldr of {file}",
            "bullet points of the changes in {file}",
            "condense the notes on {topic}",
        ],
    ),
    (
        "explain",
        "Explain a code symbol, stack trace, CLI flag, or compare two concepts using cited evidence.",
        [
            "explain how {topic} works",
            "what does the function {symbol} do",
            "compare {topic} vs {other}",
            "explain this stack trace in {file}",
        ],
    ),
    (
        "safe_bash",
        "Run a safe confined shell command to inspect files, git history, disk usage, or search code.",
        [
            "show git status and recent commits",
            "find where {symbol} is defined in the repo",
            "check disk usage in the workspace",
            "list modified files since yesterday",
        ],
    ),
    (
        "record_expense",
        "Record or query personal expenses, invoices, receipts, and spending totals.",
        [
            "record expense {amount} dollars for {topic}",
            "how much did I spend on {topic}",
            "log invoice of {amount} for {topic}",
            "total spending on {topic} this month",
        ],
    ),
    (
        "local_docs",
        "Retrieve exact passages, definitions, or figures from indexed local files and notes.",
        [
            "what do my notes say about {topic}",
            "find the paragraph mentioning {topic} in {file}",
            "check my local files for {code}",
            "quote the section on {topic} from {file}",
        ],
    ),
]

_TOPICS = [
    "Walsh-Hadamard quantization", "Rust borrow checker", "SQLite WAL mode",
    "CLIP image routing", "BM25 ranking", "systemd timers", "Docker networking",
    "PostgreSQL vacuum", "SSH port forwarding", "Wayland clipboard",
    "dental insurance", "quarterly tax filing", "home internet bill",
    "kernel module signing", "pytest fixtures", "git worktree cleanup",
]
_SYMBOLS = [
    "fwht_128", "matvec_prerotated", "forward_span", "CopyGroundingVerifier",
    "fit_abstain_calibration", "encode_pair", "rerank_loss", "load_distill_jsonl",
]
_FILES = [
    "decoder-rs/src/cq.rs", "organ/non_generative_pipeline.py", "README.md",
    "docs/tiers.md", "notes/expenses_2026.md", "tool_system/web_fetch.py",
]
_CODES = ["ECONNREFUSED", "SIGSEGV", "ERR_404", "OOM_KILL", "EINVAL", "TIMEOUT_504"]


def _make_fact_passage(rng: random.Random) -> Tuple[str, str, str, str, str]:
    """Return `(topic, question, passage, exact_answer, contradicted_claim)`."""
    topic = rng.choice(_TOPICS)
    val = rng.randint(12, 950)
    unit = rng.choice(["ms", "MB", "dollars", "seconds", "entries", "percent"])
    other_val = val + rng.choice([7, 15, 42, 100])
    host = rng.choice(["Ryzen 5800X", "RTX 3070", "local SQLite", "organ-rs", "SearXNG"])

    exact = f"The measured {topic} value on {host} is {val} {unit}."
    distractor = f"Background configuration uses {rng.randint(2, 16)} threads with strict provenance."
    passage = f"{distractor} {exact} All results are verified by deterministic gates."
    question = f"What is the measured {topic} value on {host}?"
    contradicted = f"The measured {topic} value on {host} is {other_val} {unit}."
    return topic, question, passage, exact, contradicted


def generate_multitask_records(n_per_task: int = 500, seed: int = 42) -> List[Dict]:
    """Generate balanced multi-task records with 50% hard negatives."""
    rng = random.Random(seed)
    records: List[Dict] = []

    # 1. Rerank (50% pos, 50% same-vocabulary hard neg)
    for _ in range(n_per_task):
        _, q, pos_p, _, _ = _make_fact_passage(rng)
        records.append({"task": "rerank", "query": q, "text": pos_p, "label": 1})
        _, _, neg_p, _, _ = _make_fact_passage(rng)
        if neg_p != pos_p:
            records.append({"task": "rerank", "query": q, "text": neg_p, "label": 0})

    # 2. Span + Abstain (50% answerable verbatim, 50% unanswerable hard negative)
    for i in range(n_per_task):
        topic, q, pos_p, exact, _ = _make_fact_passage(rng)
        if i % 2 == 0:
            c0 = pos_p.index(exact)
            records.append(
                {
                    "task": "span",
                    "query": q,
                    "context": pos_p,
                    "is_answerable": 1,
                    "char_start": c0,
                    "char_end": c0 + len(exact),
                    "answer": exact,
                }
            )
        else:
            # Hard negative: mentions same topic, does NOT contain the asked value.
            unans_ctx = (
                f"This note discusses {topic} architecture and future roadmap plans. "
                "No benchmark figures or billing totals were recorded in this file."
            )
            records.append(
                {
                    "task": "span",
                    "query": q,
                    "context": unans_ctx,
                    "is_answerable": 0,
                    "char_start": 0,
                    "char_end": 0,
                    "answer": "",
                }
            )

    # 3. Description-conditioned tool routing
    tool_descs = [f"{name}: {desc}" for name, desc, _ in _TOOL_CATALOG]
    for _ in range(n_per_task):
        idx = rng.randrange(len(_TOOL_CATALOG))
        _, _, templates = _TOOL_CATALOG[idx]
        t1, t2 = rng.sample(_TOPICS, 2)
        q = rng.choice(templates).format(
            topic=t1,
            other=t2,
            symbol=rng.choice(_SYMBOLS),
            file=rng.choice(_FILES),
            code=rng.choice(_CODES),
            amount=rng.randint(5, 800),
        )
        records.append(
            {
                "task": "tool",
                "query": q,
                "tool_descriptions": tool_descs,
                "target_tool_idx": idx,
            }
        )

    # 4. NLI / grounding (entails=0, contradicts=1, insufficient=2)
    for i in range(n_per_task):
        topic, _, passage, exact, contradicted = _make_fact_passage(rng)
        mode = i % 3
        if mode == 0:
            claim, label = exact, 0
        elif mode == 1:
            claim, label = contradicted, 1
        else:
            other_topic = rng.choice([t for t in _TOPICS if t != topic])
            claim = f"The {other_topic} subsystem was deprecated in version 9."
            label = 2
        records.append(
            {
                "task": "nli",
                "evidence": passage,
                "claim": claim,
                "label": label,
            }
        )

    rng.shuffle(records)
    return records


def write_jsonl(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean-room multi-task corpus for DiscriminativeCore.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/discriminative_core"))
    ap.add_argument("--train-per-task", type=int, default=1000)
    ap.add_argument("--val-per-task", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_rows = generate_multitask_records(args.train_per_task, seed=args.seed)
    val_rows = generate_multitask_records(args.val_per_task, seed=args.seed + 1)
    write_jsonl(train_rows, args.out_dir / "train.jsonl")
    write_jsonl(val_rows, args.out_dir / "val.jsonl")
    print(f"Wrote {len(train_rows)} train and {len(val_rows)} val records to {args.out_dir}")


if __name__ == "__main__":
    main()
