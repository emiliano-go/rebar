#!/usr/bin/env python3
"""Score and triage harvested arXiv metadata into a compact reading list.

Reads data/papers.json, scores title+abstract against the research themes,
prints compact groups (id, date, title) and writes data/triage.json with the
ranked candidates.
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

THEMES = {
    "byte": ["byte-level", "byte level", "tokenizer-free", "token-free", "utf-8", "byte embedding", "subword", "tokenization"],
    "small": ["small language model", "tiny", "sub-1b", "sub-100m", "compact model", "edge", "on-device", "million parameters"],
    "moe": ["mixture of experts", "mixture-of-experts", "moe", "router", "expert", "sparsely gated", "top-k"],
    "attn": ["attention", "linear attention", "sparse attention", "sliding window", "gated attention", "flash", "kernel"],
    "ssm": ["state space", "recurrent", "mamba", "rwkv", "linear recurrence", "hybrid"],
    "pos": ["positional", "rotary", "rope", "alibi", "length generalization", "extrapolation", "no positional"],
    "distill": ["distillation", "teacher", "student", "self-distillation", "on-policy distillation"],
    "quant": ["quantization", "int4", "int8", "ternary", "low-bit", "bitnet", "pruning", "sparsity"],
    "long": ["long context", "long-context", "context length", "million tokens"],
    "data": ["curriculum", "data mixture", "data ordering", "synthetic data", "deduplication", "quality filtering", "scaling law"],
    "speed": ["speculative", "efficiency", "throughput", "latency", "cache", "kv cache", "inference"],
    "tie": ["weight tying", "parameter sharing", "low-rank", "lora", "factoriz", "hyper-connections", "recurrence of layers"],
    "arch": ["architecture", "normalization", "rmsnorm", "residual", "gating", "depth", "width", "sandwich", "parallel layers"],
    "mech": ["induction head", "in-context learning", "circuit", "interpretab", "mechanistic", "grokking"],
    "ngram": ["n-gram", "ngram", "engram", "retrieval", "knn", "memor"],
    "train": ["training", "optimizer", "learning rate", "muon", "schedule", "warmup", "regulariz"],
}

WEIGHT = {k: 1.0 for k in THEMES}
WEIGHT.update({"byte": 3.0, "small": 2.5, "moe": 2.0, "arch": 1.5, "train": 1.5, "pos": 1.5, "attn": 1.5, "ssm": 1.5})


def themes_of(rec):
    text = (rec["title"] + " " + rec["abstract"]).lower()
    hits = []
    for name, kws in THEMES.items():
        if any(k in text for k in kws):
            hits.append(name)
    return hits


def score(rec):
    text = (rec["title"] + " " + rec["abstract"]).lower()
    s = 0.0
    for name, kws in THEMES.items():
        n = sum(1 for k in kws if k in text)
        s += WEIGHT[name] * min(n, 3)
    if rec["primary"].startswith(("cs.CL", "cs.LG", "cs.AI", "cs.NE")):
        s += 1.0
    if re.search(r"\b(transformer|language model|llm)\b", text):
        s += 1.0
    return s


def main():
    with open(os.path.join(DATA, "papers.json")) as fh:
        papers = json.load(fh)
    for p in papers:
        p["score"] = score(p)
        p["themes"] = themes_of(p)
    ranked = sorted(papers, key=lambda r: (-r["score"], r["published"]))
    with open(os.path.join(DATA, "triage.json"), "w") as fh:
        json.dump(ranked, fh)
    print(f"{len(ranked)} papers; printing top 320 compactly\n")
    for i, r in enumerate(ranked[:320]):
        print(f"{i:3d} {r['id']:14s} {r['published']} {r['score']:5.1f} {','.join(r['themes'])[:38]:38s} {r['title'][:100]}")


if __name__ == "__main__":
    main()
