"""Relevance triage over harvested arXiv metadata.

Scores each record against the super-gap-model-learning themes and writes
data/triage.tsv with a theme tag and score. Prints the top N as compact
snippets for reading. No network.
"""
import argparse
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

THEMES = {
    "selfplay": r"self-play|self play|expert iteration|self-improv|self reward|self-train|iterated",
    "curriculum": r"curriculum|difficulty|synthetic (data|corpus|task|reasoning|instruction)|data generation|generated data|task generation",
    "distill": r"distill|teacher|student model",
    "rl": r"reinforcement learning|rlvr|grpo|policy gradient|verifiable reward|reward model",
    "memory": r"engram|n-gram|associative memory|memory layer|product.key|fast weight|test-time training|lookup table|memor",
    "dynamic": r"dynamic (compute|depth)|mixture.of.depths|adaptive comput|early exit|halting|conditional comput|compute budget",
    "copy": r"copy|pointer|induction head|retrieval head|verbatim",
    "data": r"data (prun|dedup|select|mix|quality|filter|curricul)|scaling law|token budget",
    "tiny": r"small (language )?model|tiny|sub-1b|3m|edge|on.device|mobile|microcontroller|parameter budget",
    "arch": r"hyper.connection|residual|normaliz|architecture|attention variant|recurrent|loop",
    "objective": r"objective|loss|multi.token|next.token|masked|denois|diffusion|contrastive",
    "organ": r"grammar|constrained|schema|tool call|interpreter|executor|program of thought|symbolic",
}
WEIGHTS = {"selfplay": 3, "curriculum": 3, "distill": 2, "memory": 3, "dynamic": 2,
          "objective": 2, "organ": 3, "copy": 2, "data": 2, "tiny": 1, "arch": 1, "rl": 1}


def score(p):
    text = (p["title"] + " " + p["abstract"]).lower()
    tags, s = [], 0
    for t, pat in THEMES.items():
        if re.search(pat, text):
            tags.append(t)
            s += WEIGHTS[t]
    return s, tags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=60)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--words", type=int, default=45)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--papers", default=os.path.join(DATA, "papers.json"))
    args = ap.parse_args()
    papers = json.load(open(args.papers))
    rows = []
    for p in papers:
        s, tags = score(p)
        if s:
            rows.append((s, tags, p))
    rows.sort(key=lambda r: (-r[0], r[2]["published"]))
    if args.write:
        with open(os.path.join(DATA, "triage.tsv"), "w") as f:
            for s, tags, p in rows:
                f.write("%d\t%s\t%s\t%s\t%s\n" % (s, ",".join(tags), p["id"], p["published"], p["title"]))
    for s, tags, p in rows[args.offset:args.offset + args.top]:
        abstract = " ".join(p["abstract"].split()[:args.words])
        print("[%2d] %s %s %s\n    %s" % (s, p["id"], p["published"][:7], ",".join(tags), p["title"][:120]))
        print("    " + abstract + "\n")


if __name__ == "__main__":
    main()
