"""Generate papers-read.md for the super-gap-model-learning scan.

Depth is derived from what actually happened in this scan:
  full     - the 28 full-text digests read from the prior byte/architecture corpus
  targeted - abstracts read with a specific question in mind
  scan     - the ranked 200-abstract scan (data/scan200.txt)
  metadata - harvested and triaged by title/date/category only
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "..", "..", "findings", "2026-12", "super-gap-model-learning",
                   "papers-read.md")

FULL = """1701.06538 2602.01007 2603.03583 2604.07466 2604.21999 2604.27263 2605.09630
2606.07414 2607.02800 2608.06398 2608.11805 2608.15454 2608.16671 2608.27658 2608.31067
2609.00463 2609.29397 2610.05978 2610.12495 2610.22796 2610.39223 2611.03998 2611.13607
2612.00773 2612.11533 2612.13575 2612.21548 2612.24932 2612.26243 2612.28608""".split()

TARGETED = """2609.29397 2608.31067 2612.13575 2611.37471 2610.31125 2612.24932 2609.30063
2609.00768 2612.14114 2612.10086 2612.17319 2611.39489 2604.07466 2602.01007 2612.10980
2612.26865 2612.28608 2612.21548 2604.21999 2610.22796 2611.03998 2612.11533 2609.00463
2605.09630 2610.05978 2608.15454 2610.24766 2612.25962 2601.07372 2612.28930 2612.27703
2612.04560 2612.11363 2607.02869 2604.06298 2612.00773 2612.21533 2611.32782 2610.39223
2611.40623 2608.16671 2606.07414 2608.06398 2612.26243 2608.11805 2611.13607 2604.27263
2612.02025 2612.19518 2611.05255 2610.12495""".split()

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


def themes(p):
    t = (p["title"] + " " + p["abstract"]).lower()
    return [k for k, pat in THEMES.items() if re.search(pat, t)]


def load():
    papers = {}
    for name in ("old_papers.json", "papers.json"):
        path = os.path.join(DATA, name)
        if os.path.exists(path):
            for p in json.load(open(path)):
                papers.setdefault(p["id"], p)
    return papers


def scan_ids():
    path = os.path.join(DATA, "scan200.txt")
    ids = []
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"\s*\d+ \[\s*\d+\] (\S+)", line)
            if m:
                ids.append(m.group(1))
    return ids


def main():
    papers = load()
    scanned = scan_ids()
    full = [i for i in FULL if i in papers]
    targeted = [i for i in TARGETED if i in papers and i not in full]
    scan_only = [i for i in scanned if i in papers and i not in full and i not in targeted]
    rest = [p for i, p in papers.items() if i not in full and i not in targeted and i not in scan_only]
    lines = []
    lines.append("# Papers read: learning and capacity at 3.08M byte-level parameters\n")
    lines.append("%d unique arXiv records harvested or reused; depth: %d full-text, %d targeted "
                 "abstract, %d ranked scan, %d metadata/title triage.\n"
                 % (len(papers), len(full), len(targeted), len(scan_only), len(rest)))
    lines.append("Depth key: `full` = method and results read from the paper text (digest of the "
                 "full text); `targeted` = abstract read with a specific question; `scan` = ranked "
                 "abstract scan; `metadata` = title/date/category triaged only.\n")
    for title, ids, depth in (("Full text", full, "full"), ("Targeted abstracts", targeted, "targeted"),
                              ("Ranked 200-abstract scan", scan_only, "scan")):
        lines.append("\n## %s (%d)\n" % (title, len(ids)))
        lines.append("| # | arXiv | Date | Title | Themes | Depth |")
        lines.append("|---|---|---|---|---|---|")
        for n, i in enumerate(ids, 1):
            p = papers[i]
            lines.append("| %d | %s | %s | %s | %s | %s |" % (
                n, i, p["published"][:7], p["title"].replace("|", "/"),
                ",".join(themes(p)) or "-", depth))
    cit_path = os.path.join(DATA, "citations.json")
    if os.path.exists(cit_path):
        cit = json.load(open(cit_path))
        rows = []
        for src, refs in cit.items():
            for r in refs:
                rows.append((src, r))
        lines.append("\n## Citation graph followed (%d recent references)\n" % len(rows))
        lines.append("References of selected recent papers, fetched from Semantic Scholar and "
                     "filtered to those posted after 2026-06-21 with a matching theme. "
                     "Depth: reference metadata; abstracts of the most relevant were read.\n")
        lines.append("| Citing paper | Cited arXiv | Date | Title |")
        lines.append("|---|---|---|---|")
        for src, r in rows:
            lines.append("| %s | %s | %s | %s |" % (src, r["id"], r["date"], r["title"].replace("|", "/")))
    lines.append("\n## Metadata triage only (%d)\n" % len(rest))
    lines.append("The remaining records were harvested and ranked by theme score but not read; "
                 "they are kept in `research/prototypes/super-gap-model-learning/data/papers.json` "
                 "so a later scan can pick them up without re-querying arXiv.\n")
    with open(OUT, "w") as f:
        f.write("\n".join(lines))
    print("wrote", OUT, len(full), len(targeted), len(scan_only), len(rest))


if __name__ == "__main__":
    main()
