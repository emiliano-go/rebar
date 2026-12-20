#!/usr/bin/env python3
"""Generate papers-read.md from scan.json and the deep-read set."""
import json
from pathlib import Path

SCAN = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/scan.json")
OUT = Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/papers-read.md")
DEEP = set("""2611.15729 2609.32049 2612.04831 2606.22030 2605.20926 2608.19652
2606.27472 2610.09348 2609.36457 2611.29004 2610.41521 2610.07309
2611.41382 2605.30771 2607.27773 2601.02845 2604.07877 2604.27695
2606.04555 2612.14626 2609.07093 2609.23466 2610.05343 2605.03675
2606.17328 2607.00017 2611.10683 2609.30289 2604.22085 2606.06054
2610.02472 2606.09483 2604.04853 2608.03463 2606.10694 2611.07631
2608.13921 2610.22209""".split())


def esc(s):
    return s.replace("|", "/").replace("\n", " ").strip()


def main():
    data = json.loads(SCAN.read_text())
    papers = sorted(data["papers"], key=lambda p: (p["published"], p["id"]), reverse=True)
    deep = [p for p in papers if p["id"].split("v")[0] in DEEP]
    lines = [
        "# Papers read - super-memory cross-paper scan",
        "",
        f"Scan date: 2026-12-20. Window: {data['date_range']} (arXiv submittedDate), "
        "memory / retrieval / long-context / agent-memory / answer-formation / temporal / "
        "authority / preference / aggregation / transformers-for-memory.",
        "",
        f"- **{len(papers)} papers recorded** from {len(data['queries'])} broad arXiv API queries "
        f"({', '.join(f'{k} ({v})' for k, v in data['queries'].items())}).",
        f"- **{len(deep)} read in depth** (marked F): a focused full-text digest of method, results, "
        "analysis and limitations per paper, not just the abstract.",
        "- Depth legend: **F** = full-text digest read; **A** = abstract/metadata screened.",
        "- Query metadata is in `scan.json`; per-paper full-text digests are in "
        "`research/prototypes/super-memory/deep/`.",
        "",
        "| arXiv | Title | Date | Depth |",
        "|---|---|---|---|",
    ]
    for p in papers:
        d = "F" if p["id"].split("v")[0] in DEEP else "A"
        lines.append(f"| {p['id'].split('v')[0]} | {esc(p['title'])} | {p['published']} | {d} |")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(papers)} rows, {len(deep)} F -> {OUT}")


if __name__ == "__main__":
    main()
