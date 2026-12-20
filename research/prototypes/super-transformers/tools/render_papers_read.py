#!/usr/bin/env python3
"""Render papers-read.md from harvested metadata plus a depth map.

Depth map JSON: {"<arxiv id>": {"depth": "full|abstract|metadata", "themes": "byte,attn", "note": "..."}}

Usage: python3 render_papers_read.py <depth.json> <out.md>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def main():
    depth_path = sys.argv[1]
    out_path = sys.argv[2]
    with open(os.path.join(DATA, "papers.json")) as fh:
        papers = {p["id"]: p for p in json.load(fh)}
    with open(depth_path) as fh:
        depths = json.load(fh)

    rows = []
    for pid, meta in depths.items():
        p = papers.get(pid, {})
        rows.append(
            {
                "id": pid,
                "date": p.get("published", "")[:7] or meta.get("date", ""),
                "title": (p.get("title") or meta.get("title", "")).replace("|", "/"),
                "depth": meta.get("depth", "metadata"),
                "themes": meta.get("themes", ""),
                "note": meta.get("note", "").replace("|", "/"),
            }
        )
    order = {"full": 0, "abstract": 1, "metadata": 2}
    rows.sort(key=lambda r: (order.get(r["depth"], 3), r["themes"], r["id"]))
    counts = {}
    for r in rows:
        counts[r["depth"]] = counts.get(r["depth"], 0) + 1

    lines = [
        "# Papers read: transformer research sweep",
        "",
        f"Harvested {len(papers)} unique arXiv records across 28 topic queries; "
        f"{len(rows)} recorded below "
        f"({counts.get('full', 0)} full-text deep reads, {counts.get('abstract', 0)} abstract-level, "
        f"{counts.get('metadata', 0)} metadata scans).",
        "",
        "Depth: `full` = method and results read from the paper text; `abstract` = title and abstract; "
        "`metadata` = title/date/category only, kept as part of the scan. Dates are submission months.",
        "",
        "| # | arXiv | Date | Title | Themes | Depth | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['id']} | {r['date']} | {r['title'][:120]} | {r['themes']} | {r['depth']} | {r['note'][:80]} |"
        )
    lines.append("")
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines))
    print(f"wrote {out_path}: {len(rows)} rows {counts}")


if __name__ == "__main__":
    main()
