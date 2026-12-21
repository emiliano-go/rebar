#!/usr/bin/env python3
"""Trim a BFCL summary JSON to the parts the report needs.

The per-turn ``trace`` (ranked candidates and plan strings) and the emitted
call lists are what make the raw summaries ~6.6 MB each; they are dropped
here, while the episode verdict, the error type, the turn-exact flags and the
per-turn got/want calls stay (the last two let ``compare.py`` recompute
exactness from parsed values instead of rendered strings).  A diff of two
trimmed runs still yields the flipped episode ids; the full calls of those
few episodes can be re-read from the raw file.

    python trim.py in.json out.json
"""
import json
import sys

KEEP_ROW = ("id", "valid", "error_type")
KEEP_TURN = ("turn", "exact", "multiset", "steps", "want")


def trim_row(row):
    out = {k: row[k] for k in KEEP_ROW if k in row}
    out["turn_marks"] = [{k: m[k] for k in KEEP_TURN if k in m}
                         for m in row.get("turn_marks") or []]
    return out


def main():
    with open(sys.argv[1], encoding="utf-8") as fh:
        doc = json.load(fh)
    out = {k: doc[k] for k in ("model", "mode", "sections", "stats")
           if k in doc}
    out["categories"] = {
        cat: {k: v for k, v in body.items() if k != "rows"}
        for cat, body in doc.get("categories", {}).items()}
    out["rows"] = {cat: [trim_row(r) for r in rows]
                   for cat, rows in doc.get("rows", {}).items()}
    with open(sys.argv[2], "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=0, sort_keys=False)
    print("wrote %s" % sys.argv[2])


if __name__ == "__main__":
    main()
