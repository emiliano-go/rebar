"""Audit train/validation overlap and write a clean held-out split.

The intent validation file was a random 95/5 cut, so a headline percentage can
mix template/slot recall with generalization. This tool reports how much of a
validation file appears in the training file and can write the rows whose text
does not appear there. It needs no model or device.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from text_norm import normalise  # noqa: E402


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def text_key(text):
    """The comparison form for source text; whitespace/case insensitive."""
    return normalise(text or "") or (text or "").strip().lower()


def target_key(target):
    return normalise(target or "") or (target or "").strip().lower()


def skeleton_key(target):
    """A coarse command-template key: the first three target tokens."""
    return " ".join(target_key(target).split()[:3])


def audit(val_rows, train_rows):
    """Count exact source, target and template-skeleton overlap."""
    texts = {text_key(row.get("text")) for row in train_rows}
    targets = {target_key(row.get("target")) for row in train_rows}
    skeletons = {skeleton_key(row.get("target")) for row in train_rows}
    total = len(val_rows)
    text_hit = sum(1 for row in val_rows
                   if text_key(row.get("text")) in texts)
    target_hit = sum(1 for row in val_rows
                     if target_key(row.get("target")) in targets)
    skeleton_hit = sum(1 for row in val_rows
                       if skeleton_key(row.get("target")) in skeletons)
    return {
        "total": total,
        "train_total": len(train_rows),
        "text_overlap": text_hit,
        "target_overlap": target_hit,
        "skeleton_overlap": skeleton_hit,
        "text_overlap_pct": round(100.0 * text_hit / total, 1) if total else None,
        "target_overlap_pct":
            round(100.0 * target_hit / total, 1) if total else None,
        "skeleton_overlap_pct":
            round(100.0 * skeleton_hit / total, 1) if total else None,
    }


def clean_rows(val_rows, train_rows):
    """Rows whose source text never appears in the training file."""
    texts = {text_key(row.get("text")) for row in train_rows}
    return [row for row in val_rows if text_key(row.get("text")) not in texts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True,
                    help="validation JSONL to audit")
    ap.add_argument("--train", required=True,
                    help="training JSONL to compare against")
    ap.add_argument("--out", default="",
                    help="write rows whose text has no train overlap here")
    ap.add_argument("--json", action="store_true", dest="json_out",
                    help="print the audit as JSON")
    args = ap.parse_args()
    val_rows = load_rows(args.val)
    train_rows = load_rows(args.train)
    stats = audit(val_rows, train_rows)
    if args.out:
        kept = clean_rows(val_rows, train_rows)
        parent = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(parent, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in kept:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        stats["clean_rows"] = len(kept)
        stats["clean_out"] = args.out
    if args.json_out:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    else:
        print("val %d rows, train %d rows" % (stats["total"],
                                              stats["train_total"]))
        print("text overlap      %d (%.1f%%)"
              % (stats["text_overlap"], stats["text_overlap_pct"] or 0.0))
        print("target overlap    %d (%.1f%%)"
              % (stats["target_overlap"], stats["target_overlap_pct"] or 0.0))
        print("skeleton overlap  %d (%.1f%%)"
              % (stats["skeleton_overlap"],
                 stats["skeleton_overlap_pct"] or 0.0))
        if args.out:
            print("clean rows        %d -> %s"
                  % (stats["clean_rows"], stats["clean_out"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
