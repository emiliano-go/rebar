"""Audit train/validation overlap and write a clean held-out split.

The intent validation file was a random 95/5 cut, so a headline percentage can
mix template/slot recall with generalization. This tool reports how much of a
validation file appears in the training file and can write the rows whose text
does not appear there. It needs no model or device.

Two row schemas are understood: a ``text``/``target`` instruction row, and a
``text_a``/``text_b`` contrast pair (the jepa-style rows, which also carry
``op_a``/``op_b`` and a ``relation``). Anything else is refused: an audit that
compared two empty strings would report 100% overlap and call a schema mismatch
leakage.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from text_norm import normalise  # noqa: E402

TEXT_SCHEMA = "text"
PAIR_SCHEMA = "pair"


class SchemaError(ValueError):
    """Rows are not in a schema this audit can compare."""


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


def row_schema(row):
    """Which comparison a single row supports, or 'unknown'."""
    if not isinstance(row, dict):
        return "unknown"
    if isinstance(row.get("text"), str):
        return TEXT_SCHEMA
    if isinstance(row.get("text_a"), str) and isinstance(row.get("text_b"), str):
        return PAIR_SCHEMA
    return "unknown"


def detect_schema(rows):
    """The one schema every row shares, or raise SchemaError.

    An empty file carries no rows to misread, so it is reported as the plain
    text schema (every count is zero).
    """
    kinds = {row_schema(row) for row in rows}
    if not kinds:
        return TEXT_SCHEMA
    if len(kinds) == 1 and "unknown" not in kinds:
        return kinds.pop()
    fields = sorted({str(k) for row in rows if isinstance(row, dict)
                     for k in row})
    raise SchemaError(
        "unsupported row schema (%s); known fields: %s"
        % (", ".join(sorted(kinds)), ", ".join(fields[:12]) or "none"))


def _pct(hit, total):
    return round(100.0 * hit / total, 1) if total else None


def _audit_text(val_rows, train_rows):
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
        "schema": TEXT_SCHEMA,
        "total": total,
        "train_total": len(train_rows),
        "text_overlap": text_hit,
        "target_overlap": target_hit,
        "skeleton_overlap": skeleton_hit,
        "text_overlap_pct": _pct(text_hit, total),
        "target_overlap_pct": _pct(target_hit, total),
        "skeleton_overlap_pct": _pct(skeleton_hit, total),
    }


def _pair_texts(row):
    return text_key(row.get("text_a")), text_key(row.get("text_b"))


def _op_keys(row):
    return [key for key in (text_key(row.get("op_a")),
                           text_key(row.get("op_b"))) if key]


def _audit_pairs(val_rows, train_rows):
    train_texts = set()
    train_pairs = set()
    train_ops = set()
    train_relations = set()
    for row in train_rows:
        first, second = _pair_texts(row)
        train_texts.update((first, second))
        train_pairs.add((first, second))
        train_pairs.add((second, first))
        train_ops.update(_op_keys(row))
        relation = text_key(row.get("relation"))
        if relation:
            train_relations.add(relation)
    total = len(val_rows)
    a_hit = b_hit = any_hit = pair_hit = op_hit = relation_hit = 0
    for row in val_rows:
        first, second = _pair_texts(row)
        a_hit += first in train_texts
        b_hit += second in train_texts
        any_hit += first in train_texts or second in train_texts
        pair_hit += (first, second) in train_pairs
        ops = _op_keys(row)
        op_hit += bool(ops) and any(op in train_ops for op in ops)
        relation = text_key(row.get("relation"))
        relation_hit += bool(relation) and relation in train_relations
    return {
        "schema": PAIR_SCHEMA,
        "total": total,
        "train_total": len(train_rows),
        "text_a_overlap": a_hit,
        "text_b_overlap": b_hit,
        "text_overlap": any_hit,
        "pair_overlap": pair_hit,
        "op_overlap": op_hit,
        "relation_overlap": relation_hit,
        "text_a_overlap_pct": _pct(a_hit, total),
        "text_b_overlap_pct": _pct(b_hit, total),
        "text_overlap_pct": _pct(any_hit, total),
        "pair_overlap_pct": _pct(pair_hit, total),
        "op_overlap_pct": _pct(op_hit, total),
        "relation_overlap_pct": _pct(relation_hit, total),
        "note": "pair schema: target/skeleton checks do not apply",
    }


def audit(val_rows, train_rows):
    """Count exact source, target and template-skeleton overlap.

    For pair rows the source is each side of the pair; exact pair duplicates,
    structured ``op`` overlap and relation overlap are reported separately so
    text-level held-out is never confused with argument-level held-out.
    """
    schema = detect_schema(val_rows)
    train_schema = detect_schema(train_rows)
    if train_schema != schema:
        raise SchemaError("val rows are %s but train rows are %s"
                          % (schema, train_schema))
    if schema == PAIR_SCHEMA:
        return _audit_pairs(val_rows, train_rows)
    return _audit_text(val_rows, train_rows)


def clean_rows(val_rows, train_rows):
    """Rows whose source text never appears in the training file."""
    schema = detect_schema(val_rows)
    if detect_schema(train_rows) != schema:
        raise SchemaError("val and train rows use different schemas")
    if schema == PAIR_SCHEMA:
        train_texts = set()
        for row in train_rows:
            train_texts.update(_pair_texts(row))
        return [row for row in val_rows
                if not any(text in train_texts for text in _pair_texts(row))]
    texts = {text_key(row.get("text")) for row in train_rows}
    return [row for row in val_rows if text_key(row.get("text")) not in texts]


def _print_text(stats):
    print("schema            %s" % stats["schema"])
    print("val %d rows, train %d rows" % (stats["total"],
                                          stats["train_total"]))
    print("text overlap      %d (%.1f%%)"
          % (stats["text_overlap"], stats["text_overlap_pct"] or 0.0))
    print("target overlap    %d (%.1f%%)"
          % (stats["target_overlap"], stats["target_overlap_pct"] or 0.0))
    print("skeleton overlap  %d (%.1f%%)"
          % (stats["skeleton_overlap"], stats["skeleton_overlap_pct"] or 0.0))


def _print_pairs(stats):
    print("schema            %s" % stats["schema"])
    print("val %d rows, train %d rows" % (stats["total"],
                                          stats["train_total"]))
    for name in ("text_a", "text_b", "text", "pair", "op", "relation"):
        print("%-17s %d (%.1f%%)"
              % (name + " overlap", stats[name + "_overlap"],
                 stats[name + "_overlap_pct"] or 0.0))
    print("note              %s" % stats["note"])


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
    try:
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
    except SchemaError as exc:
        print("schema unsupported: %s" % exc, file=sys.stderr)
        return 2
    if args.json_out:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    elif stats["schema"] == PAIR_SCHEMA:
        _print_pairs(stats)
    else:
        _print_text(stats)
    if args.out:
        print("clean rows        %d -> %s"
              % (stats["clean_rows"], stats["clean_out"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
