#!/usr/bin/env python3
"""Export the registered writer-labelled IAM parquet to a measurement manifest.

Requires ``pyarrow``.  The repository virtualenv does not carry it; the
measurement itself uses only Pillow/NumPy from the virtualenv:

  python3 training/export_iam_lines.py \
      /data/rebar-datasets/iam-handwriting-lines/cyttic-iam.parquet \
      /var/tmp/rebar-handwriting-eval

The resulting directory has ``lines.jsonl`` and ``images/`` for
``training/handwriting_measure.py``.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--min-lines", type=int, default=50)
    parser.add_argument("--writers", default="")
    args = parser.parse_args()

    table = pq.read_table(args.parquet).to_pylist()
    by_writer: dict[str, list[dict]] = collections.defaultdict(list)
    for row in table:
        by_writer[str(row.get("style") or row.get("writer") or "")].append(row)
    wanted = [w for w, rows in sorted(by_writer.items()) if w and len(rows) >= args.min_lines]
    if args.writers:
        wanted = [w for w in args.writers.split(",") if w in by_writer]
    images_dir = args.out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for writer in wanted:
        for index, row in enumerate(by_writer[writer]):
            data = row["image"]["bytes"]
            name = f"{writer}_{index:04d}.img"
            (images_dir / name).write_bytes(data)
            manifest.append(
                {
                    "writer": writer,
                    "index": index,
                    "image": name,
                    "text": row["text"],
                }
            )
    (args.out / "lines.jsonl").write_text(
        "\n".join(json.dumps(row) for row in manifest) + "\n", encoding="utf-8"
    )
    print("wrote", len(manifest), "lines for", len(wanted), "writers to", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
