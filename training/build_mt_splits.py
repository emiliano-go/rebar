"""Build deterministic composition/schema/renamed/long-conversation manifests.

The splits are derived only from open rows and schema names; BFCL episodes
are never read.  Composition and schema buckets use stable hashes so the same
input produces the same split.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


def _h(value: str) -> int:
    return int(hashlib.sha1(value.encode("utf-8")).hexdigest()[:8], 16)


def _names(row: dict) -> list[str]:
    return sorted({str(f.get("name")) for f in row.get("functions") or []
                   if isinstance(f, dict) and f.get("name")})


def _family(name: str) -> str:
    base = name.lower().split("_", 1)[0]
    return base if len(base) > 2 else name.lower()[:4]


def _call_names(row: dict) -> list[str]:
    out = []
    for call in row.get("calls") or []:
        if isinstance(call, dict) and call.get("name"):
            out.append(str(call["name"]))
    return sorted(set(out))


def _rename_row(row: dict) -> dict:
    out = copy.deepcopy(row)
    mapping = {}
    for name in _names(row):
        mapping[name] = "op_" + hashlib.sha1(
            ("renamed:" + name).encode("utf-8")).hexdigest()[:10]
    for fn in out.get("functions") or []:
        if isinstance(fn, dict) and fn.get("name") in mapping:
            fn["name"] = mapping[fn["name"]]
    for call in out.get("calls") or []:
        if isinstance(call, dict) and call.get("name") in mapping:
            call["name"] = mapping[call["name"]]
    query = str(out.get("query") or "")
    for old in sorted(mapping, key=len, reverse=True):
        query = query.replace(old, mapping[old])
    out["query"] = query
    out["renamed_from"] = mapping
    out.setdefault("metadata", {})["renamed_tools"] = True
    return out


def classify(rows: Iterable[dict]) -> dict[str, list[dict]]:
    splits = {"in_family": [], "composition_ood": [], "schema_ood": []}
    for row in rows:
        names = _names(row)
        families = {_family(n) for n in names}
        schema_ood = any(_h("family:" + f) % 5 == 0 for f in families)
        calls = _call_names(row)
        composition_ood = False
        for i, a in enumerate(calls):
            for b in calls[i + 1:]:
                if a != b and _h("pair:" + "|".join((a, b))) % 5 == 0:
                    composition_ood = True
        if composition_ood:
            splits["composition_ood"].append(row)
        elif schema_ood:
            splits["schema_ood"].append(row)
        else:
            splits["in_family"].append(row)
    return splits


def build(paths: list[str], out_dir: str,
          longconv_paths: list[str] | None = None) -> dict:
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
    splits = classify(rows)
    # Renamed-tool copy is a deterministic sample of every non-long row.
    renamed = [_rename_row(r) for i, r in enumerate(rows) if i % 7 == 0]
    long_rows = []
    for path in longconv_paths or []:
        with open(path, encoding="utf-8") as fh:
            long_rows.extend(json.loads(line) for line in fh if line.strip())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"counts": {}, "files": {}, "rows_total": len(rows)}
    for name, subset in list(splits.items()) + [
            ("renamed_ood", renamed), ("long_conversation", long_rows)]:
        path = out / (name + ".jsonl")
        with path.open("w", encoding="utf-8") as fh:
            for row in subset:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["files"][name] = str(path)
        manifest["counts"][name] = len(subset)
    manifest["sources"] = dict(Counter(str(r.get("source") or "")
                                       for r in rows))
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--longconv", action="append", default=[])
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    manifest = build(args.inputs, args.out_dir, args.longconv)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
