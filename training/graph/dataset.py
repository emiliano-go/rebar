"""Synthetic planner data written to disk once, with a manifest and sha256 per split.

`build` writes <dir>/<split>.jsonl and <dir>/meta.json. Training reads only the `train`
split; evaluation reads `heldout_schema` and `heldout_family`, which are frozen: `build`
refuses to overwrite an existing directory, and `load` checks each file's sha256 against
meta.json. Held-out traces never enter training, tuning or selection.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from organ.graph.errors import GraphError
from training.graph import synth
from training.graph.data_format import Example
from training.graph.manifest import default_manifest

TRAIN_SPLIT = "train"
HELDOUT_SPLITS = ("heldout_schema", "heldout_family")


class DatasetError(GraphError):
    """A dataset directory is missing, incomplete, or its files do not match meta.json."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(out_dir: str | Path, counts: dict[str, int], seed: int) -> dict[str, Any]:
    out = Path(out_dir)
    if (out / "meta.json").exists():
        raise DatasetError("dataset_exists", f"{out} already holds a dataset; refusing to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    manifest = default_manifest()
    manifest.require("synth_programmatic")
    meta: dict[str, Any] = {"seed": seed, "manifest_digest": manifest.digest(), "splits": {}}
    for split, count in counts.items():
        traces, stats = synth.generate(split, count, seed)
        if stats.rejected:
            raise DatasetError("synth_rejected", f"{split}: rejected {stats.rejected}")
        path = out / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for tr in traces:
                for ex in tr.examples:
                    fh.write(json.dumps({
                        "prompt": ex.prompt.decode("ascii"), "target": ex.target.decode("ascii"),
                        "split": ex.split, "family": ex.family, "schema_id": ex.schema_id,
                        "trace_id": ex.trace_id, "step": ex.step, "failure": tr.failure,
                        "tools": tr.tools}, sort_keys=True) + "\n")
        meta["splits"][split] = {"traces": len(traces), "examples": sum(len(t.examples) for t in traces),
                                 "sha256": _sha256(path)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    return meta


def load_for_training(data_dir: str | Path, split: str) -> list[tuple[Example, list[dict[str, Any]], str]]:
    if split != TRAIN_SPLIT:
        raise DatasetError("split_leak", f"training may only read {TRAIN_SPLIT!r}, not {split!r}")
    return load(data_dir, split)


def load(data_dir: str | Path, split: str) -> list[tuple[Example, list[dict[str, Any]], str]]:
    """Rows of one split as (example, offered tools, failure injection)."""
    root = Path(data_dir)
    meta_path = root / "meta.json"
    if not meta_path.exists():
        raise DatasetError("dataset_missing", f"no meta.json in {root}")
    meta = json.loads(meta_path.read_text())
    if split not in meta["splits"]:
        raise DatasetError("split_missing", f"{split} not in {root}")
    path = root / f"{split}.jsonl"
    if _sha256(path) != meta["splits"][split]["sha256"]:
        raise DatasetError("dataset_changed", f"{path} does not match meta.json")
    out: list[tuple[Example, list[dict[str, Any]], str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        ex = Example(prompt=row["prompt"].encode("ascii"), target=row["target"].encode("ascii"),
                     split=row["split"], family=row["family"], schema_id=row["schema_id"],
                     trace_id=row["trace_id"], step=row["step"])
        out.append((ex, row["tools"], row["failure"]))
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Write the planner dataset to disk.")
    parser.add_argument("out_dir")
    parser.add_argument("--train-traces", type=int, default=2000)
    parser.add_argument("--heldout-traces", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    counts = {"train": args.train_traces, "heldout_schema": args.heldout_traces,
              "heldout_family": args.heldout_traces}
    print(json.dumps(build(args.out_dir, counts, args.seed), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
