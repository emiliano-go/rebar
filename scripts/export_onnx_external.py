"""Rewrite ONNX encoder exports with their weights in a sidecar file (ONNX "external data").

    python scripts/export_onnx_external.py --src models_onnx --out models_onnx_ext [NAME ...]

ONNX Runtime memory-maps an external-data sidecar instead of copying the weights into process
memory, so a loaded encoder costs its activations, not its full weight size in anonymous memory
(measured: four encoders 1739 MB -> 1029 MB resident, outputs identical bit for bit). The graph is
unchanged; only the storage moves. Point REBAR_ONNX_MODELS at --out to use it. Nothing is
overwritten in --src. Fails loudly on a missing export.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import onnx


def convert(src: Path, out: Path) -> int:
    model = src / "model.onnx"
    meta = src / "meta.json"
    if not (model.is_file() and meta.is_file()):
        raise SystemExit(f"no ONNX export in {src} (model.onnx and meta.json are required)")
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(meta, out / "meta.json")
    proto = onnx.load(str(model))
    onnx.save(proto, str(out / "model.onnx"), save_as_external_data=True,
              all_tensors_to_one_file=True, location="weights.bin", size_threshold=1024)
    return (out / "weights.bin").stat().st_size


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    names = a.names or sorted(p.name for p in a.src.iterdir() if (p / "model.onnx").is_file())
    if not names:
        raise SystemExit(f"nothing to convert in {a.src}")
    for name in names:
        size = convert(a.src / name, a.out / name)
        print(f"{name}: weights.bin {size} bytes", file=sys.stdout, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
