"""Cross-implementation parity for ConvByte-Stem: Python reference vs Rust port.

Builds an augmented RBW1 dump (the shipped trunk dump plus one conv stem),
runs the same token stream through the Python model and the Rust `logits`
binary, and compares:

  * base Rust vs base Python            - the pre-existing port delta
  * conv Rust vs conv Python           - the same delta with the stem
  * (conv - base) Rust vs Python delta  - the stem's own contribution

The third column is the one that tests the conv port: the trunk delta cancels.

Usage:
  python parity.py --rust-bin ../../decoder-rs/target/release/logits \
      --out parity.json
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys

import numpy as np
import torch

import harness
from conv_stem import install

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DUMP = os.path.join(harness.REPO, "models", "rebar-intent-v3d.pt.rs.bin")
TMP = os.environ.get("TMPDIR", "/data/agent-work/tmp")


def read_rbw1(path):
    with open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == b"RBW1", path
    count = struct.unpack_from("<I", raw, 4)[0]
    at = 8
    for _ in range(count):
        nlen = struct.unpack_from("<I", raw, at)[0]
        at += 4 + nlen
        ndim = struct.unpack_from("<I", raw, at)[0]
        at += 4 + 4 * ndim
        nelem = struct.unpack_from("<I", raw, at)[0]
        at += 4 + 4 * nelem
    assert at == len(raw), (at, len(raw))
    return raw, count


def write_augmented(base, out, tensors):
    """tensors: [(name, dims, f32 array)] appended to the trunk dump."""
    with open(base, "rb") as f:
        raw = f.read()
    count = struct.unpack_from("<I", raw, 4)[0]
    blob = bytearray(raw)
    struct.pack_into("<I", blob, 4, count + len(tensors))
    for name, dims, arr in tensors:
        nb = name.encode()
        flat = np.asarray(arr, dtype="<f4").reshape(-1)
        assert int(np.prod(dims)) == flat.size
        blob += struct.pack("<I", len(nb)) + nb
        blob += struct.pack("<I", len(dims)) + b"".join(
            struct.pack("<I", d) for d in dims)
        blob += struct.pack("<I", flat.size) + flat.tobytes()
    with open(out, "wb") as f:
        f.write(blob)
    return out


def run_rust(binary, dump, tokens, chunk=1):
    raw = b"".join(struct.pack("<H", t) for t in tokens)
    p = subprocess.run(
        [binary, dump, str(chunk)],
        input=raw, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=dict(os.environ, RB_THREADS="1"))
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-2000:])
    return np.frombuffer(p.stdout, dtype="<f4").reshape(len(tokens), -1)


def python_logits(model, tokens):
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.tensor([tokens], dtype=torch.long))
    return logits[0].numpy()


def stats(a, b):
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {
        "max_abs": round(float(diff.max()), 6),
        "mean_abs": round(float(diff.mean()), 6),
        "top1_agree": round(float((a.argmax(-1) == b.argmax(-1)).mean()), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rust-bin", required=True)
    ap.add_argument("--base-dump", default=BASE_DUMP)
    ap.add_argument("--out", default=os.path.join(HERE, "parity.json"))
    ap.add_argument("--kernel", type=int, default=3)
    ap.add_argument("--dilation", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=16)
    args = ap.parse_args()

    harness.pin_cpu()
    model, _ = harness.load()
    install(model, placement="stem", kernel=args.kernel,
            dilations=(args.dilation,))
    d = model.d
    tokens = [(37 + i * 53) % 256 for i in range(args.tokens)]
    # At graft the stem is zero-weighted: this is the trunk's own output and
    # the baseline the conv delta is measured against.
    py_base = python_logits(model, tokens)

    g = torch.Generator().manual_seed(1234)
    weight = torch.randn(d, 1, args.kernel, generator=g) * 0.05
    scale = torch.ones(d)
    with torch.no_grad():
        for conv in model.conv_stem.convs:
            conv.weight.copy_(weight)
        model.conv_stem.scale.copy_(scale)

    conv_dump = os.path.join(
        TMP, f"convstem-parity-k{args.kernel}-d{args.dilation}.rs.bin")
    write_augmented(args.base_dump, conv_dump, [
        ("conv_stem.convs.0.weight", [d, 1, args.kernel],
         weight.detach().numpy()),
        ("conv_stem.scale", [d], scale.numpy()),
        ("__geometry.conv_dilations", [1], np.array([args.dilation],
                                                    dtype="<f4")),
    ])
    with torch.no_grad():
        for conv in model.conv_stem.convs:
            conv.weight.zero_()
    py_identity = python_logits(model, tokens)
    with torch.no_grad():
        for conv in model.conv_stem.convs:
            conv.weight.copy_(weight)
    py_conv = python_logits(model, tokens)

    rs_base = run_rust(args.rust_bin, args.base_dump, tokens)
    rs_conv = run_rust(args.rust_bin, conv_dump, tokens)

    res = {
        "kernel": args.kernel,
        "dilation": args.dilation,
        "tokens": tokens,
        "conv_dump": conv_dump,
        "python": {
            "identity_vs_base": stats(py_identity, py_base),
            "conv_vs_identity": stats(py_conv, py_identity),
            "conv_delta_max_abs": round(
                float(np.abs(py_conv - py_base).max()), 6),
        },
        "rust": {
            "conv_vs_base": stats(rs_conv, rs_base),
            "conv_delta_max_abs": round(
                float(np.abs(rs_conv - rs_base).max()), 6),
        },
        "cross": {
            "base_rust_vs_python": stats(rs_base, py_base),
            "conv_rust_vs_python": stats(rs_conv, py_conv),
            "stem_delta_rust_vs_python": stats(
                rs_conv - rs_base, py_conv - py_base),
        },
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
