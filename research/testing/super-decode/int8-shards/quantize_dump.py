#!/usr/bin/env python3
"""Quantize a Rebar RBW1 weight dump to int8 and write a dequantized RBW1 copy.

The decoder binary is unchanged: it loads the written dump exactly as it loads
the real one, so any logit difference is the quantization's, not a code path's.

Per-row symmetric int8: for every matrix viewed as (rows, cols == last dim),
scale = max|w| / 127, q = round(w / scale) clipped to [-127, 127], w' = q * scale.
Vectors, scalars and the tensors in the keep-set stay f32.

usage: quantize_dump.py IN.bin OUT.bin [--mode q8|all|mixed] [--json STATS.json]
"""
import argparse
import json
import struct
import sys


def read_dump(path):
    f = open(path, "rb")
    magic = f.read(4)
    if magic != b"RBW1":
        sys.exit(f"{path}: not RBW1 ({magic!r})")
    (count,) = struct.unpack("<I", f.read(4))
    tensors = []
    for _ in range(count):
        (nl,) = struct.unpack("<I", f.read(4))
        name = f.read(nl).decode()
        (nd,) = struct.unpack("<I", f.read(4))
        dims = list(struct.unpack("<%dI" % nd, f.read(4 * nd)))
        (n,) = struct.unpack("<I", f.read(4))
        payload = struct.unpack("<%df" % n, f.read(4 * n))
        tensors.append((name, dims, list(payload)))
    if f.read(1):
        sys.exit(f"{path}: trailing bytes after {count} tensors")
    return tensors


def write_dump(path, tensors):
    with open(path, "wb") as f:
        f.write(b"RBW1")
        f.write(struct.pack("<I", len(tensors)))
        for name, dims, payload in tensors:
            nb = name.encode()
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack("<%dI" % len(dims), *dims))
            f.write(struct.pack("<I", len(payload)))
            f.write(struct.pack("<%df" % len(payload), *payload))


def keep_set(mode):
    """Tensor names kept f32 (not quantized)."""
    keep = set()
    if mode in ("all", "mixed"):
        # Embedding stays high precision: it is a lookup table, not a matmul,
        # and the finding keeps it f16 even in the int8 budget.
        keep.add("emb.weight")
    if mode == "mixed":
        # Head and the last block are the most output-sensitive matrices.
        keep.add("pc_head.weight")
        keep.update(n for n, _, _ in TENSORS if n.startswith("blocks.7."))
        keep.update({"norm.weight", "slow.wq.weight", "slow.wk.weight",
                     "slow.wv.weight", "slow.read_proj.weight"})
    return keep


TENSORS = []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--mode", default="all", choices=["q8", "all", "mixed"])
    ap.add_argument("--json")
    args = ap.parse_args()

    tensors = read_dump(args.src)
    global TENSORS
    TENSORS = tensors
    keep = keep_set(args.mode)

    stats = []
    total_vals = 0
    total_q = 0
    int8_bytes = 0
    for name, dims, payload in tensors:
        n = len(payload)
        total_vals += n
        cols = dims[-1] if dims else 1
        quant = (
            len(dims) >= 2
            and cols >= 32
            and n >= 256
            and name not in keep
        )
        if not quant:
            continue
        rows = n // cols
        amax_all = 0.0
        err2 = 0.0
        norm2 = 0.0
        for r in range(rows):
            row = payload[r * cols:(r + 1) * cols]
            amax = max(abs(v) for v in row)
            amax_all = max(amax_all, amax)
            if amax == 0.0:
                continue
            scale = amax / 127.0
            inv = 1.0 / scale
            for i, v in enumerate(row):
                q = int(round(v * inv))
                q = -127 if q < -127 else (127 if q > 127 else q)
                dq = q * scale
                payload[r * cols + i] = dq
                d = v - dq
                err2 += d * d
                norm2 += v * v
        int8_bytes += rows * cols + rows * 4
        total_q += n
        stats.append({
            "tensor": name, "dims": dims, "rows": rows, "cols": cols,
            "amax": amax_all,
            "rel_l2": (err2 / norm2) ** 0.5 if norm2 else 0.0,
        })

    write_dump(args.dst, tensors)
    summary = {
        "mode": args.mode,
        "src": args.src,
        "dst": args.dst,
        "tensors": len(tensors),
        "floats": total_vals,
        "quantized_floats": total_q,
        "quantized_fraction": total_q / total_vals,
        "int8_bytes_plus_scales": int8_bytes,
        "f32_bytes": total_vals * 4,
        "kept": sorted(keep),
        "per_tensor": stats,
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_tensor"}, indent=1))


if __name__ == "__main__":
    main()
