"""Dump an intent checkpoint to the flat binary the Rust decoder reads.

The binary is deliberately dumb: a magic, a tensor count, then for each tensor
its name, its shape and its little-endian f32 payload. No pickle, no library,
so the reader is a hundred lines of Rust with no dependencies. Names are kept
because a port that silently loads the wrong tensor is the failure mode this
whole exercise is about.

    python3 dump_decoder_weights.py /data/ornith-byte/rebar8_intent.pt out.bin
"""
import json
import os
import struct
import sys

import torch

MAGIC = b"RBW1"


def main(argv):
    src = argv[1] if len(argv) > 1 else "/data/ornith-byte/rebar8_intent.pt"
    dst = argv[2] if len(argv) > 2 else src + ".rs.bin"
    blob = torch.load(src, map_location="cpu", weights_only=False)
    sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob

    tensors = []
    for name, value in sd.items():
        if not torch.is_tensor(value):
            continue
        t = value.detach().to(torch.float32).contiguous()
        tensors.append((name, tuple(t.shape), t.numpy().tobytes()))
    tensors.sort()

    with open(dst, "wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(tensors)))
        for name, shape, payload in tensors:
            raw = name.encode()
            fh.write(struct.pack("<I", len(raw)))
            fh.write(raw)
            fh.write(struct.pack("<I", len(shape)))
            for dim in shape:
                fh.write(struct.pack("<I", dim))
            fh.write(struct.pack("<I", len(payload) // 4))
            fh.write(payload)
    total = sum(len(p) for _, _, p in tensors) // 4
    meta = {
        "ckpt": os.path.abspath(src),
        "size": os.path.getsize(src),
        "mtime_ns": os.stat(src).st_mtime_ns,
        "index": bool(isinstance(blob, dict) and "index_state" in blob),
        "tensors": len(tensors),
        "floats": total,
        "torch": torch.__version__,
    }
    sidecar = dst[:-4] + ".json" if dst.endswith(".bin") else dst + ".json"
    with open(sidecar, "w") as fh:
        json.dump(meta, fh, indent=2, sort_keys=True)
    print("wrote %s: %d tensors, %d floats" % (dst, len(tensors), total))
    print("wrote %s: %s" % (sidecar,
                            "index checkpoint (the rust path will not serve it)"
                            if meta["index"] else "weights-only doctrine"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
