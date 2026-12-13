#!/usr/bin/env python3
"""Export the intent decoder's byte embeddings for catalogue semantics.

Writes a plain float32 binary (rows x 128) that mcp_client passes to
the Rust embedding-credit kernel: a word's vector is the mean of its
byte rows (EOT row 256 included), which carries distributional
similarity from intent training (e.g. meeting ~ event at cosine
0.805 in rebar8_intent.pt). Regenerate when the intent checkpoint
changes:

    python3 dump_embeddings.py [--ckpt PATH] [--out byte_embeddings.bin]

Loading the checkpoint uses weights_only=False (it is our own file).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default=os.environ.get(
        "REBAR_INTENT_CKPT", "/data/ornith-byte/rebar8_intent.pt"))
    ap.add_argument("--out", default=os.path.join(HERE,
                                                  "byte_embeddings.bin"))
    args = ap.parse_args(argv)
    import torch
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    emb = sd["model"]["emb.weight"].float()
    arr = emb.numpy().astype("<f4")
    arr.tofile(args.out)
    print("wrote %s shape=%s bytes=%d" % (args.out, arr.shape,
                                          os.path.getsize(args.out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
