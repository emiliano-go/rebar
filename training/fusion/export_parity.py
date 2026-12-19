"""Dump one CrossFusion layer and compare the Rust port against PyTorch.

    ~/.venvs/rebar-gpu/bin/python training/fusion/export_parity.py
    cargo run --release --manifest-path training/fusion/rust_parity/Cargo.toml \
        -- /data/agent-work/tmp/parity_dump.txt /data/agent-work/tmp/parity_rust.txt
    ~/.venvs/rebar-gpu/bin/python training/fusion/export_parity.py --compare

Torch runs on the GPU venv (never a CPU torch job); the Rust side is plain
CPU code. Tensors go out as exact decimal f32, so the only difference the
compare can see is arithmetic order.
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adapter import CrossFusion  # noqa: E402

TMP = "/data/agent-work/tmp"


def dump(path):
    torch.manual_seed(7)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    layer = CrossFusion(128, heads=4).to(dev)
    with torch.no_grad():
        layer.o.weight.normal_(0, 0.05)
        layer.gate.normal_(0, 0.5)
    T, M, D = 9, 13, 128
    x = torch.randn(1, T, D, device=dev)
    mem = torch.randn(1, M, D, device=dev)
    mask = torch.ones(1, M, dtype=torch.bool, device=dev)
    mask[0, -3:] = False
    with torch.no_grad():
        y = layer(x, mem, mask)[0].cpu()
    tensors = {
        "x": x[0].cpu(), "mem": mem[0].cpu(),
        "wq": layer.q.weight.cpu(), "wk": layer.k.weight.cpu(),
        "wv": layer.v.weight.cpu(), "wo": layer.o.weight.cpu(),
        "gate": layer.gate.cpu(), "mask": mask[0].cpu().to(torch.int64),
    }
    with open(path, "w") as fh:
        fh.write("%d %d %d %d\n" % (T, M, D, 4))
        for name in ("x", "mem", "wq", "wk", "wv", "wo", "gate", "mask"):
            t = tensors[name]
            if name == "mask":
                fh.write(" ".join(str(int(v)) for v in t) + "\n")
            elif t.dim() == 1:
                fh.write(" ".join(repr(float(v)) for v in t) + "\n")
            else:
                for row in t:
                    fh.write(" ".join(repr(float(v)) for v in row) + "\n")
    torch.save(y, os.path.join(TMP, "parity_torch.pt"))
    print("dumped", path, "torch y", tuple(y.shape))


def compare(rust_path):
    y_t = torch.load(os.path.join(TMP, "parity_torch.pt"))
    lines = open(rust_path).read().strip().splitlines()
    assert lines[0].split() == [str(y_t.shape[0]), str(y_t.shape[1])], lines[0]
    rows = [[float(v) for v in ln.split()] for ln in lines[1:]]
    y_r = torch.tensor(rows)
    diff = (y_r - y_t).abs()
    print("shape", tuple(y_t.shape), "max abs diff", float(diff.max()),
          "mean abs diff", float(diff.mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--rust", default=os.path.join(TMP, "parity_rust.txt"))
    a = ap.parse_args()
    if a.compare:
        compare(a.rust)
    else:
        dump(os.path.join(TMP, "parity_dump.txt"))
