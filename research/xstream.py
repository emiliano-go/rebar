"""Does the compiled byte survive a long answer, or only the first few?

§97 measured 470 B/s for a compiled byte over 32 repetitions. A server answers
hundreds of bytes, and the compiled step's carried slice is ``k[:, :, :, cut:]``
whose width tracks the position inside a 64-byte band: 128 keys growing to 192
and dropping back. That is a new shape every call, and dynamo holds one graph
per shape with a limit of 8, so the honest question is not what 32 calls cost
but where the fallback starts.

This decodes a long stream one byte at a time in a clean process and reports the
cost of every call in order, so the answer is visible rather than averaged: if
the head is 2 ms and the tail is 6 ms, 470 B/s is a property of the first eight
bytes and of nothing after them.
"""
import argparse
import json
import os
import time

import torch

from kvcache import Compiled, Stepper


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from say import build
    return build(ck, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--head", default="file:xcode.py")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--keep", type=int, default=256)
    ap.add_argument("--engine", default="compiled")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    m = load(a.ckpt, dev)
    path = a.head[5:] if a.head.startswith("file:") else a.head
    with open(path, "rb") as f:
        raw = f.read(a.ctx + a.n)
    if len(raw) < a.ctx + a.n:
        raise SystemExit(f"{path} has {len(raw)} bytes, need {a.ctx + a.n}")
    head = torch.tensor([[b for b in raw[:a.ctx]]], dtype=torch.long, device=dev)
    feed = [b for b in raw[a.ctx:a.ctx + a.n]]

    sink = open(a.out, "w") if a.out else None

    def emit(obj):
        line = json.dumps(obj)
        print(line, flush=True)
        if sink:
            sink.write(line + "\n")

    if a.engine == "compiled":
        st = Compiled(m, keep=a.keep, mode="default")
    else:
        st = Stepper(m, keep=a.keep)

    with torch.no_grad():
        st.chunk(head)
        times, out = [], []
        ids = torch.tensor([[feed[0]]], dtype=torch.long, device=dev)
        for i in range(a.n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lg = st.byte(ids)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
            # Greedy, as a server does: the byte fed next is the model's own.
            b = int(lg[0, -1].argmax())
            out.append(b)
            ids = torch.tensor([[b]], dtype=torch.long, device=dev)

    # Report by position, not by average: the question is where the cliff is.
    blocks = []
    for start in range(0, a.n, 64):
        seg = times[start:start + 64]
        blocks.append({"at": start, "mean_ms": round(sum(seg) / len(seg), 3),
                       "min_ms": round(min(seg), 3), "max_ms": round(max(seg), 3)})
    emit({"event": "stream", "engine": a.engine, "ctx": a.ctx, "n": a.n,
          "head_ms": [round(t, 3) for t in times[:10]],
          "tail_ms": [round(t, 3) for t in times[-10:]],
          "blocks": blocks,
          "mean_ms": round(sum(times) / a.n, 3),
          "Bps": round(1e3 * a.n / sum(times), 1),
          "Bps_head16": round(1e3 * 16 / sum(times[:16]), 1),
          "Bps_tail128": round(1e3 * 128 / sum(times[-128:]), 1)})
    try:
        from torch._dynamo.utils import counters
        emit({"event": "dynamo", **{f"{k}.{kk}": vv for k, v in counters.items()
                                    for kk, vv in v.items()
                                    if k in ("frames", "stats")}})
    except Exception:
        pass
    if sink:
        sink.close()


if __name__ == "__main__":
    main()
