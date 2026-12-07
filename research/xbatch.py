"""What one call buys when it serves many streams: the serve-path number.

§97 and §98 both end on the same observation from different directions. A
compiled call is 2.13 ms for one row and 1.73 ms for 64 rows, so the cost is
dispatch and not work, and a draft cannot exploit that. Many streams can: if
the rows are independent requests instead of drafted guesses, one call decodes
a byte for every stream in it. That is the throughput a server has, as opposed
to the latency of one stream, and it is the number "how fast does it answer"
needs for a real deployment.

The stepper already carries a batch dimension, so this is a measurement rather
than a build: ``self.k`` is (layers, B, heads, keys, dim) and the position
argument is shared, which is exactly the lockstep regime (every stream advances
one byte per call, so the band phase is shared and one mask is correct for all
of them).

Exactness first, as everywhere in this project: a batched stream must give the
logits of the single-stream path on the same bytes. If it does not, the
aggregate rate is measuring a different model.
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


def heads(spec, dev, B, ctx):
    """B distinct prefixes from one file, so the streams are not identical."""
    path = spec[5:]
    with open(path, "rb") as f:
        raw = f.read(ctx + 64 * B)
    if len(raw) < ctx + 64 * B:
        raise SystemExit(f"{path} too short for {B} streams")
    out = []
    for i in range(B):
        s = i * 64
        out.append(raw[s:s + ctx])
    return torch.tensor([[b for b in row] for row in out], device=dev)


def timed(fn, reps):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--head", default="file:xcode.py")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--batch", default="1,8,32,64")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--keep", type=int, default=256)
    ap.add_argument("--verify_bytes", type=int, default=24)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    m = load(a.ckpt, dev)
    sink = open(a.out, "w") if a.out else None

    def emit(obj):
        line = json.dumps(obj)
        print(line, flush=True)
        if sink:
            sink.write(line + "\n")

    emit({"event": "loaded", "dev": dev, "tile": m.tile,
          "params": sum(p.numel() for p in m.parameters())})

    # Exactness: each line of a batched stream against its own single stream.
    ids = heads(a.head, dev, 64, a.ctx)
    nxt = torch.randint(0, 256, (64, a.verify_bytes), device=dev)
    for name, Cls, kw in (("eager", Stepper, {"keep": a.keep}),
                          ("compiled", Compiled, {"keep": a.keep, "mode": "default", "dynamic": False})):
        with torch.no_grad():
            st = Cls(m, **kw)
            st.chunk(ids)
            lg = st.byte(nxt[:, :1])
            worst, agree = 0.0, 0
            for i in range(8):
                s = Cls(m, **kw)
                s.chunk(ids[i:i + 1])
                one = s.byte(nxt[i:i + 1, :1])
                worst = max(worst, float((lg[i:i + 1, -1] - one[0, -1]).abs().max()))
                agree += int(int(lg[i, -1].argmax()) == int(one[0, -1].argmax()))
        emit({"event": "verify", "engine": name, "streams_checked": 8,
              "max_absdiff": worst, "argmax_agree": round(agree / 8, 4)})

    for B in [int(x) for x in a.batch.split(",")]:
        ids = heads(a.head, dev, B, a.ctx)
        nxt = torch.randint(0, 256, (B, 1), device=dev)
        for name, Cls, kw in (("eager", Stepper, {"keep": a.keep}),
                              ("compiled", Compiled, {"keep": a.keep, "mode": "default", "dynamic": False})):
            st = Cls(m, **kw)
            with torch.no_grad():
                st.chunk(ids)
            ms = timed(lambda: st.byte(nxt), a.reps) * 1e3
            emit({"event": "serve", "engine": name, "streams": B, "ctx": a.ctx,
                  "call_ms": round(ms, 4),
                  "per_stream_Bps": round(1e3 / ms, 1),
                  "aggregate_Bps": round(1e3 * B / ms, 1),
                  "state_MB": round(sum(0 if k is None else k.numel() for k in
                                        (st.k if isinstance(st.k, list) else [st.k]))
                                    * 2 * 4 / 2 ** 20, 1)})

    if sink:
        sink.close()


if __name__ == "__main__":
    main()
