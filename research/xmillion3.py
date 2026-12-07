"""One megabyte through the three clocks: does the ladder carry anything at 1M?

Report §46 measured 1M tokens at flat cost (120,101 tok/s, 3.0 MiB KV, 272 MiB
peak) and §52 measured that attention uses nothing older than 128 bytes: the
CE delta of a copy is *exactly* 0.0000 at 128, 16,448 and 262,208. §91 measured
that three of the four delta-rule levels cannot fire below 4,096 / 16,384 /
65,536 bytes, so every long-context run in this report has had at most one
memory live.

A megabyte is 1,024 tiles, which is enough for level 3 to fire sixteen times.
That makes this the only arm that can say whether the medium and slow clocks
carry anything from far away, and it costs about nine seconds per length
because the per-token cost is flat by construction.

    stream:  KEY<8 letters> filler... "Q\nANS "
    asked:   the first byte of KEY, from N bytes back

Three numbers per length: tokens/s, the RMS of each level's memory, and whether
the probe byte is right. §46 already says the last one is 0 for attention; what
is new is whether the ladder is nonzero when it finally has room to run, and
whether the answer appears once it is.
"""
import argparse
import json
import time

import numpy as np
import torch

from xctx import build, DEV

LETTERS = b"abcdefghijklmnopqrstuvwxyz"


def stream(n, rng, key_len=8):
    """KEY, then filler so that the probe lands n bytes after the key starts."""
    key = bytes(LETTERS[int(x)] for x in rng.integers(0, 26, size=key_len))
    body = bytes(LETTERS[int(x)] for x in rng.integers(0, 26, size=max(0, n - key_len)))
    probe = b"Q\nANS "
    return key + body + probe, len(key) + len(body), key


@torch.no_grad()
def run(model, n, chunk, rng):
    txt, probe_at, key = stream(n, rng)
    ids = torch.frombuffer(bytearray(txt), dtype=torch.uint8).long()
    # prefill everything before the probe, tile aligned, carrying state
    cut = probe_at - (probe_at % chunk)
    st, t0, peak = None, time.time(), torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rd = []
    for i in range(0, cut, chunk):
        out = {}
        model(ids[i:i + chunk].to(DEV)[None, :], state=st, state_out=out)
        st = out
        if "read_vec" in out:
            rd.append(round(float(out["read_vec"].norm()), 5))
    prefill_s = time.time() - t0
    # the probe is scored with the same carried state, so its keys and memory
    # are the ones built 1M bytes earlier
    tail = ids[cut:].to(DEV)[None, :]
    lg, _bank = model(tail, state=st)
    got = int(lg[0, -1].argmax())
    mem = [round(float(v), 5) for v in model.slow.norms()] if model.slow is not None else []
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated()
    return {
        "n": n,
        "prefill_s": round(prefill_s, 2),
        "tok_per_s": int(cut / prefill_s) if prefill_s > 0 else 0,
        "peak_MB": round(peak / 2 ** 20, 1),
        "mem": mem,
        "rows": bool(getattr(model.slow, "rows", False)),
        "read_first": rd[0] if rd else None,
        "read_last": rd[-1] if rd else None,
        "read_peak": max(rd) if rd else None,
        "hit": int(got == key[0]),
        "want": int(key[0]),
        "got": got,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", type=int, nargs="+", default=[65536, 262144, 1048576])
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--gdn2", type=int, default=0)
    ap.add_argument("--window", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log", default="")
    ap.add_argument("--rows", type=int, default=0)
    a = ap.parse_args()

    import v2
    v2.SLOW_ROWS = bool(a.rows)
    torch.manual_seed(a.seed)
    model = build(a.window, levels=a.levels, gdn2=bool(a.gdn2)).to(DEV).eval()
    print(json.dumps({"stage": "init", "params": sum(p.numel() for p in model.parameters()),
                      "levels": a.levels, "gdn2": a.gdn2, "chunk": a.chunk, "rows": a.rows}), flush=True)

    rows = []
    for n in a.lens:
        rng = np.random.default_rng(a.seed + n)
        r = run(model, n, a.chunk, rng)
        rows.append(r)
        print(json.dumps({"stage": "len", **r}), flush=True)
        if a.log:
            with open(a.log, "a") as f:
                f.write(json.dumps({"stage": "len", **r}) + "\n")
    print(json.dumps({"stage": "final", "rows": rows}), flush=True)


if __name__ == "__main__":
    main()
