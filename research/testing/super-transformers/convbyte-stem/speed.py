"""Prefill / decode speed overhead of ConvByte-Stem on the shipped arm, CPU.

Prefill: one forward over T bytes, no carry state.
Decode:  prefill 128 bytes, then generate 256 bytes in 64-byte chunks with the
         KV window / bank / slow-path memory carried through state.  64 is the
         finest chunk the shipped arm allows: its slow path is tile-keyed and
         v6 refuses a non-tile-aligned state, so true one-byte decode steps
         raise (recorded as a residual instead of hidden).

Every number is the median of --repeats timed runs at one torch thread.

Usage: python speed.py --out speed.json
"""
from __future__ import annotations

import argparse
import json

import torch

import harness
from conv_stem import install, n_stem_params

VARIANTS = {
    "base": None,
    "stem-k3": dict(placement="stem", kernel=3, dilations=(1,)),
    "stem-k5": dict(placement="stem", kernel=5, dilations=(1,)),
    "stem-k3-par": dict(placement="stem", kernel=3, dilations=(1, 4, 16)),
    "block-k3": dict(placement="block", kernel=3, dilations=(1,)),
}

PREFILL_TS = (64, 128, 256, 512)
DECODE_PREFILL = 128
DECODE_BYTES = 256
CHUNK = 64


def build(name):
    model, _ = harness.load()
    spec = VARIANTS[name]
    if spec:
        install(model, **spec)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def prefill_rate(model, T, repeats):
    ids = torch.randint(0, 256, (1, T), generator=torch.Generator().manual_seed(T))
    return T / harness.timed(lambda: model(ids), repeats=repeats)


@torch.no_grad()
def decode_rate(model, repeats):
    head = torch.randint(0, 256, (1, DECODE_PREFILL),
                         generator=torch.Generator().manual_seed(7))
    st = {}
    model(head, state={}, state_out=st)
    feed = torch.randint(0, 256, (1, CHUNK), generator=torch.Generator().manual_seed(11))

    def one_pass(n_bytes):
        state = dict(st)
        done = 0
        while done < n_bytes:
            model(feed, state=state, state_out=state)
            done += CHUNK

    # warmup, then median over repeats of a 256-byte decode
    one_pass(DECODE_BYTES)
    return DECODE_BYTES / harness.timed(lambda: one_pass(DECODE_BYTES),
                                       repeats=repeats)


@torch.no_grad()
def one_byte_decode(model):
    """What a true single-byte decode step does on this arm."""
    head = torch.randint(0, 256, (1, DECODE_PREFILL),
                         generator=torch.Generator().manual_seed(7))
    st = {}
    model(head, state={}, state_out=st)
    res = {}
    carry = dict(st)
    try:
        model(torch.tensor([[65]]), state=carry, state_out=carry)
        res["byte_at_tile_boundary"] = "ok"
    except Exception as e:  # noqa: BLE001 - the message is the result
        res["byte_at_tile_boundary"] = f"{type(e).__name__}: {e}"
        return res
    try:
        model(torch.tensor([[66]]), state=carry, state_out=carry)
        res["byte_after_boundary"] = "ok"
    except Exception as e:  # noqa: BLE001 - the message is the result
        res["byte_after_boundary"] = f"{type(e).__name__}: {e}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--out", default="speed.json")
    args = ap.parse_args()
    harness.pin_cpu()

    res = {"variants": {}, "decode_chunk": CHUNK,
           "decode_prefill": DECODE_PREFILL, "decode_bytes": DECODE_BYTES,
           "prefill_ts": list(PREFILL_TS), "repeats": args.repeats}
    for name in VARIANTS:
        model = build(name)
        rec = {"stem_params": n_stem_params(model),
               "total_params": sum(p.numel() for p in model.parameters()),
               "prefill_bytes_s": {}, "one_byte_decode": one_byte_decode(model)}
        for T in PREFILL_TS:
            rec["prefill_bytes_s"][str(T)] = round(prefill_rate(model, T, args.repeats), 1)
        rec["decode_bytes_s"] = round(decode_rate(model, args.repeats), 1)
        res["variants"][name] = rec
        print(name, json.dumps(rec), flush=True)

    b = res["variants"]["base"]
    res["overhead_pct"] = {}
    for name, rec in res["variants"].items():
        if name == "base":
            continue
        res["overhead_pct"][name] = {
            "prefill": {T: round(100 * (rec["prefill_bytes_s"][T]
                                        / b["prefill_bytes_s"][T] - 1), 2)
                        for T in b["prefill_bytes_s"]},
            "decode": round(100 * (rec["decode_bytes_s"] / b["decode_bytes_s"] - 1), 2),
            "params": rec["total_params"] - b["total_params"],
        }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
