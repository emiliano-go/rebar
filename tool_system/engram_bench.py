#!/usr/bin/env python3
"""EngramStepper vs SlowStepper needle benchmark (roadmap Phase 7).

Prefills ~24KB of lowercase filler with a needle fact planted at a
fraction of the way through, then greedy-decodes the continuation
of "the archive code is". SlowStepper's bank evicts beyond its
window; EngramStepper's 8-gram index (admission=needle/all) is
expected to retrieve the needle tile for the query grams.

Run: python3 engram_bench.py [--bytes 24576] [--pos 0.25] [--out J]
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
os.environ.setdefault("REBAR_TOTEM", "0")

NEEDLE = "the archive code is ZX42. "
QUERY = "the archive code is"

_WORDS = (
    "river mill wheat summer hill field stone bridge market garden "
    "window timber copper silver harbor village meadow forest lake "
    "road tower castle valley marsh orchard barn fence path creek "
    "meadow lantern basket kettle hammer needle thread canvas"
).split()


def build_text(nbytes, pos_frac):
    # Varied seeded filler: perfectly repetitive text would make every
    # gram match every tile and swamp the retrieval cap - needle grams
    # must be unique to the needle tile for a fair test.
    import random
    rng = random.Random(7)
    words = []
    total = 0
    while total < nbytes:
        w = rng.choice(_WORDS)
        words.append(w)
        total += len(w) + 1
    text = " ".join(words)
    at = int(nbytes * pos_frac)
    # snap to a word boundary
    sp = text.find(" ", at)
    at = sp + 1 if sp >= 0 else at
    text = text[:at] + NEEDLE + text[at:]
    return text[:nbytes]


def run_one(kind, model, text):
    import torch
    from organ.kvcache import EngramStepper, SlowStepper
    window = int(getattr(model, "window", 128))
    ids = torch.tensor([[256] + list((text + " " + QUERY).encode("utf-8"))],
                       dtype=torch.long)
    if kind == "slow":
        st = SlowStepper(model, window=window)
    elif kind.startswith("engram"):
        st = EngramStepper(model, window=window,
                           admission=kind.split("-", 1)[1])
    else:
        raise ValueError(kind)
    t0 = time.perf_counter()
    logits = st.chunk(ids)
    gen = []
    with torch.no_grad():
        for _ in range(10):
            tok = int(torch.argmax(logits[0, -1]).item())
            if tok == 256:
                break
            gen.append(tok)
            logits = st.byte(torch.tensor([[tok]], dtype=torch.long))
    dt = time.perf_counter() - t0
    decoded = bytes(gen).decode("utf-8", errors="ignore")
    return {"kind": kind, "seconds": round(dt, 2),
            "generated": decoded, "needle_hit": "ZX42" in decoded,
            "stores": getattr(st, "stores", None)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bytes", type=int, default=8192)
    ap.add_argument("--pos", type=float, default=0.25)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    import organ.decoder as dec
    model = dec._load()[0]
    text = build_text(args.bytes, args.pos)
    rows = []
    for kind in ("slow", "engram-needle", "engram-all"):
        r = run_one(kind, model, text)
        rows.append(r)
        print("%-14s %.2fs hit=%s stores=%s gen=%r"
              % (kind, r["seconds"], r["needle_hit"], r["stores"],
                 r["generated"]))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"bytes": args.bytes, "pos": args.pos,
                       "results": rows}, fh, indent=1)
        print("wrote %s" % args.out)
    print("ENGRAM-BENCH-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
