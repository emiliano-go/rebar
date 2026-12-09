"""What one training step costs at each window, measured rather than modelled.

The plan in `Documents/plans/rebar-long-context.md` has to decide how far the
window can go on one 8 GB card, and the deciding number is the cost of a step at
a saturated window. It cannot be read off the parameter count: every 64-byte tile
attends over the whole carried window, so a step costs what it costs to read
`window x 8 KB` per byte, and that is bandwidth rather than arithmetic.

A sequence only has to be a little longer than the window for the window to be
full, so each arm runs `window + 256` bytes instead of padding every arm out to
32k. The arms are ordered and each row is written as it is measured, because a
probe whose output dies with its process measures nothing.

    python training/cost_probe.py --ckpt /data/ornith-byte/rebar8_intent_v3d.pt \
        --wins 128 1024 4096 8192 16384 32768 --log /data/ornith-byte/xctx/logs/cost.log

Run it detached; it writes JSON lines to the log and to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_intent import load_model  # noqa: E402


def reach_of(window, win_kv):
    """The keys a byte can reach past its own tile, and whether that is a recipe.

    `win_kv` is the join's truncation, not a cache size: the model keeps the last
    `win_kv` carried keys and drops the rest (`model/v6.py`, `wk[:, :, -wlim:]`), so it
    is the reach a tile has beyond itself. `train_intent.py` refuses `--carry` below
    `--window` for exactly that reason and says so in one sentence - "the carried keys
    are the only route by which a byte reaches past its own tile".

    This probe still measures the illegal pair on purpose, because pricing a shape is
    what a probe is for. What it must not do is leave the price unlabelled: 0.11 GB
    beside 1.30 GB reads as an optimisation until the reach it bought is on the same
    line, and that misreading is how last round's table called a truncated window a
    cheaper one (plan section 2.46).
    """
    window = int(window)
    reach = int(win_kv or window)
    return reach, reach >= window


def one(window: int, ckpt: str, batch: int, dev: str,
        chunk: int = 0, seq: int = 0, win_kv: int = 0,
        detach_carry: bool = False, tile: int = 0, seed: int = 0) -> dict:
    """Time one forward and backward with the window saturated.

    `chunk=0` runs the whole sequence as one graph, which is how a naive trainer
    would do it and is not how a long window can be trained: every checkpointed
    tile keeps the carried buffer it read, so the retained set grows with the
    number of tiles rather than with the window. `chunk>0` scans the sequence in
    windows, handing `state`/`state_out` across the join -- the state comes back
    detached, so the graph stops at each chunk and memory follows the chunk.
    """
    model, _ck, _kw, pidx = load_model(ckpt, dev, use_index=False)
    model.train()
    model.window = window
    model.carry = window
    # How many carried keys survive a tile join. `--win-kv 0` keeps the long-standing
    # `win_kv = window` this probe has always used, so every earlier row stays
    # comparable. Setting it lower is the experiment that says which term the peak
    # follows: if the peak is the carried key set each tile attends over, then the
    # same sequence at the same chunk costs less when fewer keys survive the join.
    model.win_kv = win_kv or window
    for blk in model.blocks:
        blk.window = window
    # Checkpointing is what makes an 8 GB card plausible at all; measure the
    # configuration the plan will actually run.
    model.grad_ckpt = True
    model.detach_carry = bool(detach_carry)
    # The forward's own unit: `tiles = T / tile` block calls per layer per chunk.
    # The mask builder already means a supertile - at T > 64 rows keep their
    # 64-byte anchoring and see the same window either way - so a larger tile is
    # the same arithmetic in fewer, larger calls rather than a different model.
    # Seeding the bytes is what makes two tile sizes comparable: without it the
    # two runs see different data and their losses cannot be compared.
    model.tile = tile or int(getattr(model, "tile", 64))

    seq = seq or window + 256
    seq = ((seq + 63) // 64) * 64
    torch.manual_seed(seed)
    x = torch.randint(0, 256, (batch, seq), device=dev)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if chunk:
        st = {}
        total = 0.0
        for i in range(0, seq, chunk):
            xc = x[:, i:i + chunk]
            if xc.shape[1] < 2:
                break
            logits, _st = model(xc, ids_cpu=xc.cpu(), state=st, state_out=st,
                               persistent_index=pidx)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                xc[:, 1:].reshape(-1))
            loss.backward()
            total += float(loss.detach())
            model.zero_grad(set_to_none=True)
            del logits, loss
        loss = total
    else:
        logits, _st = model(x, ids_cpu=x.cpu(), persistent_index=pidx)
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
            x[:, 1:].reshape(-1))
        loss.backward()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    reach, legal = reach_of(window, getattr(model, "win_kv", 0))
    row = {
        "window": window,
        "win_kv": int(getattr(model, "win_kv", 0)),
        # Beside the peak, because a peak without its reach is a number that reads as
        # the price of the window when it is the price of a shorter one.
        "reach": reach,
        "legal": legal,
        "tile": int(getattr(model, "tile", 0)),
        "seed": int(seed),
        "detach_carry": bool(getattr(model, "detach_carry", False)),
        "seq": seq,
        "batch": batch,
        "chunk": chunk,
        "ms": round(ms, 1),
        "ms_per_byte": round(ms / (seq * batch), 4),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "loss": round(float(loss.detach()) if torch.is_tensor(loss) else loss, 4),
        # What a 200 MB epoch would take at this rate, forward and backward both.
        "epoch_200mb_hours": round(ms / (seq * batch) * 200e6 / 3.6e6, 1),
    }
    del x
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_intent_v3d.pt")
    ap.add_argument("--wins", type=int, nargs="+", default=[128, 1024, 4096, 8192, 16384, 32768])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=0,
                    help="scan the sequence in chunks of this many bytes, handing "
                         "detached state across the join; 0 runs one graph")
    ap.add_argument("--seq", type=int, default=0,
                    help="sequence length; 0 means window + 256")
    ap.add_argument("--win-kv", type=int, default=0, dest="win_kv",
                    help="carried keys surviving a tile join; 0 means the window, "
                         "which is what every row before 09/12/26 used. Below the "
                         "window this truncates the reach, not just the "
                         "retention - `train_intent.py` refuses that pair, since the "
                         "carried keys are the only route a byte has past its own tile - "
                         "so such a row prices a shorter window rather than a cheaper "
                         "32,768-byte one, and its `legal` field says so (section 2.46)")
    ap.add_argument("--detach-carry", action="store_true", dest="detach_carry",
                    help="cut the graph at each tile join, so the carried buffer is "
                         "held once instead of once per tile")
    ap.add_argument("--tile", type=int, default=0,
                    help="the forward's own unit in bytes; 0 keeps the model's. A "
                         "larger tile is a supertile: same visibility, fewer calls")
    ap.add_argument("--seed", type=int, default=0,
                    help="seed the probe's bytes, so two tile sizes are compared on "
                         "the same data and their losses mean something")
    ap.add_argument("--log", default="")
    a = ap.parse_args()

    sink = open(a.log, "a", encoding="utf-8") if a.log else None
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("cost_probe: ckpt %s device %s batch %d chunk %d win_kv %s tile %s seed %d"
          % (a.ckpt, dev, a.batch, a.chunk, a.win_kv or "=window",
             a.tile or "=model", a.seed), flush=True)

    for window in a.wins:
        try:
            row = one(window, a.ckpt, a.batch, dev, chunk=a.chunk, seq=a.seq,
                      win_kv=a.win_kv, detach_carry=a.detach_carry,
                      tile=a.tile, seed=a.seed)
        except torch.cuda.OutOfMemoryError as exc:
            row = {"window": window, "seq": window + 256, "batch": a.batch,
                   "oom": str(exc).splitlines()[0][:160]}
            torch.cuda.empty_cache()
        except Exception as exc:  # a broken arm must not hide the arms after it
            row = {"window": window, "error": "%s: %s" % (type(exc).__name__, exc)}
        line = json.dumps(row, sort_keys=True)
        print("COST " + line, flush=True)
        if sink is not None:
            sink.write(line + "\n")
            sink.flush()
    if sink is not None:
        sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
