"""Two questions that decide whether a stream can go faster than one byte a call.

A. DOES THE HEAD'S DRAFT AGREE WITH THE TRUNK?  Draft-and-verify only needs the
   head to agree with the trunk, never to be right about the answer: a draft the
   trunk rejects costs nothing, because the trunk's own byte is emitted instead.
   So the number that matters is argmax agreement at each offset, not accuracy.
   With agreement a_o at offset o, a round that feeds k draft bytes emits
   2 + a_1 + a_1a_2 + ... bytes at one call's cost, and 2 is the floor.

B. HOW MUCH OF A CALL IS LAUNCH OVERHEAD?  A 1-byte step over an 8.5 M-parameter
   model at 7.9 ms runs at about 2 GFLOP/s, four orders below what the card can
   do, so the call is almost all dispatch. The floor is measured rather than
   assumed: the same forward under a CUDA graph, with every shape fixed.

Both are measured, not inferred. Nothing here serves a byte to a user.

Usage:
    python spec_probe.py --ckpt /data/ornith-byte/runs/qa_mb4.pt \
                        --ckpt2 /data/ornith-byte/runs/qa_mb4w1.pt --n 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbhead                          # noqa: E402
import xtalk as X                      # noqa: E402
from xtalk_serve import load_arm, prompts   # noqa: E402

DEV = "cuda"


def agreement(model, ckpath: str, n: int, seq: int, phrs) -> list:
    """Argmax agreement between the head's offset o and the trunk, per offset.

    Byte at absolute position p is predicted by the trunk from the hidden at
    p-1 and by the head's offset o from the hidden at p-o. Both read the same
    hidden tensor, so the comparison is one stack operation per offset, and the
    rows are the real ones: no synthetic bytes and no answer-span filter, since
    a draft is verified on every byte the stream emits, not only on the answer.
    """
    k = int(getattr(getattr(model, "mb", None), "k", 1))
    rng = np.random.default_rng(11)
    rows = []
    for phr in phrs:
        hit = {o: 0 for o in range(2, k + 1)}
        tot = {o: 0 for o in range(2, k + 1)}
        for task in X.TASKS:
            specs = [(task, rng, phr, "honest", X.draw_payload(task, rng))
                     for _ in range(n)]
            ids, _m, _ap, _sp, _l = X.build_rows_spans(specs, seq)
            ids = ids.to(DEV)
            lg = X.forward(model, ids)
            hid = mbhead.hidden(model) if k > 1 else None
            B, T = ids.shape
            for o in range(2, k + 1):
                h = torch.nn.functional.linear(hid + model.mb.depth[o - 2],
                                               model.emb.weight).argmax(-1)
                # head at position p-o predicts byte p; the trunk's vote for the
                # same byte sits at p-1, so align the two by shifting one place
                a = h[:, :T - o].float()
                b = lg[:, o - 1:T - 1].argmax(-1).float()
                hit[o] += int((a == b).sum())
                tot[o] += B * (T - o)
            del lg, hid
        rows.append({"stage": "agreement", "ckpt": os.path.basename(ckpath),
                     "phr": phr, "k": k, "bytes": tot[2] if tot else 0,
                     **{f"a{o}": round(hit[o] / max(1, tot[o]), 4)
                        for o in sorted(hit)}})
    return rows


def emit_expect(a: dict, k: int) -> dict:
    """Bytes per round, and the rate it implies at a fixed cost per call."""
    e = 1.0                      # the trunk's own first byte is always emitted
    prod, steps = 1.0, []
    for o in range(2, k + 1):
        prod *= a.get(f"a{o}", 0.0)
        steps.append(round(prod, 4))
    e += sum(steps)
    return {"expect_bytes_per_round": round(e, 3),
            "accept_tail": steps}


def launch_floor(model, seq: int, ms_per_call: float, reps: int) -> list:
    """Eager single-byte forward against the same forward under a CUDA graph.

    The stateful path cannot be captured as it stands, because it returns fresh
    tensors from torch.cat on every call and a graph replays into fixed buffers.
    So this measures the stateless forward, which is the floor a static-state
    implementation could reach, and reports it as a bound rather than a result.
    """
    out = []
    ids = torch.full((1, 1), 65, dtype=torch.long, device=DEV)
    cpu = ids.cpu()
    with torch.no_grad():
        for _ in range(3):
            model(ids, ids_cpu=cpu, persistent_index=None)
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(20):
            model(ids, ids_cpu=cpu, persistent_index=None)
        ev1.record()
        torch.cuda.synchronize()
        eager = ev0.elapsed_time(ev1) / 20
    out.append({"stage": "floor", "path": "eager_1byte", "ms": round(eager, 3)})
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model(ids, ids_cpu=cpu, persistent_index=None)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _ = model(ids, ids_cpu=cpu, persistent_index=None)
        for _ in range(3):
            g.replay()
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(20):
            g.replay()
        ev1.record()
        torch.cuda.synchronize()
        graph = ev0.elapsed_time(ev1) / 20
        out.append({"stage": "floor", "path": "cuda_graph_1byte",
                    "ms": round(graph, 3),
                    "speedup_vs_eager": round(eager / graph, 2)})
    except Exception as exc:                     # noqa: BLE001
        out.append({"stage": "floor", "path": "cuda_graph_1byte",
                    "error": f"{type(exc).__name__}: {exc}"[:200]})
    out.append({"stage": "floor", "path": "stateful_1byte",
                "ms": round(ms_per_call, 3)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt2")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()

    rows = []
    for path in [a.ckpt] + ([a.ckpt2] if a.ckpt2 else []):
        model, ck = load_arm(path)
        k = int(ck.get("multi_byte", 1))
        mix = tuple(ck.get("phrasing_mix", (0,)))
        phrs = sorted({int(mix[0]), int(ck.get("phrasing_held_out", 1))})
        rows.append({"stage": "setup", "ckpt": os.path.basename(path),
                     "multi_byte": k, "phrs": phrs})
        print(json.dumps(rows[-1]), flush=True)
        got = agreement(model, path, a.n, a.seq, phrs)
        for r in got:
            rows.append(r)
            print(json.dumps(r), flush=True)
            rows.append({"stage": "expect", "ckpt": r["ckpt"], "phr": r["phr"],
                         "k": k, **emit_expect(r, k)})
            print(json.dumps(rows[-1]), flush=True)
        if path == a.ckpt:
            # one stateful call, so the launch floor is compared against the
            # thing that actually serves bytes
            name = X.skill_label("upper")
            one = prompts("upper", 0, b"aaaaa", name)
            from xtalk_serve import generate, timing
            t = timing(model, [one], n_gen=8, k=1, reps=a.reps)
            rows.append(t)
            print(json.dumps(t), flush=True)
            for r in launch_floor(model, a.seq, t["ms_per_call"], a.reps):
                rows.append(r)
                print(json.dumps(r), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
