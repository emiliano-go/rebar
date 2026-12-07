"""One stream, one byte at a time, as fast as the call cost allows.

Two levers, measured separately and then together, on rows that all differ --
different tasks, different payloads, different lengths, nothing batched. That is
the serving case: every stream has its own question and its own context, so no
row can be grouped with another and no byte is shared between them.

LEVER 1, FEWER CALLS PER BYTE. The multi-byte head is a draft, never an answer.
A round feeds k drafted bytes in one call; the trunk's logits over that chunk say
which drafts it agrees with; the round commits the longest agreeing prefix. Every
committed byte is a trunk argmax over a verified prefix, so the served stream is
the k=1 stream by construction, and how many bytes one call carries is decided by
agreement rather than by the head being right.

The rejected drafts are the whole story, and the first version of this got it
wrong: it also committed the trunk's byte at the position of the first draft it
rejected, which looked free. It is not. That byte never entered the chunk, so the
position after it is conditioned on a byte the stream never had -- the logits
there, and the hidden behind them, belong to a sequence that does not exist. The
`audit` gate catches exactly this by rebuilding the state from scratch after every
round; it reports 8.8 nats of disagreement for the free-byte version, which no
arithmetic reordering can produce. So a round commits p+1 bytes, where p is the
number of drafts that matched, and the byte after them is carried as the next
round's first draft instead of being emitted for free.

LEVER 2, A CHEAPER CALL. step_cost.py measures 1,077 kernel launches per byte,
two-thirds of the call in dispatch and the rest launch latency at 1.9 us a launch,
so precision is not the lever (bf16 measured 0.84x). Fusion is: the same step
under torch.compile reads 6.15 -> 1.68 ms at a fixed shape. The state is
flattened into arguments before compiling, because a compiled graph that closed
over the state dict would replay against stale buffers.

Rollback: a rejected draft must not stay in the KV window. The window is a
functional cat-and-slice, so dropping the last positions is a slice of the same
tensors plus a corrected counter. state_check.py proves that window equals the
window a fresh prefill builds, to 3e-06 over all 8 layers.

Usage:
    python faststream.py --ckpt /data/ornith-byte/runs/qa_mb4.pt --k 4 --audit 4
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


class Stepper:
    """The carried decode state, as arguments rather than a captured dict."""

    def __init__(self, model, compile_step: bool = False):
        self.model = model
        self.st = None
        self.fn = (torch.compile(self._advance, dynamic=True) if compile_step
                   else self._advance)

    def prime(self, row: bytes) -> None:
        ids = torch.tensor([list(row)], dtype=torch.long, device=DEV)
        st: dict = {}
        with torch.no_grad():
            self.model(ids, ids_cpu=ids.cpu(), persistent_index=None,
                       state=st, state_out=st)
        self.st = st

    def _advance(self, chunk, *flat_and_t):
        *flat, t = flat_and_t
        st = dict(self.st)
        st["wbufs"] = [(flat[2 * i], flat[2 * i + 1])
                       for i in range(len(flat) // 2)]
        st["t"] = t
        out: dict = {}
        lg = self.model(chunk, ids_cpu=chunk.cpu(), persistent_index=None,
                        state=st, state_out=out)[0]
        hid = mbhead.hidden(self.model)
        return (lg.float(), hid.float(),
                *[x for kv in out["wbufs"] for x in kv], out["t"])

    def advance(self, chunk: torch.Tensor):
        args = [chunk]
        for k, v in self.st["wbufs"]:
            args += [k, v]
        res = self.fn(*args, self.st["t"])
        flat = list(res[2:-1])
        self.st["wbufs"] = [(flat[2 * i], flat[2 * i + 1])
                            for i in range(len(flat) // 2)]
        self.st["t"] = int(res[-1])
        return res[0], res[1], self.st["t"]

    def rollback(self, keep: int, consumed: int) -> None:
        """Keep only the first `keep` positions of the last chunk."""
        drop = consumed - keep
        if drop <= 0:
            return
        self.st["wbufs"] = [(k[:, :, :-drop], v[:, :, :-drop])
                            for k, v in self.st["wbufs"]]
        self.st["t"] = self.st["t"] - drop


@torch.no_grad()
def draft(model, hid_last: torch.Tensor, k: int):
    """Offsets 2..k from one hidden: the speculative bytes, in order."""
    return torch.stack([torch.nn.functional.linear(
        hid_last + model.mb.depth[o - 2], model.emb.weight).argmax(-1)
        for o in range(2, k + 1)], dim=0)


@torch.no_grad()
def run(model, row: bytes, n_gen: int, k: int, compile_step: bool = False) -> dict:
    """Serve one row: a call per round, committing the drafts the trunk agrees with."""
    sp = Stepper(model, compile_step)
    sp.prime(row[:-1])
    first = torch.tensor([[row[-1]]], dtype=torch.long, device=DEV)
    lg, hid, _t = sp.advance(first)
    pend, pend_h = int(lg[0, 0].argmax()), hid[0, 0]
    out, calls = [], 1
    acc = {o: [0, 0] for o in range(2, k + 1)}
    while len(out) < n_gen:
        d = [pend]
        if k > 1:
            d += [int(x) for x in draft(model, pend_h[None], k)[:, 0]]
        d = d[:k]
        lg, hid, _t = sp.advance(torch.tensor([d], dtype=torch.long, device=DEV))
        calls += 1
        p = 0
        for j in range(1, len(d)):
            ok = int(lg[0, j - 1].argmax()) == d[j]
            acc[j + 1][1] += 1
            acc[j + 1][0] += int(ok)
            if not ok:
                break
            p = j
        commit = d[:p + 1]
        sp.rollback(len(commit), len(d))
        pend, pend_h = int(lg[0, p].argmax()), hid[0, p]
        out.extend(commit)
        if X.MARK_E in commit:
            # a round can carry the terminator and the drafts that follow it; the
            # stream ends at the terminator, not at the end of the round
            out = out[:out.index(X.MARK_E) + 1]
            break
    return {"bytes": bytes(out[:n_gen]), "calls": calls, "k": k,
            "acc": {o: (round(v[0] / v[1], 4) if v[1] else None)
                    for o, v in acc.items()}}


@torch.no_grad()
def ref(model, row: bytes, n_gen: int) -> tuple:
    """The k=1 stream, with the top-two gap behind every byte it emits.

    A merged call does the same arithmetic in a different order, so its logits
    differ from the single-step logits by about 1e-05. That is only visible where
    the top two bytes are nearly tied, so a disagreement between the two paths has
    to be read against that gap: a small gap is reordering, a large gap is a hole.
    """
    sp = Stepper(model, False)
    sp.prime(row[:-1])
    lg, _hid, _t = sp.advance(torch.tensor([[row[-1]]], dtype=torch.long,
                                           device=DEV))
    out, gaps = [], []
    while len(out) < n_gen:
        nxt = int(lg[0, 0].argmax())
        top2 = [float(x) for x in lg[0, 0].topk(2).values]
        out.append(nxt)
        gaps.append(round(top2[0] - top2[1], 6))
        if nxt == X.MARK_E:
            break
        lg, _hid, _t = sp.advance(torch.tensor([[nxt]], dtype=torch.long,
                                               device=DEV))
    return bytes(out), gaps


@torch.no_grad()
def audit(model, row: bytes, n_gen: int, k: int) -> list:
    """Rebuild the state from scratch after every round and compare.

    Exactness is an invariant of the committing logic, not an expectation: every
    committed byte is a trunk argmax, so a trunk that continues from the committed
    prefix must agree with the trunk that carried the state. A disagreement means
    the carried state holds a byte that was never committed, which no amount of
    acceptance tuning can fix.
    """
    sp = Stepper(model, False)
    sp.prime(row[:-1])
    lg, hid, _t = sp.advance(torch.tensor([[row[-1]]], dtype=torch.long,
                                          device=DEV))
    pend, pend_h = int(lg[0, 0].argmax()), hid[0, 0]
    out, log = [], []
    while len(out) < n_gen:
        d = [pend]
        if k > 1:
            d += [int(x) for x in draft(model, pend_h[None], k)[:, 0]]
        d = d[:k]
        lg, hid, _t = sp.advance(torch.tensor([d], dtype=torch.long, device=DEV))
        p = 0
        for j in range(1, len(d)):
            if int(lg[0, j - 1].argmax()) == d[j]:
                p = j
            else:
                break
        commit = d[:p + 1]
        sp.rollback(len(commit), len(d))
        pend, pend_h = int(lg[0, p].argmax()), hid[0, p]
        out.extend(commit)
        if X.MARK_E in commit:
            log.append({"p": p, "commit": list(commit), "eot": True})
            break
        fresh, gap = ref(model, row + bytes(out), 1)
        log.append({"p": p, "commit": list(commit), "carried_next": pend,
                    "fresh_next": fresh[0], "agree": pend == fresh[0],
                    "gap": gap[0]})
    return log


def bench(model, rows, n_gen: int, k: int, compile_step: bool,
          reps: int) -> dict:
    best, got = None, None
    for _ in range(reps):
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        ev0.record()
        got = [run(model, r, n_gen, k, compile_step) for r in rows]
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1)
        best = ms if best is None else min(best, ms)
    calls = sum(g["calls"] for g in got)
    nbytes = sum(len(g["bytes"]) for g in got)
    return {"stage": "bench", "k": k, "compiled": compile_step,
            "streams": len(rows), "calls": calls, "bytes": nbytes,
            "ms_per_call": round(best / calls, 3),
            "bytes_per_call": round(nbytes / calls, 3),
            "bytes_per_s_per_stream": round(nbytes * 1000 / best),
            "trunk_bytes_per_s": round(1000 / (best / calls)),
            "checks": [g["acc"] for g in got[:2]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", default="4")
    ap.add_argument("--n_gen", type=int, default=16)
    ap.add_argument("--streams", type=int, default=6)
    ap.add_argument("--exact_per_task", type=int, default=2)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--audit", type=int, default=0)
    ap.add_argument("--no_bench", action="store_true")
    ap.add_argument("--compile_bench", action="store_true")
    ap.add_argument("--pad", type=int, default=0)  # synthetic row length
    ap.add_argument("--out")
    a = ap.parse_args()
    model, ck = load_arm(a.ckpt)
    head = int(ck.get("multi_byte", 1))
    rows_out = [{"stage": "setup", "ckpt": os.path.basename(a.ckpt),
                 "multi_byte": head,
                 "params": sum(p.numel() for p in model.parameters())}]
    print(json.dumps(rows_out[-1]), flush=True)

    mix = tuple(ck.get("phrasing_mix", (0,)))
    phr = int(ck.get("phrasing_held_out", 1))
    if phr in mix:
        phr = int(mix[0])
    rng = np.random.default_rng(7)

    def rows_for(tasks, per: int) -> list:
        out = []
        for task in tasks:
            for _ in range(per):
                # the skill label belongs to the task: a row that names the wrong
                # skill is not a hard row, it is not the task at all
                out.append(prompts(task, phr, X.draw_payload(task, rng),
                                   X.skill_label(task)))
        return out

    if a.audit:
        for task in X.TASKS:
            row = rows_for([task], 1)[0]
            log = audit(model, row, a.n_gen, int(a.audit))
            bad = [r for r in log if r.get("agree") is False]
            rows_out.append({"stage": "audit", "task": task,
                             "rounds": len(log), "disagree": len(bad),
                             "first": bad[0] if bad else None})
            print(json.dumps(rows_out[-1]), flush=True)
    else:
        ks = [int(x) for x in str(a.k).split(",") if x.strip()]
        if not a.no_bench:
            streams = rows_for(X.TASKS[:a.streams], 1)
            if a.pad:
                # timing only: the cost depends on the shapes a call sees, not on
                # what the bytes mean, so a synthetic long row measures the
                # regime where the carried window has saturated and every call
                # has the same shape
                streams = [(streams[0] * (a.pad // len(streams[0]) + 1))[:a.pad]]
            rows_out.append({"stage": "streams", "phr": phr,
                             "lens": sorted({len(s) for s in streams})})
            print(json.dumps(rows_out[-1]), flush=True)
            for k in ks:
                for comp in ((False, True) if a.compile_bench else (False,)):
                    r = bench(model, streams, a.n_gen, k, comp, a.reps)
                    rows_out.append(r)
                    print(json.dumps(r), flush=True)
        # exactness: every served byte is the k=1 byte, up to arithmetic order
        many = rows_for(X.TASKS, a.exact_per_task)
        base = [ref(model, r, a.n_gen) for r in many]
        for k in ks:
            got = [run(model, r, a.n_gen, k)["bytes"] for r in many]
            nbytes = sum(len(b[0]) for b in base)
            div = [(i, next((j for j, (x, y) in enumerate(zip(got[i], base[i][0]))
                             if x != y), min(len(got[i]), len(base[i][0]))))
                   for i in range(len(many)) if got[i] != base[i][0]]
            gaps = [base[i][1][j] for i, j in div if j < len(base[i][1])]
            rows_out.append({"stage": "exact", "k": k, "of": len(many),
                             "same_as_k1": len(many) - len(div),
                             "bytes": nbytes,
                             "flip_rate": round(len(div) / max(1, nbytes), 4),
                             "gap_at_flip": sorted(gaps)[:6]})
            print(json.dumps(rows_out[-1]), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows_out) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
