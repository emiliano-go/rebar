"""What a draft actually buys: the speculative verify on this checkpoint.

§97 measured one compiled byte at 2.13 ms and a 64-wide teacher-forced call at
0.027 ms per byte. Those two numbers do not combine into a generation rate
without a draft, and the projection in §97 said so without pricing it. This
measures the missing term on this checkpoint, with drafts that need no training.

The accounting is what makes the number usable. A round feeds k drafted bytes in
one call and emits the accepted prefix plus one correction byte, so

    ms/byte = call_ms(k) / (accepted + 1)

The first draft byte is free: the model's own last row already predicts it. The
correction byte is the one that costs, because it is emitted and not fed, so the
next round pays a call whose first byte is that re-feed and not a new byte.
New bytes per round are therefore the accepted count, and the +1 above is the
first round only. On a stream of any length the rate is call_ms(k)/mean(a).

The old answer to "why not batch" was that call_ms sat at 6.3 ms whatever k was,
so width alone bought nothing. Compiled k=64 is 1.73 ms, which moves the floor
and makes the crossover a question about call_ms(k), not about width for its own
sake. So call_ms is measured by width, not extrapolated.

Every rollout is checked by emitting the same bytes as serial greedy decoding in
the same process. A speculative loop that runs faster and emits other bytes
measures a different model.

Drafts are the strategies available with no second checkpoint: repeat the last
byte, copy the last k bytes of history, all zeros, and the true stream as an
upper bound. The oracle row is not a proposal, it is the harness's own invariant:
if the oracle does not accept every drafted byte, the acceptance accounting is
wrong and no other row means anything.
"""
import argparse
import json
import os
import sys
import time

import torch

from kvcache import Compiled, Stepper


def load(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    from say import build
    return build(ck, dev)


def trunc(st, drop: int) -> None:
    """Give back KV rows for drafted bytes that were not accepted.

    A round feeds k bytes but keeps only the accepted ones; the correction byte
    is re-fed next round as the zero-th draft byte, so it gets its own row then.
    Only the tail moves, so the head-drop that KEEP already did stays valid.
    """
    if drop <= 0:
        return
    if isinstance(st.k, list):
        for li in range(len(st.k)):
            st.k[li] = st.k[li][:, :, :st.k[li].shape[2] - drop]
            st.v[li] = st.v[li][:, :, :st.v[li].shape[2] - drop]
    else:
        st.k = st.k[:, :, :, :st.k.shape[3] - drop]
        st.v = st.v[:, :, :, :st.v.shape[3] - drop]
    st.t -= drop


def greedy(m, head, n: int, dev: str):
    """Serial greedy continuation of head, the stream every loop must reproduce."""
    st = Stepper(m)
    out = []
    with torch.no_grad():
        lg = st.chunk(head)[:, -1]
        for _ in range(n):
            b = int(lg.argmax(-1))
            out.append(b)
            lg = st.byte(torch.tensor([[b]], device=dev))[:, -1]
    return out


def fill(strat: str, n: int, hist, gt, pos: int):
    """n draft bytes from strategy, knowing only hist (the prompt plus emitted)."""
    if strat == "zeros":
        return [0] * n
    if strat == "run":
        return [hist[-1]] * n
    if strat == "copy":
        return (hist + hist)[-n:] if n else []
    if strat == "oracle":
        return gt[pos:pos + n]
    raise SystemExit(f"unknown strategy {strat}")


def rollout(Cls, m, head, gt, k: int, strat: str, budget: int, dev: str, **kw):
    """The real loop: draft k bytes, one call, accept the prefix, emit the rest.

    Two accounting facts decide whether the rate is real. The first draft byte is
    free, because the model's own last row already predicts it, so a round always
    accepts at least one. And the correction byte is emitted but not fed, so the
    next round's first byte re-emits it: genuinely new bytes per round are
    ``a``, not ``a + 1``. Counting the re-feed twice would inflate every rate in
    the log by (a+1)/a and nothing else would notice, so it is asserted.
    """
    st = Cls(m, **kw)
    acc = []
    refed = 0
    with torch.no_grad():
        lg = st.chunk(head)[:, -1]
        hist = [int(x) for x in head[0].tolist()]
        out, spent = [], 0.0
        dstart = 0      # stream index of d[0], which is where the carried state ends
        exact = True

        def call(ids):
            nonlocal spent
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = st.chunk(ids)
            torch.cuda.synchronize()
            spent += time.perf_counter() - t0
            return logits

        while len(out) < budget:
            d0 = int(lg.argmax(-1))
            if strat == "self":
                # One warm call from the same state proposes the tail, then the
                # rows it wrote are handed back so the verify starts where the
                # warm call did. Only the tail moves, and the rows KEEP dropped
                # were already older than the visible window.
                warm = call(torch.tensor([[d0] + [0] * (k - 1)], device=dev))
                trunc(st, k)
                tail = warm[0].argmax(-1).tolist()[:k - 1]
            else:
                tail = fill(strat, k - 1, hist, gt, dstart + 1)
            d = [d0] + tail
            logits = call(torch.tensor([d], device=dev))
            pred = logits[0].argmax(-1).tolist()
            a = 1
            while a < k and d[a] == pred[a - 1]:
                a += 1
            em = d[:a] + [pred[a - 1]]
            if dstart:
                refed += 1
                if out[-1] != d[0]:
                    exact = False        # the re-fed byte is not the pending one
            new = em[1:] if dstart else em
            if new != gt[len(out):len(out) + len(new)]:
                exact = False
            out.extend(new)
            hist.extend(new)
            acc.append(a)
            lg = logits[0, a - 1]
            trunc(st, k - a)
            dstart += a
    return {"acc": acc, "out": out, "exact": exact, "sec": spent, "refed": refed}


def call_cost(Cls, m, head, k: int, dev: str, reps: int = 12, **kw):
    """Shortest k-byte call on a full buffer, so the steady graph is the one timed.

    t has to stay on a 64-byte boundary between calls or Stepper.byte refuses,
    which is why k is a power of two at most 64.
    """
    st = Cls(m, **kw)
    g = torch.Generator().manual_seed(11)
    ids = torch.randint(0, 256, (1, k), generator=g).to(dev)
    with torch.no_grad():
        st.chunk(head)
        st.byte(ids)
        st.byte(ids)
        torch.cuda.synchronize()
        best = float("inf")
        for _ in range(reps):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            st.byte(ids)
            torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
    return best * 1e3


def head_bytes(spec: str, dev: str, n: int = 2048):
    if spec == "random":
        g = torch.Generator().manual_seed(0)
        return torch.randint(0, 256, (1, n), generator=g).to(dev)
    if spec.startswith("file:"):
        path = spec[5:]
        with open(path, "rb") as f:
            f.seek(n)                      # past the module docstring
            raw = f.read(n)
        if len(raw) < n:
            raise SystemExit(f"{path} has {len(raw)} bytes at offset {n}, need {n}")
        return torch.tensor([[b for b in raw]], device=dev)
    raise SystemExit(f"unknown head {spec}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--heads", default="random,file:rebar/xcode.py")
    ap.add_argument("--T", type=int, default=256, help="ground-truth bytes")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--budget_compiled", type=int, default=48)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    dev = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    k = a.k
    # A round drafts k bytes and hands the rejected ones back, so the carry has to
    # hold the visible window (window + band) plus a whole round.
    keep = 128 + 64 + k
    sink = open(a.out, "w") if a.out else sys.stdout

    def emit(obj):
        line = json.dumps(obj)
        sink.write(line + "\n")
        sink.flush()
        if a.out:
            print(line, flush=True)

    m = load(a.ckpt, dev)
    emit({"event": "loaded", "k": k, "keep": keep, "dev": dev, "tile": m.tile,
          "layers": len(m.blocks), "params": sum(p.numel() for p in m.parameters())})

    for spec in a.heads.split(","):
        head = head_bytes(spec, dev)
        gt = greedy(m, head, a.T, dev)
        emit({"event": "gt", "head": spec, "n": len(gt), "first8": gt[:8]})

        for name, Cls, kw in (("eager", Stepper, {"keep": keep}),
                              ("compiled", Compiled, {"mode": "default", "keep": keep})):
            try:
                ms = call_cost(Cls, m, head, k, dev, reps=a.reps, **kw)
                emit({"event": "cost", "head": spec, "engine": name, "k": k,
                      "call_ms": round(ms, 4), "ms_per_byte": round(ms / k, 4),
                      "Bps_teacher": round(1e3 * k / ms, 1)})
            except ValueError as e:
                emit({"event": "cost_refused", "head": spec, "engine": name,
                      "k": k, "why": str(e)})

            budget = a.budget if name == "eager" else a.budget_compiled
            for strat in ("oracle", "self", "copy", "run", "zeros"):
                r = rollout(Cls, m, head, gt, k, strat, budget, dev, **kw)
                pick = r["acc"]
                hist = {str(v): pick.count(v) for v in sorted(set(pick))}
                emit({"event": "rollout", "head": spec, "engine": name, "k": k,
                      "strat": strat, "calls": len(pick), "emitted": len(r["out"]),
                      "acc_hist": hist, "min_acc": min(pick), "max_acc": max(pick),
                      "mean_E": round(len(r["out"]) / len(pick), 4),
                      "refed": r["refed"],
                      "exact": r["exact"],
                      "Bps": round(len(r["out"]) / r["sec"], 1)})
                if not r["exact"]:
                    emit({"event": "MISMATCH", "head": spec, "engine": name,
                          "k": k, "strat": strat,
                          "why": "emitted bytes differ from serial greedy"})
    if a.out:
        sink.close()


if __name__ == "__main__":
    main()
