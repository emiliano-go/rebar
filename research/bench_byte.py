"""Single-byte decode: can this card cross 200 bytes/s, and 2,000?

The measured 134.8 B/s is 7.42 ms for one byte. One byte is 17 MFLOP, which is
0.26 % of the card, so the byte is dispatch: 8 blocks of Python and 8 kernel
launches. This times the same 1-byte step three ways on identical weights,
after checking that each path gives the logits of a full prefill.

The check comes first for the usual reason: a step that changes the logits
measures another model, and a faster wrong answer is not a result.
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


def per_call(fn, reps, warm=2):
    """Shortest of reps single calls, so a slow first call is not averaged in."""
    for _ in range(warm):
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


def agree(m, dev, Cls, T=1400, seed=0, **kw):
    """Feed T bytes one at a time, compare each logit row with a full prefill."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 256, (1, T + 1), generator=g).to(dev)
    with torch.no_grad():
        ref = m(ids, ids_cpu=ids.cpu())
        if isinstance(ref, tuple):
            ref = ref[0]
        st = Cls(m, **kw)
        worst, ok = 0.0, 0
        for i in range(T + 1):
            lg = st.byte(ids[:, i:i + 1])[0, -1].float()
            b = ref[0, i].float()
            worst = max(worst, float((lg - b).abs().max()))
            ok += int(int(lg.argmax()) == int(b.argmax()))
    return {"max_absdiff": worst, "argmax_agree": round(ok / (T + 1), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/final_ts.pt")
    ap.add_argument("--ctx", default="512,2048")
    ap.add_argument("--reps", type=int, default=32)
    ap.add_argument("--engines", default="eager,default,reduce-overhead")
    ap.add_argument("--verify_T", type=int, default=1400)
    a = ap.parse_args()

    dev = os.environ.get("REBAR_DEV") or ("cuda" if torch.cuda.is_available() else "cpu")
    m = load(a.ckpt, dev)
    print(json.dumps({"event": "loaded", "dev": dev, "tile": m.tile,
                      "layers": len(m.blocks),
                      "params": sum(p.numel() for p in m.parameters())}), flush=True)

    plan = []
    for name in a.engines.split(","):
        if name == "eager":
            plan.append(("eager", Stepper, {}))
            continue
        kw = {"mode": "default" if name == "default" else name.split(":")[-1]}
        if name.startswith("nodyn:"):
            kw["dynamic"] = False
        plan.append((name, Compiled, kw))

    # A mixed-width stream burns dynamo's recompile budget, so each engine gets
    # its own model: the graph holds a pointer to the weights it traced.
    for name, Cls, kw in plan:
        fresh = load(a.ckpt, dev)
        v = agree(fresh, dev, Cls, T=a.verify_T, **kw)
        print(json.dumps({"event": "verify", "engine": name, **kw, **v}), flush=True)
        if v["max_absdiff"] > 2e-3 or v["argmax_agree"] < 1.0:
            print(json.dumps({"event": "rejected", "engine": name,
                              "why": "logits differ from a full prefill"}), flush=True)

    g = torch.Generator().manual_seed(7)
    for L in [int(x) for x in a.ctx.split(",")]:
        ids = torch.randint(0, 256, (1, L + 64), generator=g).to(dev)
        head = ids[:, :L]
        for name, Cls, kw in plan:
            fresh = load(a.ckpt, dev)
            st = Cls(fresh, **kw)
            with torch.no_grad():
                st.chunk(head)
                nxt = L
                fn = lambda st=st, nxt=nxt: st.byte(ids[:, nxt:nxt + 1])
                ms = per_call(fn, a.reps) * 1e3
            print(json.dumps({
                "event": "decode", "engine": name, **kw, "ctx": L, "bytes": 1,
                "ms_per_byte": round(ms, 4),
                "Bps": round(1e3 / ms, 1),
                "x_200": round(200 / (1e3 / ms), 2),
                "state_MB": round(sum(0 if k is None else k.numel() for k in
                                      (st.k if isinstance(st.k, list) else [st.k]))
                                  * 2 * 4 / 2 ** 20, 2),
            }), flush=True)


if __name__ == "__main__":
    main()
