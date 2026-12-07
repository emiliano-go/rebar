"""Per-stream decode cost, and what draft-and-verify is worth here.

A single stream whose context differs from every other stream's cannot be
batched: padding changes the bytes, which `xtalk_serve.checks` measures. So the
only lever left is the cost of one call and the number of calls per byte.

  A  profile one carried-state decode step: how many kernels, which, and how
     much of the wall time is launch overhead rather than arithmetic
  B  draft-and-verify on the trained multi-byte head: the head proposes k bytes
     from one hidden state, the trunk scores all k positions in ONE call and the
     accepted run length is what replaces k calls with one. This is the only
     exact speed-up available to a single stream, so its yield is the number
     that decides whether it is worth wiring into serving
  C  the same step again with the weights cast to bf16, to separate arithmetic
     from overhead: if the cost is launches, dtype changes nothing

Every number is measured on this card with carried state, so nothing here is a
recollection of an earlier run.
"""

import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbhead                          # noqa: E402
import xtalk as X                      # noqa: E402
import xtalk_serve as S                # noqa: E402

DEV = "cuda"
CKPT = "/data/ornith-byte/runs/qa_mb4w1.pt"   # trained head, weight 0.1


def row_for(model, task, phr, seed):
    # draw_payload draws with numpy's integers(), so the generator must be one.
    rng = np.random.default_rng(seed)
    payload = X.draw_payload(task, rng)
    return S.prompts(task, phr, payload, X.skill_label(task))


@torch.no_grad()
def prefill(model, row):
    """Consume the whole prompt; return (state, last logits, last hidden)."""
    ids = torch.tensor([list(row)], dtype=torch.long, device=DEV)
    st = {}
    lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=None,
                  state=st, state_out=st)
    hlast = mbhead.hidden(model)[:, -1]
    return ids, st, lg[:, -1], hlast


@torch.no_grad()
def step(model, st, byte):
    """One carried-state step: consume `byte`, return (state, logits, hidden)."""
    ids = torch.tensor([[byte]], dtype=torch.long, device=DEV)
    lg, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=None,
                  state=st, state_out=st)
    return st, lg[:, -1], mbhead.hidden(model)[:, -1]


def part_a_profile(model, row, n_steps=24):
    """Wall time per step, then how many kernels that step launches."""
    _, st, lg, _ = prefill(model, row)
    nxt = int(lg[0].argmax())
    for _ in range(6):                      # warm up allocator and kernels
        st, lg, _ = step(model, st, nxt)
        nxt = int(lg[0].argmax())
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ev0.record()
    for _ in range(n_steps):
        st, lg, _ = step(model, st, nxt)
        nxt = int(lg[0].argmax())
    ev1.record()
    torch.cuda.synchronize()
    ms = ev0.elapsed_time(ev1) / n_steps

    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(4):
            st, lg, _ = step(model, st, nxt)
            nxt = int(lg[0].argmax())
        torch.cuda.synchronize()
    evts = [e for e in prof.key_averages()
            if getattr(e, "self_device_time_total", 0) > 0]
    evts.sort(key=lambda e: -e.self_device_time_total)
    total_us = sum(e.self_device_time_total for e in evts)
    calls = sum(e.count for e in evts)
    top = [(e.key[:44], e.count, e.self_device_time_total / max(e.count, 1))
           for e in evts[:8]]
    return {"ms_per_step": round(ms, 3),
            "kernels_per_step": round(calls / 4, 1),
            "device_us_per_step": round(total_us / 4, 1),
            "top": top}


@torch.no_grad()
def part_b_accept(model, rows, k=6):
    """Draft k from one state; one trunk call verifies all k.

    The head reads the hidden state at the last prompt byte and proposes bytes
    t+1..t+k. The trunk is then given [d1..dk] in a single call, so its logits
    at position j are the authoritative prediction for t+j+1. A draft that does
    not match its verifier ends the accepted run, which is why the yield is the
    leading-match length and not the per-offset hit rate.
    """
    hits = [0] * (k + 1)
    seen = [0] * (k + 1)
    runs = []
    for row in rows:
        ids, st, lg, hlast = prefill(model, row)
        # head offsets 1..k are the bytes for t+1..t+k. Offset 1 is the trunk
        # head by construction, so it is not a guess and must not be counted as
        # one: it is the byte the trunk would have emitted anyway.
        # The head returns (K, B, V): index the offset axis, then the batch.
        # Taking [0] straight after argmax reads the batch row instead and
        # yields a single byte, which silently empties the acceptance table.
        d = model.mb.logits(hlast, model.emb.weight).argmax(-1)[:, 0].tolist()[:k]
        nxt = int(lg[0].argmax())
        draft = [nxt] + d[1:]                # bytes t+1 .. t+k, no duplicate
        ver = torch.tensor([draft], dtype=torch.long, device=DEV)
        st2 = dict(st)
        lgv, _ = model(ver, ids_cpu=ver.cpu(), persistent_index=None,
                       state=st2, state_out=st2)
        # lgv[0, i] is the verifier's byte for t+2+i, i.e. its verdict on
        # draft[i+1]. A run ends at the first draft the verifier disagrees with.
        run = 1
        for i in range(len(draft) - 1):
            j = i + 1
            seen[j] += 1
            ok = int(lgv[0, i].argmax()) == int(draft[j])
            hits[j] += int(ok)
            if ok and run == j:
                run = j + 1
        runs.append(run)
    rate = [(round(hits[j] / seen[j], 3) if seen[j] else None)
            for j in range(k + 1)]
    mean_run = sum(runs) / len(runs)
    return {"accept_by_offset": rate, "mean_accepted_run": round(mean_run, 3),
            "bytes_per_call": round(mean_run, 3),
            "n_rows": len(rows)}


@torch.no_grad()
def part_c_bf16(model, row, n_steps=24):
    m16 = model.to(torch.bfloat16)
    try:
        _, st, lg, _ = prefill(m16, row)
        nxt = int(lg[0].argmax())
        for _ in range(6):
            st, lg, _ = step(m16, st, nxt)
            nxt = int(lg[0].argmax())
        torch.cuda.synchronize()
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(n_steps):
            st, lg, _ = step(m16, st, nxt)
            nxt = int(lg[0].argmax())
        ev1.record()
        torch.cuda.synchronize()
        return round(ev0.elapsed_time(ev1) / n_steps, 3)
    except Exception as exc:                    # noqa: BLE001
        return f"error:{exc}"
    finally:
        model.to(torch.float32)


@torch.no_grad()
def part_d_graph(model, row, n_gen=24, W=128):
    """The same windowed decode, once eager and once under a CUDA graph.

    Section A measures 558 kernel launches for one step but only 1.09 ms of
    device time, so the step is bound by host-side launch cost and not by
    arithmetic. A graph records those launches once and replays them as a
    single submission, which is the only lever that changes the cost of a call
    rather than the number of calls.

    This uses a sliding window with no carried state so every step has one
    fixed shape -- a graph cannot be captured over a shape that changes as the
    stream grows. Exactness is therefore graph against eager *on the same
    window*, which is the only comparison that isolates capture from a change
    of algorithm.
    """
    pad = X.PAD
    inbuf = torch.full((1, W), pad, dtype=torch.long, device=DEV)
    # Pinned, because a graph may not copy an unpinned host tensor: capture
    # records the copy as device work and a pageable source would have to sync.
    cpu = torch.full((1, W), pad, dtype=torch.long, pin_memory=True)
    out = {}

    def fill(pref, i):
        """Put the W bytes ending at position i into the static buffers."""
        lo = max(0, i - W + 1)
        w = pref[lo:i + 1]
        inbuf.fill_(pad)
        cpu.fill_(pad)
        t = torch.tensor(w, dtype=torch.long)
        inbuf[0, W - len(w):] = t.to(DEV)
        cpu[0, W - len(w):] = t

    def eager():
        lg, _ = model(inbuf, ids_cpu=cpu, persistent_index=None)
        return lg

    def run_loop(use_graph):
        """Decode n_gen bytes, timing every step. Returns (ms/step, bytes)."""
        pref = list(row)
        for _ in range(4):                     # warm up allocator and kernels
            fill(pref, len(pref) - 1)
            eager()
        torch.cuda.synchronize()
        fill(pref, len(pref) - 1)
        got = []
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        ev0.record()
        for _ in range(n_gen):
            if use_graph:
                g.replay()
                nxt = int(out["lg"][0, W - 1].argmax())
            else:
                nxt = int(eager()[0, W - 1].argmax())
            got.append(nxt)
            pref.append(nxt)
            fill(pref, len(pref) - 1)
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) / n_gen, got

    try:
        g = None
        eager_ms, bytes_e = run_loop(False)
    except Exception as exc:                    # noqa: BLE001
        return {"error": f"eager:{exc}", "eager_ms": None, "graph_ms": None,
                "speedup": None, "identical": 0, "n": 0}

    try:
        fill(list(row), len(row) - 1)
        for _ in range(4):
            out["lg"] = eager()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out["lg"] = eager()
        torch.cuda.synchronize()
        graph_ms, bytes_g = run_loop(True)
    except Exception as exc:                    # noqa: BLE001
        return {"error": f"graph:{exc}", "eager_ms": round(eager_ms, 3),
                "graph_ms": None, "speedup": None, "identical": 0, "n": 0}

    same = sum(int(a == b) for a, b in zip(bytes_e, bytes_g))
    return {"eager_ms": round(eager_ms, 3), "graph_ms": round(graph_ms, 3),
            "speedup": round(eager_ms / graph_ms, 2),
            "identical": same, "n": n_gen}


def main():
    print(f"# ckpt {CKPT}", flush=True)
    model, ck = S.load_arm(CKPT)
    print(f"# params {sum(p.numel() for p in model.parameters())} "
          f"multi_byte {ck.get('multi_byte')} mb_w {ck.get('mb_w')}", flush=True)
    row = row_for(model, "upper", 4, 7)

    a = part_a_profile(model, row)
    print(f"A ms_per_step {a['ms_per_step']}  kernels/step "
          f"{a['kernels_per_step']}  device_us/step {a['device_us_per_step']}",
          flush=True)
    for name, cnt, us in a["top"]:
        print(f"A   {name:<44} n={cnt:<4} {us:8.1f} us/call", flush=True)

    rows = [row_for(model, t, 4, 100 + i)
            for i, t in enumerate(["upper", "count", "reverse", "add",
                                   "double", "repeat", "upper", "count"])]
    b = part_b_accept(model, rows, k=6)
    print(f"B accept_by_offset {b['accept_by_offset']}", flush=True)
    print(f"B mean_accepted_run {b['mean_accepted_run']} of 7 drafted, "
          f"bytes_per_call {b['bytes_per_call']} rows {b['n_rows']}", flush=True)
    print(f"B speedup_vs_one_byte {b['bytes_per_call']:.2f}x", flush=True)

    c = part_c_bf16(model, row)
    print(f"C bf16 ms_per_step {c}", flush=True)

    d = part_d_graph(model, row)
    print(f"D eager_ms_per_step {d['eager_ms']}  graph_ms_per_step "
          f"{d['graph_ms']}  speedup {d['speedup']}x  "
          f"bytes_identical {d['identical']}/{d['n']}", flush=True)
    if d.get("error"):
        print(f"D graph_error {d['error']}", flush=True)


if __name__ == "__main__":
    main()
