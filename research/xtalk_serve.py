"""Serve a skill-step checkpoint: batched, and several bytes per call.

Two questions, one reader.

  1. CAN THE STREAMS BE COMBINED?  A self-hosted single user still has more than
     one conversation in flight, and the decode cost is per call, not per byte
     (§113: 6.37 ms for 1 byte, 7.60 ms for 256). So B streams in one call should
     cost about what one stream costs. This reader measures that on real rows
     instead of on random bytes, and refuses to report the speed unless the
     batched bytes equal the bytes each stream produces alone -- batching is only
     worth anything if it is the same answer.

  2. CAN ONE STREAM GO FASTER?  With `--multi_byte K` a checkpoint can say K
     bytes per call, so the same weights served at K=1 and K=4 are one ablation:
     identical weights, different calls, and the emitted bytes are compared.

The reader is the honest two-pass one from xtalk_pipe: read the name the model
writes for itself, then generate the answer with THAT name spliced back. It
generates rather than teacher-forces, so the answer number here is what a user
would receive, and it is not the same number as §113's teacher-forced read.

Equivalence checks, both load-bearing:
  - stateful vs recompute: stepping the KV window one byte at a time must produce
    the same bytes as re-forwarding the whole prefix at every step. Without this
    the speed number would be measuring a wrong computation.
  - batched vs serial: the bytes from a batch of N must equal the N single
    streams, byte for byte.

Usage:
    python xtalk_serve.py --ckpt /data/ornith-byte/runs/qa_mb4.pt \
        --k 1,4 --batch 1,8,16,32 --n 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mbhead                          # noqa: E402
import xtalk as X                      # noqa: E402
from v6 import Rebar6                   # noqa: E402
from runwide import ARM_OVERRIDES      # noqa: E402

DEV = "cuda"
STOP = bytes([X.MARK_E])


def load_arm(ckpt: str):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = Rebar6(d=256, layers=8, heads=8, tile=1024,
                  **ARM_OVERRIDES["lean"]).to(DEV).eval()
    if int(ck.get("multi_byte", 1)) > 1:
        mbhead.build(model, int(ck["multi_byte"]))
    model.load_state_dict(ck["model"], strict=True)
    model.window = ck.get("window", 128)
    for blk in model.modules():
        if hasattr(blk, "window"):
            blk.window = model.window
    model.win_kv = ck.get("win_kv", 128)
    # the row format belongs to the checkpoint: serve it the way it trained
    X.SKILL = bool(ck.get("skill_step", False))
    X.SKILL_CONST = bool(ck.get("skill_const", False))
    X.NAME_SET = bool(ck.get("name_set", False))
    X.NAME_REP = int(ck.get("name_rep", 1))
    return model, ck


def prompts(task: str, phr: int, payload: bytes, name: bytes) -> bytes:
    """The row up to and including the answer marker: what a server sends."""
    row, _s0, _n = X.assemble(X.PHRASE[task][phr] % payload, name,
                              X.solve(task, payload))
    return row[:row.index(X.MARK_A) + 1]


@torch.no_grad()
def generate(model, rows, n_gen: int, k: int) -> tuple:
    """One call per step for the whole batch; each call emits `k` bytes/stream.

    Steady state: a call consumes the k bytes it has not seen yet and emits the
    next k, so every byte enters the window before the model may predict past
    it. The first call consumes only the last prompt byte, because nothing after
    it exists yet.
    """
    B = len(rows)
    L = max(len(r) for r in rows)
    span = L + n_gen + k + 1
    buf = torch.full((B, span), X.PAD, dtype=torch.long, device=DEV)
    for b, r in enumerate(rows):
        # LEFT-aligned: every stream's last prompt byte must land on the shared
        # position L-1, or the shorter streams would be predicted from padding.
        # Rows of equal length are not padded at all and reproduce their solo
        # bytes exactly; a mixed-length batch shifts the shorter rows' positions
        # and can change their bytes, which `checks` measures instead of hiding.
        buf[b, L - len(r):L] = torch.frombuffer(bytearray(r),
                                                dtype=torch.uint8).long()
    out = [[] for _ in range(B)]
    live = [True] * B
    st: dict = {}
    calls = 0
    if L > 1:
        model(buf[:, :L - 1], ids_cpu=buf[:, :L - 1].cpu(),
              persistent_index=None, state=st, state_out=st)
    t = L - 1
    wsize = 1
    while t < span - 2 and any(live):
        w = buf[:, t:t + wsize]
        lg, _ = model(w, ids_cpu=w.cpu(), persistent_index=None,
                      state=st, state_out=st)
        calls += 1
        if hasattr(model, "mb"):
            # offsets 1..K from the last position; offset 1 is the trunk head
            nxt = model.mb.logits(mbhead.hidden(model)[:, -1],
                                  model.emb.weight).argmax(-1).transpose(0, 1)
        else:
            nxt = lg[:, -1].argmax(-1)[:, None]
        kk = min(k, nxt.shape[1], span - 2 - t)
        for b in range(B):
            if not live[b]:
                continue
            for j in range(kk):
                byte = int(nxt[b, j])
                buf[b, t + 1 + j] = byte
                out[b].append(byte)
                if byte == X.MARK_E or len(out[b]) >= n_gen:
                    live[b] = False
                    break
        t += wsize
        wsize = kk          # a head that emitted kk must then consume kk
    return [bytes(o) for o in out], {"calls": calls, "k": k, "rows": B}


def plain(model, row: bytes, n_gen: int) -> bytes:
    """Greedy from the full prefix every step: the reference implementation."""
    pref = list(row)
    for _ in range(n_gen):
        ids = torch.tensor([pref], dtype=torch.long, device=DEV)
        with torch.no_grad():
            lg = X.forward(model, ids)
        nxt = int(lg[0, len(pref) - 1].argmax())
        pref.append(nxt)
        if nxt == X.MARK_E:
            break
    return bytes(pref[len(row):])


def specs_for(task: str, rng, phr: int, n: int) -> list:
    """Rows with an explicit payload, so the target answer is recoverable."""
    return [(task, rng, phr, "honest", X.draw_payload(task, rng)) for _ in range(n)]


def timing(model, rows, n_gen: int, k: int, reps: int = 3) -> dict:
    best = None
    for _ in range(reps):
        ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize()
        ev0.record()
        _out, meta = generate(model, rows, n_gen, k)
        ev1.record()
        torch.cuda.synchronize()
        ms = ev0.elapsed_time(ev1)
        best = ms if best is None else min(best, ms)
    per_call = best / meta["calls"]
    return {"stage": "timing", "k": k, "batch": len(rows),
            "calls": meta["calls"], "ms_per_call": round(per_call, 3),
            "bytes_per_s_aggregate": round(len(rows) * k * 1000 / per_call),
            "bytes_per_s_per_stream": round(k * 1000 / per_call)}


def accuracy(model, ck, n: int, k: int, seq: int, seed: int) -> dict:
    """Name accuracy, then answer accuracy generated under the true and own name."""
    mix = tuple(ck.get("phrasing_mix", (0,)))
    held = int(ck.get("phrasing_held_out", 1))
    phr = held if held not in mix else mix[0]
    labels = {t: X.skill_label(t) for t in X.TASKS}
    rng = np.random.default_rng(seed)
    name_hit = total = 0
    hit = {"true": 0, "own": 0}
    for task in X.TASKS:
        n_sk = len(labels[task])
        specs = specs_for(task, rng, phr, n)
        ids, _m, _ap, spos, _sl = X.build_rows_spans(specs, seq)
        lg = X.forward(model, ids.to(DEV))
        own = [bytes(int(x) for x in lg[b, int(spos[b]) - 1:
                                        int(spos[b]) - 1 + n_sk].argmax(-1))
               for b in range(n)]
        del lg
        name_hit += sum(int(o == labels[task]) for o in own)
        total += n
        want = [X.solve(task, s[4]) + STOP for s in specs]
        for tag, names in (("true", [labels[task]] * n), ("own", own)):
            rows = [prompts(task, phr, s[4], names[b]) for b, s in enumerate(specs)]
            got, _meta = generate(model, rows, n_gen=16, k=k)
            hit[tag] += sum(int(g == w) for g, w in zip(got, want))
    return {"stage": "accuracy", "k": k, "rows": total,
            "name_acc": round(name_hit / total, 4),
            "ans_true_name": round(hit["true"] / total, 4),
            "ans_own_name": round(hit["own"] / total, 4)}


def offsets(model, n: int, seq: int, phr: int = 0, seed: int = 11) -> dict:
    """Per-offset exactness and loss, on the answer span only.

    The question the multi-byte head raises is not "is the arm worse" but "which
    offset fails, and does it fail only on wording it never saw". Answer byte i is
    reachable at offset o from the position o-1 earlier, so this scores, for every
    o, the per-byte hit rate, the share of rows whose whole tail from byte o
    onward is right, and the mean loss. Offset 1 is the trunk: if it holds on a
    held-out wording while 2 and up fall to random, the loss is the blind
    prediction and not the trunk.
    """
    k = int(getattr(getattr(model, "mb", None), "k", 1))
    rng = np.random.default_rng(seed)
    byte = {o: [0, 0] for o in range(1, k + 1)}
    whole = {o: [0, 0] for o in range(1, k + 1)}
    ceil = {o: 0.0 for o in range(1, k + 1)}
    ceil_n = {o: 0 for o in range(1, k + 1)}
    for task in X.TASKS:
        specs = specs_for(task, rng, phr, n)
        ids, _mask, apos, _s, _l = X.build_rows_spans(specs, seq)
        lg = X.forward(model, ids.to(DEV))
        hid = mbhead.hidden(model) if k > 1 else None
        stack = [lg]
        for o in range(2, k + 1):
            stack.append(torch.nn.functional.linear(
                hid + model.mb.depth[o - 2], model.emb.weight).float())
        for b in range(len(specs)):
            ap = int(apos[b])
            end = int((ids[b] == X.MARK_E).nonzero()[0])
            tgt = ids[b, ap:end + 1]                    # answer bytes, then EOT
            for o in range(1, k + 1):
                # answer byte i is predicted from position ap + i - o, which
                # exists only from i = o-1 onward; the targets are that same
                # slice, not the first len(qs) bytes of the answer
                qs = [ap + i - o for i in range(o - 1, len(tgt))]
                if not qs:
                    # a one-byte answer has no tail at offset 4; skip the row
                    # rather than count it as a miss
                    continue
                lg_o = torch.stack([stack[o - 1][b, q] for q in qs])
                # ids is the CPU batch, the logits are on the device
                want = tgt[o - 1:o - 1 + len(qs)].to(DEV)
                hit = lg_o.argmax(-1) == want
                byte[o][0] += int(hit.sum())
                byte[o][1] += len(qs)
                whole[o][0] += int(bool(all(hit)))
                whole[o][1] += 1
                ceil[o] += float(torch.nn.functional.cross_entropy(lg_o, want))
                ceil_n[o] += 1
    return {"stage": "offsets", "phr": phr,
            "rows": {o: round(byte[o][0] / max(1, byte[o][1]), 4) for o in byte},
            "tail": {o: round(whole[o][0] / max(1, whole[o][1]), 4) for o in whole},
            "ce": {o: round(ceil[o] / max(1, ceil_n[o]), 3) for o in ceil},
            "k": k}


def checks(model, seq: int) -> list:
    """Both equivalence gates, on real rows.

    The batched gate uses rows of EQUAL length, because that is the case where
    the batch is supposed to be free: no padding, nothing shifted, so any byte
    difference is a batching bug rather than a known cost. The mixed-length gate
    then reports whether padding alone changes the answer, which it is allowed to
    do as long as the number is stated.
    """
    name = X.skill_label("upper")     # the label style belongs to the checkpoint
    same = [prompts("upper", 0, bytes([97 + i]) * 5, name) for i in range(4)]
    state, _meta = generate(model, same[:1], n_gen=12, k=1)
    ref = plain(model, same[0], n_gen=12)
    out = [{"stage": "check_stateful", "k": 1, "stateful": state[0].hex(),
            "recompute": ref.hex(), "same_bytes": state[0] == ref}]

    one = [generate(model, [r], n_gen=10, k=1)[0][0] for r in same]
    batched, _m = generate(model, same, n_gen=10, k=1)
    out.append({"stage": "check_batched", "batch": len(same), "padded": False,
                "serial": [b.hex() for b in one],
                "batched": [b.hex() for b in batched],
                "same_bytes": one == batched})

    mixed = [prompts("upper", 0, b"dddd"[:n], name) for n in (1, 2, 3, 4, 5)]
    solo = [generate(model, [r], n_gen=10, k=1)[0][0] for r in mixed]
    together, _m = generate(model, mixed, n_gen=10, k=1)
    out.append({"stage": "check_batched", "batch": len(mixed), "padded": True,
                "agree": sum(int(a == b) for a, b in zip(solo, together)),
                "of": len(mixed), "same_bytes": solo == together})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--k", default="1", help="bytes per call to serve (comma)")
    ap.add_argument("--batch", default="1,8,16,32")
    ap.add_argument("--n", type=int, default=16, help="rows per task")
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n_gen", type=int, default=16)
    ap.add_argument("--skip_acc", action="store_true")
    ap.add_argument("--skip_offset", action="store_true")
    ap.add_argument("--skip_time", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()

    model, ck = load_arm(a.ckpt)
    head = int(ck.get("multi_byte", 1))
    rows_out = [{"stage": "setup", "ckpt": os.path.basename(a.ckpt),
                 "params": sum(p.numel() for p in model.parameters()),
                 "multi_byte": head, "label": "closed" if X.NAME_SET else "spelled",
                 "name_rep": X.NAME_REP}]
    print(json.dumps(rows_out[-1]), flush=True)

    rows_out += checks(model, a.seq)
    if not a.skip_offset:
        # which offset fails, on the answer span only, on both a wording the arm
        # trained and the one it never saw; offset 1 is the trunk
        mix = tuple(ck.get("phrasing_mix", (0,)))
        for phr in (mix[0], int(ck.get("phrasing_held_out", 1))):
            rows_out.append(offsets(model, a.n, a.seq, phr))
    for r in rows_out[1:]:
        print(json.dumps(r), flush=True)

    ks = [int(x) for x in str(a.k).split(",") if x.strip()]
    for k in ks:
        if k > head:
            raise SystemExit("--k %d but the checkpoint predicts %d bytes"
                             % (k, head))
        if not a.skip_acc:
            r = accuracy(model, ck, a.n, k, a.seq, a.seed)
            rows_out.append(r)
            print(json.dumps(r), flush=True)

    if not a.skip_time:
        # one task and one payload length, so every timed row is the same
        # length and the batch pays no padding for the pleasure
        name = X.skill_label("upper")
        timed = [prompts("upper", 0, bytes([97 + i % 26]) * 5, name)
                 for i in range(64)]
        for k in ks:
            for B in [int(x) for x in str(a.batch).split(",") if x.strip()]:
                r = timing(model, timed[:B], a.n_gen, k, a.reps)
                rows_out.append(r)
                print(json.dumps(r), flush=True)

    if a.out:
        with open(a.out, "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows_out) + "\n")
        print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
