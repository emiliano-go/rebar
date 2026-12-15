"""Fine-tune rebar8_v6_clean.pt as the knowledge-join pair scorer (B3).

Task: a (document span, record) pair -> "related: yes|no", byte-level SFT.
Same shipped-skill doctrine as the intent decoder: the skill lives in
WEIGHTS, the persistent index is OFF both here and at inference.

Stream format (matches the scorer in pair_battery.py exactly):
  [EOT] doc: <span> \n rec: <title> = <value> \n related: yes|no \n [EOT] ...

The frozen battery (pair_battery.json) is the acceptance gate and is
excluded from this data by pair_data.py.
"""
import argparse
import json
import sys
import time

import torch
import torch.nn.functional as F

import os as _os
sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                 "..", "..", "model"))
from v6 import Rebar6  # noqa: E402

EOT = 256
DATA = "/data/ornith-byte/pairs"


def load_model(ckpt, dev):
    ck = torch.load(ckpt, map_location=dev, weights_only=False)
    kw = dict(levels=4, gdn2=True, use_index=False, exact_every=4,
              moe=True, zp=True)
    m = Rebar6(d=128, layers=8, **kw).to(dev)
    m.load_state_dict(ck["model"], strict=False)
    if "gates" in ck and hasattr(m, "gates"):
        for n, v in ck["gates"].items():
            if n in m.gates.names:
                m.gates.open_(n, value=v)
    return m, ck, kw


def fmt(row):
    return ("doc: %s\nrec: %s = %s\nrelated: "
            % (row["doc"], row["title"], row["value"]))


def enc(row):
    b = bytes(fmt(row), "utf-8") + bytes(row["label"], "utf-8")
    return list(b) + [10, EOT]


def build_streams(path, seq_len):
    rows = [json.loads(l_) for l_ in open(path)]
    streams, cur, i = [], [EOT], 0
    while True:
        if i >= len(rows) and len(cur) > 1:
            streams.append((cur + [EOT] * seq_len)[:seq_len])
            break
        ex = enc(rows[i])
        i += 1
        if len(cur) + len(ex) > seq_len:
            if len(cur) > 1:
                streams.append((cur + [EOT] * seq_len)[:seq_len])
            cur = [EOT]
        cur = cur + ex
    return streams, rows


def decode_once(model, row, dev, max_new=4):
    prompt = [EOT] + list(bytes(fmt(row), "utf-8"))
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            ids = torch.tensor([prompt + out], device=dev,
                               dtype=torch.long)
            logits, _ = model(ids, ids_cpu=ids.cpu())
            nxt = int(logits[0, -1].argmax())
            if nxt >= 256 or nxt == 10:
                break
            out.append(nxt)
    return bytes(out).decode("utf-8", "replace").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v6_clean.pt")
    ap.add_argument("--out", default="/data/ornith-byte/rebar8_pairs.pt")
    ap.add_argument("--data", default=DATA)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    model, ck, kw = load_model(a.ckpt, dev)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)

    tr_streams, _ = build_streams(a.data + "/train.jsonl", a.seq)
    va_rows = [json.loads(l_) for l_ in open(a.data + "/val.jsonl")]
    print("train streams: %d, val rows: %d" % (len(tr_streams), len(va_rows)))

    def val_pass():
        model.eval()
        acc, ces = 0, []
        with torch.no_grad():
            for r in va_rows[:100]:
                got = decode_once(model, r, dev)
                acc += 1 if got == r["label"] else 0
                ids = torch.tensor([enc(r)], device=dev, dtype=torch.long)
                logits, _ = model(ids, ids_cpu=ids.cpu())
                ces.append(float(F.cross_entropy(
                    logits[0, :-1].reshape(-1, 260).float(), ids[0, 1:])))
        model.train()
        return sum(ces) / len(ces), acc / max(1, len(va_rows[:100]))

    ce0, acc0 = val_pass()
    print("step 0: val CE %.3f acc %.3f" % (ce0, acc0))
    t0 = time.time()
    order = torch.randperm(len(tr_streams)).tolist()
    ptr = 0
    for step in range(1, a.steps + 1):
        if ptr + a.batch > len(order):
            order = torch.randperm(len(tr_streams)).tolist()
            ptr = 0
        batch = torch.tensor([tr_streams[order[ptr + i]]
                              for i in range(a.batch)], device=dev,
                             dtype=torch.long)
        ptr += a.batch
        logits, _ = model(batch, ids_cpu=batch.cpu())
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 260).float(),
                               batch[:, 1:].reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0:
            print("step %d: loss %.4f (%.1fs)" % (step, float(loss),
                                                  time.time() - t0), flush=True)
        if step % 300 == 0 or step == a.steps:
            ce, acc = val_pass()
            print("step %d: val CE %.3f acc %.3f" % (step, ce, acc),
                  flush=True)
    torch.save({"model": model.state_dict(), "arm_kw": kw,
                "steps": a.steps, "base": a.ckpt}, a.out)
    print("saved %s" % a.out)


if __name__ == "__main__":
    main()
