"""Cross-check CopySpec parity on the real Rust decoder.

The Rust decoder is the served decode path (`organ/decoder_rs_runtime.py`,
`decoder-rs/target/release/librebar_decoder.so`). This runs

  1. greedy baseline on Rust vs the torch SlowStepper baseline, byte for byte;
  2. the CopySpec loop on Rust (snapshot -> step_all verify -> restore ->
     re-feed accepted) and compares its output with the torch CopySpec output.

It measures no speedup: `step_all` + restore + re-feed costs two forwards per
round on this ABI, and the Rust decoder here is slower per byte than torch, so
the honest speedup number comes from run_copyspec.py.

    TMPDIR=/data/agent-work/tmp REBAR_DECODER_RS_LIB=... .venv/bin/python \
        research/testing/super-transformers/copyspec/rust_check.py --rows 5
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REBAR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
for p in (REBAR, os.path.join(REBAR, "training"), os.path.join(REBAR, "tool_system")):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

import intent_core  # noqa: E402
import organ.decoder_rs as decoder_rs  # noqa: E402
from copyspec import NgramDrafter, baseline_decode, spec_decode  # noqa: E402

EOT, TOOL_PREFIX, STOP = 256, b"\ntool> ", {256, 10}


def rows_of(path, limit):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def rust_baseline(stp, prompt, max_new):
    dec = stp.dec
    row = list(stp.chunk(list(prompt)))
    out = []
    while len(out) < max_new:
        b = max(range(len(row)), key=lambda i: row[i])
        if b in STOP:
            break
        out.append(b)
        row = list(dec.step_into([b]))
    return bytes(out)


def rust_spec(stp, prompt, max_new, drafter, k):
    dec = stp.dec
    row = list(stp.chunk(list(prompt)))
    drafter.observe_many(prompt, prompt=True)
    def argmax(v):
        best = 0
        for i in range(1, len(v)):
            if v[i] > v[best]:
                best = i
        return best
    pending = argmax(row)
    if pending in STOP:
        return b"", []
    out = [pending]
    drafter.observe(pending)
    vocab = len(row)
    rounds = []
    while len(out) < max_new:
        room = dec.tile - dec.position() % dec.tile
        m = max(0, min(k - 1, room - 1))
        drafts = drafter.draft(m)
        toks = [pending] + [b for b, _o, _s in drafts]
        snap = dec.snapshot()
        flat = dec.step_all_into(toks)
        rows = [flat[i * vocab:(i + 1) * vocab] for i in range(len(toks))]
        a = 0
        while a < len(drafts) and argmax(rows[a]) == drafts[a][0]:
            a += 1
        bonus = argmax(rows[a])
        dec.restore(snap)
        dec.step_all_into(toks[:1 + a])
        dec.snap_free(snap)
        rounds.append((len(drafts), a))
        for b in [b for b, _o, _s in drafts[:a]]:
            if b in STOP:
                return bytes(out), rounds
            out.append(b)
            drafter.observe(b)
        if bonus in STOP or len(out) >= max_new:
            break
        pending = bonus
        out.append(bonus)
        drafter.observe(bonus)
    return bytes(out[:max_new]), rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt")
    ap.add_argument("--val", default="/data/ornith-byte/intent/val.jsonl")
    ap.add_argument("--rows", type=int, default=5)
    ap.add_argument("--max-new", type=int, default=40, dest="max_new")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.set_num_threads(1)
    model, _ck, _kw, _pidx = intent_core.load_model(
        a.ckpt, "cpu", pointer_head=None, copy_ngram=None)
    model.eval()
    stp = decoder_rs.load(a.ckpt)
    if stp is None:
        print("rust decoder unavailable (no library or geometry)")
        return 1
    dec = stp.dec
    print("rust can_step_all=%s can_snapshot=%s" % (
        getattr(dec, "can_step_all", None), getattr(dec, "can_snapshot", None)))
    rows = rows_of(a.val, a.rows)
    out_rows = []
    t0 = time.time()
    for i, r in enumerate(rows):
        prompt = [EOT] + list(bytes(r.get("text", ""), "utf-8")) + list(TOOL_PREFIX)
        torch_base = baseline_decode(model, prompt, a.max_new, STOP)
        rust_base = rust_baseline(stp, prompt, a.max_new)
        torch_spec, _rounds = spec_decode(
            model, prompt, a.max_new, STOP, NgramDrafter((8, 6, 4)), k=a.k)
        glue = rust_spec(stp, prompt, a.max_new, NgramDrafter((8, 6, 4)), a.k)
        rust_spec_bytes, rust_rounds = glue
        out_rows.append({
            "i": i, "text": r.get("text", ""),
            "torch_base": torch_base.decode("utf-8", "replace"),
            "rust_base": rust_base.decode("utf-8", "replace"),
            "rust_base_parity": torch_base == rust_base,
            "torch_spec": torch_spec.decode("utf-8", "replace"),
            "rust_spec": rust_spec_bytes.decode("utf-8", "replace"),
            "rust_spec_parity": torch_spec == rust_spec_bytes,
            "rust_rounds": len(rust_rounds),
            "rust_accepted": sum(x[1] for x in rust_rounds),
            "rust_drafted": sum(x[0] for x in rust_rounds),
        })
        print("row %d  rust_base_parity %s  rust_spec_parity %s  accepted %d/%d"
              % (i, out_rows[-1]["rust_base_parity"],
                 out_rows[-1]["rust_spec_parity"],
                 out_rows[-1]["rust_accepted"], out_rows[-1]["rust_drafted"]),
              flush=True)
    summary = {
        "rows": len(out_rows),
        "rust_base_parity": sum(1 for r in out_rows if r["rust_base_parity"]),
        "rust_spec_parity": sum(1 for r in out_rows if r["rust_spec_parity"]),
        "rust_accepted": sum(r["rust_accepted"] for r in out_rows),
        "rust_drafted": sum(r["rust_drafted"] for r in out_rows),
        "elapsed_s": round(time.time() - t0, 1),
        "per_row": out_rows,
    }
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_row"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
