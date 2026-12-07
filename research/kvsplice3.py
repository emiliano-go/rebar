"""Fair copy bench: the cue is intact, `back` is the gap between its two occurrences.

kvsplice2.py built the evidence window as `doc[at - back : at + 8]`, where `at` is the
first answer digit. At small `back` that window starts INSIDE the cue, so the digits
arrive with the phrase that identifies them cut off — rows that ask for six digits
attached to nothing. Its 0.000 at 0-40 bytes was therefore partly a construction
artifact (see MEGAPLAN, "Result, pass 1").

Here the layout is the one the trainer uses and the one a retrieval splice would
actually produce:

    [ cue + code + "." ] [ `back` bytes of prose filler ] [ cue ]        -> digits

so `back` is the distance between the two cue occurrences, and the digits are always
introduced by a cue the model can match.
"""
import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import bench_qa as Q
from rebarloop_fast import load_model
import fwm

PAD = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--digits", type=int, default=6,
                    help="answer length; must match the trainer's --code_digits")
    ap.add_argument("--mem_ckpt", default=None)
    ap.add_argument("--mem_scale", type=float, default=None,
                help="override the memory read scale")
    ap.add_argument("--ckpt", default="/data/ornith-byte/runs/copy_ft.pt")
    ap.add_argument("--facts", type=int, default=32)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--backs", default="0,8,40,120,400,800")
    a = ap.parse_args()

    dev = "cuda"
    T = a.seq
    doc, planted = Q.document(1 << 20, a.facts, 1, digits=a.digits)
    corpus = Q.corpus(2 ** 19)
    model = load_model(a.ckpt)
    if a.window > 0:
        for blk in model.blocks:
            blk.window = a.window
    if a.mem_ckpt:
        meta = torch.load(a.mem_ckpt, map_location="cpu", weights_only=False)
        mem = fwm.build(model, rank=meta["rank"], chunk=meta["chunk"],
                        heads=meta.get("heads", 4), delta=bool(meta.get("delta", 0)),
                        whiten=bool(meta.get("whiten", 0)),
                        kind=meta.get("kind", "linear"), cap=int(meta.get("cap", 2048)),
                    read_norm=bool(meta.get("read_norm", 0)),
                    gate=bool(meta.get("gate", 0)),
                    lookahead=int(meta.get("lookahead", 1)),
                    byte_key_width=int(meta.get("byte_key_width", 0)),
                    copy_head=bool(meta.get("copy_head", 0)),
                    token_value=int(meta.get("token_value", 0)))
        for m_, sd in zip(mem, meta["mem"]):
            m_.load_state_dict(sd); m_.activate()
        if a.mem_scale is not None:
            for m_ in mem:
                with torch.no_grad():
                    (m_.fast if hasattr(m_, "fast") else m_).scale.fill_(a.mem_scale)
        if meta.get("trunk"):
            model.load_state_dict(meta["trunk"], strict=False)
            print("loaded adapted trunk:", len(meta["trunk"]), "tensors", flush=True)
        print("attached memory:", a.mem_ckpt, "scale", a.mem_scale, flush=True)

    # Inference-only window override. Every block's attention mask is built from
    # `window` at forward time, so this widens what a layer CAN see without
    # touching a weight. It separates two causes of the copy ceiling: the mask
    # forbidding it, versus the weights never having learned it.
    import os
    _w = int(os.environ.get("KV_WINDOW", "0"))
    if _w:
        n = 0
        for blk in model.blocks:
            if hasattr(blk, "window"):
                blk.window = _w
                n += 1
        print(json.dumps({"stage": "window_override", "window": _w, "blocks": n}),
              flush=True)
    model.use_index = False            # attention only: this measures the reader

    def pad(tail: bytes) -> np.ndarray:
        tail = tail[-T:]
        return np.frombuffer(b" " * (T - len(tail)) + tail, dtype=np.uint8).copy()

    def arm(back: int):
        rows = []
        for i, p in enumerate(planted):
            pre = p["prefix"]
            at = p["at"]
            head = doc[max(0, at - len(pre)):at + 8]        # cue + code + ".\n"
            # filler is ordinary prose, so a model cannot cheat by recognising a
            # synthetic separator; its length is the cue-to-cue distance
            f0 = (i * 4096 + 128) % (len(corpus) - back - 8)
            filler = corpus[f0:f0 + back]
            rows.append(pad(head + b"\n" + filler + b"\n" + pre))
        got = Q.run_arm(lambda r: Q.organ_step(model, r, None), np.stack(rows), a.digits,
                        lambda k, lg: (None, None))
        s = Q.score(got["answers"], planted)
        return {"back": back, "exact_frac": s["exact_frac"],
                "first_byte_frac": s["first_byte_frac"],
                "mean_digits_right": s["mean_digits_right"],
                "pos_acc": s.get("pos_acc"),
                "sample": [x.decode("latin1") for x in got["answers"][:3]]}

    for back in [int(x) for x in a.backs.split(",")]:
        print(json.dumps({"ckpt": a.ckpt.split("/")[-1], **arm(back)}), flush=True)


if __name__ == "__main__":
    main()
