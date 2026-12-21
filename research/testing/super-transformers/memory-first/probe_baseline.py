"""Baseline: the shipped 3.08M arm on the held-out intent battery.

Prints bits per byte on train and val, and the one-forward cost, so every
later memory arm is compared against the same numbers on the same host.
"""
import json
import sys
import time

import torch

from common import (CKPT, CORPUS_DIR, N_LAYERS, bpb, load_model, load_text,
                    timed, logits_for, chunks, SEQ)

def main():
    model, ck = load_model()
    n_params = sum(p.numel() for p in model.parameters())
    train, val = load_text("train"), load_text("val")
    out = {"ckpt": CKPT, "corpus": CORPUS_DIR, "params": n_params,
           "train_bytes": len(train.encode()), "val_bytes": len(val.encode()),
           "torch": torch.__version__, "threads": torch.get_num_threads()}
    xs, _ = chunks(torch.tensor(list(val.encode()), dtype=torch.long))
    t = timed(lambda: logits_for(model, xs[:2]), repeats=3)
    out["forward_b2t128_s"] = t
    out["bpb_train"] = bpb(model, torch.tensor(list(train.encode()), dtype=torch.long))
    out["bpb_val"] = bpb(model, torch.tensor(list(val.encode()), dtype=torch.long))
    print(json.dumps(out, indent=1))
    with open("results/baseline.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    sys.exit(main())
