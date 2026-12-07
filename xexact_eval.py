"""Held-out greedy exact-match@8, from subagent 3's GRPO falsifier.

Answers one question: did the checkpoint learn to produce the right next 8
bytes, or did it only lower a cross-entropy proxy? 16 fixed val windows
(1000..1015), disjoint from runtrial's first-128 CE eval, greedy decode,
H=8, fresh read-only persistent index, one pass.

    python -u xexact_eval.py <ckpt> <out.json>
"""
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, ".")

import arm_grpo
from runtrial import build_model, load_init, open_ds
from v6 import PersistentIndex


def main():
    ckpt, out = sys.argv[1], sys.argv[2]
    torch.manual_seed(0)
    a = SimpleNamespace(arm="lean", d=256, layers=8, tile=1024)
    model, _, _ = build_model(a)
    load_init(model, ckpt, 0)
    model.n_passes = 1
    model.eval()

    va = open_ds("/data/ornith-byte/plain/val-ts", 1024)
    indices = list(range(1000, 1016))
    pidx = PersistentIndex(table_bits=18, d=256, device="cuda")
    pidx.read_only = True

    exact = prefix_sum = correct = special = 0
    digest = hashlib.sha256()
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(indices), 4):
            rows = [va[i][0] for i in indices[start:start + 4]]
            for row in rows:
                digest.update(row.tobytes())
            ids = torch.stack([torch.as_tensor(row) for row in rows]).to("cuda")
            prefix, target = ids[:, :-8], ids[:, -8:]
            cur = prefix
            generated = []
            for _ in range(8):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = arm_grpo._forward(model, cur, pidx)[:, -1].float()
                token = logits.argmax(dim=-1)
                generated.append(token)
                cur = torch.cat((cur, token[:, None]), dim=1)
            generated = torch.stack(generated, dim=1)
            match = generated.eq(target)
            lengths = match.long().cumprod(dim=-1).sum(dim=-1)
            exact += int((lengths == 8).sum())
            prefix_sum += int(lengths.sum())
            correct += int(match.sum())
            special += int((generated >= 256).sum())

    n = len(indices) * 8
    rec = {
        "checkpoint": ckpt,
        "val_dir": "/data/ornith-byte/plain/val-ts",
        "window_indices": indices,
        "window_sha256": digest.hexdigest(),
        "n_prefixes": len(indices),
        "horizon": 8,
        "decoding": "greedy",
        "exact_match_at_8": exact / len(indices),
        "mean_prefix_match": prefix_sum / n,
        "byte_accuracy": correct / n,
        "special_token_rate": special / n,
        "elapsed_s": round(time.time() - t0, 2),
    }
    Path(out).write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec))


main()
