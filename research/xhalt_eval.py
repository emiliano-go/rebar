"""Re-evaluate a saved halt checkpoint with the corrected per-pass answer read.

The training run t4_p3h logged per-pass answers from the 64-way node head,
compared against 260-way symbol ids, which is meaningless. The weights are
fine; only the reading was wrong. This loads the checkpoint and writes a
corrected eval record: per-pass answer from the tied output head.
"""
import json
import sys

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar")
from xprox import build_prox, eval_passes  # noqa: E402
from xhalt import eval_horizon  # noqa: E402

ck_path, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 32
ck = torch.load(ck_path, map_location="cuda", weights_only=False)
model, head, cap = build_prox(int(ck["seq"]) if "seq" in ck else 192, int(ck["passes"]))
model.load_state_dict(ck["model"])
head.load_state_dict(ck["head"])
halt = torch.nn.Linear(256, 1).to("cuda")
halt.load_state_dict(ck["halt"])
model.eval()
kmax, nedges, tail = int(ck["kmax"]), int(ck["nedges"]), bool(ck["tail"])
ref, _, _ = eval_passes(model, head, cap, kmax, nedges, 192, n, int(ck["passes"]), tail)
r = eval_horizon(model, head, halt, cap, kmax, nedges, 192, n, int(ck["passes"]), tail, [0.5, 0.9])
rec = {"stage": "final_fixed", "ckpt": ck_path, "n_per_k": n, "ref_fixed_pass": ref,
       **{k: r[k] for k in ("fixed", "head", "passes", "halt_correct", "halt_p",
                            "acc_at_pass", "node_acc", "conf")},
       "mean_fixed": sum(r["fixed"].values()) / len(r["fixed"]),
       "mean_head": sum(r["head"].values()) / len(r["head"]),
       "mean_node_feat": sum(sum(v) for v in r["node_acc"].values())
       / sum(len(v) for v in r["node_acc"].values())}
print(json.dumps(rec, indent=1))
with open(out, "a") as f:
    f.write(json.dumps(rec) + "\n")
