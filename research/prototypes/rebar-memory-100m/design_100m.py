#!/usr/bin/env python3
"""Exact accounting for Rebar-Memory-100M candidate configurations.

Counts the real Rebar7 backbone parameters (dense, no MoE) plus the memory
read path, table bytes, bytes read per token and FLOPs per token. Nothing is
trained here: parameter counts are exact, table sizes are a budget, and the
bpc columns are labelled modeled in the report.
"""
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/model")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/organ")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import rebarloop_fast as R  # noqa: E402

R.dev = "cpu"

ORDERS = (2, 3, 4, 5)
DIM = 8            # embedding width per order
ROW_BYTES = DIM * 1 + 2   # int8 code plus fp16 scale
GATE_RANK = 0      # 0 = diagonal gate (d params), k = low-rank (2 d k)


def count(d, layers, heads):
    m = R.Rebar7(d=d, layers=layers, heads=heads, tile=1024, moe=False)
    total = sum(p.numel() for p in m.parameters())
    copy = sum(p.numel() for n, p in m.named_parameters()
               if n.startswith("copy_gate"))
    del m
    return total - copy


def memory_read_params(d, layers):
    proj = layers * len(ORDERS) * DIM * d
    gate = layers * (d if GATE_RANK == 0 else 2 * d * GATE_RANK + d)
    return proj, gate


def main():
    host_gib = 8
    entries = int(host_gib * (1 << 30) / ROW_BYTES)
    # distinct byte n-grams of a 10B-byte corpus, capped by the vocabulary of
    # each order (2: 65536, 3: 16777216, 4: 4294967296, 5: unbounded)
    ngram = {2: 65536, 3: 16_777_216, 4: 1_000_000_000, 5: 3_000_000_000}
    tot_n = sum(ngram[o] for o in ORDERS)
    alloc = {o: int(entries * ngram[o] / tot_n) for o in ORDERS}
    cfg = [(768, 10, 12), (704, 12, 11), (640, 14, 10), (512, 10, 8)]
    rows = []
    for d, layers, heads in cfg:
        bb = count(d, layers, heads)
        proj, gate = memory_read_params(d, layers)
        active = bb + proj + gate
        bytes_tok = layers * len(ORDERS) * (DIM + 2)
        flops_inf = 2 * active
        flops_train = 6 * active
        rows.append({"d": d, "layers": layers, "heads": heads,
                     "backbone_params": bb, "mem_proj_params": proj,
                     "mem_gate_params": gate, "active_params": active,
                     "table_entries": entries, "table_bytes": entries * ROW_BYTES,
                     "orders": list(ORDERS), "dim": DIM,
                     "per_order_entries": alloc,
                     "bytes_read_per_token": bytes_tok,
                     "flops_per_token_inference": flops_inf,
                     "flops_per_token_training": flops_train,
                     "dense_equiv_params_same_flops": active
                     + (bytes_tok / 2) * 0})
    import json
    print(json.dumps({"host_gib": host_gib, "row_bytes": ROW_BYTES,
                      "configs": rows}, indent=1))


if __name__ == "__main__":
    main()
