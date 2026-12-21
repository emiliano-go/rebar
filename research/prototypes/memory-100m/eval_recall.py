#!/usr/bin/env python3
"""Long-context planted-fact recall + CPU latency for a trained PoC arm.

The fact is "the access code: NNNNN" planted at a distance; the query ends with
the same suffix, so pointer copy can point at the digits. At inference the
prompt's n-grams are injected into the store (no weight change).
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from memlib import MemoryLM, load_corpus  # noqa: E402

CORPUS_DIR = "/data/agent-work/wt-super-transformers/research/prototypes/super-transformers/data/text"
RESULTS = os.path.join(HERE, "results")


def example(rng, corpus, dist, T):
    code = "".join(rng.choice("0123456789") for _ in range(5))
    fact = "the access code: %s . " % code
    q = "question: what is the access code? access code: "
    need = len(fact) + len(q) + 8
    span = min(dist, T - need)
    start = rng.randint(0, max(1, len(corpus) - span))
    filler = bytes(corpus[start:start + span]).decode("latin-1")
    prompt = fact + filler + "\n" + q
    ids = np.frombuffer(prompt.encode("latin-1"), dtype=np.uint8).astype(np.int64)
    return torch.from_numpy(ids), code


@torch.no_grad()
def generate(model, ids, nbytes=5):
    cur = ids.tolist()
    out = []
    for _ in range(nbytes):
        logits = model(torch.tensor([cur], device=next(model.parameters()).device))
        b = int(logits[0, -1].argmax())
        if b in (10, 256) or b >= 256:
            break
        out.append(b)
        cur.append(b)
    return bytes(out).decode("latin-1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--distances", default="64,128,256,512")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--inject", type=int, default=1)
    ap.add_argument("--latency", type=int, default=1)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.cpu) else "cpu")
    ck = torch.load(args.ckpt, weights_only=False)
    a = ck["args"]
    tables = ck["tables"]
    st = ck["state"]
    layers = 1 + max(int(k.split(".")[1]) for k in st
                     if k.startswith("blocks.") and k.endswith("qkv.weight"))
    mlp = st["blocks.0.mlp.0.weight"].shape[0]
    model = MemoryLM(d=a["d"], layers=layers, heads=a["heads"], ctx=a["ctx"],
                     mlp=mlp, mem_kind={"dense": "none", "dense2x": "none",
                                             "copy": "copy", "shuffle": "copy",
                                             "ple": "ple", "both": "both"}[a["arm"]],
                     ns=(2, 3), order=a["order"], topj=a["topj"], d_e=a["d_e"],
                     tables=tables, layer_types=a.get("layer_types"),
                     use_moe=a.get("moe", False), n_exp=a.get("n_exp", 4),
                     moe_hidden=a.get("moe_hidden"),
                     copy_mode=a.get("copy_mode", "always"),
                     gate_scalar=a.get("scalar_gate", False))
    model.load_state_dict(ck["state"])
    model.to(dev).eval()
    for t in tables.values():
        t.to(dev)
    files = sorted(glob.glob(os.path.join(CORPUS_DIR, "*.txt")))
    corpus = load_corpus(files, limit=3_000_000)
    rng = random.Random(12345)
    report = {"ckpt": os.path.basename(args.ckpt), "arm": a["arm"], "seed": a["seed"],
              "inject": bool(args.inject), "by_distance": {}}
    for dist in [int(x) for x in args.distances.split(",")]:
        ok, tot = 0, 0
        for _ in range(args.n):
            ids, code = example(rng, corpus, dist, 1024)
            if args.inject:
                local = {n: t.inject(ids.numpy().astype(np.int64)) for n, t in tables.items()}
                for n, t in local.items():
                    t.to(dev)
                saved, model.tables = model.tables, local
            got = generate(model, ids)
            if args.inject:
                model.tables = saved
            ok += int(got == code)
            tot += 1
        report["by_distance"][str(dist)] = ok / tot
        print("dist", dist, ok, "/", tot, flush=True)
    if args.latency:
        lat = {}
        for B in (1, 32):
            x = torch.randint(0, 256, (B, 128), device=dev)
            with torch.no_grad():
                for _ in range(3):
                    model(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.time()
                for _ in range(10):
                    model(x)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
            lat["B%d" % B] = (time.time() - t0) / 10 / (B * 128) * 1000
        report["latency_ms_per_token"] = lat
        print("latency ms/token", lat, flush=True)
    report["active_params"] = model.active_params()
    report["table_bytes"] = model.table_bytes()
    report["device"] = str(dev)
    out = os.path.join(RESULTS, "recall_%s_inj%d.json" % (a["arm"], args.inject))
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
