#!/usr/bin/env python3
"""Parity gate: Rust looped T5 runtime greedily reproduces the torch checkpoint."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "training")]

from transformers import AutoTokenizer  # noqa: E402
from training.looped_composer import load_looped  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else " " + str(detail)))
    if not cond:
        fails += 1


def main() -> int:
    ckpt = os.environ.get("LOOPED_CKPT", "models/answer_head/looped_v1_pilot.pt")
    rust_dir = os.environ.get("LOOPED_RUST_DIR", "models/answer_head/looped_v1_pilot_rust")
    binpath = os.path.join(ROOT, "web-rs/target/release/web_serve")
    if not os.path.isfile(binpath):
        print("SKIP no rust binary")
        return 0
    tok = AutoTokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
    model, _ = load_looped(ckpt, device="cpu")
    model.eval()
    rows = [json.loads(l) for l in open(os.path.join(
        ROOT, "data/answer_head_pairs_pilot/val.jsonl"))][:2]
    env = dict(os.environ)
    env["REBAR_T5_INT8"] = "0"
    proc = subprocess.Popen(
        [binpath, "--no-qa", "--t5-weights",
         os.path.join(rust_dir, "model.safetensors"),
         "--t5-tokenizer", os.path.join(ROOT, "models/web_runtime/t5/tokenizer.json")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        text=True, env=env)

    def call(p):
        proc.stdin.write(json.dumps(p) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    ok = 0
    total = 0
    for row in rows:
        ids = tok(row["prompt"], truncation=True, max_length=512).input_ids
        for k in (1, 2):
            total += 1
            rust = call({"op": "gen", "source": row["prompt"], "loops": k}).get("text", "")
            out = model.greedy_generate(torch.tensor([ids]),
                                        torch.ones(1, len(ids), dtype=torch.long),
                                        k=k, max_new_tokens=128)
            py = tok.decode(out[0], skip_special_tokens=True).strip()
            if py.strip() == rust.strip():
                ok += 1
            else:
                print("  mismatch k=%d\n   py=%s\n   rs=%s" % (k, py[:120], rust[:120]))
    proc.terminate()
    gate("rust looped T5 greedy parity (k=1,2)", ok == total, "%d/%d" % (ok, total))
    print("LOOPED-T5-RUST-TESTS %s fails=%d" % ("PASS" if not fails else "FAIL", fails))
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
