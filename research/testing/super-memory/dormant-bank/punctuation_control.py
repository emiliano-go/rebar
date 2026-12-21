"""Punctuation control for the final-token routing entropy.

The memory-style prompts end in "?" while the ordinary prompts end in ".".
A byte model's router sees the final punctuation, so a final-token entropy
difference between the two sets can be the punctuation and not the memory
content.  This swaps the endings on the SAME prompts: ordinary text with "?"
and memory text with ".", and reports the final-token 4-way entropy.
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "model"))

import dormant_bank_probe as P  # noqa: E402
from loader import load_arm  # noqa: E402


def main():
    ckpt = os.environ.get("REBAR_INTENT_CKPT", "")
    if not ckpt:
        sys.exit("set REBAR_INTENT_CKPT")
    torch.set_num_threads(int(os.environ.get("REBAR_THREADS", "8")))
    model, _ = load_arm(ckpt)
    sets = {
        "ordinary_dot": P.ORDINARY,
        "ordinary_question": [t[:-1] + "?" for t in P.ORDINARY],
        "memory_question": P.MEMORY,
        "memory_dot": [t[:-1] + "." for t in P.MEMORY],
    }
    out = {}
    for label, texts in sets.items():
        st, _, _ = P.routing_stats(model, texts)
        out[label] = {
            "final_H4": [sum(st[l]["final_H4"]) / len(st[l]["final_H4"])
                         for l in range(model.layers)],
            "H4": [sum(st[l]["H4"]) / len(st[l]["H4"])
                   for l in range(model.layers)],
        }
        print(label, "finalH4", [round(x, 3) for x in out[label]["final_H4"]],
              flush=True)
    path = os.path.join(HERE, "punctuation-control.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
