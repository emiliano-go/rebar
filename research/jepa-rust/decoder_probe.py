"""Run the shipped 3.08M byte intent decoder on the 10 mapped proxy prompts.

Greedy decode with the served prompt format. Prints one TSV row per prompt:
class_index, expected_target, generated_target, exact_match, ms.
"""
import os
import sys
import time

REBAR = os.environ.get("REBAR_ROOT", "/home/eclipse/Documents/GitHub/rebar")
sys.path.insert(0, REBAR)
sys.path.insert(0, os.path.join(REBAR, "model"))

import torch  # noqa: E402
from arms import SHIPPED_INTENT_CKPT  # noqa: E402
from loader import load_arm  # noqa: E402

EOT = 256
TOOL_PREFIX = b"\ntool> "
MAX_NEW = 80

# CIFAR-10 class -> (prompt text, expected canonical target, expected tool.action)
MAPPING = [
    ("airplane", "schedule a meeting with Sara on Friday at 10:00",
     "schedule a meeting with Sara on Friday at 10:00", "meetings.create"),
    ("automobile", "add car wax to my shopping list",
     "add car wax to my shopping list", "shopping.create"),
    ("bird", "what is on my shopping list",
     "what is on my shopping list", "shopping.query"),
    ("cat", "log my insulin dose at noon",
     "log my insulin dose at noon", "meds.create"),
    ("deer", "i spent 40 dollars on diesel",
     "i spent 40 dollars on diesel", "expenses.create"),
    ("dog", "add a book called The Art of Racing to my reading list",
     "add a book called The Art of Racing to my reading list", "books.create"),
    ("frog", "remember that my wifi password is green",
     "remember that my wifi password is green", "facts.create"),
    ("horse", "what meetings do i have on Monday",
     "what meetings do i have on Monday", "meetings.query"),
    ("ship", "how much did i spend this week",
     "how much did i spend this week", "expenses.query"),
    ("truck", "mark my bicycle as bought",
     "mark my bicycle as bought", "shopping.edit"),
]


def main():
    torch.set_num_threads(int(os.environ.get("NTHREADS", "8")))
    model, _ck = load_arm(SHIPPED_INTENT_CKPT)
    print(f"# ckpt={SHIPPED_INTENT_CKPT}", file=sys.stderr)
    for ci, (cname, text, expected, op) in enumerate(MAPPING):
        ids = [EOT] + list(text.encode()) + list(TOOL_PREFIX)
        out = []
        t0 = time.time()
        with torch.no_grad():
            for _ in range(MAX_NEW):
                out_t = model(torch.tensor([ids]))
                logits = (out_t[0] if isinstance(out_t, tuple) else out_t)[0, -1]
                nxt = int(logits.argmax())
                if nxt == EOT:
                    break
                ids.append(nxt)
                out.append(nxt)
        ms = 1000 * (time.time() - t0)
        got = bytes(out).decode("utf-8", "replace").replace("\t", " ").replace("\n", " ")
        ok = got.strip() == expected
        print(f"{ci}\t{cname}\t{op}\t{expected}\t{got}\t{ok}\t{ms:.1f}")


if __name__ == "__main__":
    main()
