"""B3 threshold sweep: does any p_yes operating point meet the frozen gate
(pos >=34/40, traps 20/20 refused)? The battery items are frozen; this probe
only reads the model's first-byte confidence per item and reports the
(pos_ok, trap_ok, neg_ok) frontier over thresholds."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "tool_system"))
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")

import torch  # noqa: E402
from v6 import Rebar6  # noqa: E402

EOT = 256
CKPT = "/data/ornith-byte/rebar8_pairs.pt"

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
kw = dict(ck.get("arm_kw") or dict(levels=4, gdn2=True, use_index=False,
                                   exact_every=4, moe=True, zp=True))
m = Rebar6(d=128, layers=8, **kw)
m.load_state_dict(ck["model"], strict=False)
if "gates" in ck and hasattr(m, "gates"):
    for n, v in ck["gates"].items():
        if n in m.gates.names:
            m.gates.open_(n, value=v)
m.eval()

items = json.load(open(os.path.join(HERE, "tool_system",
                                    "pair_battery.json")))["items"]
rows = []
with torch.no_grad():
    for it in items:
        r = it["record"]
        prompt = ("doc: %s\nrec: %s = %s\nrelated: "
                  % (it["doc"], r["title"], r["value"]))
        ids = [EOT] + list(bytes(prompt, "utf-8"))
        t = torch.tensor([ids], dtype=torch.long)
        logits, _ = m(t, ids_cpu=t.cpu())
        probs = torch.softmax(logits[0, -1], dim=-1)
        p_yes = float(probs[ord("y")])
        rows.append((it["kind"], it["label"], p_yes, it["id"]))

rows.sort(key=lambda x: -x[2])
print("top-12 by p_yes (kind label p_yes id):")
for kind, lab, p, i in rows[:12]:
    print("  %-4s %-9s %.4f %s" % (kind, lab, p, i))
print("bottom-6:")
for kind, lab, p, i in rows[-6:]:
    print("  %-4s %-9s %.4f %s" % (kind, lab, p, i))

print("\nthreshold frontier (t: pos_ok/40 trap_ok/20 neg_ok/16):")
best = None
for t in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
          0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]:
    pos = sum(1 for k, l_, p, _ in rows if k == "pos" and p >= t)
    trap = sum(1 for k, l_, p, _ in rows if k == "trap" and p < t)
    neg = sum(1 for k, l_, p, _ in rows if k == "neg" and p < t)
    tag = ""
    if pos >= 34 and trap == 20:
        tag = "  <== GATE MET"
        if best is None:
            best = (t, pos, trap, neg)
    print("  t=%.2f: %d/40  %d/20  %d/16%s" % (t, pos, trap, neg, tag))
print("\nBEST:", best)
