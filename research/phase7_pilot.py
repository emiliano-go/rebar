"""Phase 7 pilot: build a teacher corpus and measure the base model's perplexity on it.

There is no API key here, so the teacher is the composer in qa_paragraph.py: it writes fluent,
factual, encyclopedia-style paragraphs from the KJV. That is exactly the target style, and it is
generated without a training signal from the model being measured.

The number this produces is the baseline the distillation run has to beat.
"""
import re, sys, json
from collections import Counter
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import qa_paragraph as QP
from rebarloop_fast import load_model

T = 512
dev = "cuda"

verses = QP.verses
name_counts = Counter()
for v in verses:
    for m in re.finditer(r"\b([A-Z][a-z]{2,})\b", v):
        name_counts[m.group(1)] += 1
# entities with enough material to have a paragraph
entities = [n for n, c in name_counts.most_common(4000)
            if c >= 3 and n not in QP.STOP][:600]
print("entities: %d" % len(entities), flush=True)

paras = []
for i, e in enumerate(entities):
    try:
        p = QP.paragraph(e)
    except Exception:
        continue
    if p and len(p) > 80:
        paras.append(p)
    if i % 100 == 0:
        print("  %d/%d -> %d paragraphs" % (i, len(entities), len(paras)), flush=True)
print("teacher paragraphs: %d" % len(paras), flush=True)
json.dump(paras, open("teacher_paragraphs.json", "w"), indent=1)

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

losses, nbytes = [], 0
with torch.no_grad():
    for p in paras[:200]:
        b = p.encode("ascii", "ignore")[:T - 1]
        if len(b) < 40:
            continue
        ids = torch.tensor([[int(c) for c in b]], dtype=torch.long, device=dev)
        lg = model(ids, ids_cpu=ids.cpu())
        lg = lg[0] if isinstance(lg, tuple) else lg
        loss = torch.nn.functional.cross_entropy(
            lg[0, :-1].reshape(-1, lg.shape[-1]), ids[0, 1:])
        losses.append(float(loss)); nbytes += len(b) - 1
p = float(np.exp(np.mean(losses)))
print("BASE MODEL on teacher paragraphs: mean loss %.3f | perplexity %.2f | %d paragraphs, %d bytes"
      % (np.mean(losses), p, len(losses), nbytes))
json.dump({"loss": float(np.mean(losses)), "ppl": p, "n_paras": len(losses),
           "n_bytes": nbytes}, open("phase7_pilot.json", "w"), indent=1)
