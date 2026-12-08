"""Seam B smoke, standalone: question-only retrieval -> tile as context -> gated pipeline."""
import json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import torch
from arch_rope import Net
from common import build_doc
from lexical_index import LexicalIndex

MAXLEN = 320
ck = torch.load(os.path.join(HERE, "spike_weights", "qa_fresh.pt"), map_location="cpu", weights_only=False)
m = Net(); m.load_state_dict(ck["model"]); del ck; m.eval()
KJV_TEST = json.load(open(os.path.join(HERE, "spike_weights", "qa_expanded.json")))["test"]
print("model loaded", flush=True)

def tok(s): return [min(259, b) for b in s.encode("ascii", "ignore")[:MAXLEN]]
def first_chars(prompts, chunk=64):
    out = []
    for s0 in range(0, len(prompts), chunk):
        batch = [tok(p + " ") for p in prompts[s0:s0 + chunk]]
        L = max(len(x) for x in batch)
        X = torch.full((len(batch), L), 32, dtype=torch.long)
        for i, x in enumerate(batch): X[i, :len(x)] = torch.tensor(x)
        with torch.no_grad(): lg = m(X)
        for i, x in enumerate(batch): out.append(chr(int(lg[i, len(x) - 1].argmax())))
    return out

doc, _ = build_doc(32)
t1 = time.perf_counter()
L = LexicalIndex(1024).build(doc)
print("index built %.1fs %s" % (time.perf_counter() - t1, L.footprint()), flush=True)

sub = KJV_TEST[:100]
tiles = [L.search(it["q"], k=1)[0][0] for it in sub]
bprompts = ["Passage: %s\nQ: %s\nA:" %
            (" ".join(doc[t*1024:(t+1)*1024].decode("latin-1", "ignore").split())[:180], it["q"])
            for t, it in zip(tiles, sub)]
t2 = time.perf_counter()
bchars = first_chars(bprompts)
print("forward %.0fs" % (time.perf_counter() - t2), flush=True)
b_ok = b_hit = 0
for i, it in enumerate(sub):
    ttext = doc[tiles[i]*1024:(tiles[i]+1)*1024].decode("latin-1", "ignore")
    if it["a"].lower() in ttext.lower(): b_hit += 1
    names = set(re.findall(r"[A-Z][a-z]+", " ".join(ttext.split())[:180]))
    cand = [nm for nm in names if nm.lower().startswith(bchars[i].lower())]
    if len(cand) == 1 and it["a"].lower() in cand[0].lower(): b_ok += 1
print("B question-only: top-1 tile contains answer: %d/100" % b_hit, flush=True)
print("B question-only: gated end-to-end correct:   %d/100" % b_ok, flush=True)
print("B-SMOKE-DONE", flush=True)
