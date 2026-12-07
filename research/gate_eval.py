"""Integration seam A+B, tested at runtime on the fresh-pairs checkpoint (CPU).

A1 COPY-TABLE GATE as planned: the trailing 16-byte window is looked up in the passage; a hit
    forces the next byte. DESIGN FINDING measured here rather than assumed: in QA prompts the
    trailing window is "...<question>\\nA: <c>" - the wrapper bytes never appear in the passage,
    so an exact 16-byte gate CANNOT fire. The activation rate is measured, not assumed.
A2 NAME-TRIE GATE, the working seam: the model emits the first character; if exactly one name
    in the passage starts with it, the trie finishes the name. "Model starts, memory finishes":
    it converts measured first-char competence (0.22) into whole-name answers where ungated
    generation scores 0.00.
B  MEMORY-TOKENS SMOKE (question-only): no passage supplied; TF-IDF retrieves the top tile from
    the 33.6 MB document, the tile text becomes the context, the same gated pipeline runs.
    This measures the full chain: retrieve -> context -> model -> gate.
"""
import json, os, re, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import torch
from arch_rope import Net

MAXLEN = 320
CKPT = os.path.join(HERE, "spike_weights", "qa_fresh.pt")
KJV_TEST = json.load(open(os.path.join(HERE, "spike_weights", "qa_expanded.json")))["test"]

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
m = Net()
m.load_state_dict(ck["model"]); del ck
m.eval()
print("fresh checkpoint loaded (%d held-out items)" % len(KJV_TEST), flush=True)

def tok(s):
    return [min(259, b) for b in s.encode("ascii", "ignore")[:MAXLEN]]

def prep(it):
    passage = " ".join(it["passage"].split())[:180]
    return "Passage: %s\nQ: %s\nA:" % (passage, it["q"]), passage

def first_chars(prompts, chunk=64):
    """Batched teacher-forced first character (same rule as the harness metric)."""
    out = []
    for s in range(0, len(prompts), chunk):
        batch = [tok(p + " ") for p in prompts[s:s + chunk]]
        L = max(len(x) for x in batch)
        X = torch.full((len(batch), L), 32, dtype=torch.long)
        for i, x in enumerate(batch):
            X[i, :len(x)] = torch.tensor(x)
        with torch.no_grad():
            lg = m(X)
        for i, x in enumerate(batch):
            out.append(chr(int(lg[i, len(x) - 1].argmax())))
    return out

def names_in(text):
    return set(re.findall(r"[A-Z][a-z]+", text))

items = KJV_TEST
prompts, passages = zip(*[prep(it) for it in items])
answers = [it["a"] for it in items]

t0 = time.perf_counter()
chars = first_chars(prompts)
print("first-char forward done in %.0fs" % (time.perf_counter() - t0), flush=True)

act = 0
for p, c in zip(prompts, chars):
    window = (p + " " + c)[-16:]
    if window and window in p:
        act += 1
print("A1 exact 16-byte window activation: %d/%d" % (act, len(items)), flush=True)

fc_ok = gated_ok = ceiling = amb = 0
for it, p, c, ans in zip(items, prompts, chars, answers):
    names = names_in(" ".join(it["passage"].split())[:180])
    if c.lower() == ans[0].lower():
        fc_ok += 1
    cand = [n for n in names if n.lower().startswith(c.lower())]
    if len(cand) == 1:
        if ans.lower() in cand[0].lower():
            gated_ok += 1
    elif len(cand) > 1:
        amb += 1
    oc = [n for n in names if n.lower().startswith(ans[0].lower())]
    if len(oc) == 1 and ans.lower() in oc[0].lower():
        ceiling += 1
n = len(items)
print("A2 first-char (reproduces harness): %.4f" % (fc_ok / n), flush=True)
print("A2 gated substring accuracy:        %.4f  (ungated: 0.0000)" % (gated_ok / n), flush=True)
print("A2 ceiling with oracle first char:   %.4f" % (ceiling / n), flush=True)
print("A2 ambiguous-first-letter items:     %d/%d" % (amb, n), flush=True)

from common import build_doc
from lexical_index import LexicalIndex

doc, _ = build_doc(32)
t1 = time.perf_counter()
L = LexicalIndex(1024).build(doc)
print("B index built in %.1fs (%s)" % (time.perf_counter() - t1, L.footprint()), flush=True)

sub = items[:100]
tiles = [L.search(it["q"], k=1)[0][0] for it in sub]
bprompts = ["Passage: %s\nQ: %s\nA:" %
            (" ".join(doc[t * 1024:(t + 1) * 1024].decode("latin-1", "ignore").split())[:180], it["q"])
            for t, it in zip(tiles, sub)]
bchars = first_chars(bprompts)
b_ok = b_tile_hit = 0
for i, it in enumerate(sub):
    ttext = doc[tiles[i] * 1024:(tiles[i] + 1) * 1024].decode("latin-1", "ignore")
    if it["a"].lower() in ttext.lower():
        b_tile_hit += 1
    names = names_in(" ".join(ttext.split())[:180])
    cand = [nm for nm in names if nm.lower().startswith(bchars[i].lower())]
    if len(cand) == 1 and it["a"].lower() in cand[0].lower():
        b_ok += 1
print("B question-only: top-1 tile contains answer: %d/100" % b_tile_hit, flush=True)
print("B question-only: gated end-to-end correct:   %d/100" % b_ok, flush=True)
print("GATE-EVAL-DONE", flush=True)
