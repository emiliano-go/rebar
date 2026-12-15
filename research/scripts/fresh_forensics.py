"""Forensics extension: run the decisive probes on the FRESH-pairs checkpoint.

The forensics subagent established, on the OLD checkpoints (qa40.pt 10k, qa40_20k.pt 20k):
  H1  no in-context copy of unseen names - novel-name probe 0/30 exact, 2/30 first-char (chance)
  H2  the 20k overfit: test first-char 0.1654 < majority-letter baseline 0.1905
  H3  train passages ARE read (0.59 -> 0.19 without), test passages are NOT (0.165 -> 0.16)
  plus: the 10k run's logged "0.00" was a still-broken metric (disk re-measure: 0.37 train).

The fresh-pairs run (qa_fresh.pt) was designed to force the copy circuit. Its own final
metrics (fresh-firstchar 0.79, KJV held-out first-char 0.2206, substring 0.00) leave one
question open: does the fresh model READ the KJV passage on held-out items, or is its 0.79
a train-distribution artifact of the fresh-pair generator? Two probes answer it:

P1  first-char on all 399 held-out with EMPTY and with MISMATCHED passage
    (correct-passage 0.2206 already measured in gate_eval on this checkpoint today)
P2  the subagent's novel-name probe, on the fresh model: 30 invented names,
    first-char + 16-byte greedy generation
"""
import json
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import torch
from arch_rope import Net

MAXLEN = 320
CKPT = os.path.join(HERE, "spike_weights", "qa_fresh.pt")
data = json.load(open(os.path.join(HERE, "spike_weights", "qa_expanded.json")))
KJV_TEST = data["test"]

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
m = Net()
m.load_state_dict(ck["model"])
del ck
m.eval()
print("fresh checkpoint loaded (%d held-out items)" % len(KJV_TEST), flush=True)

def tok(s):
    return [min(259, b) for b in s.encode("ascii", "ignore")[:MAXLEN]]

def prep(passage, q):
    p = " ".join(passage.split())[:180]
    return "Passage: %s\nQ: %s\nA:" % (p, q)

def first_chars(prompts, chunk=48):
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

def generate(prompts, nbytes=16):
    seqs = [tok(p) for p in prompts]
    outs = [[] for _ in seqs]
    for _ in range(nbytes):
        L = max(len(s) for s in seqs)
        X = torch.full((len(seqs), L), 32, dtype=torch.long)
        for i, s in enumerate(seqs):
            X[i, :len(s)] = torch.tensor(s)
        with torch.no_grad():
            lg = m(X)
        for i, s in enumerate(seqs):
            b = int(lg[i, len(s) - 1].argmax())
            outs[i].append(b)
            s.append(b)
    return [bytes(o).decode("latin-1", "ignore") for o in outs]

# --- P1: does the fresh model read the passage on held-out items? ------------
t0 = time.perf_counter()
items = KJV_TEST
n = len(items)
empty_prompts = [prep("", it["q"]) for it in items]
mis_prompts = [prep(items[(i + 1) % n]["passage"], it["q"]) for i, it in enumerate(items)]
mis_has_gold = sum(
    1 for i, it in enumerate(items)
    if it["a"].lower() in " ".join(items[(i + 1) % n]["passage"].split())[:180].lower())
print("P1 mismatch-donor contains gold: %d/%d (confound measured, not assumed)" % (mis_has_gold, n), flush=True)
e_chars = first_chars(empty_prompts)
m_chars = first_chars(mis_prompts)
e_ok = sum(1 for ch, it in zip(e_chars, items) if ch.lower() == it["a"][0].lower())
m_ok = sum(1 for ch, it in zip(m_chars, items) if ch.lower() == it["a"][0].lower())
print("P1 held-out first-char (n=%d): correct 0.2206 (gate_eval, same ckpt) "
      "| EMPTY %.4f | MISMATCHED %.4f" % (n, e_ok / n, m_ok / n), flush=True)
print("P1 elapsed %.0fs" % (time.perf_counter() - t0), flush=True)

# --- P2: novel-name copy probe (the subagent's 2c, fresh model) -------------
CANDIDATES = [
    "Hubithkaiza", "Hubelkhub", "Zarelkzar", "Hubkaiandac", "Zenoram", "Kalthib",
    "Abezurath", "Mishkalab", "Toraben", "Halzius", "Beliazur", "Naphtuzar",
    "Zephalon", "Karmiuth", "Josibekar", "Zabudai", "Elizuram", "Sheklezar",
    "Baalithzar", "Mehetab", "Zurielai", "Harnephus", "Jashubal", "Ithraza",
    "Malchizor", "Dekrabeth", "Seraiahuz", "Ahimaath", "Huppithzar", "Nohah",
    "Kelosith", "Eliabzur", "Zoheth", "Hadadezer", "Ishbazur", "Michazur",
    "Pelatith", "Shearzuri", "Ulaiath", "Zimriath"]
corpus_text = json.dumps(data).lower()
names = [x for x in CANDIDATES if x.lower() not in corpus_text]
names = [x for x in names if len(x) >= 5][:15] + [x for x in names if len(x) >= 5][15:30]
print("P2 %d invented names verified absent from the dataset" % len(names), flush=True)
fathers, sons = names[:15], names[15:30]
gold = sons
P2P = ["Passage: And %s begat %s in the land of Kenan.\nQ: Who did %s beget?\nA:"
       % (f, s, f) for f, s in zip(fathers, sons)]
p2_chars = first_chars(P2P)
p2_gen = generate(P2P, 16)
fc = sum(1 for ch, s in zip(p2_chars, sons) if ch.lower() == s[0].lower())
sub = sum(1 for g, s in zip(p2_gen, sons) if s.lower() in g.lower())
print("P2 novel names: first-char %d/%d | 16-byte substring %d/%d" % (fc, len(sons), sub, len(sons)), flush=True)
for g, s, f in list(zip(p2_gen, sons, fathers))[:5]:
    print("   gold %-12s <- %s" % (s, repr(g[:24])), flush=True)
print("FRESH-FORENSICS-DONE", flush=True)
