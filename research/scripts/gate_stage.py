"""Name-trie gate, stages A/B/C per the second external review.

Stage A - confidence-aware gating: the gate sees the model's first-char probability and the
trie candidate count; measure whether confidence separates correct from false completions.
Stage B - ambiguity resolution: when the first letter is ambiguous, the model emits a second
(and third) character and the trie re-filters; deterministic completion only when unique.
Stage C - the complete trade-off: exact accuracy, false completions, coverage and trie
latency, reported separately per stage.

Changes vs the first gate measurement (0.1253):
- the question's subject is EXCLUDED from candidates (as the controller does) - the first
  version could "complete" into the subject itself, which is a guaranteed false completion
- the trie reads the FULL passage, not the 180-char window the model saw
"""
import json
import os
import re
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import torch
from arch_rope import Net

MAXLEN = 320
ck = torch.load(os.path.join(HERE, "spike_weights", "qa_fresh.pt"),
                map_location="cpu", weights_only=False)
m = Net()
m.load_state_dict(ck["model"])
del ck
m.eval()
KJV_TEST = json.load(open(os.path.join(HERE, "spike_weights", "qa_expanded.json")))["test"]
print("fresh checkpoint loaded (%d items)" % len(KJV_TEST), flush=True)

def tok(s): return [min(259, b) for b in s.encode("ascii", "ignore")[:MAXLEN]]

def prompt_of(it):
    p = " ".join(it["passage"].split())[:180]
    return "Passage: %s\nQ: %s\nA:" % (p, it["q"])

SUBJ = re.compile(r"(?:did|was)\s+([A-Za-z]+)")
def subject_of(q):
    g = SUBJ.search(q)
    return g.group(1).lower() if g else ""

def names_of(passage):
    return set(re.findall(r"[A-Z][a-z]+", " ".join(passage.split())))

def next_chars(inputs, chunk=48):
    """Greedy next char + its softmax probability, batched over input strings."""
    chars, probs = [], []
    for s in range(0, len(inputs), chunk):
        batch = [tok(x) for x in inputs[s:s + chunk]]
        L = max(len(x) for x in batch)
        X = torch.full((len(batch), L), 32, dtype=torch.long)
        for i, x in enumerate(batch):
            X[i, :len(x)] = torch.tensor(x)
        with torch.no_grad():
            lg = m(X)
        for i, x in enumerate(batch):
            p = torch.softmax(lg[i, len(x) - 1].float(), -1)
            b = int(p.argmax())
            chars.append(chr(b))
            probs.append(float(p[b]))
    return chars, probs

items = KJV_TEST
prompts = [prompt_of(it) for it in items]
subjects = [subject_of(it["q"]) for it in items]
answers = [it["a"] for it in items]
names = [names_of(it["passage"]) for it in items]
n180 = [set(re.findall(r"[A-Z][a-z]+", " ".join(it["passage"].split())[:180])) for it in items]

def cands(i, prefix):
    return [x for x in names[i]
            if x.lower().startswith(prefix.lower()) and x.lower() != subjects[i]]

# ---- stage 0: replicate the first measurement (subject included, 180-char names) ----
c1, p1 = next_chars([p + " " for p in prompts])
s0_ok = sum(1 for i in range(len(items))
            if len([x for x in n180[i] if x.lower().startswith(c1[i].lower())]) == 1
            and answers[i].lower() in [x for x in n180[i]
                                       if x.lower().startswith(c1[i].lower())][0].lower())
print("stage0 as first measured (subj incl): %.4f correct" % (s0_ok / len(items)), flush=True)
fc = sum(1 for i in range(len(items)) if c1[i].lower() == answers[i][0].lower())
print("model first-char (harness metric)   : %.4f" % (fc / len(items)), flush=True)

t0 = time.perf_counter()
# ---- stage 1: subject excluded, full passage, one char ----
stage = [None] * len(items)     # completion stage per item
comp = [""] * len(items)
for i in range(len(items)):
    cc = cands(i, c1[i])
    if len(cc) == 1:
        comp[i] = cc[0]
        stage[i] = 1
amb2 = [i for i in range(len(items))
        if len(cands(i, c1[i])) > 1]
nocand = sum(1 for i in range(len(items)) if len(cands(i, c1[i])) == 0)
print("stage1: unique %d | ambiguous %d | no-candidate %d | of %d"
      % (len(amb2) * 0 + sum(1 for s in stage if s == 1), len(amb2), nocand, len(items)), flush=True)

# ---- stage 2: second character disambiguates ----
amb3 = []
if amb2:
    c2, _ = next_chars([prompts[i] + " " + c1[i] for i in amb2])
    for j, i in enumerate(amb2):
        cc = cands(i, c1[i] + c2[j])
        if len(cc) == 1:
            comp[i] = cc[0]
            stage[i] = 2
        elif len(cc) > 1:
            amb3.append((i, c2[j]))
# ---- stage 3: third character ----
if amb3:
    c3, _ = next_chars([prompts[i] + " " + c1[i] + cc2 for i, cc2 in amb3])
    for j, (i, cc2) in enumerate(amb3):
        cc = cands(i, c1[i] + cc2 + c3[j])
        if len(cc) == 1:
            comp[i] = cc[0]
            stage[i] = 3
print("stages: 1-char %d | 2-char %d | 3-char %d | still-ambiguous %d"
      % (sum(1 for s in stage if s == 1), sum(1 for s in stage if s == 2),
         sum(1 for s in stage if s == 3), len(amb3)), flush=True)
t_gen = time.perf_counter() - t0

# ---- stage C: trade-off table ----
def report(tag, sel):
    att = [i for i in sel if stage[i] is not None]
    ok = [i for i in att if answers[i].lower() in comp[i].lower()]
    fa = [i for i in att if answers[i].lower() not in comp[i].lower()]
    print("%-16s coverage %3d (%.2f) | correct %3d (%.4f) | false %3d | precision %.3f"
          % (tag, len(att), len(att) / len(items), len(ok), len(ok) / len(items),
             len(fa), len(ok) / max(1, len(att))), flush=True)
    return att, ok, fa

att, ok, fa = report("cumulative 1-3", range(len(items)))
for s in (1, 2, 3):
    report("stage %d only" % s, [i for i in range(len(items)) if stage[i] == s])

# ---- stage A: does confidence separate correct from false? ----
if ok and fa:
    print("p1 mean: correct %.3f | false %.3f" %
          (sum(p1[i] for i in ok) / len(ok), sum(p1[i] for i in fa) / len(fa)), flush=True)
for tau in (0.2, 0.4, 0.6, 0.8):
    sel = [i for i in att if p1[i] >= tau]
    o = [i for i in sel if answers[i].lower() in comp[i].lower()]
    print("  tau %.1f: coverage %3d | precision %.3f" %
          (tau, len(sel), len(o) / max(1, len(sel))), flush=True)

# ---- ambiguity structure: how much do longer prefixes resolve? ----
def oracle_prefix(k):
    hit = 0
    for i in range(len(items)):
        a = answers[i]
        cc = cands(i, a[:k])
        if len(cc) == 1 and a.lower() in cc[0].lower():
            hit += 1
    return hit / len(items)
for k in (1, 2, 3):
    print("oracle: answer's own %d-char prefix unique+correct: %.4f" % (k, oracle_prefix(k)), flush=True)

# ---- pure trie latency (no model) ----
t1 = time.perf_counter()
for rep in range(10):
    for i in range(len(items)):
        cands(i, c1[i])
trie_ms = (time.perf_counter() - t1) * 100
print("trie stage-1 latency: %.2f ms/query | generation passes included: %.0fs total"
      % (trie_ms / len(items), t_gen), flush=True)
# ---- verification, not confidence: does the completion sit near the subject? ----
# The review's Stage A proposed model confidence as the gate input; it separates nothing
# (0.571 vs 0.566) because the model is confidently wrong. The controller's actual safety
# mechanism is symbolic: the answer must satisfy the question's relation IN THE PASSAGE.
# For these templates that means proximity to the subject ("And Cush begat Nimrod" - the
# answer adjoins the subject, whichever direction the template asks in).
def near_subject(i, c, w):
    if not c:
        return False
    pas = " ".join(items[i]["passage"].split()).lower()
    for ms in re.finditer(re.escape(subjects[i]), pas):
        for mc in re.finditer(re.escape(c.lower()), pas):
            if abs(mc.start() - ms.start()) <= w:
                return True
    return False

for w in (30, 60):
    sel = [i for i in att if near_subject(i, comp[i], w)]
    o = [i for i in sel if answers[i].lower() in comp[i].lower()]
    print("verified w=%d: coverage %3d | correct %3d (%.4f) | precision %.3f"
          % (w, len(sel), len(o), len(o) / len(items), len(o) / max(1, len(sel))), flush=True)
ans_near = sum(1 for i in range(len(items)) if near_subject(i, answers[i], 60))
print("oracle: answer itself within 60 of subject: %.4f (verification must not kill the ceiling)"
      % (ans_near / len(items)), flush=True)

json.dump({"comp": comp, "stage": stage, "p1": p1, "c1": c1},
          open("gate_stage.json", "w"))
print("GATE-STAGE-DONE", flush=True)
