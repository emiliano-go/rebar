"""E2 (Track B): writing and instruction evaluation for the 40M model, on CPU.

Track B's question is whether the model can provide a genuinely useful conversational
experience (summarize / rewrite / diff). Measured, not vibes, and in the review's order of
operations:

  part 0  the loading path is validated by reproducing the KNOWN held-out BPB
          (stories ~1.15, KJV ~1.79). If it does not reproduce, the run stops: nothing
          downstream may be trusted from a tool that cannot reproduce a known number.
  part 1  writing samples, verbatim (fluency is the already-measured BPB).
  part 2  instruction compliance: 8 mechanical instructions, 8 bytes each, greedy.
          Compliance is defined BEFORE generation, in code, per item.
  part 3  summarize: 4-gram overlap between a 40-byte continuation and its source passage
          (high overlap = parroting, low = drift; compression is the goal neither reached).
  part 4  rewrite: Levenshtein distance from the source (0 = pure copy, the task is to move).
  part 5  diff: the consumer gold "300->450, 3->5 weeks" - does a 24-byte completion
          surface the changed numbers at all.

Everything greedy (deterministic) except one labelled temperature-0.8 sample.
Outputs saved to e2_write.json after every part so a timeout loses nothing.
"""
import json
import os
import sys
import time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SW = os.path.join(HERE, "spike_weights")
sys.path.insert(0, SW)
from arch_rope import Net

torch.set_num_threads(8)
torch.set_grad_enabled(False)
CKPT = os.path.join(SW, "pretrain40_rope_mix.pt")
OUT = os.path.join(HERE, "e2_write.json")

tok = lambda s: [b if b < 260 else 32 for b in s.encode("latin-1", "ignore")]  # noqa: E731
untok = lambda ids: bytes(i if i < 256 else 32 for i in ids).decode("latin-1")  # noqa: E731

def load():
    m = Net(vocab=260, d=1280, k_blocks=2, passes=6)
    m.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["model"])
    m.eval()
    return m

def bpb(m, path, n_windows=16, T=256):
    raw = open(path, "rb").read()[-120_000:]
    t = torch.tensor([b if b < 260 else 32 for b in raw], dtype=torch.long)
    n = (t.numel() // T) * T
    t = t[-n:].view(-1, T)          # the tail = held-out
    tot = cnt = 0
    for i in range(0, min(n_windows, t.shape[0]), 4):
        ids = t[i:i + 4]
        lg = m(ids)
        tot += float(torch.nn.functional.cross_entropy(
            lg[:, :-1].reshape(-1, 260), ids[:, 1:].reshape(-1), reduction="sum"))
        cnt += ids[:, 1:].numel()
    return tot / 0.6931471805599453 / cnt

def generate(m, prompt, n_bytes, temp=0.0):
    """Returns ONLY the generated continuation, never the prompt. The first version returned
    the whole string, so downstream checks matched the echoed prompt (false copy-banana and
    diff-450 hits). The continuation is sliced by token count, which stays exact even if a
    byte maps to another codepoint."""
    ids = list(tok(prompt))
    n_prompt = len(ids)
    for _ in range(n_bytes):
        x = torch.tensor([ids[-255:]], dtype=torch.long)
        lg = m(x)[0, -1]
        if temp == 0.0:
            ids.append(int(lg.argmax()))
        else:
            p = torch.softmax(lg / temp, -1)
            ids.append(int(torch.multinomial(p, 1)))
    return untok(ids[n_prompt:])

def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]

def first_word(s):
    import re
    m = re.search(r"[A-Za-z']+", s)
    return m.group(0) if m else ""

R = {}
def save():
    json.dump(R, open(OUT, "w"), indent=1)

print("part 0: reproduce known held-out BPB (loading-path gate)", flush=True)
m = load()
t0 = time.perf_counter()
bpb_st = bpb(m, os.path.join(SW, "stories.txt"))
bpb_kj = bpb(m, os.path.join(HERE, "_paper/kjv.txt"))
R["bpb_stories"], R["bpb_kjv"] = bpb_st, bpb_kj
save()
known_ok = abs(bpb_st - 1.154) < 0.12 and abs(bpb_kj - 1.790) < 0.12
print("  stories %.3f (known 1.154) | kjv %.3f (known 1.790) | gate %s | %.0fs"
      % (bpb_st, bpb_kj, "OPEN" if known_ok else "FAILED - STOP", time.perf_counter() - t0),
      flush=True)
if not known_ok:
    sys.exit(2)

print("part 1: writing samples (verbatim)", flush=True)
R["writing"] = []
for prompt in ["Once upon a time there was a little girl named Lily who",
               "One day a small dog found a red ball and",
               "The boy looked at the sky and said,"]:
    txt = generate(m, prompt, 48)
    txt8 = generate(m, prompt, 48, temp=0.8)
    R["writing"].append({"prompt": prompt, "greedy": txt, "t0.8": txt8})
    print("  %-50s -> %r" % (prompt[:48], txt), flush=True)
save()

print("part 2: instruction compliance (8 mechanical items, greedy, 8 bytes)", flush=True)
ITEMS = [
    ("starts-tomorrow", "Write a sentence that starts with the word Tomorrow.\n",
     lambda o: first_word(o).lower() == "tomorrow"),
    ("starts-today",   "Write a sentence that starts with the word Today.\n",
     lambda o: first_word(o).lower() == "today"),
    ("starts-please",  "Write a sentence that starts with the word Please.\n",
     lambda o: first_word(o).lower() == "please"),
    ("all-caps",       "Write in capital letters only.\n",
     lambda o: any(c.isalpha() for c in o) and not any(c.islower() for c in o)),
    ("lowercase-only", "Write in lowercase letters only.\n",
     lambda o: any(c.isalpha() for c in o) and not any(c.isupper() for c in o)),
    ("one-word",       "Answer with one word only. What color is grass?\n",
     lambda o: len(o.split()) <= 1),
    ("copy-banana",    "Repeat the word banana exactly.\n",
     lambda o: "banana" in o.lower()),
    ("copy-number",    "Repeat the number 42 exactly.\n",
     lambda o: "42" in o),
]
R["compliance"] = []
for name, prompt, ok in ITEMS:
    o = generate(m, prompt, 8)
    hit = bool(ok(o))
    echoed = o.strip().startswith(prompt.strip()[:12])
    R["compliance"].append({"item": name, "out": o, "ok": hit, "echoed": echoed})
    print("  %-15s %-6s echo:%-3s %r" % (name, "OK" if hit else "no", "yes" if echoed else "-", o), flush=True)
R["compliance_rate"] = sum(c["ok"] for c in R["compliance"]) / len(R["compliance"])
print("  compliance: %d/%d" % (sum(c['ok'] for c in R['compliance']), len(R["compliance"])), flush=True)
save()

print("part 3: summarize (4-gram overlap with source; parroting vs drift)", flush=True)
PASSAGES = [
    ("meeting", "The meeting on 15 November was short. We postponed the kitchen work to January "
                "because the carpenter is on holiday until the 5th."),
    ("weather", "Heavy rain is expected tomorrow morning in the south of the country. The roads "
                "may flood and schools could close for the day."),
]
R["summarize"] = []
for name, src in PASSAGES:
    prompt = src + "\nSummary:"
    o = generate(m, prompt, 40)
    src_words = src.lower().split()
    out_words = o.lower().split()
    grams = [tuple(out_words[i:i + 4]) for i in range(max(0, len(out_words) - 3))]
    hit = sum(1 for g in grams if " ".join(g) in src.lower())
    ov = hit / len(grams) if grams else 0.0
    R["summarize"].append({"name": name, "out": o, "overlap4": round(ov, 2)})
    print("  %-8s overlap %.2f %r" % (name, ov, o), flush=True)
save()

print("part 4: rewrite (Levenshtein distance from source; 0 = pure copy)", flush=True)
SRC = "hey, can you send the report today"
prompt = "Rewrite this sentence formally: %s\nRewritten:" % SRC
o = generate(m, prompt, 40)
d = lev(SRC.lower(), o.strip().lower())
R["rewrite"] = {"source": SRC, "out": o, "lev": d}
print("  lev %d | %r" % (d, o), flush=True)
save()

print("part 5: diff (consumer gold 300->450, 3->5 weeks)", flush=True)
DIFFPROMPT = ("Cost estimate 300 dollars per year. Timeline three weeks.\n"
              "Cost estimate 450 dollars per year including backups. Timeline five weeks.\n"
              "The change:")
o = generate(m, DIFFPROMPT, 24)
R["diff"] = {"out": o, "has_450": "450" in o,
             "has_week5": ("five" in o.lower()) or ("5" in o), "has_300": "300" in o}
print("  %r | 450:%s five/5:%s" % (o, R["diff"]["has_450"], R["diff"]["has_week5"]), flush=True)
save()
print("E2-WRITE-DONE", flush=True)
