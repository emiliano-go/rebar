"""Thinking with its own written words: byte-level chain of thought (05/12/26).

"Injecting text as it thinks" has four forms; two are already measured:
  - injected RETRIEVED text at the input  (memory tokens, seam B): FAILED naively (0/100)
  - injected EXACT text at the head      (name-trie gate, seam A2): WORKS (0.00 -> 0.1253)
This probe measures the pure remaining form: the model writes its OWN thinking bytes
between question and answer and reads them back.

Task: pointer chasing over byte facts. "p=4 q=7 r=2 s=9 t=q u=t" then a query letter.
  direct query (p?)  -> gold = p's digit
  alias1   (t?)      -> t points to q            -> gold = q's digit
  alias2   (u?)      -> u points to t points to q -> gold = q's digit
The oracle chain-of-thought writes the pointer chase one hop per byte:
  direct: "pp" + digit | alias1: "qq" + digit | alias2: "tq" + digit
Every written byte is then a 1-HOP COPY from context - the 2-hop composition is
externalised into the written stream. That is the claim under test.

Configs (same model class, steps, seed, data):
  direct   : question -> answer            (composition must happen inside the forward)
  pause4   : question -> 4 PAUSE -> answer (room + compute only, already failed on LM loss)
  cot2     : question -> 2 written bytes -> answer, scratch SUPERVISED with the oracle chase
  free4    : question -> 4 self-written bytes -> answer, scratch unsupervised (pure emergence)
  direct@1 / cot2@1 : same at passes=1 - does written thought SUBSTITUTE for internal depth?
Note: cot2 supervises 3 targets per sample vs 1, so it carries more signal per sample;
the comparison measures inference capability, not equal supervision.
"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "spike_weights"))
import numpy as np, torch
from arch_rope import Net

STEPS = int(os.environ.get("STEPS", "3000"))
B, LR, PAUSE = 32, 3e-3, 258
DIRECT = "pqrs"
QTYPE = {"p": "direct", "q": "direct", "r": "direct", "s": "direct", "t": "alias1", "u": "alias2"}

def sample(rng, q):
    digits = rng.choice(np.arange(10), size=4, replace=False)
    facts = "p=%d q=%d r=%d s=%d t=q u=t" % tuple(int(d) for d in digits)
    if QTYPE[q] == "direct":
        scratch, gold = q * 2, int(digits[DIRECT.index(q)])
    elif QTYPE[q] == "alias1":
        scratch, gold = "qq", int(digits[DIRECT.index("q")])
    else:
        scratch, gold = "tq", int(digits[DIRECT.index("q")])
    prompt = "%s %s?" % (facts, q)
    return prompt, gold, scratch

def draw(rng):
    q = DIRECT[rng.integers(0, 4)] if rng.random() < 0.5 else ("t" if rng.random() < 0.5 else "u")
    return sample(rng, q) + (q,)

def build(rng, cfg, n, items=None, free_bytes=None):
    """Return (ids, lab) batch. lab[i] = target byte predicted FROM position i.
    items: pre-sampled (prompt, gold, scratch, q) tuples - REQUIRED for free4 so the
    self-written bytes come from the SAME prompts the batch trains on."""
    ids, lab = [], []
    for i in range(n):
        prompt, gold, scratch, q = items[i] if items is not None else draw(rng)
        p = [min(259, b) for b in prompt.encode()]
        g = ord(str(gold))
        if cfg == "direct":
            full, sup = p + [g], [(len(p) - 1, g)]
        elif cfg == "pause4":
            full, sup = p + [PAUSE] * 4 + [g], [(len(p) + 3, g)]
        elif cfg == "cot2":
            sc = [ord(c) for c in scratch]
            full, sup = p + sc + [g], [(len(p) - 1, sc[0]), (len(p), sc[1]), (len(p) + 1, g)]
        elif cfg == "free4":
            free = free_bytes[i]
            full, sup = p + free + [g], [(len(p) + 3, g)]
        L = [-100] * len(full)
        for i, t in sup:
            L[i] = t
        ids.append(full); lab.append(L)
    mx = max(len(x) for x in ids)
    X = torch.full((n, mx), 32, dtype=torch.long)
    La = torch.full((n, mx), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(ids, lab)):
        X[i, :len(x)] = torch.tensor(x); La[i, :len(y)] = torch.tensor(y)
    return X, La

def prompts_for(rng, n):
    out = []
    for _ in range(n):
        q = DIRECT[rng.integers(0, 4)] if rng.random() < 0.5 else ("t" if rng.random() < 0.5 else "u")
        p, gold, scratch = sample(rng, q)
        out.append(([min(259, b) for b in p.encode()], gold, scratch, q))
    return out

@torch.no_grad()
def gen(model, seqs, k):
    """Greedily extend each sequence by k bytes; returns appended bytes."""
    cur = [list(s) for s in seqs]
    made = [[] for _ in cur]
    for _ in range(k):
        mx = max(len(c) for c in cur)
        X = torch.full((len(cur), mx), 32, dtype=torch.long)
        for i, c in enumerate(cur):
            X[i, :len(c)] = torch.tensor(c)
        lg = model(X)
        for i, c in enumerate(cur):
            b = int(lg[i, len(c) - 1].argmax())
            made[i].append(b); c.append(b)
    return made

def evaluate(model, cfg):
    rng = np.random.default_rng(999)
    items = prompts_for(rng, 192)
    acc = {"direct": [0, 0], "alias1": [0, 0], "alias2": [0, 0]}
    scratch_ok = [0, 0]
    for s in range(0, len(items), 64):
        chunk = items[s:s + 64]
        base = [p for p, _, _, _ in chunk]
        if cfg == "direct":
            made = gen(model, base, 1)
        elif cfg == "pause4":
            made = gen(model, [p + [PAUSE] * 4 for p in base], 1)
        elif cfg == "cot2":
            scr = gen(model, base, 2)
            made = gen(model, [p + s2 for p, s2 in zip(base, scr)], 1)
            for (p, gold, oracle, q), s2 in zip(chunk, scr):
                scratch_ok[0] += int(bytes(s2).decode("latin-1") == oracle)
                scratch_ok[1] += 1
        elif cfg == "free4":
            scr = gen(model, base, 4)
            made = gen(model, [p + s2 for p, s2 in zip(base, scr)], 1)
        for (p, gold, scratch, q), m in zip(chunk, made):
            got = chr(m[-1])
            key = QTYPE[q]
            acc[key][0] += int(got == str(gold)); acc[key][1] += 1
    return {k: v[0] / v[1] for k, v in acc.items()}, scratch_ok

def run(cfg, passes):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    m = Net(vocab=260, d=128, k_blocks=2, passes=passes)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    t0 = time.perf_counter()
    for step in range(1, STEPS + 1):
        m.train()
        if cfg == "free4":
            items = [draw(rng) for _ in range(B)]
            prompts = [[min(259, b) for b in it[0].encode()] for it in items]
            with torch.no_grad():
                frees = gen(m, prompts, 4)
            X, La = build(rng, "free4", B, items=items, free_bytes=frees)
        else:
            X, La = build(rng, cfg, B)
        lg = m(X)
        lt = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, 260),
                                               La[:, :-1].reshape(-1),
                                               ignore_index=-100, reduction="none")
        mask = La[:, :-1].reshape(-1) != -100
        loss = lt[mask].mean() if mask.any() else lt.mean() * 0
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    acc, scratch_ok = evaluate(m, cfg)
    print("  %-9s p%d | 2-hop %.2f | 1-hop %.2f | direct %.2f | scratch %d/%d | %.0fs"
          % (cfg, passes, acc["alias2"], acc["alias1"], acc["direct"],
             scratch_ok[0], scratch_ok[1], time.perf_counter() - t0), flush=True)
    return acc

if __name__ == "__main__":
    print("byte-level chain of thought: pointer chasing, %d steps, d=128" % STEPS, flush=True)
    out = {}
    for cfg, passes in [("direct", 4), ("pause4", 4), ("cot2", 4), ("free4", 4),
                        ("direct", 1), ("cot2", 1)]:
        out["%s@%d" % (cfg, passes)] = run(cfg, passes)
    import json
    json.dump(out, open("cot_probe.json", "w"), indent=1)
    print("COT-PROBE-DONE", flush=True)
