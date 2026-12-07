"""Phase 7: distil the teacher register into the trunk, with the no-regression gate attached.

Target: beat perplexity 8.30 on held-out teacher paragraphs.
Gate: the 1 MiB copy must stay 1.000. If it drops, the run is rejected, not shipped.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src"); sys.path.insert(0, ".")
import bench_qa as Q, packed_table as PT
from rebarloop_fast import load_model

dev = "cuda"
T = 512
torch.manual_seed(0); rng = np.random.default_rng(0)
_d = json.load(open("teacher_diverse.json"))
train_p, test_p = list(_d["train"]), list(_d["test"])
rng.shuffle(train_p); rng.shuffle(test_p)
test_p = test_p[:200]          # pattern-held-out: every sentence frame here is unseen
print("train %d | held-out %d" % (len(train_p), len(test_p)), flush=True)

def enc(p):
    b = p.encode("ascii", "ignore")[:T - 1]
    return [int(c) for c in b] if len(b) >= 40 else None

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None
model.train()
for p in model.parameters():
    p.requires_grad_(True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)

def evalm():
    model.eval(); losses = []; n = 0
    with torch.no_grad():
        for p in test_p:
            e = enc(p)
            if not e:
                continue
            ids = torch.tensor([e], dtype=torch.long, device=dev)
            lg = model(ids, ids_cpu=ids.cpu())
            lg = lg[0] if isinstance(lg, tuple) else lg
            losses.append(float(torch.nn.functional.cross_entropy(
                lg[0, :-1].reshape(-1, lg.shape[-1]), ids[0, 1:])))
            n += 1
    model.train()
    return float(np.mean(losses)), float(np.exp(np.mean(losses))), n

l0, p0, n0 = evalm()
print("BASELINE held-out: loss %.3f | ppl %.2f | %d paragraphs" % (l0, p0, n0), flush=True)

B, STEPS = 8, 600
trained = 0
for step in range(STEPS):
    batch = []
    while len(batch) < B:
        e = enc(train_p[rng.integers(0, len(train_p))])
        if e:
            batch.append(e)
    mx = max(len(x) for x in batch)
    ids = torch.full((B, mx), 32, dtype=torch.long, device=dev)
    for i, x in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x, dtype=torch.long, device=dev)
    lg = model(ids, ids_cpu=ids.cpu())
    lg = lg[0] if isinstance(lg, tuple) else lg
    loss = torch.nn.functional.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]),
                                             ids[:, 1:].reshape(-1))
    loss.backward(); opt.step(); opt.zero_grad()
    trained += B
    if step % 200 == 0:
        print("  step %d loss %.3f (%d paragraphs)" % (step, float(loss.detach()), trained), flush=True)

l1, p1, n1 = evalm()
print("AFTER   held-out: loss %.3f | ppl %.2f" % (l1, p1), flush=True)
print("target 8.30 -> %s" % ("BEAT" if p1 < 8.30 else "NOT BEATEN"), flush=True)

# gate: the 1 MiB copy must be unchanged
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
doc, planted = Q.document(1 << 20, 8, 1, digits=6)
keys, vals = PT.build(doc)
T2, W, NB = 1024, 16, 6
rows = [bytes(b" " * (T2 - len(p["prefix"])) + p["prefix"]) for p in planted[:8]]
ctx = [bytearray(r) for r in rows]
ids = torch.tensor([[b if b < 260 else 32 for b in r] for r in rows], dtype=torch.long, device=dev)
st, outs = {}, [[] for _ in rows]
with torch.no_grad():
    model(ids, ids_cpu=ids.cpu(), state=st, state_out=st)
    step_in = torch.zeros(8, 1, dtype=torch.long, device=dev)
    for _ in range(NB):
        fb = torch.tensor([PT.lookup(keys, vals, bytes(c[-W:])) for c in ctx],
                          dtype=torch.long, device=dev)
        out = model(step_in, state=st, state_out=st, force_byte=fb)
        lg = out[0] if isinstance(out, tuple) else out
        nxt = lg[:, -1, :].argmax(-1); nl = nxt.cpu().tolist()
        for i in range(8):
            outs[i].append(nl[i]); ctx[i].append(nl[i])
        step_in = nxt[:, None].clone(); st = {}
        with torch.no_grad():
            model(step_in, state=st, state_out=st)
acc = sum(bytes(o) == p["code"] for o, p in zip(outs, planted[:8])) / 8
print("GATE 1 MiB copy: %.3f" % acc, flush=True)
print("VERDICT: %s" % ("PROMOTE" if (p1 < 8.30 and acc == 1.0) else "REJECT"), flush=True)
# did it learn the REGISTER or only the template? generate from unseen openings
print("--- generation on prompts it never trained on ---", flush=True)
for prompt in ("Zebulun was a ", "The prophet Elijah ", "Moses was a "):
    cur = torch.tensor([[int(c) for c in prompt.encode()]], dtype=torch.long, device=dev)
    out = []
    with torch.no_grad():
        for _ in range(80):
            lg = model(cur, ids_cpu=cur.cpu())
            lg = lg[0] if isinstance(lg, tuple) else lg
            nx = int(lg[0, -1].argmax())
            out.append(nx)
            cur = torch.cat([cur[:, 1:], torch.tensor([[nx]], device=dev)], 1)
    print("  %-24r -> %r" % (prompt, bytes(out).decode("latin-1")[:110]), flush=True)

torch.save({"model": model.state_dict()}, "trunk_distilled2.pt")
print("saved trunk_distilled.pt", flush=True)
json.dump({"base_ppl": p0, "after_ppl": p1, "copy": acc, "steps": STEPS},
          open("phase7_run2.json", "w"), indent=1)
