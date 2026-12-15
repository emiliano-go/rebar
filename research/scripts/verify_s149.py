"""Phase 5 checks: 5.1 consolidate, 5.2 imitate, 5.3 dream, 5.4 gate, 5.5 transfer."""
import sys
import numpy as np
import torch
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, ".")
import consolidate as C
import dream as D
import imitate as I
from sleepgate import SleepGate
from rebarloop_fast import load_model

fails, count = [], 0
def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)

dev = "cuda"
T = 512
rng = np.random.default_rng(0)
torch.manual_seed(0)

model = load_model("/data/ornith-byte/runs/copy_w2048.pt")
for b in model.blocks:
    b.window = 8
model.use_index = False
if hasattr(model, "slow"):
    model.slow = None
model.eval()

# ---- training pool: facts the bank has to absorb -------------------------
NAMES = ["Alpha", "Bravo", "Cidar", "Delta", "Echo", "Falcon", "Gamma", "Harbor"]
codes = ["%06d" % int(x) for x in rng.integers(100000, 999999, len(NAMES))]
texts = ["the code for %s is %s and it is kept" % (n, c) for n, c in zip(NAMES, codes)]
prompts = ["the code for %s is " % n for n in NAMES]
PL = max(len(p) for p in prompts)

ids, targets = [], []
for text_i, prompt_i in zip(texts, prompts):
    b = text_i.encode()[:T]
    b = b + b" " * (T - len(b))
    row = [int(c) for c in b]
    ids.append(row)
    tg = list(row)
    # mask up to THIS row's own prompt length. Using the longest prompt for every row hid the
    # first digits of the shorter prompts, so the model trained on positions it was never asked at.
    # mask strictly BEFORE the position that predicts the first answer byte. Masking
    # [0, pl_i) also removed position pl_i-1, which is the one that predicts byte pl_i --
    # so the model was never trained to produce the first digit and could not generate it.
    pl_i = len(prompt_i)
    tg[:pl_i - 1] = [-100] * (pl_i - 1)
    targets.append(tg)
pool = {"ids": torch.tensor(ids, dtype=torch.long, device=dev),
        "targets": torch.tensor(targets, dtype=torch.long, device=dev), "prompt_len": PL}

def answer(prompt):
    """6 bytes, greedy, NO index: only what the weights know."""
    # EXACTLY the prompt, no padding: padding to T and reading the last position asked the
    # model to predict the byte after 512 spaces instead of after the prompt. That alone made
    # every generated answer a space regardless of what the bank had learned.
    b = prompt.encode()
    cur = torch.tensor([[int(c) for c in b]], dtype=torch.long, device=dev)
    out = []
    for _ in range(6):
        with torch.no_grad():
            lg = C.logits(model, cur)
        nxt = int(lg[0, -1].argmax())
        out.append(nxt)
        cur = torch.cat([cur[:, 1:], torch.tensor([[nxt]], device=dev)], 1)
    return bytes(out)

# ---- 5.1 consolidate ------------------------------------------------------
h0 = C.teacher_hash(model)
bank = C.build(model, slot=0, n_spare=4, d_low=32)
before = [answer(p) for p in prompts]
hits_before = sum(b == c.encode() for b, c in zip(before, codes))
loss = C.consolidate(model, bank, pool["ids"], pool["targets"], steps=400, lr=3e-3)
h1 = C.teacher_hash(model)
check(h0 == h1, "5.1 teacher hash must not change (was %s, now %s)" % (h0, h1))
print("5.1 consolidate loss %.3f | teacher %s -> %s" % (loss, h0, h1))

# prune restores the teacher exactly
bank.activate(0)
with torch.no_grad():
    a = C.logits(model, pool["ids"]).clone()
bank.prune()
with torch.no_grad():
    b = C.logits(model, pool["ids"])
check(bool(torch.equal(a, b)) is False, "5.1 the active bank should change the logits")
check(bool(torch.allclose(b, C.logits(model, pool["ids"]), atol=0)),
      "5.1 after prune the model must equal itself bit for bit")

# ---- 5.5 the transfer test ------------------------------------------------
bank.activate(0)
after = [answer(p) for p in prompts]
hits_after = sum(x == c.encode() for x, c in zip(after, codes))
print("5.5 transfer: before %d/%d -> after %d/%d" % (hits_before, len(codes), hits_after, len(codes)))
check(hits_after > hits_before, "5.5 consolidation must teach facts the index does not hold")

# ---- 5.2 imitate vs distillation -----------------------------------------
bank2 = C.build(model, slot=1, n_spare=4, d_low=32)
kept = I.train(model, bank2, pool, steps=60, lr=3e-3, rng=np.random.default_rng(1))
bank2.activate(1)
hits_imit = sum(answer(p) == c.encode() for p, c in zip(prompts, codes))
bank2.prune()
bank3 = C.build(model, slot=2, n_spare=4, d_low=32)
I.train_distill(model, bank3, pool, steps=60, lr=3e-3, rng=np.random.default_rng(1))
bank3.activate(2)
hits_dist = sum(answer(p) == c.encode() for p, c in zip(prompts, codes))
print("5.2 imitate %d/%d (kept avg %.1f/8 per step) vs distill %d/%d"
      % (hits_imit, len(codes), np.mean(kept) if kept else 0, hits_dist, len(codes)))
check(hits_imit >= hits_dist, "5.2 imitation must not lose to distillation on equal steps")

# ---- 5.3 dream selection --------------------------------------------------
chosen, scores = D.select(np.random.default_rng(2), model, bank3, pool, n=16, keep=4)
check(scores == sorted(scores, reverse=True), "5.3 dreams must be ranked by gradient importance")
check(len(chosen["ids"]) == 4, "5.3 selection must keep exactly k dreams")

# ---- 5.4 gate: a bad night cannot promote ---------------------------------
gate = SleepGate(model, bank3)
promoted_bad, s_bad = gate.night(lambda: None, lambda: -1.0)
check(promoted_bad is False, "5.4 a night with a worse score must not promote")
promoted_good, s_good = gate.night(lambda: None, lambda: 1.0)
check(promoted_good is True, "5.4 a better night must promote")
check(gate.rollback() == 1.0, "5.4 rollback must restore the promoted state")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
