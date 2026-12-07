"""Verify §114: batched serving, the multi-byte head, and the state relax.

Three claims, three kinds of check, because they fail in different ways.

    head     the arithmetic is re-derived here instead of trusted: offset 1 must
             be the trunk head bit for bit, an untrained head must be the trunk
             head K-1 more times, and the auxiliary loss must be zero where the
             supervision mask is zero.  A head that trained on padding would still
             produce a plausible loss curve, which is why the mask is checked
             rather than the curve.
    serving  the two gates are re-run live: carried state must produce the same
             bytes as re-forwarding the whole prefix, and an equal-length batch
             must produce the same bytes as its streams served one at a time.  If
             either fails, every throughput number in the section is measuring a
             different model.
    numbers  the recorded throughput rows are checked as relations, not
             absolutes: aggregate throughput must rise with the batch while
             per-stream throughput must not, and several bytes per call must
             multiply per-stream output by about K.  A shared GPU makes absolute
             rates meaningless.
"""

import json
import os
import sys

import torch
import torch.nn.functional as F

REBAR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REBAR)
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
import mbhead                  # noqa: E402
import xtalk as X              # noqa: E402
import xtalk_serve as S        # noqa: E402
from v6 import Rebar6, PersistentIndex  # noqa: E402
from runwide import ARM_OVERRIDES       # noqa: E402
from runv4 import ARMS                  # noqa: E402

REPORT = os.path.join(REBAR, "..", "report.md")
RUNS = "/data/ornith-byte/runs"
CLOSED = os.path.join(RUNS, "qa_nset5.pt")
MB4 = os.path.join(RUNS, "qa_mb4.pt")

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


def rec(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def small_model(k=0, arm="lean", d=64, layers=2):
    """A toy trunk: the head is arithmetic, so it does not need the real width."""
    kw = ARM_OVERRIDES[arm] if arm else {}
    m = Rebar6(d=d, layers=layers, heads=2, window=32, tile=1024,
              **kw).to(S.DEV).eval()
    if k:
        mbhead.build(m, k)
    return m


# ------------------------------------------------- 1. the head is the trunk head
check(mbhead.build(small_model(), 1) == 0,
      "k=1 must add nothing and attach nothing")
m2 = small_model(k=2)
check(hasattr(m2, "mb"), "k>=2 must attach the head")
n_added = sum(p.numel() for p in m2.mb.parameters())
d = m2.d
check(n_added == (2 - 1) * d, "a k=2 head is (k-1)*d parameters, got %d" % n_added)

m4 = small_model(k=4)
check(sum(p.numel() for p in m4.mb.parameters()) == 3 * d,
      "a k=4 head is 768 parameters at d=256 and (k-1)*d generally")
check(int(m4.mb.depth.abs().sum()) == 0,
      "the depth vectors must start at zero, so an untrained arm is the K=1 arm")

h = torch.randn(5, d, device=S.DEV)
w = m4.emb.weight
stack = m4.mb.logits(h, w)
check(tuple(stack.shape) == (4, 5, X.VOCAB), "logits must be (k, B, vocab)")
trunk = F.linear(h, w)
check(torch.equal(stack[0], trunk),
      "offset 1 must be the trunk head bit for bit, or serving K=1 changes the model")
for j in (1, 2, 3):
    check(torch.equal(stack[j], trunk),
          "with zero depths, offset %d must equal the trunk head" % (j + 1))

# the head must actually be trainable
m4.train()
ids = torch.randint(0, X.VOCAB, (2, 9), device=S.DEV)
mask = torch.zeros((2, 9), dtype=torch.bool, device=S.DEV)
mask[:, 3:6] = True
with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    _lg = m4(ids, ids_cpu=ids.cpu(), persistent_index=None)
aux, per = m4.mb.loss(mbhead.hidden(m4), m4.emb.weight, ids, mask)
check(len(per) == 3, "three auxiliary offsets for k=4")
check(all(v is not None for v in per),
      "every offset must have supervised positions in this fixture")
aux.backward()
check(m4.mb.depth.grad is not None and float(m4.mb.depth.grad.abs().sum()) > 0,
      "the depth vectors must receive gradient from the auxiliary loss")

# mask discipline: nothing supervised means no loss at all
mask0 = torch.zeros((2, 9), dtype=torch.bool, device=S.DEV)
with torch.no_grad():
    aux0, per0 = m4.mb.loss(mbhead.hidden(m4), m4.emb.weight, ids, mask0)
check(float(aux0) == 0.0, "an unsupervised batch must add exactly zero loss")
check(all(v is None for v in per0), "and report no per-offset value")

# the auxiliary loss must match a hand-computed CE on the masked span
o = 2
n = ids.shape[1] - o
lg = F.linear(mbhead.hidden(m4)[:, :n] + m4.mb.depth[0], m4.emb.weight).float()
ce = F.cross_entropy(lg.reshape(-1, X.VOCAB), ids[:, o:o + n].reshape(-1),
                     reduction="none")
manual = float(ce[mask[:, o - 1:o - 1 + n].reshape(-1)].mean().detach())
check(abs(manual - per[0]) < 1e-3,
      "offset 2 loss must equal the masked CE by hand (%r vs %r)" % (manual, per[0]))

try:
    mbhead.build(m4, 4)
    check(False, "attaching a second head must raise")
except RuntimeError:
    check(True, "")

# ---------------------------------------- 2. the state may start anywhere, unless
# a tile-keyed organ is live (that is the whole point of the §114 relax)
toy = small_model()
ids = torch.randint(32, 122, (1, 8), device=S.DEV)
st = {"t": 3}
try:
    lg, _ = toy(ids, ids_cpu=ids.cpu(), persistent_index=None,
                state=st, state_out={})
    ok = lg.shape[:2] == (1, 8)
except ValueError:
    ok = False
check(ok, "a plain window must be able to start at an unaligned position")

tiled = Rebar6(d=64, layers=2, heads=2, window=32, tile=64,
              **ARMS["full"]).to(S.DEV).eval()
pidx = PersistentIndex(table_bits=8, d=64, device=S.DEV)
try:
    tiled(ids, ids_cpu=ids.cpu(), persistent_index=pidx, state={"t": 3},
          state_out={})
    check(False, "a tile-keyed organ must still refuse an unaligned window")
except ValueError:
    check(True, "")

# ------------------------------------------------------ 3. the serving gates, live
model, ck = S.load_arm(CLOSED)
# the label style belongs to the checkpoint: a name_set arm carries one control
# byte repeated, so splicing the spelling would score a pattern it never saw
name = X.skill_label("upper")
rows = [S.prompts("upper", 0, bytes([97 + i]) * 5, name) for i in range(4)]
state_bytes, _m = S.generate(model, rows[:1], n_gen=12, k=1)
ref = S.plain(model, rows[0], n_gen=12)
check(state_bytes[0] == ref,
      "carried state must produce the same bytes as re-forwarding the prefix")
solo = [S.generate(model, [r], n_gen=10, k=1)[0][0] for r in rows]
together, meta = S.generate(model, rows, n_gen=10, k=1)
check(solo == together,
      "an equal-length batch must reproduce its streams one at a time, byte for byte")
check(meta["calls"] <= 10 and meta["calls"] >= 1,
      "the loop must terminate on the terminator instead of running the buffer out")

# ------------------------------------------------------- 4. the recorded numbers
serve = rec(os.path.join(RUNS, "serve_nset5.out"))
timing = {r["batch"]: r for r in serve if r.get("stage") == "timing"}
check(len(timing) >= 4, "the batch sweep must be recorded at four sizes or more")
if 1 in timing and 64 in timing:
    one, wide = timing[1], timing[64]
    check(wide["bytes_per_s_aggregate"] > 20 * one["bytes_per_s_aggregate"],
          "64 streams in one call must beat one stream by far more than the "
          "5x a naive batching story would give (%.0f vs %.0f)"
          % (wide["bytes_per_s_aggregate"], one["bytes_per_s_aggregate"]))
    check(wide["bytes_per_s_per_stream"] <= one["bytes_per_s_per_stream"],
          "batching must not raise per-stream rate; that was the whole point")
    agg = [timing[b]["bytes_per_s_aggregate"] for b in sorted(timing)]
    check(agg == sorted(agg), "aggregate throughput must rise with the batch")
    per = [timing[b]["bytes_per_s_per_stream"] for b in sorted(timing)]
    check(max(per) <= one["bytes_per_s_per_stream"] * 1.10,
          "per-stream rate must stay near the single-stream rate")

acc = [r for r in serve if r.get("stage") == "accuracy"]
check(len(acc) == 1, "one accuracy row for the K=1 serving path")
if acc:
    a = acc[0]
    check(a["ans_true_name"] > a["ans_own_name"],
          "the true name must still beat the model's own name: naming stays the "
          "cost when the answer is generated, not teacher forced")
    # §113's teacher-forced read of the same checkpoint was 0.7135 with the own
    # name; generating must land near it rather than far above or below
    check(abs(a["ans_own_name"] - 0.7135) < 0.08,
          "generated answer accuracy must land near the teacher-forced 0.7135, "
          "got %r" % a["ans_own_name"])

# the trade: the head costs the trunk, a lighter weight costs it less, and the
# head itself never learns the answer past the first byte
if os.path.exists(MB4):
    mb = rec(os.path.join(RUNS, "serve_mb4.out"))
    w1 = rec(os.path.join(RUNS, "serve_mb4w1.out"))
    k_acc = {r["k"]: r for r in mb if r.get("stage") == "accuracy"}
    k_time = {(r["k"], r["batch"]): r for r in mb if r.get("stage") == "timing"}
    check(1 in k_acc and 4 in k_acc, "both serving widths must be recorded")
    if 1 in k_acc and 4 in k_acc:
        check(k_acc[1]["ans_own_name"] < acc[0]["ans_own_name"] - 0.10,
              "the head must be shown to cost the trunk, not assumed free: "
              "%.4f against the no-head %.4f"
              % (k_acc[1]["ans_own_name"], acc[0]["ans_own_name"]))
        check(k_acc[4]["ans_own_name"] < k_acc[1]["ans_own_name"],
              "four bytes per call must be worse than one on the same weights")
    w1_acc = {r["k"]: r for r in w1 if r.get("stage") == "accuracy"}
    if 1 in w1_acc and 1 in k_acc:
        check(w1_acc[1]["ans_own_name"] > k_acc[1]["ans_own_name"],
              "the lighter auxiliary weight must cost the trunk less than the "
              "heavier one: %.4f against %.4f"
              % (w1_acc[1]["ans_own_name"], k_acc[1]["ans_own_name"]))
    for name, rows in (("0.5", mb), ("0.1", w1)):
        off = [r for r in rows if r.get("stage") == "offsets"
               and r.get("phr") == 4]
        if off:
            o = off[0]
            # json writes the offset keys as strings
            by = {int(k): v for k, v in o["rows"].items()}
            tail = {int(k): v for k, v in o["tail"].items()}
            check(by[1] > 0.80,
                  "the trunk must still read its own next byte at weight %s" % name)
            for j in (2, 3, 4):
                check(by[j] < 0.35,
                      "offset %d at weight %s must sit near the marginal byte "
                      "rate, got %r" % (j, name, by[j]))
            check(tail[2] < 0.35,
                  "a whole tail past the first byte must rarely be right")
    if (1, 8) in k_time and (4, 8) in k_time:
        r1, r4 = k_time[(1, 8)], k_time[(4, 8)]
        check(r4["bytes_per_s_per_stream"] > 2.5 * r1["bytes_per_s_per_stream"],
              "four bytes per call must multiply per-stream output, got %.0f vs %.0f"
              % (r4["bytes_per_s_per_stream"], r1["bytes_per_s_per_stream"]))
    gate = [r for r in mb if r.get("stage") == "check_stateful"]
    check(gate and gate[0]["same_bytes"],
          "the multi-byte checkpoint must pass the stateful gate too")

# ------------------------------------------------------------------ 5. the prose
doc = open(REPORT, encoding="utf-8").read()
start = doc.index("### 114.")
tail = doc[start:]
end = tail.index("\n- **G8") if "\n- **G8" in tail else len(tail)
body = tail[:end]
for phrase in ("multi-byte", "bucket", "0.5", "depth", "8,000",
               "teacher-forced", "table"):
    check(phrase in body, "the section must state %r" % (phrase,))
check(doc.count("### 114.") == 1, "the section must appear exactly once")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
