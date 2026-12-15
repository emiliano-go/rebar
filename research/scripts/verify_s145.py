"""Verify TableMemory: the graft that made exact retrieval possible.

    exact       with one candidate the read must return that entry (cos ~ 1)
    causal      a query must not see entries written after it
    capacity    the table must evict the eldest, keeping the newest
    distant     the correct entry must win when the fact is far away
"""
import sys

import torch

sys.path.insert(0, ".")
import fwm

fails = []
count = 0


def check(cond, msg):
    global count
    count += 1
    if not cond:
        fails.append(msg)


D, V, W = 64, 260, 16
torch.manual_seed(0)


def make(**kw):
    m = fwm.TableMemory(D, rank=64, heads=4, cap=kw.pop("cap", 2048),
                        byte_key_width=W, lookahead=2, **kw).eval()
    with torch.no_grad():
        m.out.weight.copy_(torch.eye(D))
        m.scale.fill_(1.0)
    return m


# --- exact: one candidate must come back
m = make()
with torch.no_grad():
    cue = torch.randint(1, V, (1, W))
    ids = torch.cat([cue, cue], dim=1)
    x = torch.randn(1, ids.shape[1], D)
    r, st = m(x, ids=ids)
    want = m._value(x[:, W - 1:W])[:, :, 0].reshape(1, -1)
    got = r[0, -1].reshape(1, -1)
    c = float(torch.nn.functional.cosine_similarity(got, want, dim=1))
check(c > 0.6, "with one candidate the read must return it, cos %.3f" % c)

# --- causal: changing a FUTURE byte must not change an earlier read
with torch.no_grad():
    x2 = x.clone()
    x2[0, W + 2] += 5.0
    r2, _ = m(x2, ids=ids)
# only positions BEFORE the perturbed one may be unchanged; everything after may change
check(torch.allclose(r[:, :W + 2], r2[:, :W + 2], atol=1e-5),
      "a query must not see entries written after it")

# --- capacity: the table keeps the newest `cap` entries
m2 = make(cap=8)
with torch.no_grad():
    ids = torch.randint(1, V, (1, 40))
    x = torch.randn(1, 40, D)
    _, (K, Vt) = m2(x, ids=ids)
check(K.shape[2] == 8, "capacity must bound the table, got %d entries" % K.shape[2])
with torch.no_grad():
    k_expect = m2._key(ids)[:, :, -8:]
check(torch.allclose(K, k_expect, atol=1e-5), "the table must keep the NEWEST entries")

# --- distant: the correct entry must win when 400 bytes away
m3 = make()
with torch.no_grad():
    cue = torch.randint(1, V, (1, W))
    code = torch.randint(1, V, (1, 8))
    filler = torch.randint(1, V, (1, 400))
    ids = torch.cat([cue, code, filler, cue], dim=1)
    x = torch.randn(1, ids.shape[1], D)
    r, _ = m3(x, ids=ids)
    want = m3._value(x[:, W - 1:W])[:, :, 0].reshape(1, -1)
    other = m3._value(x[:, W + 4:W + 5])[:, :, 0].reshape(1, -1)
    got = r[0, -1].reshape(1, -1)
    ca = float(torch.nn.functional.cosine_similarity(got, want, dim=1))
    co = float(torch.nn.functional.cosine_similarity(got, other, dim=1))
check(ca > co + 0.3,
      "the distant fact must beat an unrelated value: %.3f vs %.3f" % (ca, co))

# --- the build path must construct it
class _Fake:
    d = D
    blocks = [None, None]
    def parameters(self):
        return iter([torch.zeros(1)])
try:
    fwm.build(_Fake(), rank=64, heads=4, cap=64, byte_key_width=W, lookahead=2,
              kind="table")
    ok = True
except Exception as exc:                                  # noqa: BLE001
    ok = False
    print("  build failed:", type(exc).__name__, exc)
check(ok, "fwm.build(kind='table') must work")

print("%d checks, %d failed" % (count, len(fails)))
for f in fails:
    print("  FAIL", f)
sys.exit(1 if fails else 0)
