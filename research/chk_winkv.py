"""Does win_kv change anything but the carried count, and does T=2048 run?

Three questions, all on CPU:
  1. a model with no win_kv attribute is bit-identical to win_kv=128;
  2. win_kv=1024 changes the logits at a read position past the join;
  3. at T <= TILE no win_kv value can matter (the buffer is never used).
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from xctx import PAD, build  # noqa: E402

T, TILE, READ = 1600, 1024, 1500
FAIL = []


def mk(win_kv, keep=True):
    torch.manual_seed(11)
    m = build(128, win_kv=win_kv)
    if not keep:
        del m.win_kv
    return m


def logits(win_kv):
    m = mk(win_kv)
    m.eval()
    torch.manual_seed(3)
    ids = torch.randint(2, 250, (1, T))
    with torch.no_grad():
        out = m(ids, ids_cpu=ids.cpu(), persistent_index=None)
    return (out[0] if isinstance(out, tuple) else out).float()


def check(name, ok):
    print(("PASS " if ok else "FAIL ") + name)
    if not ok:
        FAIL.append(name)


# 1. default equals 128
a = logits(128)
m = mk(128, keep=False)
m.eval()
torch.manual_seed(3)
ids = torch.randint(2, 250, (1, T))
with torch.no_grad():
    out = m(ids, ids_cpu=ids.cpu(), persistent_index=None)
b = (out[0] if isinstance(out, tuple) else out).float()
check("no win_kv attribute == win_kv 128 (bit-identical)",
      torch.equal(a, b))

# 2. a wider carry changes the read past the join
c = logits(1024)
diff_past = (a[0, READ] - c[0, READ]).abs().max().item()
check(f"win_kv 1024 changes logits at {READ} (max|d|={diff_past:.3e})", diff_past > 1e-9)

# 3. before the join the two agree exactly
diff_pre = (a[0, 0:TILE] - c[0, 0:TILE]).abs().max().item()
check(f"win_kv 1024 leaves the first tile untouched (max|d|={diff_pre:.4e})",
      diff_pre == 0.0)

# 4. inside one tile nothing changes either way
m2 = mk(1024)
m2.eval()
torch.manual_seed(4)
short = torch.randint(2, 250, (1, 768))
with torch.no_grad():
    o2 = m2(short, ids_cpu=short.cpu(), persistent_index=None)
o2 = (o2[0] if isinstance(o2, tuple) else o2).float()
m3 = mk(128)
m3.eval()
torch.manual_seed(4)
short3 = torch.randint(2, 250, (1, 768))
with torch.no_grad():
    o3 = m3(short3, ids_cpu=short3.cpu(), persistent_index=None)
o3 = (o3[0] if isinstance(o3, tuple) else o3).float()
check("at T=768 the carried window is never read (identical logits)",
      torch.equal(o2, o3))

print("FAILED:", FAIL if FAIL else "none")
sys.exit(1 if FAIL else 0)
