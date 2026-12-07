"""Verify §97: one compiled byte is 3x one eager byte, and both stay the model.

The measurement this pins is 470 B/s against 162 B/s eager at 2,048 bytes of
carried context. Three things have to stay true for that to mean anything:

  * the 1-byte walk gives the logits of a full prefill, so the fast path is the
    same model;
  * when torch.compile is unavailable the output does not change, because a
    path that silently falls back to eager is exactly how dynamic=False
    measured 154 B/s and looked like a compile;
  * the carried state stays bounded, or the byte gets slower with depth.

The last check reads the bench log and the report, so the two cannot drift.
"""
import json
import os
import sys

import torch

REBAR = "/home/eclipse/Documents/GitHub/rebar"
REPO = os.path.dirname(REBAR)
sys.path.insert(0, REBAR)
os.environ.setdefault("REBAR_DEV", "cuda")

import kvcache
from kvcache import KEEP, Compiled, Stepper

fails = []
n = 0


def check(cond, msg):
    global n
    n += 1
    if not cond:
        fails.append(msg)


def load():
    from say import build
    ck = torch.load("/data/ornith-byte/runs/final_ts.pt", map_location="cpu",
                    weights_only=False)
    return build(ck, "cuda" if torch.cuda.is_available() else "cpu")


def ref_logits(m, ids):
    with torch.no_grad():
        out = m(ids, ids_cpu=ids.cpu())
    return out[0] if isinstance(out, tuple) else out


def walk(m, Cls, ids, **kw):
    """Feed ids one byte at a time and return each position's logits."""
    st = Cls(m, **kw)
    rows = []
    with torch.no_grad():
        for i in range(ids.shape[1]):
            rows.append(st.byte(ids[:, i:i + 1])[0, -1].float())
    return torch.stack(rows), st


m = load()
dev = next(m.parameters()).device

# 1. one byte at a time reproduces the full prefill, across the tile boundary
g = torch.Generator().manual_seed(3)
ids = torch.randint(0, 256, (1, 1100), generator=g).to(dev)
ref = ref_logits(m, ids)[0].float()
got, st_e = walk(m, Stepper, ids)
worst = float((got - ref).abs().max())
check(worst < 2e-3, f"eager 1-byte walk differs from prefill by {worst}, expected < 2e-3")
check(int(got.argmax(-1).eq(ref.argmax(-1)).all()),
      "eager 1-byte walk does not pick the same byte as a full prefill everywhere")
check(st_e.t == 1100, f"stepper advanced to {st_e.t}, expected 1100")

# 2. a failed compile must not change the answer
real_compile = torch.compile


def boom(*a, **kw):
    raise RuntimeError("compile unavailable")


torch.compile = boom
try:
    fb = Compiled(m)
    check(fb.fn is kvcache._step,
          "Compiled did not fall back to the eager step when torch.compile raised")
finally:
    torch.compile = real_compile
got_fb, _ = walk(m, Compiled, ids[:, :300])
worst_fb = float((got_fb - ref[:300]).abs().max())
check(worst_fb < 2e-3,
      f"fallback path differs from prefill by {worst_fb}: the fallback is a different model")

# 3. the dynamic flag reaches torch.compile instead of being dropped
seen = {}


def spy(*a, **kw):
    seen.update(kw)
    return kvcache._step


torch.compile = spy
try:
    Compiled(m, mode="reduce-overhead", dynamic=False)
finally:
    torch.compile = real_compile
check(seen.get("dynamic") is False, f"dynamic did not reach torch.compile: {seen}")
check(seen.get("mode") == "reduce-overhead", f"mode did not reach torch.compile: {seen}")

# 4. a call that crosses the band edge is refused, not silently wrong
st = Stepper(m)
st.t = st.band_end() - 1
try:
    st.byte(ids[:, :2])
    crossed = False
except ValueError:
    crossed = True
check(crossed, "byte() accepted a call past the band edge, so later rows see too far back")

# 5. carried state stays bounded, or the byte slows with depth
_, st_long = walk(m, Stepper, ids[:, :KEEP + 60])
width = st_long.k[0].shape[2]
check(width <= KEEP, f"carried width {width} exceeds KEEP {KEEP} after {KEEP + 60} bytes")

# 6. the report says what the log says
log = "/data/ornith-byte/runs/bench_byte.out"
with open(log) as fh:
    events = [json.loads(x) for x in fh if x.startswith("{")]
dec = {(e["engine"], e.get("mode"), e["ctx"]): e for e in events if e.get("event") == "decode"}
eager = dec.get(("eager", None, 2048))
comp = dec.get(("compiled", "default", 2048))
check(eager is not None and comp is not None,
      f"bench log lost its 2048 decode rows: {sorted(dec)}")
if eager and comp:
    check(comp["Bps"] > 400,
          f"compiled decode is {comp['Bps']} B/s, expected above 2x the 200 floor")
    check(comp["Bps"] > 2.5 * eager["Bps"],
          f"compiled {comp['Bps']} is not 2.5x eager {eager['Bps']}: the compile is not in play")
    check(comp["ms_per_byte"] < 5.0,
          f"compiled {comp['ms_per_byte']} ms/byte misses the 200 tok/s floor of 5.0")
    check(comp["ms_per_byte"] > 0.4,
          "compiled byte is under 0.4 ms, which would already meet the 2,000 tok/s goal; "
          "the goal line in the report needs rechecking")

    ver = [e for e in events if e.get("event") == "verify"]
    check(len(ver) >= 3, f"only {len(ver)} verify rows in the log")
    for v in ver:
        check(v["argmax_agree"] == 1.0,
              f"{v['engine']} agrees with a full prefill on only {v['argmax_agree']} of bytes")
        check(v["max_absdiff"] < 2e-3,
              f"{v['engine']} logits differ from a full prefill by {v['max_absdiff']}")

    text = open(os.path.join(REPO, "report.md")).read()
    check("### 97." in text, "report has no section 97 for this measurement")
    sec = text[text.index("### 97."):]
    for key in ("470", "162"):
        check(key in sec, f"section 97 does not report {key} B/s from the log")
    check("B/s" in sec, "section 97 states no rate")
    check("teacher-forced" in sec,
          "section 97 does not mark the batched rates as teacher-forced, so 37,012 B/s "
          "reads as generation speed")

    batch = [json.loads(x) for x in open("/data/ornith-byte/runs/bench_cached_97.out")
             if x.startswith("{")]
    k64 = [e for e in batch if e.get("event") == "decode" and e.get("chunk") == 64]
    best = min((e["ms_per_byte"] for e in k64), default=None)
    check(best is not None, "the batched cross-check log has no k=64 decode row")
    if best is not None:
        check(best < 0.1, f"compiled k=64 is {best} ms/byte, expected under 0.1")
        check("37,012" in sec, f"section 97 does not quote the {best} ms/byte cross-check")
        check(best < comp["ms_per_byte"],
              "the batched rate is not faster than the serial byte, so section 97's "
              "dispatch explanation is wrong")

if fails:
    print(f"verify_s97: {len(fails)} FAILED of {n}")
    for f in fails:
        print("  FAIL", f)
    raise SystemExit(1)
print(f"verify_s97: all {n} checks pass")
