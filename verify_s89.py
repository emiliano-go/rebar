"""Verify §89 against the three run logs it compares.

The claim is that the 2,048-position arm's failure was the training distance
and then the wall clock, not the sequence length: with --dmax 704 the same
configuration leaves ln 26 by 11x, closes nothing at 704 only because it ran
38% of the examples the task needs, and costs 3.54x the GPU time per example
of the 768-position arm. Every one of those is arithmetic on JSONL records.

No model, no GPU: three logs and arithmetic.
"""
import json
import math

R = "/data/ornith-byte/runs"
ROOT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable"
check_n = 0


def check(cond, msg):
    global check_n
    check_n += 1
    assert cond, msg


def load(name):
    return [json.loads(l) for l in open(f"{R}/{name}.jsonl")]


def final(recs, name):
    f = recs[-1]
    check(f["stage"] == "final", f"{name} last record is {f['stage']}")
    return f


r7 = load("ctx2048_r704")
far = load("ctx_far")
r1400 = load("ctx2048_r1400")
s128 = load("ctx_seq128")

f7 = final(r7, "ctx2048_r704")
ffar = final(far, "ctx_far")
f1400 = final(r1400, "ctx2048_r1400")
f128 = final(s128, "ctx_seq128")

# 1. the arm is the comparison it claims to be: ctx_seq128's config, dmax 704
i7 = next(r for r in r7 if r["stage"] == "init")
i128 = next(r for r in s128 if r["stage"] == "init")
check(i7["seq"] == 2048 and i128["seq"] == 2048, "seq differs, so this is not the same cell")
check(i7["batch"] == 4 and i128["batch"] == 4, "batch differs")
check(i7["win_kv"] == 128 and i128["win_kv"] == 128, "win_kv differs")
# ctx_seq128's init predates the levels field, so it is compared on what both
# records carry; the arm itself ran with levels off (its own report row says so).
check(i7["levels"] == 0, f"levels {i7['levels']}")
check("levels" not in i128, "ctx_seq128 now logs levels; compare it directly instead")
for key in ("params", "window", "anchor", "lr", "steps", "emb_std"):
    check(i7[key] == i128[key], f"{key} differs: {i7[key]} vs {i128[key]}")
check(i7["dmax"] == 704, f"dmax {i7['dmax']} is not 704")
check(i128["dmax"] == 1900, f"the comparison arm's dmax is {i128['dmax']}")
check(i7["steps"] == 9000 and i7["params"] == 8541952, "budget or size differs")

# 2. ln 26 and where each arm sits on it
ln26 = math.log(26)
check(abs(ln26 - 3.2581) < 0.0001, f"ln 26 = {ln26}")
tr7 = [r for r in r7 if r["stage"] == "train"]
loss = {r["step"]: r["loss"] for r in tr7}
for step, val in ((100, 3.2576), (1100, 2.7568), (2600, 2.2529), (3100, 1.5799),
                  (5100, 1.0389), (5600, 0.4402), (7600, 0.2955)):
    check(loss.get(step) == val, f"step {step} loss {loss.get(step)} != {val}")
check(abs(loss[100] - ln26) < 0.001, "the arm does not start at chance")
check(ln26 / loss[7600] > 10.9 and ln26 / loss[7600] < 11.1,
      f"final is {ln26 / loss[7600]:.2f}x under chance, text says 11.0x")

# the two earlier 2,048 arms stayed on ln 26
last6 = [r["loss"] for r in r1400 if r["stage"] == "train" and r["step"] in
         (4700, 4900, 5500, 6100, 6400, 6900)]
check(len(last6) == 6, f"expected 6 readings, got {len(last6)}")
avg = sum(last6) / 6
check(abs(avg - 3.1694) < 0.0001, f"r1400 last-six average {avg}")
check(ln26 - avg < 0.09, "r1400 sits more than 0.09 under chance")
tr128 = {r["step"]: r["loss"] for r in s128 if r["stage"] == "train"}
check(abs(tr128[8100] - 3.1663) < 0.0001, f"ctx_seq128 step-8100 loss {tr128[8100]}")
check(max(tr128) == 8200, f"ctx_seq128 last logged step {max(tr128)}")
check(abs(tr128[8200] - 3.2083) < 0.0001, f"ctx_seq128 step-8200 loss {tr128[8200]}")
check(math.log(26) / loss[7600] > 10, "wrong direction")

# 3. the eval, on the per-byte instrument
a7 = f7["acc"]
for d, v in ((32, 0.9688), (96, 0.9531), (192, 0.9453), (384, 0.9453)):
    check(a7[f"byte_{d}"] == v, f"byte_{d} {a7[f'byte_{d}']} != {v}")
for d, v in ((32, 0.75), (96, 0.6875), (192, 0.625), (384, 0.5625)):
    check(a7[str(d)] == v, f"exact {d} {a7[str(d)]} != {v}")
check(abs(a7["byte_384"] * 26 - 24.6) < 0.05,
      f"byte_384 is {a7['byte_384'] * 26:.2f}x chance, text says 24.6x")
mean1400 = sum(v for k, v in f1400["acc"].items() if k.startswith("byte_")) / 8
check(abs(mean1400 - 0.0439) < 0.0001, f"ctx2048_r1400 mean per-byte {mean1400}")
check(abs(mean1400 / (1 / 26) - 1.14) < 0.02,
      f"ctx2048_r1400 is {mean1400 / (1 / 26):.2f}x chance, text says 1.14x")

# 4. the 704 bucket is a ladder, and >=1024 is the control
evals7 = [r for r in r7 if r["stage"] == "eval"]
check([e["step"] for e in evals7] == [0, 1500, 3000, 4500, 6000, 7500],
      f"eval steps {[e['step'] for e in evals7]}")
ladder = [e["acc"]["byte_704"] for e in evals7]
check(ladder == [0.0, 0.1562, 0.2188, 0.3594, 0.3906, 0.5156],
      f"byte_704 ladder {ladder}")
check(all(b >= a for a, b in zip(ladder[1:], ladder[2:])), "byte_704 ladder is not rising")
check(a7["byte_704"] == 0.5391, f"final byte_704 {a7['byte_704']}")
check(abs(a7["byte_704"] * 26 - 14.02) < 0.05,
      f"byte_704 is {a7['byte_704'] * 26:.2f}x chance, text says 14.0x")
check(a7["704"] == 0.0, "exact at 704 is not zero")
far_buckets = [e["acc"]["byte_704"] for e in evals7]
for d in (1024, 1536, 1900):
    # step 0 is excluded: at initialisation every bucket is 0.0, which says
    # nothing about chance, so the band is measured from step 1,500 on.
    vals = [e["acc"][f"byte_{d}"] for e in evals7[1:]]
    check(len(vals) == 5, f"byte_{d} has {len(vals)} evals after step 0")
    check(min(vals) >= 0.0156 and max(vals) <= 0.0938,
          f"byte_{d} range {min(vals)}..{max(vals)} escapes 0.0156..0.0938")
    check(max(vals) < 0.5391, f"byte_{d} reaches the 704 bucket, so the boundary claim fails")
    fin_v = a7[f"byte_{d}"]
    check(0.0156 <= fin_v <= 0.0938, f"final byte_{d} {fin_v} is outside the band")

# 5. the truncation arithmetic
steps_done = max(r["step"] for r in tr7)
check(steps_done == 7600, f"last logged step {steps_done}")
check(steps_done * 4 == 30400, "examples delivered")
far_evals = {e["step"]: e["acc"] for e in far if e["stage"] == "eval"}
check(far_evals[4000]["704"] == 0.5625, f"ctx_far at step 4000 reads {far_evals[4000]['704']}")
check(far_evals[5000]["704"] == 1.0, f"ctx_far at step 5000 reads {far_evals[5000]['704']}")
needed = 5000 * 16
check(needed == 80000, "examples needed")
check(abs(30400 / needed - 0.38) < 0.005, f"ratio {30400 / needed}")
check(abs(f7["elapsed_s"] - 1502.4) < 0.05, f"elapsed {f7['elapsed_s']}")
sps = f7["elapsed_s"] / steps_done
check(abs(sps - 0.1977) < 0.0002, f"seconds per step {sps}")
proj = sps * 20000 / 60
check(abs(proj - 65.9) < 0.05, f"projected minutes {proj}")

# 6. cost per example, and the padding fraction
ms_far = ffar["elapsed_s"] / 6000 / 16 * 1000
ms_7 = f7["elapsed_s"] / steps_done / 4 * 1000
check(abs(ms_far - 13.95) < 0.02, f"ctx_far ms/example {ms_far}")
check(abs(ms_7 - 49.42) < 0.02, f"ctx2048_r704 ms/example {ms_7}")
check(abs(ms_7 / ms_far - 3.54) < 0.01, f"ratio {ms_7 / ms_far}")
check(abs((2048 - 720) / 2048 - 0.6484) < 0.001, "padding fraction")
# matched on examples: ctx_far at 1000 steps, this arm at 4100 steps
far_tr = {r["step"]: r["loss"] for r in far if r["stage"] == "train"}
check(far_tr[1000] == 1.2262, f"ctx_far step-1000 loss {far_tr[1000]}")
check(far_evals[1000]["byte_32"] == 0.5781, f"ctx_far byte_32 {far_evals[1000]['byte_32']}")
check(loss[4100] == 1.3553, f"r704 step-4100 loss {loss[4100]}")
check(1000 * 16 == 16000 and 4100 * 4 == 16400, "example match points")
e4500 = far_buckets  # noqa: F841  (kept for readability of the bracket below)
b3000 = [e["acc"]["byte_32"] for e in evals7 if e["step"] == 3000][0]
b4500 = [e["acc"]["byte_32"] for e in evals7 if e["step"] == 4500][0]
check(b3000 == 0.5 and b4500 == 0.7656, f"bracket {b3000}..{b4500}")
check(b3000 < far_evals[1000]["byte_32"] < b4500, "the bracket does not contain 0.578")

# 7. the quotes
report = open(f"{ROOT}/report.md").read()
check("### 89." in report, "no section 89")
start = report.index("### 89.")
end = report.index("### 90.")
check(start < end, "section 89 is not before the gap list")
sec = report[start:end]
for q in ("3.2581", "3.2576", "0.2955", "11.0×", "3.1694", "3.1663", "0.9688", "0.9453",
          "24.6×", "0.5391", "14.0×", "0.5156", "0.0156", "0.0938", "1,023", "80,000",
          "30,400", "38.0%", "1,502.4", "0.1977", "65.9", "13.95", "49.42", "3.54×",
          "1.2262", "0.5781", "1.3553", "0.6484" if False else "65%", "0.5625", "ln 26 = 3.2581"):
    check(q in sec, f"section does not quote {q}")
check("### 88." in report and report.index("### 88.") < start, "section 88 moved")

print(f"OK {check_n} checks")
