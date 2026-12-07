"""Verify §88 against the three run logs it compares.

The claim in §88 is a clean pair, so the verification is that the three arms
really are the same run: identical parameter count, identical bytes seen,
identical step count, one seed, and a wall clock inside the same few percent.
Without that the 20.7% gap could be a budget difference wearing a corpus label.

No model, no GPU: three JSONL files and arithmetic.
"""
import json

R = "/data/ornith-byte/runs"
ROOT = "/home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable"
check_n = 0


def check(cond, msg):
    global check_n
    check_n += 1
    assert cond, msg


def final(name):
    recs = [json.loads(l) for l in open(f"{R}/{name}.jsonl")]
    f = recs[-1]
    check(f["stage"] == "final", f"{name} has no final record")
    return f, recs


code, code_recs = final("code768_stair")
stair, stair_recs = final("ts768_stair")
band, band_recs = final("ts768_band")

# 1. the arms are comparable: same model, same budget, one seed
for f, name in ((code, "code"), (stair, "stair"), (band, "band")):
    check(f["params"] == 8541952, f"{name} params {f['params']}")
    check(f["bytes_seen"] == 49152000, f"{name} bytes_seen {f['bytes_seen']}")
init = {}
for name, recs in (("code", code_recs), ("stair", stair_recs), ("band", band_recs)):
    i = next(r for r in recs if r["stage"] == "init")
    init[name] = i
    check(i["steps"] == 8000, f"{name} is not 8,000 steps")
    check(i.get("seq", 768) == 768, f"{name} sequence is not 768")
    if "seed" in i:
        check(i["seed"] == 0, f"{name} seed is {i['seed']}")
check(code["train"].endswith("code-train"), "the code arm did not train on code-train")
check(stair["train"].endswith("ts-train"), "the prose arm did not train on ts-train")
check(init["code"].get("anchor", "block64") == "block64", "code arm is not on the staircase")
for f, name in ((code, "code"), (stair, "stair"), (band, "band")):
    check(abs(f["elapsed_s"] - 930.1) < 20, f"{name} wall clock {f['elapsed_s']}s is off-budget")

# 2. the numbers §88 quotes
check(round(code["val"]["ce_byte"], 4) == 0.7533, f"code ce_byte {code['val']['ce_byte']}")
check(round(code["val"]["bits_per_byte"], 4) == 1.0868, "code bits/byte")
check(code["val"]["windows"] == 64, "code final is not a 64-window eval")
check(round(code["val2"]["ce_byte"], 4) == 2.0652, f"code->prose ce_byte {code['val2']['ce_byte']}")
check(round(code["val2"]["bits_per_byte"], 4) == 2.9795, "code->prose bits/byte")
check(round(stair["val"]["ce_byte"], 4) == 0.6240, f"prose ce_byte {stair['val']['ce_byte']}")
check(round(stair["val"]["bits_per_byte"], 4) == 0.9002, "prose bits/byte")
check(round(band["val"]["ce_byte"], 4) == 0.6243, "band ce_byte")
check(round(band["val"]["bits_per_byte"], 4) == 0.9007, "band bits/byte")

# 3. the derived claims
penalty = code["val"]["bits_per_byte"] / stair["val"]["bits_per_byte"]
check(round(penalty, 3) == 1.207, f"code/prose ratio is {penalty}, section says 20.7%")
cross = code["val2"]["bits_per_byte"] / stair["val"]["bits_per_byte"]
check(round(cross, 1) == 3.3, f"cross ratio is {cross}, section says 3.3x")

# 4. the direction that does not exist
for f, name in ((stair, "ts768_stair"), (band, "ts768_band")):
    check("val2" not in f, f"{name} has a val2 cell, so the pair is two-directional")
check(abs(code["val"]["ce_byte"] - 0.7132) > 0.03,
      "the step-8000 eval and the final coincide, so the window-count limit is wrong")
step8 = [r for r in code_recs if r["stage"] == "eval" and r["step"] == 8000]
check(len(step8) == 1 and round(step8[0]["val"]["ce_byte"], 4) == 0.7132,
      "step-8000 eval missing")

# 5. the quotes
report = open(f"{ROOT}/report.md").read()
check("### 88." in report, "no section 88")
sec = report[report.index("### 88."): report.index("### 89.")]
for q in ("1.0868", "0.9002", "0.7533", "0.6240", "2.0652", "2.9795", "8,541,952",
          "49,152,000", "20.7%", "3.3×", "0.7132"):
    check(q in sec, f"section does not quote {q}")

print(f"OK {check_n} checks")
