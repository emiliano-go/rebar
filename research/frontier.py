"""CE against footprint: per-layer window (KV per stream) versus engram table size.

KV per stream for this model = W * 8 layers * 128 (K+V) * 2 bytes = W * 4096 B.
The engram is counted at fp16 too, so the comparison is "bytes held in fast memory".
"""
import json, subprocess, sys
PY = sys.executable
STEPS = "800"

def run(args):
    out = subprocess.run([PY, "-u", "engram_train.py"] + args,
                         capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if l.startswith("{")]
    return json.loads(lines[-1]) if lines else {}

rows = []
for W in (64, 128, 256):
    b = run(["--window", str(W), "--count_init", "0", "--steps", "0"])
    rows.append({"W": W, "bits": 0, "ce": b.get("ce"), "digit_ce": b.get("digit_ce"),
                 "kv_kb": W * 4, "engram_kb": 0.0,
                 "total_kb": W * 4})
    for B in (14, 18):
        a = run(["--window", str(W), "--count_init", "1", "--bits", str(B),
                 "--steps", STEPS])
        if not a:
            continue
        ekb = round(a["params"] * 2 / 1024, 1)
        rows.append({"W": W, "bits": B, "ce": a.get("ce"), "digit_ce": a.get("digit_ce"),
                     "kv_kb": W * 4, "engram_kb": ekb,
                     "total_kb": round(W * 4 + ekb, 1)})
        print(json.dumps(rows[-1]), flush=True)

best = min((r for r in rows if r.get("ce")), key=lambda r: r["ce"])
cheap = min((r for r in rows if r.get("ce") and r["total_kb"] <= 1024), key=lambda r: r["ce"])
print(json.dumps({"stage": "summary", "best_ce": best, "best_under_1mb": cheap}))
