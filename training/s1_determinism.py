"""Gate: the training recipe must reproduce itself, byte for byte.

S1 exists because every later stage is a comparison. A comparison between two
runs that differ by the machine rather than by the window measures nothing, and
a loss curve from a run that cannot be repeated is not a baseline to beat, it is
a story about the hardware it happened on.

So this runs the trainer twice with identical arguments and holds the two runs
against each other two ways: the digest each run records for itself must match
the other run's, and each record must match the digest recomputed from the
checkpoint on disk. The second check is what makes the first one worth anything,
because a record that nothing verifies is just a claim.

It runs on the CPU on purpose. The tier that ships is a CPU tier, and a
determinism gate that only holds on the accelerator it was measured on describes
that accelerator rather than the recipe.

Usage:
  python s1_determinism.py [--steps 3] [--device cpu]
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

FAILS = []


def gate(name, ok, detail=None):
    print("  %-62s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def train(a, tag, out):
    cmd = [sys.executable, os.path.join(HERE, "train_intent.py"),
           "--steps", str(a.steps), "--batch", str(a.batch),
           "--seq", str(a.seq), "--seed", str(a.seed),
           "--device", a.device, "--no-val",
           "--ckpt", a.ckpt, "--data", a.data,
           "--out", out, "--runlog", a.runlog, "--tag", tag,
           "--save-every", str(max(1, a.steps // 2))]
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
    if done.returncode != 0:
        print(done.stdout[-1500:])
        print(done.stderr[-1500:])
        raise SystemExit("the trainer failed for %s" % tag)
    with open(a.runlog, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return records[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_v6_clean.pt")
    ap.add_argument("--data", default="/data/ornith-byte/intent")
    ap.add_argument("--workdir", default="/data/ornith-byte/xctx/s1-gate")
    ap.add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl",
                    help="the shared history, so a gate run is as visible in "
                         "the record as a training run")
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args()

    print("S1 determinism: the same recipe twice, on %s, %d steps"
          % (a.device, a.steps))
    os.makedirs(a.workdir, exist_ok=True)
    import torch
    import train_intent

    runs = {}
    for tag in ("a", "b"):
        out = os.path.join(a.workdir, "w-%s.pt" % tag)
        runs[tag] = train(a, "s1-gate-%s" % tag, out)
        runs[tag]["out"] = out

    first, second = runs["a"], runs["b"]
    gate("both runs wrote a record", bool(first) and bool(second))
    gate("each record is the run just made",
         first["tag"] == "s1-gate-a" and second["tag"] == "s1-gate-b",
         (first.get("tag"), second.get("tag")))
    gate("the two runs land on the same weights",
         first["weights_sha256"] == second["weights_sha256"],
         (first["weights_sha256"][:16], second["weights_sha256"][:16]))
    gate("and on the same final loss",
         first["last_loss"] == second["last_loss"],
         (first["last_loss"], second["last_loss"]))
    gate("the runs were actually deterministic",
         first["deterministic"] and second["deterministic"])

    for tag in ("a", "b"):
        recorded = runs[tag]["weights_sha256"]
        loaded = torch.load(runs[tag]["out"], map_location="cpu",
                            weights_only=True)
        actual = train_intent.weights_sha256(loaded["model"])
        gate("the record for run %s matches its checkpoint" % tag,
             recorded == actual, (recorded[:16], actual[:16]))

    steps = first["steps"]
    gate("the gate ran more than zero steps", steps > 0, steps)
    if FAILS:
        print("S1-FAILED: %d gate(s) failed" % len(FAILS))
        return 1
    print("S1-OK: 0 gate(s) failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
