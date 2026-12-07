"""The deciding comparison for G77: do the organs earn their parameters?

§102 showed that a lineage whose gates were *constructed* open has organs that
pay, and that replacing those organs with fresh draws flips the sign. It could
not show that a cold run profits from having the organs, because the only
from-scratch pair on disk (organinit_full vs organinit_lean) is one seed each
and differs by less than either arm's wander.

Three arms, matched bytes rather than matched clock:

  open    gate written to 1.0 before step 1, organ weights trainable
  frozen  same gate, organ weights held at their construction draw
  lean    the same stack constructed with no organ parameters at all

All arms see 16,384 B/step, so `lean` finishes sooner; the comparison is on the
same number of bytes and the clock cost is reported, not controlled. Equal
clock is the other question and it is already answered: organinit_full ran at
45 KB/s against organinit_lean's 102 KB/s for the same 20 minutes and ended
0.0045 nats apart.

The seed is shared across arms, so the paired difference removes the data order
that dominates the absolute number. --minutes is set far above the wall clock
the run needs, which keeps the cosine schedule effectively flat: the schedule is
a function of elapsed time, so a slower arm would otherwise train at a different
rate than a faster one and the two would stop being comparable.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

PY = "/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python"
ROOT = Path(__file__).resolve().parent
RUNS = Path("/data/ornith-byte/runs")

# seq 2048 over tile 1024 is the configuration §100-§102 measured: at
# seq == tile the bank and zp organs are written and never read.
COMMON = ["--d", "256", "--layers", "8", "--tile", "1024", "--seq", "2048",
          "--batch", "2", "--accum", "4", "--lr", "1e-4",
          "--base_lr_scale", "1.0", "--warmup", "200", "--steps", "1200",
          "--minutes", "120", "--eval_n", "8"]

ARMS = {
    "open": ("full", ["--gate_init", "1.0"]),
    "frozen": ("full", ["--gate_init", "1.0", "--pin_gates", "1.0",
                        "--freeze_organs", "1"]),
    "lean": ("lean", []),
}
SEEDS = {"lean": (0, 1, 2), "open": (0, 1, 2), "frozen": (0,)}
# Cheapest first, so a cut-short run still leaves a reference to compare to.
ORDER = ("lean", "open", "frozen")


def log_path(name, seed):
    return RUNS / ("g77_%s_s%d.jsonl" % (name, seed))


def run(name, seed, common=COMMON):
    arm, extra = ARMS[name]
    out = RUNS / ("g77_%s_s%d.pt" % (name, seed))
    log = log_path(name, seed)
    # runwide appends, so a second invocation would mix two runs into one
    # file and the final record would be whichever finished last.
    log.unlink(missing_ok=True)
    cmd = [PY, str(ROOT / "runwide.py"), *common, "--arm", arm, *extra,
           "--seed", str(seed), "--out", str(out), "--log", str(log)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("%s s%d failed (%d): %s"
                         % (name, seed, r.returncode, r.stderr[-2000:]))
    return parse_final(log), round(time.time() - t0)


def parse_final(log):
    final = None
    for line in log.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("stage") == "final":
            final = rec
    if final is None:
        raise SystemExit("%s has no final record" % log)
    return final


def completed(name, seed, steps):
    """The final record of a *full-length* arm, or None.

    Checked against the log's own budget: the --quick pass leaves final records
    too, and skipping an arm because a 20-step smoke run finished would compare
    full runs against a two-second one.
    """
    log = log_path(name, seed)
    if not log.exists() or not (RUNS / ("g77_%s_s%d.pt" % (name, seed))).exists():
        return None
    if json.loads(log.read_text().splitlines()[0]).get("steps_budget") != steps:
        return None
    try:
        return parse_final(log)
    except SystemExit:
        return None


def collect():
    # Full-length arms only: --quick leaves final records at a 20-step budget,
    # and reporting one as an arm value is the reading the docstring forbids.
    steps = int(COMMON[COMMON.index("--steps") + 1])
    out = {}
    for name in ORDER:
        for seed in SEEDS[name]:
            rec = completed(name, seed, steps)
            if rec is not None:
                out[(name, seed)] = rec
    return out


def summary():
    got = collect()
    rows = {}
    for (name, seed), rec in sorted(got.items()):
        rows.setdefault(name, {})[seed] = rec["val_ce"]
    means = {n: sum(v.values()) / len(v) for n, v in rows.items() if v}
    # Paired against lean at the same seed: the same bytes in the same order,
    # so the difference is the arms and not the shuffle.
    paired = {}
    for seed in sorted(rows.get("open", {})):
        if seed in rows.get("lean", {}):
            paired[seed] = round(rows["open"][seed] - rows["lean"][seed], 6)
    return {"rows": {n: {str(k): v for k, v in d.items()} for n, d in rows.items()},
            "means": {n: round(v, 6) for n, v in means.items()},
            "open_minus_lean": paired,
            "frozen_minus_open_s0": (round(rows["frozen"][0] - rows["open"][0], 6)
                                     if 0 in rows.get("frozen", {})
                                     and 0 in rows.get("open", {}) else None)}


def main(quick=False):
    common = list(COMMON)
    seeds = SEEDS
    if quick:
        # A two-step-per-arm pass over the same three arms. It checks that the
        # flags compose and that the driver's bookkeeping works; it says nothing
        # about the organs, and the numbers it writes must not be read as if it
        # did.
        common[common.index("--steps") + 1] = "20"
        common[common.index("--minutes") + 1] = "10"
        seeds = {n: (0,) for n in ORDER}
    steps = int(common[common.index("--steps") + 1])
    for name in ORDER:
        for seed in seeds[name]:
            done = completed(name, seed, steps)
            if done is not None:
                print(json.dumps({"arm": name, "seed": seed, "val_ce":
                                  done["val_ce"], "resumed": True}), flush=True)
                continue
            final, wall = run(name, seed, common)
            print(json.dumps({"arm": name, "seed": seed,
                              "val_ce": final["val_ce"],
                              "best": final.get("best"),
                              "mb_seen": final.get("mb_seen"),
                              "wall_s": wall,
                              "gates_never_moved": final.get("gates_never_moved")}),
                  flush=True)
    print(json.dumps({"summary": summary()}), flush=True)


if __name__ == "__main__":
    if "--summary" in sys.argv:
        print(json.dumps(summary(), indent=2))
    else:
        main(quick="--quick" in sys.argv)
