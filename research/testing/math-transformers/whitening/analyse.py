#!/usr/bin/env python3
"""Assemble the M1 verdict from the matched-arm JSONs.

Pre-registered decision rule, fixed before the 1k-step arms finished:

  primary   relative held-out CE change of white_temp vs base_temp
            (both arms have the same learned-temperature parameters and the
            same training stream): M1 is KILLED if improvement < 1%.
  clause 2  white (whitening, no learned temperature) vs base_temp (plain
            temperature baseline): M1 is KILLED if white is worse.
  reported  white_temp vs base, white vs base, and the seed spread of the
            primary pair.

The 2x2 factorial at seed 0 decomposes the change into a whitening main
effect, a temperature main effect and their interaction. Everything here is
CE in nats per byte on the corpus val split; BPB = CE/ln2, PPL = exp(CE).

Run: python3 analyse.py
"""
import glob
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
ARMS = ["base", "base_temp", "white", "white_temp"]


def load():
    runs = {}
    for p in glob.glob(os.path.join(RESULTS, "*_steps1000.json")):
        r = json.load(open(p))
        runs[(r["arm"], r["seed"])] = r
    return runs


def ce(runs, arm, seed):
    r = runs.get((arm, seed))
    return None if r is None else r["eval"]["val_ce"]


def fmt(x):
    return "n/a" if x is None else f"{x:.4f}"


def main():
    runs = load()
    seeds = sorted({s for (_, s) in runs})
    report = {"seeds": seeds, "runs": {}, "verdict": {}}
    for (arm, seed), r in sorted(runs.items()):
        report["runs"][f"{arm}/s{seed}"] = {
            "val_ce": r["eval"]["val_ce"], "val_bpb": r["eval"]["val_bpb"],
            "val_ppl": r["eval"]["val_ppl"],
            "train_window_ce": r["eval"]["train_window_ce"],
            "final_train_loss": r["eval"]["final_train_loss"],
            "seconds": r["seconds"],
            "params": r["params"],
            "traj": r["trajectory"],
        }
        if "temperatures" in r:
            report["runs"][f"{arm}/s{seed}"]["temperatures"] = r["temperatures"]
        if "cov_anisotropy" in r:
            A = [x["A"] for x in r["cov_anisotropy"]]
            report["runs"][f"{arm}/s{seed}"]["cov_anisotropy_mean"] = sum(A) / len(A)
            report["runs"][f"{arm}/s{seed}"]["cov_anisotropy_min"] = min(A)
            report["runs"][f"{arm}/s{seed}"]["cov_anisotropy_max"] = max(A)

    print("arm            seed   val CE    BPB     PPL")
    for arm in ARMS:
        for s in seeds:
            r = runs.get((arm, s))
            if r:
                print(f"{arm:14s} {s:4d}  {r['eval']['val_ce']:7.4f} "
                      f"{r['eval']['val_bpb']:6.4f} {r['eval']['val_ppl']:7.3f}")

    def rel(a, b):
        """relative CE change of b vs a (positive = b better)."""
        return None if (a is None or b is None) else (a - b) / a

    s0 = 0 if 0 in seeds else seeds[0]
    b, bt = ce(runs, "base", s0), ce(runs, "base_temp", s0)
    w, wt = ce(runs, "white", s0), ce(runs, "white_temp", s0)
    primary = rel(bt, wt)
    clause2 = None if (w is None or bt is None) else w - bt
    v = {
        "seed_for_factorial": s0,
        "white_temp_vs_base_temp_rel": primary,
        "white_temp_vs_base_rel": rel(b, wt),
        "white_vs_base_rel": rel(b, w),
        "base_temp_vs_base_rel": rel(b, bt),
        "white_temp_minus_base_temp_abs": None if (bt is None or wt is None) else wt - bt,
        "white_minus_base_temp_abs": clause2,
        "whitening_main_effect": None if None in (b, bt, w, wt)
        else ((w + wt) - (b + bt)) / 2,
        "temperature_main_effect": None if None in (b, bt, w, wt)
        else ((bt + wt) - (b + w)) / 2,
        "interaction": None if None in (b, bt, w, wt)
        else ((wt - w) - (bt - b)),
    }
    verdict = "INCOMPLETE"
    reasons = []
    if primary is not None:
        if primary < 0.01:
            verdict = "M1 KILLED"
            reasons.append(f"primary: white_temp improves CE by {100*primary:.2f}% < 1%")
        else:
            verdict = "M1 SURVIVES"
            reasons.append(f"primary: white_temp improves CE by {100*primary:.2f}% >= 1%")
    if clause2 is not None and clause2 > 0:
        verdict = "M1 KILLED"
        reasons.append(f"clause 2: white CE {w:.4f} worse than base_temp {bt:.4f}")
    v["verdict"], v["reasons"] = verdict, reasons
    report["verdict"] = v

    # seed spread of the primary pair
    pairs = [(ce(runs, "base_temp", s), ce(runs, "white_temp", s)) for s in seeds]
    pairs = [(a, b_) for a, b_ in pairs if a is not None and b_ is not None]
    if pairs:
        diffs = [b_ - a for a, b_ in pairs]
        mean = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((x - mean) ** 2 for x in diffs) / max(1, len(diffs) - 1)) \
            if len(diffs) > 1 else 0.0
        v["seed_deltas_white_temp_minus_base_temp"] = diffs
        v["seed_delta_mean"] = mean
        v["seed_delta_sd"] = sd
        v["seeds_paired"] = len(diffs)

    print()
    for k, val in v.items():
        print(f"{k:38s} {val}")
    with open(os.path.join(RESULTS, "m1_analysis.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("\nwrote", os.path.join(RESULTS, "m1_analysis.json"))


if __name__ == "__main__":
    main()
