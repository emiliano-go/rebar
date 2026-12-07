"""Build the arm comparison table from runtrial JSONLs.

One place, so the arms are compared the same way every time. Two axes, because
the arms do not cost the same per byte and pretending otherwise hides the result:
  delta/MB     what the mechanism bought per unit of data
  delta/min    what the mechanism bought per unit of wall clock

Usage: python xtable.py log1.jsonl log2.jsonl ...
"""
import json
import sys


def load(path):
    recs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def summarise(path):
    recs = load(path)
    init = next((r for r in recs if r.get("stage") == "init"), {})
    final = next((r for r in recs if r.get("stage") == "final"), {})
    evals = [r for r in recs if r.get("stage") == "eval"]
    trains = [r for r in recs if r.get("stage") == "train"]

    base = init.get("val_ce_at_init", final.get("val_ce_at_init"))
    ce = final.get("val_ce")
    delta = final.get("delta")
    if delta is None and base is not None and ce is not None:
        delta = ce - base

    mb = final.get("bytes_seen")
    secs = final.get("elapsed_s")
    infer = next((r for r in reversed(evals) if "val_ce_at_infer" in r), None)

    per_mb = delta / mb if delta is not None and mb else None
    per_min = delta / (secs / 60.0) if delta is not None and secs else None

    return {
        "log": path.rsplit("/", 1)[-1].replace(".jsonl", ""),
        "arm": init.get("arms", "?"),
        "params": final.get("arm_params", init.get("arm_params", 0)),
        "base": base,
        "ce": ce,
        "delta": delta,
        "steps": final.get("step"),
        "mb": mb,
        "secs": secs,
        "per_mb": per_mb,
        "per_min": per_min,
        "pass2": infer.get("val_ce_at_infer") if infer else None,
        "pass2_step": infer.get("step") if infer else None,
        "train_ce": trains[-1].get("ce") if trains and "ce" in trains[-1] else None,
        "path": path,
    }


def fmt(v, spec, dash="-"):
    return dash if v is None else format(v, spec)


def main():
    rows = [summarise(p) for p in sys.argv[1:]]
    hdr = ("log", "params", "steps", "MB", "min", "init", "final", "delta",
           "d/100MB", "d/min", "p2")
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join("---" for _ in hdr) + "|")
    for r in rows:
        print("| {log} | {params} | {steps} | {mb} | {mins} | {base} | {ce} | "
              "{delta} | {pmb} | {pmin} | {p2} |".format(
                  log=r["log"],
                  arm=r["arm"],
                  params=fmt(r["params"], ","),
                  steps=fmt(r["steps"], ","),
                  mb=fmt(r["mb"], ".1f"),
                  mins=fmt(None if r["secs"] is None else r["secs"] / 60.0, ".1f"),
                  base=fmt(r["base"], ".4f"),
                  ce=fmt(r["ce"], ".4f"),
                  delta=fmt(r["delta"], "+.4f"),
                  pmb=fmt(None if r["per_mb"] is None else r["per_mb"] * 100.0, "+.4f"),
                  pmin=fmt(r["per_min"], "+.4f"),
                  p2=fmt(r["pass2"], ".4f")))
    print()
    print("d/100MB and d/min are the CE delta per 100 MB of data and per wall-clock minute.")
    print("Negative delta means the arm improved on the checkpoint (lower CE).")


if __name__ == "__main__":
    main()
