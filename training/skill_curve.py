#!/usr/bin/env python3
"""Audit a long run's intermediate checkpoints against the skill it started with.

    training/skill_curve.py --tag s2e-w8192 --baseline /tmp/pair-before.json --run

A long run that reports only at the end cannot answer the question that matters while
the answer is still cheap to act on: whether the skill is going, or gone. The S2e recipe
writes a checkpoint every 600 steps precisely so the question can be asked sixteen times,
and sixteen manual invocations is how an audit stops happening. This is the one command.

The run's target path is read from its ledger row rather than guessed, and each
checkpoint is paired against a baseline report with `skill_pairs.pair` - the same four
cells and the same chi-square the end-of-run number gets, so a mid-run point and a final
point are the same claim and not two different ones.

Two things it refuses to do. It will not sort checkpoints as text, because "step4800"
sorts before "step600" and the curve would then be drawn backwards; the step is parsed
as a number. And it will not compare a checkpoint scored on a different number of rows
than the baseline, because `pair` reading a prefix against a prefix is not a comparison
and would report a difference that is really a shorter corpus.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile

import skill_pairs

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RUNLOG = skill_pairs.DEFAULT_RUNLOG


def ledger_out(tag, runlog=DEFAULT_RUNLOG):
    """The checkpoint path a training row recorded, taken from the ledger itself."""
    found = None
    with open(runlog) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("tag") == tag and row.get("out"):
                found = row["out"]
    if not found:
        raise SystemExit("no training row with an out path for tag %r in %s"
                         % (tag, runlog))
    return found


def stem_of(out):
    """A checkpoint path split into the stem the trainer suffixes and its extension."""
    stem, dot, tail = out.rpartition(".")
    return (stem, tail) if dot else (out, "")


def step_of(path, out):
    """The step a checkpoint names, or None for the run's final file."""
    stem, tail = stem_of(out)
    base = os.path.basename(path)
    if base == os.path.basename(out):
        return None
    head = os.path.basename(stem) + "-step"
    if not base.startswith(head):
        return None
    rest = base[len(head):]
    if tail and rest.endswith("." + tail):
        rest = rest[:-(len(tail) + 1)]
    return int(rest) if rest.isdigit() else None


def discover(out):
    """Every checkpoint the run has written, by step, with the final file last."""
    stem, tail = stem_of(out)
    found = []
    for path in glob.glob(stem + "-step*" + (("." + tail) if tail else "")):
        step = step_of(path, out)
        if step is not None:
            found.append((step, path))
    found.sort(key=lambda pair: pair[0])
    if os.path.exists(out):
        found.append((None, out))
    return found


def score(path, limit, tile, out_dir, run):
    """A report for one checkpoint, scoring it only if it has not been scored yet."""
    name = os.path.basename(path).rsplit(".", 1)[0] + ".json"
    report = os.path.join(out_dir, name)
    if not os.path.exists(report):
        if not run:
            return None
        subprocess.run([sys.executable, os.path.join(HERE, "eval_intent.py"),
                        "--ckpt", path, "--limit", str(limit),
                        "--tile", str(tile), "--out", report], check=True)
    return report


def curve(out, baseline, limit, tile, out_dir, run):
    """One row per checkpoint, each paired against the same baseline.

    A checkpoint with no report is listed as missing rather than dropped: the point of
    the curve is to show where the run has been audited, and a gap is information. A
    checkpoint scored on the wrong row count is listed as refused for the same reason.
    """
    rows = []
    for step, path in discover(out):
        row = {"step": step, "path": path}
        report = score(path, limit, tile, out_dir, run)
        if report is None:
            rows.append(row)
            continue
        after = skill_pairs.load(report)
        detail = after["detail"]
        row["exact"] = 100.0 * sum(1 for r in detail if r.get("exact")) / len(detail)
        row["answered"] = 100.0 * sum(1 for r in detail
                                      if r.get("answered")) / len(detail)
        try:
            row["exact_pair"] = skill_pairs.pair(baseline, after, "exact")
            row["answered_pair"] = skill_pairs.pair(baseline, after, "answered")
        except SystemExit as why:
            row["refused"] = str(why)
        rows.append(row)
    return rows


def render(rows):
    """The curve as a table, with the refusals and gaps named in place."""
    print("%-10s %8s %9s %8s %8s  %s"
          % ("step", "exact", "answered", "chi2_ex", "chi2_ans", "note"))
    for row in rows:
        label = "final" if row["step"] is None else str(row["step"])
        if row.get("refused"):
            print("%-10s %8s %9s %8s %8s  refused: %s"
                  % (label, "-", "-", "-", "-", row["refused"][:60]))
        elif "exact" not in row:
            print("%-10s %8s %9s %8s %8s  no report"
                  % (label, "-", "-", "-", "-"))
        else:
            print("%-10s %8.1f %9.1f %8.2f %8.2f"
                  % (label, row["exact"], row["answered"],
                     row["exact_pair"]["chi2"], row["answered_pair"]["chi2"]))


def self_test():
    """The parsing and the refusals, on cases whose answers are known by hand."""
    fails = []
    seen = []

    def gate(name, ok):
        seen.append(name)
        print("  %-58s %s" % (name, "ok" if ok else "FAIL"))
        if not ok:
            fails.append(name)

    out = "/x/s2e-w8192.pt"
    gate("a step checkpoint parses to its number",
         step_of("/x/s2e-w8192-step600.pt", out) == 600)
    gate("the run's own file is the final one, not a step",
         step_of(out, out) is None)
    gate("a sibling with another stem is not this run's",
         step_of("/x/other-step600.pt", out) is None)

    with tempfile.TemporaryDirectory() as room:
        for step in (4800, 600, 1200):
            open(os.path.join(room, "s2e-w8192-step%d.pt" % step), "w").close()
        open(os.path.join(room, "unrelated-step9.pt"), "w").close()
        target = os.path.join(room, "s2e-w8192.pt")
        found = discover(target)
        gate("steps are ordered as numbers, not as text",
             [s for s, _ in found] == [600, 1200, 4800])
        gate("a run that has not finished has no final row", len(found) == 3)
        open(target, "w").close()
        found = discover(target)
        gate("the final file sorts last once it exists",
             [s for s, _ in found] == [600, 1200, 4800, None])
        gate("an unscored checkpoint is a gap, not an invented row",
             score(found[0][1], 300, 512, room, run=False) is None)

    same = {"tag": "a", "detail": [{"exact": True, "answered": True},
                                   {"exact": False, "answered": False}]}
    gate("identical reports have nothing discordant",
         skill_pairs.pair(same, same, "exact")["chi2"] == 0.0)
    shorter = {"tag": "b", "detail": [{"exact": True, "answered": True}]}
    try:
        skill_pairs.pair(same, shorter, "exact")
        refused = ""
    except SystemExit as why:
        refused = str(why)
    gate("a shorter corpus is refused, not truncated",
         "a scored 2" in refused and "b scored 1" in refused)
    mixed = {"tag": "c", "detail": [{"exact": False, "answered": True},
                                    {"exact": False, "answered": True}]}
    gate("answered is counted apart from exact",
         skill_pairs.pair(same, mixed, "answered")["only_after"] == 1)

    print("\n%d gates, %d failed" % (len(seen), len(fails)))
    return 1 if fails else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="",
                    help="the training run whose checkpoints to audit")
    ap.add_argument("--out", default="",
                    help="the run's checkpoint path, if the ledger is not the source")
    ap.add_argument("--baseline", required=False, default="",
                    help="a report file to pair every checkpoint against")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--tile", type=int, default=512)
    ap.add_argument("--out-dir", default="/tmp/curve",
                    help="where the per-checkpoint reports live")
    ap.add_argument("--run", action="store_true",
                    help="score any checkpoint that has no report yet")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.baseline:
        raise SystemExit("--baseline is required: a curve needs the skill to compare")
    out = a.out or ledger_out(a.tag)
    os.makedirs(a.out_dir, exist_ok=True)
    baseline = skill_pairs.load(a.baseline)
    print("baseline %s: %d rows, %.1f%% exact, %.1f%% answered"
          % (a.baseline, len(baseline["detail"]),
             100.0 * sum(1 for r in baseline["detail"] if r.get("exact"))
             / len(baseline["detail"]),
             100.0 * sum(1 for r in baseline["detail"] if r.get("answered"))
             / len(baseline["detail"])))
    print("run %s" % out)
    render(curve(out, baseline, a.limit, a.tile, a.out_dir, a.run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
