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

Three things it refuses to do. It will not sort checkpoints as text, because "step4800"
sorts before "step600" and the curve would then be drawn backwards; the step is parsed
as a number. It will not compare a checkpoint scored on a different number of rows than
the baseline, because `pair` reading a prefix against a prefix is not a comparison and
would report a difference that is really a shorter corpus. And it will not pair across a
different geometry, because a checkpoint left at its own 8,192 answers a different
question from the baseline at the 128 bytes production serves - so it pins the geometry
on the eval it launches, and where a report predates the window field it says the
geometry is unrecorded instead of assuming a match.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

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


def score_cmd(path, limit, tile, window, report):
    """The eval command for one checkpoint, at the geometry the curve is drawn at.

    `--window` and `--tile` are named here because leaving them out was a defect and not
    a default: a checkpoint trained at 8,192 left to itself answers at 8,192, while the
    baseline it is paired against was measured at the 128 bytes production serves, so the
    curve would compare the skill at two different reaches and print the difference as
    the skill moving. The window is also the one thing the S-stage run exists to isolate,
    which makes an instrument that silently varies it an instrument that measures nothing.
    """
    return [sys.executable, os.path.join(HERE, "eval_intent.py"),
            "--ckpt", path, "--limit", str(limit), "--tile", str(tile),
            "--window", str(window), "--out", report]


def report_of(path, out_dir):
    """Where a checkpoint's report lives: one JSON per checkpoint, named for its file."""
    name = os.path.basename(path).rsplit(".", 1)[0] + ".json"
    return os.path.join(out_dir, name)


def settled(out, out_dir):
    """Whether the run has finished and its last checkpoint has been scored.

    The run's own output path is the file it writes when it is done, so the arrival of
    that file is the one stop condition a follower needs. The alternative - being told
    how many checkpoints to expect - means being told the recipe's step count, which is
    the number the curve is supposed to discover rather than assume.
    """
    return os.path.exists(out) and os.path.exists(report_of(out, out_dir))


def score(path, limit, tile, window, out_dir, run):
    """A report for one checkpoint, scoring it only if it has not been scored yet."""
    report = report_of(path, out_dir)
    if not os.path.exists(report):
        if not run:
            return None
        subprocess.run(score_cmd(path, limit, tile, window, report), check=True)
    return report


def comparable(base, ckpt):
    """Whether two reports answer the same question, and if not, why not.

    Only what both records state can be compared, and a key either one omits is
    reported as unknown rather than treated as agreement. That is not pedantry: two of
    the six audits that existed when this was added predate the window field, so a check
    that assumed equality would have blessed the exact pairing this exists to refuse.
    A refusal stops the pairing, because a chi-square across two geometries is a number
    about the difference between the geometries. An unknown does not stop it, because
    the rows are still the same rows - but the row says so, so the caveat travels with
    the figure instead of being remembered by whoever drew it.
    """
    why, unknown = [], []
    for key in ("window", "carry", "tile"):
        mine, theirs = base.get(key), ckpt.get(key)
        if mine is None or theirs is None:
            unknown.append(key)
        elif mine != theirs:
            why.append("%s %s against %s" % (key, theirs, mine))
    if why:
        return False, "measured at a different " + ", ".join(why)
    if unknown:
        return True, "geometry unrecorded: " + ", ".join(unknown)
    return True, ""


def curve(out, baseline, limit, tile, window, out_dir, run):
    """One row per checkpoint, each paired against the same baseline.

    A checkpoint with no report is listed as missing rather than dropped: the point of
    the curve is to show where the run has been audited, and a gap is information. A
    checkpoint scored on the wrong row count is listed as refused for the same reason,
    and so is one scored under a different geometry - see `comparable`.
    """
    rows = []
    for step, path in discover(out):
        row = {"step": step, "path": path}
        report = score(path, limit, tile, window, out_dir, run)
        if report is None:
            rows.append(row)
            continue
        after = skill_pairs.load(report)
        detail = after["detail"]
        row["exact"] = 100.0 * sum(1 for r in detail if r.get("exact")) / len(detail)
        row["answered"] = 100.0 * sum(1 for r in detail
                                      if r.get("answered")) / len(detail)
        ok, note = comparable(baseline, after)
        row["note"] = note
        if not ok:
            row["refused"] = note
            rows.append(row)
            continue
        try:
            row["exact_pair"] = skill_pairs.pair(baseline, after, "exact")
            row["answered_pair"] = skill_pairs.pair(baseline, after, "answered")
        except SystemExit as why:
            row["refused"] = str(why)
        rows.append(row)
    return rows


def conditional(row):
    """Exact among answered, the figure that separates accuracy from coverage.

    `exact` and `answered` move independently, and reading only the first makes a
    checkpoint that withholds more answers look like one that answers worse. The live
    run is the case that earned this column: step 4,800 at 18.3% exact against a 20.0%
    baseline reads as a loss, while 18.3 of the 83.3 it answered is 22.0% against the
    baseline's 22.6% - not a loss at all, but four points of coverage given up. A
    reader should not have to do that division in their head to tell the two apart.
    """
    if not row.get("answered"):
        return None
    return 100.0 * row["exact"] / row["answered"]


def render(rows):
    """The curve as a table, with the refusals, gaps and caveats named in place."""
    print("%-10s %8s %9s %8s %8s %8s  %s"
          % ("step", "exact", "answered", "of ans", "chi2_ex", "chi2_ans", "note"))
    for row in rows:
        label = "final" if row["step"] is None else str(row["step"])
        if row.get("refused"):
            print("%-10s %8s %9s %8s %8s %8s  refused: %s"
                  % (label, "-", "-", "-", "-", "-", row["refused"][:70]))
        elif "exact" not in row:
            print("%-10s %8s %9s %8s %8s %8s  no report"
                  % (label, "-", "-", "-", "-", "-"))
        else:
            of = conditional(row)
            print("%-10s %8.1f %9.1f %8s %8.2f %8.2f  %s"
                  % (label, row["exact"], row["answered"],
                     "-" if of is None else "%.1f" % of,
                     row["exact_pair"]["chi2"], row["answered_pair"]["chi2"],
                     row.get("note") or ""))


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
             score(found[0][1], 300, 64, 128, room, run=False) is None)
        gate("a report is named for the checkpoint it scores",
             report_of("/x/s2e-w8192-step600.pt", "/r") == "/r/s2e-w8192-step600.json")
        gate("a run with no final file is not settled",
             settled(os.path.join(room, "absent.pt"), room) is False)
        gate("a final file with no report is not settled",
             settled(target, room) is False)
        open(report_of(target, room), "w").close()
        gate("a final file with a report is settled", settled(target, room) is True)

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

    measured = {"tag": "d", "window": 128, "carry": 128, "tile": 64, "rows": 300}
    gate("a checkpoint at the baseline's geometry is comparable",
         comparable(measured, dict(measured)) == (True, ""))
    ok, why = comparable(measured, dict(measured, window=8192, carry=8192))
    gate("a checkpoint measured at a wider window is refused",
         not ok and "window 8192 against 128" in why)
    ok, why = comparable(measured, dict(measured, tile=512))
    gate("a checkpoint measured on another tile is refused",
         not ok and "tile 512 against 64" in why)
    ok, why = comparable(measured, {"tag": "e", "tile": 64, "rows": 300})
    gate("an unrecorded window is reported, not assumed",
         ok and "unrecorded" in why and "window" in why)
    cmd = score_cmd("/x/ckpt.pt", 300, 64, 128, "/tmp/r.json")
    gate("the eval it launches is pinned to the curve's geometry",
         cmd[cmd.index("--window") + 1] == "128"
         and cmd[cmd.index("--tile") + 1] == "64"
         and cmd[cmd.index("--limit") + 1] == "300")

    gate("exact among answered is that row's own division",
         abs(conditional({"exact": 18.3, "answered": 83.3}) - 21.97) < 0.01)
    gate("a row that answered nothing has no figure there",
         conditional({"exact": 0.0, "answered": 0.0}) is None)

    print("\n%d gates, %d failed" % (len(seen), len(fails)))
    return 1 if fails else 0


def follow(out, baseline, limit, tile, window, out_dir, run, every):
    """Audit what the run has produced, wait, and audit again until the run is finished.

    Sixteen manual invocations is how an audit stops happening, which is the whole reason
    this tool exists, and a curve redrawn only when someone remembers is a curve of the
    operator rather than of the run. Each pass is cheap when nothing is new, because a
    checkpoint that already has a report is not scored again, so the cost of keeping up is
    the cost of the checkpoints that actually appeared.
    """
    while True:
        rows = curve(out, baseline, limit, tile, window, out_dir, run)
        render(rows)
        if settled(out, out_dir):
            print("the run has written its final checkpoint and it is scored", flush=True)
            return rows
        print("  waiting %d s for the run to write more" % every, flush=True)
        time.sleep(every)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="",
                    help="the training run whose checkpoints to audit")
    ap.add_argument("--out", default="",
                    help="the run's checkpoint path, if the ledger is not the source")
    ap.add_argument("--baseline", required=False, default="",
                    help="a report file to pair every checkpoint against")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--window", type=int, default=128,
                    help="the reach every checkpoint is scored at. The default is the "
                         "128 bytes production serves, because a skill curve compares "
                         "reaches; 0 means each checkpoint's own, which is only right "
                         "if the baseline was scored that way too")
    ap.add_argument("--tile", type=int, default=64,
                    help="the tile the baseline was measured at. The trainer's own "
                         "default is 512, and section 2.23 measured that the two tiles "
                         "do not share a loss, so this follows the audit rather than "
                         "the trainer")
    ap.add_argument("--out-dir", default="/tmp/curve",
                    help="where the per-checkpoint reports live")
    ap.add_argument("--run", action="store_true",
                    help="score any checkpoint that has no report yet")
    ap.add_argument("--follow", type=int, default=0, metavar="SEC",
                    help="keep the audit up with a live run: score whatever has appeared, "
                         "sleep SEC, and repeat until the run has written its final "
                         "checkpoint and that checkpoint is scored")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.baseline:
        raise SystemExit("--baseline is required: a curve needs the skill to compare")
    if a.follow and not a.run:
        raise SystemExit("--follow needs --run: following a run that nothing scores "
                         "would watch the same gap until someone noticed")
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
    print("geometry window %d, tile %d, %d rows"
          % (a.window, a.tile, a.limit))
    if a.follow:
        follow(out, baseline, a.limit, a.tile, a.window, a.out_dir, a.run, a.follow)
    else:
        render(curve(out, baseline, a.limit, a.tile, a.window, a.out_dir, a.run))
    return 0


if __name__ == "__main__":
    sys.exit(main())
