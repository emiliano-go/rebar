"""The reach curve: every checkpoint of a widening run, on the two columns that judge it.

Item 26e's rule is that a rung is judged on two columns rather than one - the first exact
answer on a row the window cut, and an out-of-view column no worse than the checkpoint it
inherits. Both columns ship in eval_window's summary, which makes the rule checkable; it
does not make it a command, and six checkpoints judged by hand is how that column went
missing the first time.

What this refuses to get wrong, because each is the same mistake in different clothes -
measuring something other than the claim:

  * It scores at the geometry the run's own record states, not at a default. A reach claim
    measured on a narrower bank than the run trained is a different claim.
  * It scores a checkpoint that carries summaries with --decode repfill, taken from the
    record rather than assumed. The stepper's carry is a ring of the last keys, which is
    the same past as the join only while the join deletes everything it does not keep, so
    it would answer from a different past - silently, and in the direction that flatters.
  * It reports a checkpoint whose report was written at another window or bank instead of
    drawing it in a column beside the others.

    python training/reach_curve.py --tag s2e16-w16384 --base-report xctx/eval/reach16k-s6600.json \
      --val longctx/reach16k-train/val.jsonl --out-dir xctx/eval/reach16k-train --run

The judgement is printed rather than stored: a curve is a reading of reports, and the
reports are what a later reader should be able to re-read.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

from gate_stats import band_pct, mc_nemar, out_of_view

HERE = os.path.dirname(os.path.abspath(__file__))
RUNLOG = "/data/ornith-byte/xctx/runs.jsonl"
# The out-of-view column is a union of two failures and ships decomposed, so the curve
# keeps both halves: a checkpoint that stopped reading must not be hidden by one that
# abstained, and the union alone cannot tell those apart.
COLUMNS = ("sliced_n", "visible_n", "visible_exact_n", "out_of_view_n",
           "out_of_view_exact_n", "out_of_view_truncated_n",
           "out_of_view_truncated_exact_n", "out_of_view_absent_n",
           "out_of_view_absent_exact_n")


def discover(out, total=None):
    """The step files a run wrote, ordered by the step number they carry.

    Text order is wrong for the same reason it is wrong in the skill curve - step4800
    sorts before step600 - so a curve drawn in glob order would run backwards and call
    the second checkpoint the last one.

    A run launched without a save cadence writes one file and leaves no step siblings, and
    that is the shape the 16,384 stage has: a glob alone returns nothing for it, and a curve
    with no points prints a header and reports success, which is the quietest possible way
    to lose the only measurement that matters. So the run's own final file is its last
    point when it exists, carrying the step the record says the run ended at - and an
    unrecorded step stays zero rather than being guessed at.
    """
    stem = os.path.splitext(out)[0]
    found = []
    for path in glob.glob(stem + "-step*.pt"):
        tail = os.path.basename(path)[:-3].rsplit("-step", 1)[-1]
        if tail.isdigit():
            found.append((int(tail), path))
    if os.path.exists(out) and all(path != out for _, path in found):
        found.append((int(total or 0), out))
    # One row per step. A cadenced run that stops on a cadence boundary writes both the step
    # file and the run's own final file at the same step - the loop saves at step 3,000 and
    # the trainer then saves a.steps to a.out - so scoring everything found would measure the
    # same weights twice, spend a seventh of an overnight judgement on the duplicate and print
    # two rows under one label, which reads as a seven-point curve that does not exist.
    by_step = {}
    for step, path in found:
        if step not in by_step or path == out:
            by_step[step] = path
    return sorted(by_step.items())


def empty_curve_note(geom):
    """Why a curve has no checkpoint rows, or the empty string when it has some.

    A header, a profile line and then nothing reads as a tool that broke. The honest state
    is that the run has a geometry and a path and has not written the file yet, which is
    what a stage looks like for the four hours before its first save - and saying which
    path it is waiting on is the difference between waiting and debugging.
    """
    if discover(geom.get("out") or "", geom.get("steps")):
        return ""
    return ("no checkpoint yet at %s: this run has not written one, so there is nothing "
            "to score" % (geom.get("out") or "(no path)"))


def record_for(tag, runlog=RUNLOG):
    """The run's own geometry, from its newest record, or an empty dict.

    Read rather than passed, so a curve cannot be drawn under a geometry the run never
    ran - and so the decode choice below follows the run rather than the operator.
    """
    best = {}
    if not tag or not os.path.exists(runlog):
        return best
    rows = []
    with open(runlog, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    for row in rows:
        if row.get("tag") == tag:
            best = row
    if not best:
        # A run launched without --tag used to record an empty one; its out
        # basename is the name every reader derives anyway (run_record now
        # stamps it), so match that before giving up on the geometry.
        for row in rows:
            if os.path.splitext(os.path.basename(
                    row.get("out") or ""))[0] == tag:
                best = row
    return best


def decode_for(record):
    """The decoder that can read this geometry, and why the other cannot."""
    if int((record or {}).get("copy_ngram") or 0):
        return "repfill", ("carries a hardwired copy bias, which needs the whole "
                           "prompt in one forward; the stepper feeds one byte "
                           "at a time and the bias cannot see its antecedent")
    # A pointer head scores under the stepper: SlowStepper accumulates ptr_k
    # keys across byte calls and mixes the copy distribution exactly as the
    # full forward does (parity-gated in model/kvcache_test.py). It used to
    # force repfill here because the stepper refused the model outright.
    slots = int((record or {}).get("summary_tiles") or 0)
    if slots:
        return "repfill", ("carries %d summarised slots at the join, which the ring "
                           "decoder does not keep" % slots)
    return "stepper", ""


def judged_rows(path):
    """The row file a profile names, whether it arrives as a file or as a profile.

    A reach profile is a directory - manifest.json, train.jsonl and val.jsonl beside each
    other - so the held-out sibling of a pool is a directory, not a file. val_for returned
    that directory as --val, and eval_window died with IsADirectoryError only after loading
    and placing the model: no rows, no report, and on an overnight judgement that failure
    would have arrived at the far end of two hours rather than five rows in. Found by
    rehearsing the curve before committing to it.
    """
    if os.path.isdir(path):
        rows = os.path.join(path, "val.jsonl")
        if os.path.isfile(rows):
            return rows, ""
        return "", "%s holds no val.jsonl" % os.path.basename(path)
    if os.path.isfile(path):
        return path, ""
    return "", "%s does not exist" % os.path.basename(path)


def val_for(record, override):
    """The rows this run may be judged on, which are never the rows it trained on.

    The record's long pool is a *training* pool: long_share replays it into every batch, so
    defaulting the eval to it scores the model on its own documents, and on the one column
    that decides whether a rung holds. Reach profiles are generated in pairs - the pool and
    its held-out sibling - so the sibling is derived from the name and said out loud; where
    there is no sibling this refuses rather than falling back to the training rows, because
    a number nobody can trust is worse than no number.
    """
    if override:
        return override, ""
    long_pool = (record or {}).get("long") or ""
    if not long_pool:
        return "", "the record states no long pool, so there is nothing to judge on"
    head, tail = os.path.split(os.path.normpath(long_pool))
    if tail.endswith("-train"):
        held = os.path.join(head, tail[:-len("-train")])
        rows, why = judged_rows(held)
        if not rows:
            return "", ("this run trained on %s and its held-out sibling cannot be "
                        "judged: %s" % (tail, why))
        return rows, ""
    rows, why = judged_rows(long_pool)
    if not rows:
        return "", "the record's long pool names no held-out rows: %s" % why
    return rows, ""


def rate_for(geom):
    """The compressor's rate, or why this geometry cannot be scored without one.

    The rate is the kernel and the stride of the compressor, so it is not a knob a scorer
    may guess. A rate-2 conv scoring a rate-8 checkpoint fails inside the convolution if
    the shapes disagree - which is at least loud - but the whole point of a record is that
    it does not have to be inferred at all. This function was defaulting to 2, which meant
    a record that lost its rate field would be scored by a scanner that silently chose a
    kernel, spent an hour and a half on 160 rows, and reported a model nobody trained.
    """
    if not int(geom.get("summary_tiles") or 0):
        return None, ""
    rate = geom.get("summary_rate")
    if not rate:
        return None, ("carries %d summarised slots and its record states no rate: the "
                      "compressor's kernel is the rate" % int(geom["summary_tiles"]))
    return int(rate), ""


def tile_for(geom):
    """The forward unit the run recorded, or 0 for the model's own.

    The tile is where the join truncates the carry, so it decides which bytes the model
    can still see: a run trained in 512-byte supertiles and scored at whatever the model
    class defaults to is a different attention pattern over the same document, produced
    without a word. 0 is right only for a run that recorded no tile at all, which is what
    every run before the supertile flag looks like.
    """
    return int(geom.get("tile") or 0)


def eval_cmd(ckpt, geom, limit, tag, report):
    """The eval for one checkpoint, at the geometry the run recorded.

    This is the only writer of that eval's ledger row now. Rows written before 09/12/26
    may appear twice under one tag for the same checkpoint, because eval_window recorded
    one and this module recorded another that was a strict superset of it; the earlier copy
    is the one missing the tile, the rate and the decoder. They are left as they are: the
    log is append-only, and deleting a measurement so that a count looks tidier is worse
    than a duplicate a reader is told about.
    """
    cmd = [sys.executable, os.path.join(HERE, "eval_window.py"),
           "--ckpt", ckpt, "--val", geom["val"], "--window", str(geom["window"]),
           "--carry", str(geom["carry"]), "--decode", geom["decode"],
           # The reach instrument places an answer and cuts the window around it, and it is
           # the only path that reports sliced_n. Without this the curve scores whole
           # documents, every row reads as unsliced, and a reach curve comes back with no
           # reach in it - which is the exact defect item 26a was written to remove, one
           # layer up from where it was removed.
           "--around-answer",
           "--tag", tag, "--out", report,
           # One row per eval. eval_window records a row of its own when it finishes, and
           # this module records the geometry it scored at; with both writing, every eval
           # the curve ran landed twice under one tag, the second a strict superset of the
           # first. A reader counting evals counted double, and a table of points by tag got
           # two points at the same x. The curve's row is the fuller one - it carries the
           # tile, the rate and the decoder the report was produced under, which are the
           # three fields the plan says must never be inferred - so eval_window is asked to
           # keep quiet and that single row says how the number was made.
           "--runlog", ""]
    if tile_for(geom):
        cmd += ["--tile", str(tile_for(geom))]
    rate, why = rate_for(geom)
    if why:
        raise SystemExit("cannot score this run: it " + why
                         + "; pass --summary-rate, or fix its record")
    if int(geom.get("summary_tiles") or 0):
        cmd += ["--summary-tiles", str(int(geom["summary_tiles"])),
                "--summary-rate", str(rate)]
    if int(geom.get("copy_ngram") or 0):
        # The hardwired bias is part of the geometry that produced the number,
        # the same way the tile and rate are: scoring without it would judge a
        # model the run did not train.
        cmd += ["--copy-ngram", str(int(geom["copy_ngram"]))]
    if int(geom.get("pointer_head") or 0):
        cmd += ["--pointer-head"]
    if int(geom.get("sink") or 0):
        # eval_window has no sink parameter at all, so a run trained with sink tiles
        # would be scored without them: same window, same bank, different question. No
        # run carries one today, and the refusal is what keeps that from being
        # discovered by a table that looked plausible.
        raise SystemExit(
            "this run carries %d sink tile(s) and the eval cannot model them, so "
            "scoring it would answer a different question than the run was trained on"
            % int(geom["sink"]))
    if limit:
        cmd += ["--limit", str(limit)]
    return cmd


def failed_tail(done, keep=2):
    """The last lines of a failed eval, so an empty row can say why it is empty.

    A point that dies during an unattended run must leave a sentence behind. It used to
    raise instead, and that killed every point after it as well: a two-hour judgement whose
    third checkpoint ran out of memory lost the fourth, fifth and sixth for no reason, and
    what the operator got was a traceback rather than a table with two rows and a reason.
    """
    text = (done.stderr or done.stdout or "").strip().splitlines()
    tail = [line.strip() for line in text if line.strip()][-keep:]
    return ("the eval failed (exit %d): %s"
            % (done.returncode, " / ".join(tail) if tail else "no output"))


def score(path, geom, limit, out_dirs, run):
    """A report for one checkpoint, or the reason there is none.

    A checkpoint with no report is a gap rather than a row of zeroes: the curve exists to
    show where the run has been audited, and an invented number would hide the gap. The
    reason travels with the gap, and a failure is per point rather than fatal, because the
    points are independent measurements of one run and the later ones are the ones a
    widening claim is actually made about.

    A point already measured for this run is reused wherever it was written: the search
    covers every directory the caller names, and a new report goes to the first. Searching
    one directory reintroduced between points the defect the heartbeat fixed within one -
    a run whose earlier checkpoints had been scored by hand into a sibling directory was
    measured again from scratch, which is three quarters of an hour spent producing a
    report that already existed.
    """
    if isinstance(out_dirs, str):
        out_dirs = [out_dirs]
    name = os.path.basename(path).rsplit(".", 1)[0] + ".json"
    report = next((os.path.join(d, name) for d in out_dirs
                   if os.path.exists(os.path.join(d, name))), "")
    if not report:
        report = os.path.join(out_dirs[0], name)
        if not run:
            return None, ""
        started = time.time()
        # Bracketing the point, not only following it. The heartbeat below was written for
        # exactly this problem and still left the first point invisible for its whole
        # duration: the log said nothing between the decoder note and the first "scored",
        # so a sweep that was working and a sweep that was wedged looked identical. A start
        # line, and the cost of the point before it, is what turns the log into somewhere a
        # reader can tell where the sweep has got to.
        print("scoring %s" % name, flush=True)
        done = subprocess.run(eval_cmd(path, geom, limit, name[:-5], report),
                              capture_output=True, text=True)
        if done.returncode:
            print("  failed after %.0fs" % (time.time() - started), flush=True)
            return None, failed_tail(done)
        # One line per point is the heartbeat of an unattended table: the eval's own output
        # is captured so a failure can be quoted, and the duration is what lets a reader
        # size the next point instead of merely noticing that this one ended.
        print("scored %s in %.0fs" % (name, time.time() - started), flush=True)
    return report, ""


def columns(report, geom):
    """The two columns, or the sentence saying this report is another geometry."""
    s = report.get("summary") or {}
    if s.get("window") is not None and int(s["window"]) != int(geom["window"]):
        return None, ("scored at window %s, and this run claims %d"
                      % (s["window"], geom["window"]))
    if s.get("carry") is not None and int(s["carry"]) != int(geom["carry"]):
        return None, ("scored on a %s-key bank, and this run was trained on %d"
                      % (s["carry"], geom["carry"]))
    if s.get("pointer_head") is not None \
            and int(s["pointer_head"]) != int(geom.get("pointer_head") or 0):
        return None, ("scored with pointer_head=%s, and this run trained "
                      "pointer_head=%s" % (s["pointer_head"],
                                           geom.get("pointer_head") or 0))
    if s.get("copy_ngram") is not None \
            and int(s["copy_ngram"]) != int(geom.get("copy_ngram") or 0):
        return None, ("scored with copy_ngram=%s, and this run trained "
                      "copy_ngram=%s" % (s["copy_ngram"],
                                         geom.get("copy_ngram") or 0))
    if not any(s.get(k) is not None for k in COLUMNS):
        return None, "the report carries none of the two columns"
    if s.get("around_answer") is not True:
        return None, ("scored without --around-answer, so nothing was placed and nothing "
                      "was cut: the reach instrument is the around-answer path")
    if s.get("val") and os.path.normpath(str(s["val"])) != os.path.normpath(
            str(geom.get("val") or "")):
        return None, ("scored on %s rows, and this run is judged on %s"
                      % (os.path.basename(os.path.dirname(str(s["val"]))),
                         os.path.basename(os.path.dirname(str(geom.get("val") or "")))))
    return {k: s.get(k) for k in COLUMNS}, ""


def band_text(n, d):
    """A count with its interval, in the one shape both band helpers return."""
    got = band_pct(n or 0, d)
    if isinstance(got, (list, tuple)) and len(got) == 2:
        return "%s-%s" % (got[0], got[1])
    return str(got)


def away_cell(summary):
    """The out-of-view column, with the two failures it is a union of.

    The union alone weighs a row answered wrongly after the window cut its answer the same
    as a row that correctly said none when there was no answer line, so the halves travel
    with the number rather than one replacing the other.
    """
    n, d = summary.get("out_of_view_exact_n"), summary.get("out_of_view_n")
    if n is None or d is None:
        return "   unknown"
    if not d:
        return "   no rows"
    cut = summary.get("out_of_view_truncated_n")
    absent = summary.get("out_of_view_absent_n")
    tail = "" if cut is None and absent is None else         "  (%s cut, %s absent)" % (cut if cut is not None else "?",
                                   absent if absent is not None else "?")
    return "%4d/%-4d %s%s" % (n, d, band_text(n, d), tail)


def cell(n, d):
    """One column as a count, an interval, a real zero, or an admission.

    Unknown and zero are different answers, and a table that prints both as "no rows" is
    the defect this file exists to avoid, one column over: a report written before a
    column existed cannot testify that the column was empty.
    """
    if n is None or d is None:
        return "   unknown"
    if not d:
        return "   no rows"
    return "%4d/%-4d %s" % (n, d, band_text(n, d))


def curve(geom, base_report, limit, out_dirs, run):
    """One row per checkpoint, plus the inherited measurement as the first row."""
    rows = []
    base_rows = None
    if base_report and os.path.exists(base_report):
        with open(base_report, encoding="utf-8") as handle:
            base = json.load(handle)
        # The predecessor is checked against the RUN's geometry, not against its own.
        # Asking a report whether it agrees with itself always passes, and the whole
        # point of this column is that a successor is compared with the checkpoint it
        # replaces at the same window and the same bank - that comparison is what
        # isolates a mechanism from extra training. A base measured on a 16,384-key bank
        # beside a run trained on 4,096 is two different claims in one table.
        summary = base.get("summary") or {}
        base_rows = base.get("rows") or []
        got, why = columns(base, geom)
        missing = [k for k in ("visible_n", "out_of_view_n")
                   if summary.get(k) is None]
        row = {"label": "base", "report": base_report, "summary": summary,
               "note": ("" if why else ("report predates " + ", ".join(missing)
                                        if missing else ""))}
        if why:
            row["refused"] = why
        rows.append(row)
    elif base_report:
        # The control is the row the entire table is judged against, so its absence deserves
        # more noise than a checkpoint's. A missing checkpoint already says it is waiting;
        # this used to leave no row at all, and a table without its control reads as a table
        # that never needed one.
        rows.append({"label": "base", "report": None,
                     "note": "no report at %s: nothing was measured at this geometry for "
                             "the run to be compared against" % base_report})
    for step, path in discover(geom["out"], geom.get("steps")):
        report, failed = score(path, geom, limit, out_dirs, run)
        row = {"label": str(step), "path": path}
        if report is None:
            if failed:
                row["note"] = failed
            rows.append(row)
            continue
        with open(report, encoding="utf-8") as handle:
            after = json.load(handle)
        got, why = columns(after, geom)
        row["summary"] = after.get("summary") or {}
        if not why:
            # The geometry columns cannot see this one: a report scored without the
            # compressor has the window and the bank the run was trained at and is a
            # model nobody trained. Refused rather than averaged into the row above.
            why = compressor_mismatch(row["summary"], geom)
        if why:
            row["refused"] = why
        if base_rows is None:
            row["twin_why"] = "no base report was read, so there is nothing to pair with"
        else:
            twin, twin_why = paired_twin(base_rows, after.get("rows") or [])
            row["twin"] = twin
            if twin_why:
                row["twin_why"] = twin_why
        rows.append(row)
    return rows


def compressor_mismatch(summary, geom):
    """Why this report cannot be this run's own, on the compressor it was scored with."""
    want = int(geom.get("summary_tiles") or 0)
    if not want:
        return ""
    stated = summary.get("summary_tiles")
    if stated is None or int(stated) != want:
        return ("scored without the summarised carry this run carries (%s slots in the "
                "report, %d in the run)"
                % ("none" if stated is None else stated, want))
    return ""


def paired_twin(base_rows, rows):
    """Two reports over one draw, paired on the rows whose answer was out of view.

    The judgement's second column is "an out-of-view column no worse than the successor it
    replaces", and it was compared by eye between two printed percentages. That is item
    26a's mistake one layer up: a difference of totals cannot separate a stage that lost
    five rows from one that lost five and gained five, and both read the same in the table.
    Only the discordant rows carry information, so this counts them and hands the pair to
    the same exact test the hand computation used.

    Refused rather than approximated when the two are not over one draw. The question text
    is compared row by row because the reports carry no row id: position is the only key
    they share, and position is only a key while both drew the same rows in the same order.
    """
    if len(base_rows) != len(rows):
        return None, ("the reports cover %d and %d rows, so they are not over one draw"
                      % (len(base_rows), len(rows)))
    for i, (was, now) in enumerate(zip(base_rows, rows)):
        if was.get("want") != now.get("want"):
            return None, ("row %d asks a different question in each report, so the two "
                          "were not scored over the same draw" % (i + 1))
    pool = [(was, now) for was, now in zip(base_rows, rows)
            if out_of_view(was) and out_of_view(now)]
    gained = sum(1 for was, now in pool if now.get("exact") and not was.get("exact"))
    lost = sum(1 for was, now in pool if was.get("exact") and not now.get("exact"))
    return {"n": len(pool), "gained": gained, "lost": lost,
            "p": mc_nemar(gained, lost)}, ""


def render(rows, geom):
    """The curve, with refusals and gaps named in place rather than left to the reader."""
    print("\nreach curve at window %d on a %d-key bank%s%s\n"
          % (int(geom["window"]), int(geom["carry"]),
             ", %d summarised slots at rate %d" % (int(geom["summary_tiles"]),
                                                   int(geom["summary_rate"]))
             if int(geom.get("summary_tiles") or 0) else "",
             ", forwarded in %d-byte supertiles" % tile_for(geom)
             if tile_for(geom) else ""))
    print("judging on %s\n" % geom["val"])
    print("%-6s %7s %-24s %-24s %s"
          % ("step", "sliced", "in view (exact/n)", "not in view (exact/n)", "note"))
    for row in rows:
        s = row.get("summary") or {}
        if row.get("refused"):
            print("%-6s %7s %-24s %-24s refused: %s"
                  % (row["label"], "-", "-", "-", row["refused"][:56]))
        elif row.get("report") is None and "summary" not in row:
            print("%-6s %7s %-24s %-24s %s"
                  % (row["label"], "-", "-", "-", row.get("note") or "no report"))
        else:
            # A row can be judged at the run's own window and bank and still reach less of it,
            # which is precisely what the truncation control is. Sliced and in-view counts
            # alone invite reading two different spans as one table, so a row that reaches
            # less - or that is not a legal geometry at all - says so in its own note.
            note = row.get("note") or ""
            reach = s.get("reach")
            if reach is not None and (row.get("label") == "base"
                                      or s.get("legal") is False):
                head = "reaches %s" % reach
                if s.get("legal") is False and row.get("label") != "base":
                    # A base is a shorter-reach probe by construction: it carries
                    # fewer keys than the window, which is what a truncation control
                    # is, so calling it an illegal geometry tells the reader the
                    # control is broken when it is the control. The span it does
                    # reach is the fact the reader needs, and the run's own span is
                    # derivable from the header above. A row of the run's own that is
                    # illegal still says so, because that is a real defect.
                    head += ", not a legal geometry"
                note = head + (("; " + note) if note else "")
            twin = row.get("twin")
            if twin:
                # Spelled out rather than signed: "%+d/%+d" prints a lost row as +25,
                # which reads as a gain at a glance and is the kind of ambiguity a
                # verdict column cannot afford.
                head = ("out of view %d gained / %d lost of %d, p=%.2f"
                        % (twin["gained"], twin["lost"], twin["n"], twin["p"]))
                note = head + (("; " + note) if note else "")
            elif row.get("twin_why"):
                note = (("not paired: " + row["twin_why"])
                        + (("; " + note) if note else ""))
            print("%-6s %7s %-24s %-24s %s"
                  % (row["label"], s.get("sliced_n"),
                     cell(s.get("visible_exact_n"), s.get("visible_n")),
                     away_cell(s), note))
    note = empty_curve_note(geom)
    if note:
        print("  " + note)




def draw(a):
    record = record_for(a.tag, a.runlog)
    out = a.out or record.get("out") or ""
    if not out:
        raise SystemExit("no run to audit: pass --out, or a --tag that the log has a "
                         "record for")
    rows, why_rows = val_for(record, a.val)
    if why_rows:
        raise SystemExit("no rows to judge on: " + why_rows + "; pass --val")
    geom = {"out": out, "val": rows,
            "window": a.window or record.get("window") or 0,
            "carry": a.carry or record.get("carry") or 0,
            "tile": a.tile or record.get("tile") or 0,
            "steps": record.get("steps"),
            "sink": record.get("sink_tiles") or 0,
            "summary_tiles": a.summary_tiles if a.summary_tiles is not None
            else record.get("summary_tiles") or 0,
            "summary_rate": a.summary_rate if a.summary_rate is not None
            else record.get("summary_rate"),
            "copy_ngram": a.copy_ngram if a.copy_ngram is not None
            else record.get("copy_ngram") or 0,
            "pointer_head": record.get("pointer_head") or 0}
    if not geom["window"] or not geom["carry"]:
        raise SystemExit("no geometry: pass --window and --carry, or a --tag whose "
                         "record states them")
    rate, why = rate_for(geom)
    if why:
        raise SystemExit("no geometry: this run " + why
                         + "; pass --summary-rate, or fix the record")
    geom["decode"], note = decode_for(geom)
    if note:
        print("decode: repfill - this run %s" % note)
    for one in a.out_dir:
        os.makedirs(one, exist_ok=True)
    render(curve(geom, a.base_report, a.limit, a.out_dir, a.run), geom)
    return geom


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", dest="self_test", action="store_true")
    ap.add_argument("--tag", default="",
                    help="the run's ledger tag, where its geometry is read from")
    ap.add_argument("--out", default="",
                    help="the run's out path, when the log has no record for it")
    ap.add_argument("--val", default="",
                    help="the rung's own profile; defaults to the record's long pool")
    ap.add_argument("--base-report", default="",
                    help="the report of the checkpoint this run inherited, printed as "
                         "the first row")
    ap.add_argument("--window", type=int, default=0)
    ap.add_argument("--carry", type=int, default=0)
    ap.add_argument("--tile", type=int, default=0,
                    help="the forward unit, when the record has none; 0 keeps the "
                         "model own")
    ap.add_argument("--summary-tiles", type=int, dest="summary_tiles", default=None,
                    help="override the record; None means read it")
    ap.add_argument("--summary-rate", type=int, dest="summary_rate", default=None)
    ap.add_argument("--copy-ngram", type=int, dest="copy_ngram", default=None,
                    help="override the record's hardwired-bias width; None reads it")
    ap.add_argument("--limit", type=int, default=0,
                    help="rows to score, because re-prefilling a summarised model at "
                         "16,384 costs about half a minute a row")
    ap.add_argument("--out-dir", action="append", default=None,
                    help="where reports are written, and where an existing report for a "
                         "checkpoint is looked for. Repeat it to search several "
                         "directories, which is what a run needs when its early points were "
                         "scored into another one; new reports go to the first")
    ap.add_argument("--runlog", default=RUNLOG)
    ap.add_argument("--run", action="store_true",
                    help="score any checkpoint that has no report yet")
    ap.add_argument("--follow", type=int, default=0, metavar="SEC",
                    help="redraw every SEC seconds while the run is still writing "
                         "checkpoints")
    a = ap.parse_args()
    a.out_dir = a.out_dir or ["/tmp/reach"]
    if a.self_test:
        from reach_curve_test import self_test
        return self_test()
    if a.follow and not a.run:
        raise SystemExit("--follow needs --run: following a curve nothing scores "
                         "redraws the same gaps")
    if a.follow:
        while True:
            geom = draw(a)
            if os.path.exists(geom["out"]):
                print("\nthe run's final checkpoint is written; the curve is complete")
                return 0
            time.sleep(a.follow)
    draw(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())

