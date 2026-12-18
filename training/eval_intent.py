"""Score a checkpoint the way the product is scored, not the way it trains.

Running S1 exposed this gap. The trainer's only accuracy figure was a
thirty-example greedy decode whose prompt and comparison were private to the
training loop, and `eval_intent.py`, which the trainer's docstring credited with
the real measurement, did not exist. A rung whose accuracy is a proxy cannot
judge a window, so a checkpoint is now scored on three counts at once:

  exact   the cold greedy decode, compared with the product's own `normalise`
          (the function `eval_long.py` imports too), so a number here and a
          number from the long-document harness mean the same thing;
  copy    the argmax taken through the target's own bytes, which separates a
          model that cannot begin a command from one that cannot copy it - the
          two failures look identical in `exact` and need different fixes;
  repair  the corpus split into rows whose text already normalises to the target
          and rows that must be rewritten, because an average over a corpus that
          is mostly already-canonical flatters a model that has learned nothing.

The production checkpoint and a training rung share a format, so the served skill
and the rung the ladder is climbing are measured by the same code:

    python eval_intent.py --ckpt /data/ornith-byte/rebar8_intent_v3d.pt

That is the reference S2 must not regress, and `--limit 0` scores every row.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch  # noqa: E402

import train_intent as trainer  # noqa: E402
import ledger  # noqa: E402
from text_norm import normalise  # noqa: E402
import holdout_audit as HA  # noqa: E402

EOT = trainer.EOT
TOOL_PREFIX = trainer.TOOL_PREFIX


def configure_torch_threads():
    """Keep the batch-1 byte loop off the large thread pool.

    A greedy decode is a chain of tiny matvecs; the default pool spends more
    synchronising than computing, and on this CPU measured ~1s per row with one
    thread against minutes with the full pool. `REBAR_EVAL_THREADS` overrides
    the default for machines where a wider pool is genuinely faster.
    """
    try:
        want = int(os.environ.get("REBAR_EVAL_THREADS", "1") or 1)
    except (TypeError, ValueError):
        want = 1
    try:
        torch.set_num_threads(max(1, want))
    except Exception:
        pass


def rows_of(path, limit):
    """Read the validation rows, at most `limit` of them, zero meaning all."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def asks_for_repair(row):
    """Whether the text already says what the target says."""
    return normalise(row.get("text")) != normalise(row.get("target"))


def is_abstention(row):
    """Whether the correct answer is to name no tool at all.

    The audit set is two tasks rather than one, and `exact` blends them: a row whose
    target is `none` is exact when the model also says `none`, and `answered` is false
    for that same row, so a single headline mixes correct abstention with correct
    commands - about eleven points of the first and nine of the second on the 300-row
    set (§2.37). The rate over the rows that expect a command is the served skill this
    run's bar is about, and unlike a rate among answered rows it cannot move just
    because the model chose to say nothing.
    """
    return (row.get("want") or "").strip().lower() in ("none", "")


def gold_values(row):
    """Normalized slot values recorded on the row and present in its target."""
    values = row.get("values")
    if not values:
        one = row.get("value")
        values = [one] if one else []
    want = normalise(row.get("target"))
    out = []
    for value in values:
        nv = normalise(str(value))
        if nv and nv in want:
            out.append(nv)
    return out


def decode(model, text, dev, max_new, pidx=None):
    """The served shape: EOT, the text, the tool prefix, then greedy bytes."""
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            ids = torch.tensor([prompt + out], device=dev, dtype=torch.long)
            logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
            nxt = int(logits[0, -1].argmax())
            if nxt == EOT or nxt == 10 or nxt >= 256:
                break
            out.append(nxt)
    return bytes(out).decode("utf-8", "replace")


def through_target(model, text, target, dev, pidx=None):
    """Argmax at every target position with the true prefix in front of it.

    Returns (bytes right, bytes scored, whole target right). If the bytes are
    right but the whole is not, the failure is one position; if the bytes are
    wrong too, the model has not learned the mapping.
    """
    prompt = [EOT] + list(bytes(text, "utf-8")) + list(TOOL_PREFIX)
    want = list(bytes(target, "utf-8"))
    if not want:
        return 0, 0, 0
    ids = torch.tensor([prompt + want[:-1]], device=dev, dtype=torch.long)
    with torch.no_grad():
        logits, _ = model(ids, ids_cpu=ids.cpu(), persistent_index=pidx)
    start = len(prompt) - 1
    preds = logits[0, start:start + len(want)].argmax(-1).tolist()
    hits = sum(1 for got, target_byte in zip(preds, want) if got == target_byte)
    return hits, len(want), int(hits == len(want))


def rate(subset, key):
    """A percentage, or None when there is nothing to divide by."""
    if not subset:
        return None
    return round(100.0 * sum(1 for row in subset if row[key]) / len(subset), 1)


def report_path(tag, out, runlog):
    """Where the per-row report goes when no path was given.

    The runlog drops `detail` so that a row stays small, and a paired comparison
    needs it, so a tagged run that writes no report leaves behind a measurement
    nothing can be compared against afterwards - which is what happened to the
    first two audits of the 8,192-byte run, measured without `--out` and therefore
    unpairable. Deriving the path from the runlog's own directory keeps the detail
    beside the rows it belongs to instead of inventing a second convention: a
    runlog at `xctx/runs.jsonl` files its reports under `xctx/eval/<tag>.json`.

    An explicit `--out` always wins. A run with neither a tag nor a path writes no
    report, because there is no name to file it under, and one with no runlog
    writes none either, so switching logging off cannot scatter reports into
    whatever directory the caller happened to be in.
    """
    if out:
        return out
    if not tag or not runlog:
        return ""
    return os.path.join(os.path.dirname(runlog), "eval", tag + ".json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/data/ornith-byte/rebar8_intent_v3d.pt",
                    help="the checkpoint to score; the default is what production"
                         " serves, which is the reference a stage must not regress")
    ap.add_argument("--val", default="/data/ornith-byte/intent/val.jsonl")
    ap.add_argument("--train", default="",
                    help="optional training JSONL: score only val rows whose "
                         "source text has no normalized overlap with it, so a "
                         "headline does not mix training recall with generalization")
    ap.add_argument("--limit", type=int, default=200,
                    help="rows to score; 0 scores every row")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--think-mode", default="off", dest="think_mode",
                    choices=["off", "naive", "damped", "damped_layer", "loop"],
                    help="apply a thinking mode while scoring intent")
    ap.add_argument("--think-steps", type=int, default=1, dest="think_steps",
                    help="K passes for the selected thinking mode")
    ap.add_argument("--out", default="",
                    help="write the per-row report here; with a --tag and no path "
                         "it goes to <runlog dir>/eval/<tag>.json, because the "
                         "runlog drops the detail a paired comparison needs")
    ap.add_argument("--runlog", default="/data/ornith-byte/xctx/runs.jsonl")
    ap.add_argument("--tag", default="")
    ap.add_argument("--tile", type=int, default=0,
                    help="the forward's own unit; 0 keeps the checkpoint's. A "
                         "supertile is the same arithmetic over a wider visible "
                         "prefix, so raising it is a model change rather than a "
                         "speed knob and has to be measured against the skill "
                         "it could spend (plan sections 2.22 and 10 item 20)")
    ap.add_argument("--window", type=int, default=0,
                    help="the reach to score at; 0 keeps the checkpoint's. A skill "
                         "question is about the window production serves, so a "
                         "checkpoint trained at a wider window must be scored at the "
                         "served one or the comparison is against a different model "
                         "rather than a different recipe (plan section 2.28)")
    ap.add_argument("--carry", type=int, default=0,
                    help="keys carried into the window; 0 follows --window")
    ap.add_argument("--min-exact", type=float, default=None,
                    help="exit non-zero when exact match is below this. The "
                         "short-command column is what a stage must not spend, "
                         "so it needs to be a command that can fail rather than "
                         "a sentence in a plan")
    a = ap.parse_args()

    if a.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = a.device

    configure_torch_threads()
    started = time.time()
    model, ck, _kw, pidx = trainer.load_model(a.ckpt, dev, pointer_head=None,
                                             copy_ngram=None)
    if a.think_steps < 1:
        ap.error("--think-steps must be >= 1, got %d" % a.think_steps)
    if a.think_mode != "off":
        model.think_mode = a.think_mode
        model.think_steps = a.think_steps
        if a.think_mode == "naive":
            model.n_passes = a.think_steps
        print("think   %s:%d" % (a.think_mode, a.think_steps), flush=True)
    if a.tile:
        model.tile = a.tile
    # A checkpoint records the geometry it was trained at, so scoring reads it back
    # rather than accepting whatever the loader constructs. Before this, every
    # checkpoint was silently scored at 128 bytes whatever it had trained at, and an
    # eight-thousand-byte run would have been described as a 128-byte model by every
    # instrument pointed at it. --window still pins the served geometry on purpose,
    # and the line below says which of the two was used.
    saved = ck.get("arm_kw") or {}
    window = a.window or int(saved.get("window") or 0)
    if window:
        trainer.set_geometry(model, window,
                             a.carry or int(saved.get("carry") or 0) or window)
    print("tile    %d" % model.tile, flush=True)
    print("window  %d, carry %d%s"
          % (model.window, model.win_kv,
             "" if a.window else " (from the checkpoint)"), flush=True)
    excluded_overlap = 0
    if a.train:
        all_rows = rows_of(a.val, 0)
        train_rows = HA.load_rows(a.train)
        rows = HA.clean_rows(all_rows, train_rows)
        excluded_overlap = len(all_rows) - len(rows)
        if a.limit:
            rows = rows[:a.limit]
        print("clean split: excluded %d overlapping row(s) against %s"
              % (excluded_overlap, a.train), flush=True)
    else:
        rows = rows_of(a.val, a.limit)
    # The row set travels with the number, because a percentage whose rows are only
    # described by a command line is a percentage nobody can re-check later.
    rows_sha = trainer.rows_digest(rows)
    results = []
    for index, row in enumerate(rows):
        want = normalise(row.get("target"))
        raw = decode(model, row.get("text", ""), dev, a.max_new, pidx)
        got = normalise(raw)
        byte_hits, byte_total, whole = through_target(
            model, row.get("text", ""), row.get("target", ""), dev, pidx)
        values = gold_values(row)
        value_total = len(values)
        value_copied = sum(1 for value in values if value in got)
        results.append({
            "text": row.get("text", ""),
            "want": want,
            "got": got,
            "exact": bool(want) and want == got,
            # `exact` is a hit after normalise has rewritten the decode, so a row
            # can be exact while the bytes the model chose were not the target's.
            # Kept per row so a report can say how much of the score the
            # normaliser carried rather than letting the two look like one number.
            "exact_raw": bool(want) and raw == row.get("target"),
            "answered": bool(got) and got != "none",
            "repair": asks_for_repair(row),
            "copy_byte": None if not byte_total
            else round(100.0 * byte_hits / byte_total, 1),
            "copy_whole": bool(whole),
            "value_total": value_total,
            "value_copied": value_copied,
        })
        if (index + 1) % 25 == 0:
            print("  %d/%d" % (index + 1, len(rows)), flush=True)

    repair = [row for row in results if row["repair"]]
    clean = [row for row in results if not row["repair"]]
    abstain = [row for row in results if is_abstention(row)]
    command = [row for row in results if not is_abstention(row)]
    bytes_scored = [row["copy_byte"] for row in results
                    if row["copy_byte"] is not None]
    value_total = sum(row["value_total"] for row in results)
    value_copied = sum(row["value_copied"] for row in results)
    digest = trainer.weights_sha256(model)
    exact_n = sum(1 for row in results if row["exact"])
    exact_raw_n = sum(1 for row in results if row["exact_raw"])
    rescued_n = sum(1 for row in results if row["exact"] and not row["exact_raw"])
    report = {
        "ckpt": a.ckpt,
        "steps": int(ck.get("steps") or 0),
        "weights_sha256": digest,
        "device": dev,
        "tile": int(model.tile),
        # The geometry a number was produced under is part of the number. A
        # checkpoint written before the geometry fix records the window it was
        # loaded with rather than the one it was trained at, so an audit that cannot
        # say which window it ran under cannot be checked against the run it is
        # auditing - the argument rows_sha makes about rows, applied to the recipe.
        "window": int(getattr(model, "window", 0) or 0),
        "carry": int(getattr(model, "win_kv", 0) or 0),
        "think_mode": a.think_mode,
        "think_steps": a.think_steps,
        "rows": len(results),
        "rows_sha": rows_sha,
        "train": a.train or None,
        "excluded_overlap": excluded_overlap,
        "exact_pct": rate(results, "exact"),
        "exact_n": exact_n,
        "exact_raw_pct": rate(results, "exact_raw"),
        "exact_raw_n": exact_raw_n,
        # Hits that only exist because normalise rewrote the decode. A model
        # scored on exact alone cannot be told apart from one whose bytes were
        # right, and the difference is the whole subject of the copy metric.
        "exact_rescued_n": rescued_n,
        "answered_pct": rate(results, "answered"),
        "repair_n": len(repair),
        "repair_exact_pct": rate(repair, "exact"),
        "clean_n": len(clean),
        "clean_exact_pct": rate(clean, "exact"),
        # Kept apart because they are different tasks, and because `exact / answered`
        # divides by a set that excludes some of the rows its numerator counts.
        "abstain_n": len(abstain),
        "abstain_exact_pct": rate(abstain, "exact"),
        "command_n": len(command),
        "command_exact_pct": rate(command, "exact"),
        "copy_byte_pct": round(sum(bytes_scored) / len(bytes_scored), 1)
        if bytes_scored else None,
        "copy_whole_pct": rate(results, "copy_whole"),
        "value_total": value_total,
        "value_copied": value_copied,
        "value_copy_pct":
            round(100.0 * value_copied / value_total, 1) if value_total else None,
        "seconds": round(time.time() - started, 1),
        "detail": results,
    }

    print("ckpt    %s (steps %d, weights %s)"
          % (os.path.basename(a.ckpt), report["steps"], digest[:16]))
    # `rows_sha` names the question, `weights` names the answer: two checkpoints
    # sharing a row set used to print one digest and read as the same model.
    print("rows    %d, rows_digest %s, weights %s, device %s, %.1fs"
          % (len(results), rows_sha[:16], digest[:16], dev, report["seconds"]))
    print("exact   %5.1f%%   answered %5.1f%%   raw %5.1f%% (%d of %d hits "
          "needed normalise)"
          % (report["exact_pct"] or 0.0, report["answered_pct"] or 0.0,
             report["exact_raw_pct"] or 0.0, rescued_n, exact_n))
    print("repair  n=%-4d exact %5.1f%%   (text had to be rewritten)"
          % (report["repair_n"], report["repair_exact_pct"] or 0.0))
    print("clean   n=%-4d exact %5.1f%%   (text already said it)"
          % (report["clean_n"], report["clean_exact_pct"] or 0.0))
    print("split   command %5.1f%% of %-4d   abstain %5.1f%% of %d"
          % (report["command_exact_pct"] or 0.0, report["command_n"],
             report["abstain_exact_pct"] or 0.0, report["abstain_n"]))
    print("copy    byte %5.1f%%   whole %5.1f%%"
          % (report["copy_byte_pct"] or 0.0, report["copy_whole_pct"] or 0.0))
    if value_total:
        print("values  %d/%d copied (%.1f%%)"
              % (value_copied, value_total, report["value_copy_pct"] or 0.0))

    out = report_path(a.tag, a.out, a.runlog)
    if out:
        if os.path.dirname(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as handle:
            json.dump(report, handle)
        print("wrote %s" % out)

    if a.runlog:
        record = dict(report)
        record.pop("detail")
        record["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        record["kind"] = "eval"
        record["tag"] = a.tag or ("eval-" + os.path.basename(a.ckpt))
        record["val"] = a.val
        ledger.append(record, a.runlog)
        print("recorded %s" % record["tag"])

    verdict = 0 if results else 1
    if a.min_exact is not None and (report.get("exact_pct") or 0.0) < a.min_exact:
        print("GATE-FAILED exact %.1f%% is below the %.1f%% this stage must hold"
              % (report.get("exact_pct") or 0.0, a.min_exact))
        verdict = 1
    print("EVAL-INTENT-OK" if results else "EVAL-INTENT-EMPTY")
    return verdict


if __name__ == "__main__":
    raise SystemExit(main())
