"""Run records: the ledger row every run writes, start and end alike.

Split out of train_intent so the trainer file stays under the size cap;
train_intent imports these back, so `train_intent.run_record` paths used
by audits and suites are unchanged.
"""
import hashlib
import json
import os
import time


def rows_digest(rows):
    """A short fingerprint of the exact rows a number was measured on.

    Two runs can agree on a percentage while disagreeing about the corpus behind it,
    and this program has already been fooled by that once: a score measured over rows
    whose text already normalised is not comparable with one measured over rows that
    had to be rewritten (plan section 2.18). The val file and a limit do pin the row
    set, but the pinning then lives only in the command line a person happened to type.
    The digest travels with the number instead, so a later reader checks the row set
    rather than trusting it.

    Rows are hashed as sorted JSON, so key order in the source file cannot change the
    fingerprint, and the digest is short enough to print on the same line as the count.
    """
    joined = "\n".join(json.dumps(row, sort_keys=True) for row in rows)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]



def run_record(a, model, carry, dev, long_rows, kind, base=(None, None),
               measured=None):
    """One row about a run, at the moment it starts or the moment it ends.

    A run that records itself only when it finishes is invisible to every tool that
    would audit it while it runs, and the S-stage job is five hours long: it had no row
    in the log at all until its last step, so `skill_curve` - which reads a run's target
    from this log rather than guessing it - could not draw a curve for the run it was
    written to watch, and the standing instruction to read the tail of the log could not
    see the job that mattered. So there are two events and one shape: `kind` says which
    one this is, and every key the end row fills in is present and None on the start row,
    so a reader cannot crash on a live run and cannot mistake an unfinished one for a
    finished one. The end record stays the authority on how the run went; the start
    record says what it was asked for, while that is still all there is to say. The
    field is `kind` and not a second name for the same idea: the evals, the gates and the
    copy-ceiling rows have said `kind` since they existed, so a training row that said
    `event` was invisible to every reader asking the one question a log is read for.
    """
    done = measured or {}
    return {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "kind": kind,
        "tag": a.tag or os.path.splitext(os.path.basename(a.out))[0],
        "out": a.out,
        "base": a.ckpt,
        "data": a.data,
        "steps": a.steps,
        "batch": a.batch,
        "seq": a.seq,
        "lr": a.lr,
        "seed": a.seed,
        "window": a.window,
        "carry": carry,
        # The forward's unit and the graph boundary are part of the recipe, not of the
        # machine: a supertile is 4.6x faster and a model change past the window, and a
        # chunk is loss-neutral. A report that does not name them cannot be compared
        # with one that does (item 21).
        "tile": int(getattr(model, "tile", 0)),
        # A sink is part of the recipe the same way the tile is: two runs that
        # differ on it are not comparable, and the join is where reach lives.
        "sink_tiles": int(getattr(model, "sink_tiles", 0) or 0),
        # Summarised carry is the join's other half and is named for the same
        # reason: two runs that differ on it are not comparable, and the loss
        # that trains the summaries is only judgeable against the untrained
        # control it replaces, so the recipe has to say which one ran.
        "summary_tiles": int(getattr(model, "summary_tiles", 0) or 0),
        # The term is part of the objective, so a record that omits it describes a
        # different optimisation problem than the one that ran.
        "recon_weight": float(getattr(model, "recon_weight", 0.0) or 0.0),
        "summary_rate": int(getattr(model, "summary_rate", 2) or 2),
        "summary_rates": [int(r) for r in (getattr(model, "summary_rates", []) or [])],
        "copy_ngram": int(getattr(model, "copy_ngram", 0) or 0),
        "pointer_head": int(getattr(model, "pointer_head", 0) or 0),
        "ptr_lr": float(getattr(model, "ptr_lr", 0.0) or 0.0),
        "ptr_aux_weight": float(getattr(a, "ptr_aux_weight", 0.0) or 0.0),
        "ptr_only_steps": int(getattr(a, "ptr_only_steps", 0) or 0),
        "grad_ckpt": bool(getattr(model, "grad_ckpt", False)),
        "summary_ramp": int(getattr(model, "summary_ramp", 0) or 0),
        "chunk": a.chunk,
        "long": a.long or None,
        "long_share": a.long_share if a.long else None,
        "long_rows": len(long_rows),
        # Named for the same reason the loss is named below: a stage judged on reading
        # has to say whether it was asked for the value or for the whole command, or two
        # runs cannot be compared at all.
        "long_values_only": bool(a.value_only) if a.long else None,
        # Named because the first long run averaged its loss over scored positions,
        # which gave the document path about three per cent of the gradient; a record
        # that cannot tell the two apart cannot explain a failure or a success.
        "loss": "per-sample" if long_rows else "positions",
        "device": dev,
        "deterministic": bool(a.deterministic),
        "val_every": a.val_every,
        # The cadence belongs in the recipe because it decides what a judgement of this
        # run can consist of: without it the curve is a point, and a crashed run leaves
        # nothing at all. It was invisible here until the 16,384 stage turned out to be
        # that case, and a reader of the record had no way to see it coming.
        "save_every": int(getattr(a, "save_every", 0) or 0),
        # Which parameters this run started from initialisation rather than from its base
        # checkpoint. A successor's new mechanism is exactly that case - the 16,384 stage's
        # compressor began cold against an 8,192 checkpoint that has none - and a reader who
        # cannot see it will read a plateau in the reconstruction column as a mechanism that
        # failed rather than as one that started from nothing.
        "cold_params": list(getattr(model, "cold_params", []) or []),
        "base_val_ce": None if a.no_val else round(float(base[0]), 4),
        "base_val_exact": None if a.no_val else round(float(base[1]), 4),
        # The peak belongs beside the tile and the chunk, not instead of them: a recipe
        # that fits an 8 GB card is a claim about the machine, and a record without it
        # leaves the next reader guessing which term bound.
        "peak_gb": done.get("peak_gb"),
        "seconds": done.get("seconds"),
        "last_loss": done.get("last_loss"),
        "val_ce": done.get("val_ce"),
        "val_exact": done.get("val_exact"),
        "weights_sha256": done.get("weights_sha256"),
    }
