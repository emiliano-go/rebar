#!/usr/bin/env python3
"""Mine every capture verdict into a deduplicated, verified failure set.

The miner is the part of the loop that decides what a failure *is*. Three
choices matter:

* **Every verdict is mined, including unknown ones.** Capture's verdict list has
  grown before; filtering to a closed set would silently lose the newest kind of
  failure. ``accepted`` rows are kept too, marked ``is_failure: false``, because
  they are the before/after evidence for a repair.
* **Dedupe is on the normalised triple** ``(text, reason, verdict)`` plus the
  proposal digest. The same bad turn retried ten times is one lesson with ten
  provenance pointers, not ten lessons.
* **Raw text stays in the raw file.** Curated rows carry a template and a
  salted owner hash unless ``REBAR_LOOP_CONSENT=dataset`` says the deployment
  has consented to keep text. The row that a proposal learns from is the
  template; the raw text is there for a human to inspect the claim.

Usage:
    python training/loop_mine.py --root /var/tmp/rsi-loop-stage/root \
        --capture /path/capture.jsonl --splits /var/tmp/rsi-loop-stage/root/splits/epoch-1.json
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loop_schema import (  # noqa: E402
    SCHEMA_VERSION,
    digest,
    ensure_root,
    loop_root,
    normalise_text,
    now_iso,
    owner_hash,
    read_jsonl_safe,
    redact,
    skeleton,
    utc_day,
    validate_curated,
    validate_failure,
    write_json,
)
from loop_splits import assign_split, leak_check, manifest_train_rows, split_key  # noqa: E402
from loop_verify import load_backend, verify_rows  # noqa: E402


# ------------------------------------------------------------------ raw rows
def row_from_capture(row, path, line, salt=""):
    """One capture row -> one raw failure row with full provenance."""
    text = str(row.get("text") or "")
    reason = str(row.get("reason") or "")
    verdict = str(row.get("verdict") or "unknown")
    proposal = row.get("proposal")
    replay = row.get("replay")
    # The replay field is the deterministic checker's answer for this turn.
    # When it is a string it is the repaired text the checker reached, which
    # is the closest thing to an expected target a capture row carries.
    expected = row.get("expected") or row.get("target") or (
        replay if isinstance(replay, str) else "")
    clean, redacted = redact(text)
    out = {
        "schema": SCHEMA_VERSION,
        "id": "fail-" + digest([path, line, text, reason, verdict])[:16],
        "at": now_iso(row.get("ts")) if row.get("ts") else now_iso(),
        "text": clean,
        "expected": expected,
        "reason": reason,
        "verdict": verdict,
        "is_failure": verdict != "accepted",
        "proposal": proposal,
        "replay": replay,
        "owner": owner_hash(row.get("user"), salt),
        "source": {"path": path, "line": line, "ts": row.get("ts")},
        "text_norm": normalise_text(clean),
        "skeleton": skeleton(clean),
        "redacted": redacted,
    }
    return validate_failure(out)


def row_from_event(event):
    """An event carrying text in its payload (fixtures, verify rows) -> failure."""
    payload = event.get("payload") or {}
    text = payload.get("text")
    if text is None:
        return None
    clean, redacted = redact(str(text))
    out = {
        "schema": SCHEMA_VERSION,
        "id": "fail-" + digest([event.get("id"), text])[:16],
        "at": event.get("at") or now_iso(),
        "text": clean,
        "expected": payload.get("expected") or payload.get("target") or "",
        "reason": str(payload.get("reason") or ""),
        "verdict": str(payload.get("verdict") or event.get("kind") or "unknown"),
        "is_failure": event.get("kind") != "pass",
        "proposal": payload.get("proposal"),
        "replay": payload.get("replay"),
        "owner": event.get("owner"),
        "source": {"path": event.get("ref") or "event", "line": 0,
                   "event": event.get("id")},
        "text_norm": normalise_text(clean),
        "skeleton": skeleton(clean),
        "redacted": redacted,
    }
    return validate_failure(out)


def read_capture_failures(path, salt=""):
    rows, problems = read_jsonl_safe(path)
    out = []
    for line, row in enumerate(rows, 1):
        try:
            out.append(row_from_capture(row, path, line, salt))
        except Exception as exc:              # one bad row never stops the mine
            problems.append({"line": line, "error": str(exc)})
    return out, problems


# --------------------------------------------------------------------- dedupe
def mine(raw_rows):
    """Dedupe by normalised lesson; merge provenance; keep the earliest row.

    Returns rows sorted by ``(verdict, text_norm, reason)`` so two runs over the
    same input produce byte-identical output.
    """
    groups = {}
    for row in raw_rows:
        proposal = row.get("proposal")
        key = (row["text_norm"], row["reason"], row["verdict"],
               normalise_text(str(proposal)) if proposal is not None else "")
        if key not in groups:
            groups[key] = dict(row)
            groups[key]["duplicates"] = 0
            groups[key]["provenance"] = [row.get("source") or {}]
            continue
        kept = groups[key]
        kept["duplicates"] += 1
        source = row.get("source") or {}
        if len(kept["provenance"]) < 5 and source not in kept["provenance"]:
            kept["provenance"].append(source)
        # an accepted retry of a rejected row is the good outcome; remember it
        if row["verdict"] == "accepted":
            kept["later_accepted"] = True
    out = [groups[key] for key in sorted(groups)]
    for row in out:
        row["dedupe_key"] = digest([row["text_norm"], row["reason"],
                                    row["verdict"]])[:16]
    return out


# ------------------------------------------------------------------- curation
def curate(raw_rows, backend=None, root=None, epoch=1, consent=False,
           split_rows=None):
    """Verify, leak-check and split mined rows. Returns curated, quarantined.

    ``split_rows`` is the frozen training set, if an epoch exists. A row that
    overlaps it is quarantined, never re-split: leakage is a property of the
    data, not of the assignment.
    """
    verified, rejected = verify_rows(raw_rows, backend)
    quarantine = [{"stage": "replay", **row} for row in rejected]
    if split_rows is not None:
        leak = leak_check(verified, split_rows)
        leaked_ids = {hit["id"] for hit in leak["hits"]}
        kept = []
        for row in verified:
            if row.get("id") in leaked_ids:
                quarantine.append({"stage": "leakage", **row})
            else:
                kept.append(row)
        verified = kept
    else:
        leak = None

    curated = []
    for row in verified:
        expected = row.get("expected") or row.get("target") or ""
        template = skeleton(expected or row.get("text") or "")
        key = split_key({"text": row.get("text"), "expected": expected})
        out = {
            "schema": SCHEMA_VERSION,
            "id": "cur-" + digest([row.get("id"), key, epoch])[:16],
            "from": row.get("id"),
            "text": (expected or row.get("text")) if consent else template,
            "template": template,
            "split": assign_split(key),
            "split_key": key,
            "epoch": epoch,
            "verified_by": row.get("verified_by") or [],
            "replay_digest": (row.get("replay") or {}).get("digest"),
            "leak_check": {"train_rows": len(split_rows or []) if leak is not None else None,
                           "overlap": 0},
            "privacy": {
                "owner_hash": row.get("owner"),
                "redacted": row.get("redacted") or [],
                "consent": "dataset" if consent else "template-only",
            },
            "source": row.get("source") or {},
        }
        validate_curated(out)
        curated.append(out)
    return curated, quarantine, leak


def run(root, capture=None, splits=None, backend=None, epoch=1, consent=False,
        salt="", now=None):
    """One mining pass: raw -> dedupe -> verify/leak/split -> curated files."""
    root = ensure_root(root)
    raw_rows = []
    problems = []
    if capture:
        rows, problems = read_capture_failures(capture, salt)
        raw_rows.extend(rows)
    events_path = os.path.join(root, "events", utc_day(now) + ".jsonl")
    if os.path.exists(events_path):
        events, bad = read_jsonl_safe(events_path)
        problems.extend(bad)
        for event in events:
            row = row_from_event(event)
            if row is not None:
                raw_rows.append(row)
    mined = mine(raw_rows)

    split_rows = None
    if splits and os.path.exists(splits):
        from loop_splits import load_manifest
        manifest = load_manifest(splits)
        epoch = manifest["epoch"]
        split_rows = manifest_train_rows(root, epoch, exclude="heldout")
    curated, quarantine, leak = curate(mined, backend, root, epoch, consent,
                                       split_rows)

    day = utc_day(now)
    raw_path = os.path.join(root, "failures", "raw-%s.jsonl" % day)
    curated_path = os.path.join(root, "failures", "curated-%s.jsonl" % day)
    for path in (raw_path, curated_path):
        if os.path.exists(path):
            os.unlink(path)
    from loop_schema import append_jsonl
    append_jsonl(raw_path, mined)
    append_jsonl(curated_path, curated)
    quarantine_path = os.path.join(root, "quarantine", "mine-%s.jsonl" % day)
    if os.path.exists(quarantine_path):
        os.unlink(quarantine_path)
    append_jsonl(quarantine_path, quarantine)

    by_verdict = {}
    for row in mined:
        by_verdict[row["verdict"]] = by_verdict.get(row["verdict"], 0) + 1
    report = {
        "schema": SCHEMA_VERSION,
        "at": now_iso(now),
        "raw_capture_rows": len(raw_rows),
        "mined": len(mined),
        "by_verdict": by_verdict,
        "curated": len(curated),
        "quarantined": len(quarantine),
        "leak": leak,
        "problems": problems,
        "paths": {"raw": raw_path, "curated": curated_path,
                  "quarantine": quarantine_path},
    }
    write_json(os.path.join(root, "reports", "mine-%s.json" % day), report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="")
    ap.add_argument("--capture", default=os.environ.get("REBAR_CAPTURE", ""))
    ap.add_argument("--splits", default="")
    ap.add_argument("--backend", default="")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--consent", action="store_true",
                    default=os.environ.get("REBAR_LOOP_CONSENT") == "dataset")
    ap.add_argument("--salt", default=os.environ.get("REBAR_LOOP_SALT", ""))
    args = ap.parse_args(argv)
    backend, error = load_backend(args.backend)
    if error:
        print(json.dumps({"error": error}))
        return 2
    report = run(args.root or loop_root(), args.capture, args.splits, backend,
                 args.epoch, args.consent, args.salt)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
