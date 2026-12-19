#!/usr/bin/env python3
"""Frozen split manifests and the leakage check for the offline RSI loop.

Three rules make an offline self-improvement loop honest, and all live here:

1. **A template belongs to exactly one split.** Rows are grouped by their
   skeleton key before assignment, so a paraphrase of a held-out command can
   never appear in the dev set that proposals are built from. Assignment is
   ``sha256(skeleton) mod 5``: 0-2 dev, 3 heldout, 4 canary.
2. **A tenant is never another tenant's training set.** The split key carries
   the owner hash, so two people's identical phrasing is two groups, not one;
   ``manifest_train_rows(owner=...)`` returns one owner's rows only, and the
   leakage check refuses a candidate that mixes owners instead of quietly
   scoring one person against another's data.
3. **An epoch is write-once.** ``freeze`` refuses to overwrite an existing
   manifest. Rerunning it is not a no-op to be tolerated: a changed manifest
   is a changed evaluation, and the gate record that cites the old hash would
   silently stop meaning anything.

The leakage check reuses ``training/holdout_audit.py``'s ``text_key`` and
``skeleton_key`` so the loop and the existing eval tooling agree on what
"same row" means.
"""

import argparse
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loop_schema import (  # noqa: E402
    SCHEMA_VERSION,
    SPLITS,
    digest,
    ensure_root,
    loop_root,
    now_iso,
    owner_key,
    read_json,
    row_owner,
    skeleton,
    validate_manifest,
    write_json,
)

try:                                    # the same normalisation the evals use
    from holdout_audit import skeleton_key, text_key
except ImportError:                     # pragma: no cover - run from elsewhere
    from training.holdout_audit import skeleton_key, text_key

SPLIT_BUCKETS = {0: "dev", 1: "dev", 2: "dev", 3: "heldout", 4: "canary"}
DEFAULT_POLICY = "skeleton-sha256-mod-5: 0-2 dev, 3 heldout, 4 canary"


def split_key(row):
    """The grouping key: the command template *within one owner*.

    The owner is part of the key on purpose. Splitting on the template alone
    would put the same phrasing from two people in one bucket, and a proposal
    trained on one person's dev rows would then be evaluated on the other's
    held-out row - the exact cross-tenant leak the loop must never have.
    """
    target = row.get("expected") or row.get("target") or ""
    if target:
        base = skeleton_key(target) or skeleton(target)
    else:
        base = skeleton(row.get("text") or "")
    return "skeleton:" + base + "|owner:" + owner_key(row_owner(row))


def assign_split(key):
    bucket = int(digest(key), 16) % 5
    return SPLIT_BUCKETS[bucket]


def freeze(rows, epoch, root, policy=DEFAULT_POLICY, now=None):
    """Write ``splits/epoch-<n>.json`` and one JSONL per split, once.

    ``rows`` only needs an id and a text/expected field. The manifest records
    counts and a SHA-256 per split so a later reader can prove the files it
    loaded are the files that were frozen.
    """
    if not isinstance(epoch, int) or epoch < 1:
        raise ValueError("epoch must be a positive int")
    root = ensure_root(root)
    folder = os.path.join(root, "splits", "epoch-%d" % epoch)
    manifest_path = os.path.join(root, "splits", "epoch-%d.json" % epoch)
    if os.path.exists(manifest_path):
        raise FileExistsError("split manifest already frozen: %s" % manifest_path)

    grouped = {}
    for row in rows:
        key = split_key(row)
        grouped.setdefault(key, assign_split(key))
    buckets = {name: [] for name in SPLITS}
    for index, row in enumerate(rows):
        name = grouped[split_key(row)]
        buckets[name].append({
            "id": row.get("id") or "row-%d" % index,
            "owner": owner_key(row_owner(row)),
            "split_key": split_key(row),
            "text_key": text_key(row.get("text") or ""),
            "skeleton_key": skeleton_key(
                row.get("expected") or row.get("target") or row.get("text") or ""),
        })

    os.makedirs(os.path.dirname(folder), exist_ok=True)
    # Stage the rows beside the epoch and rename once they are all written:
    # a crash between two split files must not leave half an epoch that the
    # retry then refuses to touch.
    staging = folder + ".staging-%d" % os.getpid()
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    hashes = {}
    counts = {}
    for name in SPLITS:
        path = os.path.join(staging, name + ".jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            for row in buckets[name]:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        hashes[name] = digest([row["id"] for row in buckets[name]])
        counts[name] = len(buckets[name])

    manifest = {
        "schema": SCHEMA_VERSION,
        "epoch": epoch,
        "created": now_iso(now),
        "policy": policy,
        "rows": counts,
        "sha256": hashes,
        "frozen_at": now_iso(now),
        "retired_at": None,
    }
    validate_manifest(manifest)
    # The manifest is the write-once marker, checked at the top. An epoch
    # folder without one is crash residue: the rows only mean something
    # together with the manifest, and refusing to rebuild them used to wedge
    # the epoch forever (every retry raised FileExistsError on dev.jsonl).
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.rename(staging, folder)
    write_json(manifest_path, manifest)
    return manifest_path, manifest


def load_manifest(path):
    return validate_manifest(read_json(path))


def load_split_rows(root, epoch):
    rows = {}
    for name in SPLITS:
        path = os.path.join(root, "splits", "epoch-%d" % epoch,
                            name + ".jsonl")
        rows[name] = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                rows[name] = [json.loads(line) for line in handle if line.strip()]
    return rows


def leak_check(rows, train_rows):
    """Count rows whose text or template already appears in a training set.

    ``train_rows`` are the rows a proposal is allowed to learn from (every
    split except the one being evaluated). A hit on either the exact text key
    or the three-token skeleton key voids the candidate: the second catches a
    paraphrase the first cannot.
    """
    owners = {owner_key(row_owner(row)) for row in rows}
    if len(owners) > 1:
        raise ValueError(
            "leak_check got rows from %d owners (%s): a candidate is one "
            "tenant's" % (len(owners), ", ".join(sorted(
                str(owner) for owner in owners))))
    owner = owner_key(owners.pop() if owners else None)
    # Only the same tenant's rows can leak into this candidate. Another
    # owner's identical template is not this tenant's training data.
    train_rows = [row for row in train_rows
                  if isinstance(row, dict)
                  and owner_key(row_owner(row)) == owner]

    def row_text(row):
        return row.get("text_key") or text_key(row.get("text") or "")

    def row_expected(row):
        return text_key(row.get("expected") or row.get("target") or "")

    def row_skeleton(row):
        return row.get("skeleton_key") or skeleton_key(
            row.get("expected") or row.get("target") or row.get("text") or "")

    texts = {row_text(row) for row in train_rows}
    targets = {row_expected(row) for row in train_rows if row_expected(row)}
    skeletons = {row_skeleton(row) for row in train_rows if row_skeleton(row)}
    hits = []
    for row in rows:
        text = row_text(row)
        expected = row_expected(row)
        skel = row_skeleton(row)
        kinds = []
        if text and text in texts:
            kinds.append("text")
        if expected and expected in targets:
            kinds.append("target")
        if skel and skel in skeletons:
            kinds.append("skeleton")
        if kinds:
            hits.append({"id": row.get("id"), "kinds": kinds,
                         "text_key": text, "skeleton_key": skel})
    return {
        "total": len(rows),
        "train_total": len(train_rows),
        "text_overlap": sum(1 for hit in hits if "text" in hit["kinds"]),
        "target_overlap": sum(1 for hit in hits if "target" in hit["kinds"]),
        "skeleton_overlap": sum(1 for hit in hits if "skeleton" in hit["kinds"]),
        "leaked": len(hits),
        "hits": hits[:50],
    }


def manifest_train_rows(root, epoch, exclude="heldout", owner=None):
    """Rows from every frozen split except the one being evaluated.

    ``owner`` narrows the result to one tenant's rows. A caller that trains on
    the result must pass it: the unfiltered list is every tenant's data, and a
    proposal that learns from it is the cross-user training the loop forbids.
    """
    rows = load_split_rows(root, epoch)
    out = []
    for name in SPLITS:
        if name != exclude:
            for row in rows.get(name) or []:
                if owner is not None and owner_key(row_owner(row)) != owner_key(owner):
                    continue
                out.append(row)
    return out


def manifest_owners(root, epoch):
    """Owner handle -> row count across the frozen splits, for the report."""
    counts = {}
    for rows in load_split_rows(root, epoch).values():
        for row in rows:
            key = owner_key(row_owner(row))
            counts[key] = counts.get(key, 0) + 1
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--rows", required=True,
                    help="JSONL of candidate rows (id, text, expected)")
    ap.add_argument("--freeze", action="store_true",
                    help="freeze --rows as the epoch manifest")
    ap.add_argument("--leak", action="store_true",
                    help="check --rows against the frozen training splits")
    ap.add_argument("--exclude", default="heldout", choices=list(SPLITS))
    args = ap.parse_args(argv)

    root = args.root or loop_root()
    rows = []
    with open(args.rows, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    report = {"rows": len(rows)}
    code = 0
    if args.freeze:
        path, manifest = freeze(rows, args.epoch, root)
        report["manifest"] = path
        report["counts"] = manifest["rows"]
        report["sha256"] = manifest["sha256"]
    if args.leak:
        train = manifest_train_rows(root, args.epoch, args.exclude)
        result = leak_check(rows, train)
        report["leak"] = result
        code = 1 if result["leaked"] else 0
    print(json.dumps(report, indent=1, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
