#!/usr/bin/env python3
"""Turn curated failures into one bounded, single-tenant candidate proposal.

This is the stage between consolidation and spending compute. It reads what
the night curated, groups it by owner, and writes a proposal only when the
owner has both training rows and a frozen held-out row to be judged on. A
proposal is a *claim about what to try*, not a decision:

    {id, owner, kind, worker, dataset, split, base, baseline, budget, policy}

Three properties are deliberate.

**One tenant per proposal.** The dataset digest covers one owner's rows; a
proposal that pooled two people would train a model on both. The owner is part
of the proposal id, so two owners never collide on one file.

**One in flight per owner.** A proposal that has not been decided yet blocks
another one for the same owner: a loop that proposes every tick while nothing
is promoted spends a budget to produce duplicates. The promote stage clears it
by writing a decision.

**Write-once.** The id is derived from the content (epoch, owner, dataset,
worker, base artifact), so the same inputs produce the same file and the
second write is a no-op instead of a new candidate.

Usage:
    python training/loop_propose.py --root "$REBAR_LOOP_ROOT" \
        --baseline baselines/default.json --worker training.loop_workers:fixture_worker
"""

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from loop_schema import (  # noqa: E402
    SCHEMA_VERSION,
    SPLITS,
    append_jsonl,
    digest,
    ensure_root,
    loop_root,
    now_iso,
    owner_key,
    read_json,
    read_jsonl_safe,
    utc_day,
    validate_proposal,
    write_json,
)
from loop_splits import load_manifest, load_split_rows  # noqa: E402

DEFAULT_WORKER = "training.loop_workers:semantic_head_worker"
LINEAGE_PATH = os.path.join("reports", "lineage.jsonl")
ALERT_PATH = os.path.join("reports", "alerts.jsonl")


def alert(root, severity, kind, message, proposal=None):
    """Append one alert row. Alerts are evidence, never a control path."""
    row = {"schema": SCHEMA_VERSION, "at": now_iso(), "severity": severity,
           "kind": kind, "message": message}
    if proposal:
        row["proposal"] = proposal
    append_jsonl(os.path.join(root, ALERT_PATH), [row])
    hook = (os.environ.get("REBAR_LOOP_ALERT_HOOK") or "").strip()
    if hook:
        try:
            from loop_verify import load_backend
            fn, error = load_backend(hook)
            if fn is not None:
                fn(row)
        except Exception:            # an alert hook never breaks the loop
            pass
    return row


def curated_rows(root, day=None, owner=None):
    """Curated rows for one day (or every day), optionally one owner."""
    folder = os.path.join(root, "failures")
    if day:
        paths = sorted(glob.glob(os.path.join(folder, "curated-%s*.jsonl" % day)))
    else:
        paths = sorted(glob.glob(os.path.join(folder, "curated-*.jsonl")))
    out = []
    for path in paths:
        rows, _ = read_jsonl_safe(path)
        for row in rows:
            if owner is not None and owner_key(
                    (row.get("privacy") or {}).get("owner_hash")) != owner:
                continue
            out.append(row)
    return out


def _curated_owner(row):
    return owner_key((row.get("privacy") or {}).get("owner_hash"))


def group_by_owner(rows):
    groups = {}
    for row in rows:
        groups.setdefault(_curated_owner(row), []).append(row)
    return groups


def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def serving_base(root):
    """The artifact a proposal would improve: the serving pointer, else env."""
    pointer_path = os.path.join(root, "state", "serving.json")
    if os.path.exists(pointer_path):
        try:
            pointer = read_json(pointer_path)
            artifact = str(pointer.get("artifact") or "")
            if artifact and os.path.exists(artifact):
                return {"artifact": artifact,
                        "sha256": str(pointer.get("sha256")
                                      or _sha256_file(artifact)),
                        "from": "serving"}
        except Exception:
            pass
    artifact = os.environ.get("REBAR_LOOP_BASE_ARTIFACT") or os.path.join(
        REPO, "organ", "semantic_head.npz")
    exists = os.path.exists(artifact)
    return {"artifact": artifact,
            "sha256": _sha256_file(artifact) if exists else None,
            "from": "default" if exists else "missing"}


def _baseline(root, owner, path=""):
    candidates = [path] if path else [
        os.path.join(root, "baselines", "%s.json" % owner),
        os.path.join(root, "baselines", "default.json"),
    ]
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return read_json(candidate), candidate
    return None, None


def _for_owner(root, owner):
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "proposals", "prop-*.json"))):
        try:
            row = read_json(path)
        except Exception:
            continue
        if row.get("owner") == owner:
            rows.append(row)
    return rows


def _pending_for_owner(root, owner):
    for row in _for_owner(root, owner):
        if row.get("status") == "proposed":
            return row
    return None


def _same_dataset(root, owner, dataset_digest):
    """A proposal already made from this exact dataset, whatever its outcome.

    The base artifact changes after a promotion, so an id built from it would
    happily propose the same rows again against the new base - a loop that
    retrains on unchanged data forever. The dataset digest is the stable
    half: unchanged data is not a new lesson. An unreadable decision (exit 2)
    is the one exception, because nothing was judged.
    """
    for row in _for_owner(root, owner):
        if (row.get("dataset") or {}).get("digest") != dataset_digest:
            continue
        decision = row.get("decision")
        if row.get("status") == "promoted":
            return row
        if row.get("status") == "proposed":
            return row
        if row.get("status") == "awaiting_approval":
            return row
        if row.get("status") == "decided" and decision:
            path = os.path.join(root, "decisions", decision + ".json")
            try:
                if read_json(path).get("exit") != 2:
                    return row
            except Exception:
                return row
    return None


def _dataset(rows, epoch, root, manifest_path, manifest):
    """The proposal's data identity: ids, per-split counts and a digest.

    The digest covers the row id and its content digest, so a proposal cannot
    silently change its rows after it was written: the candidate records the
    same digest and the decision cites it.
    """
    ids = sorted(str(row.get("id")) for row in rows)
    content = {str(row.get("id")): digest(
        [row.get("text"), row.get("template"), row.get("replay_digest")])
        for row in rows}
    split_rows = (load_split_rows(root, epoch) if manifest_path else {})
    by_id = {}
    for name in SPLITS:
        for row in split_rows.get(name) or []:
            by_id[str(row.get("id"))] = name
    counts = {name: 0 for name in SPLITS}
    for row_id in ids:
        name = by_id.get(row_id)
        if name in counts:
            counts[name] += 1
    return {
        "rows": len(ids),
        "ids": ids,
        "content": content,
        "splits": counts,
        "epoch": epoch,
        "manifest": manifest_path,
        "manifest_sha256": (manifest or {}).get("sha256"),
        "digest": digest({"ids": ids, "content": content,
                          "epoch": epoch,
                          "manifest_sha256": (manifest or {}).get("sha256")}),
    }


def propose(root, epoch=1, day=None, worker=DEFAULT_WORKER, baseline="",
            budget_seconds=600, gate_config=None, policy=None,
            max_proposals=1, min_rows=1, now=None):
    """Write at most ``max_proposals`` proposals. Returns a report, never raises
    for missing data: a stage that found nothing to do says so."""
    root = ensure_root(root)
    day = day or utc_day(now)
    report = {"schema": SCHEMA_VERSION, "at": now_iso(now), "day": day,
              "proposed": [], "skipped": [], "owners": {}}
    manifest_path = os.path.join(root, "splits", "epoch-%d.json" % epoch)
    if not os.path.exists(manifest_path):
        report["skipped"].append({"reason": "no frozen split manifest",
                                  "manifest": manifest_path})
        return report
    manifest = load_manifest(manifest_path)
    rows = curated_rows(root, day)
    if not rows:
        report["skipped"].append({"reason": "no curated rows"})
        return report
    base = serving_base(root)
    policy = dict({"auto_promote": False, "monitor_checks": 3,
                   "rollback": True, "max_seconds": budget_seconds},
                  **(policy or {}))
    written = 0
    groups = group_by_owner(rows)
    for owner in sorted(groups):
        if written >= max_proposals:
            break
        owner_rows = groups[owner]
        if len(owner_rows) < min_rows:
            report["skipped"].append({"owner": owner,
                                      "reason": "only %d curated rows"
                                                % len(owner_rows)})
            continue
        dataset = _dataset(owner_rows, epoch, root, manifest_path, manifest)
        seen = _same_dataset(root, owner, dataset["digest"])
        if seen is not None:
            report["skipped"].append({"owner": owner,
                                      "reason": "dataset already proposed",
                                      "proposal": seen.get("id"),
                                      "status": seen.get("status")})
            continue
        pinned, pinned_path = _baseline(root, owner, baseline)
        if not pinned:
            report["skipped"].append({"owner": owner,
                                      "reason": "no baseline pinned"})
            alert(root, "warning", "no-baseline",
                  "owner %s has curated rows but no baseline; nothing to "
                  "promote against" % owner)
            continue
        if dataset["splits"].get("heldout", 0) < 1:
            report["skipped"].append({"owner": owner,
                                      "reason": "no held-out row to judge on",
                                      "splits": dataset["splits"]})
            continue
        if dataset["splits"].get("dev", 0) < 1:
            report["skipped"].append({"owner": owner,
                                      "reason": "no dev row to learn from",
                                      "splits": dataset["splits"]})
            continue
        proposal_id = "prop-" + digest([
            epoch, owner, dataset["digest"], worker,
            base.get("sha256"), pinned_path])[:16]
        path = os.path.join(root, "proposals", proposal_id + ".json")
        if os.path.exists(path):
            report["skipped"].append({"owner": owner,
                                      "reason": "proposal already written",
                                      "proposal": proposal_id})
            continue
        proposal = validate_proposal({
            "schema": SCHEMA_VERSION,
            "id": proposal_id,
            "created": now_iso(now),
            "epoch": epoch,
            "owner": owner,
            "kind": ("semantic_head" if "semantic" in worker
                     else worker.rsplit(":", 1)[-1]),
            "worker": worker,
            "dataset": dataset,
            "split": {"manifest": manifest_path,
                      "sha256": manifest.get("sha256"),
                      "eval": "heldout"},
            "base": base,
            "baseline": {"rows": pinned, "path": pinned_path},
            "gate_config": gate_config or {},
            "budget": {"max_seconds": budget_seconds},
            "policy": policy,
            "status": "proposed",
        })
        write_json(path, proposal)
        append_jsonl(os.path.join(root, LINEAGE_PATH), [{
            "schema": SCHEMA_VERSION, "at": now_iso(now), "event": "proposed",
            "proposal": proposal_id, "owner": owner,
            "dataset": dataset["digest"], "worker": worker,
            "base": base.get("sha256"),
        }])
        report["proposed"].append(proposal_id)
        report["owners"][owner] = proposal_id
        written += 1
    return report


def pending(root):
    """Proposals with status ``proposed``, oldest first."""
    out = []
    for path in sorted(glob.glob(os.path.join(root, "proposals", "prop-*.json"))):
        try:
            row = read_json(path)
        except Exception:
            continue
        if row.get("status") == "proposed":
            out.append(row)
    return sorted(out, key=lambda row: (row.get("created") or "", row["id"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="")
    ap.add_argument("--epoch", type=int, default=1)
    ap.add_argument("--day", default="")
    ap.add_argument("--worker", default=os.environ.get(
        "REBAR_LOOP_WORKER", DEFAULT_WORKER))
    ap.add_argument("--baseline", default="")
    ap.add_argument("--budget-seconds", type=float, default=600)
    ap.add_argument("--gate-config", default="")
    ap.add_argument("--max-proposals", type=int, default=1)
    ap.add_argument("--min-rows", type=int, default=1)
    args = ap.parse_args(argv)
    gate_config = read_json(args.gate_config) if args.gate_config else {}
    report = propose(args.root or loop_root(), args.epoch, args.day or None,
                     args.worker, args.baseline, args.budget_seconds,
                     gate_config, None, args.max_proposals, args.min_rows)
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
