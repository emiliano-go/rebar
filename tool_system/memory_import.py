"""Put an exported memory back.

Ownership has two halves: a person can take their memory out, and they can bring
it back somewhere else. The export served the first half. Without an import the
copy was a souvenir, which is not what portable means.

This reads the plain JSON that /v1/rebar/memory/export emits, checks each item
and writes it through the same client the organ writes with, so an imported
memory is an ordinary memory rather than a second kind of row.

Nothing is invented. An item whose metadata does not satisfy its type is
reported as failed with the store's own reason, because filling in the metadata
a type requires would be inventing the very thing the item was meant to carry.

    python3 memory_import.py export.json                  # say what would happen
    python3 memory_import.py export.json --write          # put it back
    python3 memory_import.py export.json --store DIR --write

The store defaults to this machine's owner memory. Importing into the store the
export came from is harmless: an item already there is skipped by title and
statement, so a repeated import adds nothing.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import totem_client  # noqa: E402

FORMAT = "rebar.memory/v1"


def _same(item, hit):
    """Whether a store item is the one this document describes."""
    return (str(item.get("title") or "").strip().lower()
            == str(hit.get("title") or "").strip().lower()
            and str(item.get("statement") or "").strip().lower()
            == str(hit.get("statement") or "").strip().lower())


def _claim(item, owner):
    """One item tagged as the importing workspace's, not as anyone else's.

    The store is one project for the whole machine, so a bundle's own
    `user:` tags decide who reads the imported rows afterwards. An import
    into a workspace is a write by that workspace, and it may not write a
    row another workspace would then read as its own: every ownership tag
    is replaced with the importer's, and the rest of the item is untouched.
    """
    if not owner or not isinstance(item, dict):
        return item
    item = dict(item)
    item["tags"] = [t for t in (item.get("tags") or [])
                    if not str(t).startswith("user:")] + ["user:" + str(owner)]
    meta = item.get("metadata")
    meta = dict(meta) if isinstance(meta, dict) else {}
    meta["rebar_user"] = str(owner)
    item["metadata"] = meta
    return item


def import_document(doc, store=None, write=False, client=None, owner=None):
    """Write one rebar.memory/v1 document into a store.

    Returns a report rather than raising, because a partial import is the case
    that matters: the caller needs to know which items landed and why the others
    did not. ``write`` False reads the destination and reports what it would do
    without changing it. ``owner``, when given, is the workspace the import is
    made by: every item is claimed for it before it is written.
    """
    report = {"format": None, "store": store, "dry_run": not write,
              "created": 0, "skipped": 0, "failed": 0, "evidenceDropped": 0,
              "ok": False, "reason": None, "items": []}
    if not isinstance(doc, dict):
        report["reason"] = ("an import takes one object, not %s"
                            % type(doc).__name__)
        return report
    report["format"] = doc.get("format")
    if report["format"] != FORMAT:
        report["reason"] = ("this is not a REBAR memory export: format is %r, "
                            "expected %r" % (report["format"], FORMAT))
        return report
    items = doc.get("items")
    if not isinstance(items, list):
        report["reason"] = "the document has no items list"
        return report
    if client is None:
        client = totem_client.TotemClient(project=store)
    if not report["store"]:
        # An export says which store it came from, so an import has to say which
        # one it went into; a report naming no store is a report you cannot
        # check without remembering where you aimed it.
        report["store"] = getattr(client, "project", None)

    for item in items:
        row = {"title": None, "action": "failed", "reason": None}
        report["items"].append(row)
        if not isinstance(item, dict):
            row["reason"] = "an item is not an object"
            report["failed"] += 1
            continue
        item = _claim(item, owner)
        row["title"] = item.get("title")
        missing = [k for k in ("type", "title", "statement") if not item.get(k)]
        if missing:
            row["reason"] = "item is missing %s" % ", ".join(missing)
            report["failed"] += 1
            continue
        try:
            # Read the destination before writing, even on a dry run: a report
            # that says "created 3" when three are already there is a report
            # about nothing.
            existing = client.memory_search(
                query=str(item["title"]), limit=5, project=store,
                include_expired=True, include_stale=True) or []
            if owner:
                # The store is shared: another workspace's row with the same
                # title must not read as "already here" - that would tell the
                # importer it exists and silently refuse the import. Only a
                # row this owner already has can make the import a no-op.
                import memory_ownership
                existing = [hit for hit in existing
                            if isinstance(hit, dict)
                            and memory_ownership.owner_of(hit)
                            == str(owner)]
            if any(_same(item, hit) for hit in existing
                   if isinstance(hit, dict)):
                row["action"] = "skipped"
                row["reason"] = "already in this store"
                report["skipped"] += 1
                continue
            evidence = [e for e in (item.get("evidenceDetail") or [])
                        if isinstance(e, dict) and e.get("path")]
            paths = [p for p in (item.get("evidence") or []) if p]
            dropped = len(paths) - len(evidence)
            if dropped > 0:
                # A path with no content hash cannot be checked, so it is not
                # evidence here. Counting it keeps the loss visible.
                row["evidenceDropped"] = dropped
                report["evidenceDropped"] += dropped
            if not report["dry_run"]:
                tags = [str(t) for t in (item.get("tags") or [])]
                metadata = item.get("metadata") or None
                client.memory_create(
                    mtype=str(item["type"]),
                    title=str(item["title"]),
                    statement=str(item["statement"]),
                    tags=tags,
                    metadata=metadata,
                    asserted_by=str(item.get("assertedBy") or "user"),
                    project=store,
                    valid_from=item.get("validFrom") or None,
                    valid_to=item.get("validTo") or None,
                    evidence=evidence or None,
                    provenance=(item.get("provenance") or None),
                    confidence=item.get("confidence"),
                    importance=item.get("importance"))
            row["action"] = "created"
            report["created"] += 1
        except Exception as e:
            _fell_back()
            row["reason"] = "%s: %s" % (type(e).__name__, e)
            report["failed"] += 1
    report["ok"] = report["failed"] == 0
    return report


def _arguments(argv):
    """Split the flags from the one file argument."""
    write = "--write" in argv
    args = [a for a in argv if a != "--write"]
    store = None
    if "--store" in args:
        i = args.index("--store")
        if i + 1 < len(args):
            store = args[i + 1]
        del args[i:i + 2]
    return args, store, write


def main(argv):
    args, store, write = _arguments(list(argv[1:]))
    if len(args) != 1:
        sys.stderr.write(
            "usage: memory_import.py <export.json> [--store DIR] [--write]\n")
        return 2
    with open(args[0]) as fh:
        doc = json.load(fh)
    report = import_document(doc, store=store, write=write)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
