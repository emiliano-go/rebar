#!/usr/bin/env python3
"""Scrubbed event reader for the offline RSI loop.

Every observation the loop can make is already written somewhere by the
product: capture rows from live turns, suite results in ``measured.json``,
training-ledger rows, session summaries, verifier failures. This module turns
those heterogeneous files into one append-only event stream, and it is
deliberately boring about it:

* A missing source is not an error. Capture is opt-in and unset on most
  machines; the reader says ``missing`` and exits 0 with zero events.
* A malformed line is reported with its line number and skipped. A crash
  halfway through a capture file is the normal shape of a restart, and the
  rows before it are still evidence.
* Nothing leaves this module unscrubbed. User text is redacted, owner ids are
  salted hashes, and session summaries are reduced to counts plus a digest -
  the loop groups failures, it does not read people's conversations.

Usage:
    python training/loop_events.py --root /var/tmp/rsi-loop-stage/root \
        --capture /path/to/capture.jsonl --measured docs/_generated/measured.json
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
    now_iso,
    owner_hash,
    redact,
    utc_day,
    validate_event,
    write_json,
)


def _event(source, kind, summary, ref="", owner=None, payload=None, at=None,
           row_id=None):
    """Build one event; every field a later stage may read is set here."""
    body = payload or {}
    event = {
        "schema": SCHEMA_VERSION,
        "id": row_id or "evt-" + digest([source, ref, summary, body])[:16],
        "at": at or now_iso(),
        "source": source,
        "kind": kind,
        "ref": ref,
        "summary": summary[:400],
        "payload": body,
        "digest": digest(body),
    }
    if owner:
        event["owner"] = owner
    return validate_event(event)


# ---------------------------------------------------------------- capture rows
def capture_cursor(path, state=None):
    """The byte offset to resume a capture file from, or 0.

    A capture file is append-only and a night may be retried, so re-reading it
    from the start every tick is wasted work that grows with the journal. The
    saved cursor is only trusted while it still describes the same file: a
    rotated or truncated journal starts over, because an offset into different
    bytes would silently skip rows.
    """
    try:
        st = os.stat(path)
    except OSError:
        return 0
    state = state or {}
    offset = int(state.get("offset") or 0)
    if (state.get("path") not in (None, path)
            or state.get("inode") not in (None, st.st_ino)
            or offset < 0 or offset > st.st_size):
        return 0
    return offset


def _capture_rows(path, offset=0):
    """Read complete lines from ``offset``; report the cursor after them.

    A half-written last line (the normal crash shape) is left for the next
    read instead of being parsed or counted: the cursor stops at the last
    newline, so retrying resumes exactly there and no row is lost or torn.
    """
    import json as _json

    rows = []
    problems = []
    consumed = offset
    if not os.path.exists(path):
        return [], [{"line": 0, "error": "missing: %s" % path}], offset
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError as exc:
        return [], [{"line": 0, "error": str(exc)}], offset
    end = data.rfind(b"\n") + 1
    for line in data[:end].splitlines(keepends=True):
        # The absolute byte offset is the row's stable address. A line number
        # counted from the slice would change when the same row is read from
        # a later cursor, and the content-derived event id would then differ
        # on retry - the dedupe that makes a retried night idempotent would
        # stop working exactly when it is needed.
        at = consumed
        consumed += len(line)
        line = line.strip()
        if not line:
            continue
        try:
            row = _json.loads(line)
        except ValueError as exc:
            problems.append({"line": at, "error": str(exc)})
            continue
        if not isinstance(row, dict):
            problems.append({"line": at,
                             "error": "row is %s, not an object"
                                      % type(row).__name__})
            continue
        rows.append((at, row))
    return rows, problems, consumed


def read_capture_at(path, salt="", offset=0):
    """Capture JSONL from ``offset`` -> events, problems and the next cursor."""
    rows, problems, offset = _capture_rows(path, offset)
    events = []
    for at, row in rows:
        text = str(row.get("text") or "")
        clean, redacted = redact(text)
        verdict = str(row.get("verdict") or "unknown")
        reason = str(row.get("reason") or "")
        proposal = row.get("proposal")
        replay = row.get("replay")
        payload = {
            "verdict": verdict,
            "reason": reason,
            "has_proposal": proposal is not None,
            "proposal_digest": digest(str(proposal)) if proposal is not None else None,
            "replay_digest": digest(str(replay)) if replay is not None else None,
            "text_digest": digest(text),
            "text_chars": len(text),
            "redacted": redacted,
        }
        events.append(_event(
            "capture", "failure" if verdict != "accepted" else "pass",
            "%s: %s" % (verdict, reason or "-"),
            ref="%s#%d" % (path, at),
            owner=owner_hash(row.get("user"), salt),
            payload=payload,
            at=now_iso(row.get("ts")) if row.get("ts") else None,
            row_id="evt-cap-" + digest([path, at, text, verdict])[:16],
        ))
    return {"events": events, "problems": problems,
            "cursor": {"path": path, "offset": offset,
                       "size": os.path.getsize(path)
                       if os.path.exists(path) else offset}}


def read_capture(path, salt=""):
    """Capture JSONL -> failure-shaped events, one per row.

    The row is the decoder's encounter, and every verdict is kept: an
    ``accepted`` row is how the loop measures a repair's before/after, while
    ``rejected``/``no_proposal`` rows are the failures it learns from. Unknown
    verdicts are kept under their own name rather than filtered.
    """
    got = read_capture_at(path, salt, 0)
    return got["events"], got["problems"]


# ------------------------------------------------------------ measured summary
def read_measured(path):
    """``docs/_generated/measured.json`` -> one status event per suite.

    Only the status vocabulary is carried; imports and input digests stay in
    the source file so the loop does not duplicate a 200 KB snapshot.
    """
    events = []
    problems = []
    if not path or not os.path.exists(path):
        return [], [{"line": 0, "error": "missing: %s" % (path or "<unset>")}]
    try:
        with open(path, encoding="utf-8") as handle:
            blob = json.load(handle)
    except (OSError, ValueError) as exc:
        return [], [{"line": 0, "error": str(exc)}]
    suites = blob.get("suites") if isinstance(blob, dict) else None
    if not isinstance(suites, dict):
        return [], [{"line": 0, "error": "no suites object"}]
    for name in sorted(suites):
        row = suites[name] or {}
        status = str(row.get("status") or "no-status")
        payload = {"status": status, "rc": row.get("rc"),
                   "file": row.get("file"), "result": str(row.get("result") or "")[:200]}
        events.append(_event(
            "suite", "pass" if status == "PASS" else "failure",
            "%s %s" % (name, status), ref="measured.json:" + name,
            payload=payload))
    if blob.get("recorded"):
        events.append(_event("suite", "status",
                             "measured recorded %s with %d suites"
                             % (blob.get("recorded"), len(suites)),
                             ref="measured.json", payload={"recorded": blob["recorded"]}))
    return events, problems


# --------------------------------------------------------------- run ledger
def read_ledger(path, salt=""):
    """Training ledger JSONL -> generic events (kind and time are the contract)."""
    from loop_schema import read_jsonl_safe

    rows, problems = read_jsonl_safe(path)
    events = []
    for line, row in enumerate(rows, 1):
        kind = str(row.get("kind") or "unknown")
        stamp = row.get("at")
        at = now_iso(stamp) if isinstance(stamp, (int, float)) else (stamp or None)
        # The payload is the row minus anything free-form; values are digested
        # so a run's data path or note cannot smuggle text into the loop.
        payload = {"kind": kind,
                   "fields": sorted(k for k in row if k not in ("kind", "at"))}
        events.append(_event(
            "run-ledger", kind, "ledger %s" % kind,
            ref="%s#%d" % (path, line), owner=owner_hash(row.get("owner"), salt),
            payload=payload, at=at,
            row_id="evt-led-%d" % line + "-" + digest([path, line])[:8]))
    return events, problems


# ------------------------------------------------------------ session summaries
def read_summaries(path, salt=""):
    """Session summaries -> counts only; the text never enters the loop.

    The store is keyed by an owner handle and each row holds user and
    assistant text. The loop needs to know a summary exists and how big it is,
    not what was said, so only lengths and a digest are recorded.
    """
    events = []
    problems = []
    if not path or not os.path.exists(path):
        return [], [{"line": 0, "error": "missing: %s" % (path or "<unset>")}]
    try:
        with open(path, encoding="utf-8") as handle:
            blob = json.load(handle)
    except (OSError, ValueError) as exc:
        return [], [{"line": 0, "error": str(exc)}]
    if not isinstance(blob, dict):
        return [], [{"line": 0, "error": "summary store is not an object"}]
    for owner in sorted(blob):
        rows = blob[owner]
        if isinstance(rows, dict):          # the "_summaries" wrapper shape
            rows = rows.get("entries") or list(rows.values())
        if not isinstance(rows, list):
            problems.append({"line": 0, "error": "%s: not a list" % owner})
            continue
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                problems.append({"line": 0,
                                 "error": "%s[%d]: not an object" % (owner, index)})
                continue
            user = str(row.get("user") or "")
            assistant = str(row.get("assistant") or "")
            payload = {
                "tool": row.get("tool"),
                "user_chars": len(user),
                "assistant_chars": len(assistant),
                "pair_digest": digest([user, assistant]),
            }
            events.append(_event(
                "session", "status", "summary %d chars" % len(assistant),
                ref="session_context:%s[%d]" % (owner, index),
                owner=owner_hash(owner, salt), payload=payload))
    return events, problems


# ------------------------------------------------------------ verify failures
def read_verify(path, salt=""):
    """A verifier report (JSON or JSONL) -> events for rows it marked failed.

    ``tool_system/verify.py`` and ``verify_answer.py`` both name the datum and
    the mismatch. The reader accepts an object with ``failures``/``mismatches``
    or a JSONL stream, and keeps a short scrubbed summary.
    """
    from loop_schema import read_jsonl_safe

    if not path or not os.path.exists(path):
        return [], [{"line": 0, "error": "missing: %s" % (path or "<unset>")}]
    rows = []
    problems = []
    try:
        with open(path, encoding="utf-8") as handle:
            head = handle.read(1)
    except OSError as exc:
        return [], [{"line": 0, "error": str(exc)}]
    if head.strip() in ("{", "["):
        try:
            with open(path, encoding="utf-8") as handle:
                blob = json.load(handle)
        except (OSError, ValueError) as exc:
            return [], [{"line": 0, "error": str(exc)}]
        if isinstance(blob, dict):
            for key in ("failures", "mismatches", "errors"):
                if isinstance(blob.get(key), list):
                    rows.extend(blob[key])
            if not rows and blob.get("ok") is False:
                rows.append(blob)
        elif isinstance(blob, list):
            rows = blob
    else:
        rows, problems = read_jsonl_safe(path)
    events = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append({"line": index, "error": "verify row is not an object"})
            continue
        reason = str(row.get("reason") or row.get("error") or row.get("mismatch")
                     or "verification failed")
        clean, redacted = redact(reason)
        payload = {"reason": clean, "redacted": redacted,
                   "fields": sorted(row)[:20],
                   "row_digest": digest(row)}
        events.append(_event(
            "verify", "failure", clean[:200], ref="%s:%d" % (path, index),
            owner=owner_hash(row.get("owner") or row.get("user"), salt),
            payload=payload))
    return events, problems


# ---------------------------------------------------------------------- collect
SOURCES = {
    "capture": read_capture,
    "measured": read_measured,
    "ledger": read_ledger,
    "summaries": read_summaries,
    "verify": read_verify,
}


def collect(capture=None, measured=None, ledger=None, summaries=None,
            verify=None, salt="", capture_offset=None):
    """Read every configured source. Returns events, problems and a per-source count."""
    paths = {"capture": capture, "measured": measured, "ledger": ledger,
             "summaries": summaries, "verify": verify}
    events = []
    problems = []
    counts = {}
    cursor = None
    for name in ("capture", "measured", "ledger", "summaries", "verify"):
        path = paths[name]
        if not path:
            counts[name] = {"configured": False, "rows": 0, "problems": 0}
            continue
        if name == "capture":
            got_at = read_capture_at(path, salt, capture_offset or 0)
            got, bad = got_at["events"], got_at["problems"]
            cursor = got_at["cursor"]
        elif name in ("ledger", "summaries", "verify"):
            got, bad = SOURCES[name](path, salt)
        else:
            got, bad = SOURCES[name](path)
        events.extend(got)
        problems.extend({"source": name, **p} for p in bad)
        counts[name] = {"configured": True, "rows": len(got),
                        "problems": len(bad)}
    return {"events": events, "problems": problems, "sources": counts,
            "capture_cursor": cursor if capture else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="", help="loop root (default: env)")
    ap.add_argument("--capture", default=os.environ.get("REBAR_CAPTURE", ""))
    ap.add_argument("--measured", default="")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--summaries", default="")
    ap.add_argument("--verify", default="")
    ap.add_argument("--salt", default=os.environ.get("REBAR_LOOP_SALT", ""))
    ap.add_argument("--write", action="store_true",
                    help="append the events to <root>/events/<day>.jsonl")
    ap.add_argument("--strict", action="store_true",
                    help="exit 2 when a configured source had problems")
    args = ap.parse_args(argv)

    out = collect(args.capture, args.measured, args.ledger, args.summaries,
                  args.verify, args.salt)
    report = {"events": len(out["events"]), "problems": out["problems"],
              "sources": out["sources"]}
    if args.write:
        root = ensure_root(args.root or loop_root())
        path = os.path.join(root, "events", utc_day() + ".jsonl")
        from loop_schema import append_jsonl
        append_jsonl(path, out["events"])
        report["written"] = path
    print(json.dumps(report, indent=1, sort_keys=True))
    if args.strict and out["problems"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
