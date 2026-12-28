"""Reconcile a record-tool step interrupted between mutation and checkpoint.

The run ledger is the boundary between two durable facts: the *intent* (this
step is about to mutate a record) and the *result* (the step finished). A
kill -9 between them leaves an intent with no step record. Replaying that step
blindly duplicates a create or fails a delete whose target is already gone.

This module decides from the write path's own evidence - the tool journal and
the archive - whether the mutation landed. It never mutates anything:
`pipeline` asks for a verdict and then checkpoints it, re-runs the step, or
fails the run closed. A timeout is deliberately not part of the decision: a
slow write is not evidence of anything.
"""
from core_py.loud import fell_back as _fell_back
import json
import os

import run_ledger

MUTATIONS = ("create", "edit", "delete")

APPLIED = "applied"
NOT_APPLIED = "not_applied"
UNKNOWN = "unknown"
# guard_step's "the reconciled result is already checkpointed" answer
RECONCILED = object()


class Verdict:
    """What the evidence proves about one intent."""

    def __init__(self, state, text=None, record=None, detail=""):
        self.state = state
        self.text = text
        self.record = record
        self.detail = detail

    def __repr__(self):               # pragma: no cover - debugging aid
        return "Verdict(%r, detail=%r)" % (self.state, self.detail)


def is_mutation(ctl, step):
    """True when this step goes through the record-tool write bridge."""
    if not isinstance(getattr(ctl, "tools", None), dict):
        return False
    tool = (step or {}).get("tool")
    action = (step or {}).get("action")
    if not isinstance(tool, str) or tool not in ctl.tools:
        return False
    if action not in ((ctl.tools[tool] or {}).get("actions") or []):
        return False
    return action in MUTATIONS


def _journal_rows(ctl, tool):
    try:
        path = ctl._path(tool, "journal")
    except Exception:
        # ToolCtl is an MCP client handle: `_path` is an engine-private method
        # and the server's allowlist refuses it, so asking the handle always
        # raises. The journal location is the engine's public layout
        # (registry_api._path): journal_<tool>.jsonl under the workspace root.
        # Without this fallback reconciliation saw an empty journal, so a
        # killed delete was "unprovable" and failed the resumed run even
        # though its journal line was on disk.
        _fell_back()
        data = getattr(ctl, "data", None)
        if not data or not isinstance(tool, str) or not tool:
            return []
        path = os.path.join(data, "journal_%s.jsonl" % tool)
    rows = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows


def intent_payload(ctl, step, args):
    """The durable intent record: what is about to run, and the evidence mark.

    `baseline` is the journal length before the mutation, so a later reconcile
    only looks at entries written after this intent. `digest` identifies the
    arguments; `args` is kept too because matching a record needs the values,
    not only their hash.
    """
    import hashlib
    tool = step.get("tool")
    action = step.get("action")
    safe = json.loads(json.dumps(args or {}, default=str))
    target = safe.get("id") or safe.get("record_id")
    blob = json.dumps({"tool": tool, "action": action, "args": safe},
                      sort_keys=True, default=str)
    return {"tool": tool,
            "action": action,
            "args": safe,
            "target": None if target is None else str(target),
            "digest": hashlib.sha1(blob.encode("utf-8")).hexdigest(),
            "baseline": len(_journal_rows(ctl, tool))}


def _same(a, b):
    return a == b or str(a) == str(b)


def _matches(record, values):
    if not isinstance(record, dict):
        return False
    return all(_same(record.get(k), v) for k, v in values.items())


def result_text(action, record):
    """The step result text the checkpoint would have held.

    Same shape as `pipeline._execute_record_step` produces, so a resumed step
    that depends on this one sees exactly what a normal run would have seen.
    """
    if action == "delete":
        body = {"status": "done", "deleted": record}
    else:
        body = {"status": "done", "record": record}
    return json.dumps(body, default=str)


def _entry_record(entry, action):
    if action == "delete":
        return entry.get("before")
    return entry.get("after")


def _match_journal(tail, action, values, target):
    """Journal entries after the intent that can only be this mutation."""
    matched = []
    for entry in tail:
        if not isinstance(entry, dict):
            continue
        got = entry.get("action")
        record = _entry_record(entry, action)
        if not isinstance(record, dict):
            continue
        if action == "create":
            if got in ("create", "edit") and _matches(record, values):
                matched.append(record)
        elif action == "edit":
            if got == "edit" and _same(record.get("id"), target) \
                    and _matches(record, values):
                matched.append(record)
        elif action == "delete":
            if got == "delete" and _same(record.get("id"), target):
                matched.append(record)
    return matched


def _archive_record(ctl, tool, target):
    try:
        rows = ctl._read(tool)
    except Exception:
        _fell_back()
        return None
    if not isinstance(rows, list):
        return None
    for row in rows:
        if isinstance(row, dict) and _same(row.get("id"), target):
            return row
    return None


def _archive_candidates(ctl, tool, values):
    try:
        rows = ctl._read(tool)
    except Exception:
        _fell_back()
        return None
    if not isinstance(rows, list):
        return None
    return [r for r in rows if _matches(r, values)]


def _reconcile_archive(ctl, intent):
    """(state, record, detail) from the archive when the journal says nothing."""
    tool = intent.get("tool")
    action = intent.get("action")
    try:
        fields = ((ctl.tools.get(tool) or {}).get("fields") or {})
    except Exception:
        _fell_back()
        fields = {}
    values = {k: v for k, v in (intent.get("args") or {}).items()
              if k in fields}
    target = intent.get("target")
    if action == "create":
        found = _archive_candidates(ctl, tool, values)
        if found is None:
            return UNKNOWN, None, "archive unreadable"
        if len(found) == 1:
            return APPLIED, found[0], "the record exists"
        if not found:
            return NOT_APPLIED, None, "no matching record exists"
        return UNKNOWN, None, "several records match"
    row = _archive_record(ctl, tool, target)
    if action == "delete":
        if row is not None:
            return NOT_APPLIED, None, "the target record still exists"
        return UNKNOWN, None, "the target is gone but no delete was journaled"
    # edit
    if row is None:
        return UNKNOWN, None, "the target record is gone"
    if not values:
        return NOT_APPLIED, None, "no field changed"
    hits = [k for k, v in values.items() if _same(row.get(k), v)]
    if len(hits) == len(values):
        return APPLIED, row, "the changes are in the record"
    if not hits:
        return NOT_APPLIED, None, "none of the changes are in the record"
    return UNKNOWN, None, "the record is only partly changed"


def reconcile(ctl, intent):
    """Decide whether the mutation named by `intent` landed.

    Journal entries written after the intent's baseline are the primary
    evidence. The archive answers only when the journal cannot: it is durable
    (fsynced) while the journal append is not, so a crash can leave the record
    written and its journal line absent. Anything ambiguous is UNKNOWN - the
    caller must fail the run rather than mutate again.
    """
    if not isinstance(intent, dict):
        return Verdict(UNKNOWN, detail="malformed intent")
    tool = intent.get("tool")
    action = intent.get("action")
    values = intent.get("args") or {}
    target = intent.get("target")
    if action not in MUTATIONS or not tool:
        return Verdict(UNKNOWN, detail="intent names no mutation")
    if action in ("edit", "delete") and target is None:
        return Verdict(UNKNOWN, detail="intent names no target record")
    try:
        fields = ((ctl.tools.get(tool) or {}).get("fields") or {})
    except Exception:
        _fell_back()
        fields = {}
    values = {k: v for k, v in values.items() if k in fields}
    rows = _journal_rows(ctl, tool)
    baseline = intent.get("baseline")
    tail = None
    if isinstance(baseline, int) and not isinstance(baseline, bool) \
            and baseline >= 0 and len(rows) >= baseline:
        tail = rows[baseline:]
    if tail is not None:
        matched = _match_journal(tail, action, values, target)
        if len(matched) == 1:
            return Verdict(APPLIED, text=result_text(action, matched[0]),
                           record=matched[0], detail="journal entry found")
        if len(matched) > 1:
            return Verdict(UNKNOWN, detail="several journal entries match")
    state, record, detail = _reconcile_archive(ctl, intent)
    if state == APPLIED:
        return Verdict(APPLIED, text=result_text(action, record),
                       record=record, detail=detail)
    if tail is None:
        # the journal rotated or vanished: position evidence is gone, and the
        # archive alone must be decisive or the run stops.
        if state == NOT_APPLIED:
            return Verdict(NOT_APPLIED, detail=detail)
        return Verdict(UNKNOWN, detail="journal unavailable; " + detail)
    return Verdict(state, detail=detail)


def _host_routed(ctl, tool):
    """True when an MCP host, not the record bridge, executes this tool."""
    try:
        import mcp_client as mc
        host = mc._host_for(ctl)
    except Exception:
        _fell_back()
        return False
    if not isinstance(tool, str):
        # a pipeline step with a list/object tool is invalid, not hashable
        return False
    return host is not None and tool in (getattr(host, "routes", None) or {})


def ledger_failure(exc, phase, results, ran, step=None, skipped=None):
    """Honest reply when the ledger cannot record the step.

    `ran` is not_started/partially/fully, and saved is always False: the
    pipeline has run to whatever point it reached and only a retry records it.
    """
    out = {"status": "failed", "reason": "ledger_unavailable",
           "phase": phase, "ran": ran, "saved": False, "detail": str(exc),
           "results": results, "run_id": getattr(exc, "run_id", None)}
    out.update({k: v for k, v in (("failed_step", step),
                                 ("skipped", skipped)) if v is not None})
    return out


def guard_step(ctl, gate, run_id, step, args, persisted, intents, results,
               skipped=None):
    """Reconcile a pending intent, then intend a new mutation before it runs.

    Returns None to let the step execute, RECONCILED when the evidence
    already proved it ran (the result is checkpointed and in `results`), or
    the failed reply when the evidence is inconclusive or a ledger write
    failed.
    """
    if gate is None or not run_id:
        return None
    sid = step.get("id")
    pending = (intents or {}).get(sid)
    if pending and sid not in persisted:
        verdict = reconcile(ctl, pending)
        if verdict.state == UNKNOWN:
            return {"status": "failed", "failed_step": sid,
                    "reason": "step %s cannot be reconciled: %s"
                              % (sid, verdict.detail),
                    "results": results, "skipped": skipped}
        if verdict.state == APPLIED:
            results[sid] = verdict.text
            try:
                gate.checkpoint(run_id, sid, verdict.text)
            except run_ledger.LedgerUnavailable as exc:
                return ledger_failure(exc, "checkpoint", results,
                                      "partially", step=sid, skipped=skipped)
            persisted.add(sid)
            return RECONCILED
    if sid in persisted or not is_mutation(ctl, step):
        return None
    if _host_routed(ctl, step.get("tool")):
        return None
    try:
        gate.intent(run_id, sid, intent_payload(ctl, step, args))
    except run_ledger.LedgerUnavailable as exc:
        return ledger_failure(exc, "intent", results, "not_started",
                              step=sid, skipped=skipped)
    return None
