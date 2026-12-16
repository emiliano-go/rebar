"""Exactly-once run ledger for scheduled pipelines.

A scheduled pipeline is run by more than one ticker in the worst case: two
proactive ticks in different processes, the 60 s loop beside a manual tick, or
a retry after a crash that happened before the state file was saved. Each of
those used to execute the pipeline again, so a create step wrote the record
twice and a delete step could fail on a record the first run already removed.

The ledger is an append-only file of small records (begin / step / done /
abandon), each appended with O_APPEND and fsynced before the caller is told the
step is persisted. Replaying it answers three questions:

  * has this slot already finished?      -> skip (the run happened)
  * is there an unfinished run?          -> resume from the stored steps
  * nothing at all?                       -> start a fresh run

Kill -9 between two appends leaves a torn last line, which is discarded on
replay; a completed step is never lost because its line was fsynced before the
next mutation was attempted. A run held unfinished for more than
ORPHAN_SECONDS (a ticker that died) is abandoned and the slot starts fresh.

The lock is a flock on a sibling file held for the whole run, so a second
worker waits, then re-reads the ledger and skips a run that already finished.
"""
import datetime
import json
import os
import uuid

try:                                  # POSIX only
    import fcntl
except ImportError:                   # pragma: no cover - non-POSIX host
    fcntl = None

LEDGER_NAME = "pipeline_runs.jsonl"
LOCK_NAME = ".pipeline_runs.lock"
RUN_LOCK_NAME = ".pipeline_run.lock"
# An unfinished run older than this belongs to a tick that died: its slot is
# reopened rather than blocked forever. Long enough for a slow pipeline.
ORPHAN_SECONDS = 3600


def _iso(now=None):
    now = now or datetime.datetime.now(datetime.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=datetime.timezone.utc)
    return now.isoformat(timespec="microseconds")


def _parse(stamp):
    try:
        then = datetime.datetime.fromisoformat(str(stamp))
    except (TypeError, ValueError):
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=datetime.timezone.utc)
    return then


class _FileLock:
    def __init__(self, path):
        self.path = path
        self.fh = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self.fh = open(self.path, "a+")
        if fcntl is not None:
            try:
                fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
            except OSError:
                pass
        return self

    def __exit__(self, *exc):
        try:
            if fcntl is not None and self.fh is not None:
                try:
                    fcntl.flock(self.fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        finally:
            if self.fh is not None:
                self.fh.close()
        return False


class RunGate:
    """Feasibility for one kind of pipeline work, keyed by a slot digest."""

    def __init__(self, root, pipeline_name):
        self.root = root
        self.pipeline_name = pipeline_name or "pipeline"
        self.path = os.path.join(root, LEDGER_NAME)
        self.lock_path = os.path.join(root, LOCK_NAME)
        self.run_lock_path = os.path.join(root, RUN_LOCK_NAME)

    def run_lock(self):
        """Hold one pipeline run exclusively while it executes."""
        return _FileLock(self.run_lock_path)

    def _append(self, record):
        os.makedirs(self.root, exist_ok=True)
        line = json.dumps(record, sort_keys=True, separators=(",", ":"))
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)

    def _records(self):
        try:
            with open(self.path, "rb") as fh:
                raw = fh.read()
        except FileNotFoundError:
            return []
        out = []
        for line in raw.split(b"\n"):
            line = line.strip()
            if not line:
                continue
            try:
                got = json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                continue              # torn final append after kill -9
            if isinstance(got, dict) and got.get("type"):
                out.append(got)
        return out

    def _runs(self):
        runs = {}
        for rec in self._records():
            rid = rec.get("run_id")
            if not rid:
                continue
            if rec["type"] == "begin":
                runs[rid] = {"run_id": rid, "key": rec.get("key"),
                             "at": rec.get("at"),
                             "steps": {}, "done": None, "abandoned": False}
                continue
            run = runs.get(rid)
            if run is None:
                continue              # begin line lost to a torn append
            if rec["type"] == "step":
                run["steps"][str(rec.get("step"))] = rec.get("result")
            elif rec["type"] == "done":
                run["done"] = rec.get("status") or "done"
                run["at"] = rec.get("at") or run.get("at")
            elif rec["type"] == "abandon":
                run["abandoned"] = True
        return runs

    def _slot(self, runs, key):
        finished = open_run = None
        for rid, run in runs.items():
            if run["key"] != key:
                continue
            if run["done"] or run["abandoned"]:
                finished = (rid, run)
            else:
                open_run = (rid, run)
        return finished, open_run

    def begin(self, key, now=None):
        """(state, run_id, stored results): fresh, resuming, or done."""
        now = now or datetime.datetime.now(datetime.timezone.utc)
        with _FileLock(self.lock_path):
            runs = self._runs()
            finished, open_run = self._slot(runs, key)
            if open_run:
                rid, run = open_run
                started = _parse(run.get("at"))
                age = ((now - started).total_seconds()
                       if started is not None else None)
                if age is not None and age < ORPHAN_SECONDS:
                    return "resuming", rid, dict(run["steps"])
                self._append({"type": "abandon", "run_id": rid, "at": _iso(now)})
            elif finished:
                rid, run = finished
                return "done", rid, dict(run["steps"])
            rid = "%s-%s" % (self.pipeline_name, uuid.uuid4().hex[:12])
            self._append({"type": "begin", "run_id": rid, "key": key,
                          "at": _iso(now)})
            return "fresh", rid, {}

    def checkpoint(self, run_id, step_id, text):
        with _FileLock(self.lock_path):
            self._append({"type": "step", "run_id": run_id, "step": step_id,
                          "result": text, "at": _iso()})

    def finish(self, run_id, status):
        with _FileLock(self.lock_path):
            self._append({"type": "done", "run_id": run_id, "status": status,
                          "at": _iso()})

    def abandon(self, run_id):
        with _FileLock(self.lock_path):
            self._append({"type": "abandon", "run_id": run_id, "at": _iso()})

    def last(self):
        """(status, finished_at) of the last terminal run for the gate's name."""
        runs = self._runs()
        # begin() mints "<pipeline>-<hex>" run ids, which is how a finished
        # run is attributed: slot keys are digests and carry no name.
        prefix = self.pipeline_name + "-"
        done = [run for run in runs.values()
                if run["done"]
                and str(run.get("run_id") or "").startswith(prefix)]
        if not done:
            return None
        run = done[-1]
        return run["done"], run["at"]


def slot_key(*parts):
    """A stable digest for the thing a run makes true."""
    import hashlib
    blob = "|".join(str(p) for p in parts).encode("utf-8")
    return hashlib.sha1(blob).hexdigest()
