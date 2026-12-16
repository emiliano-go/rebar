"""Exactly-once run ledger for scheduled pipelines.

A scheduled pipeline is run by more than one ticker in the worst case: two
proactive ticks in different processes, the 60 s loop beside a manual tick, or
a retry after a crash that happened before the state file was saved. Each of
those used to execute the pipeline again, so a create step wrote the record
twice and a delete step could fail on a record the first run already removed.

The ledger is an append-only file of small records (begin / step / done /
abandon / intent), each appended with O_APPEND and fsynced before the caller
is told the step is persisted. Replaying it answers three questions:

  * has this slot already finished?      -> skip (the run happened)
  * is there an unfinished run?          -> resume from the stored steps
  * nothing at all?                       -> start a fresh run

Kill -9 between two appends leaves a torn last line, which is discarded on
replay; a completed step is never lost because its line was fsynced before the
next mutation was attempted. A run held unfinished for more than
ORPHAN_SECONDS (a ticker that died) is abandoned and the slot starts fresh.

An `intent` line is written before a mutating record step and has no result:
the crash window it marks is the one where the mutation may have landed
without its checkpoint, so a resume reconciles it instead of replaying it.

The lock is a flock on a sibling file held for the whole run, so a second
worker waits, then re-reads the ledger and skips a run that already finished.
"""
import datetime
import json
import os
import threading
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


class LedgerUnavailable(RuntimeError):
    """A ledger read or append could not be made durable.

    `operation` is the record type that failed (begin/step/done/abandon) or
    lock/read, and `run_id`/`step_id` identify the run. A caller that sees
    this must not report the run as saved: the pipeline has already run to
    whatever point it reached, and only a retry can record it.
    """

    def __init__(self, operation, cause, run_id=None, step_id=None,
                 path=None):
        self.operation = operation
        self.cause = cause
        self.run_id = run_id
        self.step_id = step_id
        self.path = path
        super().__init__("ledger %s failed: %s: %s"
                         % (operation, type(cause).__name__, cause))


# The proactive tick deliberately catches a failed run so one pipeline cannot
# kill the ticker; that catch also hid a storage failure from the API. The
# failing append leaves a mark in the calling thread, which the tick handler
# drains to answer 503 instead of a 200 that calls the action merely "failed".
_FAILURE = threading.local()


def _note_failure(exc):
    _FAILURE.last = exc


def take_failure():
    """The last ledger failure in this thread, once (or None)."""
    exc = getattr(_FAILURE, "last", None)
    _FAILURE.last = None
    return exc


def _unavailable(operation, exc, run_id=None, step_id=None, path=None):
    err = LedgerUnavailable(operation, exc, run_id=run_id, step_id=step_id,
                            path=path)
    _note_failure(err)
    return err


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


def _proc_stat(pid):
    """(state, start time) of pid from /proc, or (None, None) if unknown.

    Field 22 of /proc/<pid>/stat is the process start time in clock ticks
    since boot. With the pid it identifies one process: a recycled pid has a
    different start time, so a stale run is not mistaken for a live one.
    """
    try:
        with open("/proc/%d/stat" % int(pid), "rb") as fh:
            raw = fh.read().decode("utf-8", "replace")
    except (OSError, ValueError, TypeError):
        return None, None
    try:
        tail = raw.rsplit(")", 1)[1].split()
        return tail[0], tail[19]
    except (IndexError, AttributeError):
        return None, None


def _pid_start(pid):
    return _proc_stat(pid)[1]


def _pid_exists(pid):
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True               # it exists, it is just not ours to signal
    return True


def _owner_dead(run):
    """True if the recorded owner is gone, False if alive, None if the record
    predates owner information."""
    pid = run.get("pid")
    if not isinstance(pid, int) or pid <= 0:
        return None
    state, start = _proc_stat(pid)
    if state is None:
        return not _pid_exists(pid)   # no /proc: existence is all we can check
    if state in ("Z", "X", "x"):
        return True               # exited, waiting to be reaped
    recorded = run.get("pid_start")
    if recorded and start and str(recorded) != str(start):
        return True               # the pid was reused by another process
    return False


class _FileLock:
    def __init__(self, path):
        self.path = path
        self.fh = None

    def __enter__(self):
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            self.fh = open(self.path, "a+")
        except OSError as exc:
            raise _unavailable("lock", exc, path=self.path) from exc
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


_LEASES = {}
_LEASES_LOCK = threading.Lock()


def _lease_acquire(path):
    """Block until this process holds the run lease.

    Returns (key, owned). A nested acquire in the same process is a no-op:
    the outer holder keeps the flock and is the one that releases it.
    """
    key = (os.path.abspath(path), threading.get_ident())
    with _LEASES_LOCK:
        held = _LEASES.get(key)
        if held is not None:
            return key, False
    os.makedirs(os.path.dirname(key[0]) or ".", exist_ok=True)
    try:
        fh = open(key[0], "a+")
    except OSError as exc:
        raise _unavailable("lock", exc, path=key[0]) from exc
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    except OSError as exc:
        fh.close()
        raise _unavailable("lock", exc, path=key[0]) from exc
    with _LEASES_LOCK:
        _LEASES[key] = [fh, 1]
    return key, True


def _lease_release(token):
    if token is None or not token[1]:
        return
    key = token[0]
    with _LEASES_LOCK:
        held = _LEASES.get(key)
        if held is None:
            return
        held[1] -= 1
        if held[1] > 0:
            return
        fh = held[0]
        del _LEASES[key]
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    fh.close()


class _Lease:
    """Context manager form of the run lease used by run_pipeline."""

    def __init__(self, path):
        self.path = path
        self.token = None

    def __enter__(self):
        self.token = _lease_acquire(self.path)
        return self

    def __exit__(self, *exc):
        _lease_release(self.token)
        self.token = None
        return False


class RunGate:
    """Feasibility for one kind of pipeline work, keyed by a slot digest."""

    def __init__(self, root, pipeline_name):
        self.root = root
        self.pipeline_name = pipeline_name or "pipeline"
        self.path = os.path.join(root, LEDGER_NAME)
        self.lock_path = os.path.join(root, LOCK_NAME)
        self.run_lock_path = os.path.join(root, RUN_LOCK_NAME)
        self._lease = None
        # intents of the run begin() just resumed, keyed by step id
        self.intents = {}

    def run_lock(self):
        """Hold one pipeline run exclusively while it executes."""
        return _Lease(self.run_lock_path)

    def _append(self, record):
        run_id = record.get("run_id")
        step_id = record.get("step")
        operation = record.get("type") or "append"
        try:
            os.makedirs(self.root, exist_ok=True)
            line = json.dumps(record, sort_keys=True, separators=(",", ":"))
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT,
                         0o600)
        except OSError as exc:
            raise _unavailable(operation, exc, run_id=run_id,
                               step_id=step_id, path=self.path) from exc
        try:
            try:
                os.write(fd, (line + "\n").encode("utf-8"))
                os.fsync(fd)
            except OSError as exc:
                raise _unavailable(operation, exc, run_id=run_id,
                                   step_id=step_id,
                                   path=self.path) from exc
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def _records(self):
        try:
            with open(self.path, "rb") as fh:
                raw = fh.read()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise _unavailable("read", exc, path=self.path) from exc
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
                             "at": rec.get("at"), "pid": rec.get("pid"),
                             "pid_start": rec.get("pid_start"),
                             "steps": {}, "intents": {}, "done": None,
                             "abandoned": False}
                continue
            run = runs.get(rid)
            if run is None:
                continue              # begin line lost to a torn append
            if rec["type"] == "step":
                run["steps"][str(rec.get("step"))] = rec.get("result")
            elif rec["type"] == "intent":
                # the latest intent wins: a reconciled "not applied" step is
                # re-intended with a fresh journal baseline before it re-runs
                run["intents"][str(rec.get("step"))] = rec
            elif rec["type"] == "done":
                run["done"] = rec.get("status") or "done"
                run["at"] = rec.get("at") or run.get("at")
            elif rec["type"] == "abandon":
                run["abandoned"] = True
            elif rec["type"] == "owner":
                run["pid"] = rec.get("pid")
                run["pid_start"] = rec.get("pid_start")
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
        """(state, run_id, stored results): fresh, resuming, or done.

        The run lease is taken before the ledger is read and held until the
        run finishes, so a live owner is waited for instead of reclaimed no
        matter how old its run is. The kernel drops the flock when that
        process dies: that is the liveness proof pid reuse cannot fake.
        """
        now = now or datetime.datetime.now(datetime.timezone.utc)
        self._lease = _lease_acquire(self.run_lock_path)
        self.intents = {}
        keep = False
        try:
            with _FileLock(self.lock_path):
                runs = self._runs()
                finished, open_run = self._slot(runs, key)
                if open_run:
                    rid, run = open_run
                    dead = _owner_dead(run)
                    if dead is None:
                        # an older line with no owner: age is all we have
                        started = _parse(run.get("at"))
                        age = ((now - started).total_seconds()
                               if started is not None else None)
                        if age is not None and age < ORPHAN_SECONDS:
                            keep = True
                            self.intents = dict(run["intents"])
                            return "resuming", rid, dict(run["steps"])
                        self._append({"type": "abandon", "run_id": rid,
                                      "at": _iso(now)})
                    else:
                        if dead:
                            # the owner is gone or its pid was reused: take
                            # the run over without losing its recorded steps
                            self._append({"type": "owner", "run_id": rid,
                                          "pid": os.getpid(),
                                          "pid_start": _pid_start(os.getpid()),
                                          "at": _iso(now)})
                        keep = True
                        self.intents = dict(run["intents"])
                        return "resuming", rid, dict(run["steps"])
                elif finished:
                    rid, run = finished
                    return "done", rid, dict(run["steps"])
                rid = "%s-%s" % (self.pipeline_name, uuid.uuid4().hex[:12])
                self._append({"type": "begin", "run_id": rid, "key": key,
                              "at": _iso(now), "pid": os.getpid(),
                              "pid_start": _pid_start(os.getpid())})
                keep = True
                return "fresh", rid, {}
        finally:
            if not keep:
                self.release()

    def release(self):
        """Drop this gate's hold on the run lease (idempotent)."""
        if self._lease is not None:
            _lease_release(self._lease)
            self._lease = None

    def checkpoint(self, run_id, step_id, text):
        with _FileLock(self.lock_path):
            self._append({"type": "step", "run_id": run_id, "step": step_id,
                          "result": text, "at": _iso()})

    def intent(self, run_id, step_id, payload):
        """Record, durably, that a mutating step is about to run.

        `payload` carries what a later reconcile needs (tool, action, args,
        args digest, target, journal baseline). It is fsynced before the
        mutation starts, so a crash can never leave a mutation without the
        intent that marks it.
        """
        record = {"type": "intent", "run_id": run_id, "step": step_id,
                  "at": _iso()}
        record.update(payload or {})
        with _FileLock(self.lock_path):
            self._append(record)

    def finish(self, run_id, status):
        try:
            with _FileLock(self.lock_path):
                self._append({"type": "done", "run_id": run_id,
                              "status": status, "at": _iso()})
        finally:
            self.release()

    def abandon(self, run_id):
        try:
            with _FileLock(self.lock_path):
                self._append({"type": "abandon", "run_id": run_id,
                              "at": _iso()})
        finally:
            self.release()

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
