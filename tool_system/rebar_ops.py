"""Operational shell: limits, metrics, idempotency, request log.

Nothing here decides anything about the user's data. It decides whether a
request is allowed to reach the engine, and how the process reports on
itself. Three jobs, in the order they matter:

1. BOUNDED. A body cap, a per-caller rate limit and a drain on shutdown mean
   one careless or hostile client cannot take the worker pool or the RSS with
   it. Every refusal is a 4xx with a sentence, never a 500 and never a stack.
2. VISIBLE. Prometheus text at /metrics, a cheap /healthz, and one structured
   JSON line per request with a request id. "It felt slow" becomes a p95.
3. REPEATABLE. An Idempotency-Key on a mutating call answers a retry with the
   first result instead of writing the same record twice.

Deliberately dependency free: the production unit is a venv with torch in it
and nothing else, and an ops layer that needs an install is an ops layer that
is missing on the machine where it is needed.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import sys
import threading
import time

# Explicit buckets beat client-side quantiles for a single-process server:
# the buckets are what a p95 is computed FROM, and guessing them later is not
# possible once the numbers are gone.
TURN_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
                10.0)


def _labels(d):
    if not d:
        return ""
    inner = ",".join('%s="%s"' % (k, str(v).replace('"', ""))
                     for k, v in sorted(d.items()))
    return "{%s}" % inner


class Metrics:
    """Counters, gauges and histograms, rendered as Prometheus text."""

    # A label value is attacker-influenced on the request path (a 404 path,
    # a user id). Bounded series keep /metrics from becoming the leak it is
    # supposed to report: past the cap, new label sets fold into one
    # overflow series per metric instead of growing the dict forever.
    MAX_SERIES = int(os.environ.get("REBAR_METRICS_MAX_SERIES", "2000"))

    def __init__(self):
        self._lock = threading.Lock()
        self._counters = {}
        self._gauges = {}
        self._hists = {}
        self.started = time.time()

    def inc(self, name, labels=None, by=1.0):
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            if key not in self._counters and \
                    len(self._counters) >= self.MAX_SERIES:
                key = (name, (("overflow", "1"),))
            self._counters[key] = self._counters.get(key, 0.0) + by

    def set(self, name, value, labels=None):
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            if key not in self._gauges and \
                    len(self._gauges) >= self.MAX_SERIES:
                key = (name, (("overflow", "1"),))
            self._gauges[key] = float(value)

    def observe(self, name, value, labels=None):
        key = (name, tuple(sorted((labels or {}).items())))
        with self._lock:
            if key not in self._hists and \
                    len(self._hists) >= self.MAX_SERIES:
                key = (name, (("overflow", "1"),))
            hist = self._hists.get(key)
            if hist is None:
                hist = [[0] * len(TURN_BUCKETS), 0.0, 0]
                self._hists[key] = hist
            for i, edge in enumerate(TURN_BUCKETS):
                if value <= edge:
                    hist[0][i] += 1
            hist[1] += value
            hist[2] += 1

    def render(self):
        """Prometheus text exposition, sorted so a diff means a real change."""
        out = []
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            hists = {k: [list(v[0]), v[1], v[2]] for k, v in self._hists.items()}
        for (name, labels), v in sorted(counters.items()):
            out.append("%s%s %g" % (name, _labels(dict(labels)), v))
        for (name, labels), v in sorted(gauges.items()):
            out.append("%s%s %g" % (name, _labels(dict(labels)), v))
        for (name, labels), (buckets, total, count) in sorted(hists.items()):
            lab = dict(labels)
            for i, edge in enumerate(TURN_BUCKETS):
                sub = dict(lab)
                sub["le"] = ("%g" % edge)
                out.append("%s_bucket%s %d" % (name, _labels(sub), buckets[i]))
            sub = dict(lab)
            sub["le"] = "+Inf"
            out.append("%s_bucket%s %d" % (name, _labels(sub), count))
            out.append("%s_sum%s %g" % (name, _labels(lab), total))
            out.append("%s_count%s %d" % (name, _labels(lab), count))
        return "\n".join(out) + "\n"


class RateLimiter:
    """Per-caller sliding window one minute wide.

    A personal agent should not rate limit its owner in normal use, which is
    why the default is generous and 0 disables it entirely. It exists for the
    case a client retry-loops or a page hammers the endpoint, where the honest
    answer is 429 plus a Retry-After rather than a machine that stops
    answering everything.
    """

    def __init__(self, per_minute=0, burst=0):
        self.per_minute = int(per_minute or 0)
        self.burst = int(burst or self.per_minute or 0)
        self._lock = threading.Lock()
        self._buckets = {}   # key -> [tokens, last_refill_ts]

    def take(self, key, now=None):
        """One token if the bucket has one. Refill is continuous at
        per_minute/60 per second up to the burst cap, so burst is the
        short-spike allowance and per_minute the sustained rate (the
        old sliding window rejected at `burst` hits in any trailing
        minute, silently capping sustained throughput at burst)."""
        if not self.per_minute:
            return True, 0
        now = time.time() if now is None else now
        with self._lock:
            b = self._buckets.get(key)
            if b is None:
                b = self._buckets[key] = [float(self.burst), now]
            b[0] = min(float(self.burst),
                       b[0] + (now - b[1]) * self.per_minute / 60.0)
            b[1] = now
            if b[0] >= 1.0:
                b[0] -= 1.0
                return True, 0
            retry = int((1.0 - b[0]) * 60.0 / self.per_minute) + 1
            return False, max(1, retry)

    def keys(self):
        with self._lock:
            return len(self._buckets)


class Idempotency:
    """Remember an answer by key, so a retry does not write twice.

    Bounded and time limited on purpose: this is a retry shield, not a cache.
    Ten minutes covers a client reconnect loop; anything older is a new
    intent and must be executed again.
    """

    def __init__(self, ttl=600.0, cap=256):
        self.ttl = float(ttl)
        self.cap = int(cap)
        self._lock = threading.Lock()
        self._seen = {}

    def get(self, key):
        if not key:
            return None
        now = time.time()
        with self._lock:
            item = self._seen.get(key)
            if not item:
                return None
            expiry, status, ctype, body = item
            if expiry < now:
                self._seen.pop(key, None)
                return None
            return status, ctype, body

    def put(self, key, status, ctype, body):
        if not key:
            return
        # A replayed answer is held in memory: a handful of large ones would
        # undo the point of the cap. Above this size the retry simply runs
        # again, which is honest - the shield is for ordinary turns.
        if body is not None and len(body) > 256 * 1024:
            return
        now = time.time()
        with self._lock:
            for k in [k for k, v in self._seen.items() if v[0] < now]:
                self._seen.pop(k, None)
            while len(self._seen) >= self.cap:
                oldest = min(self._seen, key=lambda k: self._seen[k][0])
                self._seen.pop(oldest, None)
            self._seen[key] = (now + self.ttl, status, ctype, body)

    def count(self):
        with self._lock:
            return len(self._seen)


def rss_mb():
    """Resident set size in MiB, from /proc, without a dependency."""
    try:
        with open("/proc/self/statm") as fh:
            pages = int(fh.read().split()[1])
        return round(pages * os_page_kb() / 1024.0, 1)
    except Exception:
        _fell_back()
        return 0.0


_PAGE_KB = None


def os_page_kb():
    global _PAGE_KB
    if _PAGE_KB is None:
        try:
            _PAGE_KB = os.sysconf("SC_PAGE_SIZE") / 1024.0
        except Exception:
            _fell_back()
            _PAGE_KB = 4.0
    return _PAGE_KB


def log(**fields):
    """One JSON line per event. The journal is the log aggregator here."""
    fields.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()))
    sys.stderr.write(json.dumps(fields, separators=(",", ":"),
                                default=str) + "\n")
    try:
        sys.stderr.flush()
    except Exception:
        _fell_back()
        pass
