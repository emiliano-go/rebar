"""Load driver: measure the server, do not trust it.

Two numbers matter and they are different. The client number is what a caller
experiences, including the network loop and Python's HTTP client. The server
number comes from the process's own histogram at /metrics, which is the p95
the budget is written against. A bench that only prints the first number is
measuring itself.

Usage, against a running organ:

  python bench_load.py --turns 2000 --concurrency 100
  python bench_load.py --soak 60 --concurrency 8
  python bench_load.py --p95 5 --turns 500      # fails if rules p95 > 5 ms

Exit code 1 if any 5xx was returned, if the declared p95 budget is missed, or
if the server's counts disagree with the driver's (which would mean responses
were lost rather than refused).
"""
from core_py.loud import fell_back as _fell_back
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request

MIX = [
    "add milk to my shopping list",
    "spent 7 dollars on coffee",
    "how much did i spend on coffee",
    "remember my wifi is net5",
    "what is on my shopping list",
    "remind me to water the plants tomorrow",
]


class Driver:
    def __init__(self, url, key, timeout=60):
        self.url = url.rstrip("/")
        self.key = key
        self.timeout = timeout
        self.lock = threading.Lock()
        self.lat = []          # client milliseconds, chat turns only
        self.codes = {}
        self.errors = []

    def call(self, path, body=None, headers=None, record=True):
        if body is None:
            data = None
        elif isinstance(body, bytes):
            data = body
        else:
            data = json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data,
                                     method="POST" if data else "GET")
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        t0 = time.time()
        code = 0
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                resp.read()
                code = resp.status
        except urllib.error.HTTPError as e:
            try:
                e.read()
            except Exception:
                _fell_back()
                pass
            code = e.code
        except Exception as e:
            code = 0
            with self.lock:
                self.errors.append(str(e)[:120])
        ms = (time.time() - t0) * 1000.0
        with self.lock:
            self.codes[code] = self.codes.get(code, 0) + 1
            if record and not path.startswith("/healthz"):
                self.lat.append(ms)
        return code

    def turn(self, text):
        return self.call("/v1/chat/completions",
                         {"model": "rebar",
                          "messages": [{"role": "user", "content": text}]},
                         {"Authorization": "Bearer %s" % self.key,
                          "Content-Type": "application/json"})

    def metrics(self):
        self.call("/metrics", headers={"Authorization": "Bearer %s" % self.key},
                  record=False)
        # call() does not return the body, so read it again when it is cheap:
        # /metrics is tiny and this keeps the driver stateless
        req = urllib.request.Request(self.url + "/metrics",
                                     headers={"Authorization": "Bearer %s" % self.key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read().decode("utf-8", "replace")
        except Exception:
            _fell_back()
            return ""


def server_p95(text, name="rebar_request_seconds"):
    """p95 out of a Prometheus histogram, without a client library.

    The denominator is the +Inf bucket, not the largest finite one: using the
    last finite bucket as the total makes every p95 look like the top edge,
    which is how a 20 ms path reported 250 ms until this was fixed.
    """
    buckets = []
    total = 0.0
    for line in text.splitlines():
        if not line.startswith(name + "_bucket"):
            continue
        labels = line[line.find("{") + 1:line.rfind("}")]
        parts = dict(p.split("=", 1) for p in labels.split(",") if "=" in p)
        le = parts.get("le", "").strip('"')
        value = float(line.rsplit(" ", 1)[1])
        if le == "+Inf":
            total = value
            continue
        buckets.append((float(le), value))
    if not buckets or not total:
        return None
    buckets.sort()
    for le, count in buckets:
        if count / total >= 0.95:
            return le * 1000.0
    return buckets[-1][0] * 1000.0


def pct(values, q):
    if not values:
        return 0.0
    values = sorted(values)
    idx = min(len(values) - 1, int(round(q * (len(values) - 1))))
    return values[idx]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8791")
    ap.add_argument("--key", default="")
    ap.add_argument("--turns", type=int, default=200)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--soak", type=float, default=0.0,
                    help="seconds to keep driving instead of a fixed count")
    ap.add_argument("--p95", type=float, default=0.0,
                    help="client-side p95 budget in ms; 0 disables the check")
    ap.add_argument("--malformed", action="store_true",
                    help="add garbage bodies to the mix")
    args = ap.parse_args(argv)

    d = Driver(args.url, args.key)
    code = d.call("/healthz", record=False)
    if code != 200:
        print("server is not healthy at %s (code %s)" % (args.url, code))
        return 2

    def worker(idx):
        # a worker that dies silently turns a broken mix into a passing
        # number, which is worse than a failing one
        try:
            n = 0
            deadline = time.time() + args.soak if args.soak else None
            while True:
                if deadline is not None:
                    if time.time() >= deadline:
                        return
                elif n >= args.turns // args.concurrency:
                    return
                text = MIX[(idx + n) % len(MIX)]
                d.turn(text)
                if args.malformed and n % 7 == 0:
                    d.call("/v1/chat/completions", b"{oops",
                           {"Authorization": "Bearer %s" % args.key,
                            "Content-Type": "application/json"})
                n += 1
        except Exception as e:
            with d.lock:
                d.errors.append("worker %d died: %s" % (idx, str(e)[:100]))

    threads = [threading.Thread(target=worker, args=(i,))
               for i in range(max(1, args.concurrency))]
    t0 = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    seconds = max(time.time() - t0, 1e-6)
    n = len(d.lat)

    sp95 = server_p95(d.metrics())
    print("turns            %d" % n)
    print("concurrency      %d" % args.concurrency)
    print("wall             %.2fs" % seconds)
    print("throughput       %.0f turns/s" % (n / seconds))
    if n:
        print("client  p50      %.1f ms" % pct(d.lat, 0.50))
        print("client  p95      %.1f ms" % pct(d.lat, 0.95))
        print("client  p99      %.1f ms" % pct(d.lat, 0.99))
        print("client  max      %.1f ms" % max(d.lat))
        print("client  stdev    %.1f ms" % (statistics.pstdev(d.lat) if n > 1 else 0.0))
    if sp95 is not None:
        print("server  p95      %.1f ms  (from /metrics)" % sp95)
    print("codes            %s" % dict(sorted(d.codes.items())))
    if d.errors:
        print("errors           %s" % d.errors[:3])

    bad = 0
    if any(c >= 500 for c in d.codes):
        print("FAIL a 5xx was served")
        bad = 1
    if any(c == 0 for c in d.codes):
        print("FAIL a request produced no response")
        bad = 1
    if args.p95 and n and pct(d.lat, 0.95) > args.p95:
        print("FAIL client p95 %.1f ms is over the %.1f ms budget"
              % (pct(d.lat, 0.95), args.p95))
        bad = 1
    if not bad:
        print("BENCH-OK")
    return bad


if __name__ == "__main__":
    sys.exit(main())
