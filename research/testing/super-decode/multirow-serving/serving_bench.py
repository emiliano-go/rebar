#!/usr/bin/env python3
"""End-to-end serving bench for finding 17: real Rust decoder, real API path.

Every request goes through the production entry point (`organ.decoder.decode`
-> `_DECODE_LOCK` -> the shared Rust stepper), so what is measured is the
serialized serving path as it exists, at a chosen number of in-flight
sessions ("cap").  The batched kernel alternative is measured separately by
`decoder-rs/src/bin/servegate.rs`.

Usage:
  serving_bench.py --sessions 16 --seconds 6 --max-new 8 [--label f32-t1]

REBAR_RS_F16 / RB_THREADS are honoured by the decoder load; the caller sets
them before the process starts, exactly as production does.
"""
import argparse
import json
import os
import random
import resource
import statistics
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, ROOT)


def rss_mb(field):
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(field):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return 0.0


WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet "
         "kilo lima mike november oscar papa quebec romeo sierra tango "
         "uniform victor whiskey xray yankee zulu").split()


def make_text(i, r):
    random.seed(i * 100003 + r)
    return " ".join(random.choice(WORDS) for _ in range(6))[:100]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from organ import decoder as _dec

    backend = _dec.backend()
    stepper = _dec._rust() if backend == "rust" else None
    geometry = {
        "backend": backend,
        "window": int(getattr(stepper.dec, "window", 0)) if stepper else None,
        "threads": os.environ.get("RB_THREADS", "auto"),
        "f16": os.environ.get("REBAR_RS_F16", ""),
    }

    # Warm up outside the timed region: first call builds the stepper.
    t0 = time.time()
    warm = _dec.decode("warm up request", max_new=2)
    warm_ms = (time.time() - t0) * 1e3

    lat = []
    steps = [0]
    lock = threading.Lock()
    stop = time.time() + args.seconds

    def worker(i):
        local = []
        r = 0
        while time.time() < stop:
            text = make_text(i, r)
            t = time.time()
            out = _dec.decode(text, max_new=args.max_new)
            local.append((time.time() - t) * 1e3)
            r += 1
            with lock:
                steps[0] += min(args.max_new, len(out) + 1)
        with lock:
            lat.extend(local)

    cpu0 = time.process_time()
    rss0 = rss_mb("VmRSS:")
    hwm0 = rss_mb("VmHWM:")
    w0 = time.time()
    threads = [threading.Thread(target=worker, args=(i,), daemon=True)
               for i in range(args.sessions)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - w0
    cpu = time.process_time() - cpu0
    hwm = rss_mb("VmHWM:")

    lat.sort()
    n = len(lat)

    def pct(p):
        if not n:
            return float("nan")
        return lat[min(n - 1, int(round(p / 100.0 * (n - 1))))]

    rec = {
        "label": args.label,
        "sessions": args.sessions,
        "seconds": args.seconds,
        "max_new": args.max_new,
        **geometry,
        "warm_decode_ms": round(warm_ms, 3),
        "requests": n,
        "steps": steps[0],
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "cores_used": round(cpu / wall, 2) if wall else None,
        "steps_per_s": round(steps[0] / wall, 1) if wall else None,
        "requests_per_s": round(n / wall, 2) if wall else None,
        "lat_ms_mean": round(statistics.mean(lat), 3) if n else None,
        "lat_ms_p50": round(pct(50), 3),
        "lat_ms_p95": round(pct(95), 3),
        "lat_ms_p99": round(pct(99), 3),
        "lat_ms_max": round(lat[-1], 3) if n else None,
        "rss_mb_before": round(rss0, 1),
        "rss_peak_mb": round(hwm, 1),
        "rss_peak_delta_mb": round(hwm - hwm0, 1),
        "warm_output": warm,
    }
    text = json.dumps(rec, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
