#!/usr/bin/env python3
"""Metric label cardinality is bounded even when the labels are attacker-led.

A 404 path is echoed into a metric label. Without a cap, a client that asks
for a million different paths grows the process's metric dict by a million
entries; the cap folds the tail into one overflow series instead.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rebar_ops  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:140]))
    if not cond:
        fails += 1


m = rebar_ops.Metrics()
m.MAX_SERIES = 5
for i in range(200):
    m.inc("rebar_http_total", {"code": "404", "path": "/p%d" % i})
gate("counter series stay at the cap plus one overflow",
     len(m._counters) <= 6, len(m._counters))
gate("the overflow series counts the rest",
     sum(v for (name, labels), v in m._counters.items()
         if dict(labels).get("overflow")) == 200 - 5,
     [(dict(l), v) for (n, l), v in m._counters.items()][-3:])

for i in range(200):
    m.observe("rebar_request_seconds", 0.01, {"path": "/o%d" % i})
gate("histogram series stay at the cap plus one overflow",
     len(m._hists) <= 6, len(m._hists))
text = m.render()
gate("the exposition still renders", "rebar_http_total" in text
     and 'overflow="1"' in text, text[:120])

print("METRICS-BOUND %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
