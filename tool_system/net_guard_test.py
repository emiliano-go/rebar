#!/usr/bin/env python3
"""The outbound URL guard: user-supplied addresses cannot reach the host.

No request is made here - the guard decides before a socket exists - so the
suite is hermetic and only needs the resolver the machine already has.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import net_guard  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:140]))
    if not cond:
        fails += 1


def refused(url):
    try:
        net_guard.guard_url(url)
        return False, "allowed"
    except ValueError as exc:
        return True, str(exc)


for url in ("http://127.0.0.1:8080/v1",
            "http://localhost:8791/healthz",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]:9000/",
            "http://10.0.0.5/",
            "http://192.168.1.1/",
            "ftp://example.com/x",
            "file:///etc/passwd"):
    ok, why = refused(url)
    gate("refused %s" % url, ok, why)

os.environ["REBAR_ALLOWED_PRIVATE_HOSTS"] = "localhost"
try:
    ok, why = refused("http://localhost:8888/search")
    gate("an explicitly allowed private host passes", not ok, why)
finally:
    os.environ.pop("REBAR_ALLOWED_PRIVATE_HOSTS", None)

os.environ["REBAR_ALLOW_PRIVATE_CONNECTIONS"] = "1"
try:
    ok, why = refused("http://127.0.0.1:8888/")
    gate("the operator switch allows private addresses", not ok, why)
finally:
    os.environ.pop("REBAR_ALLOW_PRIVATE_CONNECTIONS", None)

print("NET-GUARD %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
