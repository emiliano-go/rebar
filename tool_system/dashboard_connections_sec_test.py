#!/usr/bin/env python3
"""The dashboard's MCP connection surface cannot be turned into SSRF.

A connection URL is a dashboard user's input and the engine fetches it. These
gates pin the guard: only http(s), every resolved address checked, private and
local targets refused unless the operator allows them, and a redirect never
followed (a checked URL must not become an unchecked one).

Run: python3 tool_system/dashboard_connections_sec_test.py
"""
import http.server
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dashboard_connections as dc  # noqa: E402

FAILS = []


def gate(name, cond, detail=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        FAILS.append(name)


def refused(url, needle=""):
    try:
        dc._check_http_url(url)
    except ValueError as exc:
        return needle in str(exc)
    return False


gate("a non-HTTP scheme is refused", refused("file:///etc/passwd", "http"))
gate("a cloud metadata address is refused",
     refused("http://169.254.169.254/latest/meta-data/", "refused address"))
gate("a private address is refused",
     refused("http://10.1.2.3/", "private or local"))
gate("loopback is refused by default",
     refused("http://127.0.0.1:8791/v1/rebar/records", "private or local"))
gate("a host without a name is refused", refused("http:///x", "host"))

os.environ["REBAR_CONNECTION_HTTP_ALLOW"] = "127.0.0.1,::1"
try:
    gate("an explicitly allowed loopback URL passes",
         dc._check_http_url("http://127.0.0.1:8791/") == "http://127.0.0.1:8791/")
    gate("an allowlisted host does not whitelist another one",
         refused("http://10.9.9.9/", "private or local"))
finally:
    os.environ.pop("REBAR_CONNECTION_HTTP_ALLOW", None)


class _Redirector(http.server.BaseHTTPRequestHandler):
    """302 to the metadata address, and counts what reaches the target."""
    target_hits = []

    def do_POST(self):  # noqa: N802 - the stdlib name
        self.send_response(302)
        self.send_header("Location", "http://169.254.169.254/latest/meta-data/")
        self.end_headers()

    def log_message(self, *args):
        pass


class _Target(http.server.BaseHTTPRequestHandler):
    hits = []

    def do_POST(self):  # noqa: N802
        _Target.hits.append(self.path)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"jsonrpc":"2.0","id":1,"result":{}}')

    def log_message(self, *args):
        pass


def _serve(handler):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


os.environ["REBAR_CONNECTION_HTTP_ALLOW"] = "127.0.0.1"
redirector = _serve(_Redirector)
target = _serve(_Target)
try:
    try:
        dc._HttpMcp("http://127.0.0.1:%d/mcp" % redirector.server_address[1], timeout=3)
        outcome = "connected"
    except ValueError as exc:
        outcome = str(exc)
    gate("a redirect is refused instead of followed",
         "redirects are not followed" in outcome, outcome)
    gate("the redirect target was never contacted", _Target.hits == [], _Target.hits)
finally:
    redirector.shutdown()
    target.shutdown()
    os.environ.pop("REBAR_CONNECTION_HTTP_ALLOW", None)

# The server configuration path validates before a client is ever built.
try:
    dc._server_config("/tmp/does-not-matter",
                      {"transport": "http", "url": "http://127.0.0.1:9/"})
    outcome = "accepted"
except ValueError as exc:
    outcome = str(exc)
gate("_server_config refuses a loopback HTTP server", "private or local" in outcome,
     outcome)

print("\n%d case(s) failed" % len(FAILS))
sys.exit(1 if FAILS else 0)
