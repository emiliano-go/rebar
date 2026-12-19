#!/usr/bin/env python3
"""The dashboard's MCP connection surface cannot be turned into SSRF.

A connection URL is a dashboard user's input and the engine fetches it. These
gates pin the guard: only http(s), every resolved address checked, private and
local targets refused unless the operator allows them, and a redirect never
followed (a checked URL must not become an unchecked one).

The same surface owns child processes and background refresh state, so the
last gates pin their lifecycle: concurrent callers share one client instead
of leaking the losers, and a failed cache write cannot wedge a refresh slot.

Run: python3 tool_system/dashboard_connections_sec_test.py
"""
import http.server
import os
import sys
import tempfile
import threading
import time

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

# --- client and refresh state lifecycle ---------------------------------
class _FakeClient:
    """A stdio client that spawns nothing and records its own close."""
    made = []

    def __init__(self, *args, **kwargs):
        self.closed = False
        _FakeClient.made.append(self)

    def connect(self):
        time.sleep(0.05)      # widen the window two creators can race in

    def close(self):
        self.closed = True


_real_stdio = dc.mcp_host.StdioClient
dc.mcp_host.StdioClient = _FakeClient
try:
    dc._CLIENTS.clear()
    probe = {"name": "probe", "transport": "stdio", "command": "fake-server"}
    workers = [threading.Thread(target=dc._client_for, args=(probe,))
               for _ in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    with dc._LOCK:
        cached = list(dc._CLIENTS.values())
    leaked = [c for c in _FakeClient.made
              if not c.closed and not any(c is v for v in cached)]
    gate("concurrent client creation leaks no child", not leaked,
         "%d made, %d cached, %d leaked"
         % (len(_FakeClient.made), len(cached), len(leaked)))
finally:
    dc.mcp_host.StdioClient = _real_stdio
    with dc._LOCK:
        for _client in dc._CLIENTS.values():
            _client.close()
        dc._CLIENTS.clear()


def _refuse_write(*args, **kwargs):
    raise OSError("disk full")


_real_save, _real_fetch = dc._save_cache, dc._fetch_connection
dc._save_cache = _refuse_write
dc._fetch_connection = lambda *args, **kwargs: []
probe_dir = tempfile.mkdtemp(prefix="rebar-dc-")
try:
    dc._REFRESHING.add("probe-id")
    try:
        dc._refresh_one(probe_dir, {"id": "probe-id"})
        raised = False
    except OSError:
        raised = True
    gate("a failed cache save still releases the refresh slot",
         raised and "probe-id" not in dc._REFRESHING,
         "raised=%s slots=%s" % (raised, sorted(dc._REFRESHING)))
finally:
    dc._save_cache, dc._fetch_connection = _real_save, _real_fetch
    dc._REFRESHING.discard("probe-id")
    import shutil
    shutil.rmtree(probe_dir, ignore_errors=True)

print("\n%d case(s) failed" % len(FAILS))
sys.exit(1 if FAILS else 0)
