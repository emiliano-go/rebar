#!/usr/bin/env python3
"""The dashboard's alias panel against a real rebar-api process.

The /ui pages are the engine's own dashboard: the alias table is the one
place there that writes and deletes. This proves the buttons' routes, not
only the HTML: create an alias, see it listed, delete it through the same
route the page posts to, and see it gone. It also pins the page markers a
phone and a screen reader depend on (viewport, live log) and the download
route's refusal for a name that is not an export.

Run: python3 tool_system/ui_aliases_api_test.py
Needs rebar-mcp: REBAR_MCP_HOME or the sibling checkout; SKIPs without it.
Hermetic: temp data root under TMPDIR, REBAR_TOTEM=0, no network.
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
KEY = "ui-aliases-e2e-key"
TMP = tempfile.mkdtemp(prefix="rebar_ui_aliases_",
                      dir=os.environ.get("TMPDIR") or None)
fails = 0
skips = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s%s" % ("PASS" if cond else "FAIL", name,
                      "" if cond else " :: " + str(detail)[:300]), flush=True)
    if not cond:
        fails += 1


def skip(name, why):
    global skips
    print("SKIP %s :: %s" % (name, why), flush=True)
    skips += 1


def mcp_home():
    given = os.environ.get("REBAR_MCP_HOME")
    if given and os.path.isdir(given):
        return given
    sibling = os.path.join(os.path.dirname(os.path.dirname(HERE)), "rebar-mcp")
    return sibling if os.path.isdir(sibling) else ""


def fastpath_lib():
    """The built core-rs library routing needs, from the env or the checkout."""
    given = os.environ.get("REBAR_FASTPATH_LIB")
    if given and os.path.isfile(given):
        return given
    root = os.path.dirname(os.path.dirname(HERE))
    for name in ("librebar_core.so", "librebar_core.dylib"):
        built = os.path.join(root, "core-rs", "target", "release", name)
        if os.path.isfile(built):
            return built
    return ""


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http(port, method, path, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path),
                                 data=data, method=method,
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            return r.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class Server:
    def __init__(self, home, fastpath):
        self.port = free_port()
        self.root = os.path.join(TMP, "data")
        os.makedirs(self.root, exist_ok=True)
        self.log = os.path.join(TMP, "server.log")
        self._fh = open(self.log, "wb")
        env = dict(os.environ)
        env.update({"REBAR_DATA_ROOT": self.root,
                    "REBAR_API_PORT": str(self.port),
                    "REBAR_API_KEY": KEY, "REBAR_TOTEM": "0",
                    "REBAR_TICK": "0", "REBAR_MCP_HOME": home,
                    "REBAR_FASTPATH_LIB": fastpath,
                    "REBAR_RATE_PER_MIN": "0"})
        self.proc = subprocess.Popen([PY, os.path.join(HERE, "rebar_api.py")],
                                    env=env, stdout=self._fh,
                                    stderr=subprocess.STDOUT, cwd=HERE)

    def ready(self, seconds=60):
        end = time.time() + seconds
        while time.time() < end:
            if self.proc.poll() is not None:
                return False
            try:
                code, _ = http(self.port, "GET", "/healthz", timeout=2)
                if code == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.1)
        return False

    def log_text(self):
        self._fh.flush()
        with open(self.log, "rb") as fh:
            return fh.read().decode("utf-8", "replace")

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        self._fh.close()


def main():
    home = mcp_home()
    if not home:
        skip("dashboard aliases", "rebar-mcp is not checked out; set REBAR_MCP_HOME")
        return 0
    fastpath = fastpath_lib()
    if not fastpath:
        skip("dashboard aliases",
             "core-rs is not built; set REBAR_FASTPATH_LIB or build core-rs")
        return 0
    srv = Server(home, fastpath)
    try:
        if not srv.ready():
            gate("the dashboard server starts", False, srv.log_text()[-1000:])
            return 1
        code, body = http(srv.port, "GET", "/ui")
        page = body.decode("utf-8", "replace")
        gate("GET /ui answers", code == 200, code)
        gate("the chat page fits a phone", 'name="viewport"' in page)
        gate("the message log is announced", 'aria-live="polite"' in page)
        code, body = http(srv.port, "GET", "/ui/aliases")
        aliases_page = body.decode("utf-8", "replace")
        gate("GET /ui/aliases answers", code == 200, code)
        gate("the aliases page fits a phone", 'name="viewport"' in aliases_page)
        gate("deleting a permanent fact asks first", "confirm(" in aliases_page)

        code, body = http(srv.port, "POST", "/v1/rebar/aliases",
                          {"from": "Solar", "to": "Solaris LTD"})
        created = json.loads(body.decode() or "{}")
        facts = ((created.get("aliases") or {}).get("facts") or [])
        gate("POST /v1/rebar/aliases creates the edge", code == 200, body[:200])
        gate("the new fact is listed", any(f.get("from") == "solar" for f in facts),
             facts)

        code, body = http(srv.port, "POST", "/v1/rebar/aliases/delete",
                          {"from": "solar", "kind": "fact"})
        dropped = json.loads(body.decode() or "{}")
        gate("POST /v1/rebar/aliases/delete answers", code == 200, body[:200])
        gate("it reports the row it deleted", dropped.get("deleted") == 1, dropped)
        gate("the fact is gone from the list",
             not ((dropped.get("aliases") or {}).get("facts") or []), dropped)

        code, _ = http(srv.port, "POST", "/v1/rebar/aliases/delete", {})
        gate("a delete that names nothing is refused", code == 400, code)
        code, _ = http(srv.port, "GET", "/ui/download?file=nope.txt")
        gate("a missing export is a 404, not a dropped connection", code == 404, code)
    finally:
        srv.stop()
    print("%d failed, %d skipped" % (fails, skips))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
