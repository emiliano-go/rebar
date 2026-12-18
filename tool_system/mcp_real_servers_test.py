#!/usr/bin/env python3
"""Real MCP server integration test, offline-reproducible with installed binaries.

This is the non-stub half of the MCP extension sweep: it speaks the real
stdio protocol to public open-source servers instead of a fixture. Every
server is optional, so a checkout without them skips instead of failing.

Environment:
  REBAR_MCP_SQLITE_BIN      path to `mcp-server-sqlite` (PyPI mcp-server-sqlite)
  REBAR_MCP_GITHUB_BIN      path to the GitHub MCP server's stdio entry
                           (`mcp-server-github`); tools/list only, never a call
  REBAR_MCP_PLAYWRIGHT_BIN  path to `playwright-mcp` (@playwright/mcp)
  REBAR_MCP_CHROMIUM        browser executable for playwright (e.g. /usr/bin/chromium)

Run from the repo root with TMPDIR on a scratch filesystem:
  TMPDIR=/var/tmp .venv/bin/python tool_system/mcp_real_servers_test.py
"""
import os
import sqlite3
import sys
import tempfile
import threading
import http.server

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")

import mcp_host  # noqa: E402

fails = 0
ran = 0


def check(name, cond, extra=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)[:300]))
    if not cond:
        fails += 1


def skip(name, why):
    print("skip %s :: %s" % (name, why))


tmp = tempfile.mkdtemp(prefix="rebar-mcp-real-")
pins = os.path.join(tmp, "pins.json")

sqlite_bin = os.environ.get("REBAR_MCP_SQLITE_BIN", "").strip()
if sqlite_bin and os.path.exists(sqlite_bin):
    db = os.path.join(tmp, "probe.db")
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, title TEXT)")
    con.executemany("INSERT INTO notes (title) VALUES (?)",
                    [("alpha",), ("beta",)])
    con.commit()
    con.close()
    host = mcp_host.Host(
        [{"name": "sqlite", "command": [sqlite_bin, "--db-path", db],
          "allow": ["read_query", "list_tables"]}],
        pins_path=pins, timeout=60)
    try:
        delta = host.connect_all()
        ran += 1
        check("sqlite: tools/list exposes read_query",
              "read_query" in host.routes, sorted(host.routes))
        check("sqlite: allow list is honoured",
              "write_query" not in host.routes, sorted(host.routes))
        check("sqlite: fresh pin file reports the catalogue as added",
              len(delta["added"]) == 2 and not delta["removed"], delta)
        res = host.call("read_query",
                        {"query": "SELECT id, title FROM notes ORDER BY id"})
        check("sqlite: read_query returns the rows",
              not res.get("isError") and "alpha" in (res.get("content") or "")
              and "beta" in (res.get("content") or ""), res)
        res = host.call("list_tables", {})
        check("sqlite: list_tables names the table",
              "notes" in (res.get("content") or ""), res)
    finally:
        host.close()
else:
    skip("sqlite real server", "set REBAR_MCP_SQLITE_BIN")

github_bin = os.environ.get("REBAR_MCP_GITHUB_BIN", "").strip()
if github_bin and os.path.exists(github_bin):
    host = mcp_host.Host([{"name": "github", "command": [github_bin],
                           "allow": ["search_repositories"]}],
                         pins_path=pins, timeout=60)
    try:
        host.connect_all()
        ran += 1
        check("github: tools/list works without a token",
              "search_repositories" in host.routes, sorted(host.routes))
    finally:
        host.close()
else:
    skip("github real server", "set REBAR_MCP_GITHUB_BIN")

playwright_bin = os.environ.get("REBAR_MCP_PLAYWRIGHT_BIN", "").strip()
chromium = os.environ.get("REBAR_MCP_CHROMIUM", "").strip()
if playwright_bin and os.path.exists(playwright_bin) and chromium:
    page_dir = os.path.join(tmp, "www")
    os.makedirs(page_dir, exist_ok=True)
    with open(os.path.join(page_dir, "index.html"), "w") as fh:
        fh.write("<html><head><title>MCP Probe</title></head>"
                 "<body><h1>Hello MCP</h1></body></html>")

    class _Quiet(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=page_dir, **kw)

        def log_message(self, *a):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Quiet)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = "http://127.0.0.1:%d/" % httpd.server_address[1]
    host = mcp_host.Host(
        [{"name": "playwright",
          "command": [playwright_bin, "--headless", "--isolated",
                      "--executable-path", chromium,
                      "--output-dir", os.path.join(tmp, "pw-out")],
          "allow": ["browser_navigate", "browser_snapshot"]}],
        pins_path=pins, timeout=120)
    try:
        host.connect_all()
        ran += 1
        res = host.call("browser_navigate", {"url": url})
        check("playwright: navigate reaches a local page",
              not res.get("isError")
              and "MCP Probe" in (res.get("content") or ""), res)
        res = host.call("browser_snapshot", {})
        check("playwright: snapshot reads the page",
              not res.get("isError") and "Hello MCP" in (res.get("content") or ""),
              res)
    finally:
        host.close()
        httpd.shutdown()
else:
    skip("playwright real server",
         "set REBAR_MCP_PLAYWRIGHT_BIN and REBAR_MCP_CHROMIUM")

print("\n%d real server check(s) ran, %d failed" % (ran, fails))
sys.exit(1 if fails else 0)
