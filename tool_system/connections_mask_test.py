#!/usr/bin/env python3
"""Saved MCP server details are redacted before the browser sees them.

The env and header VALUES were already hidden, but a command line, an argument
and a URL query carry credentials just as often. These gates pin the redaction.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import dashboard_connections as dc  # noqa: E402

fails = 0


def gate(name, cond, detail=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:140]))
    if not cond:
        fails += 1


masked = dc._mask_server({
    "name": "probe",
    "command": "mcp-server --token abc123 --port 7",
    "args": ["--api-key", "xyz789"],
    "url": "https://user:pass@example.test/mcp?api_key=secretq&x=1",
    "env": {"SERVICE_TOKEN": "envsecret"},
    "headers": {"Authorization": "Bearer headersecret"},
})
blob = repr(masked)
gate("the env value is absent", "envsecret" not in blob, blob)
gate("the header value is absent", "headersecret" not in blob, blob)
gate("the command's token is absent", "abc123" not in blob, blob)
gate("the argument's key is absent", "xyz789" not in blob, blob)
gate("the URL password and query value are absent",
     "pass" not in masked["url"] and "secretq" not in masked["url"],
     masked["url"])
gate("the URL keeps its host and path",
     "example.test" in masked["url"] and "/mcp" in masked["url"],
     masked["url"])
gate("env and header NAMES are still shown",
     masked["envKeys"] == ["SERVICE_TOKEN"]
     and masked["headerKeys"] == ["Authorization"], masked)
gate("a plain argument is untouched",
     dc._mask_server({"args": ["--port", "7"]})["args"] == ["--port", "7"])

red = dc._redact_obj({"token": "abc", "nested": {"password": "p"},
                     "plain": "hello", "list": [{"secret": "s"}]})
gate("credential-shaped keys are masked recursively",
     red == {"token": "<redacted>", "nested": {"password": "<redacted>"},
             "plain": "hello", "list": [{"secret": "<redacted>"}]}, red)

print("CONNECTIONS-MASK %s" % ("OK" if not fails else "FAILED %d" % fails))
sys.exit(1 if fails else 0)
