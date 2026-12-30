#!/usr/bin/env python3
"""Harvest MCP-Atlas tool descriptions/schemas from the sandbox.

The agent-environment container serves POST /list-tools returning
every tool's {name, description, inputSchema}. This saves that raw
list to /data/mcp-atlas-dataset/tools_list.json, which agent_bench
(--only mcp_atlas) and train_reranker.py pick up automatically for
full-fidelity specs instead of name-only stubs.

Prereqs: the atlas image running locally, e.g.
  docker run -d --name mcp-atlas-env -p 127.0.0.1:1984:1984 \\
      -e SANDBOX_AUTH_TOKEN=<token> ghcr.io/scaleapi/mcp-atlas:1.2.8
  python3 harvest_atlas_specs.py --token <token>

No tool is ever called; this only lists definitions.
"""
from core_py.loud import fell_back as _fell_back
import argparse
import json
import os
import sys
import time
import urllib.request


def _request(url, token, method="GET", timeout=30):
    req = urllib.request.Request(url, method=method)
    req.add_header("Authorization", "Bearer %s" % token)
    if method == "POST":
        req.add_header("Content-Type", "application/json")
        req.data = b"{}"
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:1984")
    ap.add_argument("--token", default=os.environ.get(
        "SANDBOX_AUTH_TOKEN", ""))
    ap.add_argument("--out", default="/data/mcp-atlas-dataset/tools_list.json")
    ap.add_argument("--wait-s", type=int, default=600)
    args = ap.parse_args(argv)
    if not args.token:
        print("no token: pass --token or set SANDBOX_AUTH_TOKEN",
              file=sys.stderr)
        return 2
    deadline = time.time() + args.wait_s
    while True:
        try:
            _request(args.url + "/", args.token, "GET", timeout=10)
            break
        except Exception:
            _fell_back()
            if time.time() > deadline:
                print("sandbox did not become healthy in %ds" % args.wait_s,
                      file=sys.stderr)
                return 1
            time.sleep(10)
    tools = _request(args.url + "/list-tools", args.token, "POST")
    if not isinstance(tools, list):
        print("unexpected /list-tools payload: %r" % type(tools),
              file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(tools, fh)
    print("wrote %d tools to %s" % (len(tools), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
