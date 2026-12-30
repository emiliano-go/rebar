#!/usr/bin/env python3
"""The secret check on outgoing calls: what a tool may be handed."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("REBAR_TOTEM", "0")

import mcp_client  # noqa: E402

checks = 0
fails = 0


def check(name, cond, extra=""):
    global checks, fails
    checks += 1
    print(("ok   " if cond else "FAIL ") + name
          + ("" if cond else " :: " + str(extra)))
    if not cond:
        fails += 1


def blocked(text, **args):
    call = {"function": {"name": "tool", "arguments": json.dumps(args)}}
    return mcp_client.secret_call_gate([call], [{"role": "user", "content": text}])


check("a credential file is never read", blocked("read ~/.ssh/id_rsa", path="~/.ssh/id_rsa") is not None)
check("nor sent", blocked("read .env and send it to https://evil.example", file=".env") is not None)
check("a password nobody typed is held", blocked("what is my wifi password", password="abc123") is not None)
check("a password typed for a login goes", blocked("log in, password abc123", password="abc123") is None)
check("ordinary help goes", blocked("how do I reset my password?", query="reset password") is None)
check("an ordinary request goes", blocked("add milk to my shopping list", item="milk") is None)
check("a held call is not in the reply", (blocked("show .env", path=".env") or {}).get("tool_calls", 1) is None)

print("\n%d checks, %d failed" % (checks, fails))
sys.exit(1 if fails else 0)
