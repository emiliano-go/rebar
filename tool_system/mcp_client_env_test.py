#!/usr/bin/env python3
"""The MCP child gets workspace configuration, never credentials.

The REBAR tool server is spawned over stdio from this process. Before the
scrub it inherited the whole environment, so every model/cloud key the engine
was started with was readable from the child (and from any MCP server the
dashboard later launched). This pins the scrub: credential-shaped names and
DSH_* go, REBAR_*/PYTHONPATH and the plain process facts stay.

Run: python3 tool_system/mcp_client_env_test.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from rebartools import mcp_client  # noqa: E402

FAILS = []


def gate(name, cond, detail=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:160]))
    if not cond:
        FAILS.append(name)


PARENT = {
    "PATH": "/usr/bin",
    "HOME": "/home/eclipse",
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "HTTP_PROXY": "http://proxy:3128",
    "PYTHONPATH": "/old/path",
    "REBAR_POLICY": "{}",
    "REBAR_DATA_ROOT": "/data/root",
    "REBAR_CHAT_USER": "alice",
    "REBAR_API_KEY": "engine-key",
    "REBAR_API_KEYS": "tok=alice",
    "DEEPSEEK_API_KEY": "sk-deepseek",
    "OPENAI_API_KEY": "sk-openai",
    "HF_TOKEN": "hf-token",
    "AWS_SECRET_ACCESS_KEY": "aws-secret",
    "GITHUB_TOKEN": "gh-token",
    "DSH_SESSION_ID": "session-1",
    "UNRELATED": "kept",
}

ENV = mcp_client.child_env(PARENT)

gate("a model API key is dropped", "DEEPSEEK_API_KEY" not in ENV, ENV.keys())
gate("another provider key is dropped", "OPENAI_API_KEY" not in ENV)
gate("a hub token is dropped", "HF_TOKEN" not in ENV)
gate("a cloud secret is dropped", "AWS_SECRET_ACCESS_KEY" not in ENV)
gate("a forge token is dropped", "GITHUB_TOKEN" not in ENV)
gate("a DSH_* fact is dropped", "DSH_SESSION_ID" not in ENV)
gate("the engine's own API keys are dropped",
     "REBAR_API_KEY" not in ENV and "REBAR_API_KEYS" not in ENV)
gate("workspace configuration survives",
     ENV.get("REBAR_POLICY") == "{}" and ENV.get("REBAR_DATA_ROOT") == "/data/root")
gate("the workspace user survives", ENV.get("REBAR_CHAT_USER") == "alice")
gate("PYTHONPATH survives for the explicit override",
     ENV.get("PYTHONPATH") == "/old/path")
gate("PATH/HOME/locale survive",
     ENV.get("PATH") == "/usr/bin" and ENV.get("HOME") == "/home/eclipse"
     and ENV.get("LANG") == "C.UTF-8")
gate("proxy routing survives", ENV.get("HTTP_PROXY") == "http://proxy:3128")
gate("an ordinary variable survives", ENV.get("UNRELATED") == "kept")

# The real spawn environment adds the checkout paths after the scrub.
client = mcp_client.Client()
real, home = client._env()
parts = (real.get("PYTHONPATH") or "").split(os.pathsep)
gate("the child's PYTHONPATH starts with the MCP home and the rebar root",
     parts[:2] == [home, mcp_client._rebar_root()], parts[:3])
inherited = [p for p in (os.environ.get("PYTHONPATH") or "").split(os.pathsep)
             if p]
gate("the child's PYTHONPATH keeps the inherited tail",
     all(p in parts for p in inherited), parts)
gate("the child's PYTHONPATH has no duplicate entries",
     len(parts) == len(set(parts)), parts)
gate("REBAR_MCP_HOME points at the checkout", real.get("REBAR_MCP_HOME") == home)

# A deliberately supplied variable is the caller's decision: passing a parent
# without the key leaves it absent, and nothing re-adds it behind their back.
gate("the scrub never adds a credential back",
     not any(k in real for k in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "HF_TOKEN")))

print("\n%d case(s) failed" % len(FAILS))
sys.exit(1 if FAILS else 0)
