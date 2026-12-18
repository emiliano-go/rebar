"""Regression gates for unified MCP routing, profiles, and entity binding."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mcp_client as mc  # noqa: E402


def fn(name, description, props=None, required=()):
    return {"type": "function", "function": {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": props or {},
                       "required": list(required)},
    }}


class FakeCtl:
    def __init__(self, settings=None):
        self.data = tempfile.mkdtemp()
        self.settings = settings or {}

    def _settings_load(self):
        return dict(self.settings)

    def _settings_save(self, settings):
        self.settings = dict(settings)


fails = 0


def check(label, ok, seen=""):
    global fails
    if not ok:
        fails += 1
    print("%-4s %-58s -> %s" % ("ok" if ok else "FAIL", label, seen))


# --- context ranking: a shared verb must not drown the distinguishing noun ---
TOOLS = [
    fn("mcp__github__search_repositories", "Search repositories."),
    fn("mcp__github__search_issues", "Search issues."),
    fn("mcp__github__search_commits", "Search commits."),
    fn("mcp__github__search_code", "Search code."),
]
ranked, _ = mc.discover("search github repositories for rebar", TOOLS)
check("name context picks search_repositories",
      bool(ranked) and ranked[0][2] == "mcp__github__search_repositories",
      [r[2] for r in ranked[:3]])


# --- profile tiers ---
make = fn("mcp__demo__make_note", "Make a note in the workspace")
erase = fn("mcp__demo__erase_note", "Erase a note permanently")
catalogue = [make, erase]

def permits(profile, custom=None, tool=None):
    settings = {"mcp_profile": profile}
    if custom is not None:
        settings["mcp_profiles"] = custom
    permit, info = mc.profile_permit(FakeCtl(settings))
    return permit(tool)

check("read profile hides writes", not permits("read", tool=mc._fn(make)))
check("write profile permits writes", permits("write", tool=mc._fn(make)))
check("write profile hides destructive", not permits("write", tool=mc._fn(erase)))
check("danger profile permits destructive", permits("danger", tool=mc._fn(erase)))
custom = {"only_make": {"tiers": ["write"], "allow": ["mcp__demo__make_*"]}}
check("custom profile allow pattern", permits("only_make", custom, mc._fn(make)))
check("custom profile denies unmatched", not permits("only_make", custom, mc._fn(erase)))

# --- an allowed tool must not silently replace a blocked best match ---
ctl = FakeCtl({"mcp_profile": "write"})
got = mc.turn(ctl, "use demo to erase note hello", catalogue,
              [{"role": "user", "content": "use demo to erase note hello"}],
              permit=mc.profile_permit(ctl)[0])
check("blocked best match refuses instead of substituting",
      got is not None and not (got.get("tool_calls") or [])
      and "does not permit" in (got.get("content") or ""),
      (got or {}).get("content", "")[:80])

# --- entity repair: a label owns one token, not the rest of the sentence ---
repo_tool = {
    "name": "mcp__codeberg__repo_issues",
    "description": "Issues in a Codeberg repository.",
    "parameters": {"type": "object", "required": ["owner", "repo"],
                   "properties": {"owner": {"type": "string"},
                                  "repo": {"type": "string"},
                                  "state": {"type": "string",
                                            "enum": ["open", "closed", "all"]}}},
}
args, missing, _sources = mc._repair_entities(
    "show codeberg issues for owner forgejo repo forgejo", repo_tool,
    {"owner": "forgejo repo forgejo", "repo": "forgejo",
     "state": "owner forgejo repo forgejo"}, [], {}, [])
check("label binding keeps one entity token",
      args.get("owner") == "forgejo" and args.get("repo") == "forgejo"
      and "state" not in args and not missing, args)
args, missing, _sources = mc._repair_entities(
    "show codeberg issues for forgejo/forgejo", repo_tool,
    {}, ["owner", "repo"], {}, [])
check("owner/repo pair binds both values",
      args.get("owner") == "forgejo" and args.get("repo") == "forgejo"
      and not missing, args)

# --- the server noun is what lets MCP win against a record keyword ---
hits = mc.explicit_tool_context(
    "show codeberg issues", "mcp__codeberg__repo_issues", ["issues", "issue"])
check("MCP server noun overrides record keyword", "codeberg" in hits, hits)
hits = mc.explicit_tool_context("show my issues", "mcp__codeberg__repo_issues",
                                ["issues", "issue"])
check("generic issue request does not name MCP", not hits, hits)


# --- SQL read tools are reads, not writers -------------------------------
read_q = {"name": "read_query",
          "description": "Execute a SELECT query on the SQLite database",
          "parameters": {"type": "object",
                         "properties": {"query": {"type": "string"}},
                         "required": ["query"]}}
write_q = {"name": "insert_row",
           "description": "Execute an INSERT query on the SQLite database",
           "parameters": {"type": "object",
                          "properties": {"query": {"type": "string"}},
                          "required": ["query"]}}
drop_q = {"name": "drop_table",
          "description": "Drop a table permanently",
          "parameters": {"type": "object", "properties": {}}}
check("select-only SQL tool is a read", mc.tool_risk(read_q) == "read",
      mc.tool_risk(read_q))
check("SQL writer is not a read", mc.tool_risk(write_q) == "write",
      mc.tool_risk(write_q))
check("destructive SQL tool stays destructive",
      mc.tool_risk(drop_q) == "destructive", mc.tool_risk(drop_q))
check("read profile permits select-only SQL", permits("read", tool=read_q))

# --- a SQL statement is one argument, commas included --------------------
args, missing = mc._extract_python(
    None,
    "read the notes table with the query SELECT id, title FROM notes ORDER BY id",
    read_q)
check("SQL argument keeps the whole statement",
      args.get("query") == "SELECT id, title FROM notes ORDER BY id"
      and not missing, args)

# --- a URL is evidence for a url parameter, not for an element one ------
browser = [
    fn("browser_navigate", "Navigate to a URL",
       {"url": {"type": "string", "description": "The URL to navigate to"}},
       ["url"]),
    fn("browser_snapshot", "Capture accessibility snapshot of the current page",
       {"target": {"type": "string",
                   "description": "Element reference from the page snapshot"},
        "depth": {"type": "number"}}, []),
    fn("browser_tabs", "List, create, close, or select a browser tab.",
       {"action": {"type": "string"}, "url": {"type": "string"}}, ["action"]),
]
ranked, _delta = mc.discover("Open http://127.0.0.1:8765/ in the browser",
                             browser)
check("URL request picks the tool that requires a url",
      bool(ranked) and ranked[0][2] == "browser_navigate",
      [r[2] for r in ranked[:3]])
snap = [t for t in browser if t["function"]["name"] == "browser_snapshot"][0]
args, _missing = mc._extract_python(
    None, "snapshot the page at http://127.0.0.1:8765/", snap["function"])
check("URL never binds to an element argument", "target" not in args, args)
nav = browser[0]["function"]
args, _missing = mc._extract_python(
    None, "open http://127.0.0.1:8765/", nav)
check("URL binds to the url argument",
      args.get("url") == "http://127.0.0.1:8765/", args)

# --- an executed host call is still visible to the naming rule ----------
class _Host:
    routes = {"read_query": ("sqlite", "read_query")}

    def call(self, name, arguments, permit=None):
        return {"content": "42", "structuredContent": None,
                "isError": False, "server": "sqlite", "tool": name}


_saved = mc._host_for
mc._host_for = lambda controller: _Host()
try:
    out = mc._host_drive(
        FakeCtl({}),
        {"content": "", "trace": "",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "read_query",
                                      "arguments": "{}"}}]},
        [], [])
finally:
    mc._host_for = _saved
check("executed host call is reported for the naming rule",
      out.get("tool_calls") is None and out.get("executed")
      and out["executed"][0]["function"]["name"] == "read_query"
      and out.get("content") == "42", out)

# --- a configured host is a reason to take the repo turn path -----------
import api_mcp_turn as amt  # noqa: E402
check("MCP host configured from settings",
      amt.mcp_host_configured(
          FakeCtl({"mcp_servers": [{"name": "x", "command": ["y"]}]})))
check("no MCP servers means no host turn",
      not amt.mcp_host_configured(FakeCtl({})))
_saved_tools = amt.MCP_TOOLS
try:
    amt.MCP_TOOLS = True
    check("configured host can own a turn",
          amt.mcp_can_own_turn(
              FakeCtl({"mcp_servers": [{"name": "x", "command": ["y"]}]})))
    amt.MCP_TOOLS = False
    check("flag off means the host cannot own a turn",
          not amt.mcp_can_own_turn(
              FakeCtl({"mcp_servers": [{"name": "x", "command": ["y"]}]})))
finally:
    amt.MCP_TOOLS = _saved_tools

print("\n%d case(s) failed" % fails)
sys.exit(1 if fails else 0)
