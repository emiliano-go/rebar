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

print("\n%d case(s) failed" % fails)
sys.exit(1 if fails else 0)
