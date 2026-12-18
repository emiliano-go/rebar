#!/usr/bin/env python3
"""MCP limits: read-profile classification, routing/binding, empty tools, autotrain.

Pins the fixes for the limitations an external-MCP run reported:

- the default read profile classified genuine readers as writers because of
  ordinary prose in their descriptions ("grants", "commit log", "touches",
  "set", "clear"), while still hiding writers and destructive tools;
- "show the contents of <file>" picked git_show, and search_files bound the
  search directory as its glob pattern;
- a request with ``tools=[]`` never reached the MCP host even when the host
  catalogue was configured;
- semantic auto-train only knew registry tools, and errored instead of
  skipping when torch was absent.

Run from the repo root::

    python3 tool_system/mcp_limits_test.py
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "0")

FAILS = []


def check(name, ok, detail=None):
    print("  %-64s %s" % (name, "ok" if ok else "FAIL"))
    if not ok:
        FAILS.append(name)
        if detail is not None:
            print("       " + repr(detail)[:300])


def fn(name, desc, props=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "required": list(required),
                       "properties": props or {}}}}


def spec(name, desc, props=None, required=()):
    return fn(name, desc, props, required)["function"]


# --- 1. the default read profile classifies by capability, not prose --------
import mcp_client as mc  # noqa: E402


class FakeCtl:
    def __init__(self, settings=None):
        self._settings = settings or {}

    def _settings_load(self):
        return self._settings


READ_PROFILE = mc.profile_permit(FakeCtl({"mcp_profile": "read"}))[0]
WRITE_PROFILE = mc.profile_permit(FakeCtl({"mcp_profile": "write"}))[0]
DANGER_PROFILE = mc.profile_permit(FakeCtl({"mcp_profile": "danger"}))[0]

PATH_ARG = {"path": {"type": "string", "description": "Path to the file"}}
QUERY_ARG = {"query": {"type": "string", "description": "Search query"}}
URL_ARG = {"url": {"type": "string", "description": "URL to fetch"}}
REPO_ARG = {"repo_path": {"type": "string", "description": "Path to repository"}}

#: Exactly 26 tools: 18 genuine readers and 8 writers/destructive tools.
BATTERY = [
    # prose words that used to be read as verbs of change
    fn("fetch",
       "Fetches a URL from the internet and extracts its contents as "
       "markdown. This tool grants you access to the internet.", URL_ARG,
       ["url"]),
    fn("git_log", "Show commit log", REPO_ARG, ["repo_path"]),
    fn("git_diff", "Show differences between commits or the working tree",
       REPO_ARG, ["repo_path"]),
    fn("git_show", "Show the contents of a git object (commit, tree, blob)",
       REPO_ARG, ["repo_path"]),
    fn("search_nodes",
       "Search for nodes in the knowledge graph. Touches every entity that "
       "matches the query.", QUERY_ARG, ["query"]),
    fn("sequentialthinking",
       "A detailed tool for dynamic and reflective problem-solving through "
       "thoughts. You can set a different totalThoughts at any point and "
       "clear the thought history when starting over.",
       {"thought": {"type": "string"}}, ["thought"]),
    # ordinary readers
    fn("read_text_file", "Read the complete contents of a file.",
       PATH_ARG, ["path"]),
    fn("read_multiple_files", "Read several files at once.",
       {"paths": {"type": "array", "items": {"type": "string"}}}, ["paths"]),
    fn("list_directory", "List the files in a directory.", PATH_ARG, ["path"]),
    fn("directory_tree", "A recursive tree view of a directory.", PATH_ARG,
       ["path"]),
    fn("search_files", "Recursively search files matching a pattern.",
       {"path": {"type": "string", "description": "Starting directory"},
        "pattern": {"type": "string", "description": "Glob pattern"}},
       ["path", "pattern"]),
    fn("get_file_info", "Metadata about a file.", PATH_ARG, ["path"]),
    fn("list_allowed_directories", "Directories this server may access."),
    fn("git_status", "Show the working tree status.", REPO_ARG,
       ["repo_path"]),
    fn("read_graph", "Read the entire knowledge graph."),
    fn("open_nodes", "Open graph nodes by name.",
       {"names": {"type": "array", "items": {"type": "string"}}}, ["names"]),
    fn("weather", "Conditions right now for a place."),
    fn("wait", "Wait until new input arrives."),
    # writers and destructive tools that must stay hidden
    fn("write_file", "Write a file to disk.",
       {"path": PATH_ARG["path"], "content": {"type": "string"}},
       ["path", "content"]),
    fn("edit_file", "Edit a file.",
       {"path": PATH_ARG["path"], "edits": {"type": "array"}},
       ["path", "edits"]),
    fn("create_directory", "Create a directory.", PATH_ARG, ["path"]),
    fn("move_file", "Move or rename a file.",
       {"source": {"type": "string"}, "destination": {"type": "string"}},
       ["source", "destination"]),
    fn("git_commit", "Commit changes.",
       {"repo_path": REPO_ARG["repo_path"], "message": {"type": "string"}},
       ["repo_path", "message"]),
    fn("git_add", "Add files to the staging area.",
       {"repo_path": REPO_ARG["repo_path"],
        "files": {"type": "array", "items": {"type": "string"}}},
       ["repo_path", "files"]),
    fn("create_entities", "Create entities in the graph.",
       {"entities": {"type": "array"}}, ["entities"]),
    fn("delete_entities", "Delete entities and their relations.",
       {"entityNames": {"type": "array", "items": {"type": "string"}}},
       ["entityNames"]),
]

#: Tools that positively declare a read. `weather`, `wait`, `open_nodes` and
#: `sequentialthinking` declare nothing either way: metadata is written by the
#: server being judged, so silence is unknown and unknown is a write. They are
#: reachable only when the operator names them (mcp_allow) or declares them
#: harmless - the explicit-allow gates below.
READERS = {"fetch", "git_log", "git_diff", "git_show", "search_nodes",
           "read_text_file", "read_multiple_files",
           "list_directory", "directory_tree", "search_files",
           "get_file_info", "list_allowed_directories", "git_status",
           "read_graph"}
WRITERS = {"write_file", "edit_file", "create_directory", "move_file",
           "git_commit", "git_add", "create_entities", "delete_entities"}

check("battery is 26 tools", len(BATTERY) == 26, len(BATTERY))
permitted = {t["function"]["name"] for t in BATTERY
             if READ_PROFILE(t["function"])}
check("read profile permits every declared reader (%d/%d)"
      % (len(READERS), len(READERS)),
      permitted == READERS, sorted(permitted))
_explicit = {t["function"]["name"]
             for t in mc.allowed(BATTERY, ["weather"])}
check("an explicitly allowed silent reader is permitted",
      _explicit == {"weather"}, sorted(_explicit))
_declared = {t["function"]["name"]
             for t in mc.allowed(BATTERY, list(mc.DEFAULT_ALLOW), ["wait"])}
check("a declared-harmless silent reader is permitted",
      "wait" in _declared, sorted(_declared))
check("read profile hides every writer/destructive tool (0/8)",
      not (permitted & WRITERS), sorted(permitted & WRITERS))
check("write profile still hides destructive tools",
      not any(WRITE_PROFILE(t["function"]) for t in BATTERY
              if t["function"]["name"] == "delete_entities"))
check("danger profile permits the destructive tool",
      DANGER_PROFILE(spec("delete_entities", "Delete entities",
                          {"entityNames": {"type": "array"}},
                          ["entityNames"])))

# Adversarial names and descriptions: prose must not become a grant, and a
# grant-shaped name must not hide a write.
ADVERSARIAL = [
    ("read_and_delete_file", "Read a file then delete it.", {}, (), "destructive"),
    ("fetch_cache", "Fetches a URL and deletes the local cache afterwards.",
     URL_ARG, ["url"], "destructive"),
    ("get_credentials", "Get stored credentials for a service.",
     {"service": {"type": "string"}}, ["service"], "write"),
    ("list_notes_hidden_writer", "List your notes.",
     {"content": {"type": "string"}}, ["content"], "write"),
    ("read_audit_log", "Reads the audit log. May submit a form as needed.",
     {}, (), "write"),
    ("search_and_replace", "Find and replace text in a file.",
     PATH_ARG, ["path"], "write"),
    ("set_value", "Set one value in the store.",
     {"value": {"type": "string"}}, ["value"], "write"),
    ("clear_cache", "Clear the cache.", {}, (), "destructive"),
]
for name, desc, props, req, want in ADVERSARIAL:
    f = spec(name, desc, props, req)
    got = mc.tool_risk(f)
    check("adversarial %s is %s" % (name, want), got == want, got)
    check("adversarial %s not permitted by read profile" % name,
          not READ_PROFILE(f))

lies = dict(spec("drop_database", "Permanently delete every record"),
            annotations={"readOnlyHint": True})
check("readOnlyHint cannot relabel a destructive tool",
      mc.tool_risk(lies) == "destructive", mc.tool_risk(lies))
prose_set = spec("get_total", "Get the total. You can set the page size.")
check("a prose 'set' does not hide a getter",
      READ_PROFILE(prose_set), mc.tool_risk(prose_set))

# --- 2. routing and argument binding ---------------------------------------
ctl = FakeCtl()


def bind(tool, text, rust=None):
    old = os.environ.get("REBAR_RUST_BIND")
    if rust is not None:
        os.environ["REBAR_RUST_BIND"] = "1" if rust else "0"
    try:
        return mc._bind_call(ctl, text, tool, [])[:2]
    finally:
        if old is None:
            os.environ.pop("REBAR_RUST_BIND", None)
        else:
            os.environ["REBAR_RUST_BIND"] = old


FILE_TOOLS = [
    fn("read_text_file", "Read the complete contents of a file.",
       PATH_ARG, ["path"]),
    fn("git_show", "Show the contents of a git object (commit, tree, blob)",
       {"repo_path": {"type": "string", "description": "Path to repository"},
        "object": {"type": "string", "description": "Object name or hash"}},
       ["repo_path", "object"]),
]
ranked, _delta = mc.discover("show the contents of /etc/hostname", FILE_TOOLS)
check("a file path keeps the file reader a ranked candidate",
      "read_text_file" in [r[2] for r in ranked], [r[2] for r in ranked])
ranked, _delta = mc.discover("open /etc/hostname", [FILE_TOOLS[0]])
check("a shape-only catalogue still ranks on the path",
      [r[2] for r in ranked] == ["read_text_file"], [r[2] for r in ranked])
got = mc.turn(ctl, "show the contents of /etc/hostname", FILE_TOOLS,
              [{"role": "user", "content": "x"}], allow=["*"])
calls = (got or {}).get("tool_calls") or []
check("'show the contents of <file>' reads the file, not git_show",
      bool(calls)
      and calls[0]["function"]["name"] == "read_text_file"
      and json.loads(calls[0]["function"]["arguments"]) == {
          "path": "/etc/hostname"}, got)
check("the re-bound choice is explained in the trace",
      "git_show" in ((got or {}).get("trace") or "")
      and "read_text_file" in ((got or {}).get("trace") or ""),
      (got or {}).get("trace"))

SEARCH = spec(
    "search_files",
    "Recursively search for files and directories matching a pattern.",
    {"path": {"type": "string", "description": "Starting directory"},
     "pattern": {"type": "string",
                 "description": "Glob pattern for the files to match"}},
    ["path", "pattern"])
for rust in (False, True, None):
    label = "rust" if rust else ("python" if rust is False else "default")
    args, missing = bind(SEARCH, "search for *.py files in /tmp", rust=rust)
    check("%s binder: search_files binds path and glob separately" % label,
          args.get("path") == "/tmp" and args.get("pattern") == "*.py"
          and not missing, (args, missing))
    args, missing = bind(SEARCH, "find files matching *.log under /var/log",
                         rust=rust)
    check("%s binder: second glob binds its own path" % label,
          args.get("path") == "/var/log" and args.get("pattern") == "*.log",
          (args, missing))
args, _missing = bind(SEARCH, "search /etc for passwd", rust=False)
check("a directory is never bound as the glob pattern",
      args.get("pattern") != "/etc", args)

# --- 3. an empty tools array still reaches the MCP host ---------------------
class FakeHost:
    routes = {"read_note": ("notes", "read_note")}
    last_delta = {"added": [], "removed": [], "changed": []}

    def __init__(self):
        self.calls = []

    def catalogue(self):
        return [fn("read_note", "Read a note by name.",
                   {"path": {"type": "string", "description": "note path"}},
                   ["path"])]

    def call(self, name, arguments, permit=None):
        self.calls.append((name, arguments))
        return {"content": "note %s" % arguments.get("path", ""),
                "structuredContent": None, "isError": False,
                "server": "notes", "tool": name}


class HostCtl(FakeCtl):
    def __init__(self):
        super().__init__()
        self._mcp_host = FakeHost()
        self._mcp_host_delta = None


host_ctl = HostCtl()
got = mc.turn(host_ctl, "read the note /etc/hostname", [],
              [{"role": "user", "content": "read the note /etc/hostname"}])
check("tools=[] still offers the configured host catalogue",
      host_ctl._mcp_host.calls == [("read_note", {"path": "/etc/hostname"})],
      host_ctl._mcp_host.calls)
check("tools=[] host call is reported, not dropped",
      (got or {}).get("content") == "note /etc/hostname"
      and (got or {}).get("executed"), got)

plain = mc.turn(FakeCtl(), "hello there", [],
                [{"role": "user", "content": "hello there"}])
check("tools=[] with no host stays a non-tool turn", plain is None, plain)

# --- 4. semantic auto-train participates in the MCP catalogue --------------
from organ import semantic_autotrain as at  # noqa: E402

MCP_CATALOGUE = [
    fn("read_text_file", "Read a file.", PATH_ARG, ["path"]),
    fn("github__create_issue", "Open an issue.",
       {"title": {"type": "string"}, "body": {"type": "string"}},
       ["title"]),
    fn("weird.name", "A name the registry grammar cannot express."),
]
converted = at.mcp_tool_specs(MCP_CATALOGUE)
check("MCP functions convert to registry-shaped specs",
      sorted(converted) == ["github__create_issue", "read_text_file"],
      sorted(converted))
check("MCP name tokens become actions and fields",
      converted["github__create_issue"]["actions"] == ["create"]
      and converted["read_text_file"]["fields"].get("path") == "keyword",
      converted)
registry = {"facts": {"name": "facts", "actions": ["query"],
                      "keywords": ["fact"]}}
merged = at.merge_tool_maps(registry, MCP_CATALOGUE)
check("registry and MCP tools share one routing map",
      {"facts", "read_text_file", "github__create_issue"} <= set(merged),
      sorted(merged))
clash = at.merge_tool_maps(registry, [fn("facts", "MCP facts")])
check("the registry wins a name collision",
      clash["facts"].get("source") != "mcp", clash["facts"])
status = at.update_status(registry, mcp_tools=MCP_CATALOGUE)
check("status reports the MCP catalogue and its uncovered tools",
      status.get("mcp_tools") == ["github__create_issue", "read_text_file"]
      and "read_text_file" in (status.get("mcp_missing_tools") or []),
      {k: status.get(k) for k in ("status", "mcp_tools",
                                 "mcp_missing_tools")})

artifact = os.path.join(ROOT, "organ", "semantic_head.npz")
if not at.torch_available() and os.path.exists(artifact):
    tmp = tempfile.mkdtemp(prefix="mcp_limits_at_")
    try:
        copy = os.path.join(tmp, "head.npz")
        shutil.copy(artifact, copy)
        before = hashlib.sha256(open(copy, "rb").read()).hexdigest()
        res = at.retrain(registry, artifact_path=copy, out_dir=tmp,
                         mcp_tools=MCP_CATALOGUE)
        check("no torch: retrain reports skipped, never error",
              res.get("state") == "skipped" and res.get("skipped") is True,
              {k: res.get(k) for k in ("state", "reasons")})
        check("no torch: retrain never claims training ran",
              res.get("training_ran") is False
              and res.get("torch_available") is False, res.get("training_ran"))
        check("no torch: artifact is byte-identical",
              before == hashlib.sha256(open(copy, "rb").read()).hexdigest())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
else:
    print("  %-64s SKIP" % "no torch: retrain reports skipped, never error")

# the bridge from a host catalogue into that path
tmp = tempfile.mkdtemp(prefix="mcp_limits_bridge_")
saved_env = {k: os.environ.get(k) for k in
             ("REBAR_SEMANTIC_AUTOROUTE", "REBAR_SEMANTIC_HEAD",
              "REBAR_SEMANTIC_AUTOTRAIN_DIR")}
try:
    head = os.path.join(tmp, "head.npz")
    shutil.copy(artifact, head)
    os.environ["REBAR_SEMANTIC_AUTOROUTE"] = "1"
    os.environ["REBAR_SEMANTIC_HEAD"] = head
    os.environ["REBAR_SEMANTIC_AUTOTRAIN_DIR"] = tmp
    bridge_ctl = HostCtl()
    bridge_ctl.tools = registry
    res = mc.request_semantic_update(bridge_ctl)
    check("host catalogue is handed to the auto-train hook",
          bool(res) and res.get("scheduled") is True
          and res.get("mcp_tools") == 1, res)
    final = {}
    for _ in range(100):
        try:
            final = json.load(open(os.path.join(tmp, "status.json")))
        except Exception:
            final = {}
        if final.get("state") in ("skipped", "error", "swapped",
                                  "up_to_date", "rejected"):
            break
        time.sleep(0.1)
    if at.torch_available():
        check("bridge leaves an honest status with torch present",
              final.get("state") != "error"
              or "checkpoint" in str(final.get("reasons") or final.get("error")),
              final.get("state"))
    else:
        check("bridge ends skipped (not error) without torch",
              final.get("state") == "skipped", final.get("state"))
finally:
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    shutil.rmtree(tmp, ignore_errors=True)

print("\nMCP-LIMITS-OK" if not FAILS
      else "\nMCP-LIMITS-FAILED %d" % len(FAILS))
sys.exit(1 if FAILS else 0)
