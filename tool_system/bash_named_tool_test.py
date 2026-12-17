"""A shell tool in the catalogue must never decide a document request.

Regression for the live refusal "`bash` matches, but the current MCP access
profile does not permit it", which answered "read the documents in <dir>" in
the app instead of letting the organ's document tool ingest the folder. The
harness offers a `bash`/shell tool on every turn; naming a directory to read
must reach the organ, and a destructive name must still be refused.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)
os.environ["REBAR_MCP_TOOLS"] = "1"

import api_mcp_turn  # noqa: E402
import mcp_client  # noqa: E402

fails = [0]


def check(name, ok, extra=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else " :: " + str(extra)[:200]))
    if not ok:
        fails[0] += 1


def fn(name, description, props=None, required=None):
    """One offered tool, shaped the way the harness sends it."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object",
                       "properties": props or {"cmd": {"type": "string"}},
                       "required": required or ["cmd"]}}}


READERS = [
    fn("bash", "Run a shell command."),
    fn("read_file", "Read a file.", {"path": {"type": "string"}}, ["path"]),
    fn("list_directory", "List files in a directory.",
       {"path": {"type": "string"}}, ["path"]),
]
TEXT = "read the documents in /home/eclipse/Documents/bash-test"
MESSAGES = [{"role": "user", "content": TEXT}]


class Controller:
    """The two calls the MCP turn makes: route() and the settings read."""
    tools = {}

    def route(self, _text):
        return None


ctl = Controller()
permit, profile = mcp_client.profile_permit(ctl)
def tool(fn_spec):
    """The function object the policy classifies."""
    return fn_spec["function"]


check("the read profile withholds the shell tool",
      permit is not None and permit(tool(fn("bash", "Run a shell command."))) is False,
      profile)
check("the read profile still permits a reader",
      permit(tool(fn("read_file", "Read a file.", {"path": {"type": "string"}}, ["path"]))) is True)

# 1. The live defect: a shell tool in the catalogue must not produce the
#    profile refusal for a document request.
got = mcp_client.turn(ctl, TEXT, READERS, MESSAGES,
                      allow=mcp_client.read_allow(ctl),
                      harmless=mcp_client.read_harmless(ctl),
                      permit=permit)
refused = isinstance(got, dict) and "access profile" in (got.get("content") or "")
check("a shell tool never produces the profile refusal", not refused, got)

# 2. Through the served wrapper: the request is handed to the organ, which is
#    what makes "read the documents in <dir>" ingest instead of answer bash.
wrapped = api_mcp_turn._mcp_turn(ctl, TEXT, READERS, MESSAGES)
picked = None
if isinstance(wrapped, dict) and wrapped.get("tool_calls"):
    picked = wrapped["tool_calls"][0]["function"]["name"]
check("the served turn never answers the refusal", not (
    isinstance(wrapped, dict) and "access profile" in (wrapped.get("content") or "")),
    wrapped)
check("the served turn does not hand the request to the shell", picked != "bash", picked)
check("a documents request is left to the documents lane", picked is None, picked)

# 3. The live catalogue's own `bash` advertises a broad description (it says
#    "delete" in passing), and the request ties with `read`. Neither may be
#    read as naming the shell.
BROAD = [
    fn("bash", "Run a bash command. Read files, list directories, delete "
               "files, edit files, and execute anything the shell offers."),
    fn("read", "Read a file's content, optionally a numbered line range.",
       {"path": {"type": "string"}}, ["path"]),
    fn("edit", "Edit a file in place.", {"path": {"type": "string"}}, ["path"]),
    fn("write", "Write content to a file.",
       {"path": {"type": "string"}, "content": {"type": "string"}},
       ["path", "content"]),
]
got = mcp_client.turn(ctl, TEXT, BROAD, MESSAGES,
                      allow=mcp_client.read_allow(ctl),
                      harmless=mcp_client.read_harmless(ctl),
                      permit=permit)
check("a broad description never turns a tie into a refusal",
      got is None or "access profile" not in (got.get("content") or ""), got)

# 4. What must never be generalised: a destructive name is still refused.
danger = [fn("delete_file", "Delete a file from disk.",
             {"path": {"type": "string"}}, ["path"])]
got = mcp_client.turn(ctl, "delete the file /tmp/x.txt", danger,
                      [{"role": "user", "content": "delete the file /tmp/x.txt"}],
                      allow=mcp_client.read_allow(ctl),
                      harmless=mcp_client.read_harmless(ctl),
                      permit=permit)
check("a named destructive tool is still refused",
      isinstance(got, dict) and "access profile" in (got.get("content") or ""),
      got)

print("\n%d fail(s)" % fails[0])
sys.exit(1 if fails[0] else 0)
