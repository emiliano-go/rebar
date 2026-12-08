import json
import sys

sys.path.insert(0, "/home/eclipse/Documents/GitHub/rebar/tool_system")
sys.path.insert(0, "/home/eclipse/Documents/GitHub/eclipse/src")

import mcp_client as mc
from rebartools.tool_ctl import ToolCtl

ctl = ToolCtl(user="default", data="/tmp/mcp_test_data")


def fn(name, desc, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "required": list(required),
                       "properties": props}}}


TOOLS = [
    # deliberately never says "meeting" or "schedule"
    fn("create_event", "Add an event to the calendar.",
       {"summary": {"type": "string", "description": "event summary"},
        "start": {"type": "string", "description": "start date of the event"},
        "time": {"type": "string", "description": "time of the event"}},
       ["summary"]),
    fn("github_create_issue",
       "Open a new issue in a repository, with a title, body and assignee.",
       {"title": {"type": "string", "description": "issue title"},
        "body": {"type": "string", "description": "issue body"},
        "assignee": {"type": "string", "description": "who owns it"},
        "labels": {"type": "string", "description": "labels"}},
       ["title"]),
    fn("filesystem_read_file", "Read a file from disk and return its text.",
       {"path": {"type": "string", "description": "path to the file"}},
       ["path"]),
    fn("get_current_time", "Return the current time and date.", {}, ()),
    fn("expenses_log", "Log an expense amount.",
       {"amount": {"type": "number", "description": "amount spent"}},
       ["amount"]),
    # an exact tie with expenses_log on every axis but the name
    fn("expenses_note", "Log an expense amount.",
       {"amount": {"type": "number", "description": "amount spent"}},
       ["amount"]),
    # an exact tie on every axis: same description, same-length name word
    fn("alfa_expense", "Log an expense amount.",
       {"amount": {"type": "number", "description": "amount spent"}},
       ["amount"]),
    fn("beta_expense", "Log an expense amount.",
       {"amount": {"type": "number", "description": "amount spent"}},
       ["amount"]),
]

CASES = [
    ("synonym: meeting -> event tool",
     "schedule a meeting with Ana on friday at 3pm", None),
    ("args: title + assignee from their own cues",
     "open an issue titled login bug, assign to sam", None),
    ("path",
     "read the file /etc/hostname", None),
    ("clock (no required args)",
     "what is the current time", None),
    ("allowlist denies everything",
     "read the file /etc/hostname", ["github_*"]),
    ("allowlist permits the tool",
     "read the file /etc/hostname", ["filesystem_*", "get_current_time"]),
    ("true tie abstains",
     "add an expense of 25", None),
    ("no overlap -> nothing",
     "add milk to my shopping list", None),
]

for label, text, allow in CASES:
    got = mc.turn(ctl, text, TOOLS, [{"role": "user", "content": text}],
                  allow=allow)
    if got is None:
        print("%-42s -> none (falls through to record tools)" % label)
        continue
    calls = got.get("tool_calls") or []
    if calls:
        c = calls[0]
        print("%-42s -> CALL %s %s" % (label, c["function"]["name"],
                                       c["function"]["arguments"]))
    else:
        print("%-42s -> no call: %s" % (label, got.get("trace")))

# the tool-result turn must report, not re-decide
back = [{"role": "user", "content": "read the file /etc/hostname"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "x", "type": "function",
                         "function": {"name": "filesystem_read_file",
                                      "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "x", "content": "laptop"}]
got = mc.turn(ctl, "read the file /etc/hostname", TOOLS, back)
print("%-42s -> content=%r calls=%r" % ("tool result turn", got["content"],
                                        got["tool_calls"]))
