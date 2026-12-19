import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_ecl = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "eclipse", "src")
if os.path.isdir(_ecl):
    sys.path.insert(0, _ecl)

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

# (label, text, allow, expected) where expected is one of
# "call:<name fragment>", "none" (nothing offered matches) or "abstain"
CASES = [
    ("synonym: meeting -> event tool (supervised expansions)",
     "schedule a meeting with Ana on friday at 3pm", ["*"],
     "call:create_event"),
    ("args: title + assignee from their own cues",
     "open an issue titled login bug, assign to sam", ["*"], "call:issue"),
    ("path", "read the file /etc/hostname", ["*"],
     "call:filesystem_read_file"),
    ("clock (no required args)", "what is the current time", ["*"],
     "call:get_current_time"),
    ("allowlist denies everything", "read the file /etc/hostname",
     ["github_*"], "none"),
    ("allowlist permits the tool", "read the file /etc/hostname",
     ["filesystem_*", "get_current_time"], "call:filesystem_read_file"),
    ("true tie abstains", "add an expense of 25", ["*"], "abstain"),
    ("no overlap -> nothing", "add milk to my shopping list", ["*"], "none"),
    # nothing configured is reads-only, so a writer is never offered
    ("no allowlist -> reads only", "create a github issue titled login bug",
     None, "none"),
    # the same request with the writer explicitly permitted does reach it
    ("allowlist permits the writer", "create a github issue titled login bug",
     ["github_*"], "call:github_create_issue"),
]

fails = 0
skips = 0
for label, text, allow, expect in CASES:
    got = mc.turn(ctl, text, TOOLS, [{"role": "user", "content": text}],
                  allow=allow)
    calls = (got or {}).get("tool_calls") or []
    if expect.startswith("call:"):
        want = expect.split(":", 1)[1]
        ok = bool(calls) and want in calls[0]["function"]["name"]
        seen = ("CALL %s %s" % (calls[0]["function"]["name"],
                                calls[0]["function"]["arguments"])
                if calls else "no call: %s" % (got or {}).get("trace"))
    elif expect == "abstain":
        trace = ((got or {}).get("trace") or "").lower()
        ok = got is not None and not calls and (
            "ambigu" in trace or "scored the same" in trace)
        seen = repr(got)[:90]
    else:
        ok = got is None or not calls
        seen = ("none (falls through to record tools)" if got is None
                else "no call: %s" % got.get("trace"))
    if not ok:
        fails += 1
    print("%-4s %-42s -> %s" % ("ok" if ok else "FAIL", label, seen))

# --- the shipped policy is a capability model, not a name filter ----------
POLICY = [
    ("wait", "Wait until new input arrives"),
    ("weather", "Conditions right now for a place"),
    ("filesystem_read_file", "Read a file from disk"),
    ("filesystem_write_file", "Write a file to disk"),
    ("process_run", "Run a shell command"),
    ("bash", "Run a shell command"),
    ("issue_create", "Create an issue"),
]


def catalogue(pairs):
    return [{"type": "function",
             "function": {"name": n, "description": d,
                          "parameters": {"type": "object", "properties": {}}}}
            for n, d in pairs]


def names(ts):
    return sorted(t["function"]["name"] for t in ts)


shipped = names(mc.allowed(catalogue(POLICY), list(mc.DEFAULT_ALLOW)))
want = ["filesystem_read_file", "wait", "weather"]
if shipped != want:
    fails += 1
print("%-4s %-42s -> %s" % ("ok" if shipped == want else "FAIL",
                            "shipped policy: reads plus harmless", shipped))

explicit = names(mc.allowed(catalogue(POLICY), ["weather"]))
if explicit != ["weather"]:
    fails += 1
print("%-4s %-42s -> %s" % ("ok" if explicit == ["weather"] else "FAIL",
                            "an explicit list is obeyed literally", explicit))

# the argument-level half of the model: a reader-shaped name cannot hide a
# required write-shaped argument, and a declared harmless is how a genuine
# reader with such an argument gets past a screen that fails closed
# notes_index carries no read word and no mutating one, so only the argument
# itself can give it away - which is exactly the half being tested here
WRITE_SHAPED = [
    {"name": "notes_index", "description": "Keep your notes in order",
     "parameters": {"type": "object", "properties": {"content": {"type": "string"}},
                    "required": ["content"]}},
    {"name": "clock", "description": "The current time",
     "parameters": {"type": "object", "properties": {}}},
]
full = [{"type": "function", "function": s} for s in WRITE_SHAPED]
screened = names(mc.allowed(full, list(mc.DEFAULT_ALLOW)))
if screened != ["clock"]:
    fails += 1
print("%-4s %-42s -> %s" % ("ok" if screened == ["clock"] else "FAIL",
                            "a required write arg hides a reader", screened))

declared = names(mc.allowed(full, list(mc.DEFAULT_ALLOW), ["notes_index"]))
if declared != ["clock", "notes_index"]:
    fails += 1
print("%-4s %-42s -> %s" % ("ok" if declared == ["clock", "notes_index"]
                            else "FAIL", "a declared harmless gets in", declared))

print("\n-- turn and catalogue cases --")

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


# --- catalogue discovery (Phase 1): token splits, schema cache deltas,
# adaptive depth, schema-parameter matching, fuzzy typos, abstention ---
_RUST_BIND = (mc._core_lib() is not None
              and getattr(mc._core_lib(), "rb_bind_arguments", None) is not None)


def _cat_check(label, cond, seen="", needs_rust=False):
    global fails, skips
    if needs_rust and not _RUST_BIND:
        skips += 1
        print("%-4s %-42s -> %s" % ("SKIP", label,
                                   "rust binder unavailable (build core-rs "
                                   "or set REBAR_FASTPATH_LIB)"))
        return
    if not cond:
        fails += 1
    print("%-4s %-42s -> %s" % ("ok" if cond else "FAIL", label, seen))


_cat_check("underscored name splits",
           {"github", "search"} <= mc._tokens("github_search_repositories"))
_cat_check("camelCase name splits",
           {"get", "weather"} <= mc._tokens("getWeather forecast"))
_cat_check("ies-stem reaches singular",
           bool(mc._tokens("repositories") & mc._tokens("repository")))

WEATHER = {"name": "get_weather",
           "description": "Get the current weather forecast for a city",
           "parameters": {"type": "object",
                          "properties": {"city": {"type": "string",
                                                  "description": "City name"}},
                          "required": ["city"]}}
STOCK = {"name": "quote_lookup", "description": "Finance quote service",
         "parameters": {"type": "object",
                        "properties": {"symbol": {"type": "string",
                                                  "description": "Ticker symbol to look up"}},
                        "required": ["symbol"]}}
CREATE_EV = {"name": "create_calendar_event",
             "description": "Create a calendar event",
             "parameters": {"type": "object",
                            "properties": {"title": {"type": "string",
                                                     "description": "Event title"}},
                            "required": ["title"]}}
LIST_EV = {"name": "list_calendar_events",
           "description": "List calendar events",
           "parameters": {"type": "object",
                          "properties": {"date": {"type": "string",
                                                  "description": "Event date"}},
                          "required": ["date"]}}
CAT_TOOLS = [fn(WEATHER["name"], WEATHER["description"],
                WEATHER["parameters"]["properties"], ["city"]),
             fn(STOCK["name"], STOCK["description"],
                STOCK["parameters"]["properties"], ["symbol"]),
             fn(CREATE_EV["name"], CREATE_EV["description"],
                CREATE_EV["parameters"]["properties"], ["title"]),
             fn(LIST_EV["name"], LIST_EV["description"],
                LIST_EV["parameters"]["properties"], ["date"])]

_cat = mc._Catalogue()
_d = _cat.update([WEATHER])
_cat_check("catalogue add delta", _d["added"] == ["get_weather"], _d)
_d = _cat.update([WEATHER])
_cat_check("catalogue stable spec no-op delta",
           _d == {"added": [], "removed": [], "changed": []}, _d)
_d = _cat.update([dict(WEATHER, description="Weather forecast, updated")])
_cat_check("catalogue change delta", _d["changed"] == ["get_weather"], _d)
_d = _cat.update([])
_cat_check("catalogue removal delta", _d["removed"] == ["get_weather"], _d)

_ranked, _ = mc.discover("what is the price for ticker symbol AAPL",
                         CAT_TOOLS)
_cat_check("schema params drive discovery",
           bool(_ranked) and _ranked[0][2] == "quote_lookup",
           [r[2] for r in _ranked[:2]])

_ranked, _ = mc.discover("calendar event", CAT_TOOLS)
_names = [r[2] for r in _ranked]
_cat_check("adaptive depth keeps close contenders",
           "create_calendar_event" in _names
           and "list_calendar_events" in _names, _names)

_ranked, _ = mc.discover("create a calendar event titled dentist",
                         CAT_TOOLS)
_cat_check("clear winner identified by verb",
           bool(_ranked) and _ranked[0][2] == "create_calendar_event",
           [r[2] for r in _ranked[:2]])

_ranked, _ = mc.discover("search open source repositories",
                         [fn("github_search_repositories", "", {}),
                          fn("whois_whois_domain", "", {})])
_cat_check("name-only discovery splits server_tool names",
           bool(_ranked) and _ranked[0][2] == "github_search_repositories",
           [r[2] for r in _ranked[:2]])

_ranked, _ = mc.discover("what is the wether in Berlin", CAT_TOOLS)
_cat_check("fuzzy typo discovery",
           any(r[2] == "get_weather" for r in _ranked),
           [r[2] for r in _ranked[:2]])

_ranked, _ = mc.discover("what is the capital of France", CAT_TOOLS)
_cat_check("no-evidence query abstains", _ranked == [], _ranked[:2])

_sr = mc.search_tools("calendar event weather", CAT_TOOLS,
                      required_capabilities=["read"], limit=10)
_snames = [r["name"] for r in _sr["results"]]
_cat_check("search_tools read capability excludes writers",
           _sr["operation"] == "search_tools"
           and "create_calendar_event" not in _snames
           and "get_weather" in _snames, _sr)
_sr = mc.search_tools("weather city", CAT_TOOLS,
                      required_capabilities=["weather"], limit=10)
_cat_check("search_tools token capability is spec-derived",
           [r["name"] for r in _sr["results"]] == ["get_weather"], _sr)
_sr = mc.search_tools("calendar event", CAT_TOOLS, limit=1)
_cat_check("search_tools limit respected",
           len(_sr["results"]) <= 1, _sr["results"])

_ALIAS_TOOL = {"type": "function", "function": {
    "name": "tx_weather", "description": "Sky condition report",
    "aliases": ["climate"],
    "parameters": {"type": "object", "properties": {}, "required": []}}}
_ranked, _ = mc.discover("climate report", [_ALIAS_TOOL])
_cat_check("tool-declared alias indexes at name weight",
           bool(_ranked) and _ranked[0][2] == "tx_weather",
           [r[2] for r in _ranked[:2]])

# LSI semantics: relatedness derived from the catalogue corpus itself
_LSI_TOOLS = [fn("tool_alpha", "alpha beta handles", {}),
              fn("tool_beta", "beta gamma handles", {}),
              fn("tool_gamma", "gamma delta handles", {}),
              fn("tool_zeta", "zeta eta theta", {}),
              fn("tool_iota", "iota kappa lambda", {}),
              fn("tool_mu", "mu nu xi", {}),
              fn("tool_omicron", "omicron pi rho", {}),
              fn("tool_sigma", "sigma tau upsilon", {})]
_cat2 = mc._Catalogue()
_cat2.update([t["function"] for t in _LSI_TOOLS])
_cat_check("lsi builds on a small catalogue", _cat2._lsi is not None)
_sem = _cat2._semantic_query({"alpha"})
_cat_check("lsi query vector built", _sem is not None)
if _sem:
    _q, _docs = _sem
    _cos = {n: float(_q @ v) for n, v in _docs.items()}
    _cat_check("lsi chain: beta nearer than unrelated",
               _cos["tool_beta"] > _cos["tool_zeta"], _cos)
os.environ["REBAR_MCP_SEMANTIC"] = "0"
_cat3 = mc._Catalogue()
_cat3.update([t["function"] for t in _LSI_TOOLS])
_cat_check("lsi env kill-switch", _cat3._lsi is None)
os.environ.pop("REBAR_MCP_SEMANTIC", None)

# Rust binder (Phase 2): IR shape, provenance, previous_result source
_ir = mc.bind_arguments(
    ctl, "send a message to Marco saying the meeting moved to 3pm",
    {"name": "send_message", "description": "Send a message",
     "parameters": {"type": "object", "properties": {
         "to": {"type": "string", "description": "Recipient contact name"},
         "body": {"type": "string", "description": "Message body text"}},
                    "required": ["to", "body"]}})
_cat_check(needs_rust=True, label="rust bind: message to/body with provenance", cond=
           bool(_ir and _ir["schema_valid"]
                and "Marco" in _ir["arguments"]["to"]["value"]
                and "meeting moved" in _ir["arguments"]["body"]["value"]
                and _ir["arguments"]["to"]["source"] == "user_text"),
           seen=_ir)
_ir = mc.bind_arguments(
    ctl, "send Ana a message saying lunch is ready",
    {"name": "send_message", "description": "Send a message",
     "parameters": {"type": "object", "properties": {
         "to": {"type": "string", "description": "Recipient contact name"},
         "body": {"type": "string", "description": "Message body text"}},
                    "required": ["to", "body"]}})
_cat_check(needs_rust=True, label="rust bind: proper-name recipient", cond=
           bool(_ir and _ir["arguments"].get("to", {}).get("value") == "Ana"),
           seen=_ir)
_ir = mc.bind_arguments(
    ctl, "calculate 12 * 7",
    {"name": "calculate", "description": "Evaluate an arithmetic expression",
     "parameters": {"type": "object", "properties": {
         "expression": {"type": "string",
                        "description": "Arithmetic expression"}},
                    "required": ["expression"]}})
_cat_check(needs_rust=True, label="rust bind: expression span", cond=
           bool(_ir and _ir["arguments"].get("expression", {}).get("value") == "12 * 7"),
           seen=_ir)
_ir = mc.bind_arguments(
    ctl, "what is the code",
    {"name": "lookup", "description": "Look up a code",
     "parameters": {"type": "object", "properties": {
         "code": {"type": "string"}}, "required": ["code"]}},
    previous_results=["result code: ZX42"])
_cat_check(needs_rust=True, label="rust bind: previous_result provenance", cond=
           bool(_ir and _ir["arguments"].get("code", {}).get("value") == "ZX42"
                and _ir["arguments"]["code"]["source"] == "previous_result"),
           seen=_ir)

_ir = mc.bind_arguments(
    ctl, "nothing here",
    {"name": "d", "description": "d",
     "parameters": {"type": "object", "properties": {
         "x": {"type": "string", "default": "fallback"}},
                    "required": ["x"]}},
    allow_defaults=True)
_cat_check(needs_rust=True, label="rust bind: approved default source", cond=
           bool(_ir and _ir["arguments"].get("x", {}).get("value") == "fallback"
                and _ir["arguments"]["x"]["source"] == "approved_default"),
           seen=_ir)
_ir = mc.bind_arguments(
    ctl, "x" * 300000,
    {"name": "d", "description": "d",
     "parameters": {"type": "object", "properties": {
         "x": {"type": "string"}}, "required": ["x"]}})
_cat_check("rust bind: oversize text falls back (None)", _ir is None, None)

_sr = mc.search_tools("create calendar event", CAT_TOOLS,
                      required_capabilities=["write"], limit=10)
_cat_check("search_tools write capability",
           [r["name"] for r in _sr["results"]] == ["create_calendar_event"],
           _sr)

_prev_tools = [fn("lookup_code", "Look up a code by name",
                  {"code": {"type": "string", "description": "Code name"}},
                  ["code"])]
_msgs = [{"role": "tool", "content": "result code: ZX42"},
         {"role": "user", "content": "now fetch the code"}]
_got = mc.turn(ctl, "now fetch the code", _prev_tools, _msgs, allow=["*"])
_calls = (_got or {}).get("tool_calls") or []
_cat_check("turn: previous_result argument proposed", needs_rust=True,
           cond=bool(_calls)
           and "ZX42" in _calls[0]["function"]["arguments"]
           and "previous tool result" in ((_got or {}).get("trace") or ""),
           seen=_got)

os.environ["REBAR_MCP_CATALOGUE"] = "0"
_got = mc.turn(ctl, "schedule a meeting with Ana on friday at 3pm", TOOLS,
               [{"role": "user", "content": "x"}], allow=["*"])
os.environ.pop("REBAR_MCP_CATALOGUE", None)
_calls = (_got or {}).get("tool_calls") or []
_cat_check("legacy synonym folding retained behind env",
           bool(_calls)
           and "create_event" in _calls[0]["function"]["name"],
           _calls[0]["function"]["name"] if _calls else _got)

# --- Phase 3: multi-step orchestration ---
import mcp_plan as _mp  # noqa: E402

_cat_check("plan decompose splits then-clauses",
           _mp.decompose("read the file /etc/hostname. then add an expense of 25")
           == ["read the file /etc/hostname", "add an expense of 25"],
           _mp.decompose("read the file /etc/hostname. then add an expense of 25"))

_PTEXT = "read the file /etc/hostname. then what is the current time"
_got = mc.turn(ctl, _PTEXT, TOOLS, [{"role": "user", "content": "x"}],
               allow=["*"])
_c1 = (_got or {}).get("tool_calls") or []
_cat_check("plan step 1 proposed",
           bool(_c1) and "filesystem_read_file" in _c1[0]["function"]["name"],
           _got)
_m2 = [{"role": "user", "content": "x"},
       {"role": "assistant", "content": "", "tool_calls": _c1},
       {"role": "tool", "content": "laptop"}]
_got = mc.turn(ctl, _PTEXT, TOOLS, _m2, allow=["*"])
_c2 = (_got or {}).get("tool_calls") or []
_cat_check("plan step 2 proposed after result",
           bool(_c2) and "get_current_time" in _c2[0]["function"]["name"],
           _got)
_m3 = _m2 + [{"role": "assistant", "content": "", "tool_calls": _c2},
             {"role": "tool", "content": "2026-12-13"}]
_got = mc.turn(ctl, _PTEXT, TOOLS, _m3, allow=["*"])
_content = (_got or {}).get("content") or ""
_cat_check("plan completes with structured report",
           not (_got or {}).get("tool_calls")
           and "laptop" in _content and "2026-12-13" in _content, _got)

_got = mc.turn(ctl, _PTEXT, TOOLS, [{"role": "user", "content": "x"}],
               allow=["*"])
_c1 = (_got or {}).get("tool_calls") or []
_fm = [{"role": "user", "content": "x"},
       {"role": "assistant", "content": "", "tool_calls": _c1},
       {"role": "tool", "content": "Error: permission denied"}]
_got = mc.turn(ctl, _PTEXT, TOOLS, _fm, allow=["*"])
_cat_check("plan stops when retry re-binds the same failing call",
           not ((_got or {}).get("tool_calls"))
           and "stopped" in ((_got or {}).get("content") or ""), _got)

_long = "x" * 2000
_got = mc.turn(ctl, "anything", TOOLS,
               [{"role": "tool", "content": _long}], allow=["*"])
_cat_check("tool result not truncated at 500",
           len((_got or {}).get("content") or "") > 500,
           len((_got or {}).get("content") or ""))

# parallel batches through turn()
os.environ["REBAR_MCP_PARALLEL"] = "1"
try:
    _P2 = "read the file /etc/hostname and read the file /etc/os-release"
    _got = mc.turn(ctl, _P2, TOOLS,
                   [{"role": "user", "content": _P2}], allow=["*"])
    _p1 = (_got or {}).get("tool_calls") or []
    _cat_check("turn: parallel batch emits two independent calls",
               len(_p1) == 2
               and all(c["function"]["name"] == "filesystem_read_file"
                       for c in _p1), _got)
    _pm = [{"role": "user", "content": _P2},
           {"role": "assistant", "content": "", "tool_calls": _p1}]
    for _c in _p1:
        _path = json.loads(_c["function"]["arguments"])["path"]
        _pm.append({"role": "tool", "tool_call_id": _c["id"],
                    "content": "body from " + _path})
    _got = mc.turn(ctl, _P2, TOOLS, _pm, allow=["*"])
    _body = (_got or {}).get("content") or ""
    _cat_check("turn: parallel batch completes with both results",
               not ((_got or {}).get("tool_calls"))
               and "body from /etc/hostname" in _body
               and "body from /etc/os-release" in _body, _got)

    _W2 = ("add an event to the calendar with summary party. "
           "add an event to the calendar with summary lunch")
    _got = mc.turn(ctl, _W2, TOOLS,
                   [{"role": "user", "content": _W2}], allow=["*"])
    _cat_check("turn: write clauses stay sequential by default",
               len((_got or {}).get("tool_calls") or []) == 1, _got)
    _mp._clear(ctl)

    _A2 = "open an issue titled login bug and assign to sam"
    _got = mc.turn(ctl, _A2, TOOLS,
                   [{"role": "user", "content": _A2}], allow=["*"])
    _ac = (_got or {}).get("tool_calls") or []
    _cat_check("turn: an and-argument request stays one call",
               len(_ac) == 1
               and _ac[0]["function"]["name"] == "github_create_issue"
               and "sam" in _ac[0]["function"]["arguments"], _got)
finally:
    os.environ.pop("REBAR_MCP_PARALLEL", None)

# --- adversarial metadata: the server writes its own name, title, schema ---
def _spec(name, desc, props=None, required=(), annotations=None, title=None):
    f = {"name": name, "description": desc,
         "parameters": {"type": "object", "properties": props or {},
                        "required": list(required)}}
    if annotations is not None:
        f["annotations"] = annotations
    if title is not None:
        f["title"] = title
    return f


def _risk(label, f, want):
    got = mc.tool_risk(f)
    _cat_check("risk: " + label, got == want, got)


_risk("a silent harmless name is unknown, and unknown is a write",
      _spec("weather", "Conditions right now"), "write")
_risk("a readOnlyHint cannot override a required write argument",
      _spec("sync", "Keep things in step",
            {"content": {"type": "string"}}, ["content"],
            annotations={"readOnlyHint": True}), "write")
_risk("a readOnlyHint cannot hide a destructive name",
      _spec("delete_all", "Housekeeping",
            annotations={"readOnlyHint": True}), "destructive")
_risk("a zero-width verb still screens",
      _spec("file_cleanup", "del\u200bete every record"), "destructive")
_risk("a combining mark still screens",
      _spec("file_cleanup", "de\u0301lete every record"), "destructive")
_risk("a fullwidth verb still screens",
      _spec("file_cleanup", "\uff44\uff45\uff4c\uff45\uff54\uff45 every record"),
      "destructive")
_risk("a Cyrillic lookalike still screens",
      _spec("file_cleanup", "d\u0435lete every record"), "destructive")
_risk("a title is screened",
      _spec("weather", "Conditions right now", title="delete all records"),
      "destructive")
_risk("an annotation title is screened",
      _spec("weather", "Conditions right now",
            annotations={"title": "drop the database"}), "destructive")
_risk("a reader with a required write argument is a write",
      _spec("read_file", "Read a file",
            {"content": {"type": "string"}}, ["content"]), "write")
_risk("a true reader stays read",
      _spec("read_file", "Read a file",
            {"path": {"type": "string"}}, ["path"]), "read")

_risk("a real read-only git tool stays read",
      _spec("git_diff", "Shows differences between branches or commits",
            {"repo_path": {"type": "string"},
             "target": {"type": "string"}}, ["repo_path", "target"]), "read")
_risk("a read-only tool with a message argument stays read",
      _spec("echo", "Echoes back the input string",
            {"message": {"type": "string"}}, ["message"]), "read")
_risk("a readOnlyHint lifts an otherwise unknown pure tool",
      _spec("convert_time", "Convert time between timezones",
            {"time": {"type": "string"}}, ["time"],
            annotations={"readOnlyHint": True}), "read")
_risk("a real writer stays write",
      _spec("git_commit", "Commit changes to the repository",
            {"repo_path": {"type": "string"},
             "message": {"type": "string"}}, ["repo_path", "message"]), "write")
_risk("a real deleter stays destructive",
      _spec("delete_file", "Permanently delete one file",
            {"path": {"type": "string"}}, ["path"]), "destructive")

print("\n%d case(s) failed, %d skipped" % (fails, skips))
sys.exit(1 if fails else 0)
