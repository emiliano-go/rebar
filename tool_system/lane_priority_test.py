"""Lane priority: a clearly shortlisted declared tool beats bash/referents.

The bash lane keeps shell-shaped turns (and every destructive or file-shaped
request) exactly as before; the referent lane keeps its clarifying ask when no
declared tool owns the turn. Only the overlap is decided here.
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")
os.environ.setdefault("REBAR_REFERENT_JOURNAL", "0")
os.environ.setdefault("REBAR_REFERENT_JOURNAL_DIR",
                      os.path.join(tempfile.gettempdir(),
                                   "rebar_suites", "lane_priority"))
os.makedirs(os.environ["REBAR_REFERENT_JOURNAL_DIR"], exist_ok=True)

from rebartools.tool_ctl import ToolCtl  # noqa: E402
from core_py.handle_core import HandleCoreMixin, _shell_shaped  # noqa: E402

fails = 0


def gate(name, ok, note=""):
    global fails
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, str(note)[:180]))
    if not ok:
        fails += 1


def call_tool(name, keywords, description, fields):
    return {
        "name": name,
        "keywords": list(keywords),
        "strong_keywords": list(keywords),
        "verbs": {"create": ["find"]},
        "archive": name + ".json",
        "actions": ["create", "query"],
        "fields": dict(fields),
        "id_prefix": name[:2],
        "nouns": {"specific": [name.split("_")[0]], "generic": []},
        "description": description,
    }


FLIGHT = call_tool("flight_booking", ["flight", "book"],
                   "book a flight to a city", {"city": "value@city"})
SUMMARIZER = call_tool("summarize", ["summarize"],
                      "summarize a document or text", {"title": "keyword"})
CONTACTS = call_tool("contacts", ["contacts", "email"],
                     "manage contacts and email addresses",
                     {"title": "keyword"})

# -- shell shape -------------------------------------------------------------
gate("a plain record request is not shell-shaped",
     not _shell_shaped("list my contacts"))
gate("a reference follow-up is not shell-shaped",
     not _shell_shaped("summarize #2"))
gate("a path is shell-shaped", _shell_shaped("read /tmp/report.txt"))
gate("a pipe is shell-shaped", _shell_shaped("git log | head -5"))
gate("a file word is shell-shaped", _shell_shaped("delete the notes file"))
gate("a shell verb is shell-shaped", _shell_shaped("ls -la"))
gate("a relative path is shell-shaped", _shell_shaped("show ./config"))
gate("natural-language find is not shell-shaped",
     not _shell_shaped("Find a nearby restaurant in New York"))
gate("find with a flag is shell-shaped", _shell_shaped("find -name report.txt"))
gate("find with a path is shell-shaped", _shell_shaped("find /tmp -name report.txt"))
gate("find with a relative dir and flag is shell-shaped",
     _shell_shaped("find src -name report.txt"))
# A declared registry changes what a leading word means: "Find a hotel" is a
# call to find_hotel, while `find` with shell syntax is still the shell.
_tools = [{"name": "find_hotel"}, {"name": "list_files"}]
gate("a natural-language find yields to a declared finder",
     not _shell_shaped("Find a hotel in Rome", _tools))
gate("a real find command stays shell-shaped",
     _shell_shaped("find . -name '*.py'", _tools))
gate("a find flag stays shell-shaped", _shell_shaped("find logs -name x", _tools))
gate("weak file words defer to a declared registry",
     not _shell_shaped("show the files", _tools))
gate("without a registry a file word keeps the shell lane",
     _shell_shaped("show the files"))

# -- shortlist leader (pure mixin method over a tools map) -------------------
class _Engine:
    def __init__(self, tools):
        self.tools = {t["name"]: t for t in tools}


leader = HandleCoreMixin._declared_shortlist_leader
engine = _Engine([FLIGHT, SUMMARIZER, CONTACTS])
gate("a tool with shared vocabulary leads",
     leader(engine, "book a flight to Paris") == "flight_booking",
     leader(engine, "book a flight to Paris"))
gate("a turn sharing nothing with any tool has no leader",
     leader(engine, "zzz qqq") is None)
gate("an empty registry has no leader",
     leader(_Engine([]), "book a flight") is None)

# -- referent lane yields to a declared tool ---------------------------------
with tempfile.TemporaryDirectory() as tmp:
    ctl = ToolCtl(user="lp", data=tmp, registry={"tools": [SUMMARIZER]})
    r = ctl.handle("summarize #9")
    gate("a declared tool owns the turn instead of the reference ask",
         isinstance(r, dict) and r.get("tool") != "referents"
         and "#1..#3" not in str(r.get("question") or ""), r)

with tempfile.TemporaryDirectory() as tmp:
    ctl = ToolCtl(user="lp", data=tmp, registry={"tools": [CONTACTS]})
    r = ctl.handle("summarize #9")
    gate("without a declared leader the reference ask stays",
         isinstance(r, dict) and r.get("tool") == "referents"
         and bool(r.get("question")), r)

print("LANE-PRIORITY-%s" % ("OK" if not fails else "FAILED"))
sys.exit(1 if fails else 0)
