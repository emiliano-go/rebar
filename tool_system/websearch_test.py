"""Web lookup model regression tests.

Covers the routing doctrine and the handler contract:
1. EXPLICIT web phrasing routes to the web model; plain questions
   never touch the network - privacy is routing policy, not a promise.
2. A reachable backend returns an extractive condensation with cited
   URLs; nothing is recorded (no archive writes).
3. An unreachable backend abstains honestly - never a guess.

The backend is monkeypatched: no network in tests. Run: python3
websearch_test.py
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

ROOT = "/tmp/rebar_suites/websearch_test"  # isolated: never touch production
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users", "default"), exist_ok=True)

# registry isolation: register_tool persists to REBAR_REGISTRY_FILE;
# without this the shipped tools_registry.json absorbs test state
REG = os.path.join(ROOT, "registry.json")
with open(REG, "w") as fh:
    json.dump({"tools": []}, fh)
os.environ["REBAR_REGISTRY_FILE"] = REG

# the engine in this process: the suite monkeypatches web_fetch.condense,
# which the server child would not see through the proxy (see engine_inproc)
import engine_inproc as tool_ctl
import web_fetch


def fake_condense(query):
    if query == "boom":
        return ("abstain", "web unreachable: connection refused", None, [])
    hits = [
        {"title": "2022 FIFA World Cup final - Wikipedia",
         "snippet": "The final was played at Lusail Stadium in Qatar on 18 "
                    "December 2022 and was contested by Argentina and "
                    "France.",
         "url": "https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_final"},
        # the same article again under another title: one citation, not two
        {"title": "Final (2022 World Cup)",
         "snippet": "The final was played at Lusail Stadium in Qatar on 18 "
                    "December 2022 and was contested by Argentina and "
                    "France.",
         "url": "https://en.wikipedia.org/wiki/2022_FIFA_World_Cup"},
        # the proxy's relative redirect has no host: never cited
        {"title": "Champions",
         "snippet": "Champions: Argentina (3rd title).",
         "url": "http:///go/v1/AUwnL19vKeFAaxcRMAEaJEof"},
        {"title": "La final del Mundial",
         "snippet": "Argentina venció a Francia en los penales y ganó su "
                    "tercera copa del mundo.",
         "url": "https://es.wikipedia.org/wiki/Final_del_Mundial_2022"},
    ]
    return ("answer",
            "- Wikipedia - Argentina won the 2022 final on penalties. "
            "(https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_final)",
            "https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_final", hits)


calls = []


def spy_condense(query):
    calls.append(query)
    return fake_condense(query)


web_fetch.condense = spy_condense

ctl = tool_ctl.ToolCtl(data=ROOT)


def archive_files():
    """The user's records, not the plumbing.

    The engine keeps `.turn.lock` open for the cross-process turn lock, so the
    user directory always holds it once a turn has run. Counting it made this
    gate fail for a reason that had nothing to do with a lookup writing
    anything: the dotfiles are handles, and the archives are what a lookup must
    leave alone.
    """
    return sorted(f for f in os.listdir(os.path.join(ROOT, "users", "default"))
                  if not f.startswith("."))


before = archive_files()

fail = 0


def chk(name, cond):
    global fail
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fail += 1


# --- routing: explicit phrasing reaches the web model
for phrase in ("search the web for world cup winners",
               "google capital of france",
               "find cheap flights online",
               "look up world cup 2022 online",
               "web search python urllib timeout"):
    r = ctl.handle(phrase)
    chk("routes: %s" % phrase,
        r.get("tool") == "web" and r.get("status") == "done"
        and "2022_FIFA" in (r.get("value") or ""))

# --- the query is what the user asked, not the whole sentence
r = ctl.handle("search the web for world cup winners")
chk("query extracted, not the phrase",
    r.get("query") == "world cup winners")

# --- the answer is a cited summary, not a snippet dump: inline [n]
#     markers, a numbered source list, duplicates collapsed, and a
#     hostless redirect URL never cited
chk("summary carries a numbered citation", "[1]" in (r.get("summary") or ""))
srcs = r.get("sources") or ""
chk("duplicate article cited once", srcs.count("\n") == 1)
chk("dead redirect url dropped", "/go/v1/" not in srcs)
chk("sources are markdown links", "](https://es.wikipedia.org" in srcs)
import rebar_api
md = rebar_api.render(r)
chk("render shows the Sources block", "**Sources**" in md)
chk("render cites inline", "[1]" in md and "[2]" in md)
chk("the summary, not the bullet dump, is rendered",
    "Champions: Argentina" not in md)

# --- doctrine: plain questions never touch the network
calls.clear()
for phrase in ("what is the capital of france",
               "who won the world cup",
               "what is the weather in montevideo",
               "tell me a joke"):
    r = ctl.handle(phrase)
    chk("no network: %s" % phrase, r.get("tool") != "web")
chk("no fetch attempted on plain questions", calls == [])

# --- out-of-scope asks refuse with the no_tool reason (wording lives
#     in rebar_api's friendly map; the model's contract is the reason)
r = ctl.handle("who won the world cup")
chk("out-of-scope asks abstain no_tool",
    r.get("status") == "abstain" and r.get("reason") == "no_tool")

# --- unreachable proxy abstains honestly with the reason as detail
r = ctl.handle("search the web for boom")
chk("unreachable proxy -> honest abstain",
    r.get("status") == "abstain" and r.get("reason") == "no_tool"
    and "unreachable" in (r.get("detail") or ""))

# --- nothing is recorded: the user's archive is untouched by lookups
after = archive_files()
chk("no archive writes on lookups", before == after)

# --- tool requests with 'find/search' still route to tools, not web
r = ctl.handle("search my records for milk")
chk("records search is not a web search", r.get("tool") != "web")

print("WEBSEARCH-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
