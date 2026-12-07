"""Web lookup organ regression tests (07/12/26).

Covers the routing doctrine and the handler contract:
1. EXPLICIT web phrasing routes to the web organ; plain questions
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
os.environ["LOOM_TOTEM"] = "0"

ROOT = "/tmp/loom_suites/websearch_test"  # isolated: never touch production
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "users", "default"), exist_ok=True)

# registry isolation: register_tool persists to LOOM_REGISTRY_FILE;
# without this the shipped tools_registry.json absorbs test state
REG = os.path.join(ROOT, "registry.json")
with open(REG, "w") as fh:
    json.dump({"tools": []}, fh)
os.environ["LOOM_REGISTRY_FILE"] = REG

import tool_ctl
import web_fetch


def fake_condense(query):
    if query == "boom":
        return ("abstain", "web unreachable: connection refused", None)
    return ("answer",
            "- Wikipedia - Argentina won the 2022 final on penalties. "
            "(https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_final)",
            "https://en.wikipedia.org/wiki/2022_FIFA_World_Cup_final")


calls = []


def spy_condense(query):
    calls.append(query)
    return fake_condense(query)


web_fetch.condense = spy_condense

ctl = tool_ctl.ToolCtl(data=ROOT)
before = sorted(os.listdir(os.path.join(ROOT, "users", "default")))

fail = 0


def chk(name, cond):
    global fail
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fail += 1


# --- routing: explicit phrasing reaches the web organ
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
#     in loom_api's friendly map; the organ's contract is the reason)
r = ctl.handle("who won the world cup")
chk("out-of-scope asks abstain no_tool",
    r.get("status") == "abstain" and r.get("reason") == "no_tool")

# --- unreachable proxy abstains honestly with the reason as detail
r = ctl.handle("search the web for boom")
chk("unreachable proxy -> honest abstain",
    r.get("status") == "abstain" and r.get("reason") == "no_tool"
    and "unreachable" in (r.get("detail") or ""))

# --- nothing is recorded: the user's archive is untouched by lookups
after = sorted(os.listdir(os.path.join(ROOT, "users", "default")))
chk("no archive writes on lookups", before == after)

# --- tool requests with 'find/search' still route to tools, not web
r = ctl.handle("search my records for milk")
chk("records search is not a web search", r.get("tool") != "web")

print("WEBSEARCH-TEST-DONE fail=%d" % fail)
sys.exit(1 if fail else 0)
