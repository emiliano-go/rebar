"""Add and test 10 real-world tools from different fields, data-only.

Grounded in a survey of what agents actually run in production
GitHub issue tracking (github-mcp-server, ~35k stars), CRM /
sales accounts (linkedin-mcp-server, ~4.4k), spreadsheets/stock ops
(excel-mcp-server, ~4.4k), team messaging (slack-mcp-server, ~1.9k),
finance/invoicing and health/prescription verticals (awesome-mcp-servers
directory), research/library (arxiv-mcp-server, ~3.3k), travel, and
consumer subscription/job-tracking verticals.

Every tool below is pure data per the tool contract (registry entry +
archive). The engine is not modified by this file. Running it:
  1. wipes tool_data and seeds all archives (old 4 tools + new 10),
  2. validates the 10 new entries against the contract before appending,
  3. appends them to tools_registry.json,
  4. runs a 55-item cross-field scenario with gold outcomes.
"""

import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebartools.tool_ctl as tool_ctl

ROOT = "/tmp/rebar_suites/tools10"  # isolated: suites never touch production workspaces
shutil.rmtree(ROOT, ignore_errors=True)
DATA = os.path.join(ROOT, "users", "default")
os.makedirs(DATA, exist_ok=True)

REG = tool_ctl.REG

WEEK = {"monday": "2026-12-07", "tuesday": "2026-12-08", "wednesday": "2026-12-09",
        "thursday": "2026-12-10", "friday": "2026-12-11", "saturday": "2026-12-12",
        "sunday": "2026-12-13"}

TOOLS10 = [
    {
        "name": "issues",
        "keywords": ["issue", "issues", "ticket", "tickets", "bug", "bugs", "backlog"],
        "strong_keywords": ["issue", "issues", "ticket", "tickets", "bug", "bugs"],
        "archive": "issues.json", "actions": ["create", "edit", "query"], "id_prefix": "i",
        "fields": {"title": "keyword", "assignee": "person", "due": "date", "done": "boolean"},
        "hard_fields": ["assignee"],
        "nouns": {"specific": ["login", "deploy", "crash", "checkout", "signup"],
                  "generic": ["issue", "ticket", "bug"]}
    },
    {
        "name": "invoices",
        "keywords": ["invoice", "invoices", "billing", "acme", "umbrella", "wayne"],
        "strong_keywords": ["invoice", "invoices", "billing"],
        "archive": "invoices.json", "actions": ["create", "edit", "delete", "query"],
        "id_prefix": "v",
        "fields": {"title": "keyword", "amount": "money", "due": "date", "done": "boolean"},
        "hard_fields": [],
        "nouns": {"specific": ["acme", "umbrella", "wayne"], "generic": ["invoice"]}
    },
    {
        "name": "crm",
        "keywords": ["account", "accounts", "deal", "deals", "lead", "leads", "pipeline",
                     "client", "clients", "globex", "initech", "hooli"],
        "strong_keywords": ["account", "accounts", "deal", "deals", "lead", "leads", "pipeline"],
        "archive": "crm.json", "actions": ["create", "edit", "query"], "id_prefix": "a",
        "fields": {"title": "keyword", "contact": "person", "value": "money"},
        "hard_fields": ["contact"],
        "nouns": {"specific": ["globex", "initech", "hooli"], "generic": ["account", "deal"]}
    },
    {
        "name": "inventory",
        "keywords": ["inventory", "stock", "depot", "supplies", "cables", "scanner",
                     "monitors", "warehouse"],
        "strong_keywords": ["inventory", "stock", "depot", "supplies"],
        "archive": "inventory.json", "actions": ["create", "edit", "delete", "query"],
        "id_prefix": "w",
        "fields": {"item": "keyword", "qty": "number", "location": "place"},
        "hard_fields": ["location"],
        "nouns": {"specific": ["cables", "scanner", "monitors", "routers"],
                  "generic": ["stock", "supplies"]}
    },
    {
        "name": "books",
        "keywords": ["novel", "novels", "reading", "library", "loan", "loans", "iliad",
                     "odyssey", "quixote", "dune", "fiction"],
        "strong_keywords": ["novel", "novels", "reading", "library", "loans"],
        "archive": "books.json", "actions": ["create", "edit", "delete", "query"],
        "id_prefix": "b",
        "fields": {"title": "keyword", "due": "date", "done": "boolean"},
        "hard_fields": [],
        "nouns": {"specific": ["dune", "iliad", "odyssey", "quixote"],
                  "generic": ["novel", "reading"]}
    },
    {
        "name": "meds",
        "keywords": ["medication", "medications", "meds", "dose", "doses", "pill",
                     "pills", "prescription", "amoxicillin", "insulin"],
        "strong_keywords": ["medication", "meds", "dose", "doses", "prescription"],
        "archive": "meds.json", "actions": ["create", "edit", "query"], "id_prefix": "d",
        "fields": {"title": "keyword", "time": "time", "done": "boolean"},
        "hard_fields": [],
        "nouns": {"specific": ["amoxicillin", "insulin"], "generic": ["dose", "med"]}
    },
    {
        "name": "subscriptions",
        "keywords": ["subscription", "subscriptions", "renewal", "renewals", "streaming",
                     "netflix", "spotify", "membership"],
        "strong_keywords": ["subscription", "subscriptions", "renewal"],
        "archive": "subscriptions.json", "actions": ["create", "edit", "delete", "query"],
        "id_prefix": "r",
        "fields": {"title": "keyword", "amount": "money", "renewal": "date"},
        "hard_fields": [],
        "nouns": {"specific": ["netflix", "spotify"], "generic": ["subscription"]}
    },
    {
        "name": "travel",
        "keywords": ["trip", "trips", "travel", "vacation", "getaway", "itinerary",
                     "rome", "tokyo", "paris", "kyoto", "japan"],
        "strong_keywords": ["trip", "trips", "travel", "vacation"],
        "archive": "travel.json", "actions": ["create", "edit", "delete", "query"],
        "id_prefix": "t",
        "fields": {"title": "keyword", "city": "place", "date": "date"},
        "hard_fields": ["city"],
        "nouns": {"specific": ["rome", "tokyo", "paris", "kyoto"], "generic": ["trip"]}
    },
    {
        "name": "jobs",
        "keywords": ["job", "jobs", "role", "roles", "application", "applications",
                     "backend", "frontend", "designer"],
        "strong_keywords": ["job", "jobs", "role", "roles", "application", "applications"],
        "archive": "jobs.json", "actions": ["create", "edit", "query"], "id_prefix": "j",
        "fields": {"title": "keyword", "applied": "date", "done": "boolean"},
        "hard_fields": [],
        "nouns": {"specific": ["backend", "frontend", "designer", "engineer"],
                  "generic": ["role", "application"]}
    },
    {
        "name": "messages",
        "keywords": ["message", "messages", "memo", "memos", "email", "emails", "update",
                     "team", "quarterly", "weekly"],
        "strong_keywords": ["message", "messages", "memo", "memos", "email", "emails"],
        "archive": "messages.json", "actions": ["create", "edit", "query"], "id_prefix": "g",
        "fields": {"title": "keyword", "recipient": "person", "done": "boolean"},
        "hard_fields": ["recipient"],
        "nouns": {"specific": ["quarterly", "weekly", "status", "release"],
                  "generic": ["memo", "message"]}
    },
]

SEEDS = {
    "meetings.json": [
        {"id": "m1", "title": "standup", "date": "2026-12-08", "time": "09:00",
         "location": "Room A", "who": "Team"},
        {"id": "m2", "title": "dentist", "date": "2026-12-07", "time": "15:00",
         "location": "Clinic", "who": "Dr Perez"},
        {"id": "m3", "title": "coffee", "date": "2026-12-07", "time": "10:00",
         "location": "Cafe Central", "who": "Sam"},
        {"id": "m4", "title": "design review", "date": "2026-12-09", "time": "14:00",
         "location": "Room B", "who": "Sarah"},
        {"id": "m5", "title": "1:1", "date": "2026-12-10", "time": "11:00",
         "location": "Room A", "who": "Ana"},
        {"id": "m6", "title": "gym", "date": "2026-12-08", "time": "18:00",
         "location": "Downtown gym", "who": ""},
        {"id": "m7", "title": "budget sync", "date": "2026-12-11", "time": "09:30",
         "location": "Room C", "who": "Finance"},
    ],
    "expenses.json": [
        {"id": "e1", "item": "lunch", "amount": 25.0, "date": "2026-12-07"},
        {"id": "e2", "item": "coffee", "amount": 4.0, "date": "2026-12-08"},
        {"id": "e3", "item": "phone bill", "amount": 40.0, "date": "2026-12-09"},
    ],
    "shopping.json": [
        {"id": "s1", "item": "milk"},
        {"id": "s2", "item": "bread", "qty": 2},
        {"id": "s3", "item": "eggs"},
        {"id": "s4", "item": "butter"},
    ],
    "contacts.json": [],
    "issues.json": [
        {"id": "i1", "title": "login", "assignee": "Sofia", "due": "2026-12-08"},
        {"id": "i2", "title": "crash", "assignee": "Marco", "due": "2026-12-09"},
    ],
    "invoices.json": [
        {"id": "v1", "title": "umbrella", "amount": 800.0, "due": "2026-12-07"},
        {"id": "v2", "title": "wayne", "amount": 450.0, "due": "2026-12-08"},
    ],
    "crm.json": [
        {"id": "a1", "title": "initech", "contact": "Ana", "value": 50000.0},
        {"id": "a2", "title": "hooli", "contact": "Luis", "value": 12000.0},
    ],
    "inventory.json": [
        {"id": "w1", "item": "scanner", "qty": 3, "location": "Depot"},
        {"id": "w2", "item": "monitors", "qty": 12, "location": "Lab"},
    ],
    "books.json": [
        {"id": "b1", "title": "iliad", "due": "2026-12-09"},
        {"id": "b2", "title": "odyssey", "due": "2026-12-10"},
    ],
    "meds.json": [
        {"id": "d1", "title": "insulin", "time": "21:00"},
    ],
    "subscriptions.json": [
        {"id": "r1", "title": "spotify", "amount": 10.0, "renewal": "2026-12-09"},
    ],
    "travel.json": [
        {"id": "t1", "title": "rome", "city": "Italy", "date": "2026-12-08"},
    ],
    "jobs.json": [
        {"id": "j1", "title": "frontend", "applied": "2026-12-07"},
    ],
    "messages.json": [
        {"id": "g1", "title": "weekly", "recipient": "Sofia"},
    ],
}


def get_rec(archive, rid):
    for r in json.load(open(os.path.join(DATA, archive))):
        if r["id"] == rid:
            return r
    return None


def check(label, out, gold):
    bad = []
    for k, v in gold.items():
        got = out.get(k)
        if k == "count":
            ok = isinstance(out.get("records"), list) and len(out["records"]) == v
        elif k == "sum":
            ok = abs((out.get("sum") or 0) - v) < 0.01
        elif k == "rec":
            ok = got is not None and all(got.get(f) == fv for f, fv in v.items())
        else:
            ok = got == v
        if not ok:
            bad.append("%s: got %r want %r" % (k, got, v))
    if bad:
        print("FAIL %-52s %s" % (label[:52], "; ".join(bad)))
        return 1
    print("ok   %s" % label)
    return 0


def _part1(S):
    if os.path.exists(DATA):
        shutil.rmtree(DATA)
    os.makedirs(DATA)
    for S["fn"], S["recs"] in SEEDS.items():
        json.dump(S["recs"], open(os.path.join(DATA, S["fn"]), "w"), indent=1)

    # 2. validate the 10 new entries against the contract BEFORE touching the registry
    for S["t"] in TOOLS10:
        S["errs"] = tool_ctl.validate_tool(S["t"], DATA)
        if S["errs"]:
            raise SystemExit("INVALID tool %s: %s" % (S["t"]["name"], S["errs"]))
    print("contract: 10 new entries validated")

    # 3. append to the registry (refuse duplicates)
    S["reg"] = json.load(open(REG))
    S["names"] = {S["t"]["name"] for S["t"] in S["reg"]["tools"]}
    S["fresh"] = [S["t"] for S["t"] in TOOLS10 if S["t"]["name"] not in S["names"]]
    S["reg"]["tools"].extend(S["fresh"])
    json.dump(S["reg"], open(REG, "w"), indent=2)
    print("registry: %d tools total (%d added now)" % (len(S["reg"]["tools"]), len(S["fresh"])))
    # every registry archive must exist for ToolCtl to load - create any
    # missing one (e.g. tools added by later suites) as an empty archive
    for S["t"] in S["reg"]["tools"]:
        S["ap"] = os.path.join(DATA, S["t"]["archive"])
        if not os.path.exists(S["ap"]):
            json.dump([], open(S["ap"], "w"))
    S["ctl"] = tool_ctl.ToolCtl(data=ROOT)
    return None


def _part2(S):
    S["S"] = [
        # --- issues (GitHub-style ticket tracker) ---
        ("Add the checkout bug with Marco for Friday",
         {"status": "done", "action": "create"}, None, None,
         ("issues.json", "i3", {"title": "checkout", "assignee": "Marco", "due": WEEK["friday"]})),
        ("Mark the login bug as done",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("issues.json", "i1", {"done": True})),
        ("What issues are due on Wednesday?",
         {"status": "done", "action": "query", "count": 1}, None, None, None),
        ("Delete the crash ticket",
         {"status": "abstain", "reason": "action_not_allowed"}, None, None, None),
        ("Move the login bug to Thursday",
         {"status": "pending_confirm", "action": "edit"}, "no", {"status": "declined"},
         ("issues.json", "i1", {"due": "2026-12-08"})),
        # --- invoices (small-business billing) ---
        ("Add the Acme invoice for $2400 due on Friday",
         {"status": "done", "action": "create"}, None, None,
         ("invoices.json", "v3", {"title": "acme", "amount": 2400.0, "due": WEEK["friday"]})),
        ("Mark the Wayne invoice as done",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("invoices.json", "v2", {"done": True})),
        ("How much is the Umbrella invoice?",
         {"status": "done", "action": "query", "sum": 800.0, "count": 1}, None, None, None),
        ("What invoices are due on Monday?",
         {"status": "done", "action": "query", "count": 1}, None, None, None),
        ("Remove the Wayne invoice",
         {"status": "pending_confirm", "action": "delete"}, "confirm", {"status": "done"}, None),
        ("Change the Acme invoice to $3000",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("invoices.json", "v3", {"amount": 3000.0})),
        # --- crm (sales accounts) ---
        ("Add the Globex account with Ana at $50000",
         {"status": "done", "action": "create"}, None, None,
         ("crm.json", "a3", {"title": "globex", "contact": "Ana", "value": 50000.0})),
        ("Move the Initech deal to $80000",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("crm.json", "a1", {"value": 80000.0})),
        ("Show the accounts with Ana",
         {"status": "done", "action": "query", "count": 2}, None, None, None),
        ("Delete the Hooli account",
         {"status": "abstain", "reason": "action_not_allowed"}, None, None, None),
        ("Mark the Hooli deal as done",
         {"status": "abstain", "reason": "unsupported_field"}, None, None, None),
        # --- inventory (stock ops) ---
        ("Add 40 cables in the Depot",
         {"status": "done", "action": "create"}, None, None,
         ("inventory.json", "w3", {"item": "cables", "qty": 40, "location": "Depot"})),
        ("Change the cables stock to 25",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("inventory.json", "w3", {"qty": 25})),
        ("Show the supplies in the Depot",
         {"status": "done", "action": "query", "count": 2}, None, None, None),
        ("Remove the scanner in the Lab",
         {"status": "abstain", "reason": "nonexistent"}, None, None, None),
        ("Remove the scanner from the Depot",
         {"status": "pending_confirm", "action": "delete"}, "confirm", {"status": "done"}, None),
        ("What stock is in the Lab",
         {"status": "done", "action": "query", "count": 1}, None, None, None),
        # --- books (reading library) ---
        ("Add the Dune novel",
         {"status": "done", "action": "create"}, None, None,
         ("books.json", "b3", {"title": "dune"})),
        ("Mark the Iliad as finished",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("books.json", "b1", {"done": True})),
        ("When is the Odyssey due?",
         {"status": "done", "action": "query", "count": 1}, None, None, None),
        ("Remove the Quixote novel",
         {"status": "abstain", "reason": "nonexistent"}, None, None, None),
        ("Move the Dune novel to Saturday",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("books.json", "b3", {"due": WEEK["saturday"]})),
        # --- meds (prescription schedule) ---
        ("Add the amoxicillin dose at 8am",
         {"status": "done", "action": "create"}, None, None,
         ("meds.json", "d2", {"title": "amoxicillin", "time": "08:00"})),
        ("Change the insulin dose to 10pm",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("meds.json", "d1", {"time": "22:00"})),
        ("What meds do I take in the morning?",
         {"status": "done", "action": "query", "count": 1}, None, None, None),
        ("Mark the amoxicillin dose as done",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("meds.json", "d2", {"done": True})),
        ("Remove the amoxicillin dose",
         {"status": "abstain", "reason": "action_not_allowed"}, None, None, None),
        # --- subscriptions (consumer recurring) ---
        ("Add the Netflix subscription for $12 with renewal on Friday",
         {"status": "done", "action": "create"}, None, None,
         ("subscriptions.json", "r2", {"title": "netflix", "amount": 12.0,
                                       "renewal": WEEK["friday"]})),
        ("Change the Netflix subscription to $15",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("subscriptions.json", "r2", {"amount": 15.0})),
        ("Cancel the Spotify subscription",
         {"status": "pending_confirm", "action": "delete"}, "confirm", {"status": "done"}, None),
        ("What subscriptions renew on Tuesday?",
         {"status": "abstain", "reason": "nonexistent"}, None, None, None),
        ("How much is the Netflix subscription?",
         {"status": "done", "action": "query", "sum": 15.0, "count": 1}, None, None, None),
        # --- travel (trips) ---
        ("Add a Tokyo trip in Japan",
         {"status": "done", "action": "create"}, None, None,
         ("travel.json", "t2", {"title": "tokyo", "city": "Japan"})),
        ("Move the Rome trip to Saturday",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("travel.json", "t1", {"date": WEEK["saturday"]})),
        ("Show the trips in Japan",
         {"status": "done", "action": "query", "count": 1}, None, None, None),
        ("Cancel the Rome trip",
         {"status": "pending_confirm", "action": "delete"}, "confirm", {"status": "done"}, None),
        ("Move the Kyoto trip to Sunday",
         {"status": "abstain", "reason": "nonexistent"}, None, None, None),
        # --- jobs (applications) ---
        ("Add the backend role applied on Monday",
         {"status": "done", "action": "create"}, None, None,
         ("jobs.json", "j2", {"title": "backend", "applied": WEEK["monday"]})),
        ("Mark the frontend role as done",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("jobs.json", "j1", {"done": True})),
        ("What jobs did I apply to on Monday?",
         {"status": "done", "action": "query", "count": 2}, None, None, None),
        ("Change the backend role to Tuesday",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("jobs.json", "j2", {"applied": WEEK["tuesday"]})),
        ("Remove the designer role",
         {"status": "abstain", "reason": "action_not_allowed"}, None, None, None),
        # --- messages (team messaging) ---
        ("Add the quarterly memo with Sofia",
         {"status": "done", "action": "create"}, None, None,
         ("messages.json", "g2", {"title": "quarterly", "recipient": "Sofia"})),
        ("Mark the weekly memo as done",
         {"status": "pending_confirm", "action": "edit"}, "confirm", {"status": "done"},
         ("messages.json", "g1", {"done": True})),
        ("Show the memos with Sofia",
         {"status": "done", "action": "query", "count": 2}, None, None, None),
        ("Delete the quarterly memo",
         {"status": "abstain", "reason": "action_not_allowed"}, None, None, None),
        ("Change the quarterly memo to Wednesday",
         {"status": "abstain", "reason": "unsupported_field"}, None, None, None),
        # --- cross-tool / meta ---
        ("Remind me to water the plants",
         {"status": "abstain", "reason": "no_tool"}, None, None, None),
        ("What did I say about the meeting last week?",
         {"status": "abstain", "reason": "unsupported"}, None, None, None),
        ("confirm",
         {"status": "abstain", "reason": "nothing_pending"}, None, None, None),
    ]
    return None


def _part3(S):
    S["fails"] = 0
    S["total"] = 0
    for S["req"], S["gold"], S["follow"], S["fgold"], S["post"] in S["S"]:
        S["total"] += 1
        S["out"] = S["ctl"].handle(S["req"])
        S["fails"] += check(S["req"], S["out"], S["gold"])
        if S["follow"]:
            S["out2"] = S["ctl"].handle(S["follow"])
            if S["fgold"]:
                S["fails"] += check("  -> %r" % S["follow"], S["out2"], S["fgold"])
        if S["post"]:
            S["archive"], S["rid"], S["want"] = S["post"]
            S["r"] = get_rec(S["archive"], S["rid"])
            if S["r"] is None or any(S["r"].get(S["f"]) != S["v"] for S["f"], S["v"] in S["want"].items()):
                print("FAIL %-52s post-state %s %s: %s" % (S["req"][:52], S["archive"], S["rid"], S["r"]))
                S["fails"] += 1

    print("\n%d/%d pass, %d fail" % (S["total"] - S["fails"], S["total"], S["fails"]))
    # end-state invariants
    S["inv"] = {
        "issues.json": [("i1", "due", "2026-12-08", "declined edit left due unchanged")],
        "invoices.json": [("v2", None, None, "wayne removed")],
        "inventory.json": [("w1", None, None, "scanner removed"),
                           ("w2", "qty", 12, "monitors untouched")],
        "subscriptions.json": [("r1", None, None, "spotify removed")],
        "travel.json": [("t1", None, None, "rome removed")],
        "meds.json": [("d1", "time", "22:00", "insulin moved to 22:00")],
    }
    S["bad"] = 0
    for S["archive"], S["checks2"] in S["inv"].items():
        for S["rid"], S["fld"], S["val"], S["why"] in S["checks2"]:
            S["r"] = get_rec(S["archive"], S["rid"])
            if S["fld"] is None:
                if S["r"] is not None:
                    print("INVARIANT FAIL: %s %s exists (%s)" % (S["archive"], S["rid"], S["why"]))
                    S["bad"] += 1
            elif S["r"] is None or S["r"].get(S["fld"]) != S["val"]:
                print("INVARIANT FAIL: %s %s wrong %s (%s)" % (S["archive"], S["rid"], S["fld"], S["why"]))
                S["bad"] += 1
    print("end-state invariants: %s" % ("all hold" if S["bad"] == 0 else "%d broken" % S["bad"]))
    return S["fails"] + S["bad"]
    return None



def main():
    S = {}
    r = _part1(S)
    if r is not None:
        return r
    r = _part2(S)
    if r is not None:
        return r
    r = _part3(S)
    if r is not None:
        return r
    return 0


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
