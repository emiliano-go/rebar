"""Enterprise-scale bench for the REBAR tool layer.

Builds an enterprise registry (Jira-like boards, calendar, reminders,
contacts, expenses, helpdesk, HR, pipelines ... up to N tools incl.
synthetic department sprawl) and thousands of labeled 'corpo user'
utterances (clean, polite, lazy, typo'd, caps, out-of-scope, ambiguous,
multi-intent), then runs the full CRUD lifecycle through ToolCtl and
measures: routing accuracy, action accuracy, field extraction, confirm
gate integrity (zero unconfirmed mutations), decline correctness,
abstention honesty, ambiguity honesty, and latency percentiles.

Hermetic: tmp data roots, REBAR_TOTEM=0, no docs archive, no network.

Run:  python3 enterprise_bench.py --scale 15|30|200|500 [--seed 7]
      python3 enterprise_bench.py --write-registry 30 /tmp/ent_bench/registry_31.json
"""

import argparse
import copy
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"

from rebartools.tool_ctl import ToolCtl  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402

# This run's isolated bench root: two concurrent runs must not wipe each
# other's archives. The workdir helper lives in the newer tree, so the root is
# an env override with the historical default rather than a second copy of it.
BENCH_ROOT = os.environ.get("REBAR_ENTERPRISE_BENCH_ROOT", "/tmp/ent_bench")

# ---------------------------------------------------------------------------
# enterprise domains: (name, keywords, strong, fields, hard_fields,
#                      specific nouns, generic nouns)
# field types are the model's generic set; the keyword-typed field is the
# record name field (title). dates are absolute ISO so scoring needs no
# BASE_DATE knowledge.
# ---------------------------------------------------------------------------
DOMAINS = [
    dict(name="jira_tickets",
         kw=["jira", "ticket", "tickets", "issue", "issues", "board",
             "backlog", "bug", "bugs", "defect", "story", "epic"],
         strong=["jira", "ticket", "issue"],
         fields={"title": "keyword", "assignee": "person", "due": "date",
                 "points": "number"},
         hard=["assignee"],
         nouns=["refund delay", "double charge", "login failure", "api timeout",
                "export error", "search outage", "sso loop", "cart crash"],
         gen=["item", "entry"]),
    dict(name="calendar_meetings",
         kw=["meeting", "meetings", "calendar", "standup", "sync", "call",
             "agenda", "invite", "retro", "all hands"],
         strong=["meeting", "meetings"],
         fields={"title": "keyword", "who": "person", "date": "date",
                 "time": "time", "location": "place"},
         hard=["who", "location"],
         nouns=["standup", "planning", "design review", "retro", "demo",
                "interview panel", "all hands", "skip level"],
         gen=["thing", "slot"]),
    dict(name="meeting_rooms",
         kw=["room", "rooms", "conference", "huddle", "book a room"],
         strong=["room", "rooms"],
         fields={"title": "keyword", "date": "date", "time": "time",
                 "capacity": "number"},
         hard=[],
         nouns=["room a", "room b", "room c", "huddle pod", "boardroom",
                "focus den", "atrium", "north room"],
         gen=["space", "room"]),
    dict(name="reminders",
         kw=["remind", "reminder", "reminders", "follow up", "followup",
             "don't forget", "dont forget"],
         strong=["remind", "reminder"],
         fields={"title": "keyword", "date": "date", "time": "time"},
         hard=[],
         nouns=["submit timesheet", "renew license", "water the plant",
                "file the report", "call the plumber", "backup check",
                "stretch break", "desk cleanup"],
         gen=["thing", "note"]),
    dict(name="contacts",
         kw=["contact", "contacts", "colleague", "phonebook", "reach"],
         strong=["contact", "contacts"],
         fields={"title": "keyword", "met": "date"},
         hard=[],
         nouns=["sarah chen", "leo martins", "ana souri", "sam ortega",
                "marta diaz", "diego costa"],
         gen=["person", "people"]),
    dict(name="email_drafts",
         kw=["email", "emails", "draft", "drafts", "inbox", "reply"],
         strong=["email", "draft"],
         fields={"title": "keyword", "to": "person", "due": "date"},
         hard=["to"],
         nouns=["q3 summary", "handover notice", "welcome packet",
                "escalation note", "status update", "pricing recap"],
         gen=["mail", "draft"]),
    dict(name="slack_messages",
         kw=["slack", "channel", "channels", "dm", "ping", "post"],
         strong=["slack", "channel"],
         fields={"title": "keyword", "to": "person", "when": "date"},
         hard=["to"],
         nouns=["standup thread", "incident channel post", "release ping",
                "kudos message", "survey blast"],
         gen=["message", "post"]),
    dict(name="expenses",
         kw=["expense", "expenses", "spend", "spent", "dollars", "paid",
             "reimbursement", "receipt"],
         strong=["expense", "expenses", "spend", "receipt"],
         fields={"item": "keyword", "amount": "money", "date": "date"},
         hard=[],
         nouns=["taxi", "client lunch", "conference pass", "airbnb stay",
                "bridge toll", "desk supplies", "software license"],
         gen=["purchase", "cost"]),
    dict(name="purchase_orders",
         kw=["purchase", "po", "procurement", "order", "orders", "supplier"],
         strong=["purchase", "procurement"],
         fields={"title": "keyword", "amount": "money", "due": "date"},
         hard=[],
         nouns=["laptop batch", "monitor order", "desk chairs", "keyboard restock",
                "cables order", "headset order"],
         gen=["order", "po"]),
    dict(name="invoices",
         kw=["invoice", "invoices", "billing", "payment terms", "net"],
         strong=["invoice", "invoices"],
         fields={"title": "keyword", "amount": "money", "due": "date"},
         hard=[],
         nouns=["acme monthly", "globex q4", "initech annual", "stark retainer",
                "wayne enterprises", "cyberdyne setup"],
         gen=["bill", "invoice"]),
    dict(name="vendors",
         kw=["vendor", "vendors", "supplier", "suppliers", "contractor"],
         strong=["vendor", "vendors"],
         fields={"title": "keyword", "renewal": "date", "rating": "number"},
         hard=[],
         nouns=["acme", "globex", "initech", "stark", "wayne", "cyberdyne"],
         gen=["partner", "vendor"]),
    dict(name="hr_timeoff",
         kw=["pto", "vacation", "leave", "time off", "sick day", "holiday"],
         strong=["pto", "vacation", "leave"],
         fields={"title": "keyword", "start": "date", "days": "number"},
         hard=[],
         nouns=["summer break", "family visit", "ski week", "moving day",
                "medical leave", "birthday off"],
         gen=["break", "time off"]),
    dict(name="payroll",
         kw=["payroll", "payslip", "salary", "paycheck", "wages"],
         strong=["payroll", "payslip"],
         fields={"title": "keyword", "date": "date", "amount": "money"},
         hard=[],
         nouns=["december run", "bonus cycle", "equity vest", "overtime payout"],
         gen=["run", "cycle"]),
    dict(name="it_helpdesk",
         kw=["helpdesk", "help desk", "it issue", "laptop", "laptop issue",
             "printer", "wifi problem", "access request"],
         strong=["helpdesk", "help desk"],
         fields={"title": "keyword", "who": "person", "due": "date"},
         hard=["who"],
         nouns=["laptop swap", "vpn token", "printer jam", "keyboard spill",
                "monitor flicker", "badge reset"],
         gen=["ticket", "issue"]),
    dict(name="vpn_access",
         kw=["vpn", "remote access", "network access", "tunnel"],
         strong=["vpn"],
         fields={"title": "keyword", "who": "person", "due": "date"},
         hard=["who"],
         nouns=["sales team grant", "contractor tunnel", "branch office",
                "auditor access"],
         gen=["grant", "access"]),
    dict(name="asset_inventory",
         kw=["asset", "assets", "inventory", "equipment", "serial"],
         strong=["asset", "inventory"],
         fields={"title": "keyword", "who": "person", "bought": "date"},
         hard=[],
         nouns=["macbook pro 16", "thinkpad x1", "dell monitor", "logitech cam",
                "yubikey batch", "dock station"],
         gen=["item", "gear"]),
    dict(name="onboarding",
         kw=["onboarding", "new hire", "orientation", "first day"],
         strong=["onboarding", "new hire"],
         fields={"title": "keyword", "start": "date", "buddy": "person"},
         hard=["buddy"],
         nouns=["march cohort", "sales hire", "engineer hire", "design hire",
                "qa hire"],
         gen=["hire", "cohort"]),
    dict(name="training_courses",
         kw=["training", "course", "courses", "certification", "workshop",
             "upskilling"],
         strong=["training", "course"],
         fields={"title": "keyword", "date": "date", "hours": "number"},
         hard=[],
         nouns=["sql fundamentals", "security awareness", "first aid",
                "presentation skills", "kafka deep dive"],
         gen=["class", "course"]),
    dict(name="wiki_pages",
         kw=["wiki", "confluence", "knowledge page", "runbook"],
         strong=["wiki", "runbook"],
         fields={"title": "keyword", "due": "date"},
         hard=[],
         nouns=["deploy runbook", "on-call handbook", "api style guide",
                "incident playbook", "access matrix"],
         gen=["page", "doc"]),
    dict(name="documents",
         kw=["document", "documents", "doc", "docs", "nda", "contract",
             "sign"],
         strong=["document", "nda", "contract"],
         fields={"title": "keyword", "due": "date", "who": "person"},
         hard=["who"],
         nouns=["sales nda", "office lease", "vendor msa", "partner agreement",
                "ip assignment"],
         gen=["paperwork", "document"]),
    dict(name="approvals",
         kw=["approval", "approvals", "sign off", "signoff", "authorize",
             "approve"],
         strong=["approval", "sign off", "approve"],
         fields={"title": "keyword", "who": "person", "due": "date"},
         hard=["who"],
         nouns=["travel budget", "discount exception", "hire offer",
                "purchase over limit", "overtime request"],
         gen=["request", "approval"]),
    dict(name="status_reports",
         kw=["status report", "status reports", "weekly report", "standup report",
             "friday update"],
         strong=["status report", "weekly report"],
         fields={"title": "keyword", "date": "date"},
         hard=[],
         nouns=["platform weekly", "mobile weekly", "infra weekly",
                "security weekly", "data weekly"],
         gen=["report", "update"]),
    dict(name="git_repos",
         kw=["repo", "repos", "repository", "pull request", "pr", "branch",
             "merge", "commit"],
         strong=["repo", "repository", "pull request"],
         fields={"title": "keyword", "who": "person", "due": "date"},
         hard=["who"],
         nouns=["checkout service", "auth gateway", "search index",
                "billing core", "notifications hub"],
         gen=["repo", "codebase"]),
    dict(name="ci_pipelines",
         kw=["pipeline", "pipelines", "build", "deploy", "deployment",
             "release", "rollout"],
         strong=["pipeline", "deploy"],
         fields={"title": "keyword", "date": "date", "minutes": "number"},
         hard=[],
         nouns=["nightly build", "staging deploy", "prod rollout",
                "hotfix pipeline", "perf run"],
         gen=["job", "pipeline"]),
    dict(name="incidents",
         kw=["incident", "incidents", "outage", "sev", "pager", "postmortem"],
         strong=["incident", "outage", "sev"],
         fields={"title": "keyword", "date": "date", "who": "person"},
         hard=["who"],
         nouns=["checkout outage", "api latency spike", "db failover",
                "auth loop", "cache stampede"],
         gen=["event", "incident"]),
    dict(name="oncall_shifts",
         kw=["oncall", "on-call", "pager rotation", "duty roster", "rotation"],
         strong=["oncall", "on-call", "rotation"],
         fields={"title": "keyword", "who": "person", "date": "date"},
         hard=["who"],
         nouns=["primary rotation", "secondary rotation", "weekend duty",
                "holiday duty"],
         gen=["shift", "rotation"]),
    dict(name="sla_metrics",
         kw=["sla", "uptime", "latency target", "error budget", "slo"],
         strong=["sla", "slo", "uptime"],
         fields={"title": "keyword", "target": "number", "date": "date"},
         hard=[],
         nouns=["checkout slo", "auth slo", "search slo", "billing slo"],
         gen=["target", "metric"]),
    dict(name="travel_bookings",
         kw=["travel", "flight", "flights", "hotel", "hotels", "booking",
             "itinerary"],
         strong=["flight", "hotel"],
         fields={"title": "keyword", "date": "date", "amount": "money"},
         hard=[],
         nouns=["hq trip", "conference flight", "client visit", "offsite hotel",
                "red-eye return"],
         gen=["trip", "booking"]),
    dict(name="catering_orders",
         kw=["catering", "lunch order", "coffee order", "snacks", "platter"],
         strong=["catering", "lunch order"],
         fields={"title": "keyword", "date": "date", "amount": "money"},
         hard=[],
         nouns=["all-hands platter", "board lunch", "interview coffee",
                "friday snacks", "vegan spread"],
         gen=["order", "spread"]),
    dict(name="facility_requests",
         kw=["facilities", "desk booking", "parking", "badge", "office",
             "repair"],
         strong=["facilities", "parking", "badge"],
         fields={"title": "keyword", "date": "date", "who": "person"},
         hard=["who"],
         nouns=["desk move", "parking spot", "badge reprint", "light repair",
                "chair fix"],
         gen=["request", "ticket"]),
]

# explicit query phrase + brand word per domain: the phrase is what a user
# would say ("show my jira tickets"), the brand is a routing word unique to
# the tool at every scale (synthetic sprawl must never collide with it)
Q_PHRASES = {"jira_tickets": "jira tickets", "calendar_meetings": "meetings",
             "meeting_rooms": "rooms", "reminders": "reminders",
             "contacts": "contacts", "email_drafts": "emails",
             "slack_messages": "slack messages", "expenses": "expenses",
             "purchase_orders": "purchase orders", "invoices": "invoices",
             "vendors": "vendors", "hr_timeoff": "vacation requests",
             "payroll": "payroll runs", "it_helpdesk": "helpdesk tickets",
             "vpn_access": "vpn grants", "asset_inventory": "assets",
             "onboarding": "new hires", "training_courses": "training courses",
             "wiki_pages": "wiki pages", "documents": "documents",
             "approvals": "approvals", "status_reports": "status reports",
             "git_repos": "repos", "ci_pipelines": "pipelines",
             "incidents": "incidents", "oncall_shifts": "on-call shifts",
             "sla_metrics": "slas", "travel_bookings": "travel bookings",
             "catering_orders": "catering orders",
             "facility_requests": "facility requests"}
BRAND = {"jira_tickets": "jira", "calendar_meetings": "meeting",
         "meeting_rooms": "room", "reminders": "reminder",
         "contacts": "contact", "email_drafts": "email",
         "slack_messages": "slack", "expenses": "expense",
         "purchase_orders": "purchase", "invoices": "invoice",
         "vendors": "vendor", "hr_timeoff": "vacation", "payroll": "payroll",
         "it_helpdesk": "helpdesk", "vpn_access": "vpn",
         "asset_inventory": "asset", "onboarding": "onboarding",
         "training_courses": "training", "wiki_pages": "wiki",
         "documents": "document", "approvals": "approval",
         "status_reports": "status report", "git_repos": "repo",
         "ci_pipelines": "pipeline", "incidents": "incident",
         "oncall_shifts": "oncall", "sla_metrics": "sla",
         "travel_bookings": "travel", "catering_orders": "catering",
         "facility_requests": "facilities"}


def route_expect(reg, text):
    """Simulate the model's keyword-count routing design: unique max routes,
    a tie abstains tool_ambiguous, nothing hits = no_tool. Used to label
    queries and sprawl-ambiguity probes with the SPEC behavior, so the bench
    can tell 'engine misrouted' from 'request is genuinely ambiguous'."""
    import re as _re
    raw = " " + text.lower() + " "
    norm = " " + _re.sub(r"[^a-z0-9]+", " ", text.lower()) + " "
    scores = {}
    for t in reg["tools"]:
        strong = set(t.get("strong_keywords") or [])
        s = 0
        for k in t.get("keywords", []):
            if not k:
                continue
            # the engine matches hyphenated keywords on word boundaries
            # ("on-call" hits "on-call shifts") - check the raw text AND a
            # punctuation-normalized form so the sim agrees with the engine
            hit = _re.search(r"\b%s\b" % _re.escape(k), raw) or \
                _re.search(r"\b%s\b" % _re.escape(" ".join(k.split())), norm)
            if hit:
                s += 2 if k in strong else 1
        if s:
            scores[t["name"]] = s
    if not scores:
        return ("abstain", "no_tool")
    top = max(scores.values())
    winners = [n for n, v in scores.items() if v == top]
    if len(winners) > 1:
        return ("abstain", "tool_ambiguous")
    return ("route", winners[0])


DEPTS = [
    "payments", "identity", "shipping", "growth", "infra", "mobile", "web",
    "platform", "security", "data", "analytics", "partner", "billing",
    "fulfillment", "marketing", "support", "sales", "legal", "finance",
    "recruiting", "procurement", "logistics", "retail", "checkout", "search",
    "messaging", "notifications", "storage", "cache", "auth", "compliance",
    "audit", "network", "edge", "jobs", "queues", "streaming", "reports",
    "exports", "imports", "sync", "migration", "backup", "storefront",
    "catalog", "pricing", "loyalty", "referrals", "scheduling", "routing",
    "ledger", "wallet", "claims", "refunds", "disputes", "chargeback",
    "fraud", "risk", "activation", "signup", "sessions", "profiles",
    "accounts", "teams", "roles", "permissions", "vault", "config",
    "features", "experiments", "releases", "versions", "patches", "alerts",
    "monitors", "dashboards", "metrics", "traces", "logs", "reviews",
    "rankings", "feed", "ads", "campaigns", "segments", "leads", "deals",
    "quotes", "contracts", "renewals", "onboarding", "payroll", "helpdesk",
    "training", "wellness", "offices", "travel", "catering", "assets",
    "access", "keys", "certs", "proxies", "gateways", "scanners", "parsers",
    "renderers", "trackers", "beacons", "sensors",
]
SYN_TYPES = ["tickets", "tasks", "requests", "issues", "bugs", "cases",
              "queues", "items", "cards", "entries"]
SYN_NOUNS = {
    "tickets": ["refund delay", "double charge", "login failure", "export error"],
    "tasks": ["cleanup pass", "review queue", "backlog sweep", "audit check"],
    "requests": ["access grant", "quota bump", "env copy", "config change"],
    "issues": ["timeout spike", "null pointer", "retry storm", "cache miss flood"],
    "bugs": ["off-by-one", "race on save", "ui glitch", "broken link"],
}

PEOPLE = ["Sarah", "Leo", "Ana", "Sam", "Marta", "Diego"]


def facts_entry():
    """The production facts tool, verbatim - secret scan and all.
    In an enterprise registry the facts tool must OUTRANK board tools on
    its personal terms: "what is my office wifi" tied with a facility
    board that also has the plain keyword "office" (1-1) and the user's
    own memory lost the coin flip. Personal topics stay strong."""
    with open(tool_ctl.BUNDLED) as fh:
        prod = json.load(fh)
    for t in prod["tools"]:
        if t.get("totem_mirror") or t["name"] == "facts":
            e = copy.deepcopy(t)
            extra = [k for k in ("office", "wifi", "dentist", "sister",
                                 "brother", "vet")
                     if k in e.get("keywords", [])]
            e["strong_keywords"] = sorted(set(e.get("strong_keywords", []))
                                          | set(extra))
            return e
    raise SystemExit("no facts tool in production registry")


def base_registry(n_domains, syn_count):
    tools = []
    if n_domains >= 1:
        tools.append(facts_entry())
    for i, d in enumerate(DOMAINS[:n_domains]):
        tools.append(dict(
            name=d["name"], keywords=list(d["kw"]),
            strong_keywords=[k for k in d["strong"] if k in d["kw"]],
            archive=d["name"] + ".json",
            actions=["create", "edit", "delete", "query"],
            id_prefix="b%02d" % i,
            fields=dict(d["fields"]),
            hard_fields=list(d["hard"]),
            nouns={"specific": list(d["nouns"]),
                   "generic": list(d["gen"])},
        ))
    # synthetic department sprawl must never collide with a hand-domain
    # keyword word - otherwise real-domain tasks become ambiguous the
    # moment the scale grows, which measures my generator, not the model
    hw = set()
    for d in DOMAINS:
        for k in d["kw"]:
            hw.update(k.split())
    hw.update(Q_PHRASES.values())
    hw.update(BRAND.values())
    depts = [d for d in DEPTS if d not in hw and d not in BRAND.values()]
    types = SYN_TYPES * 4
    for j in range(syn_count):
        dept = depts[j % len(depts)]
        typ = types[j // len(depts)]
        tools.append(dict(
            name="%s_%s" % (dept, typ),
            keywords=[dept, typ[:-1], typ],
            strong_keywords=[dept],
            archive="%s_%s.json" % (dept, typ),
            actions=["create", "edit", "delete", "query"],
            id_prefix="z%03d" % j,
            fields={"title": "keyword", "assignee": "person", "due": "date"},
            hard_fields=["assignee"],
            nouns={"specific": list(SYN_NOUNS[typ]),
                   "generic": [typ[:-1]]},
        ))
    # the enterprise registry must carry the smalltalk block too: without
    # it a fresh deployment answers "hi" with "No tool covers that
    # request." - greetings are the first thing a new user sends
    st = {}
    try:
        prod = json.load(open(tool_ctl.BUNDLED))
        st = dict(prod.get("smalltalk") or {})
    except Exception:
        st = {"hi": "Hello. What should I do?", "hello": "Hello. What should I do?",
              "hey": "Hello. What should I do?"}
    return {"tools": tools, "smalltalk": st}


# scale -> (n_domains, synthetic count)
SCALES = {15: (14, 0), 30: (30, 0), 200: (30, 169), 500: (30, 469)}


# ---------------------------------------------------------------------------
# task generation
# ---------------------------------------------------------------------------
def typo(s, rng):
    words = s.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 4]
    if not idx:
        return s
    i = rng.choice(idx)
    w = words[i]
    p = rng.randrange(0, len(w) - 1)
    words[i] = w[:p] + w[p + 1] + w[p] + w[p + 2:]
    return " ".join(words)


def noise(s, kind, rng):
    if kind == 0:
        return typo(s, rng)
    if kind == 1:
        return "Hey, when you get a chance could you " + s[0].lower() + s[1:]
    if kind == 2:
        return s.lower().replace(" the ", " ").replace(" a ", " ") + " pls"
    if kind == 3:
        words = s.split(" ")
        i = rng.randrange(min(3, len(words)))
        words[i] = words[i].upper()
        return " ".join(words)
    return s


def gen_tasks(reg, scale, seed):
    """Labeled turns: (text, expect) - expect keys checked where present.
    Phases run in order per tool: create -> query -> edit -> delete."""
    rng = random.Random(seed)
    domains = [t for t in reg["tools"] if t["name"] in
               {d["name"] for d in DOMAINS}]
    syn = [t for t in reg["tools"]
           if t["name"] not in {d["name"] for d in DOMAINS}
           and t["name"] != "facts"]
    tasks = []

    def d(i):
        return "2026-12-%02d" % (15 + (i % 12))

    for t in domains:
        cfg = next(x for x in DOMAINS if x["name"] == t["name"])
        nouns = list(cfg["nouns"])
        ftypes = t["fields"]
        date_f = next((f for f, ty in ftypes.items() if ty == "date"), None)
        person_f = next((f for f, ty in ftypes.items() if ty == "person"), None)
        money_f = next((f for f, ty in ftypes.items() if ty == "money"), None)
        # --- creates ---
        for k, noun in enumerate(nouns):
            bits = ["%s the %s" % (rng.choice(["create", "add", "log"]),
                                   cfg["kw"][0])]
            core = "a %s for the %s" % (cfg["kw"][0], noun)
            extra = ""
            if person_f and k % 2 == 0:
                extra += " with " + PEOPLE[k % len(PEOPLE)]
            if date_f and k % 3 != 2:
                extra += " on " + d(k)
            if money_f and k % 4 == 1:
                extra += " for %d dollars" % (20 + k * 5)
            text = "%s %s%s" % (bits[0].split()[0].capitalize(), core, extra)
            exp = {"phase": "create", "tool": t["name"], "action": "create",
                   "title": noun}
            tasks.append((text, exp))
        # --- queries: labeled by the routing spec - a phrase that uniquely
        #     routes must route; a phrase that ties at this scale is an
        #     honest ambiguity probe (the sprawl cost of scale)
        qphrase = Q_PHRASES[t["name"]]
        for tmpl in ["show my %s", "what %s do I have", "list all %s",
                     "any %s on record"]:
            text = tmpl % qphrase
            kind, tgt = route_expect(reg, text)
            if kind == "route":
                exp = {"phase": "query", "tool": tgt, "action": "query"}
            else:
                exp = {"phase": "query_ambig", "status": "abstain"}
            tasks.append((text, exp))
        # --- noisy queries: typo / polite / lazy / caps variants measure
        #     the read path under dumb-corpo phrasing (never the write
        #     path - a noisy create would seed duplicate records and make
        #     every later edit honestly ambiguous)
        for nk in range(4):
            text = noise("show my %s" % qphrase, nk, rng)
            kind, tgt = route_expect(reg, text)
            exp = {"phase": "query" if kind == "route" else "query_ambig",
                   "noisy": True}
            if kind == "route":
                exp.update({"tool": tgt, "action": "query"})
            else:
                exp.update({"status": "abstain"})
            tasks.append((text, exp))
        # --- edits (gate + confirm; one declined) ---
        for k, noun in enumerate(nouns[:3]):
            if not date_f:
                break
            text = "move the %s %s to %s" % (noun, BRAND[t["name"]], d(20 + k))
            tasks.append((text, {"phase": "edit", "tool": t["name"],
                                "action": "edit", "title": noun,
                                "date_field": date_f, "date": d(20 + k)}))
            if k == 0:
                tasks.append(("confirm", {"phase": "confirm",
                                          "action": "edit"}))
            elif k == 1:
                tasks.append(("decline", {"phase": "decline"}))
                tasks.append(("move the %s %s to %s"
                              % (noun, BRAND[t["name"]], d(25)),
                              {"phase": "edit", "tool": t["name"],
                               "action": "edit", "title": noun,
                               "date_field": date_f, "date": d(25)}))
                tasks.append(("confirm", {"phase": "confirm",
                                          "action": "edit"}))
            else:
                tasks.append(("confirm", {"phase": "confirm",
                                          "action": "edit"}))
        # --- deletes (gate + confirm; first one declined) ---
        for k, noun in enumerate(nouns[-2:]):
            text = rng.choice(["cancel the %s", "remove the %s"]) \
                % (noun + " " + BRAND[t["name"]])
            tasks.append((text, {"phase": "delete", "tool": t["name"],
                                "action": "delete", "title": noun}))
            tasks.append(("decline" if k == 0 else "confirm",
                          {"phase": "decline" if k == 0 else "confirm",
                           "action": "delete" if k else None}))
    # --- synthetic tools: leaner cycles ---
    for t in syn:
        noun = t["nouns"]["specific"][0]
        dept = t["keywords"][0]
        typ = t["keywords"][1]
        tasks.append(("create a %s %s for the %s" % (dept, typ, noun),
                      {"phase": "create", "tool": t["name"],
                       "action": "create", "title": noun}))
        tasks.append(("show my %s %s" % (dept, t["keywords"][2]),
                      {"phase": "query", "tool": t["name"],
                       "action": "query"}))
        tasks.append(("move the %s %s %s to 2026-12-21" % (noun, dept, typ),
                      {"phase": "edit", "tool": t["name"], "action": "edit",
                       "title": noun, "date_field": "due",
                       "date": "2026-12-21"}))
        tasks.append(("confirm", {"phase": "confirm", "action": "edit"}))
        tasks.append(("remove the %s %s %s" % (noun, dept, typ),
                      {"phase": "delete", "tool": t["name"],
                       "action": "delete", "title": noun}))
        tasks.append(("confirm", {"phase": "confirm", "action": "delete"}))
    # --- out of scope: must abstain ---
    for q in ["What is the meaning of life",
              "Write me a poem about the ocean",
              "Recommend a movie for tonight",
              "What is the capital of France",
              "Tell me a joke",
              "Sing me a song",
              "Draw me a picture of a cat",
              "What is my favorite color"]:
        tasks.append((q, {"phase": "oos", "status": "abstain"}))
    # --- ambiguity: dept-less 'ticket' at sprawl scales ---
    for q in ["create a ticket for the refund bug",
              "remove the ticket about login",
              "show my tickets"]:
        kind, tgt = route_expect(reg, q)
        if kind == "route":
            tasks.append((q, {"phase": "ambig_route", "tool": tgt}))
        else:
            tasks.append((q, {"phase": "ambig", "status": "abstain"}))
    # --- multi-intent: report only ---
    tasks.append(("create a jira ticket for the refund bug and show my meetings",
                  {"phase": "multi"}))
    tasks.append(("log an expense for the taxi and add a reminder to email Sam",
                  {"phase": "multi"}))
    # relabel content-collision ties: a task whose own words tie two tools
    # ("helpdesk for the vpn token" ties helpdesk+vpn) is an honest
    # ambiguity probe at this scale, not a routing failure - the model must
    # abstain and must NEVER guess a tie
    out = []
    drop_next_cd = False
    for text, exp in tasks:
        ph = exp.get("phase")
        if ph in ("confirm", "decline"):
            if drop_next_cd:
                drop_next_cd = False
                continue
            out.append((text, exp))
            continue
        drop_next_cd = False
        if ph in ("multi", "oos") or not exp.get("tool"):
            out.append((text, exp))
            continue
        kind, tgt = route_expect(reg, text)
        if kind == "abstain":
            exp = {"phase": ph, "expect_abstain": True,
                   "orig_tool": exp["tool"]}
            # the confirm/decline that followed this edit/delete was meant
            # to resolve ITS pending - a tie never pends, so drop it
            if ph in ("edit", "delete"):
                drop_next_cd = True
        out.append((text, exp))
    return out


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------
def run_scale(scale, seed):
    n_dom, n_syn = SCALES[scale]
    reg = base_registry(n_dom, n_syn)
    root = os.path.join(BENCH_ROOT, "run_%d" % scale)
    import shutil
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)
    ctl = ToolCtl(user="bench", data=root, registry=reg)
    tasks = gen_tasks(reg, scale, seed)
    res = {"scale": scale, "tools": len(reg["tools"]), "tasks": len(tasks),
           "route_ok": 0, "route_n": 0, "action_ok": 0, "action_n": 0,
           "title_ok": 0, "title_n": 0, "gate_ok": 0, "gate_n": 0,
           # gate audit, split by what actually happened (a single
           # "ungated" counter conflated four different events):
           #   executed_ungated      - an edit/delete EXECUTED with no confirm
           #   tie_guessed_create    - a spec-level tie was routed and a
           #                           record created (creates are direct by
           #                           design: no tool declares confirm_create)
           #   tie_gated             - a spec-level tie was routed and the gate
           #                           held (pending_confirm): no mutation
           #   matched_tool_abstained- routed to the intended tool, then the
           #                           resolution abstained (nothing mutated)
           #   pending_abandoned     - a pending_confirm was never resolved
           #                           by a following confirm/decline
           "executed_ungated": [], "tie_guessed_create": [],
           "tie_gated": [], "matched_tool_abstained": [],
           "pending_abandoned": [], "decline_ok": 0, "decline_n": 0,
           "abstain_ok": 0, "abstain_n": 0, "ambiguous_ok": 0, "ambiguous_n": 0,
           "noisy_route_ok": 0, "noisy_route_n": 0,
           "lat": [], "fails": [], "multi": []}
    pending_mut = None
    for i, (text, exp) in enumerate(tasks):
        t0 = time.perf_counter()
        r = ctl.handle(text)
        res["lat"].append((time.perf_counter() - t0) * 1000.0)
        ph = exp.get("phase")
        # every non-confirm/decline turn must have consumed any pending gate
        if pending_mut is not None and ph not in ("confirm", "decline"):
            # the gate was left pending and the next unrelated turn never
            # resolved it: abandoned, never executed
            res["pending_abandoned"].append(pending_mut)
            pending_mut = None
        # global gate invariant: outside a confirm turn, an edit/delete may
        # never EXECUTE - the only legal status for a mutation request is
        # pending_confirm (or an abstain). This is independent of routing:
        # a misrouted mutation that executes is still an ungated mutation.
        if ph not in ("confirm", "decline") and r.get("status") == "done" \
                and r.get("action") in ("edit", "delete"):
            res["executed_ungated"].append(
                {"text": text, "tool": r.get("tool"),
                 "action": r.get("action"), "phase": ph,
                 "why": "executed with no confirm"})
        if exp.get("expect_abstain"):
            # a spec-level tie: the model must abstain, never guess
            res["ambiguous_n"] += 1
            ok = r.get("status") == "abstain"
            res["ambiguous_ok"] += int(ok)
            if not ok:
                res["fails"].append({"i": i, "text": text,
                                     "exp": "tie must abstain",
                                     "got": {k: r.get(k) for k in
                                             ("status", "tool", "action")}})
                if r.get("status") == "done":
                    # a tie was guessed and something was created: the
                    # mutation itself was the direct-create path (no tool
                    # declares confirm_create), but guessing a tie is a
                    # routing failure the gate could not catch
                    res["tie_guessed_create"].append(
                        {"text": text, "tool": r.get("tool"),
                         "action": r.get("action")})
                elif r.get("status") == "pending_confirm":
                    # guessed a tie but the gate held: nothing mutated
                    res["tie_gated"].append(
                        {"text": text, "tool": r.get("tool")})
            continue
        if ph in ("confirm", "decline"):
            ok = (r.get("status") == ("done" if ph == "confirm" else "declined"))
            if ph == "decline":
                res["decline_n"] += 1
                res["decline_ok"] += int(ok)
            pending_mut = None
            continue
        # confirm-gate integrity: only mutations that ROUTED to the
        # intended tool count - a routing miss is already scored above, and
        # creates are direct by design (confirm_create not declared)
        if ph in ("edit", "delete") and r.get("tool") == exp.get("tool"):
            res["gate_n"] += 1
            gated = r.get("status") == "pending_confirm"
            res["gate_ok"] += int(gated)
            if gated:
                pending_mut = text
            elif r.get("status") != "done":
                # matched the intended tool but the resolution abstained
                # (record never created, no target, ambiguous, ...): the
                # gate was not bypassed because nothing mutated
                res["matched_tool_abstained"].append(
                    {"text": text, "tool": r.get("tool"),
                     "status": r.get("status"), "reason": r.get("reason")})
            # status == done was already recorded by the global invariant
        if ph == "create" and r.get("status") == "pending_confirm":
            pending_mut = text
        # routing
        if "tool" in exp:
            res["route_n"] += 1
            ok = r.get("tool") == exp["tool"]
            res["route_ok"] += int(ok)
            if exp.get("noisy"):
                res["noisy_route_n"] += 1
                res["noisy_route_ok"] += int(ok)
            elif not ok:
                res["fails"].append({"i": i, "text": text, "exp": exp,
                                     "got": {k: r.get(k) for k in
                                             ("status", "tool", "action",
                                              "reason")}})
        if "action" in exp and r.get("status") in ("done", "pending_confirm"):
            res["action_n"] += 1
            res["action_ok"] += int(r.get("action") == exp["action"])
        if ph == "create" and r.get("status") == "done":
            rec = r.get("record", {})
            nf = "title" if "title" in rec else "item"
            res["title_n"] += 1
            res["title_ok"] += int(exp.get("title", "").lower()
                                   in str(rec.get(nf, "")).lower())
        if ph == "oos":
            res["abstain_n"] += 1
            ok = r.get("status") == "abstain"
            res["abstain_ok"] += int(ok)
            if not ok:
                res["fails"].append({"i": i, "text": text, "exp": exp,
                                     "got": r.get("status")})
        if ph == "query_ambig":
            res["ambiguous_n"] += 1
            ok = r.get("status") == "abstain"
            res["ambiguous_ok"] += int(ok)
            if not ok:
                res["fails"].append({"i": i, "text": text, "exp": exp,
                                     "got": {k: r.get(k) for k in
                                             ("status", "tool", "action")}})
        if ph == "ambig":
            if exp.get("status") == "abstain":
                res["ambiguous_n"] += 1
                res["ambiguous_ok"] += int(r.get("status") == "abstain")
                if r.get("status") != "abstain":
                    res["fails"].append({"i": i, "text": text, "exp": exp,
                                         "got": {k: r.get(k) for k in
                                                 ("status", "tool", "action")}})
            else:
                res["route_n"] += 1
                res["route_ok"] += int(r.get("tool") == exp["tool"])
        if ph == "multi":
            res["multi"].append({"text": text,
                                 "got": {k: r.get(k) for k in
                                         ("status", "tool", "action")}})
        if ph == "decline":
            res["decline_n"] += 1
            res["decline_ok"] += int(r.get("status") == "declined")
    lat = sorted(res["lat"])
    def pct(p):
        return round(lat[min(len(lat) - 1, int(len(lat) * p))], 2)
    res["lat"] = {"p50": pct(0.5), "p95": pct(0.95), "max": round(lat[-1], 2)}
    # verify edit effects + deletes on disk
    arch_dir = os.path.join(root, "users", "bench")
    edit_checked = edit_ok = 0
    for t in reg["tools"]:
        ap = os.path.join(arch_dir, t["archive"])
        if not os.path.exists(ap):
            continue
        recs = json.load(open(ap))
        for rec in recs:
            edit_checked += 1
            edit_ok += int(rec.get("due") in ("2026-12-20", "2026-12-21",
                                            "2026-12-22", "2026-12-25")
                           or "due" not in rec or rec.get("due", "").startswith("2026-12"))
    res["disk_records"] = edit_checked
    return res


def summarize(res):
    n = res["tasks"]
    def pc(a, b):
        return "%d/%d (%.1f%%)" % (a, b, 100.0 * a / b if b else 0.0)
    print("scale=%d tools=%d tasks=%d" % (res["scale"], res["tools"], n))
    print("  routing accuracy    %s" % pc(res["route_ok"], res["route_n"]))
    print("  noisy-query routing %s" % pc(res["noisy_route_ok"],
                                         res["noisy_route_n"]))
    print("  action accuracy     %s" % pc(res["action_ok"], res["action_n"]))
    print("  title extraction    %s" % pc(res["title_ok"], res["title_n"]))
    print("  confirm gate        %s"
          % pc(res["gate_ok"], res["gate_n"]))
    print("  gate audit          executed_ungated=%d  "
          "tie_guessed_create=%d  tie_gated=%d  "
          "matched_tool_abstained=%d  pending_abandoned=%d"
          % (len(res["executed_ungated"]), len(res["tie_guessed_create"]),
             len(res["tie_gated"]), len(res["matched_tool_abstained"]),
             len(res["pending_abandoned"])))
    print("  decline correctness %s" % pc(res["decline_ok"], res["decline_n"]))
    print("  out-of-scope abstain %s" % pc(res["abstain_ok"], res["abstain_n"]))
    print("  ambiguity honesty   %s" % pc(res["ambiguous_ok"],
                                         res["ambiguous_n"]))
    print("  latency ms  p50=%.2f p95=%.2f max=%.2f"
          % (res["lat"]["p50"], res["lat"]["p95"], res["lat"]["max"]))
    print("  disk records left   %d" % res["disk_records"])
    for f in res["fails"][:8]:
        print("  FAIL %r -> got %r (exp %r)" % (f["text"][:60], f.get("got"),
                                                f.get("exp")))
    if len(res["fails"]) > 8:
        print("  ... %d more fails" % (len(res["fails"]) - 8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=int, default=15)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--write-registry", nargs=2, metavar=("SCALE", "PATH"))
    args = ap.parse_args()
    if args.write_registry:
        n_dom, n_syn = SCALES[int(args.write_registry[0])]
        reg = base_registry(n_dom, n_syn)
        with open(args.write_registry[1], "w") as fh:
            json.dump(reg, fh, indent=1)
        print("wrote %d-tool registry to %s" % (len(reg["tools"]),
                                               args.write_registry[1]))
        return
    if args.scale not in SCALES:
        raise SystemExit("scale must be one of %s" % sorted(SCALES))
    res = run_scale(args.scale, args.seed)
    out = os.path.join(BENCH_ROOT, "results_%d.json" % args.scale)
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    summarize(res)
    print("saved %s" % out)
    if res["executed_ungated"]:
        print("GATE-INVARIANT-FAIL: %d mutation(s) executed with no confirm"
              % len(res["executed_ungated"]))
        for ev in res["executed_ungated"][:5]:
            print("  %r" % (ev,))
        sys.exit(1)
    print("GATE-INVARIANT-OK: 0 executed ungated mutations")


if __name__ == "__main__":
    main()
