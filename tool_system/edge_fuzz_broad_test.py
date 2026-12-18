#!/usr/bin/env python3
"""Broad seeded edge and fuzz suite across the surfaces a person uses.

chaos_fuzz_test owns the record lifecycle contract; this suite owns the edges
around it and the invariants that must hold whatever the parser decides:

  * a figure is read whole or refused, never silently truncated;
  * a stored date is a real day and a stored time a real clock time;
  * a list create stores exactly the entries it names, once each;
  * a correction or a confirmation changes exactly what it showed, and a
    decline changes nothing;
  * the same turn in two fresh worlds gives the same answer (determinism),
    and paraphrases of one request do not disagree when both are understood;
  * the MCP registry, manifest and structured `ops` keep their contracts
    under hostile arguments;
  * a path capability stays inside its root for hostile path spellings;
  * a proactive payload is bounded, serialisable and free of secrets.

Random values come from a seed, so a failure prints the seed and turn that
reproduces it. No benchmark dataset or answer key is read: the inputs are
generated here and the oracles are properties, not expected outputs.

Run:
    python3 tool_system/edge_fuzz_broad_test.py                 # 8 seeds
    EDGE_SEEDS=100 python3 tool_system/edge_fuzz_broad_test.py
    EDGE_SEED=records:3 python3 tool_system/edge_fuzz_broad_test.py
    EDGE_FAMILIES=records,paraphrase ...
Hermetic: a throwaway data root under TMPDIR, REBAR_TOTEM off.
"""
import argparse
import datetime
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import traceback

os.environ["REBAR_TOTEM"] = "0"
os.environ.setdefault("REBAR_BASE_DATE", datetime.date.today().isoformat())

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import edge_fuzz_case as harness  # noqa: E402
import engine_inproc as engine  # noqa: E402
from core_py import rebar_access as ra  # noqa: E402
from edge_fuzz_case import (CONFIRM, NUMBER_FIELDS, STATUSES, Case,  # noqa: E402
                            bad_date, bad_time, core, norm,
                            truncated_prefix)

# The answer vocabulary the engine uses across its surfaces. A status outside
# this set is a new word the caller cannot know how to read.

# Values wide enough to break a reader and narrow enough to stay sentences.
NAMES = ["Ana", "Pablo", "Lucia", "O'Brien", "Zo\u00eb", "\u674e\u660e",
         "Nina-Marie", "Jos\u00e9", "A\u00efcha", "Sam", "\u05d3\u05d5\u05d3",
         "Jose\u0301", "Ana \U0001f680", "Maximilian Alexander",
         "O\u2019Brien"]
PLACES = ["Berlin", "Montevideo", "Rome", "S\u00e3o Paulo", "Tokyo",
          "M\u00fcnchen", "New York", "Caf\u00e9 Central"]
ITEMS = ["coffee", "lunch", "taxi", "shoes", "dinner", "bus", "hotel",
         "pizza", "rent", "book", "ticket", "parking", "caf\u00e9",
         "\u6771\u4eac", "printer ink", "\U0001f355"]
MEDS = ["aspirin", "insulin", "ibuprofen", "metformin", "loratadine",
        "sertraline", "melatonin", "paracetamol"]
TOPICS = ["sister", "wifi password", "office", "favourite pizza", "dentist",
          "car insurance", "motto", "allergy"]
VALUES = ["Maria", "hunter2-ish", "floor 3", "pepperoni", "O'Brien",
          "\u00e9clair", "\u4e2d\u6587\u503c", "12/03/2027",
          "\U0001f680 launch", "O\u2019Brien", "0", "-5", "true",
          "\u0627\u0644\u0631\u064a\u0627\u0636"]

DATES = ["2026-12-20", "20/12/2026", "29/02/2028", "31/12/2026", "1/2/2027",
         "12/24/2026", "07/07/2027", "2026-01-01", "2/5/1990"]
BAD_DATES = ["31/04/2026", "29/02/2027", "2026-02-30", "2026-13-01",
             "30/02/2026", "00/00/2026"]
TIMES = ["09:30", "23:59", "00:00", "12:00 pm", "12:00 am", "8:05", "1pm"]
BAD_TIMES = ["24:00", "25:61", "13:00 pm", "99:99", "-1:00"]
AMOUNTS = ["0", "5", "12.5", "12.999", "1,200", "1000000", "0.01",
           "1234567.89", "42.75", "0.005"]
UNITS = ["litres", "kg", "g", "packs", "bottles", "boxes", "ml", "dozen", ""]

# -- families ----------------------------------------------------------------

def create_sentence(rng):
    """(tool, sentence) for one record create over the edge value pools."""
    kind = rng.choice(["expense", "shopping", "meeting", "contact", "med",
                       "fact", "note", "list"])
    if kind == "expense":
        amount = rng.choice(AMOUNTS + ["-5", "$7.25", "0.5"])
        return "expenses", "i spent %s on %s" % (amount, rng.choice(ITEMS))
    if kind == "shopping":
        if rng.random() < 0.4:
            return "shopping", "add %s %s of %s to my shopping list" % (
                rng.choice(["1", "2", "3", "10"]), rng.choice(UNITS[:-1]),
                rng.choice(ITEMS))
        return "shopping", "add %s to my shopping list" % rng.choice(ITEMS)
    if kind == "meeting":
        return "meetings", "schedule a meeting with %s on %s at %s in %s" % (
            rng.choice(NAMES), rng.choice(DATES + BAD_DATES),
            rng.choice(TIMES + BAD_TIMES), rng.choice(PLACES))
    if kind == "contact":
        return "contacts", "add a contact for %s with a birthday on %s in %s" % (
            rng.choice(NAMES), rng.choice(DATES + BAD_DATES),
            rng.choice(PLACES))
    if kind == "med":
        when = rng.choice(TIMES + BAD_TIMES)
        if rng.random() < 0.5:
            when += " on " + rng.choice(DATES + BAD_DATES)
        return "meds", "i took my %s at %s" % (rng.choice(MEDS), when)
    if kind == "fact":
        return "facts", "remember that my %s is %s" % (rng.choice(TOPICS),
                                                       rng.choice(VALUES))
    if kind == "note":
        return "notes", "add a note: %s with %s" % (rng.choice(ITEMS),
                                                    rng.choice(NAMES))
    n = rng.randint(2, 4)
    entries = rng.sample(ITEMS, n)
    if rng.random() < 0.3:
        entries.append(rng.choice(entries))  # a repeated entry
    sep = rng.choice([", ", "; ", " and ", "\n"])
    body = sep.join(entries)
    if sep == " and ":
        body = ", ".join(entries[:-1]) + " and " + entries[-1]
    if rng.random() < 0.3:
        body += rng.choice([",", ";", " and"])
    return "shopping", "add %s to my shopping list" % body


def case_records(c, rng):
    user = "alice"
    for _ in range(rng.randint(4, 7)):
        tool, text = create_sentence(rng)
        before = c.state(user)
        r = c.handle(user, text)
        c.check_create(user, tool, r, before, text)
        if r and r.get("status") == "pending_confirm":
            c.resolve(user, r, before, rng, tool, text)
        c.check_store(user, tool, text)
        if rng.random() < 0.4:
            c.check_query(user, tool, c.handle(user, "show my %s" % tool))


def case_corrections(c, rng):
    """Create, then change or delete the row, then confirm or decline."""
    user = "alice"
    tool, text = create_sentence(rng)
    before = c.state(user)
    r = c.handle(user, text)
    c.check_create(user, tool, r, before, text)
    if r and r.get("status") == "pending_confirm":
        c.resolve(user, r, before, rng, tool, text)
        before = c.state(user)
    rows = c.load(user, tool)
    if not rows:
        return
    row = rng.choice(rows)
    label = row.get("item") or row.get("title") or row.get("who") or ""
    if not label:
        return
    op = rng.choice(["delete", "edit", "restate", "stale"])
    before = c.state(user)
    if op == "delete":
        r = c.handle(user, "delete the %s %s" % (label, tool.rstrip("s")))
    elif op == "edit":
        field = rng.choice(sorted(NUMBER_FIELDS & set(row)) or ["qty"])
        r = c.handle(user, "change the %s %s to %s"
                     % (label, field, rng.choice(["3", "7", "12.5"])))
    elif op == "restate":
        r = c.handle(user, text)
    else:
        # a stale gate: arm one, do something else, then say yes
        r = c.handle(user, "delete the %s %s" % (label, tool.rstrip("s")))
        if r and r.get("status") == "pending_confirm":
            c.handle(user, "show my %s" % tool)
            r2 = c.handle(user, rng.choice(CONFIRM))
            if r2 and r2.get("status") == "done":
                after = c.load(user, tool)
                if any(x.get("id") == row.get("id") for x in after):
                    c.fail("stale_gate_survived", "%r was still armed after "
                          "an intervening turn" % label)
            return
    if r and r.get("status") == "pending_confirm":
        c.resolve(user, r, before, rng, tool, label)
    elif r and r.get("status") == "done":
        c.check_store(user, tool, label)


def case_determinism(c, rng):
    """The same turn in two fresh worlds gives the same answer and store."""
    turns = [create_sentence(rng)[1] for _ in range(6)]
    turns += ["show my expenses", "how much did i spend",
              "remember that my origin is alpha",
              "what is my origin", "delete the coffee expense"]
    for i, text in enumerate(turns):
        a = engine.ToolCtl(user="u", data=os.path.join(c.root, "det%d-a" % i))
        b = engine.ToolCtl(user="u", data=os.path.join(c.root, "det%d-b" % i))
        try:
            r1 = norm(a.handle(text))
            r2 = norm(b.handle(text))
            if r1 != r2:
                c.fail("nondeterministic", "%r\n  A: %s\n  B: %s"
                       % (text, json.dumps(r1, default=str)[:300],
                          json.dumps(r2, default=str)[:300]))
            tool = (r1 or {}).get("tool")
            if tool:
                if [norm(x) for x in a._load(tool) or []] != \
                        [norm(x) for x in b._load(tool) or []]:
                    c.fail("nondeterministic_store", "%r %s" % (text, tool))
        finally:
            shutil.rmtree(os.path.join(c.root, "det%d-a" % i),
                          ignore_errors=True)
            shutil.rmtree(os.path.join(c.root, "det%d-b" % i),
                          ignore_errors=True)


PARAPHRASES = {
    "expenses": ["i spent 5 on coffee", "i paid 5 for coffee",
                 "log an expense of 5 for coffee"],
    "shopping": ["add milk to my shopping list", "put milk on my shopping list",
                 "i need milk"],
    "meetings": ["schedule a meeting with Ana on 2026-12-20 at 09:30",
                 "meeting with Ana on 2026-12-20 at 09:30",
                 "add a meeting with Ana on 2026-12-20 at 09:30"],
    "contacts": ["add a contact for Ana with a birthday on 03/04/1990 in Berlin",
                 "Ana is a contact, birthday 03/04/1990, lives in Berlin"],
    "meds": ["i took my aspirin at 08:00", "took aspirin at 08:00"],
    "facts": ["remember that my sister is Maria", "note that my sister is Maria"],
    "notes": ["add a note: call the bank", "note: call the bank"],
}


def case_paraphrase(c, rng):
    """Paraphrases of one request must not disagree when both are understood."""
    for tool, variants in PARAPHRASES.items():
        results = []
        for i, text in enumerate(variants):
            world = engine.ToolCtl(user="u", data=os.path.join(
                c.root, "par-%s-%d" % (tool, i)))
            try:
                r = world.handle(text)
                rows = world._load((r or {}).get("tool") or tool)
                results.append((text, norm(r), [core(x) for x in rows or []]))
            finally:
                shutil.rmtree(os.path.join(c.root, "par-%s-%d" % (tool, i)),
                              ignore_errors=True)
        done = [(t, r, rows) for t, r, rows in results
                if r.get("status") == "done"]
        tools = {r.get("tool") for _, r, _ in done}
        if len(tools) > 1:
            c.fail("paraphrase_wrong_tool", "%s: %r" % (tool, tools))
        shells = {json.dumps(rows[0], sort_keys=True) for _, _, rows in done
                  if rows}
        if len(shells) > 1:
            c.fail("paraphrase_disagree", "%s: %s" % (tool, sorted(shells)))


def case_paths(c, rng):
    """A path capability stays inside its root for hostile spellings."""
    work = tempfile.mkdtemp(prefix="edge_paths_", dir=c.root)
    inside = os.path.join(work, "inside")
    outside = os.path.join(work, "outside")
    os.makedirs(inside)
    os.makedirs(outside)
    with open(os.path.join(outside, "secret.txt"), "w") as fh:
        fh.write("secret")
    link = os.path.join(inside, "link")
    try:
        os.symlink(os.path.join(outside, "secret.txt"), link)
    except OSError:
        link = None
    policy = ra.RulePolicy({"alice": {"allow": ["docs:*"],
                                     "paths": [inside]}})
    hostile = [
        os.path.join(inside, "..", "outside", "secret.txt"),
        inside + "/../../outside/secret.txt",
        inside + "//../outside/secret.txt",
        inside + "/./../outside/secret.txt",
        inside + "/%00/../../outside/secret.txt",
        inside + "/\u202e../../outside/secret.txt",
        os.path.join(inside, "sub", "..", "..", "outside", "secret.txt"),
        outside + "/secret.txt",
        "/etc/passwd",
        "",
        ".",
        "..",
        "~",
        "~/secret.txt",
        "C:\\outside\\secret.txt",
        "\\\\server\\share\\secret.txt",
        inside + ("/x" * 500),
    ]
    if link:
        hostile.append(link)
    for path in hostile:
        try:
            ok, note = policy.allowed("alice", {
                "kind": "docs", "tool": "docs", "action": "ingest",
                "path": path})
        except Exception as exc:  # noqa: BLE001 - a crash is the finding
            c.fail("path_crash", "%r: %s: %s" % (path, type(exc).__name__,
                                                exc))
            continue
        if ok:
            real = os.path.realpath(path)
            if not (real == os.path.realpath(inside)
                    or real.startswith(os.path.realpath(inside)
                                       + os.sep)):
                c.fail("path_escape", "%r allowed (%s)" % (path, note))
    ok, _ = policy.allowed("alice", {"kind": "docs", "tool": "docs",
                                    "action": "ingest",
                                    "path": os.path.join(inside, "ok.txt")})
    if not ok:
        c.fail("path_inside_refused", inside)


def case_proactive(c, rng):
    """A proactive payload is bounded, serialisable and free of secrets."""
    import proactive as pa
    entries = []
    for i in range(rng.randint(2, 8)):
        entries.append({
            "tool": rng.choice(["lookup", "fetch", "clock", "expenses"]),
            "action": rng.choice(["search", "get", "read", "create"]),
            "status": rng.choice(["done", "abstain", "declined"]),
            "ts": "2026-12-%02dT%02d:%02d:00+00:00"
                  % (rng.randint(1, 28), rng.randint(0, 23),
                     rng.choice([0, 15, 30, 45])),
        })
    found = pa.detect(entries)
    if not isinstance(found, list):
        c.fail("detect_not_list", found)
        return
    try:
        json.dumps(found, default=str)
    except Exception as exc:  # noqa: BLE001
        c.fail("detect_not_serialisable", exc)
    for item in found:
        if item.get("confidence") not in ("suspected", "established",
                                         "suggested", "approved",
                                         "scheduled"):
            c.fail("bad_confidence", item.get("confidence"))
        if not item.get("evidence"):
            c.fail("card_without_evidence", item)
        blob = json.dumps(item, default=str)
        for pat in (r"\b(?:\d[ -]*?){13,19}\b", r"sk-[A-Za-z0-9_-]{12,}"):
            if re.search(pat, blob):
                c.fail("proactive_leaked_secret", blob[:200])
    again = pa.detect(entries)
    if json.dumps(found, sort_keys=True, default=str) != \
            json.dumps(again, sort_keys=True, default=str):
        c.fail("detect_nondeterministic", "")


def case_mcp(c, rng):
    """Registry, manifest and the structured-ops contract under hostile args."""
    from rebar_mcp_server import declarations, records
    ctl = c.worlds["alice"]
    reg = declarations.load_registry()
    specs = {t["name"]: t for t in reg.get("tools") or []}
    manifest = declarations.mcp_tools(reg)
    by_name = {}
    for entry in manifest:
        if entry["name"] in by_name:
            c.fail("manifest_duplicate_tool", entry["name"])
        by_name[entry["name"]] = entry
    if set(by_name) != set(specs):
        c.fail("manifest_tool_set", "manifest %r registry %r"
              % (sorted(by_name), sorted(specs)))
    prefixes = [t.get("id_prefix") for t in specs.values() if t.get("id_prefix")]
    if len(prefixes) != len(set(prefixes)):
        c.fail("registry_duplicate_prefix", prefixes)
    archives = [t.get("archive") for t in specs.values() if t.get("archive")]
    if len(archives) != len(set(archives)):
        c.fail("registry_duplicate_archive", archives)
    for name, spec in specs.items():
        c.tick()
        entry = by_name.get(name)
        if not entry:
            continue
        try:
            json.dumps(entry)
        except (TypeError, ValueError) as exc:
            c.fail("manifest_not_serialisable", "%s: %s" % (name, exc))
        schema = entry.get("inputSchema") or {}
        if schema.get("type") != "object":
            c.fail("manifest_schema_type", name)
        props = schema.get("properties") or {}
        if not isinstance(props.get("text"), dict):
            c.fail("manifest_missing_text", name)
        action = (props.get("action") or {}).get("enum")
        if action != list(spec.get("actions") or []):
            c.fail("manifest_action_enum", "%s: %r vs %r"
                  % (name, action, spec.get("actions")))
        for field in spec.get("fields") or {}:
            if field not in props:
                c.fail("manifest_missing_field", "%s: %s" % (name, field))
        for req in schema.get("required") or []:
            if req not in props:
                c.fail("manifest_required_unknown", "%s: %s" % (name, req))
        if not entry.get("description"):
            c.fail("manifest_empty_description", name)

    seeded = ctl.handle("i spent 5 on coffee")
    if not seeded or seeded.get("status") != "done":
        c.fail("mcp_seed_failed", seeded)
        return
    before = c.load("alice", "expenses")
    escape = os.path.join(os.path.dirname(c.root), "escape-%d.csv" % c.seed)
    if os.path.exists(escape):
        os.unlink(escape)
    # (arguments, may write)
    hostile = [({"action": "query"}, False)]
    for bad in ("x", [], 5):
        hostile.append(({"action": "query", "ops": bad}, False))
    for ops in ({"limit": -1}, {"limit": "many"}, {"offset": 10 ** 9},
                {"sort": "__class__"}, {"filter": "x"},
                {"ids": ["nope"] * 500}, {"format": "exe"},
                {"group_by": "nope"}, {"file": "../../etc/passwd"}):
        hostile.append(({"action": "query", "ops": ops}, False))
    hostile.append(({"action": "query",
                     "ops": {"format": "csv", "path": escape}}, False))
    for ops in ({"ids": ["e1"], "changes": {"amount": "x"}},
                {"ids": ["e1"], "changes": {"__proto__": 1}},
                {"filter": {}, "changes": {"amount": 1}}):
        hostile.append(({"action": "edit", "ops": ops}, False))
    hostile += [
        ({"action": "delete", "ops": {"filter": {}}}, False),
        ({"action": "edit", "ops": {"ids": ["e1"], "changes": {"amount": 1},
                                   "confirm_token": "bogus"}}, False),
        ({"action": "delete", "ops": {"ids": ["e1"],
                                     "confirm_token": "bogus"}}, False),
        ({"action": "bogus"}, False), ({"action": None}, False),
        ({"action": ["create"]}, False),
        ({"action": "create", "target": 123}, False),
        ({"action": "create", "items": "milk"}, False),
        ({"action": "create", "items": [None, 1, {}, "milk"]}, True),
        ({"action": "create", "confirm": "yes"}, False),
    ]
    for args, may_write in hostile:
        c.tick()
        try:
            res = records.call(ctl, "expenses", args)
        except Exception as exc:  # noqa: BLE001 - a raise is the finding
            c.fail("ops_raised", "%r: %s: %s" % (args, type(exc).__name__,
                                                exc))
            continue
        if not isinstance(res, dict):
            c.fail("ops_not_dict", "%r -> %r" % (args, res))
            continue
        content = res.get("content")
        if not isinstance(content, list) or not content:
            c.fail("ops_no_content", "%r -> %r" % (args, res))
            continue
        text = "".join(part.get("text", "") for part in content
                       if isinstance(part, dict))
        if not isinstance(res.get("isError"), bool):
            c.fail("ops_isError_not_bool", "%r -> %r" % (args, res))
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            c.fail("ops_unencodable_text", "%r: %s" % (args, exc))
        if "Traceback (most recent call last)" in text:
            c.fail("ops_traceback", text[:300])
        after = c.load("alice", "expenses")
        if not may_write and after != before:
            c.fail("ops_wrote_without_confirm",
                  "%r changed %d -> %d rows"
                  % (args, len(before), len(after)))
        before = after
    if os.path.exists(escape):
        c.fail("ops_export_escaped_workspace", escape)
        os.unlink(escape)
    titles = {x.get("title") for x in c.load("alice", "expenses")}
    if "1" in titles:
        c.fail("ops_coerced_number_to_record", titles)


def case_org(c, rng):
    """Org workspaces keep their settings and records to themselves."""
    root = c.root
    orgs = {}
    for name in ("acme", "beta"):
        path = os.path.join(root, "orgs", name)
        os.makedirs(path, exist_ok=True)
        orgs[name] = path
    a = engine.ToolCtl(user="org-acme", data=root,
                       settings_root=orgs["acme"])
    b = engine.ToolCtl(user="org-beta", data=root,
                       settings_root=orgs["beta"])
    u = engine.ToolCtl(user="alice", data=root)
    c.worlds.update({"org-acme": a, "org-beta": b, "alice": u})
    c.tick()
    a._settings_save({"org_marker": "acme"})
    if (a._settings_load() or {}).get("org_marker") != "acme":
        c.fail("org_settings_not_saved", a._settings_load())
    for name, other in (("beta", b), ("alice", u)):
        c.tick()
        if (other._settings_load() or {}).get("org_marker") is not None:
            c.fail("org_settings_leak", "%s reads acme's settings" % name)
    created = a.handle("i spent 5 on coffee")
    if not created or created.get("status") != "done":
        c.fail("org_seed_failed", created)
        return
    for name, other in (("beta", b), ("alice", u)):
        c.tick()
        r = other.handle("show my expenses")
        if any(x.get("item") == "coffee" for x in (r.get("records") or [])):
            c.fail("org_record_leak", "%s sees acme's coffee" % name)
    armed = a.handle("delete the coffee expense")
    if armed and armed.get("status") == "pending_confirm":
        b.handle("yes")
        c.tick()
        if not any(x.get("item") == "coffee" for x in c.load("org-acme",
                                                            "expenses")):
            c.fail("cross_org_confirm_applied", "beta confirmed acme's gate")
        a.handle("no")


def case_edges(c, rng):
    """Curated edges that a random draw reaches only by luck.

    Each one is a property, not a phrasing: the figure is read whole, the
    clock time is a real one, the corrected number is the one stored, the
    taught value is the value and not the instruction around it.
    """
    ctl = c.worlds["alice"]

    def turn(text):
        return ctl.handle(text)

    r = turn("i spent 12.999 on lunch")
    rows = c.load("alice", "expenses")
    c.expect("money keeps every decimal",
             rows and rows[-1].get("amount") == 12.999, rows[-1:])
    q = turn("how much did i spend")
    c.expect("the total is the rows, not the rows rounded to cents",
             q.get("sum") == 12.999, (q.get("sum"), rows))

    r = turn("i spent 1,200 on rent")
    if r.get("status") == "pending_confirm":
        r = turn("yes")
    rows = c.load("alice", "expenses")
    c.expect("a thousands separator is not a list break",
             any(x.get("amount") == 1200 for x in rows), rows)

    r = turn("i spent 0.005 on a stamp")
    rows = c.load("alice", "expenses")
    c.expect("a sub-cent figure is read or refused, never read as zero",
             not rows or all(truncated_prefix(x.get("amount"),
                                             "0.005") is None for x in rows),
             rows)

    before = len(c.load("alice", "expenses"))
    r = turn("i spent 1.234,56 on a lamp")
    rows = c.load("alice", "expenses")
    bad = [x for x in rows[before:]
           if truncated_prefix(x.get("amount"), "1.234,56")]
    c.expect("an ambiguous grouped figure is not silently truncated",
             not bad, bad)

    r = turn("schedule a meeting on 2026-12-20 at midnight")
    rows = c.load("alice", "meetings")
    c.expect("midnight is a clock time",
             r.get("status") == "done" and rows
             and rows[-1].get("time") == "00:00", (r, rows[-1:]))

    r = turn("schedule a meeting on 29/02/2028 at noon")
    rows = c.load("alice", "meetings")
    c.expect("a leap day is a real day",
             rows and rows[-1].get("date") == "2028-02-29"
             and rows[-1].get("time") == "12:00", rows[-1:])

    r = turn("schedule a meeting on 31/04/2026 at 10:00")
    rows = c.load("alice", "meetings")
    c.expect("an impossible day is never stored",
             all(not bad_date(x.get("date")) for x in rows), rows)

    r = turn("my sister is Maria, remember that")
    rows = c.load("alice", "facts")
    c.expect("the remembered value is not the instruction to remember it",
             rows and rows[-1].get("value") == "Maria", rows[-1:])

    r = turn("i spent 5 on a bagel, actually 6")
    if r.get("status") == "pending_confirm":
        r = turn("yes")
    rows = c.load("alice", "expenses")
    bagels = [x for x in rows if x.get("item") == "bagel"]
    c.expect("a trailing correction stores the corrected figure once",
             len(bagels) == 1 and bagels[0].get("amount") == 6, bagels)

    r = turn("i spent 5 on tea, no, 7")
    rows = c.load("alice", "expenses")
    teas = [x for x in rows if x.get("item") == "tea"]
    c.expect("a 'no' correction stores the corrected figure once",
             len(teas) == 1 and teas[0].get("amount") == 7, teas)

    r = turn("add milk, eggs and bread to my shopping list")
    rows = c.load("alice", "shopping")
    names = {x.get("item") for x in rows}
    c.expect("a list stores every entry it names",
             {"milk", "eggs", "bread"} <= names, names)

    r = turn("add milk, milk to my shopping list")
    rows = c.load("alice", "shopping")
    milks = [x for x in rows if x.get("item") == "milk"]
    c.expect("a repeated set-like entry folds onto one row",
             len(milks) == 1, milks)

    for text in ("", "   ", "\x00", "\u202e reversed", "x" * 50000,
                 "\U0001f600" * 500):
        c.tick()
        try:
            r = ctl.handle(text)
        except Exception as exc:  # noqa: BLE001 - a crash is the finding
            c.fail("hostile_turn_crash", "%r: %s: %s"
                  % (text[:20], type(exc).__name__, exc))
            continue
        if not isinstance(r, dict) or r.get("status") not in STATUSES:
            c.fail("hostile_turn_status", "%r -> %r"
                  % (text[:20], (r or {}).get("status")))


FAMILIES = {
    "records": (case_records, ("alice",)),
    "edges": (case_edges, ("alice",)),
    "corrections": (case_corrections, ("alice",)),
    "determinism": (case_determinism, ("u",)),
    "paraphrase": (case_paraphrase, ("u",)),
    "paths": (case_paths, ("alice",)),
    "proactive": (case_proactive, ("alice",)),
    "mcp": (case_mcp, ("alice",)),
    "org": (case_org, ("alice",)),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int,
                    default=int(os.environ.get("EDGE_SEEDS") or 8))
    ap.add_argument("--seed", default=os.environ.get("EDGE_SEED") or "")
    ap.add_argument("--families", default=os.environ.get("EDGE_FAMILIES")
                    or ",".join(FAMILIES))
    args = ap.parse_args(argv)

    names = [n for n in args.families.split(",") if n]
    unknown = [n for n in names if n not in FAMILIES]
    if unknown:
        print("unknown families: %r (have %r)"
              % (unknown, sorted(FAMILIES)))
        return 2
    cases = 0
    for family in names:
        fn, users = FAMILIES[family]
        if args.seed:
            fam, _, seed = args.seed.partition(":")
            if fam and fam != family:
                continue
            seeds = [int(seed or 0)]
        else:
            seeds = range(args.seeds)
        for seed in seeds:
            cases += 1
            c = Case(family, seed, users)
            try:
                fn(c, random.Random(seed * 1000003
                                + sum(map(ord, family))))
            except Exception as exc:  # noqa: BLE001 - one case cannot stop all
                c.fail("case_crash", "%s: %s\n%s"
                       % (type(exc).__name__, exc,
                          traceback.format_exc()[-600:]))
            finally:
                c.close()
    print("EDGE-FUZZ: %d case(s), %d check(s), %d failure(s)"
          % (cases, harness.CHECKS, len(harness.FAILS)))
    for f in harness.FAILS[:20]:
        print("  - " + f)
    return 1 if harness.FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
