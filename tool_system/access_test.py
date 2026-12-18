"""Access-control abstraction gates.

The model enforces at the choke points; the policy decides. These gates
prove: default-open back-compat, declarative rules (tool deny, action
deny, default-deny-with-allows), the admin gate on the shared registry,
the docs gate, the data-level read filter (hidden records are invisible
but never lost), fail-closed behavior on a broken policy, re-authorization
at the confirm gate, and that the intent-decoder replay cannot bypass a
denial.
"""

import json
import os
import rebartools.paths as rb_paths
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

ROOT = tempfile.mkdtemp(prefix="rebar_access_")
os.environ["REBAR_TOTEM"] = "0"
# isolated shared registry: admin-gate tests really register/unregister
REG_TMP = os.path.join(ROOT, "registry.json")
shutil.copy(rb_paths.BUNDLED, REG_TMP)
os.environ["REBAR_REGISTRY_FILE"] = REG_TMP
# The direct register_tool gates below use the shared registry; strict MCP
# sessions keep that process-wide surface off unless the deployment opts in.
os.environ.setdefault("REBAR_MCP_ALLOW_BROAD", "1")

import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebartools.rebar_access as rebar_access  # noqa: E402
from rebartools import mcp_client as _mcp_client  # noqa: E402
# The in-process seam: a policy object that cannot cross the MCP wire is
# still a legitimate local test (and the production path refuses it loudly).
sys.path.insert(0, _mcp_client.mcp_home())
from rebar_mcp_server import testing as _testing  # noqa: E402
from core_py import sqlite_store  # noqa: E402

SEED = {
    "shopping.json": [{"id": "s1", "item": "milk", "qty": 1,
                       "bought": False},
                      {"id": "s2", "item": "bread", "qty": 1,
                       "bought": False}],
    "facts.json": [{"id": "f1", "title": "wifi", "value": "net5"},
                   {"id": "f2", "title": "office", "value": "acme"}],
}


def _seed(user):
    # data= is the USERS root: the model appends users/<uid> itself
    d = os.path.join(ROOT, "users", user)
    os.makedirs(d, exist_ok=True)
    for fn, recs in SEED.items():
        sqlite_store.save_records(d, fn[:-len(".json")], recs)
    return d


def ctl(user, policy):
    _seed(user)
    return tool_ctl.ToolCtl(user=user, data=ROOT, policy=policy)


def local_ctl(user, policy):
    """The engine in-process, for policies that deliberately cannot cross."""
    _seed(user)
    return _testing.engine_ctl(user=user, data=ROOT, policy=policy)


GATES, FAILS = [], []


def gate(name, ok, detail=""):
    GATES.append(name)
    if not ok:
        FAILS.append("%s :: %s" % (name, detail))
        print("FAIL %s :: %s" % (name, detail))


# 1. default open: no policy = today's single-user behavior
c = ctl("alice", None)
r = c.handle("add apples to my shopping list")
gate("open create works", r.get("status") == "done"
     and r.get("tool") == "shopping", json.dumps(r)[:200])
r = c.handle("what is on my shopping list")
gate("open query sees seeded", r.get("status") == "done"
     and any(x.get("item") == "bread" for x in r.get("records", [])),
     json.dumps(r)[:200])

# 2. tool deny: alice loses meetings, keeps shopping
pol = rebar_access.RulePolicy({"alice": {"deny": ["meetings:*"]}})
c = ctl("alice", pol)
r = c.handle("schedule a meeting with Nina on 2026-12-15 at 3pm")
gate("tool deny", r.get("status") == "abstain"
     and r.get("reason") == "access_denied"
     and r.get("tool") == "meetings", json.dumps(r)[:200])
r = c.handle("add juice to my shopping list")
gate("tool deny leaves others open", r.get("status") == "done",
     json.dumps(r)[:200])

# 3. action deny: expenses create refused, query allowed
pol = rebar_access.RulePolicy({"alice": {"deny": ["expenses:create"]}})
c = ctl("alice", pol)
r = c.handle("i spent 25 dollars on lunch")
gate("action deny create", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])
r = c.handle("how much did i spend")
gate("action deny keeps query", r.get("status") == "done"
     and r.get("tool") == "expenses", json.dumps(r)[:200])

# 4. default-deny with an allow list: only granted capabilities work
pol = rebar_access.RulePolicy({"alice": {"allow": ["shopping:*",
                                                  "expenses:query"]}})
c = ctl("alice", pol)
r = c.handle("add eggs to my shopping list")
gate("allow shopping", r.get("status") == "done", json.dumps(r)[:200])
r = c.handle("remember that my gym is Fitness One")
gate("unlisted tool denied", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])

# 5. admin gate: the shared registry needs an explicit grant
pol = rebar_access.RulePolicy({"*": {"deny": ["admin:*"]}})
c = ctl("alice", pol)
spec = {"name": "workouts", "keywords": ["workout", "exercise"],
        "archive": "z_workouts.json", "actions": ["create", "query"],
        "fields": {"title": "keyword"}, "id_prefix": "z",
        "nouns": {"specific": [], "generic": []}}
r = c.register_tool(spec)
gate("admin deny direct", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])
r = c.handle("create a tool called workouts with keywords workout and "
             "exercise for tracking my training")
gate("admin chat pends first", r.get("status") == "pending_confirm",
     json.dumps(r)[:200])
r = c.handle("confirm")
gate("admin deny at confirm", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])
gate("admin pending consumed", c.pending is None, repr(c.pending))
pol2 = rebar_access.RulePolicy({"*": {"deny": ["admin:*"]},
                               "boss": {"allow": ["admin:*"]}})
c = ctl("boss", pol2)
# validate_tool requires the archive file to exist in the user's data
sqlite_store.save_records(os.path.join(ROOT, "users", "boss"), "workouts", [])
r = c.register_tool(spec)
gate("admin allow boss", r.get("status") == "done"
     and "workouts" in c.tools, json.dumps(r)[:200])
r = c.unregister_tool("workouts")
gate("admin unregister boss", r.get("status") == "done"
     and "workouts" not in c.tools, json.dumps(r)[:200])

# 6. read filter: hidden records are invisible everywhere, never lost
pol = rebar_access.RulePolicy({"alice": {"hide": {"shopping": ["bread"],
                                                 "facts": ["wifi"]}}})
c = ctl("alice", pol)
r = c.handle("what is on my shopping list")
items = [x.get("item") for x in r.get("records", [])]
gate("hide query", r.get("status") == "done" and "bread" not in items
     and "milk" in items, json.dumps(items))
r = c.handle("mark bread as bought")
gate("hide edit -> nonexistent", r.get("status") == "abstain"
     and r.get("reason") in ("no_subject", "nonexistent", "ambiguous"),
     json.dumps(r)[:200])
r = c.handle("remove bread from my shopping list")
gate("hide delete -> nonexistent", r.get("status") == "abstain",
     json.dumps(r)[:200])
on_disk = c._load("shopping")
gate("hidden record never lost", any(x.get("item") == "bread"
                                     for x in on_disk), json.dumps(on_disk))
r = c.handle("add milk to my shopping list")
gate("create beside hidden ok", r.get("status") == "done",
     json.dumps(r)[:200])
on_disk = c._load("shopping")
gate("hidden survives create", sum(1 for x in on_disk
                                    if x.get("item") == "bread") == 1,
     json.dumps(on_disk))
c2 = ctl("bob", None)
r = c2.handle("what is on my shopping list")
gate("other user unfiltered", any(x.get("item") == "bread"
                                  for x in r.get("records", [])),
     json.dumps(r)[:200])

# 7. fail-closed: a broken policy denies, never opens


class Boom:
    def allowed(self, user, req):
        raise RuntimeError("policy bug")

    def visible(self, user, tool, records):
        return records


c = local_ctl("alice", Boom())
r = c.handle("add eggs to my shopping list")
gate("broken policy denies", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])


class Garbage:
    def allowed(self, user, req):
        return "yes"  # not a bool/tuple

    def visible(self, user, tool, records):
        return records


c = local_ctl("alice", Garbage())
r = c.handle("add eggs to my shopping list")
gate("malformed result denies", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])


class BadFilter:
    def allowed(self, user, req):
        return True, None

    def visible(self, user, tool, records):
        raise RuntimeError("filter bug")


c = local_ctl("alice", BadFilter())
r = c.handle("what is on my shopping list")
gate("broken filter hides all", r.get("status") == "done"
     and r.get("records", []) == [], json.dumps(r)[:200])
gate("broken filter keeps disk", len(c._load("shopping")) >= 2, "")

# 8. confirm-gate re-authorization: a flip to deny consumes the pending


class Flip:
    def __init__(self):
        self.deny = False

    def allowed(self, user, req):
        return (not self.deny), "flipped off"

    def visible(self, user, tool, records):
        return records


fl = Flip()
c = local_ctl("alice", fl)
r = c.handle("mark milk as bought")
gate("flip: pending forms", r.get("status") == "pending_confirm",
     json.dumps(r)[:200])
fl.deny = True
r = c.handle("confirm")
gate("flip: confirm denied", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])
gate("flip: pending consumed", c.pending is None, repr(c.pending))
recs = c._load("shopping")
gate("flip: record untouched",
     all(not x.get("bought") for x in recs if x.get("item") == "milk"),
     json.dumps(recs))

# 9. docs gate
pol = rebar_access.RulePolicy({"alice": {"deny": ["docs:*"]}})
c = ctl("alice", pol)
r = c.handle("read the documents in %s" % ROOT)
gate("docs ingest denied", r.get("status") == "abstain"
     and r.get("reason") == "access_denied", json.dumps(r)[:200])

# 10. decoder replay cannot bypass a denial (venv + checkpoint only)
if os.environ.get("REBAR_DECODER") == "1" and \
        os.path.exists(os.environ.get("REBAR_INTENT_CKPT", "")):
    pol = rebar_access.RulePolicy({"alice": {"deny": ["expenses:create"]}})
    c = ctl("alice", pol)
    r = c.handle("lunch cost me 25 dollars")
    gate("decoder replay gated", r.get("status") == "abstain"
         and r.get("reason") == "access_denied", json.dumps(r)[:200])
else:
    print("decoder replay gate: skipped (no REBAR_DECODER/ckpt)")

# 11. RulePolicy construction: a malformed config raises at boot
try:
    rebar_access.RulePolicy({"alice": {"alow": ["x"]}})
    gate("bad config raises", False, "no ValueError")
except ValueError:
    gate("bad config raises", True)

# 12. REBAR_POLICY_FILE loads SafePolicy(CapabilityPolicy(RulePolicy(...)))
policy_file = os.path.join(ROOT, "rbac_policy.json")
with open(policy_file, "w") as fh:
    json.dump({"alice": {"deny": ["meetings:*"]}}, fh)

_old_pol = os.environ.pop("REBAR_POLICY", None)
_old_pol_file = os.environ.get("REBAR_POLICY_FILE")
os.environ["REBAR_POLICY_FILE"] = policy_file
try:
    loaded = rebar_access.load_policy()
    gate("policy_file: loaded via load_policy()",
         isinstance(loaded, rebar_access.SafePolicy)
         and isinstance(loaded.inner, rebar_access.CapabilityPolicy)
         and isinstance(loaded.inner.inner, rebar_access.RulePolicy),
         repr(loaded))
    ok_meet, _ = loaded.allowed("alice", {"kind": "tool", "tool": "meetings",
                                          "action": "create"})
    gate("policy_file: RulePolicy denies meetings:create for alice",
         ok_meet is False)
    ok_shop, _ = loaded.allowed("alice", {"kind": "tool", "tool": "shopping",
                                          "action": "create"})
    gate("policy_file: allows shopping:create for alice", ok_shop is True)
    ok_del, _ = loaded.allowed("alice", {
        "kind": "tool", "tool": "shopping", "action": "delete",
        "spec": {"capability": {"privileges": ["read", "local_write"]}}})
    gate("policy_file: CapabilityPolicy denies undeclared destructive delete",
         ok_del is False)

    # fail-closed on missing file
    os.environ["REBAR_POLICY_FILE"] = os.path.join(ROOT, "nonexistent.json")
    try:
        rebar_access.load_policy()
        gate("policy_file: missing file fails closed", False, "no error")
    except OSError:
        gate("policy_file: missing file fails closed", True)

    # fail-closed on invalid JSON
    bad_json = os.path.join(ROOT, "bad_policy.json")
    with open(bad_json, "w") as fh:
        fh.write("{not valid json")
    os.environ["REBAR_POLICY_FILE"] = bad_json
    try:
        rebar_access.load_policy()
        gate("policy_file: invalid JSON fails closed", False, "no error")
    except ValueError:
        gate("policy_file: invalid JSON fails closed", True)
finally:
    if _old_pol is not None:
        os.environ["REBAR_POLICY"] = _old_pol
    if _old_pol_file is not None:
        os.environ["REBAR_POLICY_FILE"] = _old_pol_file
    else:
        os.environ.pop("REBAR_POLICY_FILE", None)

print("ACCESS-TEST %d/%d" % (len(GATES) - len(FAILS), len(GATES)))
if FAILS:
    print("FAILURES: %d" % len(FAILS))
    sys.exit(1)
print("ACCESS-TEST-DONE")
