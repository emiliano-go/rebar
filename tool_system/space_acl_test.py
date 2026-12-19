"""Phase 2 spaces and ACLs: default-space visibility, sharing, prefiltering.

Doctrine under test:
- a record's default visibility is its space, and a personal space is one
  person's: no other user, no organisation admin, no platform admin reads it
- an organisation's members read its org space; a team space is its own
  members only; an org admin is not a team member by being an admin
- explicit ACL grants add to a space and unsharing takes them away
- retrieval is pre-filtered: the store is asked for an id set, and a hidden
  record is never in it (never loaded, never ranked, never counted)
- a legacy row with no metadata keeps exactly the workspace isolation it had
- migration only makes the existing effective metadata explicit
"""
import json
import os
import random
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.environ.get("REBAR_MCP_HOME") is None:
    _sib = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    if os.path.isdir(_sib):
        os.environ["REBAR_MCP_HOME"] = _sib
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

os.environ["REBAR_TOTEM"] = "0"
os.environ.pop("REBAR_ACL", None)
os.environ.pop("REBAR_POLICY", None)
os.environ.pop("REBAR_POLICY_FILE", None)

import engine_inproc  # noqa: E402
from rebar_mcp_server.orgs import OrgStore  # noqa: E402
from core_py import space_acl, sqlite_store  # noqa: E402

PASS = 0
FAIL = 0
BASE = tempfile.mkdtemp(prefix="rebar_space_acl_")


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name, flush=True)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:400]), flush=True)


def fresh(name):
    path = os.path.join(BASE, name)
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def ctl(root, user, actor=None):
    return engine_inproc.ToolCtl(user=user, data=root, actor=actor)


def org_ctl(root, org, actor):
    return engine_inproc.ToolCtl(
        user="org-" + org, data=root, actor=actor,
        settings_root=os.path.join(root, "orgs", org))


def ids(ctl_, tool):
    return sorted(str(r.get("id")) for r in ctl_._read(tool))


def raw_ids(ctl_, tool):
    return sorted(str(r.get("id")) for r in ctl_._load_raw(tool))


def refused(fn):
    """A mutation refused either by returning nothing or by raising."""
    try:
        return fn() in (None, False)
    except Exception:  # noqa: BLE001 - a refusal is the gate
        return True


# -- A: a person's workspace stays a person's ------------------------------
def personal():
    root = fresh("personal")
    alice, bob = ctl(root, "alice"), ctl(root, "bob")
    rec = alice.do_create("shopping", {"item": "milk"})
    gate("A alice reads her own record", ids(alice, "shopping") == [rec["id"]],
         ids(alice, "shopping"))
    gate("A bob's retrieval never sees it", ids(bob, "shopping") == [],
         ids(bob, "shopping"))
    gate("A bob's prefiltered _load never sees it",
         bob._load("shopping") == [], bob._load("shopping"))
    gate("A bob cannot share it",
         bob.share_record("shopping", rec["id"], "user:carol",
                          "reader").get("ok") is False)
    gate("A a personal record cannot be shared out of its store",
         alice.share_record("shopping", rec["id"], "user:bob",
                            "reader").get("code") == "personal_record")
    gate("A bob cannot edit it", refused(lambda: bob.do_edit(
        "shopping", dict(rec, item="stolen"), {"item": "stolen"})))
    gate("A bob cannot delete it", refused(lambda: bob.do_delete(
        "shopping", rec)))
    gate("A alice's record survives", len(alice._load_raw("shopping")) == 1)


# -- B: the org plane is membership, not admin ------------------------------
def org_plane():
    root = fresh("org")
    store = OrgStore(root)
    store.create("Acme", "alice")
    store.add_member("acme", "alice", "bob", "member")
    store.add_member("acme", "alice", "carol", "viewer")
    store.add_member("acme", "alice", "dave", "admin")
    alice = org_ctl(root, "acme", "alice")
    bob = org_ctl(root, "acme", "bob")
    carol = org_ctl(root, "acme", "carol")
    dave = org_ctl(root, "acme", "dave")

    rec = alice.do_create("shopping", {"item": "org milk"})
    gate("B org record is in the org space",
         rec.get("space") == "org:acme" and rec.get("tenant") == "org:acme", rec)
    for who, c in (("bob", bob), ("carol", carol), ("dave", dave)):
        gate("B %s (org member) reads the org space" % who,
             ids(c, "shopping") == [rec["id"]], ids(c, "shopping"))

    out = alice.space_create("team", "core")
    gate("B a team space is created", out.get("ok") is True, out)
    team = "team:acme:core"
    gate("B bob joins the team", alice.space_member_add(
        team, "bob", "writer").get("ok") is True)
    bob._space = team
    team_rec = bob.do_create("shopping", {"item": "team milk"})
    gate("B the team record is in the team space",
         team_rec.get("space") == team, team_rec)
    gate("B a team member reads it", ids(bob, "shopping") ==
         sorted([rec["id"], team_rec["id"]]), ids(bob, "shopping"))
    gate("B the org admin does NOT read the team",
         ids(dave, "shopping") == [rec["id"]], ids(dave, "shopping"))
    gate("B a plain org member does NOT read the team",
         ids(carol, "shopping") == [rec["id"]], ids(carol, "shopping"))
    gate("B an org admin cannot add itself to the team",
         dave.space_member_add(team, "dave", "reader").get("ok") is False)
    carol._space = team
    try:
        made = carol.do_create("shopping", {"item": "reader milk"})
    except Exception:  # noqa: BLE001 - the refusal is the gate
        made = None
    carol._space = None
    gate("B a team reader cannot create in the team", made is None,
         made)


# -- C: project inheritance and explicit sharing ---------------------------
def sharing():
    root = fresh("sharing")
    store = OrgStore(root)
    store.create("Acme", "alice")
    store.add_member("acme", "alice", "bob", "member")
    store.add_member("acme", "alice", "carol", "member")
    alice = org_ctl(root, "acme", "alice")
    bob = org_ctl(root, "acme", "bob")
    carol = org_ctl(root, "acme", "carol")

    alice.space_create("team", "core")
    team = "team:acme:core"
    alice.space_member_add(team, "bob", "writer")
    proj = alice.space_create("project", "alpha", parent=team)
    gate("C a project under a team is created", proj.get("ok") is True, proj)
    space = "project:acme:alpha"
    gate("C a team member inherits the project read",
         bob.space_get(space).get("ok") is True, bob.space_get(space))

    bob._space = space
    rec = bob.do_create("shopping", {"item": "project milk"})
    bob._space = None
    gate("C carol cannot read the project", ids(carol, "shopping") == [],
         ids(carol, "shopping"))
    share = bob.share_record("shopping", rec["id"], "user:carol", "reader")
    gate("C the owner shares the record", share.get("ok") is True, share)
    gate("C carol now reads exactly it",
         ids(carol, "shopping") == [rec["id"]], ids(carol, "shopping"))
    gate("C carol may still not write it",
         refused(lambda: carol.do_edit(
             "shopping", dict(rec, item="x"), {"item": "x"})))
    un = bob.unshare_record("shopping", rec["id"], "user:carol")
    gate("C unsharing takes it away", un.get("ok") is True
         and ids(carol, "shopping") == [], [un, ids(carol, "shopping")])


# -- D: cross-tenant isolation --------------------------------------------
def cross_org():
    root = fresh("cross")
    store = OrgStore(root)
    store.create("Acme", "alice")
    store.create("Beta", "alice")
    store.add_member("acme", "alice", "bob", "member")
    store.add_member("beta", "alice", "bob", "owner")
    acme = org_ctl(root, "acme", "alice")
    beta = org_ctl(root, "beta", "bob")
    acme.space_create("team", "secret")
    acme.space_member_add("team:acme:secret", "bob", "writer")
    acme._space = "team:acme:secret"
    rec = acme.do_create("shopping", {"item": "acme secret"})
    acme._space = None
    gate("D the same person in another org sees nothing",
         ids(beta, "shopping") == [], ids(beta, "shopping"))
    gate("D and its raw archive is a different workspace",
         beta._load_raw("shopping") == [], beta._load_raw("shopping"))
    gate("D the record still exists where it was written",
         ids(acme, "shopping") == [rec["id"]], ids(acme, "shopping"))


# -- E: the prefilter is real ---------------------------------------------
def prefilter():
    root = fresh("prefilter")
    store = OrgStore(root)
    store.create("Acme", "alice")
    store.add_member("acme", "alice", "bob", "member")
    alice = org_ctl(root, "acme", "alice")
    bob = org_ctl(root, "acme", "bob")
    alice.space_create("team", "core")
    alice.space_member_add("team:acme:core", "bob", "reader")
    alice._space = "team:acme:core"
    for n in range(10):
        alice.do_create("shopping", {"item": "team %d" % n})
    alice._space = None
    for n in range(10):
        alice.do_create("shopping", {"item": "org %d" % n})

    calls = []
    original = sqlite_store.load_records

    def spy(data_dir, tool, keep_ids=None, **kw):
        calls.append(None if keep_ids is None else set(keep_ids))
        return original(data_dir, tool, keep_ids=keep_ids, **kw)

    sqlite_store.load_records = spy
    try:
        bob_rows = bob._read("shopping")
        bob_raw = {str(r["id"]) for r in bob._load_raw("shopping")}
    finally:
        sqlite_store.load_records = original
    hidden = bob_raw - {str(r["id"]) for r in bob_rows}
    gate("E the read asked the store with an id set",
         calls and calls[0] is not None, calls[:1])
    gate("E every hidden record was outside the requested set",
         not (hidden & (calls[0] or set())), hidden)
    gate("E every visible record was inside it",
         {str(r["id"]) for r in bob_rows} <= (calls[0] or set()),
         {str(r["id"]) for r in bob_rows} - (calls[0] or set()))
    gate("E read is the exactly allowed set, not a subset",
         {str(r["id"]) for r in bob_rows} ==
         {str(r["id"]) for r in bob._load_raw("shopping")
          if space_acl.row_can(
              space_acl.acl_index_row(r, bob.user), "user:bob", "read",
              space_acl.RelationStore(root, "org:acme"))},
         len(bob_rows))


# -- F: fuzz - no leakage, no silent loss ----------------------------------
def fuzz():
    rnd = random.Random(20261218)
    root = fresh("fuzz")
    store = OrgStore(root)
    store.create("Acme", "alice")
    for uid in ("bob", "carol", "dave"):
        store.add_member("acme", "alice", uid, "member")
    people = ["alice", "bob", "carol", "dave"]
    ctls = {u: org_ctl(root, "acme", u) for u in people}
    ctls["alice"].space_create("team", "one")
    ctls["alice"].space_create("project", "two")
    ctls["alice"].space_member_add("team:acme:one", "bob", "writer")
    ctls["alice"].space_member_add("team:acme:one", "carol", "reader")
    ctls["alice"].space_member_add("project:acme:two", "dave", "writer")
    spaces = ["org:acme", "team:acme:one", "project:acme:two"]
    for n in range(60):
        who = rnd.choice(people)
        space = rnd.choice(spaces)
        c = ctls[who]
        c._space = space
        try:
            c.do_create("shopping", {"item": "fuzz %d" % n})
        except Exception:
            pass
        c._space = None
    # direct grants: alice shares a team record with dave
    team_rows = [r for r in ctls["alice"]._load_raw("shopping")
                 if r.get("space") == "team:acme:one"]
    if team_rows:
        ctls["alice"].share_record("shopping", team_rows[0]["id"],
                                   "user:dave", "reader")
    leaked, lost = [], []
    for uid in people:
        c = ctls[uid]
        got = set(ids(c, "shopping"))
        raw = c._load_raw("shopping")
        store_ = space_acl.RelationStore(root, "org:acme")
        for rec in raw:
            row = space_acl.acl_index_row(rec, c.user)
            allowed = space_acl.row_can(row, "user:" + uid, "read", store_)
            if str(rec["id"]) in got and not allowed:
                leaked.append((uid, rec["id"]))
            if str(rec["id"]) not in got and allowed:
                lost.append((uid, rec["id"]))
    gate("F fuzz: nothing leaked", not leaked, leaked[:5])
    gate("F fuzz: nothing allowed was lost", not lost, lost[:5])
    gate("F fuzz: every space has rows",
         len({r.get("space") for r in ctls["alice"]._load_raw("shopping")}
             ) == 3)


# -- G: legacy rows and migration -----------------------------------------
def migration():
    root = fresh("migration")
    alice = ctl(root, "alice")
    bob = ctl(root, "bob")
    legacy = {"id": "L1", "item": "old milk"}
    sqlite_store.save_records(alice.data, "shopping", [legacy])
    gate("G a legacy row still reads for its workspace",
         ids(alice, "shopping") == ["L1"], ids(alice, "shopping"))
    gate("G a legacy row is not another workspace's",
         ids(bob, "shopping") == [], ids(bob, "shopping"))
    rep = alice.acl_migrate(write=False)
    gate("G migration is a dry run by default",
         rep.get("ok") is True and rep.get("stamped") == 1
         and alice._load_raw("shopping")[0].get("owner") is None, rep)
    rep = alice.acl_migrate(write=True)
    row = alice._load_raw("shopping")[0]
    gate("G migration stamps what the read path assumed",
         rep.get("stamped") == 1 and row.get("owner") == "alice"
         and row.get("space") == "personal:alice", [rep, row])
    gate("G migration does not widen visibility", ids(bob, "shopping") == [])


# -- H: the mode is explicit ----------------------------------------------
def modes():
    root = fresh("modes")
    alice = ctl(root, "alice")
    alice.do_create("shopping", {"item": "milk"})
    os.environ["REBAR_ACL"] = "compat"
    try:
        gate("H compat mode still shows the workspace's rows",
             len(alice._read("shopping")) == 1)
    finally:
        os.environ.pop("REBAR_ACL", None)
    os.environ["REBAR_ACL"] = "nonsense"
    try:
        try:
            space_acl.acl_mode()
            bad = False
        except ValueError:
            bad = True
        gate("H an unknown mode raises instead of opening", bad)
    finally:
        os.environ.pop("REBAR_ACL", None)


def surfaces():
    """The same rule over MCP (the tool) and ModelAPI (the stable method set)."""
    root = fresh("surfaces")
    OrgStore(root).create("Acme", "alice")
    from rebartools.tool_ctl import ToolCtl as ProxyCtl
    from rebartools import mcp_client
    import model_api

    proxy = ProxyCtl(user="alice", data=root)
    sid, token = proxy._session(), proxy._stoken

    def mcp(action, **fields):
        return mcp_client.client().call(
            "rebar_acl", {"session": sid, "session_token": token,
                          "action": action, **fields})

    out = mcp("spaces", org="acme")
    gate("I the MCP tool lists the org space",
         out.get("ok") is True
         and any(s.get("id") == "org:acme" for s in out.get("spaces") or []),
         out)
    out = mcp("create", kind="team", name="wire", org="acme")
    gate("I the MCP tool creates a team", out.get("ok") is True, out)
    out = mcp("member_add", space="team:acme:wire", user="bob",
              role="reader")
    gate("I the MCP tool adds a member", out.get("ok") is True, out)
    out = mcp("check", principal="user:bob", object="team:acme:wire",
              relation="reader")
    gate("I the MCP tool answers a relation check",
         out.get("ok") is True and out.get("allowed") is True, out)

    api = model_api.ModelAPI(user="alice", data=root)
    spaces = api.spaces(org="acme")
    gate("I ModelAPI lists spaces", spaces.get("ok") is True
         and any(s.get("id") == "team:acme:wire"
                 for s in spaces.get("spaces") or []), spaces)
    gate("I ModelAPI reports the ACL plane",
         api.acl_report().get("ok") is True)
    api.close()


for part in (personal, org_plane, sharing, cross_org, prefilter, fuzz,
             migration, modes, surfaces):
    try:
        part()
    except Exception as exc:  # noqa: BLE001 - one gate must not hide the rest
        import traceback
        traceback.print_exc()
        gate("%s crashed" % part.__name__, False, repr(exc))

shutil.rmtree(BASE, ignore_errors=True)
print("SPACE-ACL-TEST-DONE fails=%d" % FAIL)
sys.exit(1 if FAIL else 0)
