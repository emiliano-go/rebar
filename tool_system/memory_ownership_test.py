#!/usr/bin/env python3
"""Ownership policy for mirrored memories, and the legacy rows it decides.

The gap this suite pins: the Totem project is shared by every workspace, and a
row written before ownership tags existed belongs to nobody on paper. It used
to be readable by everybody, which is a cross-workspace disclosure; hiding it
from everybody forever would lose the single-user store it was written for.

Gates:
  A  owner_of               metadata, then user: tag, then none
  B  legacy_policy          explicit claim, multi-tenant switch, API keys,
                            one vs many workspaces
  C  owned_by               an owned row is its owner's only; a legacy row is
                            the policy owner's, or nobody's
  D  memory panel/export    legacy rows hidden in multi-tenant and counted,
                            visible in single-user, claimed explicitly
  E  recall                 the answer path follows the same policy
  F  claim_legacy           dry run, real claim, other owners untouched,
                            idempotent
  G  claim_hint             actionable only when rows are actually hidden

Run: python3 tool_system/memory_ownership_test.py
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
os.environ.setdefault("REBAR_TOTEM", "1")
BASE = tempfile.mkdtemp(prefix="mem_own_")

import memory_ownership as mo  # noqa: E402

FAILS = []


def gate(name, cond, detail=""):
    global FAILS
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:150]))
    if not cond:
        FAILS += [name]


def env(**kw):
    """A clean environment mapping for one policy read."""
    base = {"REBAR_CHAT_USER": "default"}
    base.update(kw)
    return base


def row(title, owner=None, tag_only=False, meta_only=False):
    item = {"id": "m-" + title, "type": "observation", "title": title,
            "statement": title + " statement", "tags": ["rebar", "fact"],
            "metadata": {"observation": "x"},
            "createdAt": "2026-12-01T00:00:00Z", "status": "active"}
    if owner and tag_only:
        item["tags"].append("user:" + owner)
    elif owner and meta_only:
        item["metadata"]["rebar_user"] = owner
    elif owner:
        item["tags"].append("user:" + owner)
        item["metadata"]["rebar_user"] = owner
    return item


# ---------------------------------------------------------------- A owner_of
def owner_gates():
    gate("A metadata names the owner",
         mo.owner_of(row("a", "alice")) == "alice")
    gate("A a tag alone names the owner",
         mo.owner_of(row("b", "bob", tag_only=True)) == "bob")
    gate("A metadata alone names the owner",
         mo.owner_of(row("c", "carol", meta_only=True)) == "carol")
    gate("A no tag and no metadata is legacy",
         mo.owner_of(row("d")) is None)
    gate("A a non-row has no owner", mo.owner_of("not a row") is None)


# ---------------------------------------------------------------- B policy
def policy_gates():
    one = os.path.join(BASE, "root_one")
    two = os.path.join(BASE, "root_two")
    for root, names in ((one, ["alice"]), (two, ["alice", "bob"])):
        for n in names:
            os.makedirs(os.path.join(root, "users", n), exist_ok=True)
    p = mo.legacy_policy(root=two, env=env())
    gate("B two workspaces => hidden", p["owner"] is None and
         p["mode"] == "hidden", p)
    p = mo.legacy_policy(root=one, env=env())
    gate("B one workspace => that workspace owns them",
         p["owner"] == "alice" and p["mode"] == "single", p)
    p = mo.legacy_policy(root=one, env=env(REBAR_MULTI_TENANT="1"))
    gate("B REBAR_MULTI_TENANT=1 hides even with one workspace",
         p["owner"] is None and p["mode"] == "hidden", p)
    p = mo.legacy_policy(root=two, env=env(REBAR_MULTI_TENANT="0",
                                          REBAR_CHAT_USER="alice"))
    gate("B REBAR_MULTI_TENANT=0 assigns the chat user",
         p["owner"] == "alice" and p["mode"] == "single", p)
    p = mo.legacy_policy(
        root=two, env=env(REBAR_MEMORY_LEGACY_OWNER="carol",
                          REBAR_MULTI_TENANT="1"))
    gate("B an explicit claim wins over the multi-tenant switch",
         p["owner"] == "carol" and p["mode"] == "claimed", p)
    p = mo.legacy_policy(root=one, env=env(
        REBAR_API_KEYS='{"tok-a": "alice", "tok-b": "bob"}'))
    gate("B an API key map implies multi-tenant", p["owner"] is None, p)
    # The real environment takes a different path than a caller-supplied
    # mapping (it defers to core_py's canonical rule), and that path used to
    # count every directory beside users/ as a workspace: a single owner with
    # a totem-runtime scratch dir was classified multi-tenant and their own
    # legacy rows were hidden from them. Only users/ names workspaces.
    scratch = os.path.join(BASE, "root_scratch")
    os.makedirs(os.path.join(scratch, "users", "alice"), exist_ok=True)
    os.makedirs(os.path.join(scratch, "totem-runtime"), exist_ok=True)
    saved = {k: os.environ.pop(k, None)
             for k in (mo.MULTI_TENANT_ENV, mo.API_KEYS_ENV)}
    try:
        p = mo.legacy_policy(root=scratch)  # the identity path, real env
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    gate("B a scratch dir beside users/ is not a second workspace",
         p["owner"] == "alice" and p["mode"] == "single", p)
    p = mo.legacy_policy(root=None, env=env(REBAR_CHAT_USER="alice"))
    gate("B no root and no keys => the chat user",
         p["owner"] == "alice", p)
    p = mo.legacy_policy(root=None, env=env())
    gate("B no root and no keys => default", p["owner"] == "default", p)
    p = mo.legacy_policy(root=None, env=env(REBAR_API_KEYS="{}",
                                           REBAR_CHAT_USER="alice"))
    gate("B an explicitly empty key map is not multi-tenant",
         p["owner"] == "alice", p)
    try:
        mo.legacy_policy(env=env(REBAR_MULTI_TENANT="banana"))
        raised = False
    except ValueError:
        raised = True
    gate("B an invalid explicit switch raises instead of guessing", raised)


# ---------------------------------------------------------------- C owned_by
def owned_gates():
    alice = row("alice-fact", "alice")
    bob = row("bob-fact", "bob")
    legacy = row("old-fact")
    e = env(REBAR_MULTI_TENANT="1")
    saved = dict(os.environ)
    try:
        os.environ.update(e)
        gate("C alice reads her own row", mo.owned_by(alice, "alice"))
        gate("C bob cannot read alice's row",
             not mo.owned_by(alice, "bob"))
        gate("C a legacy row is hidden from everyone in multi-tenant",
             not mo.owned_by(legacy, "alice") and
             not mo.owned_by(legacy, "bob"))
        os.environ["REBAR_MULTI_TENANT"] = "0"
        os.environ["REBAR_CHAT_USER"] = "alice"
        gate("C in single-user the one workspace owns legacy rows",
             mo.owned_by(legacy, "alice"))
        gate("C and nobody else does", not mo.owned_by(legacy, "bob"))
        os.environ["REBAR_MEMORY_LEGACY_OWNER"] = "bob"
        gate("C an explicit claim moves it to bob",
             mo.owned_by(legacy, "bob") and
             not mo.owned_by(legacy, "alice"))
    finally:
        os.environ.clear()
        os.environ.update(saved)


# ---------------------------------------------------------------- D panel
class _FakeTotem:
    def __init__(self, rows):
        self.rows = rows

    def memory_search(self, query, tags=None, limit=10, include_expired=False,
                      include_stale=False, **kw):
        return [dict(r) for r in self.rows]


class _FakeCtl:
    def __init__(self, user, rows, root=None):
        self.user = user
        self.root = root
        self._client = _FakeTotem(rows)

    def _totem(self):
        return self._client


def panel_gates():
    import rebar_api
    import api_views
    legacy = row("legacy-wifi")
    legacy["statement"] = "the legacy wifi is oldnet"
    alice = row("alice-wifi", "alice")
    alice["statement"] = "alice's wifi is alicenet"
    bob = row("bob-wifi", "bob")
    bob["statement"] = "bob's wifi is bobnet"
    rows = [legacy, alice, bob]
    saved_env = dict(os.environ)
    saved_ctl = rebar_api.ctl
    try:
        os.environ["REBAR_MULTI_TENANT"] = "1"
        rebar_api.ctl = lambda user=None: _FakeCtl(user or "alice", rows)
        pa = api_views._memory_payload(user="alice")
        blob = json.dumps(pa)
        gate("D multi-tenant: alice's panel hides the legacy row",
             "oldnet" not in blob and "legacy-wifi" not in blob, blob[:120])
        gate("D multi-tenant: alice still sees her own row",
             "alicenet" in blob)
        gate("D multi-tenant: bob's row stays out", "bobnet" not in blob)
        gate("D the hidden legacy row is counted, not silent",
             pa["legacy"]["hidden"] == 1 and pa["legacy"]["mode"] == "hidden",
             pa["legacy"])
        gate("D the panel says how to claim it",
             "claim" in (pa["legacy"]["claim"] or ""), pa["legacy"])
        ea = api_views._memory_export(user="alice")
        gate("D the export hides it too",
             "oldnet" not in json.dumps(ea) and ea["legacy"]["hidden"] == 1)

        os.environ["REBAR_MULTI_TENANT"] = "0"
        os.environ["REBAR_CHAT_USER"] = "alice"
        ps = api_views._memory_payload(user="alice")
        gate("D single-user: the legacy row is alice's",
             "oldnet" in json.dumps(ps), ps["legacy"])
        gate("D single-user: bob's owned row is still not hers",
             "bobnet" not in json.dumps(ps))

        os.environ["REBAR_MEMORY_LEGACY_OWNER"] = "bob"
        pb = api_views._memory_payload(user="bob")
        pa = api_views._memory_payload(user="alice")
        gate("D an explicit claim shows it to bob",
             "oldnet" in json.dumps(pb))
        gate("D and takes it from alice", "oldnet" not in json.dumps(pa))
    finally:
        rebar_api.ctl = saved_ctl
        os.environ.clear()
        os.environ.update(saved_env)


# ---------------------------------------------------------------- E recall
def recall_gates():
    import rebar_api
    import api_views
    legacy = row("legacy-wifi")
    legacy["statement"] = "the legacy wifi is oldnet"
    alice = row("alice-wifi", "alice")
    alice["statement"] = "alice's wifi is alicenet"
    saved_env = dict(os.environ)
    saved_ctl = rebar_api.ctl
    try:
        os.environ["REBAR_MULTI_TENANT"] = "1"
        rebar_api.ctl = lambda user=None: _FakeCtl(user or "alice",
                                                  [legacy, alice])
        ra = api_views._recall("what is the wifi", user="alice")
        gate("E multi-tenant recall never reaches the legacy row",
             "oldnet" not in json.dumps(ra), json.dumps(ra)[:120])
        gate("E multi-tenant recall still reaches the owned row",
             "alicenet" in json.dumps(ra))
        gate("E the skipped legacy row is reported",
             (ra.get("legacy") or {}).get("hidden") == 1, ra.get("legacy"))
        os.environ["REBAR_MULTI_TENANT"] = "0"
        os.environ["REBAR_CHAT_USER"] = "alice"
        ra = api_views._recall("what is the wifi", user="alice")
        gate("E single-user recall reaches the legacy row",
             "oldnet" in json.dumps(ra), json.dumps(ra)[:120])
        os.environ["REBAR_MEMORY_LEGACY_OWNER"] = "bob"
        rb = api_views._recall("what is the wifi", user="bob")
        ra = api_views._recall("what is the wifi", user="alice")
        gate("E an explicit claim gives recall to bob",
             "oldnet" in json.dumps(rb))
        gate("E and not to alice", "oldnet" not in json.dumps(ra))
    finally:
        rebar_api.ctl = saved_ctl
        os.environ.clear()
        os.environ.update(saved_env)


# ---------------------------------------------------------------- F claim
def claim_gates():
    store = os.path.join(BASE, "totem_claim")
    os.makedirs(store, exist_ok=True)
    from totem_client import TotemClient
    c = TotemClient(project=store)
    c.memory_create("observation", "legacy one", "first old memory",
                    ["rebar", "fact"], metadata={"observation": "one"})
    c.memory_create("observation", "legacy two", "second old memory",
                    ["rebar", "fact", "topic:net"], metadata={"observation": "two"})
    c.memory_create("observation", "bob's", "bob's own memory",
                    ["rebar", "user:bob"],
                    metadata={"rebar_user": "bob", "observation": "bob's"})
    dry = mo.claim_legacy("alice", store=store, write=False)
    gate("F the dry run finds the legacy rows",
         dry["legacy"] == 2 and dry["claimed"] == 0 and dry["owned"] == 1, dry)
    got = mo.claim_legacy("alice", store=store, write=True)
    gate("F the claim rewrites exactly the legacy rows",
         got["legacy"] == 2 and got["claimed"] == 2 and got["failed"] == 0, got)
    rows = c.memory_search(query="", tags=["rebar"], limit=20,
                           include_expired=True, include_stale=True) or []
    by_title = {r.get("title"): r for r in rows}
    gate("F a claimed row now names alice",
         "user:alice" in (by_title["legacy one"].get("tags") or []) and
         (by_title["legacy one"].get("metadata") or {}).get("rebar_user")
         == "alice", by_title["legacy one"].get("tags"))
    gate("F the claim keeps the other tags and metadata",
         "topic:net" in (by_title["legacy two"].get("tags") or []) and
         (by_title["legacy two"].get("metadata") or {}).get("observation")
         == "two", by_title["legacy two"].get("tags"))
    gate("F the statement is untouched",
         by_title["legacy one"].get("statement") == "first old memory")
    gate("F another owner's row is untouched",
         "user:bob" in (by_title["bob's"].get("tags") or []) and
         "user:alice" not in (by_title["bob's"].get("tags") or []),
         by_title["bob's"].get("tags"))
    again = mo.claim_legacy("alice", store=store, write=True)
    gate("F a second claim finds nothing to do",
         again["legacy"] == 0 and again["claimed"] == 0, again)
    # An import's duplicate check reads the same shared store: another
    # owner's identical row must not make this owner's import a silent no-op.
    import memory_import
    doc = {"format": memory_import.FORMAT, "items": [
        {"type": "observation", "title": "bob's",
         "statement": "bob's own memory", "tags": ["rebar"],
         "metadata": {"observation": "copy"}}]}
    rep = memory_import.import_document(doc, store=store, write=True,
                                       owner="alice")
    gate("F another owner's row does not block alice's import",
         rep["created"] == 1 and rep["skipped"] == 0, rep)
    rep = memory_import.import_document(doc, store=store, write=True,
                                       owner="bob")
    gate("F bob's own row is still recognised as already there",
         rep["created"] == 0 and rep["skipped"] == 1, rep)


# ---------------------------------------------------------------- G hint
def hint_gates():
    gate("G no hint when the policy names an owner",
         mo.claim_hint({"owner": "alice", "mode": "single"}) is None)
    hint = mo.claim_hint({"owner": None, "mode": "hidden"})
    gate("G a hidden store gets an actionable hint",
         hint and "claim" in hint and "REBAR_MEMORY_LEGACY_OWNER" in hint,
         hint)


def main():
    for fn in (owner_gates, policy_gates, owned_gates, panel_gates,
               recall_gates, claim_gates, hint_gates):
        print("\n--- %s ---" % fn.__name__)
        fn()
    print("\n%d gate(s) failed" % len(FAILS))
    print("MEMORY-OWNERSHIP-%s" % ("OK" if not FAILS else "FAILED"))
    shutil.rmtree(BASE, ignore_errors=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
