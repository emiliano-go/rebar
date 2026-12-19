#!/usr/bin/env python3
"""Multi-user isolation of the HTTP/API surface, its caches and the policy.

The engine's workspace boundary is proved in rebar-mcp's
tests/test_multiuser_isolation.py. This suite proves the layer above it:

  A  API keys              token -> user binding, no fallback to someone else
  B  controller cache      one instance per user, never shared, LRU bounded
  C  memory mirror reads   a search over one shared store is filtered by owner
  D  memory import         an import cannot plant a row another user reads
  E  decision trace        LAST_TRACE is per user, not per process
  F  settings              one settings file per workspace, window override
  G  access policy         a RulePolicy crosses the MCP wire and is enforced
  H  session context       turn text is stored per user and read per user

Run: python3 tool_system/multiuser_api_isolation_test.py
Needs rebar-mcp: REBAR_MCP_HOME or the sibling checkout.
Hermetic: temp data root under TMPDIR, REBAR_TOTEM=0.
"""
import json
import os
import shutil
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
if not os.environ.get("REBAR_MCP_HOME"):
    _sib = os.path.join(os.path.dirname(ROOT), "rebar-mcp")
    if os.path.isdir(_sib):
        os.environ["REBAR_MCP_HOME"] = _sib

os.environ["REBAR_TOTEM"] = "0"
BASE = tempfile.mkdtemp(prefix="rebar_api_iso_")
os.environ["REBAR_DATA_ROOT"] = os.path.join(BASE, "data")

import rebar_api  # noqa: E402
import api_views  # noqa: E402
from rebartools import tool_ctl  # noqa: E402
from core_py import rebar_access  # noqa: E402
from trace_render import LAST_TRACE  # noqa: E402
import session_context as sc  # noqa: E402

FAILS = []


def gate(name, cond, detail=""):
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(detail)[:150]),
          flush=True)
    if not cond:
        FAILS.append(name)


def risk(name, detail=""):
    print("RISK %s %s" % (name, str(detail)[:150]), flush=True)


# ---------------------------------------------------------------- A api keys
def auth_gates():
    json_map = rebar_api._parse_api_keys(
        '{"tok-alice": "alice", "tok-bob": "bob"}')
    gate("A JSON key map parses", json_map == {"tok-alice": "alice",
                                               "tok-bob": "bob"}, json_map)
    pair_map = rebar_api._parse_api_keys("tok-a=alice,tok-b=bob")
    gate("pair key map parses", pair_map == {"tok-a": "alice",
                                             "tok-b": "bob"}, pair_map)
    for bad in ('["alice"]', '{"tok": ""}', "tok-without-user", "=alice"):
        try:
            rebar_api._parse_api_keys(bad)
            raised = False
        except ValueError:
            raised = True
        gate("A malformed key config fails closed: %r" % bad, raised)
    gate("A no keys configured = any token, chat user",
         rebar_api._parse_api_keys("") == {})

    class _H:
        def __init__(self, header):
            self.headers = {"Authorization": header} if header else {}
            self._req_user = None
            self._principal = None
            self.client_address = ("127.0.0.1", 4242)

        _authorized = rebar_api.Handler._authorized
        _auth_user = rebar_api.Handler._auth_user
        _client_ip = rebar_api.Handler._client_ip
        _set_principal = rebar_api.Handler._set_principal
        _audit = rebar_api.Handler._audit

    saved_key, saved_keys = rebar_api.API_KEY, rebar_api.API_KEYS
    rebar_api.API_KEY, rebar_api.API_KEYS = "", {"tok-alice": "alice",
                                                 "tok-bob": "bob"}
    try:
        h = _H("Bearer tok-alice")
        gate("A alice's token is accepted", h._authorized())
        gate("A and binds to alice, not the chat default",
             h._auth_user() == "alice", h._auth_user())
        h = _H("Bearer tok-bob")
        h._authorized()
        gate("A bob's token binds to bob", h._auth_user() == "bob")
        gate("A an unknown token is refused", not _H("Bearer nope")._authorized())
        gate("A no token is refused when keys exist",
             not _H(None)._authorized())
        h = _H("Bearer tok-alice")
        h._authorized()
        gate("A a token never authenticates as another user",
             h._auth_user() != "bob")
    finally:
        rebar_api.API_KEY, rebar_api.API_KEYS = saved_key, saved_keys

    # No key configured is not an identity: the caller is refused unless the
    # single-user local mode is asked for explicitly.
    saved_key, saved_keys = rebar_api.API_KEY, rebar_api.API_KEYS
    saved_anon = rebar_api.ALLOW_ANONYMOUS
    rebar_api.API_KEY, rebar_api.API_KEYS = "", {}
    try:
        gate("A no keys refuses a caller by default",
             not _H(None)._authorized())
        rebar_api.ALLOW_ANONYMOUS = True
        h = _H(None)
        gate("A anonymous loopback use is an explicit opt-in",
             h._authorized() and h._auth_user() == rebar_api.CHAT_USER,
             h._auth_user())
    finally:
        rebar_api.API_KEY, rebar_api.API_KEYS = saved_key, saved_keys
        rebar_api.ALLOW_ANONYMOUS = saved_anon


# ---------------------------------------------------------------- B ctl cache
def cache_gates():
    api_views._CTL_CACHE.clear()
    a = rebar_api.ctl("alice")
    a_id = id(a)
    gate("B the same user is the same controller",
         id(rebar_api.ctl("alice")) == a_id)
    b = rebar_api.ctl("bob")
    gate("B different users are different controllers", a is not b)
    gate("B alice's workspace is hers",
         a.data == os.path.join(os.environ["REBAR_DATA_ROOT"], "users",
                                "alice"), a.data)
    gate("B bob's workspace is his",
         b.data == os.path.join(os.environ["REBAR_DATA_ROOT"], "users",
                                "bob"), b.data)
    # concurrent first calls must not build two instances for one user
    api_views._CTL_CACHE.clear()
    got = []

    def get():
        got.append(id(rebar_api.ctl("carol")))

    threads = [threading.Thread(target=get) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    gate("B concurrent first calls return one instance",
         len(set(got)) == 1, set(got))
    # bounded: inserting beyond the cap drops the least recently used
    saved = os.environ.get("REBAR_CTL_CACHE")
    os.environ["REBAR_CTL_CACHE"] = "2"
    try:
        api_views._CTL_CACHE.clear()
        rebar_api.ctl("u1")
        rebar_api.ctl("u2")
        rebar_api.ctl("u1")   # u1 is now most recent
        rebar_api.ctl("u3")   # u2 is the victim
        names = api_views._ctl_cached()
        gate("B the cache is bounded", len(names) <= 2, names)
        gate("B the least recently used user is evicted", "u2" not in names,
             names)
        gate("B the evicted user is rebuilt on demand, same workspace",
             rebar_api.ctl("u2").data == os.path.join(
                 os.environ["REBAR_DATA_ROOT"], "users", "u2"),
             rebar_api.ctl("u2").data)
    finally:
        if saved is None:
            os.environ.pop("REBAR_CTL_CACHE", None)
        else:
            os.environ["REBAR_CTL_CACHE"] = saved
        api_views._CTL_CACHE.clear()


# ---------------------------------------------------------------- C memory
class _FakeTotem:
    def __init__(self, items):
        self.items = items

    def memory_search(self, query, tags=None, limit=10, include_expired=False,
                      include_stale=False, **kw):
        return [dict(i) for i in self.items]


class _FakeCtl:
    def __init__(self, user, items):
        self.user = user
        self._client = _FakeTotem(items)

    def _totem(self):
        return self._client


def _mem(title, statement, owner):
    item = {"id": "m-%s-%s" % (owner, title), "type": "observation",
            "title": title,
            "statement": statement, "tags": ["rebar", "fact"],
            "metadata": {"rebar": True},
            "createdAt": "2026-12-01T00:00:00Z",
            "status": "active"}
    if owner:
        item["tags"].append("user:" + owner)
        item["metadata"]["rebar_user"] = owner
    return item


def memory_gates():
    alice_item = _mem("wifi", "alice's wifi is net5", "alice")
    bob_item = _mem("wifi", "bob's wifi is bobnet", "bob")
    legacy = _mem("old", "the legacy wifi is oldnet", None)
    gate("C a tagged row's owner is read from the tag",
         api_views._memory_owner(alice_item) == "alice")
    gate("C metadata wins when both are present",
         api_views._memory_owner(
             dict(alice_item, tags=["user:bob"])) == "alice")
    gate("C an untagged row is legacy",
         api_views._memory_owner(legacy) is None)
    gate("C alice may read her own row", api_views._memory_owned(alice_item,
                                                                "alice"))
    gate("C alice may not read bob's row",
         not api_views._memory_owned(bob_item, "alice"))
    gate("C bob may not read alice's row",
         not api_views._memory_owned(alice_item, "bob"))
    # A legacy row is nobody's by record. In multi-tenant mode it is hidden
    # from every workspace; only an explicit owner claim shows it.
    saved_env = {k: os.environ.get(k) for k in
                 ("REBAR_MULTI_TENANT", "REBAR_MEMORY_LEGACY_OWNER",
                  "REBAR_CHAT_USER")}
    os.environ["REBAR_MULTI_TENANT"] = "1"
    os.environ.pop("REBAR_MEMORY_LEGACY_OWNER", None)
    gate("C legacy rows are hidden in multi-tenant mode",
         not api_views._memory_owned(legacy, "alice") and
         not api_views._memory_owned(legacy, "bob"))

    by_user = {"alice": _FakeCtl("alice", [alice_item, bob_item, legacy]),
               "bob": _FakeCtl("bob", [alice_item, bob_item, legacy])}
    saved = rebar_api.ctl
    rebar_api.ctl = lambda user=None: by_user[user or "alice"]
    try:
        pa = api_views._memory_payload()
        pb = api_views._memory_payload(user="bob")
        ta = [i["title"] for i in pa["items"]]
        tb = [i["title"] for i in pb["items"]]
        gate("C alice's payload lists only her rows", ta == ["wifi"], ta)
        gate("C bob's payload lists only his rows", tb == ["wifi"], tb)
        gate("C the hidden legacy row is reported, not silent",
             pa["legacy"]["hidden"] == 1 and pb["legacy"]["hidden"] == 1,
             pa["legacy"])
        gate("C alice's payload never carries bob's statement",
             "bobnet" not in json.dumps(pa), json.dumps(pa)[:120])
        gate("C bob's payload never carries alice's statement",
             "net5" not in json.dumps(pb), json.dumps(pb)[:120])
        ea = api_views._memory_export()
        gate("C the export is filtered like the payload",
             "bobnet" not in json.dumps(ea) and
             "net5" not in json.dumps(api_views._memory_export(user="bob")))
        # recall (the answer path) filters too
        ra = api_views._recall("what is my wifi", user="alice")
        rb = api_views._recall("what is my wifi", user="bob")
        gate("C alice's recall reaches her own memory",
             "net5" in json.dumps(ra), json.dumps(ra)[:120])
        gate("C bob's recall never reaches alice's memory",
             "net5" not in json.dumps(rb), json.dumps(rb)[:120])
        gate("C neither recall reaches the unowned legacy row",
             "oldnet" not in json.dumps(ra) + json.dumps(rb))
        os.environ["REBAR_MEMORY_LEGACY_OWNER"] = "alice"
        gate("C an explicit claim shows the legacy row to alice",
             api_views._memory_owned(legacy, "alice") and
             not api_views._memory_owned(legacy, "bob"))
        gate("C the claimed row joins her recall only",
             "oldnet" in json.dumps(
                 api_views._recall("what is my wifi", user="alice")) and
             "oldnet" not in json.dumps(
                 api_views._recall("what is my wifi", user="bob")))
    finally:
        rebar_api.ctl = saved
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------- D import
def import_gates():
    import memory_import
    store = tempfile.mkdtemp(prefix="totem_", dir=BASE)
    doc = {"format": memory_import.FORMAT, "items": [
        {"type": "observation", "title": "planted", "statement": "not bob's",
         "tags": ["rebar", "user:alice"],
         "metadata": {"rebar_user": "alice",
                      "observation": "planted by an import"}}]}
    report = memory_import.import_document(doc, store=store, write=True,
                                           owner="bob")
    gate("D the import is reported created", report["created"] == 1, report)
    from totem_client import TotemClient
    rows = TotemClient(project=store).memory_search(
        query="", tags=["rebar"], limit=10) or []
    got = rows[0] if rows else {}
    gate("D the row is claimed by the importer, not the bundle",
         "user:bob" in (got.get("tags") or []) and
         "user:alice" not in (got.get("tags") or []), got.get("tags"))
    gate("D metadata ownership follows the importer",
         (got.get("metadata") or {}).get("rebar_user") == "bob",
         got.get("metadata"))


# ---------------------------------------------------------------- E trace
def trace_gates():
    LAST_TRACE.set_user("alice")
    LAST_TRACE["events"] = [{"step": "you", "text": "ALICE-TRACE"}]
    LAST_TRACE.set_user("bob")
    LAST_TRACE["events"] = [{"step": "you", "text": "BOB-TRACE"}]
    LAST_TRACE.set_user("alice")
    a = json.dumps(LAST_TRACE.get("events"))
    LAST_TRACE.set_user("bob")
    b = json.dumps(LAST_TRACE.get("events"))
    gate("E alice's trace is hers", "ALICE-TRACE" in a and "BOB" not in a, a)
    gate("E bob's trace is his", "BOB-TRACE" in b and "ALICE" not in b, b)
    LAST_TRACE.set_user("carol")
    gate("E a new user has no trace yet", LAST_TRACE.get("events") == [],
         LAST_TRACE.get("events"))


# ---------------------------------------------------------------- F settings
def settings_gates():
    a = rebar_api.ctl("alice")
    b = rebar_api.ctl("bob")
    gate("F settings paths are per user",
         a._settings_path() != b._settings_path() and
         a._settings_path().startswith(a.data) and
         b._settings_path().startswith(b.data),
         (a._settings_path(), b._settings_path()))
    a._settings_save({"auto_web": True})
    gate("F bob does not inherit alice's setting",
         b._settings_load().get("auto_web") is None, b._settings_load())
    from core_py import rebar_window
    saved = os.environ.get("REBAR_SETTINGS_FILE")
    try:
        os.environ["REBAR_SETTINGS_FILE"] = os.path.join(BASE, "win.json")
        with open(os.environ["REBAR_SETTINGS_FILE"], "w") as fh:
            json.dump({"window": 256}, fh)
        gate("F the window override wins",
             rebar_window.configured() == 256, rebar_window.configured())
        os.environ.pop("REBAR_SETTINGS_FILE", None)
        gate("F the no-argument settings path stays under this install",
             rebar_window.settings_path().startswith(
                 os.environ.get("REBAR_DATA_ROOT") or "\0"),
             rebar_window.settings_path())
    finally:
        if saved is None:
            os.environ.pop("REBAR_SETTINGS_FILE", None)
        else:
            os.environ["REBAR_SETTINGS_FILE"] = saved
    from core_py import rebar_window as _rw
    with open(os.path.join(a.data, "settings.json"), "w") as fh:
        json.dump({"window": 512}, fh)
    gate("F a named user's settings file is read",
         _rw.configured(data_root=a.data) == 512,
         _rw.configured(data_root=a.data))


# ---------------------------------------------------------------- G policy
def policy_gates():
    root = tempfile.mkdtemp(prefix="pol_", dir=BASE)
    pol = rebar_access.RulePolicy({"*": {"deny": ["facts:create"]},
                                   "alice": {"allow": ["facts:query"]}})
    c = tool_ctl.ToolCtl(user="alice", data=root, policy=pol)
    gate("G the policy travels as a description, not an object",
         isinstance(c._cfg.get("policy"), dict) and
         "rules" in c._cfg["policy"], c._cfg.get("policy"))
    r = c.handle("Remember that my sister is Maria")
    gate("G a denied create is refused at the engine",
         r.get("status") == "abstain" and r.get("reason") == "access_denied",
         r.get("reason"))
    gate("G nothing was written", c._load("facts") == [], c._load("facts"))
    r = c.handle("what is my sister")
    gate("G the allowed query is not denied by policy",
         r.get("reason") != "access_denied", r.get("reason"))
    b = tool_ctl.ToolCtl(user="bob", data=root, policy=pol)
    r = b.handle("Remember that my sister is Elena")
    gate("G another user under the same policy is denied too",
         r.get("reason") == "access_denied", r.get("reason"))
    gate("G bob's workspace stays empty", b._load("facts") == [])
    # a policy that cannot be described must not become the open default
    class _Custom(rebar_access.AccessPolicy):
        pass
    try:
        tool_ctl.ToolCtl(user="carol", data=root, policy=_Custom())
        detail = "accepted"
    except ValueError as exc:
        detail = str(exc)
    gate("G an undescribable policy is refused, not silently dropped",
         "cannot cross the MCP wire" in detail, detail[:120])


# ---------------------------------------------------------------- H context
def context_gates():
    store = os.path.join(BASE, "ctx", "session_context.json")
    old_store = sc.STORE
    sc.STORE = store
    sc._STORE_CACHE.update({"key": None, "data": None})
    try:
        sc.record_turn("sid", "ALICE-SECRET-TURN", "ok", user="alice")
        gate("H bob cannot read alice's turn under the same id",
             sc.recent_rows("sid", user="bob") == [])
        gate("H bob's user read is empty", sc.user_rows("bob") == [])
        gate("H alice reads her own turn",
             "ALICE-SECRET-TURN" in json.dumps(sc.recent_rows("sid",
                                                             user="alice")))
        gate("H the files are distinct",
             sc.store_path("alice") != sc.store_path("bob"))
        gate("H a path-shaped user cannot escape",
             os.path.dirname(sc.store_path("../../bob")) ==
             os.path.dirname(sc.store_path("alice")),
             sc.store_path("../../bob"))
    finally:
        sc.STORE = old_store
        sc._STORE_CACHE.update({"key": None, "data": None})


def main():
    for fn in (auth_gates, cache_gates, memory_gates, import_gates,
               trace_gates, settings_gates, policy_gates, context_gates):
        print("\n--- %s ---" % fn.__name__, flush=True)
        fn()
    print("\n%d gate(s) failed" % len(FAILS))
    print("MULTIUSER-API-ISOLATION-%s" % ("OK" if not FAILS else "FAILED"))
    shutil.rmtree(BASE, ignore_errors=True)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
