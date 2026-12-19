"""Organisation API suite: two people, two organisations, one real server.

The organisation model lives behind the HTTP surface, so every gate here is a
request against a real rebar-api process on a throwaway data root:

  A  identity          no key is 401; a token names its person; the proxy
                       assertion is trusted only with its shared secret
  B  profile           defaults, update, and the onboarding steps
  C  organisations     create, list, member-only read, platform admin listing
  D  membership        invite, accept, single use, roles, refusal of a member
  E  settings          the 2k/32k defaults, a persisted change, a refusal,
                       and per-organisation isolation
  F  shared scope      an org turn writes where every member reads, and not
                       into a personal workspace or another organisation
  G  viewer            may read the shared workspace, may not run its turns
  H  proxy identity    X-Rebar-User needs X-Rebar-Proxy-Token to mean anything
  I  secrets           write-only, admin-only, and never in the audit trail
  J  quota             the organisation's turn budget is enforced (429)
  K  lifecycle         a deleted organisation is gone for its members
  L  audit             the events are recorded, the request text is not
  M  contract          the dashboard's wire: me shape, path ids, scope header,
                       methods, and the operator directory

Run: python3 tool_system/org_management_test.py
"""
import http.client as http_client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
MCP_HOME = os.environ.get("REBAR_MCP_HOME") or os.path.join(
    os.path.dirname(os.path.dirname(HERE)), "rebar-mcp")
os.environ.setdefault("REBAR_MCP_HOME", MCP_HOME)
TOK_A, TOK_B, TOK_C, TOK_R, TOK_E = ("tok-a", "tok-b", "tok-c", "tok-r", "tok-e")
ROOT = tempfile.mkdtemp(prefix="rebar_org_api_")
PROXY = "proxy-secret"

PASS = 0
FAIL = 0


def gate(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS %s" % name)
    else:
        FAIL += 1
        print("FAIL %s :: %s" % (name, str(detail)[:500]))


def free_port():
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
    finally:
        s.close()


def call(port, method, path, body=None, token=None, headers=None, timeout=120):
    conn = http_client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    h = dict(headers or {})
    if token:
        h["Authorization"] = "Bearer %s" % token
    data = None if body is None else json.dumps(body).encode()
    if data is not None:
        h["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=data, headers=h)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            return resp.status, json.loads(raw)
        except ValueError:
            return resp.status, raw[:400]
    except Exception as exc:  # noqa: BLE001 - a dead socket is a result
        return 0, "%s: %s" % (type(exc).__name__, exc)
    finally:
        conn.close()


def chat(text, org=None, token=TOK_A):
    headers = {"X-Rebar-Org": org} if org else None
    return call(PORT, "POST", "/v1/chat/completions",
                {"model": "rebar",
                 "messages": [{"role": "user", "content": text}]},
                token=token, headers=headers)


def content(reply):
    try:
        return reply[1]["choices"][0]["message"]["content"]
    except Exception:  # noqa: BLE001 - a malformed answer is the failure
        return json.dumps(reply)[:400]


def model_api_gates():
    """The embedding surface (ModelAPI) and the CLI parser, in process."""
    for path in (os.path.dirname(HERE), HERE, MCP_HOME):
        if path not in sys.path:
            sys.path.insert(0, path)
    from model_api import ModelAPI
    from rebar_cli import build_parser
    root = tempfile.mkdtemp(prefix="rebar_org_model_")
    models = []
    try:
        alice = ModelAPI(user="alice", data=root)
        bob = ModelAPI(user="bob", data=root)
        models.extend([alice, bob])
        gate("M profile", alice.account()["id"] == "alice")
        gate("M profile update",
             alice.set_account(display_name="Alice")["ok"] is True)
        made = alice.create_org("Acme")
        gate("M create org", made.get("ok") and made["org"]["id"] == "acme",
             made)
        inv = alice.invite_to_org("acme")
        gate("M invite", inv.get("ok") and bool(inv.get("code")), inv)
        gate("M invite accepted", bob.accept_org_invite(inv["code"]).get("ok"))
        scoped = alice.for_org("acme")
        # The principal is still org-acme; its store is the organisation's
        # tenant (orgs/<id>/data), not a per-member lookalike workspace.
        gate("M org scope is its own workspace",
             scoped.user == "org-acme"
             and scoped.controller.data.endswith(os.path.join("orgs", "acme",
                                                              "data")),
             scoped.controller.data)
        scoped.controller.do_create("facts", {"title": "office wifi",
                                              "value": "acme5"})
        gate("M shared record visible in scope",
             scoped.records().get("total") == 1, scoped.records().get("total"))
        gate("M personal workspace has none",
             alice.records().get("total") == 0, alice.records().get("total"))
        gate("M another member sees the same record",
             bob.for_org("acme").records().get("total") == 1)
        ctx = scoped.document_context()
        gate("M defaults are 2k attention and 32k document",
             ctx["windows"]["attention"]["window"] == 2048
             and ctx["windows"]["document"]["window"] == 32768,
             ctx.get("windows"))
        changed = scoped.set_document_window(65536)
        gate("M document window can be set",
             bool(changed.get("saved") or changed.get("caps")), changed)
        gate("M it persists for the next scope",
             alice.for_org("acme").document_context()[
                 "windows"]["document"]["window"] == 65536)
        bob.create_org("Globex")
        refused = False
        try:
            alice.for_org("globex")
        except PermissionError:
            refused = True
        gate("M another organisation is refused", refused)
        args = build_parser().parse_args(
            ["--user", "alice", "org", "create", "Acme"])
        gate("M CLI parses org create",
             args.orgcmd == "create" and args.name == "Acme")
        args = build_parser().parse_args(
            ["--user", "alice", "user", "onboard", "scope", "--value", "org"])
        gate("M CLI parses onboarding",
             args.usercmd == "onboard" and args.step == "scope")
        if FASTPATH:
            got = alice.ask("hello", org="acme")
            gate("M ask runs in org scope",
                 isinstance(got, dict)
                 and got.get("status") in ("smalltalk", "done", "abstain"),
                 got)
    finally:
        for model in models:
            try:
                model.close()
            except Exception:  # noqa: BLE001 - cleanup must not mask a gate
                pass
        shutil.rmtree(root, ignore_errors=True)


def cli_gates(data_root):
    """The operator CLI, as a person would run it (a real subprocess)."""
    env = dict(os.environ)
    env.update({
        "REBAR_DATA_ROOT": data_root,
        "REBAR_MCP_HOME": MCP_HOME,
        "REBAR_TOTEM": "0",
        "PYTHONPATH": os.pathsep.join([
            os.path.dirname(HERE), HERE,
            os.path.join(os.path.dirname(HERE), "tool_system")]),
    })
    if FASTPATH:
        env.setdefault("REBAR_FASTPATH_LIB", FASTPATH)
    base = [PY, "-m", "rebar_cli", "--user", "frank"]
    made = subprocess.run(base + ["org", "create", "Cli Org"], env=env,
                          cwd=HERE, capture_output=True, text=True,
                          timeout=120)
    try:
        out = json.loads(made.stdout)
    except ValueError:
        out = {"stdout": made.stdout[-300:], "stderr": made.stderr[-300:]}
    gate("M CLI creates an organisation",
         made.returncode == 0 and out.get("ok") is True
         and out.get("org", {}).get("id") == "cli-org", out)
    listed = subprocess.run(base + ["org", "list"], env=env, cwd=HERE,
                            capture_output=True, text=True, timeout=120)
    try:
        rows = json.loads(listed.stdout)
    except ValueError:
        rows = {}
    gate("M CLI lists it back",
         listed.returncode == 0
         and [o["id"] for o in rows.get("orgs") or []] == ["cli-org"],
         rows or listed.stdout[-300:])


def find_fastpath():
    env = os.environ.get("REBAR_FASTPATH_LIB")
    if env and os.path.exists(env):
        return env
    repo = os.path.dirname(HERE)
    for base in (repo, os.path.dirname(repo)):
        cand = os.path.join(base, "core-rs", "target", "release",
                            "librebar_core.so")
        if os.path.exists(cand):
            return cand
    return None


FASTPATH = find_fastpath()
PORT = free_port()


class Server:
    def __init__(self):
        self.root = os.path.join(ROOT, "root")
        os.makedirs(self.root, exist_ok=True)
        self.log_path = os.path.join(ROOT, "server.log")
        self.log = open(self.log_path, "wb")
        env = dict(os.environ)
        env.update({
            "REBAR_DATA_ROOT": self.root,
            "REBAR_API_PORT": str(PORT),
            "REBAR_API_KEYS": json.dumps({TOK_A: "alice", TOK_B: "bob",
                                          TOK_C: "carol", TOK_R: "root",
                                          TOK_E: "eve"}),
            "REBAR_ADMIN_USERS": "root",
            "REBAR_PROXY_TOKEN": PROXY,
            "REBAR_TOTEM": "0",
            "REBAR_TICK": "0",
            "REBAR_DECODER": "0",
            "REBAR_RATE_PER_MIN": "0",
            "REBAR_REQUEST_TIMEOUT": "20",
            "REBAR_MCP_HOME": MCP_HOME,
            "PYTHONPATH": os.pathsep.join([
                os.path.dirname(HERE), HERE,
                os.path.join(os.path.dirname(HERE), "tool_system")]),
        })
        if FASTPATH:
            env.setdefault("REBAR_FASTPATH_LIB", FASTPATH)
        self.proc = subprocess.Popen(
            [PY, os.path.join(HERE, "rebar_api.py")], env=env,
            stdout=self.log, stderr=subprocess.STDOUT, cwd=HERE,
            stdin=subprocess.DEVNULL)

    def wait_ready(self, seconds=180):
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            code, _ = call(PORT, "GET", "/healthz", timeout=3)
            if code == 200:
                return True
            time.sleep(0.2)
        return False

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(15)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        self.log.close()


srv = Server()


def _call():

    # -- A identity ----------------------------------------------------
    code, body = call(PORT, "GET", "/v1/rebar/me")
    gate("A no key is 401", code == 401, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/me", token=TOK_A)
    gate("A token names its person", code == 200 and body.get("user") == "alice",
         (code, body))

    # -- B profile and onboarding -------------------------------------
    code, body = call(PORT, "GET", "/v1/rebar/me/profile", token=TOK_A)
    gate("B profile defaults", code == 200 and body.get("id") == "alice",
         (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/me/profile",
                      {"display_name": "Alice A", "email": "alice@example.com"},
                      token=TOK_A)
    gate("B profile update", code == 200
         and body["profile"]["display_name"] == "Alice A"
         and body["profile"]["email"] == "alice@example.com", (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/me/profile",
                      {"email": "not-an-address"}, token=TOK_A)
    gate("B bad email is refused", code == 400, (code, body))
    for step, value in (("profile", "Alice A"), ("org", "acme"),
                        ("scope", "org")):
        code, body = call(PORT, "POST", "/v1/rebar/me/onboarding",
                          {"step": step, "value": value}, token=TOK_A)
    gate("B onboarding completes", code == 200 and body.get("complete") is True,
         (code, body))

    # -- C organisations ----------------------------------------------
    code, body = call(PORT, "POST", "/v1/rebar/orgs",
                      {"name": "Acme Corp"}, token=TOK_A)
    gate("C create names the owner", code == 200
         and body["org"]["id"] == "acme-corp"
         and body["org"]["owner"] == "alice", (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/me", token=TOK_A)
    gate("C me carries the person, profile and their organisations",
         code == 200 and body.get("user") == "alice"
         and body.get("profile", {}).get("id") == "alice"
         and [o["id"] for o in body.get("orgs") or []] == ["acme-corp"]
         and "org" not in body, (code, body))
    for old in ("/v1/rebar/org", "/v1/rebar/org/me"):
        code, body = call(PORT, "GET", old, token=TOK_A)
        gate("C the old dashboard path is not served: %s" % old,
             code == 404, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs", token=TOK_B)
    gate("C a non-member lists nothing", code == 200 and body["orgs"] == [],
         (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp", token=TOK_B)
    gate("C a non-member cannot read it", code == 403, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs?all=1", token=TOK_R)
    gate("C a platform admin lists all", code == 200
         and [o["id"] for o in body["orgs"]] == ["acme-corp"], (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs?all=1", token=TOK_A)
    gate("C all=1 is admin only", code == 403, (code, body))
    return body, code


def _c_organisations(body, code):

    # -- D membership and roles --------------------------------------
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/invites",
                      {"role": "member"}, token=TOK_A)
    code_inv = body.get("code") if isinstance(body, dict) else None
    gate("D owner mints an invite", code == 200 and bool(code_inv),
         (code, body))
    gate("D the invite answer carries id, code and expiry",
         isinstance(body, dict) and bool(body.get("id"))
         and bool(body.get("expires")), (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/invites/accept",
                      {"code": code_inv}, token=TOK_B)
    gate("D invite makes a member", code == 200 and body.get("role") == "member",
         (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/invites/accept",
                      {"code": code_inv}, token=TOK_B)
    gate("D an invite is single use", code == 410, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/invites",
                      {"role": "member"}, token=TOK_B)
    gate("D a member cannot invite", code == 403, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/members",
                      {"action": "role", "user": "bob", "role": "admin"},
                      token=TOK_A)
    gate("D owner makes an admin", code == 200, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/invites",
                      {"role": "viewer"}, token=TOK_B)
    code_view = body.get("code") if isinstance(body, dict) else None
    gate("D admin mints a viewer invite", code == 200 and bool(code_view),
         (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/invites/accept",
                      {"code": code_view}, token=TOK_C)
    gate("D viewer joins", code == 200 and body.get("role") == "viewer",
         (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/members",
                      token=TOK_C)
    gate("D member list has three roles", code == 200
         and {m["role"] for m in body["members"]}
         == {"owner", "admin", "viewer"}, (code, body))
    gate("D member rows carry the fields the dashboard reads",
         all({"user", "role", "joined"} <= set(row)
             for row in body["members"]), body)
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/members",
                      {"action": "add", "user": "dave", "role": "member"},
                      token=TOK_A)
    gate("D an admin adds a member by user", code == 200
         and body.get("member") == "dave", (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/members",
                      {"action": "remove", "user": "dave"}, token=TOK_A)
    gate("D an admin removes a member by user", code == 200
         and body.get("removed") == "dave", (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/invites",
                      {"action": "create", "role": "member"}, token=TOK_A)
    revoked = body.get("id") if isinstance(body, dict) else None
    revoked_code = body.get("code") if isinstance(body, dict) else None
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/invites",
                      token=TOK_A)
    gate("D invite rows are listed without their codes", code == 200
         and any(row.get("id") == revoked for row in body["invites"])
         and all("code" not in row and "code_hash" not in row
                 for row in body["invites"]), (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/invites",
                      {"action": "revoke", "id": revoked}, token=TOK_A)
    gate("D an admin revokes an invite", code == 200
         and body.get("revoked") == revoked, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/invites/accept",
                      {"code": revoked_code}, token=TOK_B)
    gate("D a revoked invite cannot be accepted", code == 410, (code, body))
    return body, code


def _d_membership_and_roles(code, body):

    # -- E settings and caps -----------------------------------------
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/settings",
                      token=TOK_C)
    gate("E defaults are 2k attention and 32k document",
         code == 200 and body["windows"]["attention"]["window"] == 2048
         and body["windows"]["document"]["window"] == 32768, (code, body))
    gate("E the window report names its choices and defaults",
         2048 in body["windows"]["attention"]["trained_profiles"]
         and isinstance(body["windows"]["document"].get("selectable"), list)
         and body["windows"]["document"]["selectable"]
         and isinstance(body.get("defaults"), dict)
         and "attention_window" in body["defaults"], body)
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/settings",
                      {"caps": {"doc_context_window": 65536,
                                "retrieval_k": 10}}, token=TOK_A)
    gate("E owner sets caps", code == 200, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/settings",
                      token=TOK_B)
    gate("E caps persist for another member",
         code == 200 and body["windows"]["document"]["window"] == 65536
         and body["caps"]["retrieval_k"]["value"] == 10, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/settings",
                      {"caps": {"doc_context_window": 99999999}},
                      token=TOK_A)
    gate("E an impossible cap is refused", code == 400, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/settings",
                      {"join_mode": "open"}, token=TOK_C)
    gate("E a viewer cannot change settings", code == 403, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/settings",
                      {"join_mode": "open"}, token=TOK_B)
    gate("E an admin can", code == 200 and body["join_mode"] == "open",
         (code, body))

    # -- H proxy identity --------------------------------------------
    code, body = call(PORT, "GET", "/v1/rebar/me", token=TOK_A, headers={
        "X-Rebar-User": "dave", "X-Rebar-Proxy-Token": PROXY})
    gate("H proxy assertion names the browser user",
         code == 200 and body.get("user") == "dave", (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/me", token=TOK_A, headers={
        "X-Rebar-User": "dave", "X-Rebar-Proxy-Token": "wrong"})
    gate("H without the shared secret the assertion is ignored",
         code == 200 and body.get("user") == "alice", (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/join",
                      {}, token=TOK_A, headers={
                          "X-Rebar-User": "dave",
                          "X-Rebar-Proxy-Token": PROXY})
    gate("H the asserted user joins the open org",
         code == 200 and body.get("user") == "dave", (code, body))
    return body, code


def _h_proxy_identity(code, body):

    # -- F/G shared scope and viewer --------------------------------
    if not FASTPATH:
        print("SKIP F/G/D-turn gates: no core-rs fastpath library")
    else:
        code, reply = chat("Remember that the office wifi is acme5",
                           org="acme-corp", token=TOK_B)
        gate("F an org turn writes in the shared workspace",
             code == 200, (code, content(reply)))
        code, reply = chat("What is the office wifi", token=TOK_A)
        gate("F the personal workspace does not see it",
             code == 200 and "acme5" not in content(reply),
             (code, content(reply)))
        code, reply = chat("What is the office wifi", org="acme-corp",
                           token=TOK_B)
        gate("F another member sees it in org scope",
             code == 200 and "acme5" in content(reply),
             (code, content(reply)))
        code, body = call(PORT, "GET", "/v1/rebar/records", token=TOK_C,
                          headers={"X-Rebar-Org": "acme-corp"})
        gate("G a viewer reads the shared records",
             code == 200 and "acme5" in json.dumps(body), (code, body))
        code, body = call(PORT, "GET", "/v1/rebar/records", token=TOK_A)
        gate("F personal records stay personal",
             code == 200 and "acme5" not in json.dumps(body), (code, body))
        code, reply = chat("hello", org="acme-corp", token=TOK_C)
        gate("G a viewer cannot run an org turn", code == 403,
             (code, content(reply)))
        code, reply = chat("hello", org="acme-corp", token=TOK_E)
        gate("F a non-member cannot run an org turn", code == 403,
             (code, content(reply)))
        code, body = call(PORT, "GET", "/v1/rebar/memory", token=TOK_E,
                          headers={"X-Rebar-Org": "acme-corp"})
        gate("F a non-member cannot read org memory", code == 403,
             (code, body))
        code, body = call(PORT, "GET", "/v1/rebar/memory", token=TOK_C,
                          headers={"X-Rebar-Org": "acme-corp"})
        gate("G a viewer may read org memory", code == 200, (code, body))

    # -- I secrets ---------------------------------------------------
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/secrets",
                      {"action": "set", "name": "OPENAI_API_KEY",
                       "value": "sk-org-super-secret"}, token=TOK_A)
    gate("I owner sets a secret", code == 200, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/secrets",
                      token=TOK_B)
    gate("I admin lists its name, never its value", code == 200
         and body["secrets"][0]["name"] == "OPENAI_API_KEY"
         and "sk-org-super-secret" not in json.dumps(body), (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/secrets",
                      token=TOK_C)
    gate("I a viewer cannot list secrets", code == 403, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/audit",
                      token=TOK_A)
    events = json.dumps(body)
    gate("L audit records the events without the secret",
         code == 200 and "org.create" in events and "invite.accept" in events
         and "member.role" in events and "org.settings" in events
         and "secret.set" in events and "sk-org-super-secret" not in events,
         (code, events[:400]))
    return body, code


def _i_secrets(code, body):

    # -- J quota -----------------------------------------------------
    code, body = call(PORT, "POST", "/v1/rebar/orgs",
                      {"name": "Globex"}, token=TOK_B)
    gate("J second organisation", code == 200, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/globex/settings",
                      {"quota": {"turns_per_min": 1}}, token=TOK_B)
    gate("J owner sets a turn budget", code == 200, (code, body))
    if FASTPATH:
        idem = {"X-Rebar-Org": "globex", "Idempotency-Key": "org-turn-1"}
        first, reply = call(
            PORT, "POST", "/v1/chat/completions",
            {"model": "rebar",
             "messages": [{"role": "user", "content": "hello"}]},
            token=TOK_B, headers=idem)
        replay, _ = call(
            PORT, "POST", "/v1/chat/completions",
            {"model": "rebar",
             "messages": [{"role": "user", "content": "hello"}]},
            token=TOK_B, headers=idem)
        third, reply = call(
            PORT, "POST", "/v1/chat/completions",
            {"model": "rebar",
             "messages": [{"role": "user", "content": "hello again"}]},
            token=TOK_B, headers={"X-Rebar-Org": "globex",
                                  "Idempotency-Key": "org-turn-2"})
        gate("J the organisation's turn budget is enforced, a replay is free",
             first == 200 and replay == 200 and third == 429,
             (first, replay, third, content(reply)))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/globex/settings",
                      {"quota": {"turns_per_min": 0}}, token=TOK_B)
    gate("J the budget can be lifted", code == 200, (code, body))
    if FASTPATH:
        code, reply = chat("What is the office wifi", org="globex",
                           token=TOK_B)
        gate("F the other organisation does not see acme's record",
             code == 200 and "acme5" not in content(reply),
             (code, content(reply)))

    # -- M wire contract and directory --------------------------------
    code, body = call(PORT, "GET", "/v1/rebar/records", token=TOK_C,
                      headers={"X-Rebar-Org": "acme-corp"})
    gate("M the scope header names the shared workspace",
         code == 200 and body.get("user") == "org-acme-corp", (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/records?scope=org",
                      token=TOK_C)
    gate("M a scope query is not the scope contract",
         code == 200 and body.get("user") == "carol", (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/capabilities", token=TOK_C,
                      headers={"X-Rebar-Org": "acme-corp"})
    gate("M capabilities are org-scoped too",
         code == 200 and isinstance(body.get("tools"), list), (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/capabilities", token=TOK_E,
                      headers={"X-Rebar-Org": "acme-corp"})
    gate("M a non-member cannot read org capabilities",
         code == 403, (code, body))
    code, body = call(PORT, "PATCH", "/v1/rebar/orgs/acme-corp/members",
                      token=TOK_A)
    gate("M a method the contract does not use is 405",
         code == 405, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/users")
    gate("M the directory needs a key", code == 401, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/users", token=TOK_A)
    gate("M the directory is platform-admin only", code == 403, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/users", token=TOK_R)
    rows = body.get("users") if isinstance(body, dict) else None
    gate("M an operator lists every account with its orgs", code == 200
         and isinstance(rows, list)
         and {"alice", "bob", "carol"} <= {row["id"] for row in rows}
         and all({"id", "name", "email", "role", "status", "orgs"} <= set(row)
                 for row in rows)
         and any(row["id"] == "alice" and row["role"] == "member"
                 and "acme-corp" in row["orgs"] for row in rows),
         (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/users", token=TOK_A)
    gate("M a member's own key does not open the directory",
         code == 403, (code, body))
    return body, code, rows


def _m_wire_contract_and_directory(code, body, rows):

    # -- N shared learning -------------------------------------------
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/learning",
                      token=TOK_C)
    gate("N a viewer may read the shared learning layer", code == 200
         and body.get("ok") is True
         and isinstance(body.get("entries"), list), (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/learning",
                      token=TOK_E)
    gate("N a non-member cannot read the shared learning layer",
         code == 403, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/learning",
                      {"action": "migrate"}, token=TOK_C)
    gate("N a viewer cannot backfill the layer", code == 403, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/learning",
                      {"action": "migrate"}, token=TOK_A)
    gate("N the owner backfills the layer", code == 200
         and body.get("ok") is True and body.get("migrated") == 0,
         (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/learning",
                      {"action": "drop-everything"}, token=TOK_A)
    gate("N an unknown learning action is refused", code == 400, (code, body))
    # -- N durable budgets and the offline outbox ---------------------
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/budget",
                      {"limits": {"llm_units": {"day": 2}}}, token=TOK_A)
    gate("N an admin sets a durable budget", code == 200 and body.get("ok"),
         (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/budget",
                      {"action": "reserve", "unit": "llm_units",
                       "request_id": "api-1"}, token=TOK_B)
    lease = body.get("lease") if isinstance(body, dict) else None
    gate("N a member reserves against it", code == 200 and bool(lease),
         (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/budget",
                      {"action": "reserve", "unit": "llm_units",
                       "request_id": "api-2"}, token=TOK_B)
    gate("N a second hold fits the same limit", code == 200, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/budget",
                      {"action": "reserve", "unit": "llm_units",
                       "request_id": "api-3"}, token=TOK_B)
    gate("N a third hold is refused with the remaining budget",
         code == 429 and body.get("code") == "budget_exceeded", (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/budget",
                      {"action": "commit", "lease": lease}, token=TOK_B)
    gate("N a hold commits into spend", code == 200
         and body.get("state") == "committed", (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/budget",
                      token=TOK_C)
    rows = body.get("rows") if isinstance(body, dict) else None
    gate("N the report is member-readable and names used and remaining",
         code == 200 and isinstance(rows, list)
         and any(row.get("unit") == "llm_units" and row.get("used") == 1
                 and row.get("remaining") == 0 for row in rows), (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/sync",
                      {"action": "configure", "origin": "api-home"},
                      token=TOK_A)
    gate("N configure names the tenant's home region", code == 200
         and body.get("origin") == "api-home", (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/sync",
                      {"action": "merge", "ops": [
                          {"op_id": "remote:1", "origin": "remote", "seq": 1,
                           "epoch": 0, "kind": "grant", "subject": "erin",
                           "role": "member"}]}, token=TOK_A)
    gate("N a remote grant merges", code == 200
         and len(body.get("applied") or []) == 1, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/sync",
                      {"action": "merge", "ops": [
                          {"op_id": "remote:2", "origin": "remote", "seq": 2,
                           "epoch": 9, "kind": "revoke", "subject": "alice"}]},
                      token=TOK_A)
    gate("N the owner cannot be revoked by a merge", code == 200
         and body.get("conflicts")
         and body["conflicts"][0]["reason"] == "protected", (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/sync", token=TOK_A)
    gate("N the sync report carries the origin, epoch and conflicts",
         code == 200 and body.get("origin") == "api-home"
         and body.get("open_conflicts") >= 1, (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp/sync", token=TOK_B)
    gate("N a member may read the sync state", code == 200, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp/sync",
                      {"action": "configure", "epoch": 1}, token=TOK_C)
    gate("N a viewer cannot configure sync", code == 403, (code, body))
    return body, code


def _n_durable_budgets_and_the_offline_outbox(code, body):

    # -- K lifecycle -------------------------------------------------
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp",
                      {"delete": True}, token=TOK_B)
    gate("K an admin is not the owner", code == 403, (code, body))
    code, body = call(PORT, "POST", "/v1/rebar/orgs/acme-corp",
                      {"delete": True}, token=TOK_A)
    gate("K the owner deletes", code == 200 and body.get("deleted") is True,
         (code, body))
    code, body = call(PORT, "GET", "/v1/rebar/orgs/acme-corp", token=TOK_B)
    gate("K it is gone for its members", code == 404, (code, body))

    model_api_gates()
    cli_gates(srv.root)

    print("ORG-API-%s (%d passed, %d failed)"
          % ("DONE" if not FAIL else "FAIL", PASS, FAIL))


def main():
    if not srv.wait_ready():
        tail = ""
        try:
            tail = open(srv.log_path, "rb").read()[-2000:].decode(
                "utf-8", "replace")
        except OSError:
            pass
        print("FAIL server did not start\n%s" % tail)
        return 1
    body, code = _call()
    body, code = _c_organisations(body, code)
    body, code = _d_membership_and_roles(code, body)
    body, code = _h_proxy_identity(code, body)
    body, code, rows = _i_secrets(code, body)
    body, code = _m_wire_contract_and_directory(code, body, rows)
    _n_durable_budgets_and_the_offline_outbox(code, body)
    return 0 if not FAIL else 1


try:
    rc = main()
finally:
    srv.stop()
sys.exit(rc)
