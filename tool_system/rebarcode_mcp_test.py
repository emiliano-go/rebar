#!/usr/bin/env python3
"""rebar-code MCP contract: the external server is the executor.

The code tools live in rebar-code and are served over MCP as code_status,
code_review, code_outline, code_explain, code_scaffold and code_generate.
This suite pins:

  A. the client contract (in process): tool-name mapping, schema-driven
     argument aliases, structured results, timeout, server refusal, and the
     local compatibility copy's explicit fallback/refusal;
  B. the gates through a real ToolCtl (one fresh subprocess per case, because
     the MCP server inherits the environment once): a configured fake server
     answers outline/review/explain; an unconfigured one falls back to the
     local copy with an honest note; the local copy can be refused; and
     code mode off disables the external call even when a server is
     configured.
  C. command recognition without the local copy: the grammar in core_py
     parses outline/explain/review/scaffold/generate while `rebar_code` is
     hidden by an import blocker, and the gate/fallback mixins still route
     those turns;
  D. worktree-aware server discovery: a linked worktree resolves the main
     checkout's sibling rebar-code, then its own parent's, while
     REBAR_CODE_HOME and REBAR_CODE_CMD keep precedence;
  E. bounded stderr capture: a chatty or crashing server keeps the newest
     context in a ring, caps a huge line, can spill to a capped file, and
     says what it dropped.

The fake server is tool_system/fixtures/fake_rebar_code.py. The real
rebar-code checkout is never required.

Run: python3 tool_system/rebarcode_mcp_test.py
Exit 0 = all gates pass.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TMP = tempfile.mkdtemp(prefix="rebar-code-mcp-",
                      dir=os.environ.get("TMPDIR") or "/var/tmp")
FAKE = os.path.join(HERE, "fixtures", "fake_rebar_code.py")
LOG = os.path.join(TMP, "calls.jsonl")
SAMPLE = os.path.join(TMP, "sample.py")
with open(SAMPLE, "w", encoding="utf-8") as _fh:
    _fh.write("import os\n\n\ndef greet(names=[]):\n"
              "    print('hello', names)\n    return os.getcwd()\n")

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:220]))
    if not cond:
        fails += 1


def calls():
    if not os.path.exists(LOG):
        return []
    with open(LOG, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ============================================================ child mode
def child(case):
    sys.path.insert(0, ROOT)
    sys.path.insert(0, HERE)
    import rebartools.tool_ctl as tool_ctl
    import rebar_api
    hide = os.environ.get("CASE_HIDE_REBAR_CODE") == "1"

    def hidden():
        try:
            import rebar_code  # noqa: F401
        except ImportError:
            return True
        return False

    hidden_before = hidden() if hide else None
    ctl = tool_ctl.ToolCtl(user="code-mcp", data=os.environ["CASE_DATA"])
    r = ctl.handle(os.environ["CASE_PROMPT"])
    print("CASE-RESULT " + json.dumps({
        "r": r, "hidden": hidden_before,
        "hidden_after": hidden() if hide else None,
        "text": rebar_api.render(r)}))


if len(sys.argv) > 2 and sys.argv[1] == "--case":
    child(sys.argv[2])
    sys.exit(0)


# ============================================================ A. client
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from core_py import rebar_code_client as rcc  # noqa: E402

_CODE = "REBAR_" + "CODE"
K_HOME, K_CMD, K_SERVER = (_CODE + "_HOME", _CODE + "_CMD",
                          _CODE + "_SERVER")
K_TIMEOUT, K_LOCAL = _CODE + "_TIMEOUT", _CODE + "_LOCAL"
K_STDERR_LINES = _CODE + "_STDERR_LINES"
K_STDERR_TAIL = _CODE + "_STDERR_TAIL"
K_STDERR_LOG = _CODE + "_STDERR_LOG"
K_STDERR_LOG_MAX = _CODE + "_STDERR_LOG_MAX"
ENV_KEYS = (K_HOME, K_CMD, K_SERVER, K_TIMEOUT, K_LOCAL, K_STDERR_LINES,
            K_STDERR_TAIL, K_STDERR_LOG, K_STDERR_LOG_MAX,
            "FAKE_CODE_LOG", "FAKE_CODE_SLEEP",
            "FAKE_CODE_FAIL", "FAKE_CODE_STRUCTURED", "FAKE_CODE_STDERR",
            "FAKE_CODE_STDERR_LONG", "FAKE_CODE_STDERR_TEXT",
            "FAKE_CODE_EXIT", "CASE_HIDE_REBAR_CODE")
_SAVED_ENV = {k: os.environ.get(k) for k in ENV_KEYS}


def set_env(**kw):
    for key in ENV_KEYS:
        os.environ.pop(key, None)
    for key, value in kw.items():
        if value is not None:
            os.environ[key] = str(value)
    rcc.reset()


def no_server():
    empty = os.path.join(TMP, "empty-home")
    os.makedirs(empty, exist_ok=True)
    return {K_HOME: empty, K_CMD: "", K_SERVER: ""}


def crashing_client(**env):
    """Start the fake server with env, let it crash, return (client, error)."""
    set_env(**env)
    client = rcc.Client(cmd=[sys.executable, FAKE])
    err = None
    try:
        client.request("tools/list", {})
    except rcc.RebarCodeError as e:
        err = e
    finally:
        client.close()
    return client, err


try:
    # A1: a configured server answers, and the local copy is not consulted
    set_env(**{K_CMD: "%s %s" % (sys.executable, FAKE),
               "FAKE_CODE_LOG": LOG})
    called = []
    out = rcc.code_mode("outline", "outline x.py", path="/x/x.py",
                        local=lambda: called.append(1) or {"status": "done"})
    gate("A1 external server answers outline",
         out.get("status") == "done" and "FAKE-REBAR-CODE outline" in
         (out.get("markdown") or ""), out)
    gate("A1 external answer is marked as rebar-code",
         out.get("answer_source") == "rebar-code", out.get("answer_source"))
    gate("A1 local copy is not consulted", not called, called)
    gate("A1 tool name is code_outline",
         [c["tool"] for c in calls() if c["tool"] != "__start__"]
         == ["code_outline"], calls())

    # A2: arguments follow the server's schema names, not rebar's
    out = rcc.answer("explain", text="explain this code",
                     code="def add(a, b): return a + b")
    last = [c for c in calls() if c["tool"] != "__start__"][-1]
    gate("A2 code goes to the schema's 'snippet' field",
         last.get("arguments", {}).get("snippet") ==
         "def add(a, b): return a + b", last)
    gate("A2 explain renders the external Markdown",
         "FAKE-REBAR-CODE explain" in (out.get("markdown") or ""), out)
    gate("A2b two calls share one persistent server session",
         len([c for c in calls() if c["tool"] == "__start__"]) == 1, calls())

    # A2c: scaffold names the tree its template lives in. The server resolves
    # template names under its own repository otherwise, and an archive in a
    # worktree (or anywhere outside that repository) then matches nothing.
    rcc.answer("scaffold", text="scaffold app from tpl renaming a to b",
               files=["/tree/tpl/a.py"], template_root="/tree")
    last = [c for c in calls() if c["tool"] == "code_scaffold"][-1]
    gate("A2c scaffold carries template_root",
         last.get("arguments", {}).get("template_root") == "/tree", last)

    # A2d: local_only keeps the compatible executor for a turn shape the
    # external server does not implement. code_generate discovers shapes in a
    # tree; it does not stamp one template file with a rename map, so an
    # external call would answer another task (the fallback uses this for
    # generate turns, and registry_test pins the turn itself).
    called = []
    out = rcc.code_mode(
        "generate", "generate x from tpl.py renaming a to b",
        files=["/tree/tpl.py"], local_only=True,
        local=lambda: called.append(1) or {"status": "done",
                                           "answer_source": "local"})
    gate("A2d local_only uses the compatible executor",
         out is not None and out.get("answer_source") == "local" and called,
         out)
    gate("A2d local_only makes no code_generate call",
         not [c for c in calls() if c["tool"] == "code_generate"], calls())

    # A2e: target resolution. A relative target means "in the loaded
    # archive", so it resolves under the root the caller names; an absolute
    # one is preserved; one that climbs out of the root is refused, uncalled.
    reviews = lambda: [c for c in calls() if c["tool"] == "code_review"]
    before = len(reviews())
    rcc.answer("review", text="review x.py", path="x.py", root="/tree")
    gate("A2e a relative target resolves under the archive root",
         reviews()[-1]["arguments"].get("file") == "/tree/x.py", reviews()[-1])
    rcc.answer("review", text="review /abs/x.py", path="/abs/x.py",
               root="/tree")
    gate("A2e an absolute target is preserved",
         reviews()[-1]["arguments"].get("file") == "/abs/x.py", reviews()[-1])
    out = rcc.answer("review", text="review ../etc/passwd",
                     path="../etc/passwd", root="/tree")
    gate("A2e a target outside the archive is refused",
         out.get("status") == "abstain"
         and "outside the loaded archive" in (out.get("detail") or "")
         and len(reviews()) == before + 2, out)

    # A2f: the server's mode is a string enum; rebar's security flag is a bool
    args = rcc.build_arguments({"properties": {"mode": {"type": "string"}}},
                               {"security": True})
    gate("A2f security maps to the server's mode enum",
         args == {"mode": "security"}, args)

    # A2g: an external "I could not do this" is an abstain, not a done
    na = rcc.shape_answer("review", {"status": "na", "reason": "no_target",
                                     "detail": "no file or directory"})
    gate("A2g an external na becomes an abstain",
         na.get("status") == "abstain"
         and "no file or directory" in (na.get("detail") or ""), na)

    # A3: structuredContent becomes the existing answer shape
    set_env(**{K_CMD: "%s %s" % (sys.executable, FAKE),
               "FAKE_CODE_LOG": LOG, "FAKE_CODE_STRUCTURED": "2"})
    out = rcc.answer("review", text="review %s" % SAMPLE, path=SAMPLE)
    gate("A3 structured review keeps its findings",
         out.get("tool") == "review" and len(out.get("findings") or []) == 1
         and out["findings"][0]["code"] == "fake-rule", out)

    # A4: a silent server times out honestly instead of hanging
    set_env(**{K_CMD: "%s %s" % (sys.executable, FAKE),
               "FAKE_CODE_SLEEP": "5", K_TIMEOUT: "0.5"})
    t0 = time.monotonic()
    try:
        rcc.answer("outline", text="outline x.py", path="/x/x.py")
        err = None
    except rcc.RebarCodeError as e:
        err = e
    took = time.monotonic() - t0
    gate("A4 a silent server times out", err is not None
         and "did not answer" in str(err), err)
    gate("A4 the timeout is bounded", took < 3.0, "%.2fs" % took)

    # A5: a server refusal is an error, not a made-up answer
    set_env(**{K_CMD: "%s %s" % (sys.executable, FAKE),
               "FAKE_CODE_FAIL": "code_outline"})
    try:
        rcc.answer("outline", text="outline x.py", path="/x/x.py")
        err = None
    except rcc.RebarCodeError as e:
        err = e
    gate("A5 a refusal surfaces as RebarCodeError", err is not None
         and "refused code_outline" in str(err), err)

    # A6: no server -> the explicit local compatibility copy, marked
    set_env(**no_server())
    gate("A6 no server is reported unavailable",
         rcc.server_available() is False, rcc.server_command())
    out = rcc.code_mode("review", "review x.py",
                        local=lambda: {"status": "done", "tool": "review"})
    gate("A6 local fallback answers and is marked",
         out.get("answer_source") == "local" and out.get("tool") == "review",
         out)

    # A7: the local copy can be refused instead of quietly downgrading
    set_env(**dict(no_server(), **{K_LOCAL: "0"}))
    called = []
    out = rcc.code_mode("review", "review x.py",
                        local=lambda: called.append(1) or {"status": "done"})
    gate("A7 local fallback can be refused",
         out.get("status") == "abstain" and not called
         and (K_LOCAL + "=0") in (out.get("detail") or ""), out)

    # A8: nothing local and nothing external -> the caller falls through
    set_env(**no_server())
    gate("A8 no local handler means no answer",
         rcc.code_mode("review", "review x.py") is None)

    # A9: the home setting finds codegen/serve
    home = os.path.join(TMP, "code-home")
    os.makedirs(os.path.join(home, "codegen"), exist_ok=True)
    serve = os.path.join(home, "codegen", "serve")
    with open(serve, "w", encoding="utf-8") as fh:
        fh.write("#!/usr/bin/env python3\nprint('serve')\n")
    os.chmod(serve, 0o755)
    set_env(**{K_HOME: home})
    gate("A9 the home setting resolves codegen/serve",
         rcc.server_available()
         and rcc.server_command() == [sys.executable, serve],
         rcc.server_command())

    # A10: an explicitly configured but missing server is unavailable
    set_env(**{K_SERVER: os.path.join(TMP, "missing", "serve.py")})
    gate("A10 a missing server file is not available",
         rcc.server_available() is False, rcc.server_command())

    # A11: stderr is a bounded ring, and the error says what it dropped
    client, err = crashing_client(**{
        "FAKE_CODE_STDERR": 5000, "FAKE_CODE_EXIT": 3,
        K_STDERR_LINES: 50, K_STDERR_TAIL: 5})
    cap = client._stderr
    gate("A11 the stderr ring is bounded",
         cap is not None and len(cap.lines) == 50 and cap.seen == 5000,
         (len(cap.lines) if cap else None, cap.seen if cap else None))
    gate("A11 the newest stderr survives in the error",
         err is not None and "fake stderr 04999" in str(err), err)
    gate("A11 the error says how much was not shown",
         err is not None and "earlier stderr line(s) not shown" in str(err),
         err)
    gate("A11 the oldest stderr is not kept",
         err is not None and "fake stderr 00000" not in str(err), err)

    # A12: an optional spill file keeps early context, capped
    spill = os.path.join(TMP, "stderr-spill.log")
    client, err = crashing_client(**{
        "FAKE_CODE_STDERR": 500, "FAKE_CODE_EXIT": 3,
        K_STDERR_LOG: spill, K_STDERR_LOG_MAX: 2000})
    with open(spill, encoding="utf-8") as fh:
        spilled = fh.read()
    gate("A12 the spill file keeps early stderr",
         "fake stderr 00000" in spilled, spilled[:80])
    gate("A12 the spill file is capped",
         0 < len(spilled.encode("utf-8")) <= 2000,
         len(spilled.encode("utf-8")))
    gate("A12 the error names the spill file",
         err is not None and spill in str(err), err)
    gate("A12 the error says the spill was capped",
         err is not None and "capped at 2000 bytes" in str(err), err)

    # A13: one huge stderr line is capped instead of held whole
    client, err = crashing_client(**{
        "FAKE_CODE_STDERR_LONG": 200000, "FAKE_CODE_EXIT": 3})
    cap = client._stderr
    kept = list(cap.lines)[-1] if cap is not None and cap.lines else ""
    gate("A13 a huge stderr line is capped",
         0 < len(kept) <= rcc.STDERR_LINE_MAX + 64
         and "line capped" in kept, len(kept))

    # A14: the default ring keeps far more than the old 40 lines
    client, err = crashing_client(**{
        "FAKE_CODE_STDERR": 100, "FAKE_CODE_EXIT": 3})
    cap = client._stderr
    gate("A14 the default ring keeps every one of 100 lines",
         cap is not None and cap.limit == rcc.DEFAULT_STDERR_LINES
         and len(cap.lines) == 100,
         (cap.limit if cap else None, len(cap.lines) if cap else None))
finally:
    rcc.reset()
    for key, value in _SAVED_ENV.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


# ====================================================== B. gates end to end
_HIDE_SITECUSTOMIZE = '''\
"""Block the local code-handler copy, as if it had been deleted."""
import sys


class _HideRebarCode:
    def find_spec(self, name, path=None, target=None):
        if name == "rebar_code" or name.startswith("rebar_code."):
            raise ModuleNotFoundError(
                "No module named %r (hidden by the test)" % name)
        return None


sys.meta_path.insert(0, _HideRebarCode())
'''


def run_case(case, prompt, env_extra):
    if os.path.exists(LOG):
        os.remove(LOG)
    data = os.path.join(TMP, "data-" + case)
    os.makedirs(data, exist_ok=True)
    env = os.environ.copy()
    for key in ENV_KEYS + (_CODE,):
        env.pop(key, None)
    env.update({"REBAR_TOTEM": "0", "REBAR_DATA_ROOT": data,
                "CASE_DATA": data, "CASE_PROMPT": prompt,
                "FAKE_CODE_LOG": LOG})
    env.update({k: str(v) for k, v in env_extra.items()})
    if env_extra.get("CASE_HIDE_REBAR_CODE"):
        hide = os.path.join(TMP, "hide-rebar-code")
        os.makedirs(hide, exist_ok=True)
        with open(os.path.join(hide, "sitecustomize.py"), "w",
                  encoding="utf-8") as fh:
            fh.write(_HIDE_SITECUSTOMIZE)
        env["PYTHONPATH"] = (hide + os.pathsep
                             + (env.get("PYTHONPATH") or ""))
    p = subprocess.run([sys.executable, os.path.abspath(__file__),
                        "--case", case], env=env, capture_output=True,
                       text=True, timeout=300)
    line = [ln for ln in (p.stdout or "").splitlines()
            if ln.startswith("CASE-RESULT ")]
    if not line:
        return None, (p.stdout or "") + (p.stderr or "")
    return json.loads(line[-1][len("CASE-RESULT "):]), p.stderr


FAKE_ENV = {K_CMD: "%s %s" % (sys.executable, FAKE)}

got, err = run_case("external-outline", "outline %s" % SAMPLE, FAKE_ENV)
gate("B1 outline is executed by the external server",
     got is not None and "FAKE-REBAR-CODE outline" in got["text"],
     (got or {}).get("text") or err[-300:])
gate("B2 the external outline call carried the path",
     [c["tool"] for c in calls() if c["tool"] != "__start__"]
     == ["code_outline"]
     and [c for c in calls() if c["tool"] == "code_outline"][0]
     ["arguments"].get("path") == SAMPLE, calls())

got, err = run_case("external-review", "review %s" % SAMPLE, FAKE_ENV)
gate("B3 review is executed by the external server",
     got is not None and "FAKE-REBAR-CODE review" in got["text"],
     (got or {}).get("text") or err[-300:])
gate("B3 the external review keeps a reviewed header",
     got is not None and "Reviewed %s" % SAMPLE in got["text"],
     (got or {}).get("text") or err[-300:])

got, err = run_case("external-explain",
                    "explain this python code: def add(a, b): return a + b",
                    FAKE_ENV)
gate("B4 an inline snippet explain reaches code_explain",
     got is not None and "FAKE-REBAR-CODE explain" in got["text"],
     (got or {}).get("text") or err[-300:])

got, err = run_case("local-review", "review %s" % SAMPLE, no_server())
gate("B5 without a server the local copy answers",
     got is not None and "Reviewed %s" % SAMPLE in got["text"],
     (got or {}).get("text") or err[-300:])
gate("B5 the downgrade is stated, not hidden",
     got is not None and "local compatibility copy" in got["text"],
     (got or {}).get("text"))

got, err = run_case("local-refused", "review %s" % SAMPLE,
                    dict(no_server(), **{K_LOCAL: "0"}))
gate("B6 the local copy can be refused honestly",
     got is not None and got["r"].get("status") == "abstain"
     and (K_LOCAL + "=0") in (got["r"].get("detail") or ""),
     (got or {}).get("r") or err[-300:])

got, err = run_case("disabled", "review %s" % SAMPLE,
                    dict(FAKE_ENV, **{_CODE: "0"}))
gate("B7 code mode off disables the external call",
     got is not None and "FAKE-REBAR-CODE" not in got["text"],
     (got or {}).get("text") or err[-300:])
gate("B7 the disabled turn never called the external server",
     [c for c in calls() if c["tool"] != "__start__"] == [], calls())

HIDDEN = {"CASE_HIDE_REBAR_CODE": "1"}

got, err = run_case("hidden-outline", "outline %s" % SAMPLE,
                    dict(FAKE_ENV, **HIDDEN))
gate("B8 outline is detected with rebar_code hidden",
     got is not None and "FAKE-REBAR-CODE outline" in got["text"],
     (got or {}).get("text") or err[-300:])
gate("B8 the child really hid rebar_code",
     got is not None and got.get("hidden") is True
     and got.get("hidden_after") is True,
     "%s/%s" % ((got or {}).get("hidden"),
                (got or {}).get("hidden_after")))
gate("B8 the hidden run called code_outline externally",
     [c["tool"] for c in calls() if c["tool"] != "__start__"]
     == ["code_outline"], calls())

got, err = run_case("hidden-review", "review %s" % SAMPLE,
                    dict(FAKE_ENV, **HIDDEN))
gate("B9 review is detected with rebar_code hidden",
     got is not None and "FAKE-REBAR-CODE review" in got["text"],
     (got or {}).get("text") or err[-300:])
gate("B9 the hidden review ran externally, not locally",
     [c["tool"] for c in calls() if c["tool"] != "__start__"]
     == ["code_review"], calls())

got, err = run_case("crash-render", "review %s" % SAMPLE,
                    dict(FAKE_ENV, FAKE_CODE_STDERR="30",
                         FAKE_CODE_STDERR_TEXT=(
                             "Traceback (most recent call last): "
                             "fake server crashed"),
                         FAKE_CODE_EXIT="3",
                         K_STDERR_LINES="40", K_STDERR_TAIL="10"))
gate("B10 a crashed server's stderr reaches the answer",
     got is not None and "fake server crashed" in got["text"],
     (got or {}).get("text") or err[-500:])
gate("B10 the rendered answer says what was dropped",
     got is not None and "earlier stderr line(s) not shown" in got["text"],
     (got or {}).get("text") or err[-500:])

# ================================== C. grammar without the local copy
class _HideRebarCode:
    """Make 'import rebar_code' fail, as a deleted module would."""

    def find_spec(self, name, path=None, target=None):
        if name == "rebar_code" or name.startswith("rebar_code."):
            raise ModuleNotFoundError(
                "No module named %r (hidden by the test)" % name)
        return None


_hide = _HideRebarCode()
sys.meta_path.insert(0, _hide)
try:
    from core_py import code_commands as cc
    import core_py.fallback as fallback_mod
    import core_py.handle_gates as gates_mod

    oc = cc.outline_command("outline a.py")
    gate("C1 outline parses with rebar_code hidden",
         oc is not None and oc["kind"] == "outline"
         and oc["target"] == "a.py" and oc["path"] == "a.py", oc)
    oc = cc.outline_command("explain this python code: def f(): return 1")
    gate("C1 explain parses its snippet with rebar_code hidden",
         oc is not None and oc["kind"] == "explain"
         and oc["payload"] == "def f(): return 1", oc)
    rv = cc.review_command("review a.py for security")
    gate("C1 review parses with rebar_code hidden",
         rv is not None and rv["path"] == "a.py" and rv["security"], rv)
    gate("C1 scaffold/generate parse with rebar_code hidden",
         cc.scaffold_command("scaffold app from tpl") is not None
         and cc.generate_command("generate x.py from tpl.py") is not None)

    seen = []

    class _Stub(gates_mod.HandleGatesMixin, fallback_mod.FallbackMixin):
        docs = {"files": []}
        tools = {}

        def _docs_reload(self):
            pass

        def _code_mode(self, kind, text, **kw):
            seen.append(kind)
            return {"status": "done"}

    stub = _Stub()
    for turn in ("outline a.py", "review a.py"):
        stub._handle_models_b(turn, turn, turn)
    for turn in ("scaffold app from tpl", "generate x.py from tpl.py"):
        stub._handle_models_a(turn, turn, turn)
    gate("C2 the gates recognise outline and review without rebar_code",
         seen[:2] == ["outline", "review"], seen)
    gate("C2 the fallback recognises scaffold and generate without rebar_code",
         seen[2:] == ["scaffold", "generate"], seen)
    gate("C2 nothing imported the hidden module",
         "rebar_code" not in sys.modules,
         [m for m in sys.modules if m.startswith("rebar_code")])
finally:
    sys.meta_path.remove(_hide)

# ================================== D. worktree-aware discovery
def _git(*args, cwd):
    proc = subprocess.run(["git"] + list(args), cwd=cwd,
                          capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError("git %s: %s" % (" ".join(args), proc.stderr))
    return proc.stdout


_main = os.path.join(TMP, "main-checkout")
os.makedirs(_main, exist_ok=True)
_git("init", "-q", cwd=_main)
with open(os.path.join(_main, "seed.txt"), "w", encoding="utf-8") as fh:
    fh.write("seed\n")
_git("add", "seed.txt", cwd=_main)
_git("-c", "user.email=test@example.com", "-c", "user.name=test",
     "commit", "-qm", "seed", cwd=_main)
_linked = os.path.join(TMP, "worktrees", "linked")
_git("worktree", "add", "-q", "-b", "wt", _linked, cwd=_main)
_sib = os.path.join(TMP, "rebar-code")
os.makedirs(os.path.join(_sib, "codegen"), exist_ok=True)
gate("D1 a linked worktree resolves the main worktree",
     os.path.realpath(rcc._git_main_worktree(_linked))
     == os.path.realpath(_main), rcc._git_main_worktree(_linked))
gate("D2 discovery prefers the main checkout's sibling",
     rcc.discover_home(_linked) == _sib, rcc.discover_home(_linked))
gate("D2 discovery from the main checkout is the same sibling",
     rcc.discover_home(_main) == _sib, rcc.discover_home(_main))
os.rename(_sib, _sib + "-away")
_own = os.path.join(TMP, "worktrees", "rebar-code")
os.makedirs(_own, exist_ok=True)
gate("D3 with no main sibling, the checkout parent's sibling is used",
     rcc.discover_home(_linked) == _own, rcc.discover_home(_linked))
os.environ[K_HOME] = _sib + "-away"
gate("D4 REBAR_CODE_HOME still wins over discovery",
     rcc.rebar_code_home() == os.path.abspath(_sib + "-away"),
     rcc.rebar_code_home())
os.environ[K_CMD] = "%s %s" % (sys.executable, FAKE)
gate("D4 REBAR_CODE_CMD still wins over everything",
     rcc.server_command() == [sys.executable, FAKE], rcc.server_command())
for _key in (K_HOME, K_CMD):
    if _SAVED_ENV.get(_key) is None:
        os.environ.pop(_key, None)
    else:
        os.environ[_key] = _SAVED_ENV[_key]

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
