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
    ctl = tool_ctl.ToolCtl(user="code-mcp", data=os.environ["CASE_DATA"])
    r = ctl.handle(os.environ["CASE_PROMPT"])
    print("CASE-RESULT " + json.dumps({"r": r,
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
ENV_KEYS = (K_HOME, K_CMD, K_SERVER, K_TIMEOUT, K_LOCAL,
            "FAKE_CODE_LOG", "FAKE_CODE_SLEEP",
            "FAKE_CODE_FAIL", "FAKE_CODE_STRUCTURED")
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
finally:
    rcc.reset()
    for key, value in _SAVED_ENV.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


# ====================================================== B. gates end to end
def run_case(case, prompt, env_extra):
    if os.path.exists(LOG):
        os.remove(LOG)
    data = os.path.join(TMP, "data-" + case)
    os.makedirs(data, exist_ok=True)
    env = os.environ.copy()
    for key in ENV_KEYS[:5] + (_CODE,):
        env.pop(key, None)
    env.update({"REBAR_TOTEM": "0", "REBAR_DATA_ROOT": data,
                "CASE_DATA": data, "CASE_PROMPT": prompt,
                "FAKE_CODE_LOG": LOG})
    env.update({k: str(v) for k, v in env_extra.items()})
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

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
