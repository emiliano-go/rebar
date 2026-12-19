#!/usr/bin/env python3
"""code_grounding_mcp_test: grounded code commands through the real MCP path.

The unit suite pins the parsers; this one pins the wire. A typo'd sentence
must still reach the external rebar-code tool, with the canonical command
(and the resolved path) in the call arguments - not with the typo, which the
server's own grammar would refuse.

Cases, one fresh child process each (the MCP server inherits the environment
once):

  E1  outline: a transposed verb still calls code_outline with the target
  E2  review: a synonym + typo'd verb still calls code_review with the file
  E3  generate/scaffold: the canonical instruction (rename pairs included)
      is what code_mode sends
  E4  a general request ("review my meeting notes") never calls the code
      server
  E5  the real rebar-code checkout, when present: a typo'd outline is answered
      by the real code_outline tool over MCP (skipped when it is absent)

The fake server is tool_system/fixtures/fake_rebar_code.py. Run:
  python3 tool_system/code_grounding_mcp_test.py
Exit 0 = all gates pass (or skipped for E5 with no checkout).
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TMP = tempfile.mkdtemp(prefix="rebar-code-grounding-",
                      dir=os.environ.get("TMPDIR") or "/var/tmp")
FAKE = os.path.join(HERE, "fixtures", "fake_rebar_code.py")
LOG = os.path.join(TMP, "calls.jsonl")
SAMPLE = os.path.join(TMP, "sample.py")
with open(SAMPLE, "w", encoding="utf-8") as _fh:
    _fh.write("import os\n\n\nclass Greeter:\n    def hi(self):\n"
              "        return os.getcwd()\n")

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

    ctl = tool_ctl.ToolCtl(user="code-grounding", data=os.environ["CASE_DATA"])
    r = ctl.handle(os.environ["CASE_PROMPT"])
    print("CASE-RESULT " + json.dumps({"r": r, "text": rebar_api.render(r)}))


if len(sys.argv) > 2 and sys.argv[1] == "--case":
    child(sys.argv[2])
    sys.exit(0)


# ============================================================ runner
ENV_KEYS = ("REBAR_CODE", "REBAR_CODE_HOME", "REBAR_CODE_CMD",
            "REBAR_CODE_SERVER", "REBAR_CODE_LOCAL", "REBAR_CODE_TIMEOUT",
            "FAKE_CODE_LOG")


def run_case(case, prompt, env_extra):
    if os.path.exists(LOG):
        os.remove(LOG)
    data = os.path.join(TMP, "data-" + case)
    os.makedirs(data, exist_ok=True)
    env = os.environ.copy()
    for key in ENV_KEYS:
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


FAKE_ENV = {"REBAR_CODE_CMD": "%s %s" % (sys.executable, FAKE)}

got, err = run_case("typo-outline", "outlnie " + SAMPLE, FAKE_ENV)
gate("E1 a transposed verb still reaches the code lane",
     got is not None and "FAKE-REBAR-CODE outline" in got["text"],
     (got or {}).get("text") or err[-300:])
gate("E1 the outline call carries the target",
     [c["tool"] for c in calls() if c["tool"] != "__start__"]
     == ["code_outline"]
     and [c for c in calls() if c["tool"] == "code_outline"][0]
     ["arguments"].get("path") == SAMPLE, calls())

got, err = run_case("typo-review", "chek " + SAMPLE, FAKE_ENV)
gate("E2 a synonym + typo still reaches review",
     got is not None and "FAKE-REBAR-CODE review" in got["text"],
     (got or {}).get("text") or err[-300:])
gate("E2 the review call carries the file",
     [c["tool"] for c in calls() if c["tool"] != "__start__"]
     == ["code_review"]
     and [c for c in calls() if c["tool"] == "code_review"][0]
     ["arguments"].get("file") == SAMPLE, calls())

got, err = run_case("general", "review my meeting notes", FAKE_ENV)
gate("E4 a general request never calls the code server",
     not [c for c in calls() if c["tool"] != "__start__"], calls())

# E3: the canonical instruction is what the MCP tool receives. This is the
# value the scaffold engine parses, so a typo left in it would be a silent
# wrong template rather than a visible refusal.
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from core_py import code_ground as cg  # noqa: E402
from core_py import rebar_code_client as rcc  # noqa: E402

_saved = {k: os.environ.get(k) for k in ENV_KEYS}
try:
    os.environ.pop("REBAR_CODE_HOME", None)
    os.environ.pop("REBAR_CODE_SERVER", None)
    os.environ["REBAR_CODE_CMD"] = "%s %s" % (sys.executable, FAKE)
    os.environ["FAKE_CODE_LOG"] = LOG
    rcc.reset()
    if os.path.exists(LOG):
        os.remove(LOG)
    instruction = "scaffold ledger from src/roles.py renaming handler to policy"
    rcc.code_mode("scaffold", instruction, files=["src/roles.py"],
                  template_root=TMP)
    sent = [c for c in calls() if c["tool"] == "code_scaffold"]
    gate("E3 code_scaffold receives the canonical instruction",
         len(sent) == 1
         and sent[0]["arguments"].get("prompt") == instruction, sent)
finally:
    rcc.reset()
    for key, value in _saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value

# E5: the real checkout, when it is there. This is the same turn shape as E1
# against the real tool instead of the fake one.
REAL_HOME = os.environ.get("REBAR_CODE_REAL_HOME") or \
    "/home/eclipse/Documents/GitHub/rebar-code"
if os.path.isfile(os.path.join(REAL_HOME, "codegen", "serve")):
    got, err = run_case("real-outline", "outlnie " + SAMPLE,
                        {"REBAR_CODE_HOME": REAL_HOME})
    gate("E5 the real rebar-code answers a typo'd outline",
         got is not None and got["r"].get("status") == "done"
         and "FAKE-REBAR-CODE" not in got["text"]
         and "Greeter" in got["text"],
         (got or {}).get("text") or err[-500:])
else:
    print("SKIP E5 no rebar-code checkout at %s" % REAL_HOME)

print("%d gate(s) failed" % fails)
sys.exit(1 if fails else 0)
