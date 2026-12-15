"""Gate tests for the opt-in learned semantic fallback in _handle_route.

The fallback is off unless REBAR_SEMANTIC_FALLBACK=1 and is consulted only
where the keyword router, the owner correction and the personal-statement
route all abstained. Run:
  .venv/bin/python tool_system/semantic_fallback_test.py
"""
import json
import os
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("REBAR_TOTEM", "0")
os.environ.setdefault("REBAR_DECODER", "0")

FAILED = []


def gate(name, ok, detail=None):
    if ok:
        print("-OK %s" % name)
    else:
        print("-FAILED %s: %r" % (name, detail))
        FAILED.append(name)


from rebartools import tool_ctl  # noqa: E402
import organ.semantic_route as sr  # noqa: E402


def new_ctl():
    return tool_ctl.ToolCtl(user="sem_fb", data=tempfile.mkdtemp(prefix="sem_fb_"))


class FakeSemantic:
    """Patch organ.semantic_route.available/route for one block."""

    def __init__(self, result=None, exc=None, available=True):
        self.result = result
        self.exc = exc
        self.available_ = available
        self.calls = 0

    def __enter__(self):
        self._avail = sr.available
        self._route = sr.route

        def avail():
            return self.available_

        def route(text, tools=None):
            self.calls += 1
            if self.exc is not None:
                raise self.exc
            return self.result(text) if callable(self.result) else self.result

        sr.available = avail
        sr.route = route
        return self

    def __exit__(self, *args):
        sr.available = self._avail
        sr.route = self._route
        return False


def set_flag(on):
    if on:
        os.environ["REBAR_SEMANTIC_FALLBACK"] = "1"
    else:
        os.environ.pop("REBAR_SEMANTIC_FALLBACK", None)


# ---- 1. flag off: no import, no call, unchanged no_tool -------------------
code = (
    "import os, sys, tempfile\n"
    "sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
    "os.environ['REBAR_TOTEM']='0'; os.environ['REBAR_DECODER']='0'\n"
    "os.environ.pop('REBAR_SEMANTIC_FALLBACK', None)\n"
    "from rebartools import tool_ctl\n"
    "ctl = tool_ctl.ToolCtl(user='t', data=tempfile.mkdtemp())\n"
    "ctl.handle('the sky is blue')\n"
    "print('imported', 'organ.semantic_route' in sys.modules)\n"
) % (ROOT, HERE)
out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                     capture_output=True, text=True, timeout=120)
gate("flag off: organ.semantic_route is not imported",
     out.returncode == 0 and "imported False" in out.stdout,
     (out.returncode, out.stdout, out.stderr[-200:]))

set_flag(False)
ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(result={"tool": "shopping", "action": "create"}) as fake:
    resp = ctl.handle("the sky is blue")
gate("flag off: semantic route not called and no_tool unchanged",
     fake.calls == 0 and resp.get("status") == "abstain"
     and resp.get("reason") == "no_tool", (fake.calls, resp))

# ---- 2. keyword hit wins over a high-confidence semantic hit -------------
set_flag(True)
ctl = new_ctl()
with FakeSemantic(result={"tool": "expenses", "action": "query"}) as fake:
    resp = ctl.handle("add milk to my shopping list")
gate("keyword hit wins even when semantic has a result",
     fake.calls == 0 and resp.get("status") == "done"
     and resp.get("tool") == "shopping" and resp.get("action") == "create",
     (fake.calls, resp))

# ---- 3. keyword abstain + semantic hit adopts tool and action ------------
ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(result={"tool": "shopping", "action": "create",
                          "confidence": 0.9, "margin": 0.8}) as fake:
    resp = ctl.handle("add milk to my shopping list")
gate("keyword abstain + semantic hit adopts tool and action",
     fake.calls == 1 and resp.get("status") == "done"
     and resp.get("tool") == "shopping" and resp.get("action") == "create"
     and "milk" in json.dumps(resp), (fake.calls, resp))

# ---- 4. learned action is used even when the rule verb disagrees ---------
ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(result={"tool": "shopping", "action": "query",
                          "confidence": 0.9, "margin": 0.8}):
    resp = ctl.handle("add milk to my shopping list")
state = getattr(ctl, "_route_state", (None, None, None))
gate("learned action overrides the rule verb",
     state[2] == "query" and resp.get("action") != "create"
     and "milk" not in json.dumps(resp), (state[2], resp))

# ---- 5. semantic abstain / exception / bad tool / bad action ------------
ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(result=None) as fake:
    resp = ctl.handle("the sky is blue")
gate("semantic abstain keeps no_tool",
     fake.calls == 1 and resp.get("reason") == "no_tool", (fake.calls, resp))

ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(exc=RuntimeError("boom")) as fake:
    resp = ctl.handle("the sky is blue")
gate("semantic exception keeps no_tool",
     fake.calls == 1 and resp.get("reason") == "no_tool", (fake.calls, resp))

ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(result={"tool": "ghost", "action": "create"}):
    resp = ctl.handle("add milk to my shopping list")
gate("predicted tool absent from live tools is refused",
     resp.get("reason") == "no_tool", resp)

ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(result={"tool": "shopping", "action": "bogus"}):
    resp = ctl.handle("add milk to my shopping list")
gate("undeclared learned action is refused",
     resp.get("reason") == "no_tool", resp)

# ---- 6. correction and personal statement still win ----------------------
ctl = new_ctl()
ctl.route = lambda text: None
ctl._corrected_tool = lambda raw: {"tool": "expenses"}
with FakeSemantic(result={"tool": "shopping", "action": "create"}) as fake:
    resp = ctl.handle("add milk to my shopping list")
gate("owner correction still outranks the fallback",
     fake.calls == 0 and resp.get("tool") == "expenses", (fake.calls, resp))

ctl = new_ctl()
ctl.route = lambda text: None
with FakeSemantic(result={"tool": "shopping", "action": "create"}) as fake:
    resp = ctl.handle("my bike is blue")
gate("personal statement still outranks the fallback",
     fake.calls == 0 and resp.get("tool") == "facts", (fake.calls, resp))

# ---- 7. keyword route called once ----------------------------------------
ctl = new_ctl()
calls = []
orig_route = ctl.route
ctl.route = lambda text: (calls.append(text), None)[1]
with FakeSemantic(result={"tool": "shopping", "action": "create"}):
    ctl.handle("add milk to my shopping list")
gate("keyword route called once per handle", len(calls) == 1, len(calls))

# ---- 8. REBAR_SEMANTIC_HEAD override respected ---------------------------
code = (
    "import json, os, sys, tempfile\n"
    "sys.path.insert(0, %r); sys.path.insert(0, %r)\n"
    "os.environ['REBAR_TOTEM']='0'; os.environ['REBAR_DECODER']='0'\n"
    "os.environ['REBAR_SEMANTIC_FALLBACK']='1'\n"
    "os.environ['REBAR_SEMANTIC_HEAD']='/nonexistent/semantic_head.npz'\n"
    "from rebartools import tool_ctl\n"
    "ctl = tool_ctl.ToolCtl(user='t', data=tempfile.mkdtemp())\n"
    "ctl.route = lambda text: None\n"
    "r = ctl.handle('add milk to my shopping list')\n"
    "print(json.dumps({'reason': r.get('reason'), 'status': r.get('status')}))\n"
) % (ROOT, HERE)
out = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                     capture_output=True, text=True, timeout=120)
try:
    got = json.loads(out.stdout.strip().splitlines()[-1])
except Exception:
    got = out.stdout
gate("REBAR_SEMANTIC_HEAD override is respected",
     out.returncode == 0 and isinstance(got, dict)
     and got.get("reason") == "no_tool", (out.returncode, got, out.stderr[-200:]))

# ---- 9. concurrent handle calls (separate ctl per thread) -----------------
def worker(out):
    c = new_ctl()
    c.route = lambda text: None
    out.append(c.handle("add milk to my shopping list"))

set_flag(True)
with FakeSemantic(result={"tool": "shopping", "action": "create"}):
    outs = []
    threads = [threading.Thread(target=worker, args=(outs,))
               for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
gate("concurrent handle calls all adopt the fallback",
     len(outs) == 4 and all(r.get("status") == "done" for r in outs),
     [r.get("status") for r in outs])

# ---- 10. real module: empty/negation/control not routed -------------------
set_flag(True)
if not sr.available():
    print("-SKIP real semantic module/artifact/model not available")
else:
    bad = []
    for text in ("", "   ", "\x00\x01\x02\x03\x04\x05\x06", "ok",
                 "never remove milk from my shopping list"):
        ctl = new_ctl()
        ctl.route = lambda t: None
        r = ctl.handle(text)
        if r.get("status") == "done" and r.get("tool"):
            bad.append((text, r))
    gate("empty/negation/control text is not routed", not bad, bad)

    # 11. real model: a text keyword abstains on is routed by the head
    val_path = os.path.join(ROOT, "research", "jepa", "data", "val.jsonl")
    found = None
    if os.path.exists(val_path):
        rows = [json.loads(ln) for ln in open(val_path) if ln.strip()]
        for r in rows[:300]:
            text = r.get("text", "")
            if r.get("tool") in (None, "none"):
                continue
            ctl2 = new_ctl()
            if ctl2.route(text) is not None:
                continue
            if ctl2._personal_statement(text) is not None:
                continue
            try:
                got = sr.route(text, tools=ctl2.tools)
            except Exception:
                got = None
            if isinstance(got, dict) and got.get("tool") in ctl2.tools:
                found = (text, r, got)
                break
    if found is None:
        gate("real model routes a keyword-abstain text", False,
             "no matching val row found")
    else:
        text, r, got = found
        ctl2 = new_ctl()
        resp = ctl2.handle(text)
        gate("real model routes a keyword-abstain text",
             resp.get("reason") != "no_tool"
             and resp.get("tool") == got["tool"],
             (text, r.get("tool"), got, resp))

# ---- 12. B4: keyword tool + rule action None adopts learned action only ----
def _b4_case(result=None, exc=None, flag=True, route_val="shopping",
             text="milk on the counter"):
    set_flag(flag)
    ctl = new_ctl()
    ctl.route = lambda t: route_val
    with FakeSemantic(result=result, exc=exc) as fake:
        resp = ctl.handle(text)
    state = getattr(ctl, "_route_state", None)
    return resp, state, fake.calls


resp, state, calls = _b4_case(
    result={"tool": "shopping", "action": "create",
            "confidence": 0.9, "margin": 0.8})
gate("B4: rule no_action + learned same-tool action adopts the action",
     calls >= 1 and state is not None and state[2] == "create"
     and resp.get("tool") == "shopping"
     and resp.get("reason") != "no_action",
     (calls, resp, state[:3] if state else None))

resp, state, calls = _b4_case(
    result={"tool": "expenses", "action": "create",
            "confidence": 0.9, "margin": 0.8})
gate("B4: learned different tool keeps keyword tool and no_action",
     calls >= 1 and resp.get("reason") == "no_action"
     and resp.get("tool") == "shopping",
     (calls, resp, resp.get("tool")))

resp, state, calls = _b4_case(
    result={"tool": "shopping", "action": "bogus"})
gate("B4: learned undeclared action is ignored (no_action kept)",
     resp.get("reason") == "no_action" and resp.get("tool") == "shopping",
     (calls, resp))

resp, state, calls = _b4_case(result=None)
gate("B4: learned abstain keeps no_action",
     calls >= 1 and resp.get("reason") == "no_action",
     (calls, resp))

resp, state, calls = _b4_case(exc=RuntimeError("boom"))
gate("B4: learned exception keeps no_action",
     calls >= 1 and resp.get("reason") == "no_action",
     (calls, resp))

resp, state, calls = _b4_case(
    result={"tool": "shopping", "action": "create",
            "confidence": 0.9, "margin": 0.8}, flag=False)
gate("B4: flag off leaves no_action and never calls semantic",
     calls == 0 and resp.get("reason") == "no_action",
     (calls, resp))

resp, state, calls = _b4_case(
    result={"tool": "shopping", "action": "query",
            "confidence": 0.9, "margin": 0.8},
    route_val="shopping", text="add milk to my shopping list")
gate("B4: rule-classified action is not overridden by the learned action",
     calls == 0 and resp.get("action") == "create"
     and resp.get("status") == "done", (calls, resp))

# ---- 13. B6: junk/emoji text abstains under the real fallback -------------
set_flag(True)
if not sr.available():
    print("-SKIP junk/emoji abstains under fallback: model/artifact missing")
else:
    bad = []
    for text in ("a" * 120, "🙂🙂🙂", "123456"):
        ctl = new_ctl()
        r = ctl.handle(text)
        if r.get("tool") or r.get("status") != "abstain":
            bad.append((text[:16], r))
    gate("B6: junk/emoji text abstains under fallback", not bad, bad)

print("FAILED %d" % len(FAILED) if FAILED else "SEMANTIC-FALLBACK-OK")
sys.exit(1 if FAILED else 0)
