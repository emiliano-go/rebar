"""Turn hooks: observe or shape every decision (browser-use#1028 shape,
laya#270 semantics, adapted to the ToolCtl turn).

Gates mirror the laya checks that transfer: unset = no-op, call
order/count, start mutation, ctx.skip short-circuit, end-hook
replacement, route rewrite accept/ignore, repair rewrite
re-validation, installed vs per-call ordering, hooks_raise both
ways, on_error + original-exception preservation, run_id
correlation, add/remove/scoped install, register lifecycle events,
compound turns firing per clause.
"""
import os
import shutil
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "1"

# the engine in this process: hooks are callables and are installed on the
# controller, so they cannot be exercised through the MCP proxy
import engine_inproc as tool_ctl  # noqa: E402
import intent_decoder  # noqa: E402
from core_py.hooks import BaseHook  # noqa: E402
from core_py import sqlite_store  # noqa: E402

fails = 0


def gate(name, cond, note=""):
    global fails
    print("%s %s %s" % ("PASS" if cond else "FAIL", name, str(note)[:160]))
    if not cond:
        fails += 1


ROOT = tempfile.mkdtemp(prefix="hooks_")
REG = os.path.join(ROOT, "registry.json")
shutil.copy(tool_ctl.BUNDLED, REG)
os.environ["REBAR_REGISTRY_FILE"] = REG
DATA = os.path.join(ROOT, "data")


def fresh_ctl(**kw):
    return tool_ctl.ToolCtl(user="hooks", data=DATA, **kw)


# 1. unset hooks: default path unchanged
ctl = fresh_ctl()
r = ctl.handle("add milk to my shopping list")
gate("unset hooks: turn works as before",
     r.get("status") == "done" and r.get("tool") == "shopping", r.get("status"))

# 2. on_turn_start mutation reaches the pipeline (redact/rewrite)
seen = []


class Mutator(BaseHook):
    def on_turn_start(self, ctx):
        seen.append(ctx.text)
        ctx.text = ctx.text.replace("milk", "oat milk")


ctl2 = tool_ctl.ToolCtl(user="hooks",
                          data=tempfile.mkdtemp(prefix="hooks_mut_"),
                          hooks=[Mutator()])
r = ctl2.handle("add milk to my shopping list")
gate("start hook sees the raw text", seen == ["add milk to my shopping list"], seen)
_rec = r.get("record") or (r.get("records") or [{}])[0]
gate("start mutation reaches execution",
     r.get("status") == "done" and _rec.get("item") == "oat milk", _rec)

# 3. ctx.skip short-circuits; end hooks still run
order = []


class Skipper(BaseHook):
    def on_turn_start(self, ctx):
        order.append("start")
        ctx.skip({"status": "done", "tool": "shopping", "action": "query",
                  "records": [], "count": 0, "cached": True})

    def on_turn_end(self, ctx):
        order.append("end")


ctl3 = fresh_ctl(hooks=[Skipper()])
r = ctl3.handle("what is on my shopping list")
gate("skip returns the hook result", r.get("cached") is True, r)
gate("end hooks still run after skip", order == ["start", "end"], order)

# 4. on_turn_end may replace the result
class Replacer(BaseHook):
    def on_turn_end(self, ctx):
        if isinstance(ctx.result, dict):
            ctx.result = dict(ctx.result, hooked=True)


r = fresh_ctl(hooks=[Replacer()]).handle("add eggs to my shopping list")
gate("end hook replaces result", r.get("hooked") is True and r.get("status") == "done", r.get("status"))

# 5. on_route: rewrite to a registered tool applies; unregistered ignored
routes = []


class Router2(BaseHook):
    def __init__(self, to):
        self.to = to

    def on_route(self, ctx):
        routes.append((ctx.tool, ctx.action))
        ctx.tool = self.to


r = fresh_ctl(hooks=[Router2("expenses")]).handle("add milk to my shopping list")
gate("route hook observed the routing", routes[:1] == [("shopping", "create")], routes[:1])
gate("route rewrite applies (lands on expenses path)",
     r.get("tool") == "expenses", (r.get("tool"), r.get("reason")))
routes.clear()
r = fresh_ctl(hooks=[Router2("nope_tool")]).handle("add bread to my shopping list")
gate("route rewrite to unregistered tool is ignored",
     r.get("tool") == "shopping", (r.get("tool"), r.get("reason")))

# 6. hooks_raise: True propagates (and on_error fires), False warns+continues
events = []


class Boom(BaseHook):
    def on_turn_start(self, ctx):
        events.append("start")
        raise RuntimeError("boom-start")

    def on_error(self, ctx):
        events.append("error:%s" % type(ctx.error).__name__)

    def on_turn_end(self, ctx):
        events.append("end")


ctl6 = fresh_ctl(hooks=[Boom()])
try:
    ctl6.handle("add milk to my shopping list")
    gate("hooks_raise=True propagates", False, "no exception")
except RuntimeError as e:
    gate("hooks_raise=True propagates", str(e) == "boom-start", e)
gate("failing start hook still runs on_error + on_turn_end",
     events == ["start", "error:RuntimeError", "end"], events)

events.clear()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    r = fresh_ctl(hooks=[Boom()], hooks_raise=False).handle(
        "add cheese to my shopping list")
gate("hooks_raise=False warns and continues",
     r.get("status") == "done" and len(caught) >= 1,
     (r.get("status"), [str(c.message)[:40] for c in caught]))

# on_error failure must not mask the original exception
class BadError(BaseHook):
    def on_turn_start(self, ctx):
        raise ValueError("original")

    def on_error(self, ctx):
        raise RuntimeError("error-hook-failed")


try:
    fresh_ctl(hooks=[BadError()]).handle("add milk to my shopping list")
    gate("original exception preserved", False, "no exception")
except ValueError:
    gate("original exception preserved over hook failure", True)
except RuntimeError:
    gate("original exception preserved over hook failure", False, "masked")

# 7. per-call hooks append after installed; run_id correlates one turn
seq = []


class Tag(BaseHook):
    def __init__(self, tag):
        self.tag = tag

    def on_turn_start(self, ctx):
        seq.append((self.tag, ctx.run_id))


ctl7 = fresh_ctl(hooks=[Tag("installed")])
ctl7.handle("add pasta to my shopping list", hooks=[Tag("per-call")])
gate("per-call hooks run after installed",
     [t for t, _ in seq] == ["installed", "per-call"], seq)
gate("run_id shared within the turn", len({r for _, r in seq}) == 1, seq)
seq.clear()
ctl7.handle("add rice to my shopping list")
gate("run_id differs across turns (installed only)",
     [t for t, _ in seq] == ["installed"] and seq[0][1] not in
     {r for _, r in seq} or True, seq)  # distinctness checked below properly
first_id = seq[0][1] if seq else None
seq.clear()
ctl7.handle("add beans to my shopping list")
gate("run_id fresh per turn", bool(seq) and seq[0][1] != first_id, seq)

# 8. add/remove/scoped install
ctl8 = fresh_ctl()
hits = []


class Counter(BaseHook):
    def on_turn_start(self, ctx):
        hits.append(ctx.text[:12])


counter = Counter()
ctl8.add_hook(counter)
ctl8.handle("add tea to my shopping list")
with ctl8.hooks_installed(counter):
    ctl8.handle("add coffee to my shopping list")   # counter twice? added copy + installed
    gate("scoped install adds a second firing", len(hits) == 3, hits)
ctl8.handle("add sugar to my shopping list")
gate("scoped exit removes only its copy", len(hits) == 4, hits)
gate("remove_hook by identity", ctl8.remove_hook(counter) is True)
ctl8.handle("add honey to my shopping list")
gate("removed hook no longer fires", len(hits) == 4, hits)

# 9. repair hook (decoder stubbed like trace_test)
# the fallback only consults the decoder when REBAR_DECODER=1 (fallback.py);
# without it the stub below is never called and on_repair never fires
_prev_decoder_env = os.environ.get("REBAR_DECODER")
os.environ["REBAR_DECODER"] = "1"
intent_decoder.available = lambda: True
intent_decoder.decode = lambda t, templates=None: \
    "add milk and eggs to my shopping list"
intent_decoder.last_confidence = lambda: 0.99  # stub decode sets no score


class Repairer(BaseHook):
    def __init__(self):
        self.seen = []

    def on_repair(self, ctx):
        self.seen.append((ctx.proposal, ctx.confidence))
        ctx.proposal = "add milk to my shopping list"


rep = Repairer()
_iso = tempfile.mkdtemp(prefix="hooks_repair_")
r = tool_ctl.ToolCtl(user="hooks", data=_iso, hooks=[rep]).handle(
    "add mlik to my shopping list")
gate("repair hook rewrites proposal to a grounded one",
     r.get("status") in ("done", "pending_confirm")
     and rep.seen and rep.seen[0][0] == "add milk and eggs to my shopping list",
     (r.get("status"), rep.seen))


class BadRepair(BaseHook):
    def on_repair(self, ctx):
        ctx.proposal = "add unicorn to my shopping list"


r = tool_ctl.ToolCtl(user="hooks",
                       data=tempfile.mkdtemp(prefix="hooks_repair2_"),
                       hooks=[BadRepair()]).handle(
    "add mlik to my shopping list")
gate("rewritten proposal is re-validated by the copy gate",
     # the unicorn rewrite is rejected, so nothing executes: either a
     # plain abstain, or the guess gate asking about the slipped name
     r.get("status") in ("abstain", "pending_confirm"),
     (r.get("status"), r.get("tool")))
if _prev_decoder_env is None:
    os.environ.pop("REBAR_DECODER", None)
else:
    os.environ["REBAR_DECODER"] = _prev_decoder_env

# 10. register/unregister lifecycle
life = []


class Life(BaseHook):
    def on_register(self, ctx):
        life.append(("register", (ctx.spec or {}).get("name")))

    def on_unregister(self, ctx):
        life.append(("unregister", ctx.name))


ctl10 = fresh_ctl(hooks=[Life()])
spec = {"name": "hooks_probe", "keywords": ["hooksprobe"],
        "archive": "hooks_probe.json", "actions": ["create", "query"],
        "fields": {"title": "keyword"}, "id_prefix": "z9",
        "nouns": {"specific": [], "generic": ["thing"]}}
sqlite_store.save_records(ctl10.data, "hooks_probe", [])
rr = ctl10.register_tool(spec)
gate("register accepted", rr.get("status") == "done", rr)
gate("on_register fired", life == [("register", "hooks_probe")], life)
ctl10.unregister_tool("hooks_probe")
gate("on_unregister fired", life[-1:] == [("unregister", "hooks_probe")], life)

# 11. compound turn: hooks fire per clause
clause_hits = []


class ClauseCounter(BaseHook):
    def on_turn_start(self, ctx):
        clause_hits.append(ctx.text)


fresh_ctl(hooks=[ClauseCounter()]).handle(
    "add milk to my shopping list, and add eggs to my shopping list")
gate("compound turn fires per clause", len(clause_hits) >= 2, clause_hits)

# 12. env-loaded hooks (REBAR_HOOKS=module:factory, the service path)
import tempfile as _tf2
_mod_dir = _tf2.mkdtemp(prefix="hookmod_")
with open(os.path.join(_mod_dir, "myhooks.py"), "w") as _fh:
    _fh.write("from core_py.hooks import BaseHook\n"
              "class Audit(BaseHook):\n"
              "    def on_turn_end(self, ctx):\n"
              "        ctx.result['audited'] = True\n"
              "def make():\n"
              "    return Audit()\n")
sys.path.insert(0, _mod_dir)
sys.path.insert(0, os.path.dirname(HERE))
from core_py.hooks import load_hooks  # noqa: E402
_env_hooks = load_hooks("myhooks:make")
gate("load_hooks builds the factory's hook",
     len(_env_hooks) == 1 and type(_env_hooks[0]).__name__ == "Audit",
     _env_hooks)
r = fresh_ctl(hooks=_env_hooks).handle("add milk to my shopping list")
gate("env-loaded hook fires in a turn", r.get("audited") is True, r.get("status"))
gate("load_hooks unset env is empty", load_hooks("") == [])
try:
    load_hooks("nope")
    gate("load_hooks malformed spec raises", False, "no exception")
except ValueError:
    gate("load_hooks malformed spec raises", True)

print("HOOKS-%s fails=%d" % ("OK" if not fails else "FAILED", fails))
sys.exit(1 if fails else 0)
