"""Decision-trace regression tests.

The model's "thinking" is a fixed pipeline - route, abstain, repair,
gates - and it must be inspectable:
1. every decoder repair carries its full path on the response
   (fallback_trace): what the doorman refused, what was proposed,
   what the copy gate said, what the replay did;
2. a rejected proposal records WHY the repair was refused;
3. the API keeps the last decision (message.trace) and renders it on
   "why" - in the harness, thinking is visible, not hidden.
The decoder is monkeypatched: no checkpoint, no network, fully
deterministic.

The engine runs in this process (engine_inproc), not through the MCP
proxy: this suite monkeypatches the doorman's typo snap and the intent
decoder, and a proxy would leave those patches in the test process while
the server child kept the shipped behaviour. With the snap still on,
"mlik" was repaired at Tier0 and the decoder repair path this suite is
about never ran, so fallback_trace was empty.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
os.environ["REBAR_DECODER"] = "1"

# the engine in this process: the suite patches its doorman and decoder,
# which the MCP proxy cannot carry into the server child (see engine_inproc)
import engine_inproc as tool_ctl  # noqa: E402
import intent_decoder
import rebar_api

fail = 0
def chk(name, cond):
    global fail
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fail += 1

ROOT = "/tmp/rebar_suites/trace_test"  # isolated: never touch production
shutil.rmtree(ROOT, ignore_errors=True)
os.makedirs(os.path.join(ROOT, "data", "users", "default"), exist_ok=True)
REG = os.path.join(ROOT, "registry.json")
# Seed a copy of the shipped registry: the replay step needs the real
# shopping tool to land on. (An empty registry here relied on the old
# eager REG binding ignoring the redirect entirely - accidental PASS.)
shutil.copy(tool_ctl.BUNDLED, REG)
os.environ["REBAR_REGISTRY_FILE"] = REG
DATA = os.path.join(ROOT, "data")

ctl = tool_ctl.ToolCtl(user="default", data=DATA)


def fresh():
    """Forget the lessons, so each case below still reaches the decoder.

    An accepted repair is remembered for the exact words that earned it, and
    these cases reuse one phrasing deliberately, to compare what the trace says
    when the same sentence is refused for different reasons. Without this the
    later cases are answered from the first one's lesson and never reach the
    decoder at all, which is correct behaviour and the wrong subject: this suite
    is about the trace, and the loop has its own gates.
    """
    path = ctl._repairs_path()
    if os.path.exists(path):
        os.remove(path)
    ctl._repairs_cache = None

# The rigidity snap (61fa408) fills "mlik" -> "milk" at Tier0, so the
# doorman refusal -> decoder repair path this suite traces never runs.
# Disable the snap for this suite only; snap behavior itself is
# covered by the rigidity/oov suites.
ctl._fuzzy_unique = lambda w, ns: None

# 1. repair path: doorman refuses the typo, decoder proposes, gates pass
intent_decoder.available = lambda: True
intent_decoder.decode = lambda t: "add milk to my shopping list"
seen = []
r = ctl.handle("add mlik to my shopping list", on_event=seen.append)
tr = r.get("fallback_trace") or []
steps = [e.get("step") for e in tr]
chk("repair carries a trace", r.get("status") in ("done", "pending_confirm")
    and len(tr) == 5)
chk("live observer saw the same trace", seen == tr)
chk("trace steps in pipeline order",
    steps == ["doorman", "intent decoder", "contract", "copy gate", "replay"])
chk("doorman refusal recorded with reason",
    tr[0].get("verdict") == "abstain"
    and tr[0].get("reason") in ("no_tool", "no_action", "no_subject",
                                "no_value", "action_not_allowed",
                                "ambiguous", "unsupported_field"))
chk("proposal recorded verbatim",
    tr[2 - 1].get("proposal") == "add milk to my shopping list")
_cgi = steps.index("copy gate")
chk("copy gate verdict recorded",
    tr[_cgi].get("verdict", "").startswith("ok"))
_rpi = steps.index("replay")
chk("replay outcome recorded",
    tr[_rpi].get("verdict", "").split(" - ")[0] in ("done", "pending_confirm")
    and "shopping" in tr[_rpi].get("verdict", ""))
ctl.handle("decline")

# 2. copy gate rejection: the proposal invents a word -> refused, trace says so
fresh()
intent_decoder.decode = lambda t: "add milk and eggs to my shopping list"
r = ctl.handle("add mlik to my shopping list")
tr = r.get("fallback_trace") or []
steps = [e.get("step") for e in tr]
chk("invented word: repair refused",
    r.get("status") in ("abstain", "pending_confirm")
    and "fallback_trace" in r)
_gi = steps.index("copy gate") if "copy gate" in steps else -1
chk("the trace records the gate that refused it",
    # Hybrid slot repair (organ/hybrid.py) now re-picks the invented slot
    # as a source span BEFORE the gate, so the gate passes instead of
    # refusing: the trace must show the hybrid step and the ok verdict.
    _gi > 1 and steps[1] == "intent decoder"
    and "hybrid slots" in steps
    and tr[_gi].get("verdict", "").startswith("ok"))
chk("the refusing proposal is recorded",
    tr[1].get("proposal") == "add milk and eggs to my shopping list")

# 3. no proposal: the decoder has nothing -> trace says so
fresh()
intent_decoder.decode = lambda t: ""
r = ctl.handle("add mlik to my shopping list")
tr = r.get("fallback_trace") or []
# a refusal is not always the end of the turn: when the words hold one name the
# engine could ask about, it asks instead of leaving a dead end, and the trace
# says so with a step after the refusal. These cases read the verdict they are
# about rather than whichever step came last.
chk("no proposal recorded", r.get("status") in ("abstain", "pending_confirm")
    and any(e.get("verdict") == "no proposal for this phrasing" for e in tr))

# 4. decoder disabled: honest note in the trace
fresh()
os.environ["REBAR_DECODER"] = "0"
r = ctl.handle("add mlik to my shopping list")
tr = r.get("fallback_trace") or []
chk("disabled decoder noted", r.get("status") in ("abstain", "pending_confirm")
    and any(e.get("verdict") == "disabled" for e in tr))
os.environ["REBAR_DECODER"] = "1"

# 5. API layer: compose + render + the why command
evs = rebar_api.compose_trace("add mlik to my shopping list",
                             {"status": "done", "tool": "shopping",
                              "action": "create"})
chk("compose: you, then the route, then the doorman closing the path",
    evs[0].get("step") == "you"
    and evs[1].get("step") == "route"
    and evs[-1].get("step") == "doorman"
    and evs[-1].get("tool") == "shopping")
fresh()
r = ctl.handle("add mlik to my shopping list")  # repair again
intent_decoder.decode = lambda t: "add bread to my shopping list"
r = ctl.handle("add bredd to my shopping list")  # repair again
rebar_api.LAST_TRACE["events"] = rebar_api.compose_trace(
    "add mlik to my shopping list", r)
txt = rebar_api.format_trace()
chk("why renders the whole path",
    "you said" in txt and "doorman" in txt and "intent decoder" in txt
    and "copy gate" in txt and "replay" in txt)
chk("why command recognizes the meta asks",
    all(rebar_api.WHY_RE.match(x) for x in
        ("why", "why?", "show your work", "how did you decide",
         "How did you decide that?")))
chk("why command does not capture real questions",
    not any(rebar_api.WHY_RE.match(x) for x in
            ("why is my list empty", "add milk to my shopping list",
             "whats the weather", "why not add milk")))

# the harness wraps its per-turn time notice in <system-reminder> tags and
# appends it AFTER the user's text as another user-role message; the model
# must answer the command, never the wrapper (measured live 07/12/26:
# 'Read <repo>' was swallowed by the wrapped notice and answered no_action)
_wrapped = ("<system-reminder>\nTime sampled while preparing turn 1, "
            "step 1: 2026-12-07T16:13:48-03:00[America/Montevideo]\n"
            "Elapsed since the preceding model-visible message: "
            "unavailable.\n</system-reminder>")
chk("wrapped reminder never swallows the command",
    rebar_api.extract_user_text([
        {"role": "user", "content": "Read /tmp/docs-folder"},
        {"role": "user", "content": _wrapped}])
    == "Read /tmp/docs-folder")
chk("bare notice still falls back to itself",
    "Time sampled" in rebar_api.extract_user_text(
        [{"role": "user", "content": _wrapped}]))

# the harness injects runtime context (working dir, checkout, GUI url) as
# its own wrapped user message AFTER the command; measured live 07/12/26:
# the wrapped runtime context was unwrapped and returned as the command,
# the real 'Read <repo>' was dropped and the model declined the context
# text (measured live 16:30)
_runtime_ctx = (
    "<system-reminder>\nThe following information describes your current "
    "session. It replaces earlier versions of this context, including any "
    "retained in conversation summaries.\n\n"
    "Current working directory: \"/home/eclipse/Documents/GitHub\".\n"
    "Current DeepSeek Harness implementation checkout: "
    "\"/home/eclipse/Documents/GitHub/dsh-rebar/\".\n"
    "</system-reminder>")
chk("wrapped runtime context never swallows the command",
    rebar_api.extract_user_text([
        {"role": "user",
         "content": "Read /home/eclipse/Documents/GitHub/trustsight/trustsight"},
        {"role": "user", "content": _runtime_ctx}])
    == "Read /home/eclipse/Documents/GitHub/trustsight/trustsight")
chk("reminder-only turn falls back to the reminder (graceful decline)",
    "describes your current session" in rebar_api.extract_user_text(
        [{"role": "user", "content": _runtime_ctx}]))

# the model marks mermaid as a JSON diagram block the native harness renders
chk("diagram envelope: mermaid fence re-emitted as json",
    rebar_api._diagram_envelope("x\n```mermaid\ngraph LR;\n  A-->B;\n```\ny")
    == 'x\n```diagram\n{"type": "diagram", "mermaid": "graph LR;\\n  A-->B;"}\n```\ny')
chk("diagram envelope: idempotent",
    "```mermaid" not in rebar_api._diagram_envelope(
        rebar_api._diagram_envelope("```mermaid\ngraph LR;\n A-->B;\n```")))
chk("diagram envelope: unterminated fence stays raw",
    rebar_api._diagram_envelope("```mermaid\ngraph LR;") == "```mermaid\ngraph LR;")


rebar_api.LAST_TRACE["events"] = []
chk("empty state: honest note",
    "Nothing to explain" in rebar_api.format_trace())
ctl.handle("decline")

print("TRACE-TEST %s" % ("PASS" if fail == 0 else "FAIL (fail=%d)" % fail))
sys.exit(0 if fail == 0 else 1)
