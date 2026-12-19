"""Answer text must not carry the trace/ui scaffolding.

The decision trace and the UI cards are structured response fields
(message.trace, message.ui) that the dashboard renders. A customer-facing
answer is prose: a compact copy such as

    Done - recorded. Item tea, qty 2. --- trace: you:None:: | route:meetings:: |
    doorman:done:shopping:create --- ui: [{"kind": "cite"}]

belongs on those fields, never inside `content`. This suite drives a
records turn for real, renders a docs and a web turn through the engine's
own renderers, and then pushes each answer through the API's finish path
with the scaffolding pasted on: the text must come back clean while
`trace` stays populated and `ui` stays where it was.

Run: .venv/bin/python tool_system/answer_text_clean_test.py
"""
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ["REBAR_TOTEM"] = "0"
WORK = tempfile.mkdtemp(prefix="rebar_answer_clean_")
os.environ["REBAR_DATA_ROOT"] = WORK
os.environ["REBAR_TOOL_DATA"] = WORK

import api_text  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402
import rebar_api  # noqa: E402

fail = 0


def gate(name, ok, note=""):
    global fail
    print(("PASS " if ok else "FAIL ") + name
          + ("" if ok else " :: " + str(note)[:300]))
    if not ok:
        fail += 1


def suffix(trace, ui):
    """The exact showcase shape: compact trace then the ui array."""
    body = []
    for e in trace:
        step = e.get("step")
        if step == "you":
            head = e.get("text")
        else:
            head = e.get("verdict")
        body.append("%s:%s:%s:%s" % (step, head, e.get("tool") or "",
                                    e.get("action") or ""))
    return " --- trace: %s --- ui: %s" % (" | ".join(body), ui)


def clean(text, label, trace, ui):
    """One contaminated answer: assert every forbidden tail is gone."""
    strip = getattr(api_text, "strip_answer_scaffolding", None)
    gate("%s: sanitizer exists" % label, callable(strip))
    if not callable(strip):
        return
    got = strip(text)
    gate("%s: no '--- trace:' in content" % label, "--- trace:" not in got, got)
    gate("%s: no 'ui: [' in content" % label, "ui: [" not in got, got)
    gate("%s: no dangling '---'" % label, not got.rstrip().endswith("---"), got)
    gate("%s: the answer itself survives" % label,
         got.startswith(text.split(" --- trace:")[0]), got)
    gate("%s: clean text is unchanged" % label, strip(got) == got, got)


def finish(out, r, events, text):
    """Run the API's non-stream finish path and return its message."""
    cap = {}

    class FakeAPI(object):
        _idem = None

        def _json(self, code, payload):
            cap["code"], cap["payload"] = code, payload
            return payload

    rebar_api.LAST_TRACE["events"] = events
    rebar_api.Handler._finish_turn(
        FakeAPI(), {}, False, "rebar", None, [], None,
        "chatcmpl-test", 1, out, r, text, len(text), 0.0)
    return cap["payload"]["choices"][0]["message"]


# 1. records: a real engine turn, then the scaffolding a showcase driver
#    pasted after it.
ctl = tool_ctl.ToolCtl(user="default", data=WORK)
text = "add 2 tea to my shopping list"
r = ctl.handle(text)
out = rebar_api.render(r)
events = rebar_api.compose_trace(text, r, routed=r.get("tool"))
gate("records turn answers", r.get("status") in ("done", "pending_confirm"), r)
gate("records turn carries trace steps", len(events) >= 3, events)
msg = finish(out + suffix(events, '[{"kind": "cite", "label": "tea"}]'),
             r, events, text)
gate("records: content clean", "--- trace:" not in msg["content"]
     and "ui: [" not in msg["content"]
     and not msg["content"].rstrip().endswith("---"), msg["content"])
gate("records: trace kept", bool(msg.get("trace")), msg.get("trace"))
gate("records: ui kept", isinstance(msg.get("ui"), list), msg.get("ui"))
clean(out, "records-render", events, '[{"kind": "cite"}]')

# 2. docs: the engine's docs renderer.
r = {"status": "done", "tool": "docs", "action": "query",
     "value": "The mascot of the project is a falcon.",
     "source": "mascot.md"}
out = rebar_api.render(r)
events = rebar_api.compose_trace("who is the mascot", r, routed="docs")
msg = finish(out + suffix(events, '[{"kind": "cite", "path": "mascot.md"}]'),
             r, events, "who is the mascot")
gate("docs: content clean", "--- trace:" not in msg["content"]
     and "ui: [" not in msg["content"]
     and not msg["content"].rstrip().endswith("---"), msg["content"])
gate("docs: trace kept", bool(msg.get("trace")), msg.get("trace"))
clean(out, "docs-render", events, '[{"kind": "cite"}]')

# 3. web: the engine's web renderer.
r = {"status": "done", "tool": "web", "query": "mascot",
     "value": "The mascot of the project is a falcon."}
out = rebar_api.render(r)
events = rebar_api.compose_trace("what is the mascot", r, routed="web")
msg = finish(out + suffix(events, "[]"), r, events, "what is the mascot")
gate("web: content clean", "--- trace:" not in msg["content"]
     and "ui: [" not in msg["content"]
     and not msg["content"].rstrip().endswith("---"), msg["content"])
gate("web: trace kept", bool(msg.get("trace")), msg.get("trace"))
clean(out, "web-render", events, "[]")

# 4. a bare dangling separator is removed too, and ordinary prose with a
#    markdown rule in the middle is not.
strip = getattr(api_text, "strip_answer_scaffolding", None)
if callable(strip):
    gate("dangling separator removed",
         strip("Saved.\n\n---") == "Saved.", repr(strip("Saved.\n\n---")))
    mid = "Before.\n\n---\n\nAfter."
    gate("a rule in the middle is kept", strip(mid) == mid, strip(mid))
    # 5. a long hostile tail is stripped in linear time. The tail markers were
    #    matched with a backtracking `.*\]\s*$`, which rescanned the rest of
    #    the text at every candidate: 620 KB cost 5.9 s and 1.24 MB cost 25 s,
    #    quadratic, so an 8 MB body would have taken minutes.
    gate("an unclosed ui marker is not a tail",
         strip("prose --- ui: [") == "prose --- ui: [",
         repr(strip("prose --- ui: [")))
    hostile = ("--- trace: " + "a" * 10 + " --- ui: [") * 20000
    t0 = time.perf_counter()
    got = strip(hostile)
    dt = time.perf_counter() - t0
    gate("a hostile 620 KB tail is stripped in linear time", dt < 2.0,
         "%.2fs" % dt)
    gate("the hostile tail is gone", got == "", repr(got[:80]))

print("\n%d fail(s)" % fail)
sys.exit(1 if fail else 0)
