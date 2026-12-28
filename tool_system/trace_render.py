"""Decision-trace rendering for the API: compose, format, present.

Split out of rebar_api.py; LAST_TRACE is imported back there so the
turn pipeline and the renderer share the one list object.

Two layers live here:

  * the flat event list (`compose_trace`) - the pipeline's own records,
    kept unchanged because the harness and its tests read them; and
  * the trace document (`build_trace_document`) - the same turn read at
    a person's altitude: goal, ordered steps with status, evidence,
    assumptions, uncertainty, verification and the answer it led to.

The document is deliberately a record of what the pipeline decided,
never a claim about hidden computation. A reasoning trace that invents
introspection is worse than none: the reader cannot tell the two
apart, and the literature on chain-of-thought faithfulness shows the
stated rationale is not always the one that produced the answer.
"""
from core_py.loud import fell_back as _fell_back
import re
import threading


# Where this shape comes from (verified 2026-12-18):
#
# Faithfulness - a stated rationale is not always the one that produced
# the answer, so this trace claims only what the pipeline recorded:
#   Turpin et al., "Language Models Don't Always Say What They Think",
#     https://arxiv.org/abs/2305.04388 (2023-05-07)
#   Chen et al., "Reasoning Models Don't Always Say What They Think",
#     https://arxiv.org/abs/2505.05410 (2025-05)
#   Barez et al., "Chain-of-Thought Is Not Explainability",
#     https://arxiv.org/abs/2611.31271 (2026-11-08)
# Step-level process traces:
#   Lightman et al., "Let's Verify Step by Step",
#     https://arxiv.org/abs/2305.20050 (2023-05-31)
# Uncertainty must be labelled measured or unknown:
#   Xiong et al., "Can LLMs Express Their Uncertainty?",
#     https://arxiv.org/abs/2306.13063 (ICLR 2024)
# Citations are only useful when they are checked:
#   Liu et al., "Evaluating Verifiability in Generative Search Engines",
#     https://arxiv.org/abs/2304.09848 (2023-04-19)
# Human-centered transparency:
#   Liao & Vaughan, "AI Transparency in the Age of LLMs",
#     https://arxiv.org/abs/2306.01941 (2023-06-02)
#   Nowak et al., "Glassbox: Argument Maps for Interpretable, Inspectable,
#     and Interactive LLM Reasoning",
#     https://arxiv.org/abs/2611.38626 (2026-11-28)

TRACE_SCHEMA = "rebar.trace/2"

# The one sentence every surface repeats, so the honesty of the trace is
# not a property of a particular renderer.
TRACE_ABOUT = (
    "This is the decision path the pipeline recorded - route, abstain, "
    "repair, gates, replay. Every step is replayable, and it is not a "
    "transcript of hidden model computation.")

TRACE_FOOTER = "(%s)" % TRACE_ABOUT

# A trace that no one can read is not transparent. These caps keep the
# document glanceable; what is dropped is counted, never silently lost.
MAX_STEPS = 40
MAX_EVIDENCE = 12
MAX_ASSUMPTIONS = 6
MAX_FIELD = 240

# The pipeline's vocabulary, said the way a person would say it. The UI
# keeps its own copy of this table for raw events; a document carries the
# label so every renderer agrees.
STEP_LABELS = {
    "you": "You",
    "route": "Route",
    "doorman": "Doorman",
    "decoder": "Decoder",
    "intent decoder": "Intent decoder",
    "repair": "Repair",
    "gate": "Gate",
    "verify": "Verify",
    "contract": "Contract",
    "copy gate": "Copy gate",
    "replay": "Replay",
    "hybrid slots": "Hybrid slots",
    "learned repair": "Learned repair",
    "guess": "Guess",
    "plan": "Plan",
    "web": "Web",
    "docs": "Docs",
}

# Credentials and personal identifiers never reach a trace. Each rule is
# anchored on a shape a key actually has, so ordinary prose survives.
_SECRET_RULES = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"), "[redacted key]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{10,}"),
     "[redacted token]"),
    (re.compile(r"\bAKIA[0-9A-Z]{12,}"), "[redacted key]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{8,}"), "[redacted token]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
                r"\.[A-Za-z0-9_-]{8,}"), "[redacted token]"),
    (re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._-]{6,}"),
     r"\1 [redacted]"),
    (re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|secret|password|"
                r"passwd|authorization)\b\s*[:=]\s*\S+"),
     r"\1: [redacted]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[redacted email]"),
)

# A path under another account's store is another person's data, even if
# it arrived in this turn's text by mistake.
_USER_PATH = re.compile(r"(?i)(data[/\\]users[/\\])([^/\\\s\"']+)")


def _bounded(value, limit=MAX_FIELD):
    """One string field, shortened with an honest marker."""
    s = " ".join(str(value).split())
    if len(s) <= limit:
        return s
    return s[:limit - 12].rstrip() + " ... [cut]"


def _scrub_text(value, user=None):
    s = str(value)
    for pattern, replacement in _SECRET_RULES:
        s = pattern.sub(replacement, s)
    if user:
        def keep(m):
            name = m.group(2)
            return m.group(1) + (name if name == user else "[another user]")
        s = _USER_PATH.sub(keep, s)
    return s


def scrub(value, user=None):
    """Recursively redact secrets and other users' data from a document.

    Applied at the boundary where the document is built, so every
    consumer - the JSON fence, the readable text, the dashboard - gets
    the same redacted value instead of each renderer remembering to.
    """
    if isinstance(value, dict):
        return {str(k): scrub(v, user) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scrub(v, user) for v in value]
    if isinstance(value, str):
        return _scrub_text(value, user)
    return value


def _label(step):
    key = str(step or "").strip().lower()
    if key in STEP_LABELS:
        return STEP_LABELS[key]
    return key[:1].upper() + key[1:] if key else ""


def _status(event):
    """One step's state, from the verdict it recorded.

    Four states only, because more would be invented precision: done,
    waiting (gated or still being repaired), failed, blocked (refused),
    and info when the step states no outcome.
    """
    low = str((event or {}).get("verdict") or "").lower()
    if not low:
        return "info"
    if re.search(r"\b(error|failed|conflict)\b", low):
        return "failed"
    if (re.search(r"(abstain|rejected|refused|declined|unresolved|"
                  r"no proposal|no compatible|disabled)", low)
            or low.startswith("no ")):
        return "blocked"
    if re.search(r"(pending_confirm|proposed|waiting|paused|ask|guess|"
                 r"learned)", low):
        return "waiting"
    if re.match(r"^(done|ok|answered|complete)", low):
        return "done"
    return "info"


def _summary(event):
    for key in ("verdict", "proposal", "text", "detail", "note", "reason"):
        value = (event or {}).get(key)
        if value:
            return _bounded(value)
    return ""


def _event_status(event):
    """_status, plus the one step whose verdict is a name, not an outcome."""
    status = _status(event)
    if (event.get("step") == "route" and status == "info"
            and event.get("verdict")):
        # the router's verdict is a tool name, not an outcome word; a
        # named tool means it routed
        status = ("blocked" if str(event["verdict"]).lower().startswith("no ")
                  else "done")
    return status


def _step_record(index, event):
    ev = event if isinstance(event, dict) else {"verdict": str(event)}
    rec = {
        "index": index,
        "step": str(ev.get("step") or "?"),
        "label": _label(ev.get("step")),
        "status": _event_status(ev),
        "summary": _summary(ev),
    }
    for key in ("verdict", "tool", "action", "reason", "detail", "note",
                "proposal", "confidence", "ms"):
        value = ev.get(key)
        if value is None or value == "":
            continue
        rec[key] = _bounded(value) if isinstance(value, str) else value
    return rec


def _last(events, *names):
    for event in reversed(events):
        if event.get("step") in names:
            return event
    return None


def _answer_status(r):
    return str((r or {}).get("status") or "unknown")


def _goal(events, r, text):
    """What this turn was trying to do, in the user's own terms.

    The text is the person's message, not a paraphrase of it: a goal
    the system wrote could disagree with the request. `understood_as`
    is the router's verdict, attributed to the router.
    """
    r = r if isinstance(r, dict) else {}
    if isinstance(r.get("plan"), list):
        understood = "compile the plan '%s'" % (r.get("name") or "plan")
    elif r.get("tool") == "plan":
        understood = "compile a plan"
    elif r.get("tool"):
        understood = "%s - %s" % (r.get("tool"),
                                  r.get("action") or "use")
    elif _last(events, "route") is not None:
        understood = "no record tool matched - the fallback decides"
    else:
        understood = "answer the message"
    return {
        "text": _bounded(text, 160),
        "understood_as": understood,
        "status": _answer_status(r),
        "basis": "your message and the pipeline's recorded verdicts",
    }


def _outline(events):
    """The high-level path: the stages this turn actually took, in order.

    Not a prospective plan the model wrote - it is the shape of what
    happened, so it cannot flatter the turn by claiming a step it never
    ran.
    """
    def entry(label, status):
        return {"label": label, "status": status}
    out = []
    if _last(events, "you") is not None:
        out.append(entry("read your message", "done"))
    route = _last(events, "route")
    if route is not None:
        out.append(entry("route to a tool", _event_status(route)))
    repair = _last(events, "learned repair", "intent decoder", "hybrid slots")
    if repair is not None:
        out.append(entry("repair the phrasing", _status(repair)))
    check = _last(events, "contract", "copy gate")
    if check is not None:
        out.append(entry("check the repair", _status(check)))
    replay = _last(events, "replay")
    if replay is not None:
        out.append(entry("act on it", _status(replay)))
    doorman = _last(events, "doorman")
    if doorman is not None:
        out.append(entry("answer or ask", _status(doorman)))
    return out


def _evidence(r, ui):
    """What the answer was built from, deduplicated and bounded.

    The UI's cite chips and the result's evidence list are two views of
    the same sources; a reader wants one list, not the same file twice.
    """
    out = []
    seen = set()

    def add(kind, label, ref=None):
        # one source, one row: the chip and the evidence list name the
        # same file, and the reader should not see it twice
        key = str(ref or label)
        if key in seen or len(out) >= MAX_EVIDENCE:
            return
        seen.add(key)
        item = {"kind": kind, "label": _bounded(label, 120)}
        if ref:
            item["ref"] = _bounded(ref, 240)
        out.append(item)

    for item in (ui if isinstance(ui, list) else []):
        if not isinstance(item, dict) or item.get("kind") != "cite":
            continue
        path = str(item.get("path") or "")
        label = str(item.get("label") or path)
        if re.match(r"^https?://", path):
            kind = "web"
        elif "totem" in label.lower():
            kind = "notes"
        else:
            kind = "file"
        add(kind, label, path or None)
    r = r if isinstance(r, dict) else {}
    for item in (r.get("evidence") or []):
        if isinstance(item, dict):
            ref = item.get("path") or item.get("url") or item.get("source")
            label = (item.get("label") or item.get("title")
                     or item.get("tool") or ref or "record")
            is_web = str(ref or "").startswith(("http://", "https://"))
            kind = "web" if is_web else "record"
            add(kind, str(label), str(ref) if ref else None)
        elif isinstance(item, str):
            add("record", item)
    return out


def _assumptions(events, r):
    """What this turn relied on, stated only when the events show it."""
    out = []
    r = r if isinstance(r, dict) else {}
    if any(e.get("step") == "intent decoder" and e.get("proposal")
           for e in events):
        out.append("The proposal is a repair of your phrasing, not a new "
                   "request; the copy gate checks it against your words.")
    gate = _last(events, "copy gate")
    if gate is not None and _status(gate) == "done":
        out.append("The repair only echoes words you wrote.")
    if _last(events, "learned repair") is not None:
        out.append("These words earned this repair earlier; it was replayed "
                   "against the current store, not trusted as written.")
    confidences = [e.get("confidence") for e in events
                   if isinstance(e.get("confidence"), (int, float))]
    if confidences:
        out.append("The decoder scored its proposal %.2f."
                   % min(confidences))
    if isinstance(r.get("plan"), list):
        out.append("Unresolved plan lines are reported, never guessed.")
    if _answer_status(r) == "pending_confirm":
        out.append("Nothing is changed until you confirm.")
    if _answer_status(r) == "abstain":
        out.append("No answer was invented: a refusal is a result.")
    if any(e.get("kind") == "web" for e in _evidence(r, [])):
        out.append("Web results were read this turn and are cited as read; "
                   "they are not re-checked later.")
    return out[:MAX_ASSUMPTIONS]


def _uncertainty(events, r):
    """How sure this turn is, and whether that is measured or unknown.

    `basis` keeps the two apart. A number the pipeline did not record is
    never dressed as a confidence level.
    """
    status = _answer_status(r)
    doorman = _last(events, "doorman")
    reason = (doorman or {}).get("reason")
    confidences = [e.get("confidence") for e in events
                   if isinstance(e.get("confidence"), (int, float))]
    if status == "abstain":
        level, basis = "high", "measured"
        why = "the turn abstained (%s)" % (reason or "no matching tool")
    elif status == "pending_confirm":
        level, basis = "medium", "measured"
        why = "the action is gated until you confirm it"
        if confidences:
            why += (" (the decoder's lowest proposal score was %.2f)"
                    % min(confidences))
    elif confidences:
        low = min(confidences)
        level = "medium" if low < 0.98 else "low"
        basis = "measured"
        why = "the decoder's lowest proposal score was %.2f" % low
    elif status == "done":
        level, basis = "unknown", "not_measured"
        why = ("the turn resolved deterministically; no confidence was "
               "recorded")
    else:
        level, basis = "unknown", "not_measured"
        why = "this pipeline does not score its own certainty"
    return {"level": level, "basis": basis, "reason": why}


def _verification(events, r):
    """What was checked before the answer, and what never ran.

    An outcome is one of passed, failed, gated, not_run. `not_run` is a
    first-class result: a turn that abstained did not verify anything,
    and saying so is more useful than an empty pass.
    """
    gates = [e for e in events
             if e.get("step") in ("contract", "copy gate", "verify")]
    replay = _last(events, "replay")
    detail = []
    for gate in gates:
        detail.append("%s: %s" % (gate.get("step"), _summary(gate)))
    if replay is not None:
        verdict = str(replay.get("verdict") or "")
        detail.append("replay: %s" % _bounded(verdict))
        if verdict.startswith("done"):
            outcome = "passed"
        elif verdict.startswith("pending_confirm"):
            outcome = "gated"
        elif _status(replay) in ("failed", "blocked"):
            outcome = "failed"
        else:
            outcome = "not_run"
    elif _answer_status(r) == "done" and gates:
        outcome = "passed"
    elif _answer_status(r) == "abstain":
        outcome = "not_run"
        detail.append("nothing was executed: the turn abstained")
    else:
        outcome = "not_run"
    return {"outcome": outcome, "detail": _bounded("; ".join(detail))}


def _answer(r):
    r = r if isinstance(r, dict) else {}
    status = _answer_status(r)
    if status == "done":
        summary = "answered"
        if r.get("tool"):
            summary += " with %s" % r.get("tool")
    elif status == "abstain":
        summary = "declined"
        if r.get("reason"):
            summary += " - %s" % r.get("reason")
        if r.get("ask"):
            summary += ": %s" % _bounded(r.get("ask"), 160)
    elif status == "pending_confirm":
        summary = "waiting for your confirmation"
    elif status == "failed":
        summary = "failed - %s" % _bounded(
            r.get("reason") or r.get("detail") or "no detail")
    else:
        summary = status
    return {"status": status, "summary": summary, "anchor": "rebar-answer"}


def build_trace_document(events, r=None, text="", ui=None, user=None):
    """One turn's trace, structured for a person and safe to send.

    Backward compatible by construction: the caller keeps its flat
    `events` and `ui` lists, and this document is merged beside them.
    Every string passes `scrub`, so a credential or another user's path
    that reached the pipeline cannot ride the trace out.
    """
    evs = [e for e in (events or []) if isinstance(e, dict)]
    steps = [_step_record(i, e) for i, e in enumerate(evs, 1)]
    omitted = 0
    if len(steps) > MAX_STEPS:
        omitted = len(steps) - MAX_STEPS
        # the head explains why, the tail decides; the middle is the part
        # a reader can live without, and the count says it existed.
        steps = steps[:MAX_STEPS - 1] + steps[-1:]
    doc = {
        "schema": TRACE_SCHEMA,
        "about": TRACE_ABOUT,
        "goal": _goal(evs, r, text),
        "outline": _outline(evs),
        "steps": steps,
        "evidence": _evidence(r, ui),
        "assumptions": _assumptions(evs, r),
        "uncertainty": _uncertainty(evs, r),
        "verification": _verification(evs, r),
        "answer": _answer(r),
    }
    if omitted:
        doc["omitted_steps"] = omitted
        doc["omitted_note"] = (
            "%d intermediate step(s) omitted to keep this compact; the "
            "last step is kept" % omitted)
    return scrub(doc, user)


class _LastTrace(threading.local):
    """The last decision trace per user, shared across handler threads.

    Thread-per-connection serving made the old thread-local scope lose the
    trace between the turn that decided and the "why" turn that asks about
    it (a fresh thread, empty events). The store is now keyed by the
    current user (set per turn via set_user), so the why-turn on any
    thread finds its own user's last decision while concurrent turns for
    different users still cannot overwrite each other.
    """

    _store = {}
    _lock = threading.Lock()

    def set_user(self, name):
        self._user = name or "default"

    def _entry_for(self):
        with _LastTrace._lock:
            return _LastTrace._store.setdefault(
                getattr(self, "_user", "default"),
                {"events": [], "document": None})

    def get(self, key, default=None):
        if key not in ("events", "document"):
            return default
        value = self._entry_for().get(key)
        return default if value is None else value

    def __getitem__(self, key):
        if key not in ("events", "document"):
            raise KeyError(key)
        return self._entry_for()[key]

    def __setitem__(self, key, value):
        if key in ("events", "document"):
            with _LastTrace._lock:
                entry = _LastTrace._store.setdefault(
                    getattr(self, "_user", "default"),
                    {"events": [], "document": None})
                entry[key] = value
                while len(_LastTrace._store) > 64:
                    _LastTrace._store.pop(next(iter(_LastTrace._store)))


LAST_TRACE = _LastTrace()



def compose_trace(text, r, routed=None, route_ms=None):
    """The reasoning path of one handle() call, as event dicts.

    A plain turn used to explain itself in two lines, because only the repair
    path appended events. The router's own verdict is the first decision the
    pipeline makes and the cheapest to state truthfully, so it leads - and it
    is stated even when it matched nothing, because "no record tool matched,
    so this went to the fallback" is the interesting half of a plain turn.
    """
    ev = [{"step": "you", "text": text}]
    ev.append({"step": "route",
               "verdict": routed or "no record tool matched",
               "ms": route_ms})
    if not isinstance(r, dict):
        return ev
    # the repair path first (refusal -> proposal -> gates -> replay),
    # the final doorman verdict last - the trace reads like it happened
    for e in r.get("fallback_trace") or []:
        ev.append(e)
    d = {"step": "doorman", "verdict": r.get("status")}
    for k in ("tool", "action", "reason", "detail"):
        if r.get(k) is not None:
            d[k] = r.get(k)
    if r.get("status") == "pending_confirm":
        d["note"] = "mutation gated - waiting for your confirm"
    if r.get("proposed_by"):
        d["note"] = ("the repaired phrasing passed all gates - this is "
                     "the outcome")
    ev.append(d)
    return ev



def format_event_line(i, e):
    """One trace event rendered as its numbered readable line - shared by
    format_trace() and the live streaming emitter, so a streamed turn's
    accumulated reasoning is byte-identical to the non-stream payload."""
    step = e.get("step", "?")
    if step == "you":
        return '%d. you said: "%s"' % (i, e.get("text", ""))
    if step == "doorman":
        bits = [str(e.get("verdict"))]
        for k in ("tool", "action", "reason"):
            if e.get(k):
                bits.append("%s %s" % (k, e[k]))
        if e.get("detail"):
            bits.append("- %s" % e["detail"])
        if e.get("note"):
            bits.append("(%s)" % e["note"])
        if e.get("ms") is not None:
            bits.append("%dms" % e["ms"])
        return "%d. doorman: %s" % (i, " - ".join(bits))
    v = str(e.get("verdict", ""))
    if e.get("proposal"):
        v = '%s - "%s"' % (v, e["proposal"])
    if e.get("ms") is not None:
        v = "%s - %dms" % (v, e["ms"])
    return "%d. %s: %s" % (i, step, v)



def format_trace(events=None, document=None):
    """The last decision's path, rendered for the chat.

    `events` is the turn's own composed trace when the caller has it: the
    global LAST_TRACE is only the last decision, and two concurrent turns
    share it, so a response must render its own list rather than whichever
    turn finished last.

    `document` is the structured account from build_trace_document; when
    it is present the goal leads and the verification and uncertainty
    close, so the readable trace says the same thing as the payload.
    """
    evs = (LAST_TRACE.get("events") if events is None else events) or []
    if document is None and events is None:
        document = LAST_TRACE.get("document")
    if not evs:
        return ("Nothing to explain yet - ask me something first.")
    lines = ["How I decided your last message:", ""]
    goal = (document or {}).get("goal") or {}
    if goal.get("text"):
        lines.append("Goal: %s" % goal["text"])
        if goal.get("understood_as"):
            lines.append("Read as: %s" % goal["understood_as"])
        lines.append("")
    for i, e in enumerate(evs, 1):
        lines.append(format_event_line(i, e))
    verification = (document or {}).get("verification") or {}
    if verification.get("outcome"):
        lines.append("")
        lines.append("Verification: %s - %s"
                     % (verification["outcome"],
                        verification.get("detail") or "no detail"))
    uncertainty = (document or {}).get("uncertainty") or {}
    if uncertainty.get("level"):
        lines.append("Uncertainty: %s (%s) - %s"
                     % (uncertainty["level"], uncertainty.get("basis"),
                        uncertainty.get("reason") or ""))
    lines.append("")
    lines.append(TRACE_FOOTER)
    return "\n".join(lines)


class _LiveTrace(list):
    """A trace list that also notifies an observer per appended event, so
    the API can stream the decision live while the pipeline runs instead
    of showing a bare "thinking" placeholder. The observer failure is
    never fatal: the trace itself is the source of truth."""

    def __init__(self, on_event=None):
        super().__init__()
        self.on_event = on_event

    def append(self, ev):
        super().append(ev)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:
                _fell_back()
                pass
