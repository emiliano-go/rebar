"""REBAR Tool Model as an OpenAI-compatible chat model.

Serves /v1/models and /v1/chat/completions (stream and non-stream) on a
localhost port, backed by tool_ctl.ToolCtl.handle(). This is the surface the
DeepSeek Harness model selector talks to: register a provider with
api: openai-completions and baseURL http://127.0.0.1:8791/v1, and the model
appears as a selectable model.

Each chat turn maps to one handle() call: the last user message is the
request, the response is rendered to readable text. Pending confirms flow
naturally ("confirm" / "decline" as the next message). Multi-turn context is
not replayed - the model's state is its records, pendings and Totem memory,
not a chat transcript (this is the byte-level LM design: facts live in
retrieval, not in weights).

Env:
  REBAR_TOTEM=1            mirror facts into dsh-totem (set by the profile)
  REBAR_TOTEM_PROJECT      Totem project root for mirrors
  REBAR_CHAT_USER          workspace user for chat turns (default "default")
  REBAR_DATA_ROOT          ToolCtl data root override (tests only)
"""

import datetime
import json
import os
import random
import re
import signal
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebar_ops  # noqa: E402  (own module, after the path is set)
import verify  # noqa: E402  (own module: repeats an answer's arithmetic)

MODEL_ID = os.environ.get("REBAR_API_MODEL", "rebar")
# Harness-provided MCP tools. The harness sends its `tools` array on every
# turn; the model used to read only the user's text and drop the array, so no
# harness tool was reachable by construction. Off by default - a 3M router over
# a foreign catalogue is a different product from the one that ships - and a
# missing module must never take the model down with it.
MCP_TOOLS = os.environ.get("REBAR_MCP_TOOLS", "").strip().lower() in (
    "1", "true", "on", "yes")
try:
    import mcp_client
except Exception as _mcp_err:      # pragma: no cover - import guard
    mcp_client = None
    sys.stderr.write("mcp_client unavailable: %s\n" % _mcp_err)
PORT = int(os.environ.get("REBAR_API_PORT", "8791"))
API_KEY = os.environ.get("REBAR_API_KEY", "")  # Bearer token; empty = accept all

# Ops knobs. The cap and the limit exist so one client cannot take the worker
# pool or the RSS with it; both are far above what a person types and both are
# env-overridable so a bench can push past them on purpose.
MAX_BODY = int(os.environ.get("REBAR_MAX_BODY", str(8 * 1024 * 1024)))
RATE_PER_MIN = int(os.environ.get("REBAR_RATE_PER_MIN", "240"))
RATE_BURST = int(os.environ.get("REBAR_RATE_BURST", "60"))

METRICS = rebar_ops.Metrics()
RATE = rebar_ops.RateLimiter(RATE_PER_MIN, RATE_BURST)
IDEM = rebar_ops.Idempotency()
STARTED = time.time()

# Two limits that exist because ThreadingMixIn spawns a thread per connection:
# a client that opens sockets pays for them. REQUEST_TIMEOUT closes a silent
# connection instead of letting it hold a worker forever, and MAX_INFLIGHT caps
# how many turns run at once so the answer to a flood is a sentence, not swap.
REQUEST_TIMEOUT = float(os.environ.get("REBAR_REQUEST_TIMEOUT", "20"))
MAX_INFLIGHT = int(os.environ.get("REBAR_MAX_INFLIGHT", "64"))
_TURN_SLOTS = threading.Semaphore(max(1, MAX_INFLIGHT))
_INFLIGHT = [0]  # requests currently in a handler, for /healthz and /metrics

os.environ.setdefault("REBAR_TOTEM", "1")
CHAT_USER = os.environ.get("REBAR_CHAT_USER", "default")

import rebartools.tool_ctl as tool_ctl  # noqa: E402  (after env + path setup)
import rebartools.rebar_access as rebar_access  # noqa: E402

_CTL = None

# ---------------------------------------------------------------------------
# Decision trace: the model's "thinking" is a fixed pipeline (route, abstain,
# repair, gates), and every step of it is recorded per turn. The last
# decision's events ride on each response as message.trace (structured, for
# programmatic analysis) and the user can type "why" to see the path of the
# previous decision rendered in chat - inspectable, not hidden.
# ---------------------------------------------------------------------------
class _LastTrace(threading.local):
    """The trace of the call running on this thread.

    It was one dict shared by every request, so two replies racing each other
    overwrote one another and a turn could carry the events of the request that
    named its session. The mapping shape is kept because the rest of the file
    reads it that way; only the scope changes.
    """

    def __init__(self):
        self._events = []

    def get(self, key, default=None):
        return self._events if key == "events" else default

    def __getitem__(self, key):
        if key != "events":
            raise KeyError(key)
        return self._events

    def __setitem__(self, key, value):
        if key == "events":
            self._events = value


LAST_TRACE = _LastTrace()

# What a turn costs, measured where the answer is made.
#
# REBAR's model is byte-level: one token is one byte, so the usage block on the
# wire is already a byte count. What it does not say is whether a model was
# involved, and there are two different questions there:
#
#   did a model run      the decoder's own hit and miss counters moved across
#                        the turn; on a machine with a checkpoint they move
#                        during routing too, so this does NOT mean the model
#                        wrote the answer
#   did the model shape  the result carries proposed_by, which the pipeline sets
#   the answer           only when a repair from the decoder was adopted
#
# Both are reported, because a figure that called the first one "the answer was
# written by the engine" would overstate what this product does.
#
# Neither path has a prompt cache: the engine is rules, and the decoder repairs
# one short sentence at a time, so no byte is charged at a discount and a figure
# here cannot be a cached number wearing the independent one's name. That still
# has to be said out loud rather than left to be inferred, because the cost study
# the review cites reported 0.42 where the honest figure was 7.97 by evaluating
# one long session, and a reader of this report is entitled to know which of the
# two it is instead of assuming the worse one.
_COST_PATHS = ("harness", "engine", "decoder")
COST = {name: {"turns": 0, "promptBytes": 0, "completionBytes": 0,
               "wallMs": 0.0, "proposedTurns": 0} for name in _COST_PATHS}
_COST_LOCK = threading.Lock()
_DEC_SEEN = [None]  # the decoder's counter total at the end of the last turn


def _decoder_counts():
    """The decoder's counter total, without importing or loading it."""
    dec = sys.modules.get("intent_decoder")
    if dec is None:
        return None
    try:
        st = dec.stats()
    except Exception:
        return None
    return int(st.get("hits") or 0) + int(st.get("misses") or 0)


def _note_turn(path, ptok, ctok, ms, proposed=False):
    """Charge one turn to the path that answered it.

    A None path means work it out from the decoder's counters: they are what
    moved if a model ran, and a turn that moved them is the only one charged to
    the decoder. With no decoder module there is no model to run, which is the
    ordinary state of a machine with no checkpoint.

    proposed is a separate fact: the decoder's repair was adopted into the
    answer. A turn can run the model and carry no proposal, and the difference
    is the difference between "the model ran" and "the model decided".
    """
    if path is None:
        now = _decoder_counts()
        seen = _DEC_SEEN[0]
        if now is None:
            path = "engine"
        else:
            moved = (now > seen) if seen is not None else (now > 0)
            path = "decoder" if moved else "engine"
            _DEC_SEEN[0] = now
    bucket = COST.get(path) or COST["engine"]
    with _COST_LOCK:
        bucket["turns"] += 1
        bucket["promptBytes"] += int(ptok or 0)
        bucket["completionBytes"] += int(ctok or 0)
        if proposed:
            bucket["proposedTurns"] += 1
        if ms is not None:
            bucket["wallMs"] = round(bucket["wallMs"] + float(ms), 1)


def _cost_payload():
    """What answers have cost, and what they did not.

    The figure that matters is `modelFreeShare`: how often a turn was answered
    with no model at all. It is stated in the same units the wire uses, and the
    counters behind it are the decoder's own, so the number cannot drift away
    from what the process did.
    """
    with _COST_LOCK:
        paths = {name: dict(bucket) for name, bucket in COST.items()}
    turns = sum(p["turns"] for p in paths.values())
    model_turns = paths["decoder"]["turns"]
    free = turns - model_turns
    return {
        "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(STARTED)),
        "turns": turns,
        "tier": _tier_payload(),
        "paths": paths,
        "modelTurns": model_turns,
        "decoderProposed": paths["decoder"]["proposedTurns"],
        "modelFreeTurns": free,
        "modelFreeShare": round(free / float(turns), 3) if turns else None,
        "basis": ("one token is one byte. A turn is charged to the decoder when "
                  "its counters moved, which says a model ran, not that it "
                  "wrote the answer; decoderProposed counts the turns where a "
                  "decoder repair was adopted and did shape it. Only a turn "
                  "with no model run costs no model tokens, and modelFreeShare "
                  "is that share. Harness turns are tool decisions and carry "
                  "no wall time. Nothing is cached: neither path keeps a "
                  "prompt cache, so every byte is charged once and no figure "
                  "here is a discounted one."),
        "reset": "kept in memory, cleared by a restart",
    }


def _learning_payload(limit=10):
    """What the loop has learned to answer without asking the model again.

    A lesson is a phrasing whose repair the gates accepted once, kept with the
    count of how many times it has answered since. The count is the point of the
    payload: a phrasing that has answered forty times is part of how this person
    writes, one that answered once was a typo, and only the difference between
    them says whether continuous learning is earning anything. No lesson here is
    a claim about the model's opinion: each was replayed against the records as
    they stood, and a lesson that stops holding is dropped the moment it is
    tried, so `lessons` counts what is still true.
    """
    rows = ctl().learned_repairs()
    return {
        "lessons": len(rows),
        "limit": ctl().REPAIR_LIMIT,
        "earned": len([r for r in rows if int(r.get("used") or 0) > 0]),
        "answeredTotal": sum(int(r.get("used") or 0) for r in rows),
        "mostUsed": rows[:limit],
        "store": os.path.join(ctl().data, "learned_repairs.json"),
        "forget": ("POST this path + /forget with {\"phrase\": \"...\"} to drop "
                   "one, or {\"all\": true} to drop every lesson"),
    }


def _tier_payload():
    """Which tier of inference this process can use, and whether it loaded.

    Tier 0 is the engine alone. Tier 1 adds the optional intent decoder, asked
    only when the engine cannot read a sentence. It is reported from the process
    rather than from the unit file: a checkpoint named and a checkpoint loaded
    are different states, and only the second one can answer anything.
    """
    dec = sys.modules.get("intent_decoder")
    counters = None
    if dec is not None:
        try:
            counters = dec.stats()
        except Exception as e:
            counters = {"error": "%s: %s" % (type(e).__name__, e)}
    ckpt = (os.environ.get("REBAR_INTENT_CKPT") or "").strip()
    return {
        "declared": 1 if os.environ.get("REBAR_DECODER") == "1" else 0,
        "checkpoint": ckpt or None,
        "checkpointPresent": bool(ckpt) and os.path.exists(ckpt),
        "decoderImported": dec is not None,
        "decoderCounters": counters,
        "reset": "counters are the decoder's own, in memory",
    }


WHY_RE = re.compile(
    r"^\s*(?:why|trace|show your work|show me the trace|"
    r"how did you decide(?: that)?)\s*[?.!]*\s*$", re.I)

# DSH rides uploaded files as handle text naming the durable local copy
# ("verbatim read-only copy saved at <path>"); the model files those
# copies into its searchable documents tree
FILE_HANDLE_RE = re.compile(
    r'\[File "([^"]+)" \((\d+) bytes, sha256:[0-9a-f]+\): '
    r'verbatim read-only copy saved at "([^"]+)"\.[^\]]*\]')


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


def _mcp_turn(controller, text, tools, messages):
    """Decide this turn over the harness's own tool list. Never raises.

    Returns None to leave the turn to the record tools and the web, which is
    also what happens when the flag is off or the module is missing."""
    if not MCP_TOOLS or mcp_client is None:
        return None
    try:
        # the model's own tools answer first. They are the verifiable ones, and
        # a record query must never be answered by a harness tool that merely
        # shares a word with it - "what time is my meeting" is a meetings
        # query, not a clock reading.
        if controller.route(text) is not None:
            return None
    except Exception:                           # pragma: no cover - defensive
        pass
    try:
        allow = mcp_client.read_allow(controller)
    except Exception:                           # pragma: no cover - defensive
        allow = None
    try:
        declared = mcp_client.read_harmless(controller)
    except Exception:                           # pragma: no cover - defensive
        declared = []
    if tools:
        # the journal is the only place that shows whether the harness is
        # actually offering tools on this turn - silence here means it is not.
        # The second count is the policy's doing, so a tool the model "should"
        # have reached but did not says so here rather than looking broken.
        kept = len(tools)
        try:
            kept = len(mcp_client.allowed(tools, allow, declared))
        except Exception:                       # pragma: no cover - defensive
            pass
        sys.stderr.write("mcp: %d harness tools offered, %d permitted by "
                         "policy\n" % (len(tools), kept))
        if not kept:
            sys.stderr.write("mcp: policy hid every offered tool - mcp_allow "
                             "in the settings, or REBAR_MCP_ALLOW, decides "
                             "what is reachable (default is reads only)\n")
    try:
        return mcp_client.turn(controller, text, tools, messages,
                               allow=allow, harmless=declared)
    except Exception as e:                      # pragma: no cover - defensive
        sys.stderr.write("mcp turn failed: %s\n" % e)
        return None


def format_trace():
    """The last decision's path, rendered for the chat."""
    evs = LAST_TRACE.get("events") or []
    if not evs:
        return ("Nothing to explain yet - ask me something first.")
    lines = ["How I decided your last message:", ""]
    for i, e in enumerate(evs, 1):
        lines.append(format_event_line(i, e))
    lines.append("")
    lines.append("(the thinking is a fixed pipeline - route, abstain, "
                  "repair, gates - every step above is replayable and "
                  "none of it is hidden)")
    return "\n".join(lines)


def _diagram_envelope(text):
    """Re-emit mermaid fences as JSON-marked diagram blocks: the native
    harness renders ```diagram {"type":"diagram","mermaid":...} fences as
    rendered diagrams, enabling text -> diagram -> text answers. Plain
    OpenAI consumers still see the full mermaid source inside the JSON."""
    def repl(m):
        return ("```diagram\n"
                + json.dumps({"type": "diagram", "mermaid": m.group(1)},
                             ensure_ascii=False)
                + "\n```")
    return re.sub(r"```mermaid[^\n]*\n([\s\S]*?)\n```", repl, text)


def _say(kind, text, limit=300):
    """Bounded human log line.

    The full echo of every reply is what turned a 2000 turn bench into 9.7 MB
    of journal, so the gist is capped and the whole thing is opt-in. The
    structured line from handle_one_request carries the facts (code, ms, tool,
    request id); this line carries the sentence a person reads.
    """
    s = str(text)
    if os.environ.get("REBAR_VERBOSE_LOG") == "1":
        limit = 1 << 20
    if len(s) > limit:
        s = "%s ... [%d chars]" % (s[:limit], len(s))
    sys.stderr.write("%s rebar-api %s: %s\n"
                     % (time.strftime("%H:%M:%S"), kind, s))


def ctl():
    global _CTL
    if _CTL is None:
        reg = None
        rp = os.environ.get("REBAR_REGISTRY")
        if rp:  # bench instances serve a generated enterprise registry
            with open(rp) as fh:
                reg = json.load(fh)
        # REBAR_POLICY='module:factory' lets the harness inject its access
        # policy; unset = default open (single-user workspace isolation).
        # A configured policy that fails to load refuses to boot - it
        # never silently downgrades to open.
        pol = rebar_access.load_policy()
        _CTL = tool_ctl.ToolCtl(
            user=CHAT_USER, data=os.environ.get("REBAR_DATA_ROOT") or None,
            registry=reg, policy=pol)
    return _CTL


_STATED_MONTHS = ("January", "February", "March", "April", "May", "June", "July",
                  "August", "September", "October", "November", "December")


def _since(rec):
    """How long a stated fact has been true, when the sentence said so.

    A fact taught as "my home town is montevideo since 2019" began before this
    conversation, and the window the record carries says so. Answering "your home
    town is montevideo" takes the person's words for the date and then drops
    them, which reads as an engine that did not listen.
    """
    raw = str((rec or {}).get("stated_since") or "")
    if len(raw) < 10:
        return ""
    year, month = raw[:4], raw[5:7]
    if raw[5:10] == "01-01":
        # they said a year, so a month nobody mentioned is not invented back
        return " since %s" % year
    try:
        name = _STATED_MONTHS[int(month) - 1]
    except (ValueError, IndexError):
        return " since %s" % year
    return " since %s %s" % (name, year)


def _kv_md(rec):
    """One record as a markdown attribute line: **field:** `value`.

    The store keeps the moment a record became true, and a raw timestamp in a
    list line is noise: "valid_from: 2026-12-08T19:14:10.199874" on a shopping
    item tells nobody anything. It is shown as a date, under the name a person
    would use, because the day a thing was recorded is provenance and the
    microseconds are not.
    """
    kv = []
    # what a record IS comes first: "item: milk · bought: True" reads as a list,
    # while alphabetical order led every line with its flag
    lead = [k for k in ("item", "title", "name") if k in rec]
    for k in lead + [k for k in sorted(rec) if k not in lead]:
        v = rec[k]
        if k == "id" or isinstance(v, (dict, list)):
            continue
        if isinstance(v, (str, int, float)) and str(v) != "":
            name = "since" if k == "valid_from" else k
            if isinstance(v, str) and len(v) > 10 and v[4] == "-" \
                    and v[7] == "-" and v[10] == "T":
                v = v[:10]
            kv.append("**%s:** `%s`" % (name, v))
    return " · ".join(kv)


def render(r):
    """handle() dict -> chat text, natively markdown: subjects bold, values
    and code-ish tokens in backticks, record sets as bullet lists. The GUI
    renders markdown; a raw curl consumer sees standard md source, which is
    the terminal lingua franca anyway."""
    st = r.get("status")
    if st == "smalltalk":
        return r.get("reply", "")
    if st == "declined":
        return "Declined - nothing was changed."
    if st == "done" and r.get("tool") == "help" and r.get("action") == "card":
        out = ["Here is everything I do - every line is a command you can "
               "type:"]
        for c in r.get("card") or []:
            sec = c.get("section", "")
            if "text" in c and "example" not in c:
                out.append("- **%s** - %s" % (sec, c["text"]))
                continue
            ex = '`%s`' % c.get("example", "")
            tail = ""
            if c.get("then"):
                tail += " then `%s`" % c["then"]
            if c.get("end"):
                tail += " | `%s`" % c["end"]
            out.append("- **%s** - %s%s" % (sec, ex, tail))
            if c.get("names"):
                out.append("  tools: %s" % ", ".join(c["names"]))
        return "\n".join(out)
    if st == "done" and r.get("tool") == "status" and r.get("action") == "card":
        out = ["Workspace: **%s**." % r.get("user", "?")]
        docs = r.get("docs")
        if docs:
            if "files" in docs:
                out.append("Documents loaded: **%s** (%d files, %.1f KB)."
                           % (docs.get("source"), docs.get("files", 0),
                              (docs.get("bytes") or 0) / 1e3))
            else:
                out.append("Documents registered: **%s** (%s)."
                           % (", ".join(docs.get("source") or []) or "?",
                              docs.get("note", "")))
        else:
            out.append("No document archive loaded - say "
                       "`read the documents in <folder>`.")
        nonzero = {k: v for k, v in (r.get("counts") or {}).items() if v}
        out.append("On record: %s."
                   % (", ".join("%s %d" % kv for kv in sorted(nonzero.items()))
                      or "nothing yet"))
        out.append("Pending confirm: %s." % (r.get("pending") or "none"))
        return "\n".join(out)
    if r.get("tool") == "jobs" and (r.get("reply") or r.get("note")):
        # the standing-job scheduler answers through reply/note; the jobs TOOL
        # (applications) does not, and swallowing it here returned an empty
        # message for every "log a job" create
        return r.get("reply") or r.get("note", "")
    if st == "done" and r.get("tool") == "settings" and "auto_web" in r:
        if r.get("auto_web"):
            return ("**Web on miss: on**\n\nWhen routing and the decoder "
                    "both find nothing, the question is looked up on the "
                    "web as a last resort. Nothing is recorded, the page "
                    "is cited, and the answer says it came from a lookup.")
        return ("**Web on miss: off**\n\nAn unmatched request stays a "
                "refusal - no network lookup happens unless you ask for "
                "one. The switch sits in the composer tool row.")
    if st == "plan_repair":
        pl = r.get("plan") or []
        base = "**One step needs you:** %s" % r.get("question", "")
        if pl:
            base += "\n\n" + "\n".join(pl)
        return base
    if st == "done" and r.get("tool") == "plan" \
            and isinstance(r.get("plan"), list):
        act = r.get("action")
        pl = r.get("plan") or []
        if act == "cancel":
            return "Plan cancelled - no further steps run."
        if act == "paused":
            return ("Plan paused - a step was left unconfirmed.\n\n"
                    + "\n".join(pl) + "\n\nSay **continue** to pick it up.")
        if act == "complete":
            return ("All steps done:\n\n" + "\n".join(pl))
        return ("Current plan:\n\n" + "\n".join(pl))
    if st == "done" and r.get("action") == "register":
        nouns = ", ".join(r.get("nouns", {}).get("specific", [])) or "none yet"
        return ("Registered the **%s** tool - keywords: %s; record nouns: %s.\n"
                "Try: \"add the <thing> to my %s\"."
                % (r.get("tool"), ", ".join(r.get("keywords", [])),
                   nouns, r.get("tool")))
    if st == "done" and r.get("action") == "unregister":
        return ("Removed the **%s** tool from the registry. Its records and "
                "journal stay on disk (%s)."
                % (r.get("tool"), r.get("archive", "")))
    if st == "conflict":
        srcs = r.get("source")
        if isinstance(srcs, list) and srcs:
            return ("**Conflict on file:** %s\n\nSources: %s"
                    % (r.get("value", ""), ", ".join("*%s*" % s for s in srcs)))
        if srcs:
            return "**Conflict on file:** %s *(source: %s)*" % (r.get("value", ""), srcs)
        return "**Conflict on file:** %s" % r.get("value", "")
    if st == "done" and r.get("tool") == "pr":
        act = r.get("action")
        if act == "diff":
            t = r.get("totals") or {}
            fl = r.get("files") or []
            lines = ["Changed vs %s: %d files (+%d/-%d)."
                     % (r.get("base"), t.get("files", 0),
                        t.get("plus", 0), t.get("minus", 0))]
            if not fl:
                lines.append("The working tree is clean vs %s - "
                             "nothing to summarize." % r.get("base"))
            for f in fl[:12]:
                kind = {"A": "new", "M": "modified",
                        "D": "deleted"}[f.get("status", "M")]
                bit = "- %s (%s, +%d/-%d)" % (f.get("path"), kind,
                                              f.get("plus", 0),
                                              f.get("minus", 0))
                fu = f.get("functions") or {}
                tags = []
                if fu.get("added"):
                    tags.append("functions added: "
                                + ", ".join(fu["added"][:6]))
                if fu.get("changed"):
                    tags.append("functions changed: "
                                + ", ".join(fu["changed"][:6]))
                if fu.get("removed"):
                    tags.append("functions removed: "
                                + ", ".join(fu["removed"][:6]))
                if tags:
                    bit += " - " + "; ".join(tags)
                lines.append(bit)
            if len(fl) > 12:
                lines.append("(%d more files)" % (len(fl) - 12))
            return "\n".join(lines)
        if act == "review":
            fs = r.get("findings") or []
            head = ("Diff review vs %s: %d changed, %d deleted file(s)."
                    % (r.get("base"), r.get("changed_files", 0),
                       r.get("deleted_files", 0)))
            if r.get("clean") or not fs:
                return head + "\nNo new findings on changed lines."
            lines = [head + " %d findings on changed lines."
                     % r.get("total_findings", len(fs))]
            for f in fs:
                loc = ("line %d" % f["line"]) if f.get("line") else "file-level"
                code = (" (%s)" % f["code"]) if f.get("code") else ""
                lines.append("- [%s] %s %s%s: %s"
                             % (f["engine"], f.get("file") or "", loc,
                                code, f.get("message", "")))
            if r.get("engines_na"):
                lines.append("Not run (unavailable): %s."
                             % ", ".join(r["engines_na"]))
            return "\n".join(lines)
        if act == "triage":
            fl = r.get("files") or []
            lines = ["Triage over %d python files - top %d by "
                     "deterministic risk (engine findings and structure "
                     "only; scores are explainable weights, not model "
                     "opinions):" % (r.get("scanned", 0), len(fl))]
            if r.get("ruff_na"):
                lines.append("ruff unavailable - structure facts only.")
            for f in fl:
                bd = f.get("breakdown") or {}
                lines.append("- %s (risk %d): ruff %d, structure %d, "
                             "%d lines"
                             % (f["path"], f.get("score", 0),
                                bd.get("ruff", 0), bd.get("structure", 0),
                                bd.get("loc", 0)))
                for m in (f.get("top") or [])[:3]:
                    lines.append("    - %s" % m)
            if not fl:
                lines.append("No python files flagged - nothing with "
                             "findings or structure risk.")
            return "\n".join(lines)
        if act == "todos":
            items = r.get("items") or []
            lines = ["TODO inventory: %d items in %s."
                     % (r.get("total", 0), r.get("repo", ""))]
            for it in items[:15]:
                lines.append("- %s:%d %s: %s"
                             % (it.get("file"), it.get("line", 0),
                                it.get("tag"), it.get("text", "")))
            if len(items) > 15:
                lines.append("(%d more)" % (len(items) - 15))
            if r.get("capped"):
                lines.append("(scan capped)")
            return "\n".join(lines)
    if st == "done" and r.get("tool") == "outline":
        lines = ["%s (%d lines)" % (r.get("file"), r.get("lines", 0))]
        if r.get("docstring"):
            lines.append('"%s"' % r["docstring"])
        if r.get("imports"):
            lines.append("imports: %s" % ", ".join(r["imports"]))
        for c in (r.get("classes") or [])[:8]:
            lines.append("class %s (line %d): %s"
                         % (c["name"], c["line"],
                            ", ".join(c["methods"]) or "no methods"))
        for f in (r.get("functions") or [])[:20]:
            lines.append("def %s(%d args) - %d lines from line %d"
                         % (f["name"], f["args"], f["span"], f["line"]))
        return "\n".join(lines)
    if st == "done" and r.get("tool") == "tests":
        g = r.get("gate") or {}
        if r.get("smoke_only"):
            head = ("Test file %s written for %s from SIGNATURES alone - "
                    "no test template in this codebase matches, so the "
                    "whole file is primitive-annotation smoke tests."
                    % (r.get("out"), r.get("target_stem")))
        else:
            head = ("Test file %s written for %s by copying the "
                    "codebase's own test style (%s), subject %s -> %s."
                    % (r.get("out"), r.get("target_stem"),
                       (r.get("template") or "?").split("/")[-1],
                       r.get("subject"), r.get("target_stem")))
        lines = [head]
        if r.get("smoke_added"):
            lines.append("Smoke tests appended for %d uncovered "
                         "function(s): %s - a smoke test's whole "
                         "assertion is 'it can be called'."
                         % (len(r["smoke_added"]),
                            ", ".join(r["smoke_added"])))
        if r.get("covered"):
            lines.append("Already referenced by existing tests (%d): %s."
                         % (len(r["covered"]), ", ".join(r["covered"])))
        if r.get("smoke_skipped"):
            lines.append("Not smoke-derivable (%d): %s."
                         % (len(r["smoke_skipped"]),
                            ", ".join("%s (%s)" % (s["fn"], s["reason"])
                                      for s in r["smoke_skipped"])))
        if not g.get("parses"):
            lines.append("GATE REFUSED: the generated file does not parse "
                         "- do not use it.")
        elif "rc" in g:
            lines.append("Gate (pytest on a materialized copy): %s passed, "
                         "%s failed, %s error(s)."
                         % (g.get("passed", 0), g.get("failed", 0),
                            g.get("errors", 0)))
        else:
            lines.append("Gate: %s" % (g.get("output") or "not run"))
        if not r.get("smoke_only"):
            lines.append("Copied and renamed, nothing invented: %d tokens "
                         "renamed (%s). The copied assertions are the "
                         "template's - adapt them to the target's real "
                         "behavior."
                         % (r.get("tokens_renamed", 0),
                            ", ".join("%s->%s" % kv
                                      for kv in (r.get("map") or
                                                 {}).items())))
        return "\n".join(lines)
    if st == "done" and r.get("tool") == "assemble":
        g = r.get("gate") or {}
        lines = ["Assembled %s from %d templates (%s): %d blocks, %d "
                 "lines, %d imports merged from %d."
                 % (r.get("out"), len(r.get("sources") or []),
                    " + ".join(r.get("sources") or []),
                    r.get("blocks", 0), r.get("lines", 0),
                    r.get("imports_emitted", 0),
                    r.get("imports_in_sources", 0))]
        if not g.get("parses"):
            lines.append("GATE REFUSED: does not parse - do not use it.")
        else:
            pf = g.get("pyflakes")
            lines.append("Gate: parses%s."
                         % (", pyflakes clean" if g.get("clean")
                            else "; pyflakes: %s" % (pf or "na")))
        lines.append("Union of template blocks under one rename map (%d "
                     "tokens renamed) - byte-identical copies, nothing "
                     "invented; duplicate names are refused, not "
                     "shadowed."
                     % r.get("tokens_renamed", 0))
        return "\n".join(lines)
    if st == "done" and r.get("tool") == "plan":
        sc = r.get("score") or {}
        steps = r.get("steps") or []
        lines = ["Plan '%s' compiled: %d/%d steps resolved "
                 "(score %.2f), %d files, %d lines. Renames: %s%s"
                 % (r.get("name"), sc.get("resolved", 0), sc.get("steps", 0),
                    sc.get("fraction", 0.0), sc.get("files", 0),
                    sc.get("lines", 0),
                    ", ".join("%s->%s" % kv
                              for kv in (r.get("renames") or {}).items())
                    or "none",
                    " (strings included)" if r.get("everywhere") else "")]
        for s in steps:
            if s.get("status") == "done":
                info = s.get("info") or {}
                extra = ", ".join("%s %s" % (k, info[k])
                                  for k in ("tokens_renamed", "lines",
                                            "blocks", "smoke_added",
                                            "flags", "binaries")
                                  if k in info)
                lines.append("  done     %s -> %s%s"
                             % (s.get("line"),
                                ", ".join(s.get("files") or [])
                                or "(analysis only)",
                                " (%s)" % extra if extra else ""))
            else:
                lines.append("  UNRESOLVED %s -- %s"
                             % (s.get("line"), s.get("detail")))
        for c in r.get("conflicts") or []:
            lines.append("  CONFLICT %s already produced; the earlier "
                         "step wins -- %s"
                         % (c.get("file"), c.get("line")))
        for s in steps:
            if s.get("chained"):
                lines.append("  CHAINED %s consumed an earlier step's "
                             "artifact" % s.get("line"))
        fit = r.get("fit")
        if fit:
            lines.append("Fit vs issue: %d%% keyword coverage%s -- %s"
                         % (round(fit.get("coverage", 0) * 100),
                            " (FLAGGED)" if fit.get("flagged") else "",
                            ("MISSING: " + ", ".join(fit.get("missing")
                                                      or []))
                            if fit.get("missing")
                            else "all issue keywords present"))
        if r.get("scratch"):
            lines.append("Chained artifacts under %s (removed from the "
                         "archive after compilation)." % r["scratch"])
        lines.append("Note: " + r.get("note", ""))
        return "\n".join(lines)
    if st == "done" and r.get("tool") == "hunt":
        fl = r.get("flags") or []
        lines = ["Hunted %s against %s: %s (%d matched the target's "
                 "identifiers, %d parsed), %d identifiers checked, "
                 "%d with corpus evidence."
                 % (r.get("target"), r.get("corpus"),
                    ("%d of %d corpus python files walked"
                     % (r.get("corpus_walked", 0),
                        r.get("corpus_files", 0)))
                    if r.get("corpus_walked") not in (
                            None, r.get("corpus_files"))
                    else "%d corpus python files" % r.get("corpus_files", 0),
                    r.get("scanned", 0),
                    r.get("parsed", 0), len(r.get("idents") or []),
                    len(r.get("evidence_idents") or []))]
        if not fl:
            lines.append("No flags - nothing contradicts the corpus "
                         "evidence (mixed corpora flag nothing).")
        for f in fl:
            if f.get("kind") == "guard":
                ev = f.get("example") or {}
                lines.append("FLAG %s:%d  %s"
                             % (r.get("target"), f.get("line"),
                                f.get("code")))
                lines.append(
                    "     %s: %d corpus uses, %.0f%% inside '%s' - "
                    "this one is '%s'. Corpus example: %s   (%s:%s)"
                    % (f.get("ident"), f.get("corpus_total"),
                       100 * (f.get("pct") or 0), f.get("dominant"),
                       f.get("shape"), ev.get("code", ""),
                       ev.get("file", ""), ev.get("line", "")))
            else:
                lines.append("FLAG %s in %s  -  %s"
                             % (f.get("ident"), f.get("func"),
                                f.get("note", "")))
        conf = r.get("confirmed") or {}
        if conf:
            lines.append("Confirmed corpus-dominant shapes: %s."
                         % ", ".join("%s x%d" % kv
                                     for kv in sorted(conf.items())))
        if r.get("note"):
            lines.append("Note: %s" % r.get("note"))
        return "\n".join(lines)
    if st == "done" and r.get("tool") == "debug":
        if r.get("ok"):
            return ("Tests: all green - %s passed (%s)."
                    % (r.get("passed", 0), r.get("summary", "")))
        lines = ["Tests: %d passed, %d failed."
                 % (r.get("passed", 0), r.get("failed", 0))]
        for f in (r.get("failures") or [])[:5]:
            lines.append("- %s: %s" % (f.get("test"), f.get("exception")))
            for fr in (f.get("frames") or [])[:6]:
                tag = []
                if fr.get("in_uncommitted_diff"):
                    tag.append("line is in your UNCOMMITTED diff")
                if fr.get("last_commit"):
                    tag.append("last touched by %s" % fr["last_commit"])
                lines.append("    %s:%d %s%s"
                              % (fr.get("file"), fr.get("line"),
                                 fr.get("code") or "",
                                 "  [%s]" % "; ".join(tag) if tag else ""))
        if not (r.get("failures") or []):
            lines.append("Summary: %s" % (r.get("summary") or ""))
        return "\n".join(lines)
    if st == "done" and r.get("tool") == "docstrings":
        lines = ["Docstring coverage: %s%% (%d of %d public defs have "
                 "docstrings; %d missing; %d source files scanned"
                 "%s)."
                 % (r.get("coverage_pct"), r.get("total_public", 0)
                    - r.get("missing", 0), r.get("total_public", 0),
                    r.get("missing", 0), r.get("scanned", 0),
                    (", %d test files excluded"
                     % r["test_files_excluded"])
                    if r.get("test_files_excluded") else "")]
        for f in (r.get("files") or [])[:10]:
            lines.append("- %s: %d/%d undocumented: %s"
                         % (f["path"].split("/")[-1], f["missing"],
                            f["total"], ", ".join(f["items"][:6])))
        return "\n".join(lines)
    if st == "done" and r.get("tool") == "review":
        fs = r.get("findings") or []
        engines = ", ".join(sorted((r.get("counts") or {}).keys())) or \
            "the engines"
        if r.get("clean") or not fs:
            return ("%s %s (%s): clean - no findings from %s."
                    % ("Security review of" if r.get("mode") == "security"
                       else "Reviewed", r.get("file"),
                       "%d files" % r.get("lines", 0)
                       if r.get("ext") == "tree"
                       else "%s lines" % r.get("lines", 0),
                       engines))
        lines = ["%s %s (%s): %d findings%s."
                 % ("Security review of" if r.get("mode") == "security"
                    else "Reviewed", r.get("file"),
                    "%d files" % r.get("lines", 0)
                    if r.get("ext") == "tree"
                    else "%s lines" % r.get("lines", 0),
                    r.get("total_findings", len(fs)),
                    " (bandit rules)" if r.get("mode") == "security"
                    else "")]
        if r.get("ext") == "tree":
            for f, n in (r.get("counts") or {}).items():
                lines.append("- %s: %d findings" % (f, n))
        for f in fs:
            loc = ("line %d" % f["line"]) if f.get("line") else "file-level"
            code = (" (%s)" % f["code"]) if f.get("code") else ""
            lines.append("- [%s] %s %s%s: %s"
                         % (f["engine"], f.get("file") or "", loc, code,
                            f.get("message", "")))
        if r.get("engines_na"):
            lines.append("Not run (unavailable): %s."
                         % ", ".join(r["engines_na"]))
        if r.get("total_findings", len(fs)) > len(fs):
            lines.append("(showing %d of %d)" % (len(fs),
                                                  r["total_findings"]))
        return "\n".join(lines)
    if (st == "done" and r.get("tool") == "skeleton"
            and r.get("action") != "scaffold"):
        # copy+rename generation: code plus an explicit provenance ledger -
        # the response must never imply invented logic
        ren = ", ".join("%s->%s" % kv for kv in r.get("renames", {}).items())
        prov = ("%d lines from %s; %d identifier tokens renamed (%s) across "
                "%d lines%s; the rest is a byte-identical copy. Every byte is "
                "copied or substituted - nothing is generated."
                % (r.get("lines", 0), r.get("template", ""),
                   r.get("tokens_renamed", 0), ren or "file name only",
                   r.get("changed_lines", 0),
                   "; strings included in the substitution"
                   if r.get("strings") else ""))
        s = r.get("summary") or {}
        head = "Generated %s from %s." % (r.get("new_name"), r.get("template"))
        if s.get("docstring"):
            head += " It is %r." % s["docstring"]
        if s.get("defs"):
            head += " Structure: %s." % "; ".join(s["defs"][:8])
        if r.get("text_mode"):
            head += (" Text template: identifier-boundary renaming only - "
                     "no structure is parsed or understood; the body "
                     "logic is the template's, renamed.")
        else:
            head += (" The structure is understood (names, signatures), not "
                     "the meaning - the body logic is the template's, renamed.")
        v = r.get("verify") or {}
        if v.get("undefined") is False:
            prov += (" Gate FLAGGED: %s"
                     % "; ".join((v.get("errors") or ["undefined names"])[:2]))
        elif v.get("undefined") is True:
            prov += " Gate: undefined names clean (pyflakes)."
        if r.get("text_mode"):
            prov += (" Syntax check: %s."
                     % ("bash -n ok" if r.get("validated") is True
                        else "n/a (no parser for this kind)"))
            bh = r.get("behavior") or {}
            if bh.get("verified") is True:
                prov += (" Behavior: verified equal to the template on a "
                         "sample input.")
            elif bh.get("verified") is False:
                prov += " Behavior: DIFFERS from the template."
            elif bh:
                prov += (" Behavior: not verified (%s)."
                         % (bh.get("note") or "no sample run"))
            prov += (" Text template: identifier-boundary renaming, "
                     "strings included.")
        for warn in r.get("warnings") or []:
            prov += " MEASURED HAZARD - %s" % warn
        fence = r.get("lang") if r.get("text_mode") else "python"
        return "%s\n\n```%s\n%s\n```\n\n%s" % (
            head, fence, r.get("code", ""), prov)
    if (st == "done" and r.get("tool") == "skeleton"
            and r.get("action") == "scaffold"):
        fs = r.get("files") or []
        rows = []
        for x in fs:
            mark = {True: "ok", False: "FAILED", None: "n/a"}[x.get("validated")]
            rows.append("  %-52s %5d lines  %-7s %s" % (
                x.get("out", ""), x.get("lines", 0), mark,
                ("%d renamed" % x["renamed"]) if x.get("renamed") else "copy"))
        ren = ", ".join("%s->%s" % kv
                        for kv in (r.get("renames") or {}).items()) or "file names only"
        head = ("Boilerplated %d files (%d lines) as '%s' from %s:\n%s\n\n"
                "Renames: %s%s. %d tokens renamed in total. Validation: "
                "%d parse ok, %d FAILED, %d not checkable here.%s\n"
                "Every byte is copied or substituted - nothing is generated. "
                "Bodies keep the templates' logic, renamed; the full file "
                "contents ride along in the response for extraction"
                "%s."
                % (len(fs), r.get("total_lines", 0), r.get("new_name"),
                   r.get("source"), "\n".join(rows), ren,
                   " (strings included)" if r.get("strings") else "",
                   r.get("tokens_renamed", 0), r.get("validated_ok", 0),
                   r.get("validated_bad", 0),
                   len(fs) - (r.get("validated_ok", 0)
                              + r.get("validated_bad", 0)),
                   (" Skipped %d non-text files: %s."
                    % (len(r["skipped"]), ", ".join(r["skipped"][:5])))
                   if r.get("skipped") else "",
                   ("; %d binary assets byte-identical (base64)"
                    % r["binaries"]) if r.get("binaries") else ""))
        for warn in r.get("warnings") or []:
            head += "\nMEASURED HAZARD - %s" % warn
        if r.get("validated_bad"):
            head = "WARNING: %d files failed validation.\n\n" % \
                r["validated_bad"] + head
        g = r.get("gate") or {}
        if g and not g.get("error"):
            bits = []
            if g.get("undefined_bad"):
                bits.append("undefined names FLAGGED in %d files"
                            % g["undefined_bad"])
            elif g.get("undefined_ok"):
                bits.append("undefined names clean (%d files)"
                            % g["undefined_ok"])
            for k, lbl in (("import_smoke", "import smoke"),
                           ("entry", "entry import")):
                if g.get(k) is True:
                    bits.append("%s ok" % lbl)
                elif g.get(k) is False:
                    bits.append("%s FAILED" % lbl)
            if bits:
                head += "\nGate: %s." % "; ".join(bits)
            for e in (g.get("errors") or [])[:3]:
                head += "\n  gate says: %s" % e
            t = g.get("tests")
            if isinstance(t, dict):
                head += "\nTests (L5): %s%s" % (
                    "passed" if t.get("ok") else "FAILED",
                    (" - %s" % t["summary"]) if t.get("summary") else "")
                if t.get("excerpt"):
                    head += "\n  first failure: %s" % t["excerpt"]
        ceg = r.get("cegis")
        if ceg:
            head += ("\nCEGIS repair: dropped %s after the gate named "
                     "them; %d pass(es)%s."
                     % (", ".join(d["segment"] for d in ceg["dropped"]),
                        ceg["passes"],
                        " - gate now clean" if ceg.get("terminated_clean")
                        else " - gate still flagged"))
        return head
    if st == "done" and r.get("tool") == "docs":
        act = r.get("action")
        if act == "ingest":
            sk = r.get("skipped") or []
            if r.get("documents_only"):
                # a repo-wide read must always state its scope - the bare
                # "Read and ready." variant would hide what was indexed
                base = ("Read and ready - %d document files indexed from %s."
                        % (r.get("files", 0), r.get("source", "")))
            else:
                # varied confirmation: same facts, different words - a fixed
                # reply reads like a machine, variety reads like attention
                base = random.choice([
                    "Read and ready.",
                    "Read and ready - %d files indexed from %s."
                    % (r.get("files", 0), r.get("source", "")),
                    "Read and ready. %d files from %s are in."
                    % (r.get("files", 0), r.get("source", "")),
                    "Done - %d files read and indexed, ready when you are."
                    % r.get("files", 0),
                ])
            if sk:
                base += " Skipped %d unreadable: %s" % (
                    len(sk), ", ".join(s["file"] for s in sk[:5]))
            if r.get("documents_only"):
                base += (" (documents only - the folder holds 100+ document"
                         " files, so code was left out)")
            if r.get("note"):
                base += ". %s" % r["note"]
            return base
        if act == "save":
            files = r.get("files") or []
            return ("Saved with the **%s** - %s. It is searchable "
                    "now." % (r.get("folder", "documents"),
                              ", ".join("`%s`" % f for f in files[:5])))
        if act == "receive":
            files = r.get("files") or []
            return ("Filed %s to the searchable inbox. %s"
                    % (", ".join("`%s`" % f for f in files[:5]),
                       r.get("note", "")))
        if act == "query":
            src = r.get("source")
            v = r.get("value", "")
            if v.startswith("**") or "\n" in v:
                # markdown whatis answer: title, meta line, bullets - the
                # sources are cited inside, a trailing "(source: X)" would
                # land after the ask-back line and read as noise
                return v
            if isinstance(src, str) and " > " in src and v and \
                    src.split(" > ")[0] == v:
                # the answer IS the file, so citing the file again says
                # nothing; the half of the citation worth reading is where in
                # the document it was read
                return "%s (read from %s)" % (
                    v, " > ".join(src.split(" > ")[1:]))
            return "%s%s" % (v, " (source: %s)" % src if src else "")
        if act == "forget":
            mem = r.get("memory") or {}
            gone = mem.get("forgotten")
            name = r.get("document")
            if name:
                # one file: the answer names it, because "cleared" over an
                # archive of many documents does not tell the owner which one
                if gone:
                    return ("%s is forgotten, and %d remembered section%s went "
                            "with it."
                            % (name, gone, "" if gone == 1 else "s"))
                if mem.get("reason") == "off":
                    return ("%s is forgotten. Memory is switched off in this "
                            "deployment, so nothing was removed from it." % name)
                return "%s is forgotten. Nothing was remembered from it." % name
            if gone:
                return ("Document archive cleared, and %d remembered "
                        "section%s went with it."
                        % (gone, "" if gone == 1 else "s"))
            if mem.get("reason") == "off":
                # a zero over a store nobody consulted would read as an empty
                # memory rather than as a missing one
                return ("Document archive cleared. Memory is switched off in "
                        "this deployment, so nothing was removed from it.")
            return "Document archive cleared. Nothing was remembered from it."
        if act == "diagram":
            src = r.get("source")
            return ("```mermaid\n%s\n```\n\nA grounded outline of **%s** from *%s* "
                    "- each point is a sentence of the archived text, nothing "
                    "invented." % (r.get("value", ""), r.get("subject", ""),
                                   src or "the archive"))
    if st == "ask":
        return r.get("question", "") + " " + r.get("note", "")
    if st == "pending_confirm":

        note = r.get("note", "")
        action = r.get("action", "")
        head = {"create": "I'm ready to record this",
                "edit": "I'm ready to update this",
                "delete": "I'm ready to remove this"}.get(action, "Needs your confirmation")
        # A destructive confirmation has to name what it would destroy. The
        # fallback used to be the tool, which produced "I'm ready to remove
        # this: procedures" and asked a person to approve an action against a
        # whole archive. The record is the subject; the tool is only where it
        # lives, and saying where matters most for a delete.
        rec = r.get("record") or {}
        named = str(rec.get("item") or rec.get("title") or "").strip()
        if note:
            body = note
        elif named and action == "delete":
            body = "%s (in %s)" % (named, r.get("tool", ""))
        elif named:
            body = named
        else:
            body = r.get("tool", "")
        if body and not body.endswith((".", "!", "?")):
            body += "."
        out = ("**%s:** %s\n\nReply **confirm** to go ahead, or **decline** to cancel."
               % (head, body))
        if r.get("plan"):
            out += ("\n\n*Plan progress (step %d of %d):*\n%s"
                    % (r.get("plan_step", 0), len(r["plan"]),
                       "\n".join(r["plan"])))
        return out
    if st == "abstain":
        reason = r.get("reason", "")
        friendly = {
            "nonexistent": "I have nothing on record for that.",
            "no_record": ("I don't have that on record - nothing you have "
                          "told me covers it, so I won't guess or look it "
                          "up on the web."),
            "ambiguous": "That is ambiguous on file - several entries match, so I won't guess.",
            "no_tool": "That's out of my scope - I don't have a tool for that.",
            "tool_ambiguous": "That request could route to more than one tool - can you be more specific?",
            "no_subject": "I couldn't tell what this is about, so I did nothing.",
            "no_value": "I couldn't tell what to record, so I did nothing.",
            "secret_refused": "I don't store secrets - nothing was recorded.",
            "nothing_pending": "There is nothing waiting for confirmation.",
            "no_field": "I don't hold what that question needs, so I didn't guess.",
            "comparison": "That asks for two numbers at once, so I didn't guess.",
            "no_stock": "I don't track what you have on hand, so I didn't answer "
                        "from something else.",
        }
        base = friendly.get(reason, "I won't answer that (%s)." % reason)
        if reason == "ambiguous" and r.get("question"):
            # the engine already built the concrete disambiguation ask
            # ("Which one do you mean: X (date); Y (date)?") - surfacing it
            # beats the generic "several entries match" wording, which
            # lies when only one record is on file
            base = r["question"]
        det = r.get("detail")
        out = "%s%s" % (base, "\n\n*(%s)*" % det if det else "")
        note = (r.get("advice") or "").strip()
        if note and note not in out:
            # a refusal that says what would work is the difference between a
            # dead end and a rephrase, and the engine already wrote the exit.
            # Only advice, never a detail note: "closest: dentist" is noise to
            # someone who asked about their office wifi.
            out += "\n\n%s" % note
        if reason == "no_tool":
            # every refusal is a dead end unless it names the exit:
            # point at the help card, which teaches the canonical grammar
            out += ("\n\nSay **help** to see everything I can do, or "
                    "**search the web for it** to look it up online.")
        return out
    if st == "done" and r.get("tool") == "web":
        # live fetch, extractive summary with numbered citations: say
        # both, so the user never mistakes a web result for something on
        # record. A last-resort lookup (the switch was on and routing
        # placed nothing) says so, with the query that actually left
        # the box
        body = r.get("value", "")
        if r.get("summary"):
            body = "%s\n\n**Sources**\n%s" % (r["summary"],
                                              r.get("sources") or "")
        if r.get("resort"):
            note = ("Last resort: neither a tool nor a repair fit, so the "
                    "question left for the web; fetched live through the "
                    "local search proxy and nothing was recorded.")
            head = "**Web answer, last resort - %s:**"
        else:
            note = ("Fetched live through the local search proxy; nothing "
                    "was recorded.")
            head = "**Web lookup - %s:**"
        return "%s\n\n%s\n\n*%s*" % (head % r.get("query", "?"), body, note)
    if st == "done":
        act = r.get("action")
        if act == "query":
            recs = r.get("records", [])
            past = r.get("past") or []
            if past:
                # the question was about the past, so the past is the answer.
                # Printing today's value with the history underneath answers a
                # different question than the one asked.
                said = []
                for p in past[:3]:
                    since = p.get("since")
                    said.append("your **%s** was `%s`%s; it is `%s` now."
                                % (p.get("title", "?"), p.get("was", ""),
                                   (" (true from %s)" % since) if since else "",
                                   p.get("now", "")))
                return "**Before:** " + " ".join(said)
            if not recs:
                return "I have nothing on record for that."
            # identical rows collapse to one line with a count. Fifteen records
            # that print the same thing are one fact repeated, and a wall of
            # repeats reads as a bug while hiding the number that matters. The
            # count keeps the information; only the repetition goes.
            lines = []
            seen = {}
            for rec in recs:
                if "value" in rec:  # facts: topic bold, value in code
                    line = "- **%s**: `%s`%s" % (rec.get("title", "?"),
                                                 rec["value"], _since(rec))
                else:
                    line = "- %s" % _kv_md(rec)
                seen[line] = seen.get(line, 0) + 1
                if seen[line] == 1:
                    lines.append(line)
            out = [("%s *(x%d)*" % (ln, seen[ln])) if seen[ln] > 1 else ln
                   for ln in lines]
            # the header says which arithmetic answered the question, so a
            # count question gets a count, a spending question gets a total, a
            # grouping question gets a breakdown and an extreme question gets
            # the cheapest or the dearest row. None of it is invented here:
            # every figure was computed over exactly these rows before the text
            # was written.
            agg = r.get("aggregate")
            n = r.get("count", len(recs))
            groups = r.get("groups") or []
            # A note is what the answer knows about its own figure that the
            # figure cannot say: which word narrowed it, and - when a word was
            # read to another - which word was read. Dropping it here left the
            # count to carry that alone, so a total over rows the person did not
            # spell looked like a total over the rows they did.
            tail_note = ("\n*%s*" % r["note"]) if r.get("note") else ""
            if agg == "group" and groups:
                show = r.get("show") or "sum"
                body = []
                for g in groups:
                    many = "" if g.get("count") == 1 else "s"
                    if show == "count":
                        body.append("- `%s`: %d record%s"
                                    % (g.get("key"), g.get("count"), many))
                    else:
                        body.append("- `%s`: %g across %d record%s"
                                    % (g.get("key"), g.get("sum") or 0,
                                       g.get("count"), many))
                return ("**By %s:**\n" % r.get("groupBy", "value")
                        + "\n".join(body) + tail_note)
            extreme = r.get("extreme") or {}
            if extreme.get("kind"):
                label = ("Cheapest" if extreme["kind"] == "min"
                         else "Most expensive")
                rec = extreme.get("record") or {}
                if "value" in rec:
                    line = "- **%s**: `%s`" % (rec.get("title", "?"),
                                               rec["value"])
                else:
                    line = "- %s" % _kv_md(rec)
                return ("**%s: %g** among %d matching record%s:\n%s%s"
                        % (label, extreme.get("value") or 0, n,
                           "" if n == 1 else "s", line, tail_note))
            if agg == "count":
                head = "**%d matching record%s:**" % (n, "" if n == 1 else "s")
            elif agg == "sum" and r.get("sum") is not None:
                head = ("**Total: %g** across %d matching record%s:"
                        % (r["sum"], n, "" if n == 1 else "s"))
            else:
                head = "**On record:**"
            return head + tail_note + "\n" + "\n".join(out)
        if act == "create":
            rec = r.get("record", {})
            if "value" in rec:  # facts
                if r.get("named_subject"):
                    # the record is about someone other than its owner, so the
                    # possessive would say "your ana" about a person the owner
                    # taught about rather than about themselves
                    return "Got it - I'll remember: **%s** is `%s`%s." % (
                        rec.get("title", "?"), rec["value"], _since(rec))
                return "Got it - I'll remember: your **%s** is `%s`%s." % (
                    rec.get("title", "?"), rec["value"], _since(rec))
            return "Done - recorded.\n\n- %s" % _kv_md(rec)
        if act in ("edit", "delete", "mark"):
            rec = r.get("record", {})
            verb = "updated" if act == "edit" else ("removed" if act == "delete" else "marked")
            if act == "delete" and "value" in rec:
                # a removal is not a new value: say what was there and stop
                return ("Done - removed: your **%s** was `%s`."
                        % (rec.get("title", "?"), rec["value"]))
            if "value" in rec:
                return "Done - %s: your **%s** is now `%s`." % (
                    verb, rec.get("title", "?"), rec["value"])
            return "Done - %s.\n\n- %s" % (verb, _kv_md(rec))
    return json.dumps(r, ensure_ascii=False)


def ui_metadata(r, text=""):
    """handle() dict -> renderable affordances for a chat harness. The
    OpenAI-compatible body stays valid; the harness reads message.ui.

    Policy: the model already knows WHY it answered, so the metadata
    states the source instead of guessing.
      * cite   - the answer came from an archive file ("what you're
                 looking for is here": label is the file, path opens it)
                 or from the Totem notes layer
      * button - a next message the gates already understand: confirm /
                 decline for a pending mutation, the user's own command
                 narrowed by a candidate's date for an ambiguity, a tool
                 name to break a route tie, help for a refusal
      * hint   - the intent decoder repaired the phrasing (proposed_by)
    Every button sends a bare command; the payload replays through
    handle() like any typed message, so nothing here can bypass the
    confirm gates or the validators."""
    if not isinstance(r, dict):
        return []
    st = r.get("status")
    ui = []
    if st == "pending_confirm":
        ui.append({"kind": "button", "label": "Confirm",
                   "send": "confirm", "style": "primary"})
        ui.append({"kind": "button", "label": "Decline",
                   "send": "decline", "style": "muted"})
    elif st == "abstain":
        reason = r.get("reason")
        if reason == "ambiguous":
            for cand in (r.get("candidates") or [])[:4]:
                label = str(cand)
                if text and " (" in label:
                    # the user's own command narrowed by this record's
                    # date resolves to exactly one record - verified:
                    # "cancel the meeting with Sam (2026-12-07)" hits
                    # the specific delete gate
                    send = "%s%s" % (text, label[label.index(" ("):])
                else:
                    send = label
                ui.append({"kind": "button", "label": label,
                           "send": send, "style": "choice"})
        elif reason == "tool_ambiguous":
            for name in (r.get("candidates") or [])[:4]:
                ui.append({"kind": "button", "label": "Use the %s tool" % name,
                           "send": str(name), "style": "choice"})
        elif reason == "no_tool":
            ui.append({"kind": "button", "label": "Show me what you can do",
                       "send": "help", "style": "muted"})
            # a question the model cannot answer from its own tools can
            # still leave for the web - but privacy is routing policy:
            # the button carries the explicit web phrasing, the model
            # never fires a network lookup on its own
            qtext = (text or "").strip().rstrip(" ?!.")
            if qtext and ((text or "").strip().endswith("?") or re.match(
                    r"^(?:who|what|when|where|which|why|how|whose)\b",
                    qtext.lower())):
                ui.append({"kind": "button",
                           "label": "Search the web for this",
                           "send": "search the web for %s" % qtext,
                           "style": "choice"})
    if r.get("tool") == "web" and r.get("source"):
        ui.append({"kind": "cite", "label": "web: %s" % r.get("query", ""),
                   "path": r.get("source"), "detail": "live fetch"})
    elif r.get("tool") == "docs" and r.get("source"):
        src = r.get("source")
        label = os.path.basename(str(src)) or str(src)
        ui.append({"kind": "cite", "label": label, "path": src,
                   "detail": r.get("subject") or ""})
    elif r.get("source") in ("totem", "fact-rescue"):
        ui.append({"kind": "cite", "label": "your Totem notes",
                   "detail": "facts mirrored from the memory layer"})
    if r.get("downloads"):
        # A file the engine made for this answer: the harness downloads it
        # from its path; nothing here can be pointed anywhere the engine did
        # not just write it.
        for d in r["downloads"]:
            if not isinstance(d, dict) or not d.get("path"):
                continue
            ui.append({"kind": "download",
                       "label": d.get("label")
                       or ("Download %s" % str(d.get("format") or "file").upper()),
                       "path": d["path"], "format": d.get("format")})
    if r.get("export_offer"):
        # The list came with an offer; the buttons are bare commands the
        # gates already understand, replayed like typed messages.
        ui.append({"kind": "button", "label": "CSV",
                   "send": "download the last list as csv",
                   "style": "choice"})
        ui.append({"kind": "button", "label": "XLSX",
                   "send": "download the last list as xlsx",
                   "style": "choice"})
    if r.get("proposed_by"):
        ui.append({"kind": "hint",
                   "label": ("phrasing repaired earlier and replayed from what "
                             "it taught"
                             if r.get("proposed_by") == "learned repair"
                             else "phrasing repaired by the intent decoder")})
    return ui


COMPACTION_MARK = "acting as a compaction engine"
_MACHINE_PREFIXES = ("time sampled while preparing turn",
                     "generate the session title")


def compaction_checkpoint(messages):
    """Mechanical checkpoint for DSH's compaction requests. The model cannot
    condense semantics, but the raw conversation rides in the request: the
    human turns and recent answers are preserved verbatim (truncated) in the
    exact section structure the harness requires, so a compaction of a REBAR
    session never loses content."""
    humans, answers = [], []
    for m in messages or []:
        role = (m.get("role") or "").lower()
        c = str(m.get("content") or "").strip()
        if not c or COMPACTION_MARK in c:
            continue
        if c.lower().startswith(_MACHINE_PREFIXES):
            continue
        (humans if role == "user" else answers if role == "assistant" else []).append(c)

    def uniq(seq, n):
        out = []
        for x in seq:
            if x not in out:
                out.append(x)
            if len(out) >= n:
                    break
        return out

    def bullet(x, cap=400):
        x = " ".join(x.split())
        return ("- %s" % x) if len(x) <= cap else ("- %s..." % x[:cap])

    L = ["## Primary Request and Intent",
         bullet(humans[0], 500) if humans else "- (none)",
         "",
         "## Key Technical Concepts",
         "- (none)",
         "",
         "## Files and Code",
         "- (none)",
         "",
         "## Errors and Fixes",
         "- (none)",
         "",
         "## Pending Jobs",
         "- (none)",
         "",
         "## Current Work"]
    recent = uniq(humans[-8:], 5)
    for h in recent:
        L.append(bullet("Human: " + h))
    for a in uniq(answers[-5:], 3):
        L.append(bullet("Assistant: " + a))
    if not humans and not answers:
        L.append("- (none)")
    L += ["", "## Next Step", "- (none)", "", "## Critical Context"]
    mids = [h for h in humans[1:] if h not in recent]
    for h in uniq(mids, 10):
        L.append(bullet(h, 300))
    if not mids:
        L.append("- (none)")
    return "\n".join(L)


DSH_NOTICE_RE = re.compile(r"^\s*time sampled while preparing turn\b", re.I)
# the harness can wrap that same per-turn notice (and other turn-local
# metadata) in <system-reminder> tags - a wrapped user-role message is
# never the human's command
SYS_REM_RE = re.compile(r"^\s*<system-reminder>.*</system-reminder>\s*$",
                        re.I | re.S)


def extract_user_text(messages):
    # The harness appends its per-turn time notice AFTER the user's text as
    # another user-role message; picking the last one verbatim answered the
    # notice ("Ready.") and silently dropped the user's actual command.
    # Skip every harness notice; fall back to one only when nothing else
    # exists (handle() then answers it directly, as the DSH flow expects).
    notice = None
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        c = m.get("content")
        if isinstance(c, list):  # OpenAI multimodal shape
            c = " ".join(x.get("text", "") for x in c if isinstance(x, dict))
        c = _normalize(c or "")
        if SYS_REM_RE.match(c):
            # a wrapped user-role message is NEVER the human's command:
            # per-turn time notices, runtime context, AGENTS.md, skill
            # catalogs and compaction checkpoints all ride this wrapper.
            # Keep one only as the last-resort fallback so handle()
            # answers a reminder-only turn gracefully.
            if notice is None:
                notice = re.sub(
                    r"<system-reminder>|</system-reminder>", "", c).strip()
            continue
        if DSH_NOTICE_RE.match(c):
            if notice is None:
                notice = c
            continue
        return c
    return notice or ""


def _normalize(text):
    # Chat front-ends wrap paths in backticks and words in bold; both break the
    # engine's regexes (a trailing backtick makes the path fail os.path.exists,
    # "**Read**" breaks the verb spacing). Strip paired backticks and
    # double-asterisk bold only - single asterisks (math like 2*3) survive.
    text = re.sub(r"`+([^`]*)`+", r"\1", text)
    text = re.sub(r"\*{2,}([^*]+)\*{2,}", r"\1", text)
    return text


def _records_payload():
    """Everything the model keeps right now, for the harness panels.

    Read-only and tool-agnostic: each registered tool reports its fields, its
    actions and its recent records, so a client draws any tool without knowing
    that tool's shape in advance."""
    c = ctl()
    tools = {}
    total = 0
    for name, t in sorted((getattr(c, "tools", None) or {}).items()):
        fields = t.get("fields") or {}
        try:
            rows = c._load(name) or []
        except Exception:
            rows = []
        money = {}
        for f, ty in fields.items():
            if ty != "money":
                continue
            s = 0.0
            for r in rows:
                try:
                    s += float(r.get(f) or 0)
                except (TypeError, ValueError):
                    pass
            money[f] = round(s, 2)
        tools[name] = {"fields": list(fields.keys()), "actions": t.get("actions") or [],
                       "count": len(rows), "money": money, "records": rows[-60:]}
        total += len(rows)
    return {"user": getattr(c, "user", "default"), "total": total, "tools": tools}


# The four memory systems the model keeps, in the order a person would look for
# them. A record is not memory: records are the deterministic store and are read
# straight from their archives, while these are the things the model was told or
# learned, which is why they are reported separately and with their evidence.
MEMORY_CLASSES = ("factual", "episodic", "procedural", "documentary")
# The name a portable copy carries, the same one memory_import reads. Kept here
# so an export states it without importing the reader; memory_import_test.py
# holds the two equal.
MEMORY_FORMAT = "rebar.memory/v1"


def _memory_class(item):
    """Which of the four systems one remembered thing belongs to.

    The writers used two spellings for the same idea, memory:<class> on the
    episodic and documentary layers and a bare name on the other two, so both
    are read here. The writers were brought into line with each other, and this
    still understands items written before that, which is the only reason the
    tag names are checked twice.
    """
    tags = [str(t) for t in (item.get("tags") or [])]
    for tag in tags:
        if tag.startswith("memory:"):
            name = tag.split(":", 1)[1]
            if name in MEMORY_CLASSES:
                return name
    meta = item.get("metadata") or {}
    if str(meta.get("memory") or "") in MEMORY_CLASSES:
        return str(meta.get("memory"))
    for bare, name in (("fact", "factual"), ("procedure", "procedural"),
                       ("episode", "episodic"), ("document", "documentary")):
        if bare in tags:
            return name
    return "other"


def _memory_item(item):
    """One remembered thing, in the shape a panel or an export needs.

    Every field is read from what the store returned; nothing is inferred and
    nothing is summarised, so a person reading this sees the claim, its class,
    its tags and the files it came from.
    """
    return {
        "id": item.get("id"),
        "class": _memory_class(item),
        "type": item.get("type"),
        "title": item.get("title"),
        "statement": item.get("statement"),
        "tags": item.get("tags") or [],
        "confidence": item.get("confidence"),
        "verifiedAt": item.get("verifiedAt") or item.get("verified_at"),
        "createdAt": item.get("createdAt") or item.get("created_at"),
        "validFrom": item.get("validFrom") or item.get("valid_from"),
        "validTo": item.get("validTo") or item.get("valid_to"),
        "evidence": [e.get("path") for e in (item.get("evidence") or [])
                     if isinstance(e, dict) and e.get("path")],
    }


def _receipt(res):
    """What a figure rests on, so a stranger can repeat the arithmetic.

    Only the evidence: the rows, the shape the question asked for, the field the
    figure is about and the figure itself. No prose and no model output, because
    none of that can be checked and all of it can be admired.

    verify_answer.py already checks that the records an answer cites are the
    ones in the archive. This covers the other half: that the number an answer
    states is the one those records produce. Both halves are needed, since a
    real record and a wrong total is the failure that matters most.
    """
    if not isinstance(res, dict) or res.get("status") != "done":
        return None
    rows = res.get("records")
    if not isinstance(rows, list) or not rows:
        return None
    shape = res.get("aggregate")
    out = {"tool": res.get("tool"), "shape": shape, "rows": rows}
    if shape == "count":
        out["claimed"] = res.get("count", len(rows))
        return out
    if shape == "sum":
        if res.get("sum") is None or not res.get("sumField"):
            return None
        out["field"] = res["sumField"]
        out["claimed"] = res["sum"]
        return out
    if shape in ("min", "max"):
        extreme = res.get("extreme") or {}
        if extreme.get("value") is None or not extreme.get("field"):
            return None
        out["field"] = extreme["field"]
        out["claimed"] = extreme["value"]
        out["record"] = extreme.get("record")
        return out
    if shape == "group":
        groups = res.get("groups")
        if not isinstance(groups, list) or not groups:
            return None
        out["groupBy"] = res.get("groupBy")
        out["moneyField"] = res.get("sumField")
        out["claimed"] = groups
        return out
    return None


def _memory_export_item(item):
    """One remembered thing, with everything needed to put it back.

    The panel shape is deliberately small; a portable copy cannot be. Metadata is
    what a type's rules are checked against and evidence is what a claim rests
    on, so both travel with their content instead of as a bare path that only
    works inside the store they came from.
    """
    out = _memory_item(item)
    out["metadata"] = item.get("metadata") or {}
    out["provenance"] = item.get("provenance") or []
    out["scope"] = item.get("scope")
    out["importance"] = item.get("importance")
    out["assertedBy"] = item.get("assertedBy") or item.get("asserted_by")
    out["evidenceDetail"] = [e for e in (item.get("evidence") or [])
                             if isinstance(e, dict)]
    return out


def _memory_is_past(item):
    """Whether a memory is something that was true rather than something that is.

    The store keeps a superseded statement so an as-of read can still find it,
    and its own search returns those rows even when stale ones were not asked
    for, so a panel listing both values as current would be the exact lie this
    system exists to avoid. The judgement is made here, and what was set aside is
    counted rather than hidden, because a memory that quietly vanished is the
    other way to be wrong about the past.
    """
    if str(item.get("status") or "") in ("superseded", "expired", "retired"):
        return True
    return not _valid_at(item, datetime.datetime.now(datetime.timezone.utc))


def _memory_payload(limit=60, full=False, history=False):
    """What REBAR remembers, read-only, for the panels and for export.

    The store is the one totem_client.default_project() names: the owner's own,
    beside the rest of their data, never the coding agent's engineering memory.
    When the mirror is off this says so rather than reporting an empty memory,
    because "nothing remembered" and "not remembering at all" are different
    answers and only one of them is about the person's data.
    """
    out = {"store": None, "user": getattr(ctl(), "user", "default"),
           "total": 0, "past": 0,
           "classes": {name: 0 for name in MEMORY_CLASSES},
           "items": [], "error": None}
    try:
        from totem_client import default_project
        out["store"] = default_project()
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    client = getattr(ctl(), "_totem", lambda: None)()
    if client is None:
        out["error"] = "the memory mirror is off, so nothing is written or read"
        return out
    # Ask for the rows that stopped being true as well, whatever the caller asked
    # to see. The store quietly stops offering a closed window to a plain search,
    # so a panel that did not ask would report nothing set aside, and a person
    # reading it could not tell "I never knew that" from "I used to think so".
    want = limit if history else max(limit * 2, 40)
    try:
        hits = client.memory_search(query="", tags=["rebar"], limit=want,
                                    include_expired=True,
                                    include_stale=True) or []
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    items = []
    past = 0
    for hit in hits:
        if not history and _memory_is_past(hit):
            past += 1
            continue
        items.append(_memory_export_item(hit) if full else _memory_item(hit))
    for item in items:
        if item["class"] in out["classes"]:
            out["classes"][item["class"]] += 1
    out["items"] = items[:limit] if not history else items
    out["total"] = len(out["items"])
    out["past"] = past
    return out


def _memory_export():
    """A portable copy of the memory, so it can leave with its owner.

    Plain JSON with a format and a timestamp, no database handle and no path
    into the store, so it can be imported elsewhere or read by eye. The limit is
    high on purpose: an export that silently stops at sixty items would be a lie
    about what was exported.
    """
    doc = _memory_payload(limit=1000, full=True, history=True)
    return {"format": MEMORY_FORMAT,
            "exportedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "store": doc["store"], "user": doc["user"],
            "classes": doc["classes"], "count": doc["total"],
            "error": doc["error"], "items": doc["items"]}




# What shape of question wants what kind of memory. A "when" wants the events
# that happened, a "how do I" wants the rule somebody settled, and a plain "who
# is" wants the fact. Order matters: the contract question below carries both
# "what is" and "contract", and the document is what it is really asking about.
_RECALL_WANTS = (
    (("when ", "when did", "when was", "last time", "how long ago"), "episodic"),
    (("how do i", "how should i", "how to", "what do i do"), "procedural"),
    (("where in the", "which section", "what does the", "contract", "manual",
      "document", "paperwork"), "documentary"),
    (("who ", "who is", "what is", "what's", "how much", "do i have"), "factual"),
)


def _recall_wants(question):
    """The kind of memory a question is shaped like, or None when it is vague.

    A preference, never a filter: the store is the only thing that knows what it
    has, and a question can be answered by a class it did not ask for.
    """
    low = " %s " % (question or "").strip().lower()
    for cues, name in _RECALL_WANTS:
        for cue in cues:
            if cue in low:
                return name
    return None


def _recall_when(item):
    """The moment a memory is about, as the store recorded it."""
    for key in ("validFrom", "createdAt"):
        stamp = item.get(key)
        if stamp:
            return str(stamp)
    return None


_RECALL_STOP = set("""a an and are as at be but by did do does for from had has
have i if in into is it its last me my of on or so that the their them then
there these they this to was we were what when where which who why will with
you your about after before much many""".split())


def _recall_words(text):
    """The words a question carries that could name something."""
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower())
            if len(w) >= 4 and w not in _RECALL_STOP]


# Everyday equivalents, for asking the store a second way.
#
# The store matches words. A question that shares none with a memory returns
# nothing, however plainly it means the same thing: "what is my slogan" against
# a memory titled motto. This is a curated lexicon rather than a model, small
# enough to read, free to run on the owner's own machine, and wrong in ways a
# person can see and take out. Embeddings are the general answer and the store
# has a table for them; this is what can be trusted today.
_SYNONYMS = {
    "slogan": ("motto",), "motto": ("slogan",),
    "network": ("wifi",), "wifi": ("network",),
    "medicine": ("meds", "pills", "tablets"), "meds": ("medicine", "pills"),
    "tablets": ("medicine", "pills"), "pills": ("medicine", "meds"),
    "doctor": ("dentist", "clinic"), "dentist": ("doctor", "teeth"),
    "clinic": ("doctor", "surgery"),
    "car": ("van", "vehicle"), "vehicle": ("car", "van"), "van": ("car",),
    "spend": ("spent", "paid", "cost"), "spent": ("spend", "paid", "cost"),
    "paid": ("spend", "spent", "cost"), "cost": ("spent", "price"),
    "price": ("cost", "paid"), "bought": ("spend", "paid", "order"),
    "bill": ("invoice", "receipt"), "invoice": ("bill", "receipt"),
    "receipt": ("bill", "invoice"),
    "home": ("house", "flat"), "house": ("home", "flat"),
    "phone": ("mobile",), "mobile": ("phone",),
    "job": ("work",), "work": ("job",),
    "birthday": ("born",), "born": ("birthday",),
    "wife": ("spouse", "partner"), "husband": ("spouse", "partner"),
    "partner": ("spouse",), "spouse": ("wife", "husband", "partner"),
    "sister": ("sibling",), "brother": ("sibling",),
    "email": ("mail", "inbox"), "mail": ("email", "inbox"),
    "bank": ("account",), "account": ("bank",),
    "insurance": ("policy",), "policy": ("insurance",),
}


def _recall_expand(words):
    """The question's words plus everyday equivalents, as one string.

    One step only, and only out of words the question already carries: a chain
    would drift away from what was asked. The result is used both to probe the
    store and to test overlap, because a memory reached through an equivalent
    word would otherwise be fetched and then dropped for sharing no word with
    the sentence as it was spoken.
    """
    tokens = _recall_words(words)
    extra = []
    for word in tokens:
        for other in _SYNONYMS.get(word, ()):
            if other not in tokens and other not in extra:
                extra.append(other)
    return " ".join(tokens + extra)


def _recall_overlap(question, item):
    """Which of the question's words this memory actually contains.

    The store's own search is generous and will return a memory that shares no
    word with the question. Retrieval that always answers something cannot say
    "nothing is remembered", so a memory with no shared word is dropped rather
    than ranked last.
    """
    hay = " ".join([str(item.get("title") or ""),
                    str(item.get("statement") or ""),
                    " ".join(str(t) for t in (item.get("tags") or []))]).lower()
    return [w for w in _recall_words(question) if w in hay]


def _recall_score(question, item, rank, wants, shared=()):
    """Score one memory against one question, and say why it scored.

    The reasons travel with the score so a person can argue with the order
    instead of with a number. Nothing here asks a model: the same question
    returns the same order every time.
    """
    score = 1.0 / (rank + 1)
    why = ["found by search at rank %d" % (rank + 1)]
    if shared:
        score += 0.05 * len(shared)
        why.append("shares %s" % ", ".join("'%s'" % w for w in shared[:3]))
    if wants and item.get("class") == wants:
        # Large on purpose. A one-rank lexical gap is worth more than a small
        # bonus, and then a "when did I last buy olive oil" is answered by the
        # rule about olive oil because its title matches the shop's better. The
        # shape of the question is the strongest evidence about which kind of
        # memory answers it; the rest of the score orders within that.
        score += 0.9
        why.append("the question is shaped like %s" % wants)
    conf = item.get("confidence")
    if isinstance(conf, (int, float)):
        score += 0.15 * max(0.0, min(1.0, float(conf)))
        why.append("confidence %.2f" % float(conf))
    when = _recall_when(item)
    if when:
        try:
            stamp = time.strptime(when[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S")
            age = (time.time() - time.mktime(stamp)) / 86400.0
            if 0 <= age < 14:
                score += 0.10
                why.append("within the last two weeks")
        except Exception:
            pass
    return score, why


def _recall_named(item):
    """The subject a memory names after its own, if it names one.

    This is the link rebar writes in its own fields rather than as an edge in the
    store: a fact phrased "sister is Ana" points at the fact about Ana, and the
    pointer is the shape of the sentence, because that is how a person states a
    fact about a person. The store's relation kinds are epistemic (supersedes,
    derived_from, touches) and none of them means "concerns the same subject", so
    an entity edge written there would be a claim the store cannot back.
    """
    statement = str(item.get("statement") or "").strip()
    if " is " not in statement:
        return None
    named = statement.rsplit(" is ", 1)[1]
    for cut in (",", ";", "."):
        named = named.split(cut)[0]
    words = [w for w in _recall_tokens(named)
             if len(w) >= 3 and w not in _RECALL_STOP]
    return words[0] if words else None


def _recall_tokens(text):
    """The plain words of a phrase, in order, without punctuation."""
    return [w for w in "".join(c if c.isalnum() else " "
                               for c in str(text or "").lower()).split() if w]


def _recall_hop(client, question, items):
    """Follow one link out of the best memory, when the question needs it.

    A question can ask about two things at once ("where does my sister work") and
    one memory holds only the first, so the subject named inside that memory is
    looked up as a memory of its own. The hop only runs when the question has a
    part the first memory left open, which keeps an ordinary question from
    dragging in an unrelated memory that happens to be named in the sentence.
    """
    if not items:
        return items, []
    source = items[0]
    asked = set(_recall_words(question))
    if not asked - set(_recall_overlap(question, source)):
        return items, []
    named = _recall_named(source)
    if not named:
        return items, []
    seen = set(i.get("id") for i in items)
    try:
        hits = client.memory_search(query=named, tags=["rebar"], limit=6) or []
    except Exception:
        return items, []
    trailed = []
    for hit in hits:
        if hit.get("id") in seen:
            continue
        item = _memory_item(hit)
        # The link is the subject, so a memory that does not contain it is not
        # what the link points at. The store's search is generous enough to
        # return something on any query, and an unrelated memory arriving with a
        # trail attached would read as evidence it is not.
        if named not in ("%s %s" % (item.get("title") or "",
                                    item.get("statement") or "")).lower():
            continue
        item["when"] = _recall_when(hit)
        item["score"] = 0.0
        item["via"] = "reached through '%s', named in '%s'" % (
            named, source.get("title") or "the memory above")
        item["why"] = [item["via"]]
        trailed.append(item)
        if len(trailed) >= 2:
            break
    return items + trailed, [i["via"] for i in trailed]


def _as_of_moment(text):
    """The moment an as-of read means, or None when it cannot be read.

    A date alone means the end of that day, because "what did I believe on
    1 March" asks about the day and a memory recorded during it was believed by
    its end. A full timestamp is taken as given. Anything else returns None, and
    the caller refuses: a temporal question answered at the wrong moment is
    worse than a temporal question declined.
    """
    raw = str(text or "").strip()
    if not raw:
        return None
    if len(raw) == 10:
        raw += "T23:59:59+00:00"
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        moment = datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    return moment


def _valid_at(item, moment):
    """Whether a memory's own window contains a moment.

    The lower bound is validFrom, falling back to created when the item makes no
    validity claim: that is the closest the store comes to saying "true since",
    and a memory recorded today was not believed last year. The upper bound is
    validTo, which a supersession or a correction sets; an open end means the
    memory still stands. When both are missing the item says nothing about time
    and it is kept, because answering a temporal question by silently dropping a
    memory would hide the one thing this read exists to show.
    """
    start = _as_of_moment(item.get("validFrom") or item.get("createdAt") or "")
    end = _as_of_moment(item.get("validTo") or "")
    if start is not None and start > moment:
        return False
    if end is not None and end <= moment:
        return False
    return True


def _recall(question, limit=6, as_of=None):
    """What is remembered about a question, ranked, with what it rests on.

    Retrieval is the store's own search plus a reranker in this file, so the same
    question returns the same memories in the same order.

    One hop is taken out of the best memory when the question has a part that
    memory left open, because rebar keeps its links between facts in its own
    fields rather than as edges in the store. What the hop reaches arrives with
    the trail that led there rather than folded into the ranking, so a person can
    see which part of an answer came from which memory.

    An as-of read asks the same question of the store as it stood at a moment:
    a memory whose own window does not contain that moment is dropped before
    ranking and counted, because "I believe this now" and "I believed this in
    March" are different claims and only one of them may be true.
    """
    out = {"question": question, "store": None, "asked": 0, "items": [],
           "via": [], "answerable": False, "error": None, "note": None,
           "asOf": None, "dropped": 0, "stale": 0}
    moment = None
    if as_of:
        moment = _as_of_moment(as_of)
        if moment is None:
            out["error"] = ("%r is not a moment this can read: give a date like "
                            "2026-03-01, or a full timestamp" % str(as_of))
            return out
        out["asOf"] = moment.isoformat()
    try:
        from totem_client import default_project
        out["store"] = default_project()
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    client = getattr(ctl(), "_totem", lambda: None)()
    if client is None:
        out["error"] = "the memory mirror is off, so nothing is written or read"
        return out
    words = (question or "").strip()
    if not words:
        out["note"] = "ask a question and this reports what is remembered about it"
        return out
    # Ask the store twice: once with the question as spoken, and once with only
    # the words that could name something. The spoken question is what a person
    # meant; the short one is what a keyword index can match, and asking only the
    # first loses a memory whose subject is one word of a longer sentence.
    probes = [words]
    content = " ".join(_recall_words(words))
    if content and content != words.strip():
        probes.append(content)
    # Third probe: the same words with their everyday equivalents, so a question
    # that shares none with a memory can still reach it. The store is asked, not
    # guessed at, and whatever comes back is scored below like anything else.
    expanded = _recall_expand(words)
    if expanded and expanded not in probes:
        probes.append(expanded)
    hits = []
    seen = set()
    try:
        for probe in probes:
            for hit in (client.memory_search(query=probe, tags=["rebar"],
                                             limit=max(limit * 3, 12),
                                             include_expired=bool(moment))
                        or []):
                key = hit.get("id") or ("%s|%s" % (hit.get("title"), hit.get("statement")))
                if key in seen:
                    continue
                seen.add(key)
                hits.append(hit)
    except Exception as e:
        out["error"] = "%s: %s" % (type(e).__name__, e)
        return out
    out["asked"] = len(hits)
    wants = _recall_wants(words)
    ranked = []
    now = datetime.datetime.now(datetime.timezone.utc)
    for rank, hit in enumerate(hits):
        # The present tense is a moment too. A memory whose own window has ended
        # was not true now, and one a later statement superseded is history
        # rather than fact, so the same arithmetic runs when no as-of was asked
        # for. It is counted under its own name: an as-of read excluding
        # something says what was believed then, and a current read excluding
        # something says what holds now, and letting the two share a counter
        # would make a correction look like a temporal question.
        if not _valid_at(hit, moment if moment is not None else now):
            out["dropped" if moment is not None else "stale"] += 1
            continue
        if moment is None and str(hit.get("status") or "") in (
                "superseded", "expired", "retired"):
            out["stale"] += 1
            continue
        item = _memory_item(hit)
        shared = _recall_overlap(expanded or words, item)
        if not shared:
            continue
        reached = sorted(set(shared) - set(_recall_words(words)))
        if reached:
            # it answers the question through a different word than the one
            # asked with, and the trail says so rather than letting a synonym
            # pass for a plain match
            item["reachedBy"] = reached
        item["confidence"] = hit.get("confidence")
        item["when"] = _recall_when(hit)
        item["score"], item["why"] = _recall_score(words, item, rank, wants, shared)
        item["score"] = round(item["score"], 3)
        if reached:
            # the word that carried it is not the word it was asked with, and the
            # reason line should not read as though the asker had said "motto"
            asked = sorted(set(_recall_words(words)) - set(shared))[:2]
            item["why"].append("reached by '%s', asked with '%s'"
                               % (", ".join(reached), ", ".join(asked) or "?"))
        ranked.append(item)
    ranked.sort(key=lambda i: i["score"], reverse=True)
    out["items"], out["via"] = _recall_hop(client, words, ranked[:limit])
    out["answerable"] = bool(out["items"])
    if not out["items"]:
        if moment is not None and out["dropped"]:
            out["note"] = ("nothing was believed about that on %s; %d memory(s) "
                           "answer the question but only from later"
                           % (out["asOf"], out["dropped"]))
        elif moment is not None:
            out["note"] = "nothing was believed about that on %s" % out["asOf"]
        else:
            out["note"] = "nothing is remembered about that"
    return out


UI_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>REBAR</title>
<style>
body{font-family:system-ui,sans-serif;background:#111;color:#eee;max-width:760px;margin:24px auto;padding:0 12px}
.msg{white-space:pre-wrap;background:#1c1c1c;border-radius:10px;padding:10px 14px;margin:10px 0}
.msg.user{background:#243447;margin-left:60px}
.msg.assistant{margin-right:60px}
.uirow{margin-top:10px;display:flex;gap:10px;flex-wrap:wrap}
button,a.dl{background:#2e6da4;color:#fff;border:0;border-radius:8px;padding:10px 18px;cursor:pointer;text-decoration:none;font-size:15px;font-weight:600;min-height:44px;display:inline-flex;align-items:center}
button:hover,a.dl:hover{background:#3a84c2}
button:active,a.dl:active{transform:translateY(1px)}
button:focus-visible,a.dl:focus-visible{outline:3px solid #9cf;outline-offset:2px}
button:disabled{opacity:.55;cursor:wait;transform:none}
a.dl{background:#2c7a3f}
a.dl:hover{background:#379a4f}
input#key{width:180px}
#bar{display:flex;gap:8px;margin-top:12px}
#text{flex:1;padding:10px;border-radius:8px;border:1px solid #444;background:#1c1c1c;color:#eee}
.cite{color:#9ab;font-size:12px;margin-top:6px}
</style></head><body>
<h2>REBAR</h2>
<div><label>API key <input id="key" type="password"></label></div>
<div id="log"></div>
<div id="bar"><input id="text" placeholder="Ask, or: connect database /path/to/file.db"
 autofocus><button id="send">Send</button></div>
<script>
const log=document.getElementById('log'), txt=document.getElementById('text');
const hist=[];
function bubble(role,content,ui){
  const d=document.createElement('div'); d.className='msg '+role;
  let shown=content||'';
  try{ const j=JSON.parse(shown);
    if(j&&typeof j==='object'&&(j.answer||j.reply)) shown=j.answer||j.reply;
  }catch(e){}
  d.textContent=shown;
  if(ui&&ui.length){
    const row=document.createElement('div'); row.className='uirow';
    for(const u of ui){
      if(u.kind==='button'){
        const b=document.createElement('button'); b.textContent=u.label;
        b.onclick=()=>send(u.send);
        row.appendChild(b);
      }else if(u.kind==='download'){
        const a=document.createElement('a'); a.className='dl';
        a.textContent='\\u2b07 '+u.label; a.download='';
        a.href='/ui/download?file='+encodeURIComponent(u.path.split('/').pop());
        row.appendChild(a);
      }else if(u.kind==='cite'||u.kind==='hint'){
        const s=document.createElement('span'); s.className='cite';
        s.textContent=u.label; row.appendChild(s);
      }
    }
    d.appendChild(row);
  }
  log.appendChild(d); d.scrollIntoView();
}
async function ask(text){
  const key=document.getElementById('key').value;
  const r=await fetch('/v1/chat/completions',{method:'POST',
    headers:{'Content-Type':'application/json',
      ...(key?{'Authorization':'Bearer '+key}:{})},
    body:JSON.stringify({model:'rebar',stream:false,
      messages:hist})});
  if(!r.ok) throw new Error('HTTP '+r.status);
  const j=await r.json();
  const m=j.choices[0].message;
  hist.push({role:'assistant',content:m.content||''});
  bubble('assistant',m.content,m.ui);
}
async function send(text){
  if(!text) return;
  const btn=document.getElementById('send');
  btn.disabled=true; btn.textContent='Working\\u2026';
  hist.push({role:'user',content:text});
  bubble('user',text);
  try{ await ask(text); }catch(e){ bubble('assistant','Error: '+e.message); }
  btn.disabled=false; btn.textContent='Send';
}
document.getElementById('send').onclick=()=>{const t=txt.value.trim();txt.value='';send(t);};
txt.addEventListener('keydown',e=>{if(e.key==='Enter'){document.getElementById('send').click();}});
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # StreamRequestHandler applies this to the connection socket, so every read
    # and write gets a deadline. A connection that says nothing costs one
    # thread for this long, not one thread forever.
    timeout = REQUEST_TIMEOUT

    def log_message(self, fmt, *args):
        sys.stderr.write("%s rebar-api %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def send_response(self, code, message=None):
        """Count every status the server produced, so /metrics is honest."""
        self._code = code
        METRICS.inc("rebar_http_total", {"code": str(code)})
        return BaseHTTPRequestHandler.send_response(self, code, message)

    def handle_one_request(self):
        """Time each request and emit one structured line for it.

        The human lines below ("rebar-api in: ...") say what the model
        decided; this one says how long it took and who asked, which is what
        a p95 has to be computed from. Bounded fields only, so the log stays
        cheap to keep.
        """
        self._code = 0
        self._rid = "%08x" % random.getrandbits(32)
        self._tool = None
        self._idem = ""
        _INFLIGHT[0] += 1
        t0 = time.time()
        try:
            return BaseHTTPRequestHandler.handle_one_request(self)
        finally:
            _INFLIGHT[0] -= 1
            if self._code:
                ms = (time.time() - t0) * 1000.0
                METRICS.observe("rebar_request_seconds", ms / 1000.0,
                                {"path": self._route()})
                rebar_ops.log(rid=self._rid,
                              method=getattr(self, "command", "-") or "-",
                              path=self._route(),
                              code=self._code, ms=round(ms, 1),
                              tool=self._tool)

    def _route(self):
        """A path label with the query stripped, for bounded cardinality."""
        return urllib.parse.urlparse(getattr(self, "path", "/") or "/").path[:40] or "/"

    def _raw(self, code, body, ctype="application/json", headers=None):
        """Send bytes as-is, for /metrics and replayed idempotent answers."""
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", getattr(self, "_rid", ""))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj, headers=None):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", getattr(self, "_rid", ""))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        origin = self.headers.get("Origin") or ""
        # the harness web UI runs on its own loopback port and reads what the
        # model keeps; nothing off this machine may. the socket is bound to
        # 127.0.0.1 already, so this only widens what a local page can see.
        if re.match(r"^http://(127\.0\.0\.1|localhost):\d+$", origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self):
        if not API_KEY:
            return True
        h = self.headers.get("Authorization", "")
        return h == "Bearer %s" % API_KEY

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path == "/ui":
            return self._raw(200, UI_PAGE.encode("utf-8"),
                             "text/html; charset=utf-8")
        if path == "/ui/download":
            # Keyless on loopback like the records reads, and basename-only:
            # the exports directory of this install is the whole surface, so
            # no path a caller names can reach anything the engine did not
            # just write there.
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            name = os.path.basename((qs.get("file") or [""])[0])
            fpath = os.path.join(ctl().data, "exports", name)
            if not name or not os.path.isfile(fpath):
                return self._json(404, {"error": {"message": "no such export"}})
            with open(fpath, "rb") as fh:
                body = fh.read()
            ctype = ("application/vnd.openxmlformats-officedocument."
                     "spreadsheetml.sheet" if name.endswith(".xlsx")
                     else "text/csv")
            return self._raw(200, body, ctype, {
                "Content-Disposition": 'attachment; filename="%s"' % name})
        if path in ("/healthz", "/health"):
            # cheap and unauthenticated on purpose: a supervisor asks often
            # and this answer costs nothing and exposes no record
            return self._json(200, {
                "ok": True, "model": MODEL_ID, "user": CHAT_USER,
                "uptime_s": round(time.time() - STARTED, 1),
                "rss_mb": rebar_ops.rss_mb(),
                "inflight": _INFLIGHT[0],
                # which tier can answer, and whether a model is already in the
                # process: both are read, neither loads anything
                "tier": _tier_payload()["declared"],
                "decoder": ("imported" if sys.modules.get("intent_decoder")
                            else "absent")})
        if path == "/metrics":
            if not self._authorized():
                return self._json(401, {"error": {"message": "bad key"}})
            METRICS.set("rebar_inflight", _INFLIGHT[0])
            METRICS.set("rebar_idempotency_entries", IDEM.count())
            METRICS.set("rebar_rate_keys", RATE.keys())
            METRICS.set("rebar_uptime_seconds", round(time.time() - STARTED, 1))
            METRICS.set("rebar_rss_mb", rebar_ops.rss_mb())
            # only if the decoder is already in this process: the health of a
            # service must not load a model in order to report on it
            dec = sys.modules.get("intent_decoder")
            if dec is not None:
                st = dec.stats()
                METRICS.set("rebar_decoder_cached", st["size"])
                METRICS.set("rebar_decoder_hits", st["hits"])
                METRICS.set("rebar_decoder_misses", st["misses"])
                METRICS.set("rebar_decoder_loaded", 1 if st["loaded"] else 0)
            return self._raw(200, METRICS.render().encode("utf-8"),
                             "text/plain; version=0.0.4; charset=utf-8")
        if path in ("/v1/models", "/models"):
            if not self._authorized():
                return self._json(401, {"error": {"message": "bad key"}})
            return self._json(200, {
                "object": "list",
                "data": [{"id": MODEL_ID, "object": "model", "created": int(time.time()), "owned_by": "rebar"}],
            })
        if path in ("/v1/rebar/records", "/v1/rebar/records/"):
            return self._json(200, _records_payload())
        if path in ("/v1/rebar/memory", "/v1/rebar/memory/"):
            return self._json(200, _memory_payload())
        if path in ("/v1/rebar/memory/export", "/v1/rebar/memory/export/"):
            return self._json(200, _memory_export(), {
                "Content-Disposition":
                    'attachment; filename="rebar-memory.json"'})
        if path in ("/v1/rebar/memory/recall", "/v1/rebar/memory/recall/"):
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            asked = query.get("q") or [""]
            # as of a moment: "what did I believe on 1 March" is a different
            # question from "what do I believe", and only one of the two answers
            # may still be true
            as_of = (query.get("as_of") or [""])[0] or None
            return self._json(200, _recall(asked[0], as_of=as_of))
        if path in ("/v1/rebar/learning", "/v1/rebar/learning/"):
            # keyless on loopback for the same reason the records and memory
            # reads are: it says what this install has learned, not who asked
            return self._json(200, _learning_payload())
        if path in ("/v1/rebar/capabilities", "/v1/rebar/capabilities/"):
            return self._json(200, {"tools": ctl().capabilities()})
        if path in ("/v1/rebar/cost", "/v1/rebar/cost/"):
            # a rate, not a ledger: keyless on loopback like the records and
            # memory reads, because it says what this process has spent and
            # nothing about who asked
            return self._json(200, _cost_payload())
        return self._json(404, {"error": {"message": "not found"}})

    def _mcp_reply(self, cid, created, model, got, sse, stream, ptok):
        """Answer a turn that the harness's own tools decided.

        A `tool_calls` entry is a decision the harness executes. Non-empty text
        is the reported result of a tool that already ran, shown as-is and
        never rewritten. Both wire shapes are served because the request chose
        one and the harness matches on it."""
        calls = got.get("tool_calls") or []
        out = got.get("content") or ""
        reasoning = got.get("trace") or ""
        ctok = len(out.encode("utf-8", "replace"))
        # a tool decision is not a model turn and carries no wall time
        _note_turn("harness", ptok, ctok, None)
        usage = {"prompt_tokens": ptok, "completion_tokens": ctok,
                 "total_tokens": ptok + ctok}
        finish = "tool_calls" if calls else "stop"
        if not stream:
            msg = {"role": "assistant", "content": out,
                   "reasoning_content": reasoning}
            if calls:
                msg["tool_calls"] = calls
            return self._json(200, {
                "id": cid, "object": "chat.completion", "created": created,
                "model": model,
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": finish}],
                "usage": usage})
        if sse is None:
            return None
        if reasoning:
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "choices": [{"index": 0,
                              "delta": {"reasoning_content": reasoning},
                              "finish_reason": None}]})
        if calls:
            # the streamed delta carries an index per call, which the wire
            # format expects even for a single call
            delta = [dict(c, index=i) for i, c in enumerate(calls)]
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "choices": [{"index": 0, "delta": {"tool_calls": delta},
                              "finish_reason": None}]})
        elif out:
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "choices": [{"index": 0, "delta": {"content": out},
                              "finish_reason": None}]})
        sse({"id": cid, "object": "chat.completion.chunk",
             "created": created, "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        return None

    def do_POST(self):
        """Take a turn slot first, so a flood is refused instead of queued.

        The socket timeout bounds one stalled connection; this bounds how many
        can be in flight at all. A refusal with a sentence and a 503 is the
        honest answer when the alternative is unbounded threads.
        """
        if not _TURN_SLOTS.acquire(blocking=False):
            METRICS.inc("rebar_rejected_total", {"why": "busy"})
            self.close_connection = True      # the body was never read
            return self._json(503, {"error": {
                "message": "busy: %d turns already running, retry shortly"
                           % MAX_INFLIGHT}})
        try:
            return self._post()
        finally:
            _TURN_SLOTS.release()

    def _verify_route(self):
        """Check one receipt: pure arithmetic over the evidence it carries.

        No key and no turn slot, because this reads no store and reaches no
        model: the body is the evidence, the loopback bind is the boundary. The
        body is still bounded before it is read, for the same reason the chat
        path bounds it, and an unreadable body is refused rather than guessed at.
        """
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            self.close_connection = True
            return self._json(411, {"error": {"message": "length required"}})
        if n > MAX_BODY:
            self.close_connection = True
            return self._json(413, {"error": {"message":
                                              "body larger than %d bytes"
                                              % MAX_BODY}})
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            return self._json(400, {"error": {"message": "bad request: %s" % e}})
        receipt = req.get("receipt") if isinstance(req, dict) else None
        if receipt is None and isinstance(req, dict):
            receipt = req
        return self._json(200, verify.verify(receipt))

    def _forget_learning_route(self):
        """Drop a lesson, or every lesson, on the owner's word.

        Destructive, so it sits behind the key with the other writes, and it
        insists on being told what to forget: a body naming neither a phrase nor
        `all` is refused rather than read as "everything", because the wrong
        default here throws away the only copy.
        """
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
        except (TypeError, ValueError) as e:
            return self._json(400, {"error": {"message": "bad request: %s" % e}})
        body = req if isinstance(req, dict) else {}
        phrase = body.get("phrase")
        if isinstance(phrase, str) and phrase.strip():
            gone = ctl().forget_learning(phrase)
        elif body.get("all") is True:
            gone = ctl().forget_learning(None)
        else:
            return self._json(400, {"error": {"message":
                "say which phrase to forget, or \"all\": true"}})
        out = {"forgotten": gone}
        out.update(_learning_payload())
        return self._json(200, out)

    def _import_route(self):
        """Merge a portable copy back into this machine's memory.

        A write, so it asks for the key the chat path asks for, unlike the two
        reads: anyone who can reach this port on this machine may ask what is
        remembered, and only someone holding the key may add to it. The key is
        checked before the body is read, so a flood of imports cannot make the
        process read and parse a large body it will then refuse anyway.
        """
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            self.close_connection = True
            return self._json(411, {"error": {"message": "length required"}})
        if n > MAX_BODY:
            self.close_connection = True
            return self._json(413, {"error": {"message":
                                              "body larger than %d bytes"
                                              % MAX_BODY}})
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            return self._json(400, {"error": {"message": "bad request: %s" % e}})
        body = req if isinstance(req, dict) else {}
        bundle = body.get("bundle")
        doc = bundle if isinstance(bundle, dict) else body
        # A dry run is asked for either way, because both were tried by hand
        # within a minute of the route existing: in the body for a client, and
        # in the query string for a person with curl. Ignoring the second would
        # have been a silent write where someone expected a rehearsal.
        asked = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        dry = (bool(body.get("dryRun"))
               or any(str(v).lower() in ("1", "true", "yes")
                      for v in asked.get("dryRun") or []))
        # The reader is the one the command line uses, so the two ways in cannot
        # drift into accepting different documents or skipping different items.
        # Imported here rather than at the top for the same reason totem_client
        # is: a machine that has the mirror switched off still serves the rest.
        import memory_import
        got = memory_import.import_document(doc, write=not dry)
        return self._json(400 if got.get("reason") else 200, got)

    def _post(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/v1/rebar/verify", "/v1/rebar/verify/"):
            return self._verify_route()
        if path not in ("/v1/chat/completions", "/chat/completions",
                        "/v1/rebar/memory/import",
                        "/v1/rebar/memory/import/",
                        "/v1/rebar/learning/forget",
                        "/v1/rebar/learning/forget/"):
            return self._json(404, {"error": {"message": "not found"}})
        if not self._authorized():
            METRICS.inc("rebar_rejected_total", {"why": "auth"})
            return self._json(401, {"error": {"message": "bad key"}})
        if path in ("/v1/rebar/memory/import", "/v1/rebar/memory/import/"):
            return self._import_route()
        if path in ("/v1/rebar/learning/forget",
                    "/v1/rebar/learning/forget/"):
            return self._forget_learning_route()
        ok, retry = RATE.take(API_KEY or (self.client_address or ["-"])[0])
        if not ok:
            METRICS.inc("rebar_rejected_total", {"why": "rate"})
            body = json.dumps({"error": {"message":
                                         "too many turns, retry in %ds"
                                         % retry}}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Retry-After", str(retry))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.close_connection = True
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            self.close_connection = True
            return self._json(411, {"error": {"message": "length required"}})
        if n > MAX_BODY:
            # refuse before reading: a declared 1 GB body must not become a
            # 1 GB read. The connection closes because the body is unread.
            METRICS.inc("rebar_rejected_total", {"why": "body"})
            self.close_connection = True
            return self._json(413, {"error": {"message":
                                              "body larger than %d bytes"
                                              % MAX_BODY}})
        try:
            req = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            METRICS.inc("rebar_rejected_total", {"why": "json"})
            return self._json(400, {"error": {"message": "bad request: %s" % e}})
        # A retried mutating call must not write twice: with a key the caller
        # gets the first answer back verbatim, and no second turn runs.
        self._idem = (self.headers.get("Idempotency-Key") or "").strip()[:120]
        if self._idem and not req.get("stream"):
            hit = IDEM.get(self._idem)
            if hit is not None:
                status, ctype, body = hit
                METRICS.inc("rebar_idempotent_total")
                return self._raw(status, body, ctype)
        stream = bool(req.get("stream"))
        model = req.get("model", MODEL_ID)
        text = ""
        ptok = 0
        r = None
        # live trace streaming: the SSE channel opens before the pipeline
        # runs, and every decision event leaves as a reasoning delta the
        # moment it happens - the harness shows the running decision
        # instead of a bare "thinking" placeholder. The accumulated
        # deltas are byte-identical to the non-stream reasoning payload.
        sse = None
        live_n = [0]
        live_parts = []

        def emit_reasoning(part):
            live_parts.append(part)
            if sse is not None:
                sse({"id": cid_holder[0], "object": "chat.completion.chunk",
                     "created": created_holder[0], "model": model,
                     "choices": [{"index": 0,
                                  "delta": {"reasoning_content": part},
                                  "finish_reason": None}]})

        def emit_event(ev):
            live_n[0] += 1
            emit_reasoning(format_event_line(live_n[0], ev) + "\n")

        cid_holder = ["chatcmpl-rebar-%d" % int(time.time() * 1000)]
        created_holder = [int(time.time())]
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def _chunk(obj):
                data = (b"data: " + json.dumps(obj).encode() + b"\n\n")
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()

            sse = _chunk
            sse({"id": cid_holder[0], "object": "chat.completion.chunk",
                 "created": created_holder[0], "model": model,
                 "choices": [{"index": 0,
                              "delta": {"role": "assistant"},
                              "finish_reason": None}]})
        try:
            text = extract_user_text(req.get("messages"))
            _say("in", text)
            # A harness tool call, or a tool result coming back, is answered
            # here and leaves the record pipeline exactly as it was. When the
            # shortlist is empty or an argument cannot be found in the user's
            # words, this returns None and the model behaves as it always has.
            got = _mcp_turn(ctl(), text, req.get("tools") or [],
                            req.get("messages") or [])
            if got is not None and (got.get("tool_calls")
                                    or got.get("content")):
                return self._mcp_reply(
                    cid_holder[0], created_holder[0], model, got, sse, stream,
                    len(text.encode("utf-8", "replace")))
            if COMPACTION_MARK in text:
                # DSH compacts through the session model; the model cannot
                # condense, so preserve the conversation mechanically
                out = compaction_checkpoint(req.get("messages"))
                # the checkpoint genuinely reads every message
                ptok = sum(len(str(m.get("content") or "").encode("utf-8", "replace"))
                           for m in req.get("messages", []))
                _say("out", "<compaction checkpoint, %d chars>" % len(out))
            elif WHY_RE.match(text):
                # meta question: explain the previous decision's path
                out = format_trace()
                ptok = len(text.encode("utf-8", "replace"))
                _say("out", "<decision trace, %d chars>" % len(out))
            else:
                files = [(m[0], m[2])
                         for m in FILE_HANDLE_RE.findall(text)]
                if files:
                    text = FILE_HANDLE_RE.sub("", text).strip()
                t0 = time.time()
                emit_reasoning("How I decided your last message:\n\n")
                emit_event({"step": "you", "text": text, "ms": 0})
                intake_ev = None
                if files:
                    # the intake step shows in the flowchart before the
                    # doorman: the file is filed and searchable either way
                    intake_ev = {
                        "step": "file intake",
                        "verdict": ("%d file(s) received - filed to the "
                                    "searchable inbox" % len(files)),
                        "ms": int((time.time() - t0) * 1000)}
                    emit_event(intake_ev)

                def on_event(ev):
                    ev["ms"] = int((time.time() - t0) * 1000)
                    if sse is not None:
                        emit_event(ev)

                # the router's verdict, timed on its own: it is the first
                # decision and costs nothing to state
                _t_route = time.time()
                try:
                    routed = ctl().route(text)
                except Exception:
                    routed = None
                route_ms = int((time.time() - _t_route) * 1000)
                r = ctl().handle(text, files=files, on_event=on_event)
                out = render(r)
                if isinstance(r, dict):
                    # bounded labels only: status and reason are enums, so the
                    # series count stays flat however long the server runs
                    self._tool = r.get("tool")
                    METRICS.inc("rebar_turns_total",
                                {"status": str(r.get("status") or "-"),
                                 "reason": str(r.get("reason") or "-")})
                    METRICS.inc("rebar_turns_by_tool",
                                {"tool": str(r.get("tool") or "-")})
                LAST_TRACE["events"] = compose_trace(text, r, routed,
                                                    route_ms)
                LAST_TRACE["events"][0]["ms"] = 0
                LAST_TRACE["events"][-1]["ms"] = int(
                    (time.time() - t0) * 1000)
                if intake_ev is not None:
                    LAST_TRACE["events"].insert(1, intake_ev)
                if sse is not None:
                    # the final doorman verdict streams last, after every
                    # repair/gate event, so the live numbering equals
                    # format_trace()'s
                    emit_event(LAST_TRACE["events"][-1])
                _say("out", out)
                # honest accounting: the model reads ONLY the user's turn -
                # the re-sent history is never processed. Billing it as
                # prompt tokens made the GUI divide ~50K context bytes by a
                # sub-millisecond local reply and report ~6.7M tok/s.
                ptok = len(text.encode("utf-8", "replace"))
        except Exception as e:
            out = "Internal error: %s" % e
        ui = ui_metadata(r, text) if isinstance(r, dict) else []
        # The citations the answer was built from travel with the answer. The
        # internal result has carried them for a while, and until now the
        # served body dropped them, so a value arrived looking confident and
        # unchecked. They ride the payload rather than the prose: the text a
        # person reads is unchanged, and verify_answer.py can check the body
        # as it stands, which is the whole point of a digest.
        evidence = (r.get("evidence") or []) if isinstance(r, dict) else []
        receipt = _receipt(r)
        if ui:
            # cite chips: resolve a bare file name against the loaded
            # archive so the harness gets an openable path
            try:
                dfiles = (ctl().docs or {}).get("files") or []
            except Exception:
                dfiles = []
            for it in ui:
                if (it.get("kind") == "cite" and it.get("path")
                        and not os.path.isabs(str(it["path"]))):
                    for f in dfiles:
                        if os.path.basename(str(f)) == str(it["path"]):
                            it["path"] = f
                            break
        cid = cid_holder[0]
        created = created_holder[0]
        # REBAR is a byte-level LM: one token is one byte. usage reports the
        # bytes the model actually processed this turn (the user's text and
        # the reply), not the wire size of the re-sent conversation history.
        out = _diagram_envelope(out)
        ctok = len(out.encode("utf-8", "replace"))
        # engine or decoder, decided by whether the decoder's counters moved;
        # whether the answer was shaped by the decoder is a separate fact it
        # carries itself
        _note_turn(None, ptok, ctok, (time.time() - t0) * 1000.0,
                   proposed=bool(isinstance(r, dict) and r.get("proposed_by")))
        usage = {"prompt_tokens": ptok, "completion_tokens": ctok,
                 "total_tokens": ptok + ctok}
        # The decision pipeline rides reasoning_content: readable text first
        # (any OpenAI consumer shows it as thinking), then a fenced
        # ```rebar-trace JSON block with the structured events and UI
        # affordances a native harness renders as a flowchart, cites, and
        # gate buttons. Nothing is hidden; the trace IS the thinking.
        payload = {"events": LAST_TRACE.get("events", []),
                   "ui": [u for u in ui if isinstance(u, dict)]}
        fence = ("\n```rebar-trace\n"
                 + json.dumps(payload, ensure_ascii=False) + "\n```")
        reasoning = format_trace() + fence
        if sse is not None and live_parts:
            # the live deltas already carried the readable trace lines;
            # close the reasoning channel with the footer + the fence
            emit_reasoning("\n(the thinking is a fixed pipeline - route, "
                           "abstain, repair, gates - every step above is "
                           "replayable and none of it is hidden)")
            emit_reasoning(fence)
        elif sse is not None:
            # why / compaction / error turns carry no live events: the
            # full readable trace + fence leave as one delta
            emit_reasoning(reasoning)
        if not stream:
            payload = {
                "id": cid, "object": "chat.completion", "created": created, "model": model,
                "choices": [{"index": 0,
                             "message": {"role": "assistant", "content": out,
                                         "ui": ui,
                                         "evidence": evidence,
                                         "trace": LAST_TRACE.get("events", []),
                                         "reasoning_content": reasoning},
                             "finish_reason": "stop"}],
                "usage": usage,
                "evidence": evidence,
                "receipt": receipt,
            }
            if self._idem:
                IDEM.put(self._idem, 200, "application/json",
                         json.dumps(payload).encode())
            return self._json(200, payload)
        # SSE stream: the headers and the role delta left before the
        # pipeline ran; the reasoning deltas carried the live trace. What
        # remains is the answer, the stop marker, and honest usage.
        sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "ui": ui, "evidence": evidence,
             "trace": LAST_TRACE.get("events", []),
             "choices": [{"index": 0, "delta": {"content": out},
                          "finish_reason": None}]})
        sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        if (req.get("stream_options") or {}).get("include_usage"):
            sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                 "model": model, "choices": [], "usage": usage})
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


def _tick_loop():
    """Standing jobs: fire due jobs every 60s. Failures
    degrade to a log line - the tick must never kill the API."""
    while True:
        time.sleep(60)
        try:
            runs = ctl().run_due_jobs()
            for r in runs.get("runs", []):
                sys.stderr.write("job tick %s %s -> %s\n"
                                 % (r.get("job"), r.get("kind"),
                                    r.get("status")))
        except Exception as e:
            # The type and the consequence, because the line this replaced
            # read `job tick failed: 'schedule'` for a day: it named neither
            # what broke nor that nothing had run, and six job-application
            # records had stopped every standing job in silence.
            sys.stderr.write("job tick failed: %s: %s - no job ran this "
                             "minute\n" % (type(e).__name__, e))


class Server(ThreadingHTTPServer):
    """The listen backlog has to be a class attribute.

    socketserver binds and calls listen() inside __init__, so setting
    request_queue_size on the instance afterwards is inert: with the default 64
    and 100 concurrent clients the kernel resets the overflow, and the caller
    sees "connection reset by peer" with no answer at all, which is the worst
    failure shape available. 256 accepts a burst; the turn lock is what bounds
    the actual work.
    """

    request_queue_size = 256
    daemon_threads = True


def _warm_decoder():
    """Load the intent model off the request path.

    A cold service otherwise pays for the torch import, the checkpoint load and
    the first kernel selection inside the first abstain turn, with a person
    waiting on it. Warming in a thread means /healthz answers immediately and
    the model is ready before anyone asks anything hard.
    """
    try:
        import intent_decoder
        ms = intent_decoder.warm()
        if ms is not None:
            rebar_ops.log(event="warm", decoder_ms=ms)
            sys.stderr.write("rebar decoder warm in %.0f ms\n" % ms)
    except Exception as e:
        sys.stderr.write("rebar decoder warm failed: %s\n" % e)


def main():
    if os.environ.get("REBAR_TICK", "1") == "1":
        threading.Thread(target=_tick_loop, daemon=True).start()
    if os.environ.get("REBAR_DECODER") == "1":
        threading.Thread(target=_warm_decoder, daemon=True).start()
    srv = Server(("127.0.0.1", PORT), Handler)

    def _drain(signum, frame):
        """Stop accepting, let running turns finish, exit non-zero never.

        shutdown() blocks until serve_forever returns, so it cannot run on
        the thread that is serving; the helper thread is what makes a
        systemd restart clean instead of a truncated turn.
        """
        rebar_ops.log(event="drain", signal=int(signum),
                      inflight=_INFLIGHT[0])
        threading.Thread(target=srv.shutdown, daemon=True).start()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _drain)
        except Exception:
            pass
    rebar_ops.log(event="serve", model=MODEL_ID, port=PORT, user=CHAT_USER,
                  max_body=MAX_BODY, rate_per_min=RATE_PER_MIN)
    sys.stderr.write("rebar-api serving model %s on 127.0.0.1:%d (user %s, totem %s)\n"
                     % (MODEL_ID, PORT, CHAT_USER, os.environ.get("REBAR_TOTEM")))
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        rebar_ops.log(event="stopped")


if __name__ == "__main__":
    main()
