"""The MCP half of a turn: decide it over the harness's own tool list.

Split out of rebar_api.py, which is the HTTP surface and had grown past the
size a reader can hold; the bodies are unchanged and rebar_api re-exports
these names, so no caller or test changes.
"""
from core_py import observe
from core_py.loud import fell_back as _fell_back

import os
import re
import sys

# Harness-provided MCP tools. The harness sends its `tools` array on every
# turn; the model used to read only the user's text and drop the array, so no
# harness tool was reachable by construction. Off by default - routing a
# foreign catalogue with the local planner is a different product - and a
# missing module must never take the model down with it.
MCP_TOOLS = os.environ.get("REBAR_MCP_TOOLS", "").strip().lower() in (
    "1", "true", "on", "yes")
try:
    import mcp_client
except Exception as _mcp_err:      # pragma: no cover - import guard
    mcp_client = None
    sys.stderr.write("mcp_client unavailable: %s\n" % _mcp_err)


def mcp_host_configured(controller):
    """True when this user's settings configure MCP host servers.

    The host catalogue is served from `mcp_servers`, not from the harness's
    request, so a turn with no harness tools can still have MCP work to do.
    Reading settings is best-effort: a controller that cannot answer is
    treated as unconfigured, exactly like a missing settings file.
    """
    try:
        settings = controller._settings_load() or {}
    except Exception:
        _fell_back()
        return False
    servers = settings.get("mcp_servers")
    return isinstance(servers, list) and bool(servers)


def mcp_can_own_turn(controller):
    """True when the MCP shortlist should be allowed to answer this turn."""
    return bool(MCP_TOOLS and mcp_client is not None
                and mcp_host_configured(controller))


def _record_route_words(controller, route):
    """Keyword vocabulary of the record tool(s) a turn also matched."""
    names = []
    if isinstance(route, str):
        names = [route]
    elif isinstance(route, dict):
        names = list(route.get("ambiguous_tools") or [])
    words = []
    for name in names:
        spec = (getattr(controller, "tools", {}) or {}).get(name) or {}
        words.extend(spec.get("keywords") or [])
        words.extend(spec.get("strong_keywords") or [])
    return words


_DOC_REQUEST_RE = __import__("re").compile(
    r"\b(?:read|open|ingest|load|import|index)\b[^.?!]{0,40}?"
    r"\b(?:documents?|docs?|papers?|manuals?|reference|files?)\b", __import__("re").I)


def _asks_for_documents(text):
    """True when the turn asks the organ to read a set of documents."""
    return bool(_DOC_REQUEST_RE.search(text or ""))


_EXPLAIN_CODE_RE = re.compile(r"\bexplain\b[^.?!\n]{0,40}?\bcode\b", re.I)
_PATH_RE = re.compile(
    r"(?:^|\s)((?:~|\.{1,2})?/[\w.@+-]+(?:/[\w.@+-]+)*\.[A-Za-z]{1,5})\b")
_FILENAME_RE = re.compile(
    r"(?:^|\s)((?:~|\.{1,2})?/[\w.@+-]+(?:/[\w.@+-]+)*\.[A-Za-z]{1,5}"
    r"|[\w@+-]+\.[A-Za-z]{1,5})\b")
_HARNESS_ACTION_RE = re.compile(
    r"\b(?:run|execute|save|write|create|delete|edit|install|open|"
    r"commit|push|send|spawn|wait|list)\b", re.I)


def _explains_inline_code(text):
    """True when the turn is a plain inline-code explanation.

    The organ answers these itself (tools/learn_cmd._code_command and the
    docs own-snippet path). Offering the harness's agent and team tools to
    them let `wait_agent` win the shortlist on generic word overlap and park
    the turn for its whole 30 s timeout. A turn that also names a file path
    or asks for an action keeps the harness tools: that is real work.
    """
    t = text or ""
    if not (_EXPLAIN_CODE_RE.search(t)
            or ("```" in t and re.search(r"\bexplain\b", t, re.I))):
        return False
    if _PATH_RE.search(t) or _HARNESS_ACTION_RE.search(t):
        return False
    return True


def _reviews_a_local_file(text):
    """True when the turn reviews/lints a file that exists on disk.

    The review tool reads the file itself, so the harness's file and
    deliverable tools must not claim the turn: a `present` call of the same
    path answered "Presented <path>" instead of a review.
    """
    t = text or ""
    # review/lint only: that is exactly what the review tool answers, so the
    # veto never takes a turn the organ would then refuse.
    if not re.search(r"\b(?:review|lint)\b", t, re.I):
        return False
    if _HARNESS_ACTION_RE.search(t):
        return False
    for m in _FILENAME_RE.finditer(t):
        if os.path.isfile(os.path.expanduser(m.group(1))):
            return True
    return False


_CONCEPT_EXPLAIN_RE = re.compile(
    r"^\s*(?:explain\b|how\s+(?:does|do)\b|walk\s+me\s+through\b|"
    r"describe\s+how\b|"
    r"(?:show|give)(?:\s+me)?\s+(?:a\s+|an\s+)?(?:[a-z0-9_+#-]+\s+)?example\b)",
    re.I,
)
_MATH_INTENT_RE = re.compile(
    r"(?:\b(?:solve|calculate|compute|integral|derivative|equation|"
    r"algebra|calculus|theorem|prove|proof|math|ladder|factorial|"
    r"polynomial|matrix|eigenvalue|prime)\b|\d+\s*[\+\-\*\/\^=]\s*\d+)",
    re.I)


def _explains_concept_or_process(text):
    """True when the turn asks for a conceptual/process explanation from docs.

    Prevents generic MCP harness tools (such as `math_ladder`) from hijacking
    plain explanation queries on description-word overlap.
    """
    t = (text or "").strip()
    if not _CONCEPT_EXPLAIN_RE.search(t):
        return False
    if _PATH_RE.search(t) or _HARNESS_ACTION_RE.search(t) or _MATH_INTENT_RE.search(t):
        return False
    return True


def _organ_owns_turn(text):
    """Why the harness tools should be left out of this turn, or None."""
    if _explains_inline_code(text):
        return "an inline code explanation is answered here"
    if _reviews_a_local_file(text):
        return "a local file review is answered here"
    if _explains_concept_or_process(text):
        return "a process or concept explanation is answered here"
    return None


def _auto_web_on(controller):
    """Whether the organ's web-on-miss switch is enabled."""
    try:
        on = getattr(controller, "_auto_web", None)
        if isinstance(on, bool):
            return on
    except Exception:
        _fell_back()
        pass
    try:
        return bool((controller._settings_load() or {}).get("auto_web"))
    except Exception:
        _fell_back()
        return False


def _general_question(text):
    """A world-knowledge question with no local file/code/action context."""
    t = (text or "").strip()
    if not t or "```" in t or _PATH_RE.search(t) or _FILENAME_RE.search(t):
        return False
    if _HARNESS_ACTION_RE.search(t):
        return False
    return bool(t.endswith("?") or re.match(
        r"^(?:who|what|when|where|which|why|how|whose)\b", t, re.I))


def _mcp_turn(controller, text, tools, messages, intent=None):
    """Decide this turn over the harness's own tool list. Never raises.

    Returns None to leave the turn to the record tools and the web, which is
    also what happens when the flag is off or the module is missing."""
    if observe.enabled("debug", "mcp"):
        try:
            import mcp_trace_writer as _mtw
            _mtw.trace_turn(controller, text, tools, messages)
        except Exception:
            _fell_back()
            pass
    try:
        turn_intent = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'turn_intent')
        if intent is None:
            intent = turn_intent.route(
                controller, text, tools, messages,
                mcp_available=mcp_can_own_turn(controller))
    except Exception:
        _fell_back()
        intent = intent or {}
    try:
        setattr(controller, "_turn_intent", intent)
    except Exception:
        _fell_back()
        pass
    if not MCP_TOOLS or mcp_client is None:
        return None
    handler = (intent or {}).get("handler", "core")
    if handler == "core":
        # The central router selected the core REBAR pipeline; harness tools
        # must not intercept that answer.
        return None
    record_route = None
    if handler != "repo_review":
        if _organ_owns_turn(text):
            # the organ has a complete answer for this turn; the harness tools
            # are for work the organ cannot do, and offering them here is what
            # turned a code explanation into a 30 s `wait_agent`.
            return None
        try:
            record_route = controller.route(text)
        except Exception:                       # pragma: no cover - defensive
            record_route = None
        # With web-on-miss enabled, a plain world question that names no local
        # file/code/action must reach the web fallback instead of a lexical
        # harness-tool match (e.g. `glob` matching "whose" in its description).
        if _auto_web_on(controller) and record_route is None \
                and _general_question(text):
            return None
    try:
        allow = mcp_client.read_allow(controller)
    except Exception:                           # pragma: no cover - defensive
        _fell_back()
        allow = None
    try:
        declared = mcp_client.read_harmless(controller)
    except Exception:                           # pragma: no cover - defensive
        _fell_back()
        declared = []
    try:
        permit, profile = mcp_client.profile_permit(controller)
    except Exception:                           # pragma: no cover - defensive
        _fell_back()
        permit, profile = None, None
    # Model-side multi-step repo review: clone, list, read, then answer.
    # The central turn router selected this handler; the agent still uses
    # only the harness-provided tools after the same policy screen and owns
    # its state across tool-result requests.
    if handler == "repo_review":
        try:
            import repo_agent
            _offered = []
            if tools:
                if permit is not None:
                    _offered = [t for t in tools
                                if mcp_client._fn(t) is not None
                                and permit(mcp_client._fn(t))]
                else:
                    _offered = mcp_client.allowed(tools, allow, declared)
            _repo_got = repo_agent.turn(
                controller, text, _offered, messages, intent=intent)
            if _repo_got is not None:
                return _repo_got
        except Exception as _repo_err:          # pragma: no cover - defensive
            sys.stderr.write("repo agent unavailable: %s\n" % _repo_err)
        return None
    if tools:
        # the journal is the only place that shows whether the harness is
        # actually offering tools on this turn - silence here means it is not.
        # The second count is the policy's doing, so a tool the model "should"
        # have reached but did not says so here rather than looking broken.
        kept = len(tools)
        try:
            if permit is not None:
                kept = len([t for t in tools
                            if mcp_client._fn(t) is not None
                            and permit(mcp_client._fn(t))])
            else:
                kept = len(mcp_client.allowed(tools, allow, declared))
        except Exception:                       # pragma: no cover - defensive
            _fell_back()
            pass
        sys.stderr.write("mcp: %d harness tools offered, %d permitted by "
                         "policy profile=%s\n"
                         % (len(tools), kept,
                            (profile or {}).get("name", "legacy")))
        if not kept:
            sys.stderr.write(
                "mcp: policy hid every offered tool - set mcp_profile "
                "(read/write/danger or a custom profile), or use the legacy "
                "mcp_allow/REBAR_MCP_ALLOW override\n")
    try:
        got = mcp_client.turn(controller, text, tools, messages,
                              allow=allow, harmless=declared,
                              permit=permit)
    except Exception as e:                      # pragma: no cover - defensive
        sys.stderr.write("mcp turn failed: %s\n" % e)
        return None
    if got is None:
        return None
    calls = got.get("tool_calls") or []
    # A host-routed call has already run by the time turn() returns, so its
    # pending list is empty and the call it made is reported separately. The
    # naming rule below applies to both shapes: a result whose call was never
    # named must not silently replace the record lane's answer.
    executed = got.get("executed") or []
    # "read the documents in <dir>" is the organ's own job: the documents lane
    # ingests a folder and answers it with citations, while a harness `read`
    # tool refuses the directory ("not a regular file"). A request that asks to
    # read or open a set of documents therefore leaves the harness tools alone,
    # and the pipeline decides it.
    if _asks_for_documents(text):
        return None
    if not calls and not executed:
        # A clarification is useful only when the record tools did not also
        # claim the turn. Otherwise let the record pipeline answer it.
        return None if record_route is not None else got
    if record_route is None:
        return got
    # A record tool and an MCP tool both match. The MCP tool wins only when
    # the user named something distinctive about it (usually the server or
    # tool noun), not merely a keyword the record tool also owns.
    ignored = _record_route_words(controller, record_route)
    tool_name = (calls or executed)[0].get("function", {}).get("name", "")
    explicit = mcp_client.explicit_tool_context(
        text, tool_name, ignored_words=ignored)
    if not explicit:
        # The server's own name is the strongest naming evidence there is
        # ("use the sqlite server", "search github"): a tool called
        # `read_query` shares only generic words with the turn, while the
        # server it came from is exactly what the person said. Without this,
        # a record tool whose keyword list happens to own those generic
        # words discarded a call that had already run.
        server = None
        try:
            host = mcp_client._host_for(controller)
            if host is not None and tool_name in host.routes:
                server = host.routes[tool_name][0]
        except Exception:                        # pragma: no cover - defensive
            _fell_back()
            server = None
        if server:
            explicit = mcp_client.explicit_tool_context(
                text, server, ignored_words=ignored)
    if explicit:
        return got
    return None
