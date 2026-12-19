# ruff: noqa: F401  # legacy re-exports used by tests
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
import hashlib
import hmac
import json
import os
import random
import re
import signal
import stat
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rebar_ops  # noqa: E402  (own module, after the path is set)
import verify  # noqa: E402  (own module: repeats an answer's arithmetic)
import session_context as _sc  # noqa: E402  (turn carry-over, referents, store)
import identity  # noqa: E402  (principals, sessions, service keys, audit)

MODEL_ID = os.environ.get("REBAR_API_MODEL", "rebar")
PORT = int(os.environ.get("REBAR_API_PORT", "8791"))


def _content_chunks(text, size=256):
    """Split answer text for SSE without ever cutting a code point.

    One SSE event costs a JSON encode, a chunked write and a flush. The answer
    is already complete when these are sent, so 256-character events keep the
    first-content latency identical while cutting the write count for a long
    answer eightfold (32 was the old size).
    """
    if not text:
        return [""]
    return [text[i:i + size] for i in range(0, len(text), size)]


_EXPORT_NAME_BAD = re.compile(r"[\x00-\x1f\x7f\"\\]")


def _export_name(raw):
    """The basename of an export request, or None when it cannot be one.

    A NUL reached os.path.isfile and raised ValueError, so the request was a
    500 instead of a 404; a quote or a backslash would break out of the
    Content-Disposition header; a non-ASCII name cannot be carried by that
    latin-1 header at all. An empty or dot name stays a plain basename and is
    answered as "no such export" by the caller.
    """
    name = os.path.basename(raw or "")
    if _EXPORT_NAME_BAD.search(name) or any(ord(ch) > 126 for ch in name):
        return None
    return name


# Characters a workspace user name may contain: it becomes a directory name.
# `org-<id>` is the shared workspace of an organisation, not a person, so the
# namespace is reserved and an asserted identity can never read it without a
# membership check. The rule lives in identity.py; the old name stays because
# the suites and the key parser use it.
_valid_user = identity.valid_user


def _parse_api_keys(raw):
    """Parse REBAR_API_KEYS as JSON object {'token': 'user', ...} or
    comma-separated 'token1=user1,token2=user2'. Raises ValueError on
    malformed config (fail-closed)."""
    raw = (raw or "").strip()
    if not raw:
        return {}
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("REBAR_API_KEYS JSON must be an object")
        out = {}
        for tok, user in parsed.items():
            if not isinstance(tok, str) or not tok.strip() or not isinstance(user, str) or not user.strip():
                raise ValueError("REBAR_API_KEYS entries must map non-empty token to non-empty user")
            if not _valid_user(user.strip()):
                raise ValueError(
                    "REBAR_API_KEYS user %r is not a workspace name" % (user,))
            out[tok.strip()] = user.strip()
        return out
    out = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError("REBAR_API_KEYS entry must be token=user, got %r" % part)
        tok, user = part.split("=", 1)
        tok, user = tok.strip(), user.strip()
        if not tok or not user:
            raise ValueError("REBAR_API_KEYS entry has empty token or user: %r" % part)
        if not _valid_user(user):
            raise ValueError(
                "REBAR_API_KEYS user %r is not a workspace name" % (user,))
        out[tok] = user
    return out


API_KEY = os.environ.get("REBAR_API_KEY", "")  # Bearer token; empty = none configured
API_KEYS = _parse_api_keys(os.environ.get("REBAR_API_KEYS", ""))  # multi-tenant token -> user map
# A deployment with no key at all used to accept every caller. Loopback is
# not an identity: a tunnel, another local process, or a browser page all
# arrive from 127.0.0.1. Single-user local use is still one switch away, but
# it is now said out loud instead of being the silent default.
ALLOW_ANONYMOUS = os.environ.get("REBAR_ALLOW_ANONYMOUS", "").strip().lower() \
    in ("1", "true", "yes", "on")


def _parse_users(raw):
    """Parse a comma-separated user list into a set of names."""
    return {part.strip() for part in (raw or "").split(",") if part.strip()}


# A shared secret between the dashboard proxy and this engine. When set, the
# proxy may assert a user identity for the request it forwards; without it only
# Authorization headers and the loopback fallback identify a caller.
PROXY_TOKEN = os.environ.get("REBAR_PROXY_TOKEN", "")
# One organisation route: /v1/rebar/orgs[/<org>[/<sub>]]. The id is validated
# by the tool server before it becomes a path; this only splits the URL.
_ORG_PATH_RE = re.compile(r"^/v1/rebar/orgs(?:/([^/]+))?(?:/([a-z_]+))?/?$")
#: Sub-resources a member can read; the tool server decides who may see them.
_ORG_SUBS = ("members", "invites", "settings", "audit", "audit_verify",
             "audit_prune", "activity", "quota", "secrets", "learning",
             "budget", "sync", "spaces")

# Ops knobs. The cap and the limit exist so one client cannot take the worker
# pool or the RSS with it; both are far above what a person types and both are
# env-overridable so a bench can push past them on purpose.
MAX_BODY = int(os.environ.get("REBAR_MAX_BODY", str(8 * 1024 * 1024)))
RATE_PER_MIN = int(os.environ.get("REBAR_RATE_PER_MIN", "240"))
RATE_BURST = int(os.environ.get("REBAR_RATE_BURST", "60"))

METRICS = rebar_ops.Metrics()
RATE = rebar_ops.RateLimiter(RATE_PER_MIN, RATE_BURST)
# Login is the one surface a caller reaches without a principal, so it gets its
# own address-keyed bucket: one client cannot spend another's turn budget and
# a password guess loop is bounded even before an account exists.
_LOGIN_RATE = rebar_ops.RateLimiter(60, 10)
IDEM = rebar_ops.Idempotency()
STARTED = time.time()

# One stable timestamp for every /v1/models answer: a model's `created` is
# when it appeared, not when it was listed.
MODEL_CREATED = int(STARTED)
# The only origins a browser page may read this API from. The socket is
# loopback-only, so this is about which local page, not which machine.
_CORS_ORIGIN_RE = re.compile(r"^http://(127\.0\.0\.1|localhost):\d+$")

# OpenAI clients branch on `error.type`/`error.code`; several SDKs raise a
# generic APIError when they are absent. The HTTP status stays the source of
# truth - these maps only name it in the shape an SDK reads.
_OPENAI_ERROR_TYPES = {
    400: "invalid_request_error", 401: "authentication_error",
    403: "permission_error", 404: "not_found_error",
    405: "method_not_allowed", 408: "timeout_error",
    409: "conflict_error", 410: "gone_error",
    411: "invalid_request_error", 413: "invalid_request_error",
    415: "invalid_request_error", 422: "invalid_request_error",
    429: "rate_limit_error", 500: "internal_error",
    501: "not_implemented", 502: "server_error",
    503: "service_unavailable",
}
_OPENAI_ERROR_CODES = {
    401: "invalid_api_key", 404: "not_found", 405: "method_not_allowed",
    413: "request_too_large", 429: "rate_limit_exceeded",
    500: "internal_error", 503: "overloaded",
}


def _model_entry():
    """One model in the OpenAI `/v1/models` shape."""
    return {"id": MODEL_ID, "object": "model", "created": MODEL_CREATED,
            "owned_by": "rebar"}

# Management routes change what this process may do - spawn an MCP server,
# fetch an arbitrary URL, install a profile, run a proactive task - so they
# pass the same access policy as the engine's own admin choke points. The
# default (no policy configured) stays open for single-user use; a deployment
# that injects REBAR_POLICY/REBAR_POLICY_FILE gets these gated with
# "admin:<tool>:<action>" like everything else.
ADMIN_ROUTES = {
    "/v1/rebar/canvas/connect": ("admin", "canvas_connect"),
    "/v1/rebar/connections/discover": ("admin", "connections_discover"),
    "/v1/rebar/connections/test": ("admin", "connections_test"),
    "/v1/rebar/connections/save": ("admin", "connections_save"),
    "/v1/rebar/connections/delete": ("admin", "connections_delete"),
    "/v1/rebar/mcp/profile": ("admin", "mcp_profile"),
    "/v1/rebar/harness/caps": ("admin", "harness_caps"),
    "/v1/rebar/harness/caps/reset": ("admin", "harness_caps_reset"),
    "/v1/rebar/pipelines": ("admin", "pipeline_create"),
    "/v1/rebar/pipelines/preview": ("admin", "pipeline_preview"),
    "/v1/rebar/pipelines/update": ("admin", "pipeline_update"),
    "/v1/rebar/pipelines/delete": ("admin", "pipeline_delete"),
    "/v1/rebar/pipelines/duplicate": ("admin", "pipeline_duplicate"),
    "/v1/rebar/pipelines/schedule": ("admin", "pipeline_schedule"),
    "/v1/rebar/pipelines/run": ("admin", "pipeline_run"),
    "/v1/rebar/proactive/settings": ("admin", "proactive_settings"),
    "/v1/rebar/proactive/approve": ("admin", "proactive_approve"),
    "/v1/rebar/proactive/schedule": ("admin", "proactive_schedule"),
    "/v1/rebar/proactive/tick": ("admin", "proactive_tick"),
    "/v1/rebar/proactive/tasks": ("admin", "proactive_tasks"),
    "/v1/rebar/proactive/tasks/delete": ("admin", "proactive_tasks_delete"),
    "/v1/rebar/proactive/tasks/approve": ("admin", "proactive_tasks_approve"),
    "/v1/rebar/proactive/tasks/run": ("admin", "proactive_tasks_run"),
    "/v1/rebar/proactive/tasks/cancel": ("admin", "proactive_tasks_cancel"),
    "/v1/rebar/proactive/feedback": ("admin", "proactive_feedback"),
    "/v1/rebar/proactive/notifications/read": ("admin",
                                               "proactive_notifications_read"),
    "/v1/rebar/proactive/notifications/ack": ("admin",
                                              "proactive_notifications_ack"),
}

# Two limits that exist because ThreadingMixIn spawns a thread per connection:
# a client that opens sockets pays for them. REQUEST_TIMEOUT closes a silent
# connection instead of letting it hold a worker forever, and MAX_INFLIGHT caps
# how many turns run at once so the answer to a flood is a sentence, not swap.
REQUEST_TIMEOUT = float(os.environ.get("REBAR_REQUEST_TIMEOUT", "20"))
MAX_INFLIGHT = int(os.environ.get("REBAR_MAX_INFLIGHT", "64"))
_TURN_SLOTS = threading.Semaphore(max(1, MAX_INFLIGHT))
_INFLIGHT = [0]  # requests currently in a handler, for /healthz and /metrics
# Decoder warm-up state, owned by api_runtime's warm thread and only read
# here: "unavailable" (off, failed, or no checkpoint), "loading" (the thread
# is paying the decoder load now), "warm" (a decode is ready before the first
# question). ms is the warm cost when it finished, backend is the arithmetic
# that serves ("rust"; torch only in an offline parity run), and detail names
# the reason when it is not ready - a state without a reason is how a silent
# fallback stayed invisible.
_DECODER = {"state": "unavailable", "ms": None, "backend": None,
            "detail": None}
_DECODER_LOCK = threading.Lock()


class _BodyTooLarge(Exception):
    """A chunked body passed MAX_BODY while it was being read."""


def decoder_state():
    """A copy of the warm-up state, safe to read while the thread writes it."""
    with _DECODER_LOCK:
        return dict(_DECODER)


def set_decoder_state(state, ms=None, backend=None, detail=None):
    """Record what the warm thread is doing, for /healthz."""
    with _DECODER_LOCK:
        _DECODER["state"] = state
        _DECODER["ms"] = ms
        _DECODER["backend"] = backend
        _DECODER["detail"] = detail

os.environ.setdefault("REBAR_TOTEM", "1")
CHAT_USER = os.environ.get("REBAR_CHAT_USER", "default")

# Who may use the administrative dashboard surface (MCP server configuration).
# There is no implicit operator in a multi-user deployment: an unset
# REBAR_ADMIN_USERS means nobody is an admin there (the surface denies). A
# single-user local install keeps the historical convenience of its one
# workspace owner being the operator, and that is the only case where the
# chat user is inferred - never because a proxy asserted that name.
def _operator_users(env=None):
    env = os.environ if env is None else env
    explicit = _parse_users(env.get("REBAR_ADMIN_USERS"))
    if explicit:
        return explicit
    try:
        from rebartools import paths as _paths
        from rebartools.rebar_access import multi_tenant_mode
        root = env.get("REBAR_DATA_ROOT") or _paths.DATA
        users_root = os.path.join(root, "users") if root else None
        if multi_tenant_mode(api_keys=env.get("REBAR_API_KEYS"),
                             users_root=users_root, env=env):
            return set()
    except (ValueError, ImportError, OSError):
        # cannot prove this is the single-user case: grant nothing
        return set()
    return {CHAT_USER}


ADMIN_USERS = _operator_users()

# The served `ToolCtl` is the checkout's package, not the wheel: the tool
# directory precedes site-packages on sys.path, so `rebartools.tool_ctl` here is
# `tool_system/rebartools/tool_ctl.py` and its `handle()` accepts the Session id
# the HTTP surface passes. The guard below fails the load loudly if a wheel ever
# shadows it, because then a session-stamped turn would raise on that keyword.
import functools as _functools  # noqa: E402
import rebartools.tool_ctl as tool_ctl  # noqa: E402  (after env + path setup)


from api_views import (COST, MEMORY_FORMAT, _COST_LOCK, _DEC_SEEN, _cost_payload, _recall_words,
                       _note_turn, ctl,
                       _decoder_counts,
                       _learning_payload, _memory_export,
                       _memory_payload, _receipt, _records_payload,
                       _recall, _recall_expand, _memory_is_past, _tier_payload)  # noqa: E402,F401



from trace_render import (LAST_TRACE, TRACE_FOOTER,  # noqa: E402,F401
                          build_trace_document, compose_trace,
                          format_event_line, format_trace)
from api_text import (COMPACTION_MARK, DSH_NOTICE_RE, SYS_REM_RE,  # noqa: E402,F401
                      _diagram_envelope, _kv_md, _normalize, _say,
                      _since, compaction_checkpoint, extract_user_text,
                      json_body_problem, reject_json_constant,
                      session_id_of, strip_answer_scaffolding, ui_metadata)

# The wheels carry their own `extract_user_text`, which knows nothing of the
# harness Session stamp this deployment adds. The served class is given the
# repo copy, so a stamped turn never routes its own metadata.
tool_ctl.ToolCtl.extract_user_text = staticmethod(extract_user_text)
from render_helpers import (
    _render_b0, _render_b1, _render_b2, _render_b3,
    _render_b4, _render_b5, _render_b6, _render_b7,
    _render_b8, _render_b9, _render_b10, _render_b11,
    _render_b12, _render_b13, _render_b14, _render_b15,
    _render_b16, _render_b17, _render_b18, _render_b19,
    _render_b20, _render_b21, _render_b22, _render_b23,
    _render_b24, _render_pr, _render_docs, _render_done, _render_parts,
    _code_source_note,
)  # noqa: E402,F401
from core_py import mermaid as _mermaid  # noqa: E402
from ui_page import ALIASES_PAGE, UI_PAGE  # noqa: E402,F401
import rebartools.rebar_access as rebar_access  # noqa: E402
import canvas_integration  # noqa: E402
import dashboard_connections  # noqa: E402
import pipeline as proactive_pipeline  # noqa: E402
import proactive as proactive_mod  # noqa: E402
import api_errors  # noqa: E402
import harness_status  # noqa: E402  (caps, store usage, cache split)
harness_status.apply_process_defaults()  # organ caches get the capped budgets
from api_mcp_turn import (MCP_TOOLS, _mcp_turn, _record_route_words,  # noqa: E402,F401
                          mcp_can_own_turn, mcp_client)


def _proactive_payload(user=None, can_manage=True):
    """Overview-panel data for the proactive system (Phase 6)."""
    c = ctl(user)
    settings = proactive_mod._settings(c)
    return {
        "mode": proactive_mod._mode(c),
        "recording": settings.get("rebar_record") is True,
        "dailyBudget": proactive_mod._daily_budget(settings),
        "cards": proactive_mod.cards(c),
        "pipelines": proactive_pipeline.list_pipelines(c),
        "journalEntries": len(proactive_pipeline.load_journal(c)),
        "tasks": proactive_mod.task_views(c),
        "brief": proactive_mod.brief(c),
        "notifications": proactive_mod.notifications(c),
        "notificationsAll": proactive_mod.notifications(
            c, include_read=True, include_quiet=True),
        "feedback": proactive_mod.feedback_state(c),
        "quietHours": proactive_mod.quiet_hours(c),
        "quietNow": proactive_mod.in_quiet_hours(c),
        "timezone": proactive_pipeline.local_zone_name(),
        "serverTime": proactive_mod._now_iso(),
        # Proactive state is kept in the person's own workspace, even when
        # the request names an organisation; saying so beats an empty badge
        # that looks like someone else's tasks vanished.
        "scope": {
            "kind": "personal",
            "user": user or "",
            "settings": "organisation"
            if getattr(c, "settings_root", None) else "workspace",
        },
        "canManage": bool(can_manage),
    }


def _pipeline_payload(user=None, name=None):
    """Pipelines for the dashboard: summaries, or one with its preview."""
    c = ctl(user)
    if name:
        pipe = proactive_pipeline.load_pipeline(c, name)
        return {"pipeline": pipe,
                "preview": proactive_pipeline.preview_pipeline(pipe, ctl=c),
                "history": proactive_pipeline.pipeline_history(c, name)}
    items = []
    for pipe_name in proactive_pipeline.list_pipelines(c):
        try:
            pipe = proactive_pipeline.load_pipeline(c, pipe_name)
            nxt = None
            if isinstance(pipe.get("schedule"), dict) and pipe["schedule"]:
                try:
                    got = proactive_pipeline.next_run(
                        proactive_pipeline.normalize_schedule(pipe["schedule"]),
                        datetime.datetime.now(datetime.timezone.utc))
                    nxt = got.isoformat(timespec="seconds") if got else None
                except Exception:
                    nxt = None
            items.append({
                "name": pipe_name, "version": pipe.get("version"),
                "steps": len(pipe.get("steps") or []),
                "schedule": pipe.get("schedule"),
                "next_run": nxt})
        except Exception as exc:
            items.append({"name": pipe_name, "error": str(exc)})
    return {"pipelines": items,
            "templates": proactive_pipeline.templates()}


# ---------------------------------------------------------------------------
# Decision trace: the model's "thinking" is a fixed pipeline (route, abstain,
# repair, gates), and every step of it is recorded per turn. The last
# decision's events ride on each response as message.trace (structured, for
# programmatic analysis) and the user can type "why" to see the path of the
# previous decision rendered in chat - inspectable, not hidden.
# ---------------------------------------------------------------------------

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

WHY_RE = re.compile(
    r"^\s*(?:why|trace|show your work|show me the trace|"
    r"how did you decide(?: that)?)\s*[?.!]*\s*$", re.I)

# DSH rides uploaded files as handle text naming the durable local copy
# ("verbatim read-only copy saved at <path>"); the model files those
# copies into its searchable documents tree
FILE_HANDLE_RE = re.compile(
    r'\[File "([^"]+)" \((\d+) bytes, sha256:[0-9a-fA-F]+\): '
    r'verbatim read-only copy saved at "([^"]+)"\.[^\]]*\]')

# A handle is text the model reads, and anybody can type its shape. The digest
# it carries is therefore the capability: a file the sender cannot read is a
# file whose sha256 they cannot state, so intake checks the copy against it
# instead of trusting the path. The cap bounds the read even when a sender
# declares a huge (real) size.
UPLOAD_MAX_BYTES = int(os.environ.get("REBAR_MAX_UPLOAD",
                                     str(64 * 1024 * 1024)))


def _stage_upload(path, size, digest, dest_dir):
    """Copy one handle's file into a private dir, hashing as it copies.

    The check and the copy are one read of one open file, so a path swapped
    between them cannot smuggle a different file in: the bytes that are kept
    are exactly the bytes that were hashed. Returns (staged_path, why).
    """
    if not digest:
        return None, "the handle carries no sha256"
    try:
        if not os.path.isfile(path):
            return None, "no such file"
        if size > UPLOAD_MAX_BYTES:
            return None, ("larger than the %d byte upload cap"
                          % UPLOAD_MAX_BYTES)
        os.makedirs(dest_dir, mode=0o700, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix="upload-", dir=dest_dir)
        h = hashlib.sha256()
        total = 0
        try:
            with os.fdopen(fd, "wb") as out, open(path, "rb") as src:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    total += len(chunk)
                    if total > UPLOAD_MAX_BYTES:
                        raise ValueError(
                            "larger than the %d byte upload cap"
                            % UPLOAD_MAX_BYTES)
                    h.update(chunk)
                    out.write(chunk)
            if total != size:
                os.unlink(tmp)
                return None, "size differs from the handle"
            if h.hexdigest().lower() != digest.lower():
                os.unlink(tmp)
                return None, "sha256 differs from the handle"
            os.chmod(tmp, 0o400)
            return tmp, None
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
    except (OSError, ValueError) as exc:
        return None, str(exc)


def verified_file_handles(text, dest_dir):
    """(files, refused) parsed from handle text.

    files is [(name, staged_path)] for copies whose bytes match the declared
    digest; refused is [(name, why)] for handles that do not. A handle is
    stripped from the ask whether or not it verifies, so the path is never
    part of the question the engine reads. The staged copy is the caller's to
    remove: it lives in a private directory and is not the named path.
    """
    files, refused, staged = [], [], []
    for m in FILE_HANDLE_RE.finditer(text or ""):
        name, size, path = m.group(1), int(m.group(2)), m.group(3)
        digest = re.search(r"sha256:([0-9a-fA-F]{64})", m.group(0))
        copy, why = _stage_upload(path, size,
                                 digest.group(1) if digest else "", dest_dir)
        if copy is None:
            refused.append((name, why))
        else:
            files.append((name, copy))
            staged.append(copy)
    return files, refused, staged


def _chat_shape_error(req):
    """Why this chat body cannot be a turn, or None when it can.

    The engine is forgiving by design, but a body whose `messages` is not a
    list of message objects is not a turn with an odd answer - it is not a
    turn at all. Answering 200 with "I don't know what that refers to" (or
    crashing on `m.get` with a 500) hides the client bug.
    """
    model = req.get("model")
    if model is not None and not isinstance(model, str):
        # it is echoed back in the response, so a number or an object would
        # put a non-string where every OpenAI client expects the model name
        return "'model' must be a string"
    if "tools" in req and req.get("tools") is not None \
            and not isinstance(req.get("tools"), list):
        return "'tools' must be a list"
    msgs = req.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return "'messages' must be a non-empty list"
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            return "messages[%d] must be an object" % i
        role = m.get("role")
        if role is not None and not isinstance(role, str):
            return "messages[%d].role must be a string" % i
        c = m.get("content")
        if c is None or isinstance(c, str):
            continue
        if isinstance(c, list):
            for j, part in enumerate(c):
                if not isinstance(part, (dict, str)):
                    return ("messages[%d].content[%d] must be an object "
                            "or a string" % (i, j))
                if isinstance(part, dict) and "text" in part \
                        and not isinstance(part.get("text"), str):
                    # the turn text is joined from these parts; a non-string
                    # text used to raise inside the engine as a 500
                    return ("messages[%d].content[%d].text must be a string"
                            % (i, j))
            continue
        return "messages[%d].content must be a string or a list" % i
    return None


def render(r):
    """handle() dict -> chat text, with a diagram when the answer is a process.

    The diagram is an addition, never a replacement: a validated Mermaid fence
    is appended only when the answer itself attests multi-step structure (and
    the question or the text makes that structure unmistakable). A failure in
    this layer returns the answer unchanged - a picture is an aid, not a
    dependency.
    """
    out = _render_core(r)
    if os.environ.get("REBAR_DIAGRAM_ASSIST", "1") == "0":
        return out
    try:
        ask = (r or {}).get("ask") if isinstance(r, dict) else ""
        got = _mermaid.assist(out, ask or "")
        return _mermaid.attach(out, got)
    except Exception:
        return out


def _render_core(r):
    """handle() dict -> chat text, natively markdown: subjects bold, values
    and code-ish tokens in backticks, record sets as bullet lists. The GUI
    renders markdown; a raw curl consumer sees standard md source, which is
    the terminal lingua franca anyway."""
    st = r.get("status")
    # A compound turn is answered by all of its parts: the aggregate status can be
    # partial or pending, and rendering only the lead record hid the rest.
    _parts_out = _render_parts(r)
    if _parts_out:
        return _parts_out
    if (st == "done" and r.get("markdown")
            and r.get("tool") not in ("outline", "review", "skeleton")):
        # an external rebar-code answer (explain, status, ...) is already
        # Markdown; the code-specific renderers below keep their own path
        return r["markdown"] + _code_source_note(r)
    if  st == "smalltalk":
        return _render_b0(r, st)
    if  st == "declined":
        return _render_b1(r, st)
    if  st == "done" and r.get("elaboration") and r.get("tool") != "docs":
        # a composed follow-up: the value already carries its citations and,
        # for a web answer, the unchanged **Sources** block. The docs tool is
        # left to its own renderer so a depth follow-up reads exactly as the
        # docs answer it expands.
        return r.get("value") or ""
    if  st == "done" and r.get("tool") == "help" and r.get("action") == "card":
        return _render_b2(r, st)
    if  st == "done" and r.get("tool") == "status" and r.get("action") == "card":
        return _render_b3(r, st)
    if  r.get("tool") == "jobs" and (r.get("reply") or r.get("note")):
        return _render_b4(r, st)
    if  st == "done" and r.get("tool") == "settings" and "auto_web" in r:
        return _render_b5(r, st)
    if  st == "plan_repair":
        return _render_b6(r, st)
    if  st == "done" and r.get("tool") == "plan" \
            and isinstance(r.get("plan"), list):
        return _render_b7(r, st)
    if  st == "done" and r.get("action") == "register":
        return _render_b8(r, st)
    if  st == "done" and r.get("action") == "unregister":
        return _render_b9(r, st)
    if  st == "conflict":
        return _render_b10(r, st)
    if  st == "done" and r.get("tool") == "pr":
        _out = _render_pr(r, st)
        if _out is not None:
            return _out
    if  st == "done" and r.get("tool") == "outline":
        return _render_b11(r, st)
    if  st == "done" and r.get("tool") == "tests":
        return _render_b12(r, st)
    if  st == "done" and r.get("tool") == "assemble":
        return _render_b13(r, st)
    if  st == "done" and r.get("tool") == "plan":
        return _render_b14(r, st)
    if  st == "done" and r.get("tool") == "hunt":
        return _render_b15(r, st)
    if  st == "done" and r.get("tool") == "debug":
        return _render_b16(r, st)
    if  st == "done" and r.get("tool") == "docstrings":
        return _render_b17(r, st)
    if  st == "done" and r.get("tool") == "review":
        return _render_b18(r, st)
    if  (st == "done" and r.get("tool") == "skeleton"
            and r.get("action") != "scaffold"):
        return _render_b19(r, st)
    if  (st == "done" and r.get("tool") == "skeleton"
            and r.get("action") == "scaffold"):
        return _render_b20(r, st)
    if  st == "done" and r.get("tool") == "docs":
        _out = _render_docs(r, st)
        if _out is not None:
            return _out
    if  st == "ask":
        return _render_b21(r, st)
    if  st == "pending_confirm":
        return _render_b22(r, st)
    if  st == "abstain" and r.get("tool") == "currency":
        return r.get("detail") or r.get("note") or "I can't convert that."
    if  st == "abstain" and r.get("tool") == "calculator":
        return r.get("detail") or r.get("note") or "I can't calculate that."
    if  st == "abstain":
        return _render_b23(r, st)
    if  st == "done" and r.get("tool") == "web":
        return _render_b24(r, st)
    if  st == "done":
        _out = _render_done(r, st)
        if _out is not None:
            return _out
    return json.dumps(r, ensure_ascii=False)








# the harness can wrap that same per-turn notice (and other turn-local
# metadata) in <system-reminder> tags - a wrapped user-role message is
# never the human's command








# The four memory systems the model keeps, in the order a person would look for
# them. A record is not memory: records are the deterministic store and are read
# straight from their archives, while these are the things the model was told or
# learned, which is why they are reported separately and with their evidence.




class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    # Small responses are written as headers then body. Without TCP_NODELAY the
    # peer's delayed ACK adds ~40 ms to every keep-alive request; the
    # StreamRequestHandler applies this flag to the connection socket.
    disable_nagle_algorithm = True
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
        self._req_user = None
        self._principal = None   # who this request is, once authenticated
        self._auth_error = None  # a store/config failure to report as itself
        self._org = None          # organisation scope of this turn, if any
        self._org_role = None
        self._requested_org = None  # named by the request, checked later
        self._requested_space = None  # the space this turn writes into
        self._sse = False      # a chunked SSE body has started
        self._head = False     # HEAD: send headers, no body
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
        headers = dict(headers or {})
        for name, value in self._cors_headers().items():
            headers.setdefault(name, value)
        self._private_cache(headers)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", getattr(self, "_rid", ""))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if not getattr(self, "_head", False):
            self.wfile.write(body)

    def _cors_headers(self):
        """CORS headers for a loopback browser origin, else nothing.

        The socket is bound to 127.0.0.1 already, so this only decides which
        local page may read the answer - never which machine may ask.
        """
        origin = self.headers.get("Origin") or ""
        if _CORS_ORIGIN_RE.match(origin):
            return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
        return {}

    @staticmethod
    def _private_cache(headers):
        """Forbid a shared cache from storing an answer about one caller.

        The same URL answers different people with different bodies (a
        bearer or a session cookie chooses the workspace), so a proxy that
        stores one response would hand it to the next caller. `no-store` is
        the directive that covers both credential kinds; a route that is
        genuinely public can still override it with its own header.
        """
        headers.setdefault("Cache-Control", "no-store")
        headers.setdefault("Pragma", "no-cache")
        return headers

    @staticmethod
    def _error_envelope(code, obj):
        """Name an error the way OpenAI clients read it.

        Routes keep writing their own short `{"error": {"message": ...}}` (and
        a few write a bare string); this fills in `type`, `param` and `code`
        from the status so every SDK sees one shape, without each route
        having to know the OpenAI vocabulary.
        """
        if code < 400 or not isinstance(obj, dict) or "error" not in obj:
            return obj
        err = obj.get("error")
        if isinstance(err, str):
            err = {"message": err}
        elif isinstance(err, dict):
            err = dict(err)
        else:
            return obj
        err.setdefault("message", "request failed")
        err.setdefault("type", _OPENAI_ERROR_TYPES.get(code, "api_error"))
        err.setdefault("param", None)
        err.setdefault("code", _OPENAI_ERROR_CODES.get(code))
        out = dict(obj)
        out["error"] = err
        return out

    def _json(self, code, obj, headers=None):
        obj = self._error_envelope(code, obj)
        body = json.dumps(obj).encode()
        headers = dict(headers or {})
        ctype = headers.pop("Content-Type", "application/json")
        for name, value in self._cors_headers().items():
            headers.setdefault(name, value)
        self._private_cache(headers)
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Request-Id", getattr(self, "_rid", ""))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        if not getattr(self, "_head", False):
            self.wfile.write(body)

    def _client_ip(self):
        """The peer address; a unit-test handler may have none."""
        addr = getattr(self, "client_address", None)
        if isinstance(addr, tuple) and addr:
            return str(addr[0])
        return str(addr or "")

    def _audit(self, event, outcome="ok", detail=None):
        principal = getattr(self, "_principal", None) or {}
        identity.audit(event, outcome=outcome,
                       user=getattr(self, "_req_user", None),
                       method=principal.get("method"),
                       sid=principal.get("session_id"),
                       ip=self._client_ip(), rid=getattr(self, "_rid", ""),
                       detail=detail)

    def _set_principal(self, user, method, session_id=None):
        self._req_user = user
        self._principal = identity.principal(
            user, method, session_id=session_id,
            admin=user in ADMIN_USERS, ip=self._client_ip())

    def _authorized(self):
        """Decide who the caller is, in the order that can speak for a person.

        The order is the security property: a verified proxy hop (the
        dashboard in front of Cloudflare Access), then a session, then a
        hashed service key, then the legacy environment keys, and only last
        the explicit anonymous local mode. A credential that is present but
        invalid is a refusal at its step - never a fall-through to a weaker
        one, which is how a spoofed header used to become an anonymous turn.
        """
        if getattr(self, "_principal", None):
            return True
        self._principal = None
        # 1. The dashboard proxy is the only caller that can speak for a
        # browser user; it proves itself with a shared secret on a trusted
        # hop and names the user it authenticated. Cloudflare Access is
        # translated by that proxy, never read here.
        proxy_refused = False
        if self.headers.get("X-Rebar-User") is not None:
            user = identity.proxy_assertion(
                self.headers, self._client_ip(), PROXY_TOKEN)
            if user:
                self._set_principal(user, "proxy")
                self._audit("proxy_assertion")
                return True
            # An unproven assertion is ignored for the identity decision, but
            # it is remembered: falling through to anonymous would turn a
            # spoofed header into a valid caller. Falling through to a real
            # bearer or session is not a downgrade and stays allowed.
            proxy_refused = True
            self._audit("proxy_assertion_refused", outcome="denied",
                        detail={"source": self._client_ip(),
                                "configured": bool(PROXY_TOKEN)})
        # 2. An explicit bearer: a session, a hashed service key, or a legacy
        # key. The header wins over the cookie - a browser session is
        # ambient, while the header is the caller's statement about who it is.
        given = identity.bearer(self.headers)
        if given.startswith("rs1."):
            try:
                record = identity.verify_session(given, ip=self._client_ip())
            except identity.IdentityError as exc:
                self._auth_error = exc
                return False
            if not record:
                return False
            self._set_principal(record["user"], "session", record["sid"])
            self._principal["session_method"] = record.get("method")
            return True
        if identity.looks_like_service_key(given):
            try:
                record = identity.service_key_store().verify(given)
            except identity.IdentityError as exc:
                self._auth_error = exc
                return False
            if not record:
                return False
            self._set_principal(record["user"], "service_key")
            self._audit("service_key_used",
                        detail={"key": record.get("id")})
            return True
        # 3. The browser cookie, when no bearer was sent.
        token = "" if given else identity.cookie_session_token(self.headers)
        if token:
            try:
                record = identity.verify_session(token, ip=self._client_ip())
            except identity.IdentityError as exc:
                self._auth_error = exc
                return False
            if not record:
                return False
            self._set_principal(record["user"], "session", record["sid"])
            self._principal["session_method"] = record.get("method")
            return True
        # 4. The legacy environment keys: one bearer bound to CHAT_USER, or a
        # token map. Kept while deployments move to sessions and service
        # keys; they cannot be revoked without a restart, which is why the
        # transition is documented rather than silent.
        tokens = {}
        if API_KEY:
            tokens[API_KEY] = CHAT_USER
        if API_KEYS:
            tokens.update(API_KEYS)
        if not tokens:
            if proxy_refused or not ALLOW_ANONYMOUS:
                return False
            self._set_principal(CHAT_USER, "anonymous")
            return True
        h = self.headers.get("Authorization", "")
        matched_user = None
        for tok, user in tokens.items():
            try:
                matched = hmac.compare_digest(h, "Bearer %s" % tok)
            except TypeError:
                # compare_digest refuses non-ASCII str; the header is
                # latin-1 text, so such a value simply cannot be a key
                matched = False
            if matched:
                matched_user = user
        if matched_user is not None:
            self._set_principal(matched_user, "api_key")
            return True
        return False

    def _unauthorized(self):
        """The 401 body, naming the missing configuration when there is one."""
        failure = getattr(self, "_auth_error", None)
        if failure is not None:
            # A corrupt store or a half-configured secret is not "no key":
            # answer with its own status and code so an operator can see it.
            return self._json(failure.status, failure.payload())
        if not (API_KEY or API_KEYS) and not ALLOW_ANONYMOUS:
            if identity.oidc_configured():
                message = ("not signed in: start at "
                           "/v1/rebar/auth/oidc/login")
            elif identity.local_auth_enabled():
                message = ("not signed in: POST /v1/rebar/auth/local for a "
                           "local session, or send a bearer key")
            else:
                message = ("no API key is configured: set REBAR_API_KEY or "
                           "REBAR_API_KEYS, or REBAR_ALLOW_ANONYMOUS=1 for a "
                           "single-user local server")
        else:
            message = "invalid API key"
        return self._json(401, {"error": {"message": message}},
                          {"WWW-Authenticate": 'Bearer realm="rebar"'})

    def _auth_user(self):
        return getattr(self, "_req_user", None) or CHAT_USER

    def _is_admin(self):
        """Whether the caller may change this install's server configuration."""
        return bool(getattr(self, "_req_user", None)) \
            and self._req_user in ADMIN_USERS

    def _require_admin(self):
        """Answer 403 and return False unless the caller is an operator."""
        if self._is_admin():
            return True
        self._audit("admin_denied", outcome="denied",
                    detail={"path": self._route()})
        self._json(403, {"error": {"message": "admin user required"}})
        return False

    # -- identity surface ----------------------------------------------
    # These routes decide who a caller is; the workspace routes below decide
    # what that person may reach. Keeping them separate is what lets a login
    # run without a workspace and a workspace turn run without re-login.
    def _query(self):
        return urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)

    def _redirect(self, location, headers=None):
        """A 302 with no body, for the browser half of an OIDC login."""
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()

    def _login_limited(self):
        ok, retry = _LOGIN_RATE.take("login:" + self._client_ip())
        if ok:
            return None
        identity.audit("login_rate_limited", outcome="denied",
                       ip=self._client_ip(),
                       rid=getattr(self, "_rid", ""))
        return self._json(429, {"error": {
            "message": "too many login attempts, retry in %ds" % retry}},
            {"Retry-After": str(retry)})

    @staticmethod
    def _safe_next(target, fallback="/"):
        """Only a local absolute path may be a post-login redirect."""
        target = str(target or "")
        if target.startswith("/") and not target.startswith("//"):
            return target
        return fallback

    def _oidc_login_get(self):
        limited = self._login_limited()
        if limited is not None:
            return limited
        try:
            url, state = identity.oidc_start(
                self._safe_next((self._query().get("next") or [None])[0]))
        except identity.IdentityError as exc:
            return self._json(exc.status, exc.payload())
        return self._redirect(url, {"Set-Cookie": identity.state_cookie(state)})

    def _oidc_callback_get(self):
        limited = self._login_limited()
        if limited is not None:
            return limited
        query = {key: values[-1] for key, values in self._query().items()}
        state = identity.cookies(self.headers.get("Cookie")).get(
            identity.OIDC_STATE_COOKIE)
        try:
            user, _claims, next_path = identity.oidc_finish(
                query, state, ip=self._client_ip())
            token, payload = identity.session_store().issue(
                user, method="oidc", ip=self._client_ip(),
                user_agent=self.headers.get("User-Agent"))
        except identity.IdentityError as exc:
            return self._json(exc.status, exc.payload(), {
                "Set-Cookie": identity.clear_state_cookie()})
        next_path = self._safe_next(next_path)
        return self._redirect(
            next_path,
            {"Set-Cookie": identity.session_cookie(token),
             "X-Rebar-Session-Expires": str(payload["exp"])})

    def _auth_local_login(self):
        """Dev fallback: passwordless login on a machine that asked for it.

        REBAR_LOCAL_AUTH=1 is the switch, loopback is the boundary, and
        REBAR_LOCAL_USERS names who may be entered as. Nothing here exists
        unless the operator turned it on; a deployment with OIDC never needs
        it.
        """
        if not identity.local_auth_enabled():
            return self._json(404, {"error": {"message": "not found"}})
        limited = self._login_limited()
        if limited is not None:
            return limited
        source = self._client_ip()
        secret = identity.local_auth_token()
        given = identity.bearer(self.headers)
        ok_source = identity.trusted_proxy_source(source)
        if not ok_source and secret:
            try:
                ok_source = hmac.compare_digest(given, secret)
            except TypeError:
                ok_source = False
        if not ok_source:
            identity.audit("local_login_refused", outcome="denied",
                           ip=source, detail={"reason": "source"})
            return self._json(403, {"error": {
                "message": "local login is only allowed from the loopback "
                           "hop"}})
        body = self._read_body()
        if body is None:
            return
        user = str(body.get("user") or CHAT_USER)
        allowed = identity.local_auth_users()
        if allowed and user not in allowed:
            identity.audit("local_login_refused", outcome="denied", user=user,
                           ip=source, detail={"reason": "not_allowed"})
            return self._json(403, {"error": {
                "message": "that user is not in REBAR_LOCAL_USERS"}})
        if not allowed and user != CHAT_USER:
            return self._json(403, {"error": {
                "message": "name the users in REBAR_LOCAL_USERS to enter as "
                           "anyone but the chat user"}})
        if not _valid_user(user):
            return self._json(400, {"error": {"message":
                                              "invalid user name"}})
        provisioned = identity.scim_directory().by_name(user)
        if provisioned is not None and not provisioned.get("active", True):
            identity.audit("local_login_refused", outcome="denied", user=user,
                           ip=source, detail={"reason": "deprovisioned"})
            return self._json(403, {"error": {
                "message": "that user has been deprovisioned"}})
        token, payload = identity.session_store().issue(
            user, method="local", ip=source,
            user_agent=self.headers.get("User-Agent"))
        return self._json(200, {"ok": True, "user": user,
                                "method": "local",
                                "expires": payload["exp"]},
                          {"Set-Cookie": identity.session_cookie(token),
                           "Cache-Control": "no-store"})

    def _auth_logout(self):
        """Revoke the presented session if it is one; idempotent on purpose."""
        token = identity.request_session_token(self.headers)
        if token:
            record = identity.verify_session(token, ip=self._client_ip(),
                                             touch=False)
            if record:
                identity.session_store().revoke(record["sid"],
                                                reason="logout")
        return self._json(200, {"ok": True},
                          {"Set-Cookie": identity.clear_session_cookie()})

    def _auth_me_get(self):
        principal = getattr(self, "_principal", None) or {}
        return self._json(200, {
            "user": self._auth_user(), "admin": self._is_admin(),
            "auth": {"method": principal.get("method"),
                     "session_method": principal.get("session_method"),
                     "session": bool(principal.get("session_id"))}})

    def _auth_sessions_get(self):
        qs = self._query()
        user = (qs.get("user") or [self._auth_user()])[-1]
        if user != self._auth_user() and not self._is_admin():
            return self._json(403, {"error": {
                "message": "admin user required"}})
        current = (getattr(self, "_principal", None) or {}).get("session_id")
        rows = identity.session_store().list(user)
        for row in rows:
            row["current"] = row.get("id") == current
        return self._json(200, {"user": user, "sessions": rows})

    def _auth_sessions_revoke(self):
        body = self._read_body()
        if body is None:
            return
        user = str(body.get("user") or self._auth_user())
        if user != self._auth_user() and not self._is_admin():
            return self._json(403, {"error": {
                "message": "admin user required"}})
        store = identity.session_store()
        if body.get("all"):
            gone = store.revoke_user(user, reason="revoked_by_request",
                                     actor=self._auth_user())
            return self._json(200, {"ok": True, "user": user,
                                    "revoked": len(gone)})
        sid = str(body.get("session_id") or body.get("id") or "")
        if not sid:
            return self._json(400, {"error": {
                "message": "session_id or all is required"}})
        owner = [row for row in store.list(user) if row.get("id") == sid]
        if not owner:
            return self._json(404, {"error": {
                "message": "no such session for that user"}})
        store.revoke(sid, reason="revoked_by_request",
                     actor=self._auth_user())
        return self._json(200, {"ok": True, "session": sid})

    def _service_keys_get(self):
        if not self._require_admin():
            return
        qs = self._query()
        user = (qs.get("user") or [None])[-1]
        return self._json(200, {"keys": identity.service_key_store().list(
            user)})

    def _service_keys_post(self):
        if not self._require_admin():
            self._discard_body()
            return
        body = self._read_body()
        if body is None:
            return
        store = identity.service_key_store()
        if body.get("revoke") or body.get("action") == "revoke":
            out = store.revoke(str(body.get("id") or ""),
                               actor=self._auth_user())
            if not out:
                return self._json(404, {"error": {
                    "message": "no such service key"}})
            return self._json(200, {"ok": True, "key": out})
        try:
            token, record = store.create(
                str(body.get("user") or self._auth_user()),
                label=body.get("label"),
                expires_days=body.get("expires_days"),
                actor=self._auth_user())
        except identity.IdentityError as exc:
            return self._json(exc.status, exc.payload())
        # The clear token is returned exactly once; it is never stored.
        return self._json(201, {"ok": True, "token": token, "key": record},
                          {"Cache-Control": "no-store"})

    def _service_keys_revoke(self):
        if not self._require_admin():
            self._discard_body()
            return
        body = self._read_body()
        if body is None:
            return
        out = identity.service_key_store().revoke(
            str(body.get("id") or body.get("key") or ""),
            actor=self._auth_user())
        if not out:
            return self._json(404, {"error": {
                "message": "no such service key"}})
        return self._json(200, {"ok": True, "key": out})

    # -- SCIM provisioning hooks ---------------------------------------
    # A trust domain separate from a person's session: an IdP's provisioning
    # agent presents REBAR_SCIM_TOKEN and may manage the directory, but it
    # never makes turns. Group changes act as REBAR_SCIM_ACTOR, so the
    # organisation model's own role checks still decide what provisioning
    # may do; the token never becomes a superuser.
    def _scim_authorized(self):
        """True/False when SCIM is configured, None when it is off."""
        token = identity.scim_token()
        if not token:
            return None
        given = identity.bearer(self.headers)
        try:
            return hmac.compare_digest(given, token)
        except TypeError:
            return False

    @staticmethod
    def _scim_error(status, message, scim_type=None):
        body = {"schemas": ["urn:ietf:params:scim:api:messages:2.0:Error"],
                "detail": str(message)[:200], "status": str(status)}
        if scim_type:
            body["scimType"] = str(scim_type)
        return body

    def _scim_reply(self, status, body):
        return self._json(status, body,
                          {"Content-Type": "application/scim+json"})

    def _scim_route(self, method, path):
        allowed = self._scim_authorized()
        if allowed is None:
            return self._json(404, {"error": {"message": "not found"}})
        if not allowed:
            identity.audit("scim_auth_refused", outcome="denied",
                           ip=self._client_ip(),
                           rid=getattr(self, "_rid", ""))
            return self._scim_reply(401, self._scim_error(
                401, "invalid SCIM bearer token"))
        rest = path[len("/scim/v2/"):].strip("/") if path.startswith(
            "/scim/v2/") else ""
        parts = [part for part in rest.split("/") if part]
        resource = parts[0] if parts else ""
        ident = parts[1] if len(parts) > 1 else None
        if resource == "ServiceProviderConfig" and method == "GET":
            return self._scim_reply(200, {
                "schemas": ["urn:ietf:params:scim:schemas:core:2.0:"
                            "ServiceProviderConfig"],
                "patch": {"supported": True},
                "bulk": {"supported": False, "maxOperations": 0,
                         "maxPayloadSize": 0},
                "filter": {"supported": True, "maxResults": 100},
                "changePassword": {"supported": False},
                "sort": {"supported": False},
                "etag": {"supported": False},
                "authenticationSchemes": [{
                    "type": "oauthbearertoken", "name": "Bearer",
                    "description": "REBAR_SCIM_TOKEN"}]})
        if resource == "Users":
            return self._scim_users(method, ident)
        if resource == "Groups":
            return self._scim_groups(method, ident)
        return self._scim_reply(404, self._scim_error(404, "not found"))

    def _scim_users(self, method, ident):
        directory = identity.scim_directory()
        if method == "GET" and ident is None:
            qs = self._query()
            rows = directory.list((qs.get("filter") or [None])[-1])
            total = len(rows)
            try:
                start = max(1, int((qs.get("startIndex") or ["1"])[-1]))
                count = min(100, max(0, int((qs.get("count") or ["50"])[-1])))
            except ValueError:
                start, count = 1, 50
            page = rows[start - 1:start - 1 + count]
            return self._scim_reply(200, identity.scim_list_response(
                [identity.scim_user_resource(row) for row in page],
                total=total, start=start, count=len(page)))
        if method == "POST" and ident is None:
            body = self._read_body()
            if body is None:
                return
            emails = body.get("emails") or []
            email = (emails[0] or {}).get("value") if emails else None
            name = body.get("name") or {}
            display = body.get("displayName") or name.get("formatted") \
                or " ".join(part for part in (name.get("givenName"),
                                             name.get("familyName")) if part)
            try:
                row = directory.create(
                    str(body.get("userName") or ""),
                    external_id=body.get("externalId"),
                    display=display, email=email)
            except identity.IdentityError as exc:
                return self._scim_reply(exc.status, self._scim_error(
                    exc.status, exc.message, exc.code))
            return self._scim_reply(201, identity.scim_user_resource(row))
        if ident is None:
            return self._scim_reply(405, self._scim_error(
                405, "method not allowed"))
        row = directory.get(ident)
        if row is None:
            return self._scim_reply(404, self._scim_error(
                404, "no such user"))
        if method == "GET":
            return self._scim_reply(200, identity.scim_user_resource(row))
        if method in ("PATCH", "PUT"):
            body = self._read_body()
            if body is None:
                return
            operations = body.get("Operations") or body.get("operations")
            if method == "PUT":
                operations = [{"op": "replace", "path": "", "value": body}]
            try:
                row = directory.patch(ident, operations or [])
            except identity.IdentityError as exc:
                return self._scim_reply(exc.status, self._scim_error(
                    exc.status, exc.message, exc.code))
            return self._scim_reply(200, identity.scim_user_resource(row))
        if method == "DELETE":
            row = directory.deactivate(ident)
            return self._scim_reply(200, identity.scim_user_resource(row))
        return self._scim_reply(405, self._scim_error(
            405, "method not allowed"))

    def _scim_actor_name(self):
        return identity.scim_actor() or ""

    def _scim_groups(self, method, ident):
        actor = self._scim_actor_name()
        if not _valid_user(actor):
            return self._scim_reply(503, self._scim_error(
                503, "group provisioning needs REBAR_SCIM_ACTOR, a workspace "
                     "user with organisation rights"))
        if method == "GET" and ident is None:
            out = ctl(actor).org_list(all_orgs=self._is_platform_admin(actor))
            orgs = out.get("orgs") if isinstance(out, dict) else []
            resources = [self._scim_group_resource(actor, str(org.get("id")))
                         for org in (orgs or [])[:100]]
            return self._scim_reply(200, identity.scim_list_response(
                resources, total=len(resources)))
        if method == "POST" and ident is None:
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("displayName") or "").strip()
            if not name:
                return self._scim_reply(400, self._scim_error(
                    400, "displayName is required"))
            slug = str(body.get("externalId") or "").strip() or None
            out = ctl(actor).org_create(name, slug=slug)
            if not (isinstance(out, dict) and out.get("ok")):
                return self._scim_org_error(out)
            org = (out.get("org") or {}).get("id") or out.get("id")
            return self._scim_reply(201, self._scim_group_resource(
                actor, str(org)))
        if ident is None:
            return self._scim_reply(405, self._scim_error(
                405, "method not allowed"))
        if method == "GET":
            return self._scim_reply(200, self._scim_group_resource(
                actor, ident))
        if method == "PATCH":
            body = self._read_body()
            if body is None:
                return
            operations = body.get("Operations") or body.get("operations") \
                or []
            for op in operations:
                if not isinstance(op, dict):
                    continue
                action = str(op.get("op") or "").lower()
                path = str(op.get("path") or "")
                value = op.get("value")
                members = value if isinstance(value, list) else \
                    (value.get("members") if isinstance(value, dict) else [])
                if path.lower().startswith("members") and action in (
                        "add", "replace"):
                    for member in members or []:
                        uid = str((member or {}).get("value") or "")
                        role = str((member or {}).get("role") or "member")
                        out = ctl(actor).org_member_add(ident, uid, role=role)
                        if not (isinstance(out, dict) and out.get("ok")):
                            return self._scim_org_error(out)
                elif path.lower().startswith("members") and action == "remove":
                    for member in members or []:
                        uid = str((member or {}).get("value") or "")
                        out = ctl(actor).org_member_remove(ident, uid)
                        if not (isinstance(out, dict) and out.get("ok")):
                            return self._scim_org_error(out)
            return self._scim_reply(200, self._scim_group_resource(
                actor, ident))
        if method == "DELETE":
            return self._scim_reply(403, self._scim_error(
                403, "organisation deletion is not a provisioning "
                     "operation; remove members instead"))
        return self._scim_reply(405, self._scim_error(
            405, "method not allowed"))

    def _is_platform_admin(self, user):
        return user in ADMIN_USERS

    def _scim_group_resource(self, actor, org):
        members = []
        out = ctl(actor).org_members(org)
        for row in ((out.get("members") if isinstance(out, dict) else [])
                    or []):
            members.append({"value": row.get("user"),
                            "display": row.get("user"),
                            "role": row.get("role"), "type": "User"})
        info = ctl(actor).org_get(org)
        doc = (info.get("org") if isinstance(info, dict) else {}) or {}
        return {"schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"],
                "id": org, "externalId": org,
                "displayName": doc.get("name") or org,
                "members": members,
                "meta": {"resourceType": "Group",
                         "location": "/scim/v2/Groups/" + str(org)}}

    def _scim_org_error(self, out):
        code = str((out or {}).get("code") or "error") \
            if isinstance(out, dict) else "error"
        status = self._ORG_STATUS.get(code, 400)
        return self._scim_reply(status, self._scim_error(
            status, (out or {}).get("error") if isinstance(out, dict)
            else "organisation operation failed", code))

    # -- organisation surface ------------------------------------------
    # The tool server owns the model (membership, roles, invites, caps); this
    # process owns only the wire: it authenticates the person, forwards the
    # request to that person's workspace, and maps a refusal code to a status.
    _ORG_STATUS = {"forbidden": 403, "not_found": 404, "rate_limited": 429,
                   "quota_exceeded": 409, "already_member": 409,
                   "invite_invalid": 404, "invite_expired": 410,
                   "invite_revoked": 410, "invite_used": 410,
                   "owner_must_transfer": 409, "org_exists": 409,
                   "store_corrupt": 500, "budget_exceeded": 429,
                   "invalid_budget": 400, "sync_error": 400}

    @staticmethod
    def _flag(value):
        """A request flag, read strictly: the string "false" is not true."""
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value == 1
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes")
        return False

    def _org_route(self, path):
        """(org, sub) for an organisation path, or None when it is not one."""
        m = _ORG_PATH_RE.match(path)
        return (m.group(1), m.group(2)) if m else None

    def _org_reply(self, out, ok=200):
        """One answer from the organisation model, with its refusal status."""
        if not isinstance(out, dict):
            return self._json(ok, {"result": out})
        if out.get("ok") is False:
            code = str(out.get("code") or "")
            status = self._ORG_STATUS.get(code, 400)
            headers = {}
            if code == "rate_limited" and out.get("retry_after"):
                headers["Retry-After"] = str(out["retry_after"])
            return self._json(status, out, headers)
        return self._json(ok, out)

    def _me_payload(self):
        c = ctl(self._auth_user())
        orgs = c.org_list()
        principal = getattr(self, "_principal", None) or {}
        return {"user": self._auth_user(), "admin": self._is_admin(),
                "profile": c.profile(), "onboarding": c.onboarding(),
                "orgs": orgs.get("orgs") if isinstance(orgs, dict) else [],
                # Additive: the dashboard contract keeps every old key, while
                # a client can tell a session from a service key or a legacy
                # bearer without guessing from REBAR_* configuration.
                "auth": {"method": principal.get("method"),
                         "session_method": principal.get("session_method"),
                         "session": bool(principal.get("session_id"))}}

    def _org_get(self, org, sub):
        c = ctl(self._auth_user())
        if org is None:
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            all_orgs = any(str(v).lower() in ("1", "true", "yes")
                           for v in qs.get("all") or [])
            if all_orgs and not self._is_admin():
                return self._json(403, {"error": {
                    "message": "admin user required"}})
            return self._org_reply(c.org_list(all_orgs=all_orgs))
        if sub is None:
            return self._org_reply(c.org_get(org))
        if sub not in _ORG_SUBS:
            return self._json(404, {"error": {"message": "not found"}})
        if sub == "members":
            return self._org_reply(c.org_members(org))
        if sub == "invites":
            return self._org_reply(c.org_invites(org))
        if sub == "settings":
            return self._org_reply(c.org_settings(org))
        if sub == "audit":
            return self._org_reply(c.org_audit(org))
        if sub == "audit_verify":
            return self._org_reply(c.org_audit_verify(org))
        if sub == "activity":
            return self._org_reply(c.org_activity(org))
        if sub == "quota":
            return self._org_reply(c.org_quota(org))
        if sub == "learning":
            return self._org_reply(c.org_learning(org))
        if sub == "secrets":
            return self._org_reply(c.org_secrets(org))
        if sub == "budget":
            return self._org_reply(c.org_budget(org))
        if sub == "sync":
            return self._org_reply(c.org_sync(org))
        if sub == "spaces":
            return self._org_reply(c.space_list(org=org))
        # audit_prune is a POST-only action: a GET must not fall through to
        # another resource (it used to answer the secrets list).
        return self._json(404, {"error": {"message": "not found"}})

    def _org_post(self, org, sub, body):
        c = ctl(self._auth_user())
        if org is None:
            return self._org_reply(c.org_create(
                body.get("name"), slug=body.get("slug")))
        if sub is None:
            if self._flag(body.get("delete")):
                return self._org_reply(c.org_delete(org))
            return self._org_reply(c.org_update(
                org, name=body.get("name"), join_mode=body.get("join_mode")))
        if sub == "members":
            action = str(body.get("action") or "add")
            if action == "add":
                return self._org_reply(c.org_member_add(
                    org, body.get("user"), role=body.get("role") or "member"))
            if action == "remove":
                return self._org_reply(c.org_member_remove(
                    org, body.get("user")))
            if action == "role":
                return self._org_reply(c.org_member_set_role(
                    org, body.get("user"), body.get("role")))
            return self._json(400, {"error": {"message":
                                              "action must be add, remove or role"}})
        if sub == "invites":
            action = str(body.get("action") or "create")
            if action == "create":
                return self._org_reply(c.org_invite_create(
                    org, role=body.get("role") or "member",
                    email=body.get("email"),
                    expires_days=body.get("expires_days", 7),
                    max_uses=body.get("max_uses", 1)))
            if action == "revoke":
                return self._org_reply(c.org_invite_revoke(
                    org, body.get("id") or body.get("invite")))
            return self._json(400, {"error": {"message":
                                              "action must be create or revoke"}})
        if sub == "audit_prune":
            return self._org_reply(c.org_audit_prune(
                org, days=body.get("days")))
        if sub == "settings":
            patch = body.get("settings") if isinstance(
                body.get("settings"), dict) else body
            patch = {k: v for k, v in patch.items() if k != "org"}
            return self._org_reply(c.org_settings_set(org, patch))
        if sub == "spaces":
            return self._org_reply(self._space_action(c, org, body))
        if sub == "secrets":
            action = str(body.get("action") or "set")
            if action == "set":
                return self._org_reply(c.org_secret_set(
                    org, body.get("name"), body.get("value")))
            if action == "delete":
                return self._org_reply(c.org_secret_delete(
                    org, body.get("name")))
            return self._json(400, {"error": {"message":
                                              "action must be set or delete"}})
        if sub == "join":
            return self._org_reply(c.org_join(org, code=body.get("code")))
        if sub == "leave":
            return self._org_reply(c.org_leave(org))
        if sub == "delete":
            return self._org_reply(c.org_delete(org))
        if sub == "learning":
            if str(body.get("action") or "") != "migrate":
                return self._json(400, {"error": {
                    "message": "action must be migrate"}})
            return self._org_reply(c.org_learning_migrate(org))
        if sub == "budget":
            action = str(body.get("action") or "set")
            if action == "set":
                return self._org_reply(c.org_budget_set(
                    org, body.get("limits") or body.get("budget") or {},
                    member=body.get("member")))
            if action == "reserve":
                return self._org_reply(c.org_budget_reserve(
                    org, body.get("unit"), amount=body.get("amount", 1),
                    lease_seconds=body.get("lease_seconds", 60),
                    request_id=body.get("request_id")))
            if action == "commit":
                return self._org_reply(c.org_budget_commit(
                    org, body.get("lease"), amount=body.get("amount")))
            if action == "release":
                return self._org_reply(c.org_budget_release(
                    org, body.get("lease"), reason=body.get("reason")))
            return self._json(400, {"error": {"message":
                                              "action must be set, reserve, "
                                              "commit or release"}})
        if sub == "sync":
            action = str(body.get("action") or "merge")
            if action == "merge":
                return self._org_reply(c.org_sync_merge(
                    org, body.get("ops") or []))
            if action == "ack":
                return self._org_reply(c.org_sync_ack(
                    org, body.get("op_ids") or body.get("ops") or []))
            if action == "configure":
                return self._org_reply(c.org_sync_configure(
                    org, origin=body.get("origin"), epoch=body.get("epoch")))
            if action == "resolve":
                return self._org_reply(c.org_sync_resolve(
                    org, body.get("conflict")))
            if action == "reconcile":
                return self._org_reply(c.org_sync_reconcile(org))
            return self._json(400, {"error": {"message":
                                              "action must be merge, ack, "
                                              "configure, resolve or "
                                              "reconcile"}})
        return self._json(404, {"error": {"message": "not found"}})

    def _space_action(self, c, org, body):
        """Map one /orgs/<org>/spaces request onto the controller methods."""
        action = str(body.get("action") or "list")
        if action == "list":
            return c.space_list(org=org)
        if action == "get":
            return c.space_get(body.get("space"))
        if action == "create":
            return c.space_create(body.get("kind"), body.get("name"),
                                  parent=body.get("parent"), org=org)
        if action == "member_add":
            return c.space_member_add(body.get("space"), body.get("user"),
                                      role=body.get("role") or "reader")
        if action == "member_remove":
            return c.space_member_remove(body.get("space"), body.get("user"))
        if action == "delete":
            return c.space_delete(body.get("space"))
        if action == "set_space":
            return c.set_space(body.get("space"))
        if action == "relations":
            return c.relation_list(body.get("object") or body.get("space"))
        if action == "relation_add":
            return c.relation_add(body.get("object"), body.get("relation"),
                                  body.get("subject"))
        if action == "relation_remove":
            return c.relation_remove(body.get("object"), body.get("relation"),
                                     body.get("subject"))
        if action == "check":
            return c.access_check(body.get("principal"), body.get("object"),
                                  body.get("relation"))
        if action == "record":
            return c.record_acl(body.get("tool"), body.get("record"))
        if action == "share":
            return c.share_record(body.get("tool"), body.get("record"),
                                  body.get("principal"),
                                  role=body.get("role") or "reader")
        if action == "unshare":
            return c.unshare_record(body.get("tool"), body.get("record"),
                                    body.get("principal"))
        if action == "report":
            return c.acl_report()
        if action == "migrate":
            return c.acl_migrate(write=bool(body.get("write")))
        return {"ok": False, "code": "invalid_action",
                "error": "unknown spaces action %r" % action}

    def _org_turn_begin(self, org):
        """Authorise, meter and remember one org-scoped turn.

        Returns an already-sent refusal, or None when the turn may run. The
        controller that runs it is the organisation's shared workspace, which
        is why records, memory, retrieval and learning are all in the same
        scope without any tool needing a flag of its own.
        """
        c = ctl(self._auth_user())
        scope = c.org_scope(org)
        if not scope.get("ok"):
            return self._org_reply(scope)
        quota = c.org_consume_turn(org)
        if not quota.get("ok"):
            return self._org_reply(quota)
        self._org = scope.get("org")
        self._org_role = scope.get("role")
        try:
            c.org_note_turn(self._org)
        except Exception:  # noqa: BLE001 - audit must not break the turn
            pass
        return None

    def _turn_ctl(self):
        """The controller one turn runs on: the org workspace or the person."""
        org = getattr(self, "_org", None)
        if org:
            return ctl("org-" + org)
        return ctl(self._auth_user())

    def _engine_session_id(self, sid):
        """The session key the engine's own turn state uses.

        An organisation's workspace is one controller shared by every
        member, so a bare session id would put two people's pending
        confirmations, plan and last action in one slot: a member who
        reused the id could confirm a write another member armed. The
        acting person is part of the key, while the workspace (records,
        memory, retrieval) stays shared. The session-context store is
        already scoped by user, so it keeps the caller's plain id.
        """
        if not sid or not getattr(self, "_org", None):
            return sid
        return "%s\x1f%s" % (self._auth_user(), sid)

    def _org_read_ctl(self):
        """(controller, refusal) for a read that names X-Rebar-Org.

        A viewer may read the shared workspace, so this check is looser than
        the turn check; it never meters anything. No header means the person's
        own workspace, exactly as before organisations existed.
        """
        org = str(self.headers.get("X-Rebar-Org") or "").strip()
        if not org:
            return None, None
        scope = ctl(self._auth_user()).org_scope(org, for_turn=False)
        if not scope.get("ok"):
            return None, scope
        return ctl("org-" + org), None

    def _admin_gate(self, tool, action):
        """(ok, note) for one management capability, from the harness policy.

        The policy is loaded here, in the API process, because it is the same
        environment the tool server is given; no policy configured means the
        documented default-open single-user behaviour. A policy that cannot
        load denies: a configured guard must never silently disappear.
        """
        try:
            import rebartools.rebar_access as _ra
            pol = _ra.load_policy()
        except Exception as exc:
            return False, "the access policy could not be loaded (%s)" % (
                type(exc).__name__,)
        if pol is None:
            return True, None
        ok, note = _ra.SafePolicy(pol).allowed(self._auth_user(), {
            "kind": "admin", "tool": tool, "action": action,
            "mutation": True,
            # This route *is* the administrative surface, so it declares
            # that capability. Without it CapabilityPolicy would deny every
            # management route even when RulePolicy explicitly allowed it.
            "spec": {"capability": {"privileges": ["administrative"]}}})
        return bool(ok), note

    def _admin_refusal(self, tool, action):
        """A 403 response when the policy denies, else None."""
        ok, note = self._admin_gate(tool, action)
        if ok:
            return None
        METRICS.inc("rebar_rejected_total", {"why": "policy"})
        return self._json(403, {"error": {
            "message": "the access policy denies %s:%s" % (tool, action),
            "note": note}})

    def _rate_limited(self):
        """A 429 response when this principal is over its rate, else None.

        One bucket per authenticated user, not per process: behind a tunnel
        every request arrives from 127.0.0.1, so an address-keyed limiter was
        one global bucket for every tenant. Applied before any route runs, so
        a management route costs a token like a turn does.
        """
        ok, retry = RATE.take(self._auth_user())
        if ok:
            return None
        METRICS.inc("rebar_rejected_total", {"why": "rate"})
        if not self._discard_body():
            self.close_connection = True
        self._json(429, {"error": {
            "message": "too many turns, retry in %ds" % retry,
            "type": "rate_limit_error", "code": "rate_limit_exceeded"}},
            {"Retry-After": str(retry)})
        return True

    def do_OPTIONS(self):
        origin = self.headers.get("Origin") or ""
        if not _CORS_ORIGIN_RE.match(origin):
            self.close_connection = True
            return self._raw(403, b"", "text/plain")
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", origin)
        self.send_header("Access-Control-Allow-Methods",
                         "GET, HEAD, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers",
                         "Authorization, Content-Type, Idempotency-Key, "
                         "X-Rebar-UI, X-Rebar-Org")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Vary", "Origin")
        self.end_headers()

    def do_HEAD(self):
        """HEAD is GET without the body: same status and headers."""
        self._head = True
        return self.do_GET()

    def _method_not_allowed(self):
        if not self._discard_body():
            self.close_connection = True
        return self._json(405, {"error": {"message": "method not allowed"}},
                          {"Allow": "GET, HEAD, POST, OPTIONS"})

    def _scim_method(self, method):
        """PATCH/PUT/DELETE exist only for the SCIM provisioning surface."""
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/scim/v2/"):
            return self._scim_route(method, path)
        return self._method_not_allowed()

    def do_PATCH(self):
        return self._scim_method("PATCH")

    def do_PUT(self):
        return self._scim_method("PUT")

    def do_DELETE(self):
        return self._scim_method("DELETE")

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        # Login and provisioning run before the workspace gate: they are how a
        # caller becomes someone, or how an IdP manages the directory, and
        # neither is a turn in a person's workspace.
        if path.startswith("/scim/v2/"):
            return self._scim_route("GET", path)
        if path in ("/v1/rebar/auth/oidc/login",
                    "/v1/rebar/auth/oidc/login/"):
            return self._oidc_login_get()
        if path in ("/v1/rebar/auth/oidc/callback",
                    "/v1/rebar/auth/oidc/callback/"):
            return self._oidc_callback_get()
        if path.startswith("/v1/rebar/") or path in ("/metrics",
                                                    "/ui/download"):
            # The read routes are cheap per call but not free (a memory export
            # walks the store): one principal gets one bucket, like a turn.
            if not self._authorized():
                return self._unauthorized()
            if self._rate_limited():
                return
        if path == "/ui":
            return self._raw(200, UI_PAGE.encode("utf-8"),
                             "text/html; charset=utf-8")
        if path == "/ui/aliases":
            return self._raw(200, ALIASES_PAGE.encode("utf-8"),
                             "text/html; charset=utf-8")
        if path == "/ui/download":
            if not self._authorized():
                return self._unauthorized()
            # Keyless on loopback like the records reads, and basename-only:
            # the exports directory of this install is the whole surface, so
            # no path a caller names can reach anything the engine did not
            # just write there.
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            name = _export_name((qs.get("file") or [""])[0])
            if name is None:
                return self._json(400, {"error": {"message": "bad export name"}})
            exports = os.path.join(ctl(self._auth_user()).data, "exports")
            fpath = os.path.join(exports, name)
            try:
                # A link planted at the export's name would make the download
                # read its target. Resolve, require the exports dir, then open
                # with O_NOFOLLOW so a swap between the two cannot win.
                if os.path.commonpath([os.path.realpath(fpath),
                                       os.path.realpath(exports)]) \
                        != os.path.realpath(exports):
                    raise OSError("outside exports")
                fd = os.open(fpath, os.O_RDONLY
                             | getattr(os, "O_NOFOLLOW", 0))
            except (OSError, ValueError):
                return self._json(404, {"error": {"message":
                                                  "no such export"}})
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                os.close(fd)
                return self._json(404, {"error": {"message":
                                                  "no such export"}})
            with os.fdopen(fd, "rb") as fh:
                body = fh.read()
            ctype = {
                ".xlsx": "application/vnd.openxmlformats-officedocument."
                         "spreadsheetml.sheet",
                ".csv": "text/csv",
                ".json": "application/json",
                ".md": "text/markdown; charset=utf-8",
                ".pdf": "application/pdf",
                ".docx": "application/vnd.openxmlformats-officedocument."
                         "wordprocessingml.document",
            }.get(os.path.splitext(name)[1].lower(), "application/octet-stream")
            return self._raw(200, body, ctype, {
                "Content-Disposition": 'attachment; filename="%s"' % name})
        if path in ("/healthz", "/health"):
            # cheap and unauthenticated on purpose: a supervisor asks often
            # and this answer costs nothing and exposes no record
            _dec = decoder_state()
            return self._json(200, {
                "ok": True, "model": MODEL_ID, "user": CHAT_USER,
                "uptime_s": round(time.time() - STARTED, 1),
                "rss_mb": rebar_ops.rss_mb(),
                "inflight": _INFLIGHT[0],
                # which tier can answer, and how far the warm-up got: both are
                # read from state, neither loads anything
                "tier": _tier_payload()["declared"],
                "decoder": _dec["state"], "decoder_ms": _dec["ms"],
                "decoder_backend": _dec["backend"],
                "decoder_detail": _dec["detail"]})
        if path == "/metrics":
            if not self._authorized():
                return self._unauthorized()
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
                # Which arithmetic serves, and whether torch is even allowed
                # here: the served path is Rust, so a 1 under torch_allowed in
                # a serving process is a policy violation, not a setting.
                METRICS.set("rebar_decoder_rust_loaded",
                            1 if st.get("rust_loaded") else 0)
                METRICS.set("rebar_decoder_torch_allowed",
                            1 if st.get("torch_allowed") else 0)
                METRICS.set("rebar_decoder_serving",
                            1 if st.get("serving") else 0)
            return self._raw(200, METRICS.render().encode("utf-8"),
                             "text/plain; version=0.0.4; charset=utf-8")
        if path in ("/v1/models", "/models"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, {"object": "list", "data": [_model_entry()]})
        model_prefix = next((p for p in ("/v1/models/", "/models/")
                             if path.startswith(p)), None)
        if model_prefix is not None:
            # Same key as the list: a model id is not a secret, but the
            # surface that names what this server answers is one surface.
            if not self._authorized():
                return self._unauthorized()
            mid = urllib.parse.unquote(path[len(model_prefix):]).strip("/")
            if mid == MODEL_ID:
                return self._json(200, _model_entry())
            return self._json(404, {"error": {
                "message": "model %r does not exist" % mid,
                "type": "invalid_request_error", "param": "model",
                "code": "model_not_found"}})
        if path in ("/v1/rebar/records", "/v1/rebar/records/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _records_payload(user=self._auth_user(),
                                                    controller=c))
        if path in ("/v1/rebar/memory", "/v1/rebar/memory/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _memory_payload(user=self._auth_user(),
                                                   controller=c))
        if path in ("/v1/rebar/memory/export", "/v1/rebar/memory/export/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _memory_export(user=self._auth_user(),
                                                  controller=c), {
                "Content-Disposition":
                    'attachment; filename="rebar-memory.json"'})
        if path in ("/v1/rebar/memory/recall", "/v1/rebar/memory/recall/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            asked = query.get("q") or [""]
            # as of a moment: "what did I believe on 1 March" is a different
            # question from "what do I believe", and only one of the two answers
            # may still be true
            as_of = (query.get("as_of") or [""])[0] or None
            return self._json(200, _recall(asked[0], as_of=as_of,
                                           user=self._auth_user(),
                                           controller=c))
        if path in ("/v1/rebar/learning", "/v1/rebar/learning/"):
            if not self._authorized():
                return self._unauthorized()
            # keyless on loopback for the same reason the records and memory
            # reads are: it says what this install has learned, not who asked
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, _learning_payload(user=self._auth_user(),
                                                     controller=c))
        if path in ("/v1/rebar/aliases", "/v1/rebar/aliases/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, self._aliases_payload())
        if path in ("/v1/rebar/capabilities", "/v1/rebar/capabilities/"):
            if not self._authorized():
                return self._unauthorized()
            c, refusal = self._org_read_ctl()
            if refusal is not None:
                return self._org_reply(refusal)
            return self._json(200, {"tools": (c or ctl(
                self._auth_user())).capabilities()})
        if path in ("/v1/rebar/canvas", "/v1/rebar/canvas/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, canvas_integration.state(ctl(self._auth_user()).data))
        if path in ("/v1/rebar/canvas/feed", "/v1/rebar/canvas/feed/"):
            if not self._authorized():
                return self._unauthorized()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            refresh = any(str(v).lower() in ("1", "true", "yes")
                          for v in qs.get("refresh") or [])
            return self._json(200, canvas_integration.feed(ctl(self._auth_user()).data, refresh=refresh))
        if path in ("/v1/rebar/connections", "/v1/rebar/connections/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, dashboard_connections.state(ctl(self._auth_user()).data))
        if path in ("/v1/rebar/mcp/profile", "/v1/rebar/mcp/profile/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, mcp_client.profiles(ctl(self._auth_user())))
        if path in ("/v1/rebar/pipelines", "/v1/rebar/pipelines/"):
            if not self._authorized():
                return self._unauthorized()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            name = (qs.get("name") or [None])[0]
            try:
                return self._json(200, _pipeline_payload(
                    self._auth_user(), name=name))
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except Exception as exc:
                return self._json(400, {"error": str(exc)})
        if path in ("/v1/rebar/proactive", "/v1/rebar/proactive/"):
            if not self._authorized():
                return self._unauthorized()
            try:
                can_manage, _note = self._admin_gate(
                    "admin", "proactive_tasks")
            except Exception:
                can_manage = True
            return self._json(200, _proactive_payload(
                self._auth_user(), can_manage=can_manage))
        if path in ("/v1/rebar/proactive/tasks", "/v1/rebar/proactive/tasks/"):
            if not self._authorized():
                return self._unauthorized()
            c = ctl(self._auth_user())
            return self._json(200, {
                "tasks": proactive_mod.task_views(c),
                "timezone": proactive_pipeline.local_zone_name()})
        if path in ("/v1/rebar/proactive/notifications",
                    "/v1/rebar/proactive/notifications/"):
            if not self._authorized():
                return self._unauthorized()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            include_read = any(str(v).lower() in ("1", "true", "yes")
                               for v in qs.get("all") or [])
            c = ctl(self._auth_user())
            return self._json(200, {
                "notifications": proactive_mod.notifications(
                    c, include_read=include_read),
                "quietHours": proactive_mod.quiet_hours(c),
                "quietNow": proactive_mod.in_quiet_hours(c)})
        if path in ("/v1/rebar/settings/autoweb", "/v1/rebar/settings/autoweb/"):
            if not self._authorized():
                return self._unauthorized()
            c = ctl(self._auth_user())
            return self._json(200, {"auto_web": bool(getattr(c, "_auto_web", False))})
        if path in ("/v1/rebar/harness/caps", "/v1/rebar/harness/caps/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, harness_status.memory_usage(
                user=self._auth_user(),
                data_root=ctl(self._auth_user()).data))
        if path in ("/v1/rebar/connections/feed",
                    "/v1/rebar/connections/feed/"):
            if not self._authorized():
                return self._unauthorized()
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            refresh = any(str(v).lower() in ("1", "true", "yes")
                          for v in qs.get("refresh") or [])
            return self._json(200, dashboard_connections.feed(
                ctl(self._auth_user()).data, refresh=refresh))
        if path in ("/v1/rebar/cost", "/v1/rebar/cost/"):
            if not self._authorized():
                return self._unauthorized()
            # a rate, not a ledger: keyless on loopback like the records and
            # memory reads, because it says what this process has spent and
            # nothing about who asked
            return self._json(200, _cost_payload())
        if path in ("/v1/rebar/me", "/v1/rebar/me/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, self._me_payload())
        if path in ("/v1/rebar/auth/me", "/v1/rebar/auth/me/"):
            if not self._authorized():
                return self._unauthorized()
            return self._auth_me_get()
        if path in ("/v1/rebar/auth/sessions", "/v1/rebar/auth/sessions/"):
            if not self._authorized():
                return self._unauthorized()
            return self._auth_sessions_get()
        if path in ("/v1/rebar/service-keys", "/v1/rebar/service-keys/"):
            if not self._authorized():
                return self._unauthorized()
            return self._service_keys_get()
        if path in ("/v1/rebar/me/profile", "/v1/rebar/me/profile/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, ctl(self._auth_user()).profile())
        if path in ("/v1/rebar/me/onboarding", "/v1/rebar/me/onboarding/"):
            if not self._authorized():
                return self._unauthorized()
            return self._json(200, ctl(self._auth_user()).onboarding())
        if path in ("/v1/rebar/users", "/v1/rebar/users/"):
            # The operator directory is installation-wide, so it is the one
            # read here that needs the platform-admin role rather than
            # membership of some organisation.
            if not self._authorized():
                return self._unauthorized()
            if not self._require_admin():
                return
            return self._org_reply(ctl(self._auth_user()).user_directory())
        org_route = self._org_route(path)
        if org_route is not None:
            if not self._authorized():
                return self._unauthorized()
            return self._org_get(*org_route)
        return self._json(404, {"error": {"message": "not found"}})

    def _mcp_reply(self, cid, created, model, got, sse, stream, ptok):
        """Answer a turn that the harness's own tools decided.

        A `tool_calls` entry is a decision the harness executes. Non-empty text
        is the reported result of a tool that already ran, shown as-is and
        never rewritten. Both wire shapes are served because the request chose
        one and the harness matches on it."""
        calls = got.get("tool_calls") or []
        out = strip_answer_scaffolding(got.get("content") or "")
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
        return self._sse_end(sse)

    def _sse_end(self, sse):
        """Close one SSE answer the way OpenAI clients expect.

        `data: [DONE]` is the sentinel every OpenAI SDK waits for before it
        ends the iterator; the chunked terminator closes the HTTP body. The
        sentinel goes out even for an empty answer, so a client never has to
        guess whether a stream ended or was cut.
        """
        if sse is not None:
            sse("[DONE]")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self._sse = False
        return None


    def _web_run_turn(self, req, stream, model, sse, emit_reasoning,
                      emit_event, cid_holder, created_holder,
                      finish_turn, live_parts, on_token=None):
        """The served class's own turn (the engine of the installed wheels).

        `rebartools` wheels pin their `handle()` without hooks, so the web
        surface would lose its lifecycle hooks (auto-web, window/autoweb
        commands, intent fallback) if the repo mixin answered. This runs the
        class turn with `session_id` threaded through it, then the commit
        helpers the repo `_run_turn` uses, so both turns share one record.
        """
        LAST_TRACE.set_user(self._auth_user())
        _sc_sid = _sc.session_id_for(self.headers, req.get("messages"))
        _sc_sid = session_id_of(req.get("messages")) or _sc_sid
        _sc_turns = _sc.merge_turns(
            _sc.recent_rows(_sc_sid, user=self._auth_user()),
            _sc.compact_preamble(req.get("messages"), drop_current=True))
        original = extract_user_text(req.get("messages"))
        text = _sc.resolve_referent(original, _sc_turns)
        if text != original:
            self._web_referent = text
        _say("in", text)
        emit_reasoning("How I decided your last message:\n\n")
        emit_event({"step": "you", "text": text, "ms": 0})
        t0 = time.time()

        def on_event(ev):
            ev["ms"] = int((time.time() - t0) * 1000)
            if sse is not None:
                emit_event(ev)

        # One controller for the whole turn: ctl(self._auth_user()) can evict an idle instance
        # from the cache, so holding `c` for the turn keeps it alive and pinned.
        c = self._turn_ctl()
        r = c.handle(text, on_event=on_event,
                     session_id=self._engine_session_id(_sc_sid),
                     on_token=on_token, actor=self._auth_user(),
                     space=self._requested_space)
        routed, route_ms = (c.last_route_info()
                            if hasattr(c, "last_route_info") else (None, 0))
        out = render(r)
        if isinstance(r, dict):
            self._tool = r.get("tool")
            METRICS.inc("rebar_turns_total",
                        {"status": str(r.get("status") or "-"),
                         "reason": str(r.get("reason") or "-")})
            METRICS.inc("rebar_turns_by_tool",
                        {"tool": str(r.get("tool") or "-")})
        if isinstance(r, dict) and r.get("action") == "session_context":
            out = r.get("reply") or out
        events = compose_trace(text, r, routed, route_ms)
        events[0]["ms"] = 0
        events[-1]["ms"] = int((time.time() - t0) * 1000)
        LAST_TRACE["events"] = events
        if sse is not None:
            for i, ev in enumerate(events[1:], 2):
                emit_event(ev)
        ptok = len(text.encode("utf-8", "replace"))
        try:
            _sc.record_turn(
                _sc_sid, original, out,
                tool=(r.get("tool") if isinstance(r, dict) else None),
                subject=_sc.subject_from_result(r, original),
                user=self._auth_user())
        except Exception:
            pass
        return finish_turn(req, stream, model, sse, live_parts,
                           emit_reasoning, cid_holder[0],
                           created_holder[0], out, r, text, ptok, t0,
                           events=events)

    def do_POST(self):
        """Take a turn slot first, so a flood is refused instead of queued.

        The socket timeout bounds one stalled connection; this bounds how many
        can be in flight at all. A refusal with a sentence and a 503 is the
        honest answer when the alternative is unbounded threads.
        """
        # Login, logout and provisioning are not turns: they run before the
        # workspace gate and the turn-slot budget, because a caller who is not
        # yet anyone still has to be able to become someone.
        path = urllib.parse.urlparse(self.path).path
        if path.startswith("/scim/v2/"):
            return self._scim_route("POST", path)
        if path in ("/v1/rebar/auth/local", "/v1/rebar/auth/local/"):
            return self._auth_local_login()
        if path in ("/v1/rebar/auth/logout", "/v1/rebar/auth/logout/"):
            return self._auth_logout()
        # Refuse an unauthenticated request before it can hold a turn slot:
        # a client that never sends a body would otherwise park one of the
        # bounded slots for the whole socket timeout, with no key at all.
        if not self._authorized():
            # Do not read a body for an unauthenticated caller: closing is
            # both safe (nothing is left to parse) and cheaper than waiting
            # for bytes it was never entitled to have processed.
            self.close_connection = True
            return self._unauthorized()
        if not _TURN_SLOTS.acquire(blocking=False):
            METRICS.inc("rebar_rejected_total", {"why": "busy"})
            self.close_connection = True      # the body was never read
            return self._json(503, {"error": {
                "message": "busy: %d turns already running, retry shortly"
                           % MAX_INFLIGHT,
                "type": "service_unavailable", "code": "overloaded"}},
                {"Retry-After": "1"})
        try:
            return self._post()
        except (BrokenPipeError, ConnectionResetError) as exc:
            # The client left before the answer was delivered. Nothing was
            # received and no state is wrong, so this is not a 500: the old
            # path logged one and then could not even send it.
            rebar_ops.log(rid=getattr(self, "_rid", ""), event="client_gone",
                          path=self._route(), error=type(exc).__name__)
            self.close_connection = True
            return None
        except Exception as exc:
            status, payload = api_errors.http_error(
                exc, getattr(self, "_rid", ""))
            rebar_ops.log(rid=getattr(self, "_rid", ""), event="post_error",
                          path=self._route(), status=status,
                          error=type(exc).__name__, detail=str(exc)[:300])
            if getattr(self, "_code", 0):
                # a response already started (a stream): a second one would
                # corrupt it, so the honest move left is to close
                if getattr(self, "_sse", False):
                    # terminate the chunked SSE body: without this the
                    # client sees a truncated stream, not a finished one
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except Exception:
                        pass
                self.close_connection = True
                return None
            try:
                return self._json(status, payload)
            except Exception:
                self.close_connection = True
                return None
        finally:
            _TURN_SLOTS.release()

    def _verify_route(self):
        """Check one receipt: pure arithmetic over the evidence it carries.

        No key and no turn slot, because this reads no store and reaches no
        model: the body is the evidence, the loopback bind is the boundary. The
        body is still bounded before it is read, for the same reason the chat
        path bounds it, and an unreadable body is refused rather than guessed at.
        """
        req = self._read_body()
        if req is None:
            return
        receipt = req.get("receipt") if isinstance(req, dict) else None
        if receipt is None and isinstance(req, dict):
            receipt = req
        return self._json(200, verify.verify(receipt))

    def _aliases_payload(self):
        """Persisted name relationships the resolver can use: plain
        fact titles (alias edges) and learned aliases, each with its
        source kind so the panel can delete the right store."""
        c = ctl(self._auth_user())
        facts = []
        try:
            for r in c._read("facts") or []:
                title = str(r.get("title") or "").strip()
                if not title or re.match(r"^(.+?)'s\s+.+$", title, re.I):
                    continue
                facts.append({"from": title,
                              "to": str(r.get("value") or ""),
                              "kind": "fact"})
        except Exception:
            pass
        learned = []
        try:
            for r in c._learn_get() or []:
                learned.append({"from": r.get("from"),
                                "to": r.get("to"), "kind": "learned",
                                "created": r.get("created")})
        except Exception:
            pass
        return {"facts": facts, "learned": learned}

    def _aliases_route(self, create):
        """Persist (`create`) or drop (`delete`) one alias.

        Create goes through the ordinary teaching turn so every
        gate (hostile/secret scan, confirm flow) applies exactly as
        if the user had said the sentence. Delete of a learned alias
        uses the learning store; delete of a fact alias rewrites the
        facts archive through the unfiltered load, so hidden records
        are never dropped by a filtered read-modify-write.
        """
        req = self._read_body()
        if req is None:
            return
        body = req if isinstance(req, dict) else {}
        frm = str(body.get("from") or "").strip()
        if not frm:
            return self._json(400, {"error": {"message":
                                              "say which 'from' name"}})
        c = ctl(self._auth_user())
        if create:
            to = str(body.get("to") or "").strip()
            if not to:
                return self._json(400, {"error": {"message":
                                                  "say which 'to' name"}})
            r = c.handle("remember that %s is %s" % (frm, to))
            if isinstance(r, dict) and r.get("status") == "pending_confirm":
                r = c.handle("confirm")
            return self._json(200, {"result": r,
                                    "aliases": self._aliases_payload()})
        if str(body.get("kind") or "fact") == "learned":
            gone = c.forget_learning(frm)
            return self._json(200, {"forgotten": gone,
                                    "aliases": self._aliases_payload()})
        with c._turn_scope():
            c._mark_write()
            rows = c._load("facts") or []
            keep = [r for r in rows
                    if not (str(r.get("title") or "").strip()
                            and str(r["title"]).strip().lower() == frm.lower()
                            and not re.match(r"^(.+?)'s\s+.+$",
                                             str(r["title"]), re.I))]
            deleted = len(rows) - len(keep)
            c._save("facts", keep)
        return self._json(200, {"deleted": deleted,
                                "aliases": self._aliases_payload()})

    def _forget_learning_route(self):
        """Drop a lesson, or every lesson, on the owner's word.

        Destructive, so it sits behind the key with the other writes, and it
        insists on being told what to forget: a body naming neither a phrase nor
        `all` is refused rather than read as "everything", because the wrong
        default here throws away the only copy.
        """
        req = self._read_body()
        if req is None:
            return
        body = req if isinstance(req, dict) else {}
        phrase = body.get("phrase")
        if isinstance(phrase, str) and phrase.strip():
            gone = ctl(self._auth_user()).forget_learning(phrase)
        elif body.get("all") is True:
            gone = ctl(self._auth_user()).forget_learning(None)
        else:
            return self._json(400, {"error": {"message":
                "say which phrase to forget, or \"all\": true"}})
        out = {"forgotten": gone}
        out.update(_learning_payload(user=self._auth_user()))
        return self._json(200, out)

    def _import_route(self):
        """Merge a portable copy back into this machine's memory.

        A write, so it asks for the key the chat path asks for, unlike the two
        reads: anyone who can reach this port on this machine may ask what is
        remembered, and only someone holding the key may add to it. The key is
        checked before the body is read, so a flood of imports cannot make the
        process read and parse a large body it will then refuse anyway.
        """
        req = self._read_body()
        if req is None:
            return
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
        # the import is a write by this workspace: claim the rows for the
        # authenticated user so a bundle can never plant a memory another
        # user would read as their own
        got = memory_import.import_document(doc, write=not dry,
                                           owner=self._auth_user())
        return self._json(400 if got.get("reason") else 200, got)

    def _read_chunked(self):
        """Decode one chunked request body, bounded by MAX_BODY.

        HTTP/1.1 clients may send a body with Transfer-Encoding: chunked and
        no Content-Length. Reading zero bytes for those answered an empty turn
        while the chunks stayed in the socket to be parsed as a bogus next
        request, so the body is either decoded here or the request is refused.
        """
        parts = []
        total = 0
        while True:
            line = self.rfile.readline(65537)
            if not line:
                raise ValueError("truncated chunked body")
            if not line.endswith(b"\n"):
                raise ValueError("chunk size line is not newline-terminated")
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError:
                raise ValueError("bad chunk size %r" % line[:40])
            if size < 0:
                raise ValueError("negative chunk size")
            if size == 0:
                # trailers, then the end of the body
                while True:
                    trailer = self.rfile.readline(65537)
                    if trailer in (b"\r\n", b"\n", b""):
                        break
                return b"".join(parts)
            total += size
            if total > MAX_BODY:
                raise _BodyTooLarge()
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("truncated chunk")
            parts.append(data)
            # the CRLF after each chunk is framing, not payload: ignoring it
            # made a body with a wrong terminator parse as if it were valid
            if self.rfile.read(2) != b"\r\n":
                raise ValueError("bad chunk terminator")

    def _read_body(self):
        """One JSON object from the request body, or None after answering.

        None is also the answer to a literal JSON `null`, so that case is
        refused here instead of being mistaken for "already handled" (which
        sent no response at all). Every route that takes a body goes through
        this, so the length rules, the chunked decoding and the object
        requirement cannot drift apart between them.
        """
        te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
        if te and "chunked" not in te:
            self.close_connection = True
            return self._json(501, {"error": {"message":
                                              "unsupported transfer encoding"}})
        if te and self.headers.get("Content-Length") is not None:
            # Two framing headers are a request-smuggling shape: a proxy may
            # believe the length while this process believes the chunks.
            self.close_connection = True
            return self._json(400, {"error": {"message":
                                              "both transfer-encoding and "
                                              "content-length"}})
        if "chunked" in te:
            try:
                raw = self._read_chunked()
            except OSError:
                # the socket deadline fired mid-body: answer like the
                # Content-Length path does instead of turning it into a 500
                self.close_connection = True
                return self._json(408, {"error": {"message":
                                                  "request body timed out"}})
            except _BodyTooLarge:
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(413, {"error": {"message":
                                                  "body larger than %d bytes"
                                                  % MAX_BODY}})
            except ValueError as e:
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(400, {"error": {"message":
                                                  "bad request: %s" % e}})
        else:
            lengths = {v.strip()
                       for v in (self.headers.get_all("Content-Length") or [])}
            if len(lengths) > 1:
                self.close_connection = True
                return self._json(400, {"error": {"message":
                                                  "conflicting content lengths"}})
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except (TypeError, ValueError):
                self.close_connection = True
                return self._json(411, {"error": {"message":
                                                  "length required"}})
            if n < 0:
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(400, {"error": {"message":
                                                  "negative content length"}})
            if n > MAX_BODY:
                # refuse before reading: a declared 1 GB body must not become
                # a 1 GB read. The connection closes because the body is unread.
                METRICS.inc("rebar_rejected_total", {"why": "body"})
                self.close_connection = True
                return self._json(413, {"error": {"message":
                                                  "body larger than %d bytes"
                                                  % MAX_BODY}})
            try:
                raw = self.rfile.read(n)
            except OSError:
                self.close_connection = True
                return self._json(408, {"error": {"message":
                                                  "request body timed out"}})
        try:
            req = json.loads(raw or b"{}",
                             parse_constant=reject_json_constant)
        except Exception as e:
            METRICS.inc("rebar_rejected_total", {"why": "json"})
            return self._json(400, {"error": {"message": "bad request: %s" % e}})
        if not isinstance(req, dict):
            METRICS.inc("rebar_rejected_total", {"why": "json"})
            return self._json(400, {"error": {"message":
                                              "body must be a JSON object"}})
        problem = json_body_problem(req)
        if problem:
            # Valid JSON syntax, but not representable text or too deep:
            # every writer downstream (log, MCP stdin, archive) encodes UTF-8
            # strictly and every serialiser recurses.
            METRICS.inc("rebar_rejected_total", {"why": "json"})
            return self._json(400, {"error": {"message": problem}})
        return req

    def _discard_body(self):
        """Read and drop an unread request body; True when the connection
        can carry another request afterwards.

        An early answer (405, 404, 403, 429) that leaves the body in the
        socket does not just waste it: the next request on a keep-alive
        connection is parsed from those bytes, which is how a stray JSON
        body became a 501. Draining is bounded by MAX_BODY, and anything
        that cannot be drained safely closes the connection instead.
        """
        te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
        if te and "chunked" in te:
            try:
                self._read_chunked()
                return True
            except (ValueError, _BodyTooLarge, OSError):
                return False
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except (TypeError, ValueError):
            return False
        if n < 0 or n > MAX_BODY:
            return False
        try:
            while n:
                part = self.rfile.read(min(n, 65536))
                if not part:
                    return False
                n -= len(part)
        except OSError:
            return False
        return True

    def _run_turn(self, req, stream, model, sse, emit_reasoning,
                  emit_event, cid_holder, created_holder, on_token=None):
        LAST_TRACE.set_user(self._auth_user())
        text = ""
        original = ""
        ptok = 0
        events = None
        r = None
        t0 = time.time()
        _user_data = self._turn_ctl().data
        try:
            text = extract_user_text(req.get("messages"))
            # Session carry-over: DSH re-sends full history but the engine
            # only ever saw the last user message, so "the second one" had
            # no referent. Resolve ordinals/pronouns against a compact
            # preamble of prior turns (plus the durable store, which is
            # what survives the harness dropping its history), then record
            # this turn durably at the normal return below.
            _sc_sid = _sc.session_id_for(self.headers, req.get("messages"))
            # A stamped turn carries the harness Session explicitly; prefer it
            # over the hash of the first user message, which two different
            # sessions with the same opening line would share.
            _sc_sid = session_id_of(req.get("messages")) or _sc_sid
            _sc_turns = _sc.merge_turns(
                _sc.recent_rows(_sc_sid, user=self._auth_user()),
                _sc.compact_preamble(req.get("messages"), drop_current=True))
            original = text
            text = _sc.resolve_referent(text, _sc_turns)
            _say("in", text)
            if mcp_client is not None:
                _blocked = mcp_client.secret_turn_gate(text)
                if _blocked is not None:
                    return {"early": self._mcp_reply(
                        cid_holder[0], created_holder[0], model, _blocked,
                        sse, stream, len(text.encode("utf-8", "replace"))),
                        "out": None, "r": None, "text": text, "ptok": 0,
                        "t0": None}
            # A harness tool call, or a tool result coming back, is answered
            # here and leaves the record pipeline exactly as it was. When the
            # shortlist is empty or an argument cannot be found in the user's
            # words, this returns None and the model behaves as it always has.
            got = _mcp_turn(self._turn_ctl(), text, req.get("tools") or [],
                            req.get("messages") or [])
            if got is not None and (got.get("tool_calls")
                                    or got.get("content")):
                return {"early": self._mcp_reply(
                    cid_holder[0], created_holder[0], model, got, sse, stream,
                    len(text.encode("utf-8", "replace"))), "out": None, "r": None,
                    "text": text, "ptok": 0, "t0": None}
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
                files, refused, staged_files = verified_file_handles(
                    text, os.path.join(_user_data, ".uploads"))
                if FILE_HANDLE_RE.search(text):
                    text = FILE_HANDLE_RE.sub("", text).strip()
                if refused:
                    why = "; ".join("%s: %s" % (n, w)
                                    for n, w in refused[:3])
                    for staged in staged_files:
                        try:
                            os.unlink(staged)
                        except OSError:
                            pass
                    return {
                        "early": self._mcp_reply(
                            cid_holder[0], created_holder[0], model,
                            {"content": "I can't take that attachment: %s."
                                        % why,
                             "tool_calls": None,
                             "trace": "File intake refused: the handle's "
                                      "path and sha256 did not agree."},
                            sse, stream, len(text.encode("utf-8", "replace"))),
                        "out": None, "r": None, "text": text, "ptok": 0,
                        "t0": None}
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

                c = self._turn_ctl()
                try:
                    r = c.handle(text, files=files, on_event=on_event,
                                 session_id=self._engine_session_id(_sc_sid),
                                 on_token=on_token,
                                 actor=self._auth_user(),
                                 space=self._requested_space)
                finally:
                    for staged in staged_files:
                        try:
                            os.unlink(staged)
                        except OSError:
                            pass
                routed, route_ms = (c.last_route_info()
                                    if hasattr(c, "last_route_info")
                                    else (None, 0))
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
                events = compose_trace(text, r, routed, route_ms)
                events[0]["ms"] = 0
                events[-1]["ms"] = int((time.time() - t0) * 1000)
                if intake_ev is not None:
                    events.insert(1, intake_ev)
                LAST_TRACE["events"] = events
                if sse is not None:
                    # the final doorman verdict streams last, after every
                    # repair/gate event, so the live numbering equals
                    # format_trace()'s
                    emit_event(events[-1])
                _say("out", out)
                # honest accounting: the model reads ONLY the user's turn -
                # the re-sent history is never processed. Billing it as
                # prompt tokens made the GUI divide ~50K context bytes by a
                # sub-millisecond local reply and report ~6.7M tok/s.
                ptok = len(text.encode("utf-8", "replace"))
        except Exception as e:
            # The detail goes to the log, not to the caller: an exception can
            # carry another workspace's path or a fragment of stored data.
            rebar_ops.log(rid=getattr(self, "_rid", ""), event="turn_error",
                          error=type(e).__name__, detail=str(e)[:300])
            out = ("Internal error: the turn could not be completed "
                   "(request %s)." % (getattr(self, "_rid", "") or "-"))
        try:
            _sc.record_turn(
                _sc_sid, original, out,
                tool=(r.get("tool") if isinstance(r, dict) else None),
                subject=_sc.subject_from_result(r, original),
                user=self._auth_user())
        except Exception:
            pass
        return {"early": None, "out": out, "r": r, "events": events,
                "text": text, "ptok": ptok, "t0": t0}

    def _finish_turn(self, req, stream, model, sse, live_parts,
                     emit_reasoning, cid, created, out, r, text,
                     ptok, t0, events=None):
        # `events` is this turn's own trace. The global LAST_TRACE is only
        # the last decision and two concurrent turns overwrite it, so a
        # response that read it could carry another request's steps (and
        # another user's text) in its reasoning. Callers that have the
        # composed list pass it; the default keeps the old single-turn
        # callers (tests, direct use) working.
        if events is None:
            events = LAST_TRACE.get("events", [])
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
                dfiles = (self._turn_ctl().docs or {}).get("files") or []
            except Exception:
                dfiles = []
            for it in ui:
                if (it.get("kind") == "cite" and it.get("path")
                        and not os.path.isabs(str(it["path"]))):
                    for f in dfiles:
                        if os.path.basename(str(f)) == str(it["path"]):
                            it["path"] = f
                            break
        # REBAR is a byte-level LM: one token is one byte. usage reports the
        # bytes the model actually processed this turn (the user's text and
        # the reply), not the wire size of the re-sent conversation history.
        out = _diagram_envelope(strip_answer_scaffolding(out))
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
        # The document is the same turn at a person's altitude: goal,
        # steps with status, evidence, assumptions, uncertainty,
        # verification, answer. Merged beside the flat events so an old
        # consumer keeps reading exactly what it read before.
        # a direct caller (tests, embedded use) may not be a handler; the
        # document is still worth building, just without a user to scope
        _user = self._auth_user() if hasattr(self, "_auth_user") else None
        document = build_trace_document(
            events, r, text, ui, user=_user)
        # the why-turn reads the last decision back; keeping the document
        # beside its events means it explains the same turn, not a newer one
        LAST_TRACE["document"] = document
        payload = {"events": events,
                   "ui": [u for u in ui if isinstance(u, dict)]}
        payload.update(document)
        fence = ("\n```rebar-trace\n"
                 + json.dumps(payload, ensure_ascii=False) + "\n```")
        reasoning = format_trace(events, document) + fence
        if sse is not None and live_parts:
            # the live deltas already carried the readable trace lines;
            # close the reasoning channel with the footer + the fence
            emit_reasoning("\n" + TRACE_FOOTER)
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
                                         "trace": events,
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
        for i, part in enumerate(_content_chunks(out)):
            sse({"id": cid, "object": "chat.completion.chunk",
                 "created": created, "model": model,
                 "ui": ui if i == 0 else [],
                 "evidence": evidence if i == 0 else [],
                 "trace": events if i == 0 else [],
                 "choices": [{"index": 0,
                              "delta": {"content": part},
                              "finish_reason": None}]})
        sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        stream_opts = req.get("stream_options")
        if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
            sse({"id": cid, "object": "chat.completion.chunk", "created": created,
                 "model": model, "choices": [], "usage": usage})
        self._sse_end(sse)

    def _post(self):
        path = urllib.parse.urlparse(self.path).path
        org_route = self._org_route(path)
        me_route = path in ("/v1/rebar/me/profile", "/v1/rebar/me/profile/",
                            "/v1/rebar/me/onboarding",
                            "/v1/rebar/me/onboarding/")
        if not me_route and path in ("/v1/rebar/invites/accept",
                                     "/v1/rebar/invites/accept/"):
            me_route = True
        if org_route is None and not me_route and path not in (
                        "/v1/chat/completions", "/chat/completions",
                        "/v1/rebar/memory/import",
                        "/v1/rebar/memory/import/",
                        "/v1/rebar/learning/forget",
                        "/v1/rebar/learning/forget/",
                        "/v1/rebar/aliases", "/v1/rebar/aliases/",
                        "/v1/rebar/aliases/delete",
                        "/v1/rebar/aliases/delete/",
                        "/v1/rebar/verify", "/v1/rebar/verify/",
                        "/v1/rebar/reconcile", "/v1/rebar/reconcile/",
                        "/v1/rebar/auth/sessions/revoke",
                        "/v1/rebar/auth/sessions/revoke/",
                        "/v1/rebar/service-keys",
                        "/v1/rebar/service-keys/",
                        "/v1/rebar/service-keys/revoke",
                        "/v1/rebar/service-keys/revoke/",
                        "/v1/rebar/canvas/connect",
                        "/v1/rebar/canvas/connect/",
                        "/v1/rebar/canvas/disconnect",
                        "/v1/rebar/canvas/disconnect/",
                        "/v1/rebar/connections/discover",
                        "/v1/rebar/connections/discover/",
                        "/v1/rebar/connections/test",
                        "/v1/rebar/connections/test/",
                        "/v1/rebar/connections/save",
                        "/v1/rebar/connections/save/",
                        "/v1/rebar/connections/delete",
                        "/v1/rebar/connections/delete/",
                        "/v1/rebar/mcp/profile",
                        "/v1/rebar/mcp/profile/",
                        "/v1/rebar/settings/autoweb",
                        "/v1/rebar/settings/autoweb/",
                        "/v1/rebar/harness/caps",
                        "/v1/rebar/harness/caps/",
                        "/v1/rebar/harness/caps/reset",
                        "/v1/rebar/harness/caps/reset/",
                        "/v1/rebar/pipelines",
                        "/v1/rebar/pipelines/",
                        "/v1/rebar/pipelines/preview",
                        "/v1/rebar/pipelines/preview/",
                        "/v1/rebar/pipelines/update",
                        "/v1/rebar/pipelines/update/",
                        "/v1/rebar/pipelines/delete",
                        "/v1/rebar/pipelines/delete/",
                        "/v1/rebar/pipelines/duplicate",
                        "/v1/rebar/pipelines/duplicate/",
                        "/v1/rebar/pipelines/schedule",
                        "/v1/rebar/pipelines/schedule/",
                        "/v1/rebar/pipelines/run",
                        "/v1/rebar/pipelines/run/",
                        "/v1/rebar/proactive/settings",
                        "/v1/rebar/proactive/settings/",
                        "/v1/rebar/proactive/approve",
                        "/v1/rebar/proactive/approve/",
                        "/v1/rebar/proactive/schedule",
                        "/v1/rebar/proactive/schedule/",
                        "/v1/rebar/proactive/tick",
                        "/v1/rebar/proactive/tick/",
                        "/v1/rebar/proactive/tasks",
                        "/v1/rebar/proactive/tasks/",
                        "/v1/rebar/proactive/tasks/delete",
                        "/v1/rebar/proactive/tasks/delete/",
                        "/v1/rebar/proactive/tasks/approve",
                        "/v1/rebar/proactive/tasks/approve/",
                         "/v1/rebar/proactive/tasks/run",
                         "/v1/rebar/proactive/tasks/run/",
                         "/v1/rebar/proactive/tasks/cancel",
                         "/v1/rebar/proactive/tasks/cancel/",
                         "/v1/rebar/proactive/feedback",
                         "/v1/rebar/proactive/feedback/",
                         "/v1/rebar/proactive/notifications/read",
                         "/v1/rebar/proactive/notifications/read/",
                         "/v1/rebar/proactive/notifications/ack",
                         "/v1/rebar/proactive/notifications/ack/"):
            if not self._discard_body():
                self.close_connection = True
            return self._json(404, {"error": {"message": "not found"}})
        if not self._authorized():
            METRICS.inc("rebar_rejected_total", {"why": "auth"})
            return self._unauthorized()
        if self._rate_limited():
            return
        need = ADMIN_ROUTES.get(path.rstrip("/"))
        if need:
            refused = self._admin_refusal(*need)
            if refused is not None:
                if not self._discard_body():
                    self.close_connection = True
                return refused
        # Configuring MCP servers (and so choosing the commands this install
        # runs) is an operator action, not something every dashboard visitor
        # may do. The proxy's identity assertion decides who the visitor is.
        if (path.startswith("/v1/rebar/connections/")
                or path in ("/v1/rebar/mcp/profile",
                            "/v1/rebar/mcp/profile/")) \
                and not self._require_admin():
            METRICS.inc("rebar_rejected_total", {"why": "admin"})
            if not self._discard_body():
                self.close_connection = True
            return
        if org_route is not None:
            body = self._read_body()
            if body is None:
                return
            return self._org_post(org_route[0], org_route[1], body)
        if path in ("/v1/rebar/auth/sessions/revoke",
                    "/v1/rebar/auth/sessions/revoke/"):
            return self._auth_sessions_revoke()
        if path in ("/v1/rebar/service-keys/revoke",
                    "/v1/rebar/service-keys/revoke/"):
            return self._service_keys_revoke()
        if path in ("/v1/rebar/service-keys", "/v1/rebar/service-keys/"):
            return self._service_keys_post()
        if path in ("/v1/rebar/invites/accept",
                    "/v1/rebar/invites/accept/"):
            body = self._read_body()
            if body is None:
                return
            return self._org_reply(ctl(self._auth_user()).org_invite_accept(
                body.get("code")))
        if path in ("/v1/rebar/me/profile", "/v1/rebar/me/profile/"):
            body = self._read_body()
            if body is None:
                return
            fields = {k: body.get(k) for k in
                      ("display_name", "email", "locale", "timezone",
                       "onboarded") if k in body}
            return self._org_reply(
                ctl(self._auth_user()).profile_set(**fields))
        if path in ("/v1/rebar/me/onboarding", "/v1/rebar/me/onboarding/"):
            body = self._read_body()
            if body is None:
                return
            return self._org_reply(ctl(self._auth_user()).onboarding_step(
                body.get("step"), body.get("value")))
        if path in ("/v1/rebar/verify", "/v1/rebar/verify/"):
            return self._verify_route()
        if path in ("/v1/rebar/reconcile", "/v1/rebar/reconcile/"):
            body = self._read_body()
            if body is None:
                return
            if not isinstance(body, dict):
                return self._json(400, {"error": {"message":
                    "body must be an object"}})
            tool = body.get("tool")
            goal = body.get("goal")
            if not isinstance(tool, str) or not isinstance(goal, list):
                return self._json(400, {"error": {"message":
                    "tool and goal are required"}})
            try:
                result = ctl(self._auth_user()).reconcile_goal(
                    tool, goal, confirm=bool(body.get("confirm")))
            except Exception as exc:
                return self._json(400, {"error": {"message": str(exc)}})
            return self._json(200, result)
        if path in ("/v1/rebar/canvas/connect",
                    "/v1/rebar/canvas/connect/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = canvas_integration.connect(
                    ctl(self._auth_user()).data, body.get("baseUrl"), body.get("token"))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/canvas/disconnect",
                    "/v1/rebar/canvas/disconnect/"):
            return self._json(200, canvas_integration.disconnect(ctl(self._auth_user()).data))
        if path in ("/v1/rebar/connections/discover",
                    "/v1/rebar/connections/discover/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = dashboard_connections.discover(
                    ctl(self._auth_user()).data, body.get("serverConfig") or body.get("server"))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/connections/test",
                    "/v1/rebar/connections/test/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = dashboard_connections.test(ctl(self._auth_user()).data, body)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/connections/save",
                    "/v1/rebar/connections/save/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = dashboard_connections.save(ctl(self._auth_user()).data, body)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/connections/delete",
                    "/v1/rebar/connections/delete/"):
            body = self._read_body()
            if body is None:
                return
            return self._json(200, dashboard_connections.delete(
                ctl(self._auth_user()).data, str(body.get("id") or "")))
        if path in ("/v1/rebar/mcp/profile", "/v1/rebar/mcp/profile/"):
            body = self._read_body()
            if body is None:
                return
            try:
                result = mcp_client.set_profile(
                    ctl(self._auth_user()), str(body.get("profile") or ""))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, result)
        if path in ("/v1/rebar/pipelines", "/v1/rebar/pipelines/",
                    "/v1/rebar/pipelines/preview",
                    "/v1/rebar/pipelines/preview/"):
            body = self._read_body()
            if body is None:
                return
            preview = path.rstrip("/").endswith("preview")
            schedule = body.get("schedule")
            if isinstance(schedule, str):
                schedule = proactive_pipeline.parse_schedule(schedule)
                if schedule is None:
                    return self._json(400, {
                        "error": "cannot read schedule %r"
                                 % body.get("schedule")})
            try:
                out = proactive_pipeline.create_pipeline(
                    ctl(self._auth_user()),
                    request=body.get("request"),
                    steps=body.get("steps"),
                    template=body.get("template"),
                    params=body.get("params"),
                    name=body.get("name"),
                    schedule=schedule,
                    save=not preview and body.get("save", True) is not False,
                    dry_run=preview or bool(body.get("dry_run")))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200 if out.get("ok") else 400, out)
        if path in ("/v1/rebar/pipelines/update",
                    "/v1/rebar/pipelines/update/"):
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            changes = body.get("changes") or body.get("pipeline")
            if not name or not isinstance(changes, dict):
                return self._json(400, {
                    "error": "name and changes (or pipeline) are required"})
            try:
                out = proactive_pipeline.update_pipeline(
                    ctl(self._auth_user()), name, changes,
                    bump=body.get("bump", True) is not False)
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, out)
        if path in ("/v1/rebar/pipelines/delete",
                    "/v1/rebar/pipelines/delete/"):
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            if not name:
                return self._json(400, {"error": "name is required"})
            try:
                gone = proactive_pipeline.delete_pipeline(
                    ctl(self._auth_user()), name,
                    hard=bool(body.get("hard")))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            if not gone:
                return self._json(404, {"error": "pipeline not found"})
            return self._json(200, {"deleted": name})
        if path in ("/v1/rebar/pipelines/duplicate",
                    "/v1/rebar/pipelines/duplicate/"):
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            if not name:
                return self._json(400, {"error": "name is required"})
            try:
                out = proactive_pipeline.duplicate_pipeline(
                    ctl(self._auth_user()), name, body.get("new_name"))
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, out)
        if path in ("/v1/rebar/pipelines/schedule",
                    "/v1/rebar/pipelines/schedule/"):
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            schedule = body.get("schedule")
            if isinstance(schedule, str):
                schedule = proactive_pipeline.parse_schedule(schedule)
            if not name:
                return self._json(400, {"error": "name is required"})
            try:
                out = proactive_pipeline.set_pipeline_schedule(
                    ctl(self._auth_user()), name, schedule)
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            return self._json(200, out)
        if path in ("/v1/rebar/pipelines/run",
                    "/v1/rebar/pipelines/run/"):
            body = self._read_body()
            if body is None:
                return
            name = str(body.get("name") or "").strip()
            if not name:
                return self._json(400, {"error": "name is required"})
            c = ctl(self._auth_user())
            try:
                pipe = proactive_pipeline.load_pipeline(c, name)
            except FileNotFoundError:
                return self._json(404, {"error": "pipeline not found"})
            out = proactive_pipeline.run_pipeline(
                c, pipe, results=body.get("results"),
                approved=body.get("approved"))
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/settings",
                    "/v1/rebar/proactive/settings/"):
            body = self._read_body()
            if body is None:
                return
            c = ctl(self._auth_user())
            settings = c._settings_load() or {}
            if "mode" in body:
                mode = str(body.get("mode") or "").strip().lower()
                if mode not in ("observe", "prepare", "act"):
                    return self._json(400, {"error": "mode must be observe, prepare or act"})
                settings["rebar_proactive_mode"] = mode
            if "record" in body:
                settings["rebar_record"] = bool(body.get("record"))
                if settings["rebar_record"]:
                    c.ensure_record_hook()
            if "quiet_hours" in body:
                try:
                    settings[proactive_mod.QUIET_HOURS_KEY] = \
                        proactive_mod.validate_quiet_hours(body.get("quiet_hours"))
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
            if "daily_budget" in body:
                try:
                    budget = proactive_mod.validate_daily_budget(
                        body.get("daily_budget"))
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                settings["rebar_proactive_daily_budget"] = budget
            c._settings_save(settings)
            return self._json(200, _proactive_payload(self._auth_user()))
        if path in ("/v1/rebar/settings/autoweb",
                    "/v1/rebar/settings/autoweb/"):
            body = self._read_body()
            if body is None:
                return
            if "on" in body:
                on = bool(body.get("on"))
            elif "auto_web" in body:
                on = bool(body.get("auto_web"))
            else:
                value = str(body.get("value") or "").strip().lower()
                if value in ("on", "true", "1", "yes"):
                    on = True
                elif value in ("off", "false", "0", "no"):
                    on = False
                else:
                    return self._json(400, {"error": "on must be true or false"})
            c = ctl(self._auth_user())
            c._auto_web = on
            settings = c._settings_load() or {}
            settings["auto_web"] = on
            c._settings_save(settings)
            return self._json(200, {"auto_web": on})
        if path in ("/v1/rebar/harness/caps", "/v1/rebar/harness/caps/"):
            body = self._read_body()
            if body is None:
                return
            values = body.get("caps") if isinstance(body.get("caps"), dict) else body
            ok, out = harness_status.apply(values, ctl(self._auth_user()).data)
            return self._json(200 if ok else 400, out)
        if path in ("/v1/rebar/harness/caps/reset",
                    "/v1/rebar/harness/caps/reset/"):
            body = self._read_body()
            if body is None:
                return
            names = body.get("names")
            if names is not None and not isinstance(names, list):
                return self._json(400, {"error": "names must be a list"})
            ok, out = harness_status.reset(names, ctl(self._auth_user()).data)
            return self._json(200 if ok else 400, out)
        if path in ("/v1/rebar/proactive/approve",
                    "/v1/rebar/proactive/approve/"):
            body = self._read_body()
            if body is None:
                return
            pattern_id = str(body.get("id") or "").strip()
            if not pattern_id:
                return self._json(400, {"error": "id is required"})
            card = proactive_mod.approve(ctl(self._auth_user()), pattern_id)
            out = _proactive_payload(self._auth_user())
            out["card"] = card
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/schedule",
                    "/v1/rebar/proactive/schedule/"):
            body = self._read_body()
            if body is None:
                return
            pattern_id = str(body.get("id") or "").strip()
            schedule = body.get("schedule")
            if not pattern_id or not isinstance(schedule, dict):
                return self._json(400, {"error": "id and schedule object are required"})
            pipe = proactive_mod.schedule_pipeline(ctl(self._auth_user()), pattern_id, schedule)
            if pipe is None:
                return self._json(400, {"error": "unknown pattern or invalid schedule"})
            out = _proactive_payload(self._auth_user())
            out["pipeline"] = pipe
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tick",
                    "/v1/rebar/proactive/tick/"):
            api_errors.take_ledger_failure()   # drop a stale mark
            result = proactive_mod.tick(ctl(self._auth_user()))
            ledger_exc = api_errors.take_ledger_failure()
            if ledger_exc is not None:
                status, payload = api_errors.http_error(ledger_exc, self._rid)
                payload["tick"] = result
                return self._json(status, payload)
            out = _proactive_payload(self._auth_user())
            out["tick"] = result
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tasks",
                    "/v1/rebar/proactive/tasks/"):
            body = self._read_body()
            if body is None:
                return
            try:
                task = proactive_mod.save_task(ctl(self._auth_user()), body)
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out = _proactive_payload(self._auth_user())
            out["task"] = proactive_mod.task_view(
                ctl(self._auth_user()), task)
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tasks/delete",
                    "/v1/rebar/proactive/tasks/delete/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            proactive_mod.delete_task(ctl(self._auth_user()), task_id)
            return self._json(200, _proactive_payload(self._auth_user()))
        if path in ("/v1/rebar/proactive/tasks/approve",
                    "/v1/rebar/proactive/tasks/approve/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            task = proactive_mod.approve_task(
                ctl(self._auth_user()), task_id, bool(body.get("approved", True)))
            if task is None:
                return self._json(404, {"error": "task not found"})
            out = _proactive_payload(self._auth_user())
            out["task"] = proactive_mod.task_view(
                ctl(self._auth_user()), task)
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tasks/run",
                    "/v1/rebar/proactive/tasks/run/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            result = proactive_mod.run_task_now(ctl(self._auth_user()), task_id)
            if result is None:
                return self._json(404, {"error": "task not found"})
            out = _proactive_payload(self._auth_user())
            out["run"] = result
            out["task"] = next(
                (t for t in out.get("tasks") or []
                 if t.get("id") == task_id), None)
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/tasks/cancel",
                    "/v1/rebar/proactive/tasks/cancel/"):
            body = self._read_body()
            if body is None:
                return
            task_id = str(body.get("id") or "").strip()
            if not task_id:
                return self._json(400, {"error": "id is required"})
            if body.get("enabled") is not None:
                task = proactive_mod.set_task_enabled(
                    ctl(self._auth_user()), task_id,
                    bool(body.get("enabled")))
            else:
                task = proactive_mod.cancel_task(
                    ctl(self._auth_user()), task_id)
            if task is None:
                return self._json(404, {"error": "task not found"})
            out = _proactive_payload(self._auth_user())
            out["task"] = task
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/feedback",
                    "/v1/rebar/proactive/feedback/"):
            body = self._read_body()
            if body is None:
                return
            try:
                entry = proactive_mod.record_feedback(
                    ctl(self._auth_user()), body.get("item_id"), body.get("signal"),
                    category=body.get("category"), until=body.get("until"))
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            out = _proactive_payload(self._auth_user())
            out["feedbackEntry"] = entry
            return self._json(200, out)
        if path in ("/v1/rebar/proactive/notifications/read",
                    "/v1/rebar/proactive/notifications/read/"):
            body = self._read_body()
            if body is None:
                return
            ids = body.get("ids") if isinstance(body.get("ids"), list) else None
            proactive_mod.mark_notifications_read(ctl(self._auth_user()), ids)
            return self._json(200, _proactive_payload(self._auth_user()))
        if path in ("/v1/rebar/proactive/notifications/ack",
                    "/v1/rebar/proactive/notifications/ack/"):
            body = self._read_body()
            if body is None:
                return
            ids = body.get("ids") if isinstance(body.get("ids"), list) else None
            if body.get("id"):
                ids = [str(body.get("id"))]
            proactive_mod.acknowledge_notifications(
                ctl(self._auth_user()), ids,
                dismiss=bool(body.get("dismiss")))
            return self._json(200, _proactive_payload(self._auth_user()))
        if path in ("/v1/rebar/memory/import", "/v1/rebar/memory/import/"):
            return self._import_route()
        if path in ("/v1/rebar/learning/forget",
                    "/v1/rebar/learning/forget/"):
            return self._forget_learning_route()
        if path in ("/v1/rebar/aliases", "/v1/rebar/aliases/"):
            return self._aliases_route(create=True)
        if path in ("/v1/rebar/aliases/delete",
                    "/v1/rebar/aliases/delete/"):
            return self._aliases_route(create=False)
        req = self._read_body()
        if req is None:
            return
        if path in ("/v1/chat/completions", "/chat/completions"):
            # The organisation scope of this turn is explicit (body `org` or
            # X-Rebar-Org) and is a request, not a grant. It is remembered
            # here and checked after the idempotency replay below, so a
            # retried turn is neither charged twice nor able to replay
            # another organisation's answer.
            body_org = str(req.pop("org", "") or "").strip()
            header_org = str(self.headers.get("X-Rebar-Org") or "").strip()
            if body_org and header_org and body_org != header_org:
                # Two scopes in one request: choosing one silently would run
                # the turn somewhere the caller did not mean.
                return self._json(400, {"error": {"message":
                    "org in the body and X-Rebar-Org name different "
                    "organisations"}})
            org = body_org or header_org
            if org:
                self._requested_org = org
            body_space = str(req.pop("space", "") or "").strip()
            header_space = str(self.headers.get("X-Rebar-Space") or "").strip()
            if body_space and header_space and body_space != header_space:
                return self._json(400, {"error": {"message":
                    "space in the body and X-Rebar-Space name different "
                    "spaces"}})
            self._requested_space = body_space or header_space or None
            shape = _chat_shape_error(req)
            if shape:
                return self._json(400, {"error": {"message": shape}})
        # A JSON string "false" is not false: stream is a boolean field, and
        # treating any truthy value as a stream answered SSE to a client that
        # asked for one JSON body.
        stream = req.get("stream") is True
        # A retried mutating call must not write twice: with a key the caller
        # gets the first answer back verbatim, and no second turn runs.
        self._idem = (self.headers.get("Idempotency-Key") or "").strip()[:120]
        if self._idem:
            # the key names one client's retry, so it is scoped to who sent
            # it: two users reusing "retry-1" must not replay each other
            self._idem = "%s\x00%s\x00%s" % (
                self._auth_user(), self._requested_org or "", self._idem)
        if self._idem and not stream:
            hit = IDEM.get(self._idem)
            if hit is not None:
                status, ctype, body = hit
                METRICS.inc("rebar_idempotent_total")
                return self._raw(status, body, ctype)
        # shape check above guarantees None or a string; a null means the
        # client did not choose, so the served model is named, not echoed null
        model = req.get("model") or MODEL_ID
        if self._requested_org:
            refused = self._org_turn_begin(self._requested_org)
            if refused is not None:
                return refused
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

        def emit_token(part):
            # The Rust loop's draft, as it is produced. It is a separate
            # delta field on purpose: the canonical answer is still the
            # rendered result, and a client that only reads `content`
            # sees exactly what it saw before.
            if sse is not None and part:
                sse({"id": cid_holder[0], "object": "chat.completion.chunk",
                     "created": created_holder[0], "model": model,
                     "choices": [{"index": 0,
                                  "delta": {"rebar_decoder": part},
                                  "finish_reason": None}]})

        # Millisecond time alone collides when two turns start together, and
        # a client that keys its state by id would then merge two answers.
        cid_holder = ["chatcmpl-rebar-%d-%04x" % (
            int(time.time() * 1000), random.getrandbits(16))]
        created_holder = [int(time.time())]
        if stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("X-Request-Id", getattr(self, "_rid", ""))
            for name, value in self._cors_headers().items():
                self.send_header(name, value)
            self.end_headers()
            self._sse = True

            def _chunk(obj):
                # `[DONE]` is the one frame that is not JSON: it is the
                # sentinel, written literally as OpenAI clients expect.
                if obj == "[DONE]":
                    data = b"data: [DONE]\n\n"
                else:
                    data = b"data: " + json.dumps(obj).encode() + b"\n\n"
                self.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
                self.wfile.flush()

            sse = _chunk
            sse({"id": cid_holder[0], "object": "chat.completion.chunk",
                 "created": created_holder[0], "model": model,
                 "choices": [{"index": 0,
                              "delta": {"role": "assistant"},
                              "finish_reason": None}]})
        # the served class handle has no `files` or `hooks` keyword, so a turn
        # that needs the repo pipeline (file intake, MCP shortlist, compaction
        # checkpoints, respawns) keeps the repo path; everything else takes the
        # class path, which is the only one that carries `session_id`.
        _repo_path = bool(req.get("tools")) or bool(FILE_HANDLE_RE.search(
            extract_user_text(req.get("messages")) or "")) or bool(
            COMPACTION_MARK in (extract_user_text(req.get("messages")) or ""))
        if not _repo_path:
            # A configured MCP host is server-side state: the harness may send
            # no tools at all and the shortlist still has work to do, so the
            # dispatch cannot decide from the request alone.
            try:
                _repo_path = mcp_can_own_turn(self._turn_ctl())
            except Exception:
                _repo_path = False
        if _repo_path:
            res = self._run_turn(req, stream, model, sse, emit_reasoning,
                                 emit_event, cid_holder, created_holder,
                                 on_token=emit_token if stream else None)
            if res["early"] is not None:
                return res["early"]
            return self._finish_turn(req, stream, model, sse, live_parts,
                                     emit_reasoning, cid_holder[0],
                                     created_holder[0], res["out"],
                                     res["r"], res["text"], res["ptok"],
                                     res["t0"], events=res.get("events"))
        return self._web_run_turn(req, stream, model, sse, emit_reasoning,
                                  emit_event, cid_holder, created_holder,
                                  self._finish_turn, live_parts,
                                  on_token=emit_token if stream else None)
        return res










if __name__ == "__main__":
    from api_runtime import main
    main()
