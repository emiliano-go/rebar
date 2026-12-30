# ruff: noqa: F401  # legacy re-exports used by tests
"""REBAR Tool Model as an OpenAI-compatible chat model.

Serves /v1/models and /v1/chat/completions (stream and non-stream) on a
localhost port, backed by tool_ctl.ToolCtl.turn(). This is the surface the
DeepSeek Harness model selector talks to: register a provider with
api: openai-completions and baseURL http://127.0.0.1:8791/v1, and the model
appears as a selectable model.

Each chat turn maps to one handle() call: the last user message is the
request, the response is rendered to readable text. Pending confirms flow
naturally ("confirm" / "decline" as the next message). Multi-turn context is
not replayed - the model's state is its records, pendings and Totem memory,
not a chat transcript (facts live in retrieval, not in weights).

Env:
  REBAR_TOTEM=1            mirror facts into dsh-totem (set by the profile)
  REBAR_TOTEM_PROJECT      Totem project root for mirrors
  REBAR_CHAT_USER          workspace user for chat turns (default "default")
  REBAR_DATA_ROOT          ToolCtl data root override (tests only)
"""
from core_py.loud import fell_back as _fell_back

import datetime
from core_py.voice_lines import compose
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
import server_mode  # noqa: E402  (deployment profile, discovery, quotas)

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
IDEM = rebar_ops.Idempotency()
STARTED = time.time()

# One stable timestamp for every /v1/models answer: a model's `created` is
# when it appeared, not when it was listed.
MODEL_CREATED = int(STARTED)
# Browser origins are resolved by server_mode: loopback in local mode, plus
# the operator's exact list in server mode. Nothing here ever widens to `*`.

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
    "/v1/rebar/pipelines/pause": ("admin", "pipeline_update"),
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


def _pipeline_payload(user=None, name=None, controller=None, scope=None):
    """Pipelines for the dashboard: summaries, or one with its preview."""
    c = controller or ctl(user)
    scope = scope or {"kind": "personal", "user": user or ""}
    if name:
        pipe = proactive_pipeline.load_pipeline(c, name)
        return {"pipeline": pipe,
                "preview": proactive_pipeline.preview_pipeline(pipe, ctl=c),
                "history": proactive_pipeline.pipeline_history(c, name),
                "state": {"paused": bool(pipe.get("paused"))},
                "timezone": proactive_pipeline.local_zone_name(),
                "proactiveMode": proactive_mod._mode(c),
                "scope": scope}
    items = []
    for pipe_name in proactive_pipeline.list_pipelines(c):
        try:
            pipe = proactive_pipeline.load_pipeline(c, pipe_name)
            nxt = None
            if (isinstance(pipe.get("schedule"), dict) and pipe["schedule"]
                    and not pipe.get("paused")):
                try:
                    got = proactive_pipeline.next_run(
                        proactive_pipeline.normalize_schedule(pipe["schedule"]),
                        datetime.datetime.now(datetime.timezone.utc))
                    nxt = got.isoformat(timespec="seconds") if got else None
                except Exception:
                    _fell_back()
                    nxt = None
            items.append({
                "name": pipe_name, "version": pipe.get("version"),
                "steps": len(pipe.get("steps") or []),
                "schedule": pipe.get("schedule"),
                "next_run": nxt,
                "paused": bool(pipe.get("paused"))})
        except Exception as exc:
            _fell_back()
            items.append({"name": pipe_name, "error": str(exc)})
    return {"pipelines": items,
            "templates": proactive_pipeline.templates(),
            "timezone": proactive_pipeline.local_zone_name(),
            "proactiveMode": proactive_mod._mode(c),
            "scope": scope}


def _sync_pipeline_schedule(controller, pipeline, paused=None):
    """Register a saved pipeline's schedule with the proactive tick.

    The pipeline file owns the schedule; the tick owns the state that decides
    whether it fires. Saving one without the other left a schedule that looked
    set and never ran, so every write that carries a schedule goes through
    here. A state failure is reported beside the saved pipeline rather than
    losing the save that already happened.
    """
    if not isinstance(pipeline, dict) or not pipeline.get("name"):
        return {"registered": False, "error": "no pipeline to register"}
    name = str(pipeline["name"])
    schedule = pipeline.get("schedule")
    if paused is None:
        paused = bool(pipeline.get("paused"))
    try:
        with proactive_mod._store_lock(controller):
            state = proactive_mod._load_state(controller)
            key = next((k for k, entry in state.items()
                        if isinstance(entry, dict)
                        and entry.get("pipeline") == name),
                       "pipeline:" + name)
            if not schedule:
                state.pop(key, None)
                entry = None
            else:
                entry = dict(state.get(key) or {})
                entry.update({"state": "paused" if paused else "scheduled",
                              "pipeline": name, "schedule": schedule})
                entry.setdefault("last_run", None)
                state[key] = entry
            proactive_mod._save_state(controller, state)
    except Exception as exc:  # noqa: BLE001 - the save is already durable
        _fell_back()
        return {"registered": False, "error": str(exc)}
    return {"registered": entry is not None,
            "state": (entry or {}).get("state")}


# ---------------------------------------------------------------------------
# Decision trace: the model's "thinking" is a fixed pipeline (route, abstain,
# repair, gates), and every step of it is recorded per turn. The last
# decision's events ride on each response as message.trace (structured, for
# programmatic analysis) and the user can type "why" to see the path of the
# previous decision rendered in chat - inspectable, not hidden.
# ---------------------------------------------------------------------------

# What a turn costs, measured where the answer is made.
#
# The wire counts bytes, so the usage block is already a byte count. What it
# does not say is whether a model was involved, and there are two different
# questions there:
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
        _fell_back()
        return out


#: The lead over a value another organ already wrote, per tool. The clock's
#: value is a full sentence of its own, so it gets none.
_VALUE_LEADS = {"summarize": "summary.lead", "explain": "explain.lead",
                "cq_semantic": "answer.lead", "research": "research.lead",
                "claim_verify": "answer.lead"}


def _render_core(r):
    """handle() dict -> chat text, natively markdown: subjects bold, values
    and code-ish tokens in backticks, record sets as bullet lists. The GUI
    renders markdown; a raw curl consumer sees standard md source, which is
    the terminal lingua franca anyway."""
    st = r.get("status")
    if r.get("text") and not r.get("tool"):     # a nested turn's reply: worded by the turn that made it
        return str(r["text"])
    # A compound turn is answered by all of its parts: the aggregate status can be
    # partial or pending, and rendering only the lead record hid the rest.
    _parts_out = _render_parts(r)
    if _parts_out:
        return _parts_out
    if r.get("tool") == "vision" and r.get("markdown"):
        return compose(r, "vision.lead", r["markdown"]) if st == "done" \
            else r["markdown"]
    if (st == "done" and r.get("markdown")
            and r.get("tool") not in ("outline", "review", "skeleton")):
        # an external rebar-code answer (explain, status, ...) is already
        # Markdown; the code-specific renderers below keep their own path
        return compose(r, "report.lead",
                       r["markdown"] + _code_source_note(r))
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
        return compose(r, "report.lead", _render_b11(r, st))
    if  st == "done" and r.get("tool") == "tests":
        return compose(r, "report.lead", _render_b12(r, st))
    if  st == "done" and r.get("tool") == "assemble":
        return compose(r, "report.lead", _render_b13(r, st))
    if  st == "done" and r.get("tool") == "plan":
        return compose(r, "report.lead", _render_b14(r, st))
    if  st == "done" and r.get("tool") == "hunt":
        return compose(r, "report.lead", _render_b15(r, st))
    if  st == "done" and r.get("tool") == "debug":
        return compose(r, "report.lead", _render_b16(r, st))
    if  st == "done" and r.get("tool") == "docstrings":
        return compose(r, "report.lead", _render_b17(r, st))
    if  st == "done" and r.get("tool") == "review":
        return compose(r, "report.lead", _render_b18(r, st))
    if  (st == "done" and r.get("tool") == "skeleton"
            and r.get("action") != "scaffold"):
        return compose(r, "report.lead", _render_b19(r, st))
    if  (st == "done" and r.get("tool") == "skeleton"
            and r.get("action") == "scaffold"):
        return compose(r, "report.lead", _render_b20(r, st))
    if  st == "done" and r.get("tool") == "docs":
        _out = _render_docs(r, st)
        if _out is not None:
            return _out
    if  st == "ask":
        return _render_b21(r, st)
    if  st == "pending_confirm":
        return _render_b22(r, st)
    if  st == "abstain" and r.get("tool") == "currency":
        return compose(r, "currency.failed",
                       r.get("detail") or r.get("note") or "")
    if  st == "abstain" and r.get("tool") == "calculator":
        return compose(r, "calc.failed",
                       r.get("detail") or r.get("note") or "")
    if  st == "abstain":
        return _render_b23(r, st)
    if  st == "done" and r.get("tool") == "web":
        return _render_b24(r, st)
    if  st == "done" and r.get("tool") in ("summarize", "clock", "explain", "cq_semantic", "research", "claim_verify") and isinstance(r.get("value"), str) and r["value"].strip():
        # a citation of the last answer already carries its own lead
        lead = None if isinstance(r.get("provenance"), str) \
            else _VALUE_LEADS.get(r["tool"])
        return compose(r, lead, r["value"])
    if  st == "done":
        _out = _render_done(r, st)
        if _out is not None:
            return _out
    raise ValueError("no wording for a %r result of %r with %s" % (st, r.get("tool"), ", ".join(sorted(r))))








# the harness can wrap that same per-turn notice (and other turn-local
# metadata) in <system-reminder> tags - a wrapped user-role message is
# never the human's command








# The four memory systems the model keeps, in the order a person would look for
# them. A record is not memory: records are the deterministic store and are read
# straight from their archives, while these are the things the model was told or
# learned, which is why they are reported separately and with their evidence.

_LOGIN_RATE = rebar_ops.RateLimiter(60, 10)
# Discovery is unauthenticated by design and cheap, but it is still a surface:
# an address-keyed bucket keeps one client from using it as an amplifier.
_DISCOVERY_RATE = rebar_ops.RateLimiter(
    server_mode.limits()["discovery_rate_per_min"],
    max(10, server_mode.limits()["discovery_rate_per_min"] // 4))
# Redeeming an invite code is a guessable-capability check even though the
# codes are long: one address gets a small bucket, separate from turns.
_ENROLL_RATE = rebar_ops.RateLimiter(
    server_mode.limits()["join_rate_per_min"],
    max(5, server_mode.limits()["join_rate_per_min"] // 4))


class _BodyTooLarge(Exception):
    """A chunked body passed MAX_BODY while it was being read."""

# everything here is re-exported: the mixins star-import this module
__all__ = [n for n in globals() if not n.startswith("__")]
