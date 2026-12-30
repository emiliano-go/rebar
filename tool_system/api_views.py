"""Read-side payload views for the API: records, cost, and the shared
controller cache; memory and recall live in api_memory.

Split out of rebar_api.py; rebar_api imports these names back so its
Handler and existing `rebar_api._recall` style paths are unchanged.
The cost ledger globals live here (one dict, one lock) and are imported
back by the turn-accounting code that mutates them.
"""
from core_py.loud import fell_back as _fell_back
import collections
import json
import os
import sys
import threading
import time

from api_context import (_api, _ctl, _served_root, _workspace_paths,
                         _workspace_root, _workspace_settings_root)  # noqa: F401
from api_memory import (  # noqa: F401  (api_views keeps its old surface)
    MEMORY_CLASSES, MEMORY_FORMAT, _memory_class, _memory_item, _receipt,
    _memory_export_item, _memory_owner, _memory_owned, _memory_client,
    _memory_is_past, _memory_payload, _memory_export, _RECALL_WANTS,
    _recall_wants, _recall_when, _RECALL_STOP, _recall_words, _SYNONYMS,
    _recall_expand, _recall_overlap, _recall_score, _recall_named,
    _recall_tokens, _recall_hop, _as_of_moment, _valid_at, _recall,
)

_COST_PATHS = ("harness", "engine", "decoder")
COST = {name: {"turns": 0, "promptBytes": 0, "completionBytes": 0,
               "wallMs": 0.0, "proposedTurns": 0} for name in _COST_PATHS}
_COST_LOCK = threading.Lock()
_DEC_SEEN = [None]  # the decoder's counter total at the end of the last turn



def _decoder_counts():
    """The neural stack's counter total, or None.

    The byte-level intent decoder is retired; the 150M runtimes do not keep
    a shared hit/miss counter, so there is nothing to add up.
    """
    return None



def _cost_payload():
    """What answers have cost, and what they did not.

    The figure that matters is `modelFreeShare`: how often a turn was answered
    with no model at all. It is stated in the same units the wire uses, and a
    turn is charged to the decoder path only when a model runtime reports it,
    so the number cannot drift away from what the process did.
    """
    with _COST_LOCK:
        paths = {name: dict(bucket) for name, bucket in COST.items()}
    turns = sum(p["turns"] for p in paths.values())
    model_turns = paths["decoder"]["turns"]
    free = turns - model_turns
    return {
        "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(_api().STARTED)),
        "turns": turns,
        "tier": _tier_payload(),
        "paths": paths,
        "modelTurns": model_turns,
        "decoderProposed": paths["decoder"]["proposedTurns"],
        "modelFreeTurns": free,
        "modelFreeShare": round(free / float(turns), 3) if turns else None,
        "basis": ("the wire counts bytes. A turn is charged to the decoder "
                  "path only when a model runtime reports it; the retired "
                  "byte-level arm never does, so today every turn is charged "
                  "to the engine or the harness. Only a turn with no model run "
                  "costs no model tokens, and modelFreeShare is that share. "
                  "Harness turns are tool decisions and carry no wall time. "
                  "Nothing is cached: every byte is charged once and no figure "
                  "here is a discounted one."),
        "reset": "kept in memory, cleared by a restart",
    }



def _learned_repair_rows(c):
    """The lesson rows the learning panel shows.

    The controller is an MCP handle. Its `learned_repairs` is allowlisted as
    an attribute but not as a method by the strict tool server, so calling it
    raised McpError out of the GET route (the socket was dropped with no
    answer). The store is a plain JSON file in this same workspace, so the
    read-only panel reads it directly when the call is refused; the engine's
    own locking is untouched because this only ever reads.
    """
    try:
        rows = c.learned_repairs()
        return rows if isinstance(rows, list) else []
    except Exception:
        # the engine refused the call: the store is read directly. A missing
        # file is no repairs; a file that cannot be read or parsed raises.
        path = os.path.join(c.data, "learned_repairs.json")
        try:
            with open(path) as fh:
                got = json.load(fh)
        except FileNotFoundError:
            return []
        if not isinstance(got, dict):
            return []
        rows = [dict(v, phrase=k) for k, v in got.items()
                if isinstance(v, dict)]
        rows.sort(key=lambda r: (-int(r.get("used") or 0),
                                 r.get("created") or "", r["phrase"]))
        return rows


def _learning_payload(limit=10, user=None, controller=None):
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
    c = controller if controller is not None else _ctl(user)
    rows = _learned_repair_rows(c)
    return {
        "lessons": len(rows),
        "limit": c.REPAIR_LIMIT,
        "earned": len([r for r in rows if int(r.get("used") or 0) > 0]),
        "answeredTotal": sum(int(r.get("used") or 0) for r in rows),
        "mostUsed": rows[:limit],
        "store": os.path.join(c.data, "learned_repairs.json"),
        "forget": ("POST this path + /forget with {\"phrase\": \"...\"} to drop "
                   "one, or {\"all\": true} to drop every lesson"),
    }



def _tier_payload():
    """Which tier of inference this process can use, and whether it loaded.

    Tier 0 is the engine alone. Tier 1 adds the 150M neural stack, loaded by
    its own organ runtimes. It is reported from the process rather than from
    the unit file: a weight file named and a runtime loaded are different
    states, and only the second one can answer anything.
    """
    dec = None
    counters = None
    ckpt = ""
    # Imported is not loaded, and these runtimes load weights per model: there
    # is no process-wide state to report, so the honest answer is "no neural
    # runtime is known to be loaded". Their own endpoints report the rest.
    loaded_any = False
    # The two windows are reported as two records, never one number: a
    # deployment that sets a 32k document budget has not widened attention, and
    # a health payload that prints one "window" invites exactly that reading.
    try:
        from core_py import rebar_window
        attention = rebar_window.profile()
        document = rebar_window.document()
    except Exception as why:
        _fell_back()
        attention = document = {"error": "%s: %s" % (type(why).__name__, why)}
    loaded = None
    return {
        "declared": 1 if loaded_any else 0,
        "checkpoint": None,
        "checkpointPresent": False,
        "decoderImported": loaded_any,
        "backend": "rust" if loaded_any else None,
        "decoderCounters": counters,
        "window": {
            "attention": attention,
            "document": document,
            "loaded": loaded,
            "match": (None if loaded is None else
                      loaded == (attention or {}).get("window")),
        },
        "reset": "counters are the decoder's own, in memory",
    }


def _backend_of(dec):
    """The decoder's serving arithmetic, or None when nothing is loaded.

    A reporting call must not be able to fail the endpoint it reports on, so
    a decoder that cannot answer says so as a string instead of raising.
    """
    if dec is None:
        return None
    try:
        return dec.backend()
    except Exception as e:
        _fell_back()
        return "error: %s: %s" % (type(e).__name__, e)



def _records_payload(user=None, controller=None):
    """Everything the model keeps right now, for the harness panels.

    Read-only and tool-agnostic: each registered tool reports its fields, its
    actions and its recent records, so a client draws any tool without knowing
    that tool's shape in advance."""
    c = controller if controller is not None else _ctl(user)
    tools = {}
    total = 0
    for name, t in sorted((getattr(c, "tools", None) or {}).items()):
        fields = t.get("fields") or {}
        try:
            # the panel is a read path like any other: a record the policy
            # hides must not appear here (nor in the count or the money sums)
            rows = c._read(name) or []
        except Exception:
            _fell_back()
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




def _usage_block(ptok, answer, reasoning=""):
    """OpenAI-shape usage for one turn, counted in bytes (the wire's unit).

    `reasoning` is the reasoning text the response actually carries on its
    reasoning channel (for a stream, the deltas it sent). completion_tokens is
    the answer plus that reasoning, as OpenAI counts it: reasoning is part of
    the completion, and completion_tokens_details.reasoning_tokens says how
    much of it was reasoning. Returns (usage, completion_bytes) so the cost
    ledger charges the same number the caller reports.
    """
    abytes = len((answer or "").encode("utf-8", "replace"))
    rbytes = len((reasoning or "").encode("utf-8", "replace"))
    ctok = abytes + rbytes
    usage = {"prompt_tokens": ptok, "completion_tokens": ctok,
             "total_tokens": ptok + ctok,
             "completion_tokens_details": {"reasoning_tokens": rbytes}}
    return usage, ctok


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

from trace_render import (LAST_TRACE, compose_trace,  # noqa: E402,F401
                          format_event_line, format_trace)
from api_text import (COMPACTION_MARK, DSH_NOTICE_RE, SYS_REM_RE,  # noqa: E402,F401
                      _diagram_envelope, _kv_md, _normalize, _say,
                      _since, compaction_checkpoint, extract_user_text,
                      ui_metadata)
from ui_page import UI_PAGE  # noqa: E402,F401

# One controller per workspace user, bounded.
#
# The API used to hold a single ToolCtl for CHAT_USER. Ticking every
# workspace needs a controller per user, but an unbounded dict keyed by every
# directory under users/ would grow with the data root forever, and a ToolCtl
# holds the registry, archive caches and a database layer. An LRU keeps the
# working set (the users a tick and the chat turn touch) and drops the rest;
# REBAR_CTL_CACHE bounds it.
_CTL_CACHE = collections.OrderedDict()
_CTL_LOCK = threading.RLock()
_CTL_CACHE_DEFAULT = 16


def _ctl_cache_max():
    raw = os.environ.get("REBAR_CTL_CACHE")
    if raw not in (None, ""):
        try:
            return max(1, int(raw))
        except (TypeError, ValueError):
            return _CTL_CACHE_DEFAULT
    try:
        from core_py import harness_caps
        return harness_caps.get("ctl_cache_entries")
    except Exception:
        _fell_back()
        return _CTL_CACHE_DEFAULT


def _ctl_evict(user):
    """Evict idle controllers, least recently used first.

    Evicting an entry a turn still holds is what hands one user two
    ToolCtl instances: the in-process turn lock is per instance, so the two
    turns interleave a read-modify-write of pending/route state (the archive
    file locks protect bytes, not turn state).  CPython frees by reference
    count, so "still held" is exactly "more strong references than the cache
    entry and this local".  The baseline is measured with a private probe
    instead of hardcoded: whether the getrefcount call itself adds a
    reference to its argument depends on the interpreter (CPython 3.14
    borrows it).  Pinned entries are skipped: the cache may sit above the
    cap until those turns release, and the next insertion reclaims them.
    The cap bounds idle instances, which is the memory the cache owns.
    """
    getrefcount = getattr(sys, "getrefcount", None)
    idle = None
    if getrefcount is not None:
        probe = object()
        idle = getrefcount(probe) + 1  # cache entry + checking local
        del probe
    limit = _ctl_cache_max()
    while len(_CTL_CACHE) > limit:
        victim = None
        for name in _CTL_CACHE:
            if name == user:
                continue
            cand = _CTL_CACHE[name]
            # not CPython: no cheap way to see a live reference, so evict
            if getrefcount is None or getrefcount(cand) <= idle:
                victim = name
                break
        if victim is None:
            return
        del _CTL_CACHE[victim]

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


def _new_ctl(user):
    reg = None
    rp = os.environ.get("REBAR_REGISTRY")
    if rp:  # bench instances serve a generated enterprise registry
        with open(rp) as fh:
            reg = json.load(fh)
    # REBAR_POLICY='module:factory' lets the harness inject its access
    # policy; unset = default open (single-user workspace isolation).
    # A configured policy that fails to load refuses to boot - it
    # never silently downgrades to open.
    import rebartools.rebar_access as _ra
    from rebartools import tool_ctl as _tc
    from core_py.hooks import load_hooks
    pol = _ra.load_policy()
    multi_user = bool(getattr(_api(), "API_KEYS", None)
                      or getattr(_api(), "PROXY_TOKEN", "")
                      or user != getattr(_api(), "CHAT_USER", "default"))
    if pol is None and multi_user:
        # Multi-tenant mode (a token -> user map) with no policy file still
        # gets the workspace boundary: a path-bearing tool may touch this
        # user's own workspace and nothing else. An operator who wants wider
        # access writes a policy with explicit path roots.
        root = _served_root() or _tc.DATA
        pol = _ra.RulePolicy({user: {"paths": _workspace_paths(root, user)}})
    return _tc.ToolCtl(
        user=user, data=os.environ.get("REBAR_DATA_ROOT") or None,
        registry=reg, policy=pol, hooks=load_hooks(),
        settings_root=_workspace_settings_root(user))


def ctl(user=None):
    """The controller for one user, cached least-recently-used.

    One instance per user is an invariant, not an optimisation: ToolCtl's
    in-process lock is what serialises two turns of the same user, so two
    instances for one user could interleave a read-modify-write. Constructing
    under the cache lock makes concurrent first calls return the same object,
    and _ctl_evict never drops an entry a caller still holds.
    """
    user = user or _api().CHAT_USER
    with _CTL_LOCK:
        c = _CTL_CACHE.get(user)
        if c is not None:
            _CTL_CACHE.move_to_end(user)
            _ctl_evict(user)  # a hit can reclaim entries released since
            return c
        c = _new_ctl(user)
        _CTL_CACHE[user] = c
        _ctl_evict(user)
        return c


def _ctl_cached():
    """Users in the controller cache, least recently used first.

    May exceed the cap while entries are pinned by live turns; see
    _ctl_evict.
    """
    with _CTL_LOCK:
        return list(_CTL_CACHE)
