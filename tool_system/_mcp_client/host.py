"""Host routing, call construction and result/entity repair."""
from core_py.loud import fell_back as _fell_back
import hashlib

import json

import os

import re

import sys
from .primitives import REPOISH, secret_call_gate
from .policy import READ_ONLY_WORDS, explicit_tool_context, tool_risk
from .binding import _approved_defaults, _extract_python, _previous_results, _repair_typed_spans, _result_text, bind_arguments

def _summarise(msg):
    return _result_text(msg)

def _make_call(f, args, text):
    digest = hashlib.sha1(("%s:%s" % (f["name"], text)).encode("utf-8")).hexdigest()
    return {"id": "call_rebar_%s" % digest[:12],
            "type": "function",
            "function": {"name": f["name"],
                         "arguments": json.dumps(args, ensure_ascii=False)}}

_ENTITY_PARAMS = {
    "owner", "org", "organization", "user", "username", "login", "account",
    "repo", "repository", "project", "namespace",
}

def _label_entity(text, labels):
    """Read `owner forgejo` / `repo: forgejo` as one short entity value.

    The generic phrase binder treats everything after a cue as the value, so
    "owner forgejo repo forgejo" became owner="forgejo repo forgejo". A named
    entity is one token, not the rest of the sentence.
    """
    for label in labels:
        m = re.search(
            r"\b%s\b\s*(?:(?:is|for|named|called|of)\b|[:=])?\s*[\"'`]?"
            r"([A-Za-z0-9_.@/-]+)" % re.escape(label), text, re.I)
        if m:
            value = m.group(1).strip(".,;:!?\"'`")
            if value and value.lower() not in _ENTITY_PARAMS:
                return value
    return None

def _repair_entities(text, f, args, missing, sources, messages):
    """Correct or fill structured entity arguments from the turn and context.

    This is deliberately a repair layer, not a generator: every value comes
    from the current user sentence or an earlier user message. It fixes the
    common owner/repo pair and prevents a labelled value from swallowing the
    following argument.
    """
    params = f.get("parameters") or {}
    props = params.get("properties") or {}
    if not isinstance(props, dict) or not props:
        return args, missing, sources
    args = dict(args or {})
    missing = list(missing or [])
    raw = text or ""

    def put(name, value, source="your words"):
        if name not in props or value in (None, ""):
            return
        args[name] = value
        sources[name] = source
        while name in missing:
            missing.remove(name)

    pair = None
    if "owner" in props and ("repo" in props or "repository" in props):
        pair = REPOISH.search(raw)
    if pair:
        put("owner", pair.group(1).split("/")[0])
        repo_name = pair.group(1).split("/", 1)[1]
        put("repo" if "repo" in props else "repository", repo_name)

    for name in list(props):
        if name.lower() not in _ENTITY_PARAMS:
            continue
        labels = ["repo", "repository"] if name.lower() in (
            "repo", "repository") else [name]
        value = _label_entity(raw, labels)
        if value is not None:
            put(name, value)

    # "state: open", "closed issues", "all issues"
    if "state" in props:
        low = raw.lower()
        for state in ("open", "closed", "all"):
            if re.search(r"\b%s\b" % state, low):
                put("state", state)
                break
        if args.get("state") not in ("open", "closed", "all"):
            args.pop("state", None)

    # Never leave an enum argument holding a sentence fragment.
    for name, ps in props.items():
        enum = ps.get("enum") if isinstance(ps, dict) else None
        if name in args and isinstance(enum, list) and enum and args[name] not in enum:
            args.pop(name, None)

    # A previous turn can supply a follow-up's entity ("same repo", "its
    # issues"). Only reuse values the user actually wrote earlier.
    still = [m for m in missing if m in _ENTITY_PARAMS]
    if still and messages:
        previous = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content != raw:
                previous.append(content)
        context = "\n".join(previous[-3:])
        old_pair = REPOISH.search(context) if context else None
        if old_pair:
            put("owner", old_pair.group(1).split("/")[0], "previous_result")
            put("repo" if "repo" in props else "repository",
                old_pair.group(1).split("/", 1)[1], "previous_result")
        for name in list(still):
            if name in ("owner", "repo", "repository"):
                continue
            value = _label_entity(context, [name])
            if value is not None:
                put(name, value, "previous_result")

    # Last-resort cleanup for a value that still spans a following label.
    for name in ("owner", "repo", "repository", "org", "organization",
                 "user", "login", "account", "project"):
        value = args.get(name)
        if isinstance(value, str) and re.search(
                r"\s+(owner|repo|repository|org|state)\b", value, re.I):
            args[name] = value.split()[0]
    return args, missing, sources

def _bind_call(ctl, text, f, messages):
    """Bind arguments for the chosen tool. Returns
    (args, missing, sources, refused); shared by turn() and the
    multi-step planner (mcp_plan)."""
    refused = []
    sources = {}
    ir = None
    if os.environ.get("REBAR_RUST_BIND", "1").strip() != "0":
        ir = bind_arguments(ctl, text, f,
                            previous_results=_previous_results(messages),
                            allow_defaults=_approved_defaults(ctl))
    if ir is not None:
        for d in ir.get("diagnostics", []):
            refused.append({"argument": d.get("property"), "value": None,
                            "why": d.get("reason")})
        _invalid = set(ir.get("invalid") or [])
        args = {k: v["value"] for k, v in ir["arguments"].items()
                if k not in _invalid}
        missing = list(ir["missing_required"]) + [
            p for p in ir.get("invalid", [])
            if p not in ir["missing_required"]]
        sources = {k: v.get("source") for k, v in ir["arguments"].items()}
        args, missing, _changed = _repair_typed_spans(
            text, f, args, missing)
        for _name in _changed:
            sources[_name] = "user_text"
        args, missing = _drop_optional_invalid(
            args, missing, f, _invalid, refused)
        args, missing = _drop_repeated_list(args, missing)
    else:
        args, missing = _extract_python(ctl, text, f, refused=refused)
    args, missing, sources = _repair_entities(
        text, f, args, missing, sources, messages)
    args, missing = _drop_duplicate_paths(args, missing, f)
    return args, missing, sources, refused

def _drop_optional_invalid(args, missing, f, invalid, refused):
    """An optional argument bound to an invalid value is not missing.

    The binder sometimes binds the tail of a sentence to an optional enum
    ("context protocol" into a snippet/full switch), marks it invalid, and
    the call is then refused although the person asked for none of it. The
    server's default is the honest choice; a required argument stays
    missing so the call still refuses rather than guesses.
    """
    required = set((f.get("parameters") or {}).get("required") or [])
    drop = {name for name in (invalid or []) if name not in required}
    for name in sorted(drop):
        refused.append({"argument": name, "value": None,
                        "why": "optional argument bound to an invalid value"})
    return args, [name for name in missing if name not in drop]

def _drop_repeated_list(args, missing):
    """One span, one argument: a one-element string list repeating another
    argument's exact value was bound from the same words (a paper query
    also landing in a category filter)."""
    scalars = {v for v in args.values() if isinstance(v, str) and v}
    for name, val in list(args.items()):
        if (isinstance(val, list) and len(val) == 1
                and isinstance(val[0], str) and val[0] in scalars):
            args.pop(name)
    return args, missing

def _drop_duplicate_paths(args, missing, f):
    """One path, one argument: keep the most explicit binding of it.

    A schema with `repo_path` and `object` used to bind both from a single
    ``/etc/hostname`` (one as the path, one as the repo pair), so the call
    looked complete though the person had named one thing. The value that
    starts with an explicit path marker wins; the other argument becomes
    missing, which is what lets the caller refuse or re-rank honestly.
    """
    params = f.get("parameters") or {}
    required = set(params.get("required") or [])
    best = {}
    for name, val in args.items():
        if not isinstance(val, str) or "/" not in val:
            continue
        key = val.strip().lower().lstrip("./")
        explicit = val.lstrip()[:1] in ("/", "~", ".")
        cur = best.get(key)
        if cur is None or (explicit and not cur[1]):
            best[key] = (name, explicit)
    drop = set()
    for key, (name, _explicit) in best.items():
        for other, val in args.items():
            if other == name or not isinstance(val, str) or "/" not in val:
                continue
            if val.strip().lower().lstrip("./") == key:
                drop.add(other)
    if not drop:
        return args, missing
    kept = {k: v for k, v in args.items() if k not in drop}
    gone = [k for k in drop if k in required]
    return kept, list(missing) + [k for k in gone if k not in missing]

def _host_for(ctl):
    """Configured MCP host for this controller, or None.

    Built once from settings (`mcp_servers`) and cached on the
    controller; connect failures are cached as a sentinel so a dead
    server is not respawned every turn. The pin delta from connect
    is stashed for the next turn trace to surface.
    """
    host = getattr(ctl, "_mcp_host", None)
    if host is False:
        return None
    if host is not None:
        return host
    try:
        settings = ctl._settings_load() or {}
    except Exception:
        _fell_back()
        return None
    servers = settings.get("mcp_servers") or []
    if not servers:
        return None
    try:
        import mcp_host
        data_root = getattr(ctl, "data", None) or "."
        host = mcp_host.Host(
            servers, pins_path=os.path.join(data_root, "mcp_pins.json"))
        host.connect_all()
    except Exception as e:
        ctl._mcp_host = False
        # The turn has no other way to say that configured servers are gone:
        # a refused pin change used to disable every host tool in silence.
        ctl._mcp_host_error = str(e)
        sys.stderr.write("mcp: host unavailable: %s\n" % e)
        return None
    ctl._mcp_host = host
    if any(host.last_delta.values()):
        ctl._mcp_host_delta = host.last_delta
    # The semantic auto-train hook is opt-in and lives in the organ layer;
    # a host catalogue that appeared after the last registry change is new
    # routing vocabulary, so hand it to that path when the flag is on. The
    # call is guarded and never changes the MCP turn's outcome.
    if os.environ.get("REBAR_SEMANTIC_AUTOROUTE") == "1":
        request_semantic_update(ctl)
    return host

def semantic_tools(ctl):
    """The host catalogue as plain specs, for the semantic auto-train."""
    try:
        host = _host_for(ctl)
    except Exception:                            # pragma: no cover - defensive
        _fell_back()
        return []
    return host.catalogue() if host is not None else []

def request_semantic_update(ctl):
    """Opt-in: merge this host's MCP catalogue into the semantic tool map.

    Returns None when the flag is off; otherwise the scheduler's status dict
    (which is ``scheduled``, ``already_running`` or an honest refusal). Never
    raises into the MCP path and never claims training ran when torch is
    absent: the status carries ``torch_available``.
    """
    if os.environ.get("REBAR_SEMANTIC_AUTOROUTE") != "1":
        return None
    try:
        _at = __import__("organ_portal", fromlist=["resolve"]).resolve("organ", 'semantic_autotrain')
    except Exception as exc:                     # pragma: no cover - optional
        _fell_back()
        return {"scheduled": False,
                "reason": "semantic_autotrain unavailable: %s" % exc}
    try:
        tools = dict(getattr(ctl, "tools", {}) or {})
        mcp_tools = semantic_tools(ctl)
        if not mcp_tools:
            return {"scheduled": False, "reason": "no MCP tools",
                    "torch_available": _at.torch_available()}
        res = _at.request_update(tools, mcp_tools=mcp_tools)
        if isinstance(res, dict):
            res.setdefault("mcp_tools", len(_at.mcp_tool_specs(mcp_tools)))
        return res
    except Exception as exc:                     # pragma: no cover - defensive
        _fell_back()
        return {"scheduled": False, "reason": "mcp semantic hook error: %s" % exc}

def _host_execute(ctl, call, permit=None):
    """Execute a proposed call on a routed MCP host server, if any.

    Returns a synthetic tool message dict, or None when the tool is
    not host-routed (the harness executes it as before).
    """
    host = _host_for(ctl)
    if host is None:
        return None
    fn = (call or {}).get("function") or {}
    name = fn.get("name") or ""
    if name not in host.routes:
        return None
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        _fell_back()
        args = {}
    call_id = (call or {}).get("id")
    try:
        from mcp_validate import validate_call
        specs = getattr(host, "specs", {}) or {}
        problem = validate_call(name, args, specs.get(name))
    except Exception as e:                       # pragma: no cover - defensive
        _fell_back()
        problem = "validator error: %s" % e
    if problem:
        msg = {"role": "tool",
               "content": "Error: invalid arguments for %s: %s"
                          % (name, problem),
               "isError": True}
        if call_id:
            msg["tool_call_id"] = call_id
        return msg
    try:
        result = host.call(name, args, permit=permit)
    except Exception as e:
        _fell_back()
        return {"role": "tool", "content": "Error: %s" % e, "isError": True}
    # An error result's readable explanation is in content; preferring
    # structuredContent there would hide the server's error message.
    if result.get("isError"):
        content = result.get("content") or result.get("structuredContent")
    else:
        content = result.get("structuredContent")
    if content is None:
        content = result.get("content") or ""
    msg = {"role": "tool", "content": content}
    if call_id:
        msg["tool_call_id"] = call_id
    if result.get("isError"):
        msg["isError"] = True
    return msg

def _host_drive(ctl, res, tools, messages, allow=None, harmless=None,
                permit=None, text=""):
    """Execute host-routed calls in-process, advancing plans inline. Every call passes here before
    it runs or goes to the client, so here it is held back when it would carry a secret out."""
    known = list(messages or ()) + ([{"role": "user", "content": text}] if text else [])
    for _ in range(10):
        calls = (res or {}).get("tool_calls") or []
        if not calls:
            return res
        blocked = secret_call_gate(calls, known)
        if blocked is not None:
            ctl._mcp_plan = None
            return blocked
        host = _host_for(ctl)
        if host is None:
            return res
        routed = [
            ((call or {}).get("function") or {}).get("name") in host.routes
            for call in calls
        ]
        if not all(routed):
            # A mixed batch has no single execution owner.  Leave it to the
            # harness unchanged; single calls keep the old host fast path.
            if not (len(calls) == 1 and routed[0]):
                return res
        if len(calls) == 1:
            executed = [_host_execute(ctl, calls[0], permit=permit)]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(
                    max_workers=min(4, len(calls)),
                    thread_name_prefix="rebar-mcp") as pool:
                executed = list(pool.map(
                    lambda call: _host_execute(ctl, call, permit=permit),
                    calls))
        if any(item is None for item in executed):
            return res
        known += executed
        if getattr(ctl, "_mcp_plan", None) is not None:
            import mcp_plan as _mp
            res = _mp.plan_advance(ctl, executed, tools, messages,
                                   allow=allow, harmless=harmless,
                                   permit=permit)
            continue
        if len(executed) == 1:
            return {"content": _result_text(executed[0]),
                    "tool_calls": None,
                    "executed": [calls[0]],
                    "trace": (res.get("trace") or "")
                             + " Executed via MCP host."}
        return {"content": "\n".join(_result_text(item) for item in executed),
                "tool_calls": None,
                "executed": list(calls),
                "trace": (res.get("trace") or "")
                         + " Executed %d calls via MCP host in parallel."
                         % len(executed)}
    return res

def _bind_alternative(ctl, text, f, ranked, messages, max_tries=3):
    """The next ranked tool that binds every required argument, or None.

    A generic name word ("show", "search") can put a tool first whose own
    required arguments the turn never supplies; refusing there answered
    nothing even though a lower-ranked tool could serve the request exactly.
    Only a candidate in the same risk tier is substituted, and never when the
    person named the first tool distinctively: a refusal is still the answer
    to an explicit name.
    """
    named = [w for w in explicit_tool_context(text, f["name"])
             if w not in READ_ONLY_WORDS]
    if named:
        return None
    risk = tool_risk(f)
    tried = 0
    for row in ranked[1:]:
        cand = row[3]
        if cand["name"] == f["name"] or tool_risk(cand) != risk:
            continue
        tried += 1
        args, missing, sources, refused = _bind_call(ctl, text, cand, messages)
        if not missing:
            return cand, args, sources, refused
        if tried >= max_tries:
            break
    return None
