"""The turn entry point tying discovery, binding and host execution together."""
import os
from .primitives import _fn, secret_turn_gate
from .policy import DESTRUCTIVE_WORDS, _word_set, allowed
from .ranking import _name_coverage_ratio
from .discovery import discover
from .binding import _last_tool_message
from .host import _bind_alternative, _bind_call, _host_drive, _host_for, _make_call, _summarise

def turn(ctl, text, tools, messages, allow=None, harmless=None, permit=None):
    """Decide one turn over the harness's own tool list.

    Returns None to leave the turn to the record tools, or a dict with
    `content`, `tool_calls` and `trace`. `harmless` carries the operator's
    own declarations of functions that cannot change anything, which is how a
    reader with a write-shaped argument gets past a screen that fails closed.
    """
    if getattr(ctl, "_mcp_plan", None) is not None:
        import mcp_plan as _mp
        _backs = _mp.gather_results(ctl._mcp_plan, messages)
        if _backs:
            _res = _mp.plan_advance(ctl, _backs, tools, messages,
                                    allow=allow, harmless=harmless,
                                    permit=permit)
            return _host_drive(ctl, _res, tools, messages, allow, harmless,
                               permit=permit)
    back = _last_tool_message(messages)
    if back is not None:
        # a tool result is evidence to report, never a request to route again;
        # without this the model would re-decide the same user text forever
        return {"content": _summarise(back), "tool_calls": None,
                "trace": "A tool result came back, so this turn reports it "
                         "instead of deciding again."}
    text = (text or "").strip()
    if not text:
        return None
    blocked = secret_turn_gate(text)
    if blocked is not None:
        return blocked
    offered = (list(tools or []) if permit is not None
               else (allowed(tools, allow, harmless) if tools else []))
    _host = _host_for(ctl)
    if _host is not None:
        _hspecs = _host.catalogue()
        if permit is None:
            # No profile permit: the legacy allowlist still applies, and
            # with no allowlist at all the read-only screen does. Adding
            # host tools unfiltered made a configured host the one catalogue
            # the default policy did not cover.
            _hspecs = allowed(_hspecs, allow, harmless)
        _have = {(_fn(t) or {}).get("name") for t in offered}
        offered = list(offered) + [
            s for s in _hspecs if s["function"]["name"] not in _have]
    if permit is not None:
        # A blocked tool the turn explicitly names must still be refused, but
        # only when the request names nothing the organ's own tools can serve:
        # "read the documents in <dir>" names `bash` in the shipped catalogue
        # and was answered with the shell instead of the documents. With no
        # downstream lane able to take the turn, nothing here answers it, so
        # the refusal belongs at the point the pipeline decides.
        # A refusal is for the NAME a person typed, never for a capability a
        # description happens to mention: a tool whose description is broad
        # ("run any shell command") lists destructive verbs it supports, and
        # the derived risk then answered "not permitted" for a request that
        # named no such tool. Only a tool whose own name is destructive is a
        # refusal, and a same-name competitor (read wins over read_file) is
        # not one either.
        strong = []
        for t in offered:
            f = _fn(t)
            if f is None or permit(f):
                continue
            ratio = _name_coverage_ratio(f, text)
            name_words = _word_set(str(f.get("name") or ""))
            if ratio < 0.65 or not (name_words & DESTRUCTIVE_WORDS):
                continue
            strong.append((ratio, f))
        # A ranked tie is not a naming: the shipped catalogue carries a plain
        # `bash` and a plain `read`, both matching this request at the same
        # coverage, and refusing on the alphabetical winner answered "bash" to
        # people asking to read documents. Only an outright win is a refusal.
        if strong:
            strong.sort(key=lambda item: -item[0])
            if len(strong) > 1 and strong[1][0] == strong[0][0]:
                strong = []
        if strong:
            blocked_name = strong[0][1]["name"]
            return {
                "content": "`%s` matches, but the current MCP access profile "
                           "does not permit it. Change the profile if you want "
                           "to allow this tool." % blocked_name,
                "tool_calls": None,
                "trace": "%s was the named match but the active profile "
                         "blocked it; refused rather than substituting a "
                         "different tool." % blocked_name,
            }
        offered = [t for t in offered if permit(_fn(t))]
    if not offered:
        return None
    if allow is not None and not offered:
        # configured and nothing matched: say so rather than silently behaving
        # as if the harness had offered nothing
        return {"content": "", "tool_calls": None,
                "trace": "The harness offered %d tools, but the allowlist (%s) "
                         "permits none of them." % (len(tools),
                                                    ", ".join(allow) or "empty")}
    if os.environ.get("REBAR_MCP_PLAN", "1").strip() != "0":
        import mcp_plan as _mp
        if _mp.parallel_enabled():
            _pclauses = _mp.decompose_parallel(text)
            if len(_pclauses) > 1:
                _started = _mp.start_parallel(
                    ctl, _pclauses, offered, harmless=harmless)
                if _started is not None:
                    return _host_drive(ctl, _started, tools, messages,
                                       allow, harmless, permit=permit)
        _clauses = _mp.decompose(text)
        if len(_clauses) > 1:
            _started = _mp.start_plan(ctl, _clauses, offered)
            if _started is not None:
                return _host_drive(ctl, _started, tools, messages,
                                   allow, harmless, permit=permit)
    ranked, delta = discover(text, offered)
    if not ranked:
        return None
    top = ranked[0]
    # a tie only counts as a tie when the name evidence matches too: two tools
    # sharing description words is not the same as two plausible answers
    best = [r for r in ranked if r[0] == top[0] and r[1] == top[1]]
    if len(best) > 1:
        names = [r[2] for r in best]
        return {"content": "Which did you mean: %s?" %
                " or ".join(names[:4]),
                "tool_calls": None,
                "trace": "Two offered tools scored the same (%s); asked "
                         "rather than pick one." % ", ".join(names)}
    f = top[3]
    if len(best) == 1 and permit is not None and not permit(f):
        # Only a destructive name is a refusal: everything else yields the
        # turn to the organ's own tools, which answer or refuse with a reason.
        words = _word_set(" ".join((str(f.get("name") or ""),
                                    str(f.get("description") or ""))))
        if not words & DESTRUCTIVE_WORDS:
            return None
        return {"content": "`%s` matches, but the current MCP access profile "
                          "does not permit it. Change the profile if you want "
                          "to allow this tool." % f["name"],
                "tool_calls": None,
                "trace": "%s was the best match but the active profile "
                         "blocked it; refused rather than substituting a "
                         "different tool." % f["name"]}
    args, missing, sources, refused = _bind_call(ctl, text, f, messages)
    if missing:
        alt = _bind_alternative(ctl, text, f, ranked, messages)
        if alt is None:
            return {"content": "", "tool_calls": None,
                    "trace": "%s was the best match but %s could not be found in "
                             "your words; refused rather than guessed."
                             % (f["name"], ", ".join(missing))}
        first, first_missing = f["name"], list(missing)
        f, args, sources, refused = alt
        rebind_note = ("%s matched the words first but could not supply %s; "
                       "%s binds every argument."
                       % (first, ", ".join(first_missing), f["name"]))
        missing = []
    else:
        rebind_note = ""
    # Final gate, whatever the binder reported: a required argument with no
    # value is never sent. A stale "no value found" diagnostic for an argument
    # that was bound later is not a narrowing, so it is not reported as one.
    _required = (f.get("parameters") or {}).get("required") or []
    _gaps = [r for r in _required if args.get(r) in (None, "")]
    if _gaps:
        return {"content": "", "tool_calls": None,
                "trace": "%s was the best match but %s has no value in your "
                         "words; refused rather than sending an empty "
                         "argument." % (f["name"], ", ".join(_gaps))}
    refused = [r for r in refused if r.get("argument") not in args]
    call = _make_call(f, args, text)
    # the trace is the only account the person is given, so it may not claim more than
    # the gate enforced. A dropped value used to be covered by "every argument came from
    # your words", which was true of the arguments and false of the turn: a required
    # field that never landed is in `missing` and refuses the call, but an optional one
    # silently narrowed it (plan section 2.29)
    if any(s in ("previous_result", "approved_default")
           for s in sources.values()):
        trace = ("Offered %d harness tools; %s won the shortlist; "
                 "arguments are bound with provenance."
                 % (len(offered), f["name"]))
    else:
        trace = ("Offered %d harness tools; %s won the shortlist and every "
                 "argument came from your words."
                 % (len(offered), f["name"]))
    if rebind_note:
        trace = "Offered %d harness tools; %s" % (len(offered), rebind_note)
    if refused:
        trace = ("Offered %d harness tools; %s won the shortlist, but %s could not "
                 "be passed on, so the call goes out narrower than what you said."
                 % (len(offered), f["name"],
                    ", ".join("%s (%r: %s)" % (r["argument"], r["value"], r["why"])
                              for r in refused)))
    if any(s == "previous_result" for s in sources.values()):
        trace += " One argument came from a previous tool result."
    if any(s == "approved_default" for s in sources.values()):
        trace += " One argument used an approved default."
    if delta["added"] or delta["removed"] or delta["changed"]:
        trace += (" Tool catalogue changed (+%d -%d ~%d); index and "
                  "schemas refreshed."
                  % (len(delta["added"]), len(delta["removed"]),
                     len(delta["changed"])))
    _hd = getattr(ctl, "_mcp_host_delta", None)
    if _hd:
        trace += (" MCP host catalogue changed (+%d -%d ~%d); pin "
                  "diff reviewed." % (len(_hd["added"]),
                                       len(_hd["removed"]),
                                       len(_hd["changed"])))
        ctl._mcp_host_delta = None
    return _host_drive(ctl, {"content": "", "tool_calls": [call],
                             "trace": trace},
                       tools, messages, allow, harmless, permit=permit)
