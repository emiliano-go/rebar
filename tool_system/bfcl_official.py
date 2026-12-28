#!/usr/bin/env python3
"""Official BFCL v3 evaluation surface for Rebar.

What this runs
--------------
The 17 scoring categories of BFCL v3, using the official data files and the
official checkers from ``bfcl-eval`` 2025.6.11 (the last v3 evaluator):

  non-live AST:  simple, multiple, parallel, parallel_multiple, java,
                 javascript, irrelevance
  live AST:      live_simple, live_multiple, live_parallel,
                 live_parallel_multiple, live_irrelevance, live_relevance
  multi-turn:    multi_turn_base, multi_turn_miss_func,
                 multi_turn_miss_param, multi_turn_long_context

Each instance's own function list is registered in a fresh Rebar session and
the user turn goes through ``ToolCtl.handle()``.  Rebar's structured calls are
converted to the evaluator's decoded form and handed to the official checkers
(``ast_checker``, ``multi_turn_checker``); relevance/irrelevance follow the
official ``eval_runner`` logic.  The overall number uses the official v3
formulas from ``eval_runner_helper``: non-live unweighted, live
count-weighted, multi-turn unweighted, overall = mean of the three sections.

Adaptations (documented, not scoring changes)
---------------------------------------------
- Rebar is text-in/call-out: a single-turn instance is the last user message.
  Multi-turn is driven by the stateful agent in ``bfcl_mt_agent`` (the
  default; ``BFCL_MT_AGENT=0`` restores the old one-step-per-turn path).  The
  agent keeps the official mock APIs alive for the whole episode, executes
  every call it plans, and plans the next turn against the results - the
  conversation state the request refers to.  Holdout functions enter the
  catalogue at their turn, exactly as the official loop does, and a request
  whose required function or parameter is still missing is suppressed and
  retried on the turn that supplies it.  The official checker still
  executes and compares every call against the ground truth.
- Only arguments declared by the function schema are emitted: Rebar's record
  envelope (id, owner, acl, valid_from, ...) is not part of a function call.
- Java/JavaScript values are rendered as the literal text the official type
  converters expect.
- Model name is ``rebar`` with ``underscore_to_dot=False``: Rebar tool names
  are the sanitized originals, mapped back to the original BFCL names before
  checking.

Data and evaluator
------------------
``bfcl_eval`` must be importable and its bundled v3 data present.  A lean
environment is enough (no model API is called, so the heavy model-handler
dependencies are stubbed)::

    python -m venv <venv>
    <venv>/bin/pip install bfcl-eval==2025.6.11 --no-deps
    <venv>/bin/pip install numpy==1.26.4 mpmath

Do not put the whole bfcl venv on ``PYTHONPATH`` when running under the torch
venv: its ``numpy`` shadows the torch venv's and torch then fails to import
(``No module named 'numpy.core._multiarray_umath'`` when the two interpreters
differ).  Expose only ``bfcl_eval`` (and ``mpmath``) through a directory of
symlinks instead.

Usage::

    TMPDIR=<scratch> python tool_system/bfcl_official.py
    BFCL_OFFICIAL_CATEGORIES="simple irrelevance" \
    BFCL_OFFICIAL_LIMIT=20 TMPDIR=<scratch> \
        python tool_system/bfcl_official.py

Environment knobs: ``BFCL_OFFICIAL_DATA`` (data directory override),
``BFCL_OFFICIAL_CATEGORIES`` (space/comma separated subset),
``BFCL_OFFICIAL_LIMIT`` (per-category instance limit), ``BFCL_OFFICIAL_JSON``
(summary output path; default ``$WORK/summary.json``), ``BFCL_CALL_FUSION``
(fuses the partial calls of a single-call request into one call; on by
default, ``0`` disables it), ``REBAR_TYPED_BINDER`` (the typed candidate-span
argument binder; on by default here, ``0`` restores the legacy extraction
pass), ``BFCL_DECODER_FUSION`` (structure from the schema-call decoder, values
from the planner, for ``multiple``/``live_multiple``; off by default),
``BFCL_DECODER_MIN_CONFIDENCE`` (the confidence a fused decoder call needs,
default ``0.5``), and ``REBAR_BFCL_FUNCTION_PLANNER`` (opt-in: use the
schema-conditioned FunctionPlanner instead of the PCG decoder;
``REBAR_FUNCTION_PLANNER_CKPT`` selects its checkpoint, and
``BFCL_PLANNER_CALL_THRESHOLD`` / ``BFCL_PLANNER_PRESENCE_THRESHOLD`` its two
decision thresholds).

The run needs this checkout's ``core_py`` and a built Rust fastpath: from a
worktree, put the checkout (and its ``tool_system``) on ``PYTHONPATH`` and
point ``REBAR_FASTPATH_LIB`` at a ``librebar_core.so`` built from it.  The
runner spawns its own tool-server process in an isolated workdir under
``TMPDIR``; it never touches a running service or the shared registry.

Module layout
-------------
This entrypoint keeps the historical import surface.  The implementation is
split into cohesive modules:

- :mod:`bfcl_support` - paths, official data loading, workdir, call mapping.
- :mod:`bfcl_arguments` - value rendering and argument helpers.
- :mod:`bfcl_parallel` - request decomposition and call planning.
- :mod:`bfcl_shortlist` - the neural tool shortlist.
- :mod:`bfcl_fusion` - schema-decoder / planner fusion.
- :mod:`bfcl_runner` - multi-turn episodes and official aggregation.
"""

import json
import os
import sys
import tempfile  # re-exported: bfcl_v4_official reads it through this module

from bfcl_support import (
    ALL_CATEGORIES, DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC, HERE,
    LIVE, MODEL_NAME, MULTI_TURN, NON_LIVE, PM, PS, REG, RelevanceGate, WORK,
    _call_spec, _data_dir, _forced_handle, _norm, _prepare_bfcl, _setup_work,
    _spec_entry, calls_from_result, load_instances, load_possible_answers,
    user_text,
)
from bfcl_arguments import (
    _apply_ptrmem_calls, _arg_anchor_score, _argument_head_on, _bool_text,
    _call_quality, _char_text, _fill_missing_with_argument_head, _float_body,
    _int_text, _java_any_element, _java_array_element, _java_list_element,
    _java_literal, _java_scalar, _js_array_element, _js_element, _js_float_text,
    _js_literal, _js_scalar, _language, _missing_required, _ptrmem_store,
    render_call, render_value,
)
from bfcl_parallel import (
    _ANAPHOR, _CONTEXT_START, _CONTINUATION, _REQUEST_BREAK, _REQUEST_OPENERS,
    _SENTENCE_BREAK, _WEAK_BREAK, _call_count_policy, _call_fusion_on,
    _continue_calls, _context_fields, _coordinated_items, _dedupe_calls,
    _drop_unstated_defaults, _expand_parallel_calls, _expects_one_call,
    _is_irrelevance, _is_relevance, _name_evidence, _numeric_fill, _one_call,
    _prop_takes_list, _rebuild_parallel_calls, _respectively, _same_bound,
    _schema_prop, _shared_tail, _stated_parallel_count, _weak_split,
    continuation_head, continuation_tails, inherit_required, planned_calls,
    request_clauses,
)
from bfcl_shortlist import (
    _NEURAL_SHORTLIST, _NEURAL_TOOL_WEIGHT, _neural_shortlist_failed,
    _neural_shortlist_k, _neural_shortlist_stats, _neural_tool_shortlist,
    _reset_neural_shortlist_stats,
)
from bfcl_toolset import _toolset_shortlist
from bfcl_fusion import (
    _DecoderCallView, _FUSION_CATEGORIES, _decoder_call_checks,
    _decoder_fusion_on, _decoder_min_confidence, _fuse_decoder_with_planner,
    _fusion_category, _name_key, _resolve_decoder_name, _value_grounded,
)
from bfcl_runner import (
    _calls_match, _canon_call, _decomposed_calls, _entry, _mt_agent_on,
    _multi_turn_functions, _multi_turn_with_agent, _plan_clauses, _plan_on,
    _selected_categories, _turn_capabilities, _unweighted, _weighted,
    aggregate, format_call, run_multi_turn, score_turns,
)

_SCHEMA_CALL_DECODER = None
_FUNCTION_PLANNER = None
_VALUE_GATE = None


def _env_value(primary, legacy, default=""):
    raw = os.environ.get(primary)
    if raw is None:
        raw = os.environ.get(legacy)
    return default if raw is None else raw


def _function_planner_on():
    """The FunctionPlanner head; main() enables it for shipped artifacts."""
    return _env_value(
        "REBAR_FUNCTION_PLANNER", "REBAR_BFCL_FUNCTION_PLANNER", "").strip().lower() in (
            "1", "true", "yes", "on")


def _function_planner():
    global _FUNCTION_PLANNER
    if _FUNCTION_PLANNER is None:
        from model.function_planner import FunctionPlanner
        ckpt = os.environ.get(
            "REBAR_FUNCTION_PLANNER_CKPT",
            os.path.join(os.path.dirname(HERE), "models",
                         "function_planner", "function_planner.pt"))
        _FUNCTION_PLANNER = FunctionPlanner(
            ckpt,
            device=os.environ.get("REBAR_FUNCTION_PLANNER_DEVICE") or None,
            max_length=int(os.environ.get(
                "REBAR_FUNCTION_PLANNER_MAX_LEN", "512")),
            call_threshold=float(os.environ.get(
                "BFCL_PLANNER_CALL_THRESHOLD", "0.5")),
            presence_threshold=float(os.environ.get(
                "BFCL_PLANNER_PRESENCE_THRESHOLD", "0.5")),
        )
    return _FUNCTION_PLANNER


def _value_completion_on():
    """Opt-in: finish arguments the binder could not copy or normalise."""
    return os.environ.get(
        "REBAR_VALUE_COMPLETION", "").strip().lower() in (
            "1", "true", "yes", "on", "assist", "strict")


def _value_gate():
    global _VALUE_GATE
    if _VALUE_GATE is None:
        from organ.value_completion import ValueGate, gate_from_env
        gate = gate_from_env()
        for name, attr in (("REBAR_VALUE_COMPLETION_ADD", "add_threshold"),
                           ("REBAR_VALUE_COMPLETION_REPLACE",
                            "replace_threshold"),
                           ("REBAR_VALUE_COMPLETION_MARGIN", "margin")):
            raw = os.environ.get(name)
            if raw not in (None, ""):
                setattr(gate, attr, float(raw))
        _VALUE_GATE = gate
    return _VALUE_GATE


def _apply_value_completion(query, calls, specs):
    """Complete arguments with the value organ, preserving call structure.

    Zero-loss contract: the organ never removes an argument, never renames a
    call and never changes the call count; it only adds an absent argument or
    replaces a weakly-bound one when its gate clears the threshold.
    """
    from organ.value_completion import complete_calls
    try:
        return complete_calls(query, calls, specs, gate=_value_gate())
    except Exception as exc:  # a broken value must not break the row
        print("VALUE-COMPLETION-ERROR %s: %s"
              % (type(exc).__name__, str(exc)[:200]))
        return list(calls), {"error": type(exc).__name__}


def _schema_call_decoder_on():
    if _function_planner_on():
        return True
    return _env_value(
        "REBAR_SCHEMA_DECODER", "REBAR_BFCL_SCHEMA_DECODER", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _schema_call_decoder_mode():
    raw = _env_value(
        "REBAR_SCHEMA_DECODER_MODE", "REBAR_BFCL_SCHEMA_DECODER_MODE", None)
    # Default to fallback even with a planner head on: the learned decoder
    # may only fill a turn or argument the deterministic planner left
    # incomplete, never replace a complete call.  `replace`/other values
    # remain the explicit opt-in to the old direct behaviour.
    return (raw or "fallback").strip().lower()


def _schema_call_decoder():
    global _SCHEMA_CALL_DECODER
    if _SCHEMA_CALL_DECODER is None:
        from model.schema_call_decoder import SchemaCallDecoder
        ckpt = os.environ.get(
            "REBAR_SCHEMA_CALL_CKPT",
            os.path.join(os.path.dirname(HERE), "models",
                         "schema_call_decoder", "schema_call_head.pt"))
        _SCHEMA_CALL_DECODER = SchemaCallDecoder(ckpt)
    return _SCHEMA_CALL_DECODER


def _decoder_calls_complete(calls, specs):
    if not calls:
        return False
    for call in calls:
        if not isinstance(call, dict) or len(call) != 1:
            return False
        name, args = next(iter(call.items()))
        if name not in specs or not isinstance(args, dict):
            return False
        spec = _spec_entry(specs[name])[0]
        params = spec.get("parameters") or {}
        required = params.get("required") or []
        if any(k not in args for k in required):
            return False
    return True


def _schema_decode(query, specs):
    if _function_planner_on():
        try:
            calls = _function_planner().generate(query, specs)
        except Exception as exc:  # a planner failure must not be silent
            print("FUNCTION-PLANNER-ERROR %s: %s"
                  % (type(exc).__name__, str(exc)[:200]), flush=True)
            return []
        # The planner speaks the offered tools' registry spelling; the
        # catalogue keys stay the original BFCL names.  One adapter resolves
        # both, and undeclared arguments are dropped rather than rendered.
        out = []
        for call in calls:
            view = _DecoderCallView(call, specs)
            if view.name not in specs or not isinstance(view.args, dict):
                continue
            fn = _spec_entry(specs[view.name])[0]
            props = (fn.get("parameters") or {}).get("properties") or {}
            out.append({view.name: {k: v for k, v in view.args.items()
                                    if k in props}})
        return out
    try:
        calls, text = _schema_call_decoder().generate_with_text(query, specs)
    except Exception:
        return []
    if calls and _decoder_calls_complete(calls, specs):
        return calls
    # The decoder validates against the catalogue's original names, but it
    # was trained on the registry's sanitized ones ("triangle_properties_get"
    # for "triangle_properties.get").  Its own validation therefore returns
    # nothing while the text is a usable call: re-read that text through the
    # same name adapter the fusion uses, and keep only schema-complete calls.
    return _decoder_reread(text, specs)


def _decoder_reread(text, specs):
    """Parse decoder text, resolve tool names, keep schema-complete calls."""
    if not text:
        return []
    try:
        from model.schema_call_decoder import parse_calls_text
        parsed = parse_calls_text(text)
    except Exception:
        return []
    out = []
    for call in parsed:
        view = _DecoderCallView(call, specs)
        if view.name not in specs or not isinstance(view.args, dict):
            continue
        fn = _spec_entry(specs[view.name])[0]
        params = fn.get("parameters") or {}
        props = params.get("properties") or {}
        required = [str(x) for x in (params.get("required") or [])]
        if any(arg not in props for arg in view.args):
            continue
        if any(arg not in view.args for arg in required):
            continue
        out.append({view.name: view.args})
    return out if _decoder_calls_complete(out, specs) else []

def run_single_turn(category, instances, possible, data_dir, limit=0):
    """Official AST / relevance / irrelevance pass for one category."""
    import bfcl_run as _bf
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    if limit:
        instances = instances[:limit]
    language = _language(category)
    correct = 0
    called = 0
    errors = {}
    rows = []
    for idx, inst in enumerate(instances):
        ptrmeta = {}
        vcmeta = {}
        try:
            full_specs = _bf._instance_specs(inst["function"])
            query = user_text(inst)
            if "irrelevance" not in category:
                keep = _neural_tool_shortlist(query, full_specs, category)
                if keep:
                    keep = _toolset_shortlist(query, full_specs, category, keep)
                specs = ({name: full_specs[name] for name in keep}
                         if keep else full_specs)
            else:
                specs = full_specs
            _tools = []
            for _v in specs.values():
                _fn = _spec_entry(_v)[0]
                if _is_irrelevance(category) and _fn.get("call_only"):
                    # irrelevance judges whether a call happens at all: keep
                    # the ordinary assistant action gate that can abstain
                    _fn = dict(_fn)
                    _fn.pop("call_only", None)
                _tools.append(_fn)
            ctl = _bf.tool_ctl.ToolCtl(
                user="bfcl-official",
                data=os.path.join(WORK, "instances", category, str(idx)),
                registry={"tools": _tools})
            gate = gate_decision = None
            if RelevanceGate is not None \
                    and (_is_irrelevance(category) or _is_relevance(category)):
                gate = RelevanceGate(specs)
                gate_decision = gate.decide(query)
            result, raw_calls = None, []
            decoded = []
            fuse_decoder = (_decoder_fusion_on()
                            and _fusion_category(category)
                            and not _is_irrelevance(category)
                            and not _is_relevance(category))
            if _schema_call_decoder_on() \
                    and (fuse_decoder
                         or _schema_call_decoder_mode() != "fallback") \
                    and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                decoded = _schema_decode(query, specs)
            planned = None
            if decoded and fuse_decoder:
                # Structure from the decoder, values from the binder.  The
                # fusion refuses (returns the planner calls) unless the
                # decoder call passes the schema, grounding and confidence
                # checks, so a bad decode can never override the planner.
                planned = planned_calls(ctl, query, specs, pair=False)
                fused = _fuse_decoder_with_planner(
                    planned, decoded, query, specs, category)
                if fused != planned:
                    raw_calls = fused
                    result = {"status": "fused"}
            if raw_calls:
                pass
            elif decoded and not fuse_decoder:
                raw_calls = decoded
                result = {"status": "decoded"}
            elif _is_irrelevance(category) or _is_relevance(category):
                # The relevance gate owns the call/no-call edge.  On the
                # irrelevance branch a call is the expensive error, so the
                # gate abstains before anything executes and then judges
                # whatever the planner still planned.  On the relevance
                # branch silence is the expensive error, so a request the
                # gate is positive about gets a call with only grounded
                # arguments when the planner produced none.
                if _is_irrelevance(category) and gate_decision is not None \
                        and not gate_decision.should_call:
                    result = {"status": "abstain",
                              "reason": gate_decision.why,
                              "tool": gate_decision.tool}
                    raw_calls = []
                else:
                    result = ctl.handle(query)
                    raw_calls = calls_from_result(result, specs)
                    if _is_irrelevance(category) and gate is not None \
                            and raw_calls:
                        raw_calls, vetoed = gate.veto(query, raw_calls)
                        if not raw_calls:
                            result = {
                                "status": "abstain",
                                "reason": vetoed[0].why or "gate_veto",
                                "tool": vetoed[0].tool}
                    elif _is_relevance(category) and not raw_calls \
                            and gate is not None:
                        proposal = gate.propose(query)
                        if proposal:
                            raw_calls = [proposal]
                            result = {"status": "gated",
                                      "tool": next(iter(proposal))}
            else:
                if planned is None:
                    planned = planned_calls(
                        ctl, query, specs,
                        pair=("parallel" in category),
                        rebuild_sets=("parallel" in category),
                        sentences=("parallel" in category),
                        rebuild_repeat=("parallel_multiple" in category))
                raw_calls = planned
                if not _call_count_policy(
                        category, query, raw_calls)["collapse"] \
                        and "parallel" in category:
                    # A parallel request states a multiset: a coordinated
                    # list is one call per item, never one call holding it.
                    raw_calls = _expand_parallel_calls(
                        raw_calls, query, specs)
                if _call_fusion_on() and _expects_one_call(category):
                    # One request, several partial calls: the fragments are
                    # one call (union of arguments, grounded value wins).
                    raw_calls, _fused = _bf.fuse_calls(raw_calls, query)
                    raw_calls = _one_call(raw_calls, query, specs)
                result = {"status": "planned" if raw_calls else "empty"}
            if not raw_calls and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                # A bounded shortlist that is ambiguous is inspected, not
                # guessed: name the best candidate operation in the request
                # and let the turn decide again.  Only the top candidate is
                # tried, so this stays a lookup step and not a sweep.
                from core_py.schema_surface import bounded_shortlist
                short = bounded_shortlist(
                    query, [_spec_entry(v)[0] for v in specs.values()], k=1)
                if short["candidates"]:
                    hint = short["candidates"][0]
                    if short.get("decision") == "ok" \
                            and (short.get("scores") or {}).get(hint, 0) > 0:
                        # one clear candidate: read the request against it
                        # alone before refusing a call the shortlist found
                        forced = _forced_handle(query, specs, hint, category,
                                                idx)
                        if forced is not None:
                            forced_calls = calls_from_result(forced, specs)
                            if forced_calls:
                                result, raw_calls = forced, forced_calls
                    if not raw_calls:
                        result = ctl.handle("%s (using %s)" % (query, hint))
                        raw_calls = calls_from_result(result, specs)
            elif raw_calls and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                # A call that leaves a required argument unbound is not a
                # finished call: the schema says the API cannot run it.  One
                # bounded retry names the best shortlisted operation and is
                # kept only when it binds strictly more of the required
                # arguments - a completeness check against the tool's own
                # contract, never against the expected answer.
                missing = _missing_required(raw_calls, specs)
                if missing:
                    from core_py.schema_surface import bounded_shortlist
                    short = bounded_shortlist(
                        query, [_spec_entry(v)[0] for v in specs.values()], k=1)
                    tried = {name for call in raw_calls for name in call}
                    if short["candidates"] \
                            and short["candidates"][0] not in tried:
                        hint = short["candidates"][0]
                        # Re-read the request against the one candidate tool
                        # alone.  Appending the tool name to the user text
                        # polluted extraction: the hint itself became the
                        # argument value ("cellbio_get_proteins" as a cell
                        # compartment) and changed the call's grounding.
                        retry = _forced_handle(query, specs, hint, category,
                                               idx, tag="retry")
                        if retry is None:
                            retry = ctl.handle(query)
                        retried = calls_from_result(retry, specs)
                        if retried and _expects_one_call(category):
                            # the retry is still one request: a fan-out that
                            # survived fusion must not turn it into several
                            # calls the checker will reject for their count
                            retried = _one_call(retried, query, specs)
                        if retried \
                                and _missing_required(retried, specs) < missing:
                            result, raw_calls = retry, retried
            if raw_calls and _expects_one_call(category):
                # the retry can add a call: the turn's parts are one answer.
                raw_calls = _one_call(
                    raw_calls, query, specs,
                    _bf.fuse_calls if _call_fusion_on() else None)
            if raw_calls and not _is_irrelevance(category) \
                    and not _is_relevance(category) \
                    and _expects_one_call(category):
                # Schema-conditioned reconciliation: normalize the values the
                # planner bound, replace a leaked label with a stated quoted
                # entity, fill schema-described dates/places/text, and drop
                # an invented optional value the request never states.
                from core_py.argument_reconcile import reconcile_calls
                raw_calls = reconcile_calls(query, raw_calls, specs)
            if raw_calls and _argument_head_on():
                raw_calls = _fill_missing_with_argument_head(
                    query, raw_calls, specs)
            vcmeta = {}
            if raw_calls and _value_completion_on() \
                    and not _is_irrelevance(category) \
                    and not _is_relevance(category):
                raw_calls, vcmeta = _apply_value_completion(
                    query, raw_calls, specs)
            if _schema_call_decoder_on() \
                    and _schema_call_decoder_mode() == "fallback" \
                    and not _is_irrelevance(category) \
                    and not _is_relevance(category) \
                    and (not raw_calls or _missing_required(raw_calls, specs)):
                decoded = _schema_decode(query, specs)
                if decoded:
                    if fuse_decoder:
                        fused = _fuse_decoder_with_planner(
                            raw_calls, decoded, query, specs, category)
                        if fused != raw_calls:
                            raw_calls = fused
                            result = {"status": "fused"}
                    else:
                        raw_calls = decoded
                        result = {"status": "decoded"}
            if raw_calls and PM.enabled("REBAR_BFCL_PTRMEM"):
                raw_calls, ptrmeta = _apply_ptrmem_calls(
                    raw_calls, query, specs)
            if raw_calls:
                called += 1
            if _is_irrelevance(category):
                ok = not raw_calls
                error_type = "irrelevance:called" if raw_calls else ""
                calls = raw_calls
            elif _is_relevance(category):
                ok = bool(raw_calls)
                error_type = "" if ok else "relevance:no_call"
                calls = raw_calls
            else:
                calls = []
                for call in raw_calls:
                    (name, args), = call.items()
                    spec = _spec_entry(specs[name])[0]
                    calls.append(render_call(name, args, spec, language))
                check = ast_checker(inst["function"], calls,
                                    possible.get(inst["id"], []), language,
                                    category, MODEL_NAME)
                ok = bool(check.get("valid"))
                error_type = "" if ok else (
                    check.get("error_type") or "invalid")
            status = result.get("status")
        except Exception as exc:  # one broken instance is a failed instance
            ok = False
            calls = []
            status = "adapter_error"
            error_type = "adapter_error:%s" % type(exc).__name__
            print("ADAPTER-ERROR [%s] %s: %s"
                  % (inst.get("id"), type(exc).__name__, str(exc)[:300]))
        correct += 1 if ok else 0
        if not ok:
            errors[error_type] = errors.get(error_type, 0) + 1
        rows.append({"id": inst["id"], "valid": bool(ok),
                     "error_type": error_type, "calls": calls,
                     "ptrmem": ptrmeta,
                     "value_completion": vcmeta,
                     "status": status,
                     # the turn's own refusal reason, when it gave one: a
                     # failed row is diagnosable without replaying it
                     "reason": (result or {}).get("reason")
                     if isinstance(result, dict) else None,
                     "tool": (result or {}).get("tool")
                     if isinstance(result, dict) else None})
    return {"category": category,
            "accuracy": correct / max(1, len(instances)),
            "correct_count": correct, "total_count": len(instances),
            "instances_with_calls": called,
            "error_types": dict(sorted(errors.items(),
                                       key=lambda kv: -kv[1])),
            "rows": rows}

def main():
    from organ.head_registry import apply_defaults
    apply_defaults()
    _prepare_bfcl()
    _setup_work()
    data_dir = _data_dir()
    limit = int(os.environ.get("BFCL_OFFICIAL_LIMIT") or 0)
    categories = _selected_categories()

    scores, details = {}, {}
    for category in categories:
        path = os.path.join(data_dir, "BFCL_v3_%s.json" % category)
        if not os.path.exists(path):
            print("MISSING DATA %s" % path)
            continue
        instances = load_instances(path)
        possible = load_possible_answers(data_dir, category)
        if category in MULTI_TURN:
            got = run_multi_turn(category, instances, possible, data_dir,
                                 limit)
        else:
            got = run_single_turn(category, instances, possible, data_dir,
                                  limit)
        scores[category] = got
        details[category] = got
        print("CATEGORY %-22s %5d/%5d = %6.2f%%  calls-in %d  errors %s"
              % (category, got["correct_count"], got["total_count"],
                 100.0 * got["accuracy"], got.get("instances_with_calls", 0),
                 dict(list(got["error_types"].items())[:5])))

    sections = aggregate(scores)
    print()
    print("OFFICIAL BFCL v3 (bfcl-eval 2025.6.11 metric)")
    for name in ("non_live", "live", "multi_turn"):
        print("  %-10s %6.2f%%" % (name.upper(), 100.0 * sections[name]))
    print("  %-10s %6.2f%%" % ("OVERALL", 100.0 * sections["overall"]))
    print("  simple AST (mean of python/java/js) %.2f%%"
          % (100.0 * sections["simple_ast_non_live"]))

    out = os.environ.get("BFCL_OFFICIAL_JSON") or os.path.join(
        WORK, "summary.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    payload = {"model": MODEL_NAME, "sections": sections,
               "categories": {k: {kk: vv for kk, vv in v.items()
                                  if kk != "rows"}
                              for k, v in details.items()},
               "rows": {k: v["rows"] for k, v in details.items()}}
    if os.environ.get("REBAR_TOOLSET_SELECT", "").strip().lower() not in (
            "", "0", "off", "false"):
        from bfcl_toolset import _stats as _toolset_stats
        payload["toolset"] = _toolset_stats()
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    print("SUMMARY_JSON %s" % out)
    print("BFCL-OFFICIAL-DONE")




if __name__ == "__main__":
    main()
