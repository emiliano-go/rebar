"""Multi-turn episodes and official aggregation for the BFCL runner."""
import json
import os
import re

from bfcl_support import (
    ALL_CATEGORIES,
    DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC,
    MODEL_NAME,
    LIVE,
    MULTI_TURN,
    PS,
    WORK,
    calls_from_result,
    load_instances,
    user_text,
)

# -- multi-turn categories ---------------------------------------------------
def _multi_turn_functions(entry, data_dir):
    """All function docs for the entry's classes, plus the per-turn holdouts.

    Mirrors bfcl_eval._llm_response_generation.process_multi_turn_test_case:
    the catalogue starts as every function of every involved class, and the
    docs listed under ``missed_function`` are removed until their turn.
    """
    from bfcl_eval.constants.category_mapping import (
        MULTI_TURN_FUNC_DOC_FILE_MAPPING)
    funcs = []
    for class_name in entry["involved_classes"]:
        doc = MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name]
        # tag each doc with the mock API it belongs to: the catalogue uses
        # that to scope a clause to one API instead of matching by prose
        funcs.extend(dict(f, _class=class_name) for f in load_instances(
            os.path.join(data_dir, "multi_turn_func_doc", doc)))
    holdout = {}
    for turn, names in (entry.get("missed_function") or {}).items():
        names = set(names)
        holdout[int(turn)] = [f for f in funcs if f["name"] in names]
        funcs = [f for f in funcs if f["name"] not in names]
    return funcs, holdout


def format_call(name, args):
    """A call as the executable string the official checker evals."""
    parts = ["%s=%r" % (arg, value) for arg, value in args.items()]
    return "%s(%s)" % (name, ", ".join(parts))


# -- plan state for multi-turn episodes --------------------------------------

def _plan_on():
    return (PS is not None
            and os.environ.get("REBAR_BFCL_PLAN_STATE", "0").strip() == "1")


def _plan_clauses(text):
    """Quote-aware clause split: sentences, commas, ``then``/``after that``.

    A path or a phrase inside quotes is never split, so decomposition cannot
    invent a file name boundary.  Clauses shorter than two words are filler
    and dropped.
    """
    parts, cur, quote = [], [], None
    for ch in str(text or ""):
        if ch in "'\"`":
            quote = None if quote == ch else (ch if quote is None else quote)
            cur.append(ch)
        elif quote is None and ch in ".!?;\n,":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    out = []
    for part in parts:
        for piece in re.split(r"\bthen\b|\bafter that\b", part, flags=re.I):
            piece = piece.strip()
            if len(piece.split()) >= 2:
                out.append(piece)
    return out


def _turn_capabilities(specs, available):
    """The turn's tools as a capability hierarchy (namespace as the group)."""
    caps = []
    for name in available:
        fn = (specs.get(name) or (None,))[0] or {}
        group = (name.split(".")[0] if "." in name else
                 name.split("_")[0] if "_" in name else name)
        caps.append(PS.Capability(name, group=group, provides=["result"],
                                  ops=[name],
                                  description=fn.get("description") or ""))
    return PS.CapabilityIndex(caps)


def _decomposed_calls(ctl, query, specs, available):
    """One call attempt per capability-aligned clause of a compound turn.

    Only used when the whole-turn call produced nothing: the turn is split
    along capability boundaries, a clause no available capability matches is
    dropped (tool awareness), and the calls of the matching clauses are
    merged without duplicates.  Returns (calls, owners).
    """
    idx = _turn_capabilities(specs, available)
    calls, owners, seen = [], [], set()
    for clause in _plan_clauses(query):
        ranked = idx.resolve(goal=clause)
        if not ranked:
            continue
        owners.append(ranked[0][1].name)
        try:
            result = ctl.handle(clause)
        except Exception:
            continue
        for call in calls_from_result(result, specs):
            sig = json.dumps(call, sort_keys=True, default=str)
            if sig in seen:
                continue
            seen.add(sig)
            calls.append(call)
    return calls, owners


def _canon_call(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _calls_match(got, want):
    """(ordered exact, multiset) match of formatted calls against ground truth."""
    got = [_canon_call(c) for c in got]
    want = [_canon_call(c) for c in (want or [])]
    exact = got == want
    return exact, sorted(got) == sorted(want)


def _mt_agent_on():
    """The stateful agent is the default multi-turn driver (opt out = 0)."""
    return os.environ.get("BFCL_MT_AGENT", "1").strip() != "0"


def score_turns(decoded_turns, want_turns, marks=None):
    """Per-turn call matching for the multi-turn report.

    A turn's steps are flattened in execution order: the exact count keeps
    that order, the multiset count ignores it.  This is a diagnostic next to
    the official checker (which compares executed responses and state), not
    a replacement for it.  ``marks`` entries are updated in place.
    """
    exact = mset = total = 0
    for index, steps in enumerate(decoded_turns):
        flat = [call for step in (steps or []) for call in step]
        want = want_turns[index] if index < len(want_turns or []) else []
        turn_exact, turn_mset = _calls_match(flat, want)
        total += 1
        exact += 1 if turn_exact else 0
        mset += 1 if turn_mset else 0
        if marks is not None and index < len(marks):
            marks[index].update({"exact": turn_exact, "multiset": turn_mset,
                                 "want": list(want or [])})
    return exact, mset, total


def _multi_turn_with_agent(category, entry, data_dir):
    """One episode through the stateful agent: steps and a turn trace.

    The agent keeps the official mock APIs alive across the whole episode,
    executes what it plans, and sees the results, exactly like the official
    loop.  Holdout functions enter the catalogue at their turn; a turn whose
    request cannot be resolved yet stays pending for the turn that supplies
    the missing function or parameter.
    """
    from mt_default_agent import MTDefaultAgent

    funcs, holdout = _multi_turn_functions(entry, data_dir)
    agent = MTDefaultAgent(entry, category, funcs, holdout)
    decoded_turns = []
    turn_marks = []
    for turn_idx in range(len(entry["question"])):
        if turn_idx in holdout:
            agent.add_functions(holdout[turn_idx])
            query = ""
        else:
            query = user_text({"question": [entry["question"][turn_idx]]})
        steps = agent.turn(query, injected=turn_idx in holdout)
        decoded_turns.append(steps)
        turn_marks.append({
            "turn": turn_idx,
            "steps": steps,
            "trace": agent.trace[-8:],
            "pending": [str(p)[:160] for p in agent.pending],
        })
    return decoded_turns, turn_marks


def run_multi_turn(category, entries, possible, data_dir, limit=0):
    import bfcl_run as _bf
    from bfcl_isolation import snapshot_mock_defaults, reset_mock_defaults
    snapshot_mock_defaults()
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
        multi_turn_checker)

    if limit:
        entries = entries[:limit]
    correct = 0
    errors = {}
    rows = []
    plan_on = _plan_on()
    agent_on = _mt_agent_on()
    turn_total = turn_exact = turn_multiset = 0
    decomposed = 0
    for idx, entry in enumerate(entries):
        reset_mock_defaults()
        decoded_turns, turn_marks = [], []
        try:
            if agent_on:
                decoded_turns, turn_marks = _multi_turn_with_agent(
                    category, entry, data_dir)
            else:
                funcs, holdout = _multi_turn_functions(entry, data_dir)
                specs = _bf._instance_specs(funcs)
                by_name = {k: v for k, v in specs.items()}
                controls = {}
                decoded_turns = []
                turn_marks = []
                for turn_idx, _messages in enumerate(entry["question"]):
                    available = set(by_name)
                    for t in range(turn_idx + 1):
                        available.update(f["name"] for f in holdout.get(t, []))
                    available = tuple(sorted(n for n in available
                                             if n in by_name))
                    if available not in controls:
                        controls[available] = _bf.tool_ctl.ToolCtl(
                            user="bfcl-official",
                            data=os.path.join(WORK, "instances", category,
                                              "%d_%d" % (idx, len(controls))),
                            registry={"tools": [by_name[n][0]
                                                for n in available]})
                    ctl = controls[available]
                    if turn_idx in holdout:
                        query = DEFAULT_USER_PROMPT_FOR_ADDITIONAL_FUNCTION_FC
                    else:
                        query = user_text(
                            {"question": [entry["question"][turn_idx]]})
                    result = ctl.handle(query)
                    raw_calls = calls_from_result(result, specs)
                    owners = []
                    if plan_on and not raw_calls:
                        # A compound turn that routed nothing is decomposed
                        # along capability boundaries; each matching clause
                        # is tried.
                        raw_calls, owners = _decomposed_calls(
                            ctl, query, specs, available)
                        decomposed += 1 if raw_calls else 0
                    step = [format_call(name, call_args)
                            for call in raw_calls
                            for name, call_args in call.items()]
                    decoded_turns.append([step] if step else [])
                    turn_marks.append({"turn": turn_idx, "owners": owners,
                                       "got": step})
            ex, ms, tot = score_turns(
                decoded_turns, possible.get(entry["id"]) or [], turn_marks)
            turn_exact += ex
            turn_multiset += ms
            turn_total += tot
            check = multi_turn_checker(
                decoded_turns, possible.get(entry["id"], []), entry,
                category, MODEL_NAME)
            ok = bool(check.get("valid"))
            error_type = "" if ok else (check.get("error_type") or "invalid")
        except Exception as exc:  # one broken episode is a failed episode
            ok = False
            decoded_turns = []
            error_type = "adapter_error:%s" % type(exc).__name__
            print("ADAPTER-ERROR [%s] %s: %s"
                  % (entry.get("id"), type(exc).__name__, str(exc)[:300]))
        correct += 1 if ok else 0
        if not ok:
            errors[error_type] = errors.get(error_type, 0) + 1
        rows.append({"id": entry["id"], "valid": ok,
                     "error_type": error_type,
                     "calls": decoded_turns,
                     "turn_marks": (turn_marks
                                    if ok or plan_on or agent_on else [])})
    return {"category": category,
            "accuracy": correct / max(1, len(entries)),
            "correct_count": correct, "total_count": len(entries),
            "turn_exact": turn_exact, "turn_multiset": turn_multiset,
            "turn_total": turn_total, "turns_decomposed": decomposed,
            "error_types": dict(sorted(errors.items(),
                                       key=lambda kv: -kv[1])),
            "rows": rows}


# -- official overall --------------------------------------------------------
def _entry(score):
    """One accuracy entry; an already-averaged number is accepted too."""
    if isinstance(score, (int, float)):
        return {"accuracy": float(score), "total_count": 0,
                "display_accuracy": float(score)}
    if not score:
        return {"accuracy": 0.0, "total_count": 0, "display_accuracy": "N/A"}
    return {"accuracy": score["accuracy"],
            "total_count": score["total_count"],
            "display_accuracy": score["accuracy"]}


def _unweighted(items):
    """Official calculate_unweighted_accuracy: plain mean, missing = 0."""
    total = sum(_entry(i)["accuracy"] for i in items)
    return total / max(1, len(items))


def _weighted(items):
    """Official calculate_weighted_accuracy: count-weighted mean."""
    count = sum(_entry(i)["total_count"] for i in items)
    if not count:
        return 0.0
    return sum(_entry(i)["accuracy"] * _entry(i)["total_count"]
               for i in items) / count


def aggregate(scores):
    """The official v3 section and overall accuracies from category scores."""
    simple = _unweighted([scores.get("simple"), scores.get("java"),
                          scores.get("javascript")])
    non_live = _unweighted([simple, scores.get("multiple"),
                            scores.get("parallel"),
                            scores.get("parallel_multiple"),
                            scores.get("irrelevance")])
    live = _weighted([scores.get(c) for c in LIVE])
    multi = _unweighted([scores.get(c) for c in MULTI_TURN])
    overall = _unweighted([non_live, live, multi])
    return {
        "simple_ast_non_live": simple,
        "non_live": non_live,
        "live": live,
        "multi_turn": multi,
        "overall": overall,
    }


# -- main --------------------------------------------------------------------
def _selected_categories():
    raw = (os.environ.get("BFCL_OFFICIAL_CATEGORIES") or "").replace(",", " ")
    wanted = raw.split()
    if not wanted:
        return list(ALL_CATEGORIES)
    unknown = [c for c in wanted if c not in ALL_CATEGORIES]
    if unknown:
        raise SystemExit("unknown BFCL category: %s" % ", ".join(unknown))
    return wanted
