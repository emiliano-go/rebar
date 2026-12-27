#!/usr/bin/env python3
"""Second-round MT oracle ablations (diagnostic only).

Checks the gold-call harness, then measures:
  R0 gold calls with gold args
  R1 gold clause roles + current selector/binder
  R2 gold clause roles + gold ordered methods
  R3 A1 with helpers removed
  R4 A1 wrong-argument source breakdown
  R5 role-label audit dump on a sample

Dev split: index % 8 == 3 (100 episodes, 25/category).
Held-out split: index % 8 == 7; never touched here.
"""
from __future__ import annotations

import ast
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)

import mt_oracle_ablations as base  # noqa: E402
from mt_oracle_ablations import (  # noqa: E402
    CATEGORIES, DATA, Env, MODEL_NAME, MultiTurnAgent, Ref, build_intent_graph,
    call_name, dev_rows, execute_call, load_entries, materialize_plan,
    method_names, norm_call, start_diag_turn, user_text, _multi_turn_functions,
    multi_turn_checker,
)
from bfcl_mt_agent import (  # noqa: E402
    _REQUEST_AUX, _VERB_FAMILY, is_statement, _looks_like_chatter,
    words as agent_words,
)


def parse_call(text):
    """Parse a rendered ground-truth call into (name, kwargs)."""
    try:
        expr = ast.parse(str(text).strip(), mode="eval").body
        func = expr.func if isinstance(expr, ast.Call) else None
        name = (func.id if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute)
                else "")
        kwargs = {}
        for kw in expr.keywords:
            try:
                kwargs[kw.arg] = ast.literal_eval(kw.value)
            except Exception:
                kwargs[kw.arg] = ast.unparse(kw.value)
        return name, kwargs
    except Exception:
        m = re.match(r"\s*([A-Za-z_]\w*)\s*\((.*)\)\s*$", str(text), re.S)
        return (m.group(1) if m else ""), {}


def contains_text(haystack, value):
    hay = str(haystack or "").lower()
    if not hay:
        return False
    if isinstance(value, (list, tuple)):
        parts = [str(x) for x in value]
        return bool(parts) and all(contains_text(hay, p) for p in parts)
    s = str(value).lower().strip("'\"")
    if not s:
        return False
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        variants = {s, s.replace(".0", "") if s.endswith(".0") else s + ".0"}
        return any(re.search(r"(?<![\w.])%s(?![\w.])" % re.escape(v), hay)
                   for v in variants)
    if s in {"true", "false", "none"}:
        return bool(re.search(r"\b%s\b" % s, hay))
    return s in hay


def equiv(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-6
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(equiv(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(equiv(a[k], b[k]) for k in a)
    return a == b


def role_labels(agent, query, gold_calls, future_calls):
    """Oracle-derived labels for the production clause set.

    Returns [{text, role, methods, calls}]. Role is action/argument/context/
    pending. This is the same derivation used for the first role report.
    """
    available = set(agent.catalogue)
    graph = build_intent_graph(agent, query) if str(query or "").strip() else None
    nodes = graph.nodes if graph is not None else []
    assignments = defaultdict(list)
    for call in gold_calls:
        name = call_name(call)
        if not name:
            continue
        parts = {p.lower() for p in re.findall(
            r"[A-Za-z0-9_]+",
            re.sub(r"([a-z])([A-Z])", r"\1 \2", name).replace("_", " "))}
        method = agent.method(name)
        desc_words = set()
        if method is not None:
            desc_words = {w.lower() for w in re.findall(
                r"[A-Za-z0-9_]+", str(getattr(method, "description", "")))}
        arg_vals = base.arg_values(call)
        arg_params = base.param_names(call)
        best_idx, best_score = (-1, -1) if nodes else (-1, -999999)
        for j, node in enumerate(nodes):
            text = str(node.text)
            low = text.lower()
            word_set = set(re.findall(r"[a-z0-9_]+", low))
            score = 0.0
            if name.lower() in low:
                score += 4.0
            score += 2.0 * len(word_set & parts)
            score += 0.5 * len(word_set & desc_words)
            score += 1.0 * sum(1 for v in arg_vals if contains_text(low, v))
            score += 1.0 * len(word_set & arg_params)
            # Actions belong to requests, not narrative reports/context.
            if is_statement(text) or _looks_like_chatter(text):
                score -= 8.0
            else:
                if _REQUEST_AUX.search(text) or text.strip().endswith("?"):
                    score += 4.0
                ws = agent_words(text)
                if ws and (ws[0] in _VERB_FAMILY or ws[0] in {
                        "please", "kindly", "directly", "now", "then"}):
                    score += 3.0
            if score > best_score:
                best_idx, best_score = j, score
        if best_idx >= 0:
            assignments[best_idx].append(call)
        else:
            # A turn with gold calls but no parsed clause is still an action
            # for the oracle; use a synthetic full-turn action node.
            nodes.append(type("Syn", (), {"text": str(query)})())
            assignments[len(nodes) - 1].append(call)
    out = []
    for j, node in enumerate(nodes):
        low = str(node.text).lower()
        words = set(re.findall(r"[a-z0-9_]+", low))
        calls_here = assignments.get(j, [])
        role, methods = "context", []
        if calls_here:
            unique = sorted(set(method_names(calls_here)))
            if any(m in available for m in unique):
                role = "action"
            else:
                role = "pending"
            methods = unique
        else:
            future_pending = []
            for call in future_calls:
                name = call_name(call)
                if not name or name in available:
                    continue
                parts = {p.lower() for p in re.findall(
                    r"[A-Za-z0-9_]+",
                    re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
                    .replace("_", " "))}
                if name.lower() in low or words & parts:
                    future_pending.append(name)
            if future_pending:
                role, methods = "pending", sorted(set(future_pending))
            else:
                vals, params = set(), set()
                for call in gold_calls:
                    vals |= base.arg_values(call)
                    params |= base.param_names(call)
                if any(v in low for v in vals) or (words & params):
                    role = "argument"
        out.append({"text": str(node.text), "role": role,
                    "methods": methods, "calls": calls_here})
    return out


def plan_calls_from_legacy(agent, text):
    plan = agent._plan(text)
    if not isinstance(plan, list) or not plan:
        return []
    if os.environ.get("REBAR_MT_GOAL", "0").strip() != "0":
        try:
            calls, _goal = agent._goal_plan_calls(text, plan)
            return list(calls or [])
        except Exception:
            pass
    return list(plan)


def execute_plan(agent, calls, executed_turn, step):
    """Execute a plan with ref resolution; append unique rendered calls."""
    results = []
    for call in calls:
        try:
            call = agent._resolve_call(call, results)
        except Exception:
            break
        try:
            text = call.render()
        except Exception:
            break
        if text in executed_turn:
            results.append(executed_turn[text])
            continue
        try:
            result = agent.env.execute([text])[0]
        except Exception:
            break
        executed_turn[text] = result
        results.append(result)
        agent._note_execution(call, result)
        agent._refresh_state(agent.state)
        step.append(text)
    return step


def masked_action_text(query, labels, node_index):
    """Full turn with other action clauses blanked, preserving clause order."""
    text = str(query or "")
    for j, other in enumerate(labels):
        if j != node_index and other.get("role") == "action":
            raw = str(other.get("text") or "")
            if raw:
                text = text.replace(raw, " ", 1)
    return text.strip()


def run_gold_role_episode(agent, entry, category, possible, mode, stats):
    funcs, holdout = _multi_turn_functions(entry, DATA)
    gt_env = Env(entry, category,
                 model_name="mt_gt2_%s" % entry["id"].replace("-", "_"))
    decoded, pending_goals = [], []
    last_nonempty = ""
    for turn_idx in range(len(entry["question"])):
        if turn_idx in holdout:
            agent.add_functions(holdout[turn_idx])
            query = ""
        else:
            query = user_text({"question": [entry["question"][turn_idx]]})
        if query.strip():
            last_nonempty = query
        start_diag_turn(agent, query if query.strip() else last_nonempty)
        gold_turns = possible if isinstance(possible, list) else []
        gold_turn = gold_turns[turn_idx] if turn_idx < len(gold_turns) else []
        future_calls = [c for later in gold_turns[turn_idx + 1:] for c in later]
        labels = role_labels(agent, query, gold_turn, future_calls)
        if query.strip():
            for node in labels:
                if node["role"] == "pending":
                    pending_goals.append(node["text"])
        step = []
        executed_turn = {}
        action_nodes = [(j, n) for j, n in enumerate(labels)
                        if n["role"] == "action"]
        if mode == "current":
            for j, node in action_nodes:
                # Gold roles gate the action plans; argument/context clauses
                # remain in turn_text/turn_literals as binder context.
                calls = plan_calls_from_legacy(agent, node["text"])
                execute_plan(agent, calls, executed_turn, step)
            # Retry pending goals with current-turn context available.
            remaining = []
            for text in pending_goals:
                plan_text = (text + " " + query).strip()
                calls = plan_calls_from_legacy(agent, plan_text)
                if calls:
                    before = len(step)
                    execute_plan(agent, calls, executed_turn, step)
                    if len(step) == before:
                        remaining.append(text)
                else:
                    remaining.append(text)
            pending_goals = remaining
        else:
            # Gold methods in gold order; each is bound with its action clause
            # plus argument/context clauses in original turn order.
            call_node = {}
            for j, node in enumerate(labels):
                for c in node.get("calls") or []:
                    call_node[c] = j
            executed_gold = False
            bind_text = (query if query.strip()
                         else (pending_goals[0] if pending_goals
                               else last_nonempty))
            for call_str in gold_turn:
                name = call_name(call_str)
                j = call_node.get(call_str)
                if j is not None and labels[j]["role"] == "pending":
                    continue
                plan_calls, status = base.bind_gold(agent, name, bind_text)
                stats["binding:" + status] += 1
                if plan_calls:
                    execute_plan(agent, plan_calls, executed_turn, step)
                    executed_gold = True
            if not action_nodes and gold_turn and pending_goals and executed_gold:
                pending_goals.pop(0)
        decoded.append([step] if step else [])
        for gt_call in gold_turn:
            try:
                gt_env.execute([gt_call])
            except Exception:
                pass
    try:
        check = multi_turn_checker(decoded, possible, entry, category,
                                   MODEL_NAME)
        valid = bool(check.get("valid"))
        err = "" if valid else (check.get("error_type") or "invalid")
    except Exception as exc:
        valid, err = False, "adapter_error:%s" % type(exc).__name__
    return valid, err, decoded


def ablation_gold_roles(rows, mode):
    correct, errors = 0, Counter()
    stats = Counter()
    by_cat = defaultdict(lambda: [0, 0])
    for cat, entry, possible in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        agent = MultiTurnAgent(entry, cat, funcs, holdout)
        valid, err, _decoded = run_gold_role_episode(
            agent, entry, cat, possible, mode, stats)
        by_cat[cat][1] += 1
        if valid:
            correct += 1
            by_cat[cat][0] += 1
        else:
            errors[err] += 1
    return {"mode": mode, "correct": correct, "episodes": len(rows),
            "accuracy": correct / max(1, len(rows)),
            "by_category": {k: {"correct": v[0], "total": v[1]}
                            for k, v in by_cat.items()},
            "error_types": dict(errors), "stats": dict(stats)}


def gold_harness(rows):
    correct = 0
    errors = Counter()
    for cat, entry, possible in rows:
        decoded = [[[str(x) for x in turn]] if turn else []
                   for turn in possible]
        try:
            chk = multi_turn_checker(decoded, possible, entry, cat, MODEL_NAME)
            ok = bool(chk.get("valid"))
            err = "" if ok else (chk.get("error_type") or "invalid")
        except Exception as exc:
            ok, err = False, "adapter_error:%s" % type(exc).__name__
        correct += int(ok)
        if not ok:
            errors[err] += 1
    return {"correct": correct, "episodes": len(rows),
            "accuracy": correct / max(1, len(rows)),
            "error_types": dict(errors)}


def a1_no_helpers(rows):
    correct = 0
    errs = Counter()
    per_calls = per_state = per_total = 0
    status = Counter()
    for cat, entry, possible in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        agent = MultiTurnAgent(entry, cat, funcs, holdout)
        gt_env = Env(entry, cat,
                     model_name="mt_gtnh_%s" % entry["id"].replace("-", "_"))
        decoded = []
        last_nonempty = ""
        for turn_idx in range(len(entry["question"])):
            if turn_idx in holdout:
                agent.add_functions(holdout[turn_idx])
                query = ""
            else:
                query = user_text({"question": [entry["question"][turn_idx]]})
            if query.strip():
                last_nonempty = query
            text = query if query.strip() else last_nonempty
            start_diag_turn(agent, text)
            gold = possible[turn_idx] if turn_idx < len(possible) else []
            names = method_names(gold)
            step, executed_turn = [], {}
            for name in names:
                plan_calls, st = base.bind_gold(agent, name, text)
                if plan_calls:
                    target = plan_calls[-1]
                    if any(isinstance(v, Ref)
                           for v in (target.args or {}).values()):
                        status["helper_removed_ref"] += 1
                        continue
                    calls = [target]
                else:
                    status[st] += 1
                    continue
                status["ok_target_only"] += 1
                execute_plan(agent, calls, executed_turn, step)
            decoded.append([step] if step else [])
            for gt_call in gold:
                try:
                    gt_env.execute([gt_call])
                except Exception:
                    pass
            per_total += 1
            got = [c for s in [step] for c in s]
            per_calls += int([norm_call(x) for x in got]
                             == [norm_call(x) for x in gold])
            try:
                per_state += int(agent._state_digest(agent.env.instances)
                                 == agent._state_digest(gt_env.instances))
            except Exception:
                pass
        try:
            chk = multi_turn_checker(decoded, possible, entry, cat, MODEL_NAME)
            ok = bool(chk.get("valid"))
            err = "" if ok else (chk.get("error_type") or "invalid")
        except Exception as exc:
            ok, err = False, "adapter_error:%s" % type(exc).__name__
        correct += int(ok)
        if not ok:
            errs[err] += 1
    return {"correct": correct, "episodes": len(rows),
            "accuracy": correct / max(1, len(rows)), "error_types": dict(errs),
            "per_turn": {"exact_calls": per_calls, "exact_state": per_state,
                         "total": per_total,
                         "exact_calls_rate": per_calls / max(1, per_total),
                         "exact_state_rate": per_state / max(1, per_total)},
            "status": dict(status)}


def argument_sources(rows):
    """Run A1 ordered and tag each wrong gold argument by value provenance."""
    counts = Counter()
    examples = []
    missing_calls = 0
    extra_keys = 0
    arg_total = 0
    for cat, entry, possible in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        agent = MultiTurnAgent(entry, cat, funcs, holdout)
        gt_env = Env(entry, cat,
                     model_name="mt_gtargs_%s" % entry["id"].replace("-", "_"))
        prev_texts = []
        prev_results = []
        last_nonempty = ""
        for turn_idx in range(len(entry["question"])):
            if turn_idx in holdout:
                agent.add_functions(holdout[turn_idx])
                query = ""
            else:
                query = user_text({"question": [entry["question"][turn_idx]]})
            if query.strip():
                last_nonempty = query
            text = query if query.strip() else last_nonempty
            start_diag_turn(agent, text)
            gold_turn = possible[turn_idx] if turn_idx < len(possible) else []
            future_calls = [c for later in possible[turn_idx + 1:] for c in later]
            labels = role_labels(agent, query, gold_turn, future_calls)
            # Align each gold call to its action clause; fall back to full text.
            clause_for = {}
            for node in labels:
                for g in node.get("calls", []):
                    clause_for[g] = node["text"]
            for call_str in gold_turn:
                gname, gargs = parse_call(call_str)
                plan_calls, st = base.bind_gold(agent, gname, text)
                # materialize target through the binder plan
                resolved_target = None
                if plan_calls:
                    mat = materialize_plan(agent, plan_calls)
                    if mat:
                        resolved_target = mat[-1]
                    # execute to update state
                    executed_turn = {}
                    step = []
                    execute_plan(agent, plan_calls, executed_turn, step)
                if resolved_target is None or resolved_target.name != gname:
                    missing_calls += 1
                    continue
                current_clause = clause_for.get(call_str, text)
                gargs_dict = dict(resolved_target.args or {})
                for key, gval in gargs.items():
                    arg_total += 1
                    if key in gargs_dict and equiv(gval, gargs_dict[key]):
                        continue
                    wrong_val = gargs_dict.get(key, "<missing>")
                    if key in gargs_dict and equiv(gval, wrong_val):
                        src = "formatting_or_default"
                    elif contains_text(current_clause, gval):
                        src = "current_clause"
                    elif contains_text(text, gval):
                        src = "another_clause_same_turn"
                    elif any(contains_text(t, gval) for t in prev_texts):
                        src = "earlier_turn"
                    elif any(contains_text(r, gval) for r in prev_results):
                        src = "previous_call_result"
                    else:
                        env_text = json.dumps(entry.get("initial_config", {}),
                                              default=str)
                        try:
                            env_text += json.dumps(agent._state_digest(
                                agent.env.instances), default=str)
                        except Exception:
                            pass
                        if contains_text(env_text, gval):
                            src = "environment_state"
                        else:
                            src = "formatting_or_default"
                    counts[src] += 1
                    if len(examples) < 500:
                        examples.append({
                            "id": entry["id"], "turn": turn_idx,
                            "method": gname, "key": key,
                            "gold": str(gval), "got": str(wrong_val),
                            "source": src, "clause": current_clause[:100],
                        })
                for key in set(gargs_dict) - set(gargs):
                    if gargs_dict[key] not in (None, "", [], {}):
                        extra_keys += 1
            for gt_call in gold_turn:
                try:
                    res = gt_env.execute([gt_call])[0]
                    prev_results.append(str(res))
                except Exception:
                    pass
            if query.strip():
                prev_texts.append(query)
    return {"argument_values_checked": arg_total,
            "wrong_argument_count": sum(counts.values()),
            "source_counts": dict(counts),
            "missing_calls": missing_calls,
            "extra_argument_keys": extra_keys,
            "examples": examples}


def role_audit(rows, limit=30):
    """Dump a deterministic sample of derived role labels for hand-check."""
    rows = rows[:50]
    out = []
    seen = Counter()
    for cat, entry, possible in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        agent = MultiTurnAgent(entry, cat, funcs, holdout)
        for turn_idx in range(len(entry["question"])):
            if turn_idx in holdout:
                agent.add_functions(holdout[turn_idx])
                query = ""
            else:
                query = user_text({"question": [entry["question"][turn_idx]]})
            if not query.strip():
                continue
            gold_calls = possible[turn_idx] if turn_idx < len(possible) else []
            future = [c for later in possible[turn_idx + 1:] for c in later]
            labels = role_labels(agent, query, gold_calls, future)
            for node in labels:
                key = node["role"]
                if seen[key] < max(3, limit // 4):
                    seen[key] += 1
                    out.append({
                        "id": entry["id"], "category": cat,
                        "turn": turn_idx, "clause": node["text"],
                        "label": node["role"], "methods": node["methods"],
                        "gold_turn": gold_calls,
                    })
            try:
                agent.turn(query, injected=turn_idx in holdout)
            except Exception:
                pass
    return out


def main():
    entries, possible = load_entries()
    rows = dev_rows(entries, possible)
    out = {}
    out["gold_calls_gold_args"] = gold_harness(rows)
    print("R0 gold harness", out["gold_calls_gold_args"])
    out["R1_gold_roles_current"] = ablation_gold_roles(rows, "current")
    print("R1", out["R1_gold_roles_current"]["correct"])
    out["R2_gold_roles_gold_methods"] = ablation_gold_roles(rows, "gold")
    print("R2", out["R2_gold_roles_gold_methods"]["correct"])
    out["R3_A1_no_helpers"] = a1_no_helpers(rows)
    print("R3", out["R3_A1_no_helpers"]["correct"])
    out["R4_A1_arg_sources"] = argument_sources(rows)
    print("R4 sources", out["R4_A1_arg_sources"]["source_counts"])
    out["R5_role_audit"] = role_audit(rows, 40)
    print("R5 audit rows", len(out["R5_role_audit"]))
    out["splits"] = {
        "dev": "index % 8 == 3 (100 episodes; used here)",
        "held_out": "index % 8 == 7 (100 episodes; untouched)",
    }
    path = "/data/agent-work/tmp/mt_oracle_round2.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print("WROTE", path)


if __name__ == "__main__":
    main()
