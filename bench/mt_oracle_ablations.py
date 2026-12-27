#!/usr/bin/env python3
"""Oracle ablations for MT diagnosis (diagnostic only; never used by the agent).

Runs on a fixed stratified dev split (every 8th row starting at index 3):
  A1 gold ordered methods + current argument binder
  A2 gold methods as an unordered set + current binding + replay ordering
  A3 candidate recall@k per turn from the legacy method ranker
  A4 oracle-derived gold clause roles on 50 episodes

No production path reads this file or its labels.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tool_system"))
sys.path.insert(0, ROOT)

import bfcl_v4_official as V4  # noqa: E402

V4.V3._prepare_bfcl()
V4.install_v4_checker_shims()
V4.V3._setup_work()
from bfcl_isolation import snapshot_mock_defaults as _snapshot_mock_defaults
_snapshot_mock_defaults()

from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (  # noqa: E402
    multi_turn_checker,
)
from bfcl_mt_agent import (  # noqa: E402
    Env, Ref, TurnState, _title_spans, quoted_literals,
    split_clauses, split_conjunctions, _merge_fragments,
    merge_argument_clauses, is_statement, _looks_like_chatter,
)
from mt_default_agent import MTDefaultAgent as MultiTurnAgent  # noqa: E402
from bfcl_runner import (  # noqa: E402
    MODEL_NAME, _multi_turn_functions, user_text,
)


class _ClauseNode:
    def __init__(self, text):
        self.text = text


class _ClauseGraph:
    def __init__(self, nodes):
        self.nodes = nodes


def build_intent_graph(agent, query):
    """Production clause segmentation for the diagnostic ablation."""
    clauses = []
    for clause in split_clauses(str(query or "")):
        clauses.extend(split_conjunctions(clause))
    clauses = _merge_fragments(clauses)
    clauses = merge_argument_clauses(agent, clauses)
    return _ClauseGraph([_ClauseNode(c) for c in clauses
                         if isinstance(c, str)])

CATEGORIES = [
    "multi_turn_base", "multi_turn_miss_func",
    "multi_turn_miss_param", "multi_turn_long_context",
]
DATA = os.environ.get("BFCL_OFFICIAL_DATA", "")


def load_entries():
    entries, possible = {}, {}
    for cat in CATEGORIES:
        path = os.path.join(DATA, "BFCL_v4_%s.json" % cat)
        entries[cat] = [json.loads(line) for line in open(path)]
        ppath = os.path.join(DATA, "possible_answer",
                             "BFCL_v4_%s.json" % cat)
        possible[cat] = {}
        for line in open(ppath):
            row = json.loads(line)
            possible[cat][row["id"]] = row["ground_truth"]
    return entries, possible


def dev_rows(entries, possible, step=8, offset=3):
    rows = []
    for cat in CATEGORIES:
        for idx, entry in enumerate(entries[cat]):
            if idx % step == offset:
                rows.append((cat, entry, possible[cat].get(entry["id"], [])))
    return rows


def call_name(text):
    m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", str(text or ""))
    return m.group(1) if m else ""


def method_names(calls):
    return [n for n in (call_name(c) for c in calls) if n]


def norm_call(text):
    # Remove whitespace outside quoted strings for call-shape comparison.
    return re.sub(r"\s+(?=(?:[^'\"]|'[^']*'|\"[^\"]*\")*$)", "", str(text or ""))


def start_diag_turn(agent, text):
    agent.turn_no += 1
    agent.turn_text = text
    agent.turn_literals = []
    agent.turn_entities = []
    agent.trace = []
    prev = agent.state
    state = TurnState(
        turn=agent.turn_no, text=text, offered=list(agent.catalogue),
        pending_before=list(agent.pending), cwd=prev.cwd,
        open_files=list(prev.open_files), last_result=dict(prev.last_result),
        missing={k: list(v) for k, v in (prev.missing or {}).items()},
        pending_method=prev.pending_method, method=prev.method,
        places=list(prev.places),
    )
    agent.prev_state = prev
    agent.state = state
    if hasattr(agent, "values"):
        try:
            agent.values.record_environment(agent, agent.turn_no)
        except Exception:
            pass
    agent.turn_literals.extend(quoted_literals(text))
    agent.turn_entities.extend(_title_spans(text))
    agent.turn_literals.extend(agent._state_literals(text))
    return state


def bind_gold(agent, name, text):
    """Gold method name -> the binder's full plan up to that call.

    Helpers the binder adds to resolve the target (symbol lookup, auth, cd)
    are part of the argument binder and stay in the plan, exactly as the
    normal turn loop would execute them.
    """
    method = agent.method(name)
    if method is None:
        return None, "method_unavailable"
    try:
        plan = agent._plan_with_method(method, text)
    except Exception as exc:
        return None, "plan_error:%s" % type(exc).__name__
    if isinstance(plan, list):
        hits = [i for i, call in enumerate(plan)
                if getattr(call, "name", None) == name]
        if not hits:
            return None, "no_call_for_method"
        return plan[:hits[-1] + 1], "ok"
    return None, "unresolved:%s" % getattr(plan, "reason", "unknown")


def materialize_plan(agent, calls):
    out, results = [], []
    for call in calls:
        try:
            call = agent._resolve_call(call, results)
        except Exception:
            continue
        out.append(call)
        try:
            results, _digest = agent.replay(out)
        except Exception:
            break
    return out


def execute_call(agent, call):
    try:
        text = call.render()
    except Exception:
        return None
    try:
        result = agent.env.execute([text])[0]
    except Exception:
        return None
    try:
        agent._note_execution(call, result)
        agent._refresh_state(agent.state)
    except Exception:
        pass
    return text, result


def enforce_episode(agent, entry, category, possible, mode, status_counts):
    funcs, holdout = _multi_turn_functions(entry, DATA)
    # Separate instance namespace so ground-truth state cannot alias the model.
    gt_env = Env(entry, category,
                 model_name="mt_gt_%s" % entry["id"].replace("-", "_"))
    decoded = []
    per_turn_state = 0
    per_turn_calls = 0
    total_turns = 0
    last_nonempty = ""
    for turn_idx in range(len(entry["question"])):
        if turn_idx in holdout:
            agent.add_functions(holdout[turn_idx])
            query = ""
        else:
            query = user_text({"question": [entry["question"][turn_idx]]})
        if query.strip():
            last_nonempty = query
        # Oracle methods are supplied with the last available request text
        # so this ablation isolates binding, not missing input.
        text = query if query.strip() else last_nonempty
        start_diag_turn(agent, text)
        gold = possible if isinstance(possible, list) else possible.get(entry["id"], [])
        gold_turn = gold[turn_idx] if turn_idx < len(gold) else []
        names = method_names(gold_turn)
        step = []
        executed_turn = {}
        if mode == "ordered":
            for name in names:
                plan_calls, status = bind_gold(agent, name, text)
                status_counts[status] += 1
                if not plan_calls:
                    continue
                results = []
                for call in plan_calls:
                    try:
                        call = agent._resolve_call(call, results)
                    except Exception:
                        break
                    try:
                        rendered = call.render()
                    except Exception:
                        break
                    if rendered in executed_turn:
                        results.append(executed_turn[rendered])
                        continue
                    executed = execute_call(agent, call)
                    if executed is None:
                        break
                    rendered, result = executed
                    executed_turn[rendered] = result
                    results.append(result)
                    step.append(rendered)
        else:
            materialized = []
            for name in sorted(names):
                plan_calls, status = bind_gold(agent, name, text)
                status_counts[status] += 1
                if plan_calls:
                    materialized.extend(materialize_plan(agent, plan_calls))
            # Remove exact duplicate calls before ordering (same rule as the
            # normal turn loop).
            seen, calls = set(), []
            for call in materialized:
                try:
                    rendered = call.render()
                except Exception:
                    continue
                if rendered in seen:
                    continue
                seen.add(rendered)
                calls.append(call)
            if calls:
                ordered = calls
                status_counts["repair_original_or_none"] += 1
                for call in ordered:
                    executed = execute_call(agent, call)
                    if executed is not None:
                        step.append(executed[0])
        decoded.append([step] if step else [])
        # Ground-truth env advances for state comparison.
        for gt_call in gold_turn:
            try:
                gt_env.execute([gt_call])
            except Exception:
                pass
        total_turns += 1
        per_turn_calls += int([norm_call(x) for x in step]
                              == [norm_call(x) for x in gold_turn])
        try:
            per_turn_state += int(
                agent._state_digest(agent.env.instances)
                == agent._state_digest(gt_env.instances))
        except Exception:
            pass
    try:
        gold_all = (possible if isinstance(possible, list)
                    else possible.get(entry["id"], []))
        check = multi_turn_checker(decoded, gold_all,
                                   entry, category, MODEL_NAME)
        valid = bool(check.get("valid"))
        error = "" if valid else (check.get("error_type") or "invalid")
    except Exception as exc:
        valid, error = False, "adapter_error:%s" % type(exc).__name__
    return {
        "valid": valid, "error_type": error,
        "per_turn_exact_state": per_turn_state,
        "per_turn_exact_calls": per_turn_calls,
        "turns": total_turns, "decoded": decoded,
    }


def ablation_accuracy(rows, mode):
    correct = 0
    errs = Counter()
    per = Counter()
    status = Counter()
    by_cat = defaultdict(lambda: [0, 0])
    for cat, entry, possible in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        agent = MultiTurnAgent(entry, cat, funcs, holdout)
        res = enforce_episode(agent, entry, cat, possible, mode, status)
        by_cat[cat][1] += 1
        if res["valid"]:
            correct += 1
            by_cat[cat][0] += 1
        else:
            errs[res["error_type"]] += 1
        for key in ("per_turn_exact_state", "per_turn_exact_calls", "turns"):
            per[key] += res[key]
    return {
        "mode": mode, "episodes": len(rows), "correct": correct,
        "accuracy": correct / max(1, len(rows)),
        "by_category": {k: {"correct": v[0], "total": v[1]}
                        for k, v in by_cat.items()},
        "error_types": dict(errs),
        "per_turn": {
            "exact_calls": per["per_turn_exact_calls"],
            "exact_state": per["per_turn_exact_state"],
            "total": per["turns"],
            "exact_calls_rate": per["per_turn_exact_calls"] / max(1, per["turns"]),
            "exact_state_rate": per["per_turn_exact_state"] / max(1, per["turns"]),
        },
        "binding_status": dict(status),
    }


def candidate_recall(rows):
    ks = (1, 2, 3, 4, 6)
    occurrence = {k: [0, 0] for k in ks}
    turn_all = {k: [0, 0] for k in ks}
    by_cat = {cat: {k: [0, 0] for k in ks} for cat in CATEGORIES}
    details = []
    for cat, entry, possible in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        agent = MultiTurnAgent(entry, cat, funcs, holdout)
        last_text = ""
        for turn_idx in range(len(entry["question"])):
            if turn_idx in holdout:
                agent.add_functions(holdout[turn_idx])
                query = ""
            else:
                query = user_text({"question": [entry["question"][turn_idx]]})
            if query.strip():
                last_text = query
            text = query if query.strip() else last_text
            clauses = []
            for clause in split_clauses(text):
                clauses.extend(split_conjunctions(clause))
            clauses = _merge_fragments(clauses)
            clauses.extend(str(p.text) for p in agent.pending
                           if hasattr(p, "text"))
            top_by_clause = []
            agent.turn_text = text
            for clause in clauses:
                try:
                    agent.match_method(clause)
                    top_by_clause.append(list(agent.last_ranked))
                except Exception:
                    pass
            gold_turns = (possible if isinstance(possible, list)
                          else possible.get(entry["id"], []))
            gold = method_names(gold_turns[turn_idx]
                                if turn_idx < len(gold_turns) else [])
            if gold:
                for k in ks:
                    union = set()
                    for ranked in top_by_clause:
                        union.update(name for _score, name in ranked[:k])
                    present = sum(1 for name in gold if name in union)
                    occurrence[k][0] += present
                    occurrence[k][1] += len(gold)
                    turn_all[k][0] += int(present == len(gold))
                    turn_all[k][1] += 1
                    by_cat[cat][k][0] += int(present == len(gold))
                    by_cat[cat][k][1] += 1
                if not all(name in {n for r in top_by_clause for _s, n in r[:6]}
                           for name in gold):
                    details.append({
                        "id": entry["id"], "turn": turn_idx,
                        "gold": gold,
                        "proposed": [n for r in top_by_clause for _s, n in r[:6]],
                    })
            # advance real state/pending for next turn
            try:
                agent.turn(query, injected=turn_idx in holdout)
            except Exception:
                pass
    return {
        "k": list(ks),
        "occurrence_recall": {k: occurrence[k][0] / max(1, occurrence[k][1])
                              for k in ks},
        "turn_all_required_recall": {k: turn_all[k][0] / max(1, turn_all[k][1])
                                     for k in ks},
        "turn_counts": {k: turn_all[k][1] for k in ks},
        "by_category_turn_recall": {
            cat: {k: by_cat[cat][k][0] / max(1, by_cat[cat][k][1])
                  for k in ks} for cat in CATEGORIES},
        "miss_examples": details[:20],
        "miss_count": len(details),
    }


# -- oracle-derived clause roles -------------------------------------------
def arg_values(call_str):
    vals = set()
    for m in re.finditer(r"'([^']*)'|\"([^\"]*)\"|"
                         r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?|True|False)",
                         str(call_str)):
        v = m.group(1) if m.group(1) is not None else (
            m.group(2) if m.group(2) is not None else m.group(3))
        if v is not None and len(str(v)) >= 2:
            vals.add(str(v).lower())
    return vals


def param_names(call_str):
    return {m.group(1).lower() for m in re.finditer(
        r"([A-Za-z_][A-Za-z0-9_]*)\s*=", str(call_str))}


def role_label_clause(clause, gold_calls, available):
    """Oracle-derived role: action/pending/argument/context.

    Ground truth methods/args are aligned to the clause by lexical overlap.
    This is a diagnosis label, not a benchmark answer reader in the agent.
    """
    low = str(clause or "").lower()
    words = set(re.findall(r"[a-z0-9_]+", low))
    assigned = []
    # Find the best clause is done by the caller; here mark whether this
    # clause carries the method's evidence.
    for call in gold_calls:
        name = call_name(call)
        if not name:
            continue
        parts = {p.lower() for p in re.findall(
            r"[A-Za-z0-9_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
            .replace("_", " "))}
        overlap = len(words & parts)
        if name.lower() in low or overlap:
            assigned.append((overlap, name))
    if assigned:
        methods = [n for _o, n in assigned]
        if any(n in available for n in methods):
            return "action", methods
        return "pending", methods
    values = set()
    params = set()
    for call in gold_calls:
        values |= arg_values(call)
        params |= param_names(call)
    if any(v in low for v in values) or (words & params):
        return "argument", []
    return "context", []


def clause_roles(rows):
    rows = rows[:50]
    gold_counts = Counter()
    pred_counts = Counter()
    confusion = Counter()
    action_drop = 0
    false_action = 0
    pending_missed = 0
    episodes_with_role_err = 0
    total_clauses = 0
    details = []
    for cat, entry, possible in rows:
        funcs, holdout = _multi_turn_functions(entry, DATA)
        agent = MultiTurnAgent(entry, cat, funcs, holdout)
        ep_role_err = False
        for turn_idx in range(len(entry["question"])):
            if turn_idx in holdout:
                agent.add_functions(holdout[turn_idx])
                query = ""
            else:
                query = user_text({"question": [entry["question"][turn_idx]]})
            if not query.strip():
                continue
            gold_turns = (possible if isinstance(possible, list)
                          else possible.get(entry["id"], []))
            gold_calls = (gold_turns[turn_idx]
                          if turn_idx < len(gold_turns) else [])
            future_calls = [c for later in gold_turns[turn_idx + 1:]
                            for c in later]
            available = set(agent.catalogue)
            graph = build_intent_graph(agent, query)
            # Gold alignment over the same clause set the production
            # segmenter produces, so this measures role classification cost.
            # Assign each expected call to the best-overlap clause.
            assignments = defaultdict(list)
            for call in gold_calls:
                name = call_name(call)
                if not name:
                    continue
                parts = {p.lower() for p in re.findall(
                    r"[A-Za-z0-9_]+", re.sub(r"([a-z])([A-Z])", r"\1 \2",
                                             name).replace("_", " "))}
                best_idx, best_overlap = -1, 0
                for j, node in enumerate(graph.nodes):
                    words = set(re.findall(r"[a-z0-9_]+",
                                           str(node.text).lower()))
                    ov = len(words & parts)
                    if name.lower() in str(node.text).lower():
                        ov += 2
                    if ov > best_overlap:
                        best_idx, best_overlap = j, ov
                if best_idx >= 0:
                    assignments[best_idx].append(call)
            for j, node in enumerate(graph.nodes):
                gold, methods = "context", []
                calls_here = assignments.get(j, [])
                low = str(node.text).lower()
                words = set(re.findall(r"[a-z0-9_]+", low))
                if calls_here:
                    unique = sorted(set(method_names(calls_here)))
                    if any(m in available for m in unique):
                        gold = "action"
                    else:
                        gold = "pending"
                    methods = unique
                else:
                    # A clause can be pending because its method appears in
                    # a later turn's ground truth but is not offered yet.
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
                        gold = "pending"
                        methods = sorted(set(future_pending))
                    else:
                        vals = set()
                        params = set()
                        for call in gold_calls:
                            vals |= arg_values(call)
                            params |= param_names(call)
                        if any(v in low for v in vals) or (words & params):
                            gold = "argument"
                try:
                    agent.turn_text = query
                    if is_statement(node.text) or _looks_like_chatter(node.text):
                        pred = "context"
                    else:
                        pred = ("action" if agent.match_method(node.text)
                                is not None else "context")
                except Exception:
                    pred = "context"
                gold_counts[gold] += 1
                pred_counts[pred] += 1
                confusion[(gold, pred)] += 1
                total_clauses += 1
                err = ((gold == "action" and pred != "action") or
                       (gold in ("context", "argument") and pred == "action") or
                       (gold == "pending" and pred != "action"))
                if err:
                    ep_role_err = True
                if gold == "action" and pred != "action":
                    action_drop += 1
                if gold in ("context", "argument") and pred == "action":
                    false_action += 1
                if gold == "pending" and pred != "action":
                    pending_missed += 1
            try:
                agent.turn(query, injected=turn_idx in holdout)
            except Exception:
                pass
        if ep_role_err:
            episodes_with_role_err += 1
        # store a few examples
        if len(details) < 20:
            details.append({"id": entry["id"], "episode_role_error": ep_role_err})
    return {
        "episodes": len(rows), "clauses": total_clauses,
        "gold_role_counts": dict(gold_counts),
        "pred_role_counts": dict(pred_counts),
        "confusion_gold_pred": {
            "%s->%s" % (g, p): n for (g, p), n in sorted(confusion.items())},
        "action_clauses_missed_as_nonaction": action_drop,
        "nonaction_clauses_flagged_action": false_action,
        "pending_clauses_not_flagged": pending_missed,
        "episodes_with_at_least_one_role_error": episodes_with_role_err,
        "examples": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/agent-work/tmp/mt_oracle_ablations.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if not DATA:
        raise SystemExit("set BFCL_OFFICIAL_DATA")
    entries, possible = load_entries()
    rows = dev_rows(entries, possible)
    if args.limit:
        rows = rows[:args.limit]
    out = {"dev_split": {
        "rule": "index % 8 == 3, 25 rows per category",
        "episodes": len(rows), "categories": CATEGORIES,
    }}
    out["ablation_1_gold_ordered"] = ablation_accuracy(rows, "ordered")
    print("A1", out["ablation_1_gold_ordered"]["correct"],
          "/", out["ablation_1_gold_ordered"]["episodes"])
    out["ablation_2_gold_unordered"] = ablation_accuracy(rows, "unordered")
    print("A2", out["ablation_2_gold_unordered"]["correct"],
          "/", out["ablation_2_gold_unordered"]["episodes"])
    out["ablation_3_candidate_recall"] = candidate_recall(rows)
    print("A3 done")
    out["ablation_4_clause_roles"] = clause_roles(rows[:50])
    print("A4 clauses", out["ablation_4_clause_roles"]["clauses"])
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)
    print("WROTE", args.out)
    # brief console summary
    for key in ("ablation_1_gold_ordered", "ablation_2_gold_unordered"):
        d = out[key]
        print(key, d["correct"], "/", d["episodes"],
              "acc=%.3f" % d["accuracy"],
              "turn_state=%.3f" % d["per_turn"]["exact_state_rate"],
              "turn_calls=%.3f" % d["per_turn"]["exact_calls_rate"])
    r = out["ablation_3_candidate_recall"]
    print("recall occurrence", {k: round(v, 3)
                                for k, v in r["occurrence_recall"].items()})
    print("recall all-required", {k: round(v, 3)
                                  for k, v in r["turn_all_required_recall"].items()})
    c = out["ablation_4_clause_roles"]
    print("clause roles", c["gold_role_counts"], c["confusion_gold_pred"])


if __name__ == "__main__":
    main()
