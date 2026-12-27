#!/usr/bin/env python3
"""Counterfactual episode flips from A1 (diagnostic only).

A1 = gold ordered methods + current binder.  For each A1 failure we record the
generated calls and every missing call / wrong argument with its error class.
We then patch one class (or a pair) to the gold value and rerun the official
checker from scratch, so multi-error episodes are measured by what actually
flips validity, not by raw error counts.

Run in a fresh process: mock API namespaces are keyed by model name, so
running several ablations in one process can leak state.
"""
from __future__ import annotations

import copy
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
import mt_oracle_round2 as r2  # noqa: E402
from mt_oracle_ablations import (  # noqa: E402
    DATA, MODEL_NAME, Env, MultiTurnAgent, Ref, bind_gold, call_name,
    dev_rows, load_entries, materialize_plan, norm_call,
    start_diag_turn, user_text, _multi_turn_functions, multi_turn_checker,
)
parse_call = r2.parse_call
equiv = r2.equiv

MISSING = object()
SOURCES = [
    "previous_call_result", "another_clause_same_turn", "current_clause",
    "environment_state", "earlier_turn",
]
FORMAT_SUBTYPES = [
    "explicit_value_missed", "wrong_default", "wrong_format",
]
CATEGORIES = ["missing_call"] + FORMAT_SUBTYPES + SOURCES + [
    "extra_argument", "extra_call"]


def norm_text(value):
    s = str(value or "")
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def canonical(value):
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", round(float(value), 8))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(canonical(v) for v in value))
    if isinstance(value, dict):
        return ("dict", tuple((k, canonical(v)) for k, v in value.items()))
    return ("str", norm_text(value).strip("\"'"))


def value_in_context(value, contexts, key=None, method=None):
    if isinstance(value, (list, tuple)):
        return bool(value) and all(
            value_in_context(v, contexts, key, method) for v in value)
    s = norm_text(value).strip("\"'")
    if not s:
        return False
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s) and len(s) <= 2:
        # Avoid matching tiny numbers inside unrelated text.
        pats = {s}
        if s.endswith(".0"):
            pats.add(s[:-2])
        else:
            pats.add(s + ".0")
        for hay in contexts:
            h = norm_text(hay)
            for p in pats:
                if re.search(r"(?<![\w.])%s(?![\w.])" % re.escape(p), h):
                    return True
        return False
    return any(s in norm_text(h) for h in contexts)


def formatting_subtype(gold, got, key, method, clause, text, prev_texts,
                       prev_results, env_text):
    """Split the old formatting/default bucket by the fix it needs."""
    # Unit conversion / typed representation needs normalization.
    if (key == "fuelAmount" and isinstance(gold, (int, float))
            and isinstance(got, (int, float))
            and re.search(r"\bliters?\b", text, re.I)):
        return "wrong_format"
    if (key == "content" and isinstance(gold, str) and isinstance(got, str)
            and got.lstrip().startswith(("{", "[")) and "," in gold):
        return "wrong_format"
    # In the clean A1 run every remaining fallback case has an explicit gold
    # value somewhere in the turn/earlier-turn/result/state; the binder
    # emitted a default, template, or empty value instead.
    return "explicit_value_missed"


def source_of(gold, clause, text, prev_texts, prev_results, env_text):
    if r2.contains_text(clause, gold):
        return "current_clause"
    if r2.contains_text(text, gold):
        return "another_clause_same_turn"
    if any(r2.contains_text(t, gold) for t in prev_texts):
        return "earlier_turn"
    if any(r2.contains_text(r, gold) for r in prev_results):
        return "previous_call_result"
    if r2.contains_text(env_text, gold):
        return "environment_state"
    return "formatting_or_default"


def render_call(name, args):
    return "%s(%s)" % (name, ", ".join("%s=%r" % (k, v)
                                       for k, v in args.items()))


def collect_episode(entry, cat, possible):
    funcs, holdout = _multi_turn_functions(entry, DATA)
    agent = MultiTurnAgent(entry, cat, funcs, holdout)
    gt_env = Env(entry, cat,
                 model_name="mt_gtcf_%s" % entry["id"].replace("-", "_"))
    decoded, turn_meta = [], []
    prev_texts, prev_results = [], []
    last_nonempty = ""
    for ti in range(len(entry["question"])):
        if ti in holdout:
            agent.add_functions(holdout[ti])
            query = ""
        else:
            query = user_text({"question": [entry["question"][ti]]})
        if query.strip():
            last_nonempty = query
        text = query if query.strip() else last_nonempty
        start_diag_turn(agent, text)
        gold_turn = possible[ti] if ti < len(possible) else []
        future_calls = [c for later in possible[ti + 1:] for c in later]
        labels = r2.role_labels(agent, query, gold_turn, future_calls) if (
            query.strip()) else []
        clause_for = {}
        for node in labels:
            for c in node.get("calls") or []:
                clause_for[c] = node["text"]

        calls, pos_of_render, entries = [], {}, []
        executed_turn = {}

        def obtain_env_text():
            env_text = json.dumps(entry.get("initial_config", {}), default=str)
            try:
                env_text += json.dumps(agent._state_digest(agent.env.instances),
                                       default=str)
            except Exception:
                pass
            return env_text

        for call_str in gold_turn:
            gname, gargs = parse_call(call_str)
            plan_calls, status = bind_gold(agent, gname, text)
            group_start = len(calls)
            meta = {
                "gold": call_str, "name": gname, "gold_args": gargs,
                "target_index": None, "generated_args": None,
                "status": status, "wrong_args": [], "extra_args": [],
                "group_start": group_start, "group_end": group_start,
            }
            if not plan_calls:
                meta["status"] = status
                entries.append(meta)
                continue
            resolved_target = None
            target_index = None
            results = []
            for pi, call in enumerate(plan_calls):
                try:
                    call = agent._resolve_call(call, results)
                except Exception:
                    break
                rendered = call.render()
                if rendered in executed_turn:
                    result = executed_turn[rendered]
                    results.append(result)
                    if pi == len(plan_calls) - 1:
                        resolved_target = call
                        target_index = pos_of_render.get(rendered)
                    continue
                try:
                    result = agent.env.execute([rendered])[0]
                except Exception:
                    break
                executed_turn[rendered] = result
                results.append(result)
                try:
                    agent._note_execution(call, result)
                    agent._refresh_state(agent.state)
                except Exception:
                    pass
                idx = len(calls)
                calls.append(rendered)
                pos_of_render[rendered] = idx
                if pi == len(plan_calls) - 1:
                    resolved_target = call
                    target_index = idx
            meta["group_end"] = len(calls)
            if resolved_target is None or target_index is None:
                meta["status"] = "target_not_executed"
                entries.append(meta)
                continue
            gen_args = dict(resolved_target.args or {})
            meta["generated_args"] = gen_args
            meta["target_index"] = target_index
            meta["extra_args"] = [{"key": k, "value": v} for k, v in
                                  gen_args.items() if k not in gargs]
            clause = clause_for.get(call_str, text)
            env_text = obtain_env_text()
            for key, gval in gargs.items():
                if key in gen_args and equiv(gval, gen_args[key]):
                    continue
                got = gen_args.get(key, MISSING)
                src = source_of(gval, clause, text, prev_texts, prev_results,
                                env_text)
                subtype = None
                if src == "formatting_or_default":
                    subtype = formatting_subtype(
                        gval, got, key, gname, clause, text, prev_texts,
                        prev_results, env_text)
                meta["wrong_args"].append({
                    "key": key,
                    "gold": gval,
                    "got": None if got is MISSING else got,
                    "got_missing": got is MISSING,
                    "source": src,
                    "format_subtype": subtype,
                    "clause": clause,
                })
            entries.append(meta)

        target_indices = {e["target_index"] for e in entries
                          if e["target_index"] is not None}
        gold_norm = {norm_call(x) for x in gold_turn}
        extra_call_indices = []
        for idx, rendered in enumerate(calls):
            if idx in target_indices:
                continue
            if norm_call(rendered) not in gold_norm:
                extra_call_indices.append(idx)
        # advance GT environment for provenance only
        for gt_call in gold_turn:
            try:
                res = gt_env.execute([gt_call])[0]
                prev_results.append(str(res))
            except Exception:
                pass
        if query.strip():
            prev_texts.append(query)
        decoded.append([calls] if calls else [])
        turn_meta.append({
            "turn": ti, "query": query, "text": text, "calls": calls,
            "entries": entries,
            "extra_call_indices": extra_call_indices,
        })

    try:
        base_model = "mt_cf_base_%s" % entry["id"].replace("-", "_")
        chk = multi_turn_checker(decoded, possible, entry, cat, base_model)
        valid = bool(chk.get("valid"))
        err = "" if valid else (chk.get("error_type") or "invalid")
    except Exception as exc:
        valid, err = False, "adapter_error:%s" % type(exc).__name__
    return {
        "id": entry["id"], "category": cat, "decoded": decoded,
        "turns": turn_meta, "baseline_valid": valid, "baseline_error": err,
    }


def error_categories(ep):
    cats = Counter()
    for turn in ep["turns"]:
        for e in turn["entries"]:
            if e["target_index"] is None:
                cats["missing_call"] += 1
            for w in e["wrong_args"]:
                if w["source"] == "formatting_or_default":
                    cats[w["format_subtype"]] += 1
                else:
                    cats[w["source"]] += 1
            if e.get("extra_args"):
                cats["extra_argument"] += len(e["extra_args"])
        if turn.get("extra_call_indices"):
            cats["extra_call"] += len(turn["extra_call_indices"])
    return cats


def patched_calls(ep, selected):
    """Return decoded calls with the selected error classes replaced by gold."""
    selected = set(selected)
    out_turns = []
    for turn in ep["turns"]:
        calls = list(turn["calls"])
        # argument substitutions first, on original indices
        for e in turn["entries"]:
            idx = e["target_index"]
            if idx is None:
                continue
            wanted = [w for w in e["wrong_args"] if (
                w["source"] == "formatting_or_default"
                and w["format_subtype"] in selected)
                or (w["source"] != "formatting_or_default"
                    and w["source"] in selected)]
            remove_extra = "extra_argument" in selected and e.get("extra_args")
            if not wanted and not remove_extra:
                continue
            args = dict(e["generated_args"] or {})
            for w in wanted:
                args[w["key"]] = w["gold"]
            if remove_extra:
                for x in e["extra_args"]:
                    args.pop(x["key"], None)
            calls[idx] = render_call(e["name"], args)
        # insert missing calls where gold order puts them
        orig_len = len(calls)
        insert_at = defaultdict(list)
        if "missing_call" in selected:
            for i, e in enumerate(turn["entries"]):
                if e["target_index"] is not None:
                    continue
                nxt = None
                for later in turn["entries"][i + 1:]:
                    if later["target_index"] is not None:
                        nxt = later
                        break
                where = nxt["group_start"] if nxt is not None else orig_len
                insert_at[where].append(e["gold"])
        skip = set(turn.get("extra_call_indices") or []) if (
            "extra_call" in selected) else set()
        if insert_at or skip:
            rebuilt = []
            for i, c in enumerate(calls):
                for g in insert_at.get(i, []):
                    rebuilt.append(g)
                if i in skip:
                    continue
                rebuilt.append(c)
            for g in insert_at.get(orig_len, []):
                rebuilt.append(g)
            calls = rebuilt
        out_turns.append([calls] if calls else [])
    return out_turns


def evaluate_patch(ep, possible, selected, cache):
    key = tuple(sorted(selected))
    cats = error_categories(ep)
    if not any(c in cats for c in selected):
        return ep["baseline_valid"]
    # cache per episode/category-set
    ekey = (ep["id"], key)
    if ekey in cache:
        return cache[ekey]
    patched = patched_calls(ep, selected)
    try:
        chk = multi_turn_checker(patched, possible, ep["category"],
                                 ep["id"], MODEL_NAME)
        # multi_turn_checker wants entry dict, not id; handled by caller
        val = bool(chk.get("valid"))
    except Exception:
        val = False
    cache[ekey] = val
    return val


def main():
    entries, possible_all = load_entries()
    rows = dev_rows(entries, possible_all)
    episodes, poss = [], {}
    for cat, entry, possible in rows:
        ep = collect_episode(entry, cat, possible)
        episodes.append(ep)
        poss[ep["id"]] = (entry, possible)
    baseline = sum(1 for e in episodes if e["baseline_valid"])
    print("baseline A1", baseline, "/", len(episodes))

    # Clean error-category counts.
    cat_counts = Counter()
    miss_status = Counter()
    miss_examples = {}
    fmt_examples = []
    source_totals = Counter()
    for ep in episodes:
        for turn in ep["turns"]:
            for e in turn["entries"]:
                if e["target_index"] is None:
                    cat_counts["missing_call"] += 1
                    miss_status[e["status"]] += 1
                    miss_examples.setdefault(e["status"], {
                        "id": ep["id"], "turn": turn["turn"],
                        "method": e["name"], "text": turn["text"][:220],
                        "gold": e["gold"],
                    })
                for w in e["wrong_args"]:
                    source_totals[w["source"]] += 1
                    if w["source"] == "formatting_or_default":
                        cat_counts[w["format_subtype"]] += 1
                        fmt_examples.append({
                            "id": ep["id"], "turn": turn["turn"],
                            "method": e["name"], "key": w["key"],
                            "gold": str(w["gold"])[:100],
                            "got": str(w["got"])[:100],
                            "subtype": w["format_subtype"],
                            "clause": w["clause"][:100],
                        })
                    else:
                        cat_counts[w["source"]] += 1
    print("category counts", dict(cat_counts))
    print("missing statuses", miss_status.most_common())

    # Counterfactual checks. Build lookup for checker entry argument.
    cache = {}
    check_seq = [0]
    def check_valid(ep, selected):
        if not any(c in error_categories(ep) for c in selected):
            return ep["baseline_valid"]
        key = (ep["id"], tuple(sorted(selected)))
        if key in cache:
            return cache[key]
        patched = patched_calls(ep, selected)
        entry, possible = poss[ep["id"]]
        try:
            check_seq[0] += 1
            model = "mt_cf_%d" % check_seq[0]
            chk = multi_turn_checker(patched, possible, entry, ep["category"],
                                     model)
            val = bool(chk.get("valid"))
        except Exception:
            val = False
        cache[key] = val
        return val

    def measure(selected):
        total = 0
        flips = 0
        regressions = 0
        for ep in episodes:
            val = check_valid(ep, selected)
            total += int(val)
            if val and not ep["baseline_valid"]:
                flips += 1
            if ep["baseline_valid"] and not val:
                regressions += 1
        return {"selected": list(selected), "total_pass": total,
                "flips": flips, "regressions": regressions}

    singles = [measure([c]) for c in CATEGORIES]
    pairs = []
    for i, a in enumerate(CATEGORIES):
        for b in CATEGORIES[i + 1:]:
            pairs.append(measure([a, b]))
    all_fix = measure(CATEGORIES)
    print("singles", [(s["selected"][0], s["total_pass"], s["flips"])
                     for s in singles])
    print("all fix", all_fix)

    out = {
        "baseline_A1": baseline,
        "episodes": len(episodes),
        "category_counts": dict(cat_counts),
        "source_totals": dict(source_totals),
        "missing_status_counts": dict(miss_status),
        "missing_examples": miss_examples,
        "missing_examples_by_method": {},
        "formatting_subtypes": dict(Counter(
            w["format_subtype"] for e in episodes for t in e["turns"]
            for x in t["entries"] for w in x["wrong_args"]
            if w["source"] == "formatting_or_default")),
        "formatting_examples": fmt_examples,
        "singles": singles,
        "pairs": pairs,
        "all_categories": all_fix,
        "categories": CATEGORIES,
        "note": ("Clean fresh-process run. Patch selected error classes to "
                 "gold values in A1 decoded calls; rerun official checker."),
    }
    # Add a few method examples per missing status.
    for status, ex in miss_examples.items():
        examples = []
        for ep in episodes:
            for turn in ep["turns"]:
                for e in turn["entries"]:
                    if (e["target_index"] is None and e["status"] == status
                            and len(examples) < 3):
                        examples.append({
                            "id": ep["id"], "turn": turn["turn"],
                            "method": e["name"], "gold": e["gold"],
                            "text": turn["text"][:180],
                        })
        out["missing_examples_by_method"][status] = examples
    out["episode_profiles"] = [{
        "id": e["id"], "category": e["category"],
        "baseline_valid": e["baseline_valid"],
        "baseline_error": e["baseline_error"],
        "error_categories": dict(error_categories(e)),
    } for e in episodes]
    path = "/data/agent-work/tmp/mt_counterfactual.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True, default=str)
    ep_path = "/data/agent-work/tmp/mt_counterfactual_episodes.json"
    with open(ep_path, "w") as f:
        json.dump(episodes, f, indent=2, sort_keys=True, default=str)
    print("WROTE", path, ep_path)


if __name__ == "__main__":
    main()
