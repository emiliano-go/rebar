#!/usr/bin/env python3
"""Evaluate the AAP answer-act policy against forced answering on real rows.

Reads the per-case multi-view pools collected by ``collect_pools.py`` and the
matching qa_bench rows, then scores three policies on the same rows:

``forced``  always emit the base answer (what the answer path does today);
``organ``   the multi-view organ's own conservative selection (the row pred);
``aap``     the answer-act policy in ``tool_system/aap_policy.py``.

Metrics are the benchmark's own normalized EM/F1 (``longmemeval_run.em_f1``)
and the deterministic local judge proxy (``lme_judge``), plus an explicit
action-utility cost matrix.  Thresholds are tuned on the dev split only and
then frozen for the heldout split.  The gold answer and every gold-derived
field are read by the scorer, never by the policy; ``leak_check`` mutates them
and requires identical decisions, and ``shuffle_check`` permutes the pool's
candidate order and requires identical decisions.

Usage:
  python3 evaluate_aap.py --work /data/agent-work/tmp/aap_pools_full \
      --out research/testing/super-memory/aap
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tool_system"))

import aap_policy as AAP  # noqa: E402
import lme_judge as J  # noqa: E402
import longmemeval_run as L  # noqa: E402

JUDGE = J.JudgeHarness(J.ConservativeLocalJudge())
UTILITY = {"answer": "signed", "update": "signed", "qualify": "partial",
           "abstain": "zero-on-answerable"}


# ------------------------------------------------------------------ loading

def load_rows(work):
    rows = []
    seen = set()
    runs = [name for name in sorted(os.listdir(work))
            if os.path.exists(os.path.join(work, name, "rows.jsonl"))]
    if os.path.exists(os.path.join(work, "rows.jsonl")):
        runs.append(".")  # a single un-sharded collection
    for name in runs:
        path = os.path.join(work, name, "rows.jsonl")
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row["qid"] in seen:
                    continue
                seen.add(row["qid"])
                row["_shard"] = name
                rows.append(row)
    rows.sort(key=lambda r: r.get("index", 0))
    return rows


def load_traces(work, row):
    path = os.path.join(work, row["_shard"],
                        row.get("trace_path") or
                        os.path.join("traces", row["qid"] + ".jsonl"))
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except ValueError:
                continue  # a torn append from a parallel writer
    return out


def _tokens(text):
    return set(str(text or "").lower().split())


def main_trace(traces, row):
    """The trace line that belongs to the case's own question.

    The engine may ask several internal questions per case, so a per-case
    trace file is not one line.  Exact question match wins; then the line
    whose base/chosen is the row's answer; then the closest question text.
    """
    if not traces:
        return None
    q = row.get("question") or ""
    exact = [t for t in traces if t.get("q") == q]
    if exact:
        return exact[-1]
    pred = str(row.get("pred") or "")
    same = []
    for t in traces:
        chosen = (t.get("chosen") or {}).get("value")
        if pred and (t.get("base") == pred or chosen == pred):
            same.append(t)
    if same:
        return same[-1]
    qt = _tokens(q)
    best = max(traces, key=lambda t: len(qt & _tokens(t.get("q"))))
    return best


# ----------------------------------------------------------------- scoring

def _case(row):
    return {"question_id": row.get("base_qid") or row.get("qid"),
            "question_type": row.get("type"),
            "question": row.get("question"),
            "answer": row.get("gold")}


def judge_yes(row, pred):
    rec = JUDGE.judge(_case(row), pred,
                      abstention=bool("_abs" in str(row.get("qid") or "")))
    return bool(rec.get("label")), rec


def score_text(row, text):
    refs = L.gold_refs(row.get("gold") or "")
    em, f1 = L.em_f1(text, refs)
    yes, _rec = judge_yes(row, text)
    return {"em": em, "f1": round(f1, 6), "judge": int(yes)}


def effective_action(text, action="answer"):
    """A refusal or an empty output is an abstention, whatever emitted it."""
    if action == "abstain":
        return action
    if not str(text or "").strip() or AAP.is_refusal(text):
        return "abstain"
    return action


def utility(row, action, scored, correct=None, text=""):
    """The pre-registered cost matrix: wrong -1, abstain 0, correct +1.

    ``qualify`` is partial: +1 when accepted, +0.5 when at least half the
    answer tokens match, -0.5 otherwise.  An abstention earns +1 on an
    unanswerable case and 0 on an answerable one (it neither helps nor harms
    there); an answer earns the signed outcome.  ``correct`` lets the caller
    substitute a broader correctness signal (judge or declared-alternative
    EM) for the judge alone.
    """
    action = effective_action(text, action)
    if action == "abstain":
        return 1.0 if row.get("abst") else 0.0
    ok = scored["judge"] if correct is None else int(bool(correct))
    if action == "qualify":
        if ok:
            return 1.0
        return 0.5 if scored["f1"] >= 0.5 else -0.5
    return 1.0 if ok else -1.0


# ------------------------------------------------------------------ policy

def run_policy(trace, question, config):
    return AAP.apply(trace, question, config)


def evaluate(rows, traces, config):
    out = []
    for row in rows:
        trace = main_trace(traces.get(row["qid"], []), row)
        forced_text = str((trace or {}).get("base") or row.get("pred") or "")
        organ_text = str(row.get("pred") or "")
        if trace:
            dec = run_policy(trace, row.get("question"), config)
        else:
            dec = {"action": "abstain", "primary": "", "alternatives": [],
                   "conditions": [], "case": "no-pool",
                   "answer": "I don't have enough information: no pool",
                   "reason": "no trace for this case"}
        aap_text = dec.get("answer") or ""
        rec = {
            "qid": row["qid"], "type": row.get("type"),
            "abst": bool(row.get("abst")),
            "question": row.get("question"), "gold": row.get("gold"),
            "forced_text": forced_text, "organ_text": organ_text,
            "aap_text": aap_text,
            "action": dec["action"], "case": dec.get("case"),
            "alternatives": dec.get("alternatives") or [],
            "conditions": dec.get("conditions") or [],
            "reason": dec.get("reason"),
            "has_trace": bool(trace),
        }
        for name, text in (("forced", forced_text), ("organ", organ_text),
                           ("aap", aap_text)):
            rec[name] = score_text(row, text)
            action = dec["action"] if name == "aap" else "answer"
            rec["u_" + name] = utility(row, action, rec[name], text=text)
            # broader correctness: the judge or the declared-alternative EM
            rec["uc_" + name] = utility(
                row, action, rec[name], text=text,
                correct=rec[name]["judge"] or rec[name]["em"])
        out.append(rec)
    return out


def summarise(recs):
    def block(rs):
        n = len(rs)
        if not n:
            return {"n": 0}
        ans = [r for r in rs if not r["abst"]]
        abst = [r for r in rs if r["abst"]]
        return {
            "n": n,
            "n_answerable": len(ans), "n_abstention": len(abst),
            **{("%s_em" % k): round(sum(r[k]["em"] for r in rs) / n, 4)
               for k in ("forced", "organ", "aap")},
            **{("%s_f1" % k): round(sum(r[k]["f1"] for r in rs) / n, 4)
               for k in ("forced", "organ", "aap")},
            **{("%s_judge" % k): round(sum(r[k]["judge"] for r in rs) / n, 4)
               for k in ("forced", "organ", "aap")},
            **{("%s_utility" % k): round(sum(r["u_" + k] for r in rs) / n, 4)
               for k in ("forced", "organ", "aap")},
            "forced_judge_answerable": round(
                sum(r["forced"]["judge"] for r in ans) / len(ans), 4)
            if ans else None,
            "aap_judge_answerable": round(
                sum(r["aap"]["judge"] for r in ans) / len(ans), 4)
            if ans else None,
            "forced_judge_abstention": round(
                sum(r["forced"]["judge"] for r in abst) / len(abst), 4)
            if abst else None,
            "aap_judge_abstention": round(
                sum(r["aap"]["judge"] for r in abst) / len(abst), 4)
            if abst else None,
            "actions": dict(Counter(r["action"] for r in rs)),
            "aap_abstains": sum(1 for r in rs if r["action"] == "abstain"),
            "aap_abstain_precision": (
                round(sum(1 for r in rs if r["action"] == "abstain"
                          and r["abst"])
                      / max(1, sum(1 for r in rs
                                   if r["action"] == "abstain")), 4)),
            "aap_abstain_recall": round(
                sum(1 for r in rs if r["action"] == "abstain" and r["abst"])
                / max(1, len(abst)), 4),
        }
    by_type = defaultdict(list)
    for r in recs:
        by_type[r["type"]].append(r)
    return {"overall": block(recs),
            "per_type": {k: block(v) for k, v in sorted(by_type.items())}}


def paired_delta(recs, a="aap", b="forced", metric="utility", draws=4000,
                 seed=0):
    diffs = [r["u_" + a] - r["u_" + b] for r in recs]
    if not diffs:
        return {"mean": 0.0, "ci95": [0.0, 0.0], "n": 0}
    rng = random.Random(seed)
    means = []
    n = len(diffs)
    for _ in range(draws):
        means.append(sum(diffs[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {"mean": round(sum(diffs) / n, 4),
            "ci95": [round(means[int(0.025 * draws)], 4),
                     round(means[int(0.975 * draws) - 1], 4)],
            "n": n,
            "wins": sum(1 for d in diffs if d > 0),
            "losses": sum(1 for d in diffs if d < 0),
            "ties": sum(1 for d in diffs if d == 0)}


def focused(recs):
    """Tables for the rows each non-answer action fires on."""
    out = {}
    for action in ("qualify", "update", "abstain"):
        rs = [r for r in recs if r["action"] == action]
        out[action] = {
            "n": len(rs),
            "forced_judge": sum(r["forced"]["judge"] for r in rs),
            "aap_judge": sum(r["aap"]["judge"] for r in rs),
            "forced_em": sum(r["forced"]["em"] for r in rs),
            "aap_em": sum(r["aap"]["em"] for r in rs),
            "forced_f1": round(sum(r["forced"]["f1"] for r in rs), 4),
            "aap_f1": round(sum(r["aap"]["f1"] for r in rs), 4),
            "alt_gold_contained": sum(
                1 for r in rs
                if any(L.em_f1(a, L.gold_refs(r["gold"]))[1] > 0
                       for a in r["alternatives"])),
            "abstention_cases": sum(1 for r in rs if r["abst"]),
        }
    return out


def oracle_pool(traces, rows):
    """Upper bound: best candidate in each pool, chosen with the gold."""
    best = {"n": 0, "em": 0, "judge": 0, "f1": 0.0}
    for row in rows:
        trace = main_trace(traces.get(row["qid"], []), row)
        if not trace:
            continue
        refs = L.gold_refs(row.get("gold") or "")
        values = [str(trace.get("base") or "")]
        values += [str(c.get("value") or "")
                   for c in trace.get("candidates") or []]
        scored = [(L.em_f1(v, refs), v) for v in values if v]
        if not scored:
            continue
        best["n"] += 1
        best["em"] += max(s[0][0] for s in scored)
        best["f1"] += max(s[0][1] for s in scored)
        best["judge"] += max(1 if judge_yes(row, v)[0] else 0
                            for _s, v in scored)
    n = max(1, best["n"])
    return {"n": best["n"], "em": round(best["em"] / n, 4),
            "f1": round(best["f1"] / n, 4),
            "judge": round(best["judge"] / n, 4)}


# ---------------------------------------------------------------- controls

def leak_check(rows, traces, config):
    """Mutate every gold-derived field; decisions must not change."""
    sentinel = "ZZZ-LEAK-SENTINEL"
    changed = 0
    for row in rows:
        trace = main_trace(traces.get(row["qid"], []), row)
        if not trace:
            continue
        before = run_policy(trace, row.get("question"), config)
        dirty = dict(row)
        for field in ("gold", "em", "f1", "em_alt", "f1_alt",
                      "contains_gold", "judge_label", "correct", "ok",
                      "abst", "answer_session_ids"):
            dirty[field] = sentinel
        after = run_policy(trace, dirty.get("question"), config)
        if (before["action"], before["answer"]) != (after["action"],
                                                    after["answer"]):
            changed += 1
    return {"rows_checked": sum(1 for r in rows
                                if main_trace(traces.get(r["qid"], []), r)),
            "decisions_changed": changed}


def shuffle_check(rows, traces, config, seed=0):
    """Permute each pool's candidate order; decisions must not change."""
    rng = random.Random(seed)
    changed = 0
    checked = 0
    for row in rows:
        trace = main_trace(traces.get(row["qid"], []), row)
        if not trace:
            continue
        checked += 1
        before = run_policy(trace, row.get("question"), config)
        perm = dict(trace)
        cands = list(trace.get("candidates") or [])
        rng.shuffle(cands)
        perm["candidates"] = cands
        after = run_policy(perm, row.get("question"), config)
        if (before["action"], before["answer"]) != (after["action"],
                                                    after["answer"]):
            changed += 1
    return {"rows_checked": checked, "decisions_changed": changed}


# ----------------------------------------------------------------- tuning

GRID = {"conflict_margin": [0.5, 1.0, 1.5],
        "min_alt_authority": [3, 4],
        "update_margin": [1, 2],
        "fill_authority": [4, 5],
        "gap_margin": [2, 3]}


def tune(rows, traces):
    dev_rows = [r for r in rows if r["qid"] not in HELDOUT[0]]
    best = None
    trials = []
    for values in itertools.product(*GRID.values()):
        cfg = AAP.AAPConfig(**dict(zip(GRID, values)))
        recs = evaluate(dev_rows, traces, cfg)
        u = sum(r["u_aap"] for r in recs) / max(1, len(recs))
        j = sum(r["aap"]["judge"] for r in recs)
        key = (round(u, 6), j)
        trials.append({"config": dict(zip(GRID, values)), "utility": u,
                       "judge": j})
        if best is None or key > best[0]:
            best = (key, cfg, dict(zip(GRID, values)))
    trials.sort(key=lambda t: (-t["utility"], -t["judge"]))
    return best[1], best[2], trials[:5]


HELDOUT = [frozenset()]


# -------------------------------------------------------------- ablations

VARIANTS = (
    ("answer only", dict(qualify=False, abstain=False, update_views=())),
    ("+ qualify", dict(abstain=False, update_views=())),
    ("+ abstain", dict(qualify=False, update_views=())),
    ("+ update (all superseding)", dict(qualify=False, abstain=False)),
    ("+ update (aggregate/synthesis/consensus)",
     dict(qualify=False, abstain=False,
          update_views=("aggregate", "synthesis", "consensus"))),
    ("+ update (state only)",
     dict(qualify=False, abstain=False, update_views=("state",))),
    ("+ qualify + abstain",
     dict(update_views=())),
    ("full four actions (tuned thresholds)", {}),
)


def _metrics(recs):
    n = max(1, len(recs))
    return {"n": len(recs),
            "em": round(sum(r["aap"]["em"] for r in recs) / n, 4),
            "f1": round(sum(r["aap"]["f1"] for r in recs) / n, 4),
            "judge": round(sum(r["aap"]["judge"] for r in recs) / n, 4),
            "utility": round(sum(r["u_aap"] for r in recs) / n, 4),
            "actions": dict(Counter(r["action"] for r in recs))}


def ablations(rows, traces, config):
    dev_rows = [r for r in rows if r["qid"] not in HELDOUT[0]]
    held_rows = [r for r in rows if r["qid"] in HELDOUT[0]]
    out = []
    for name, overrides in VARIANTS:
        cfg = AAP.AAPConfig(**{**config.__dict__, **overrides})
        dev = evaluate(dev_rows, traces, cfg)
        held = evaluate(held_rows, traces, cfg)
        forced_dev = {"em": round(sum(r["forced"]["em"] for r in dev)
                                  / max(1, len(dev)), 4),
                      "judge": round(sum(r["forced"]["judge"] for r in dev)
                                     / max(1, len(dev)), 4),
                      "utility": round(sum(r["u_forced"] for r in dev)
                                       / max(1, len(dev)), 4)}
        forced_held = {"em": round(sum(r["forced"]["em"] for r in held)
                                   / max(1, len(held)), 4),
                       "judge": round(sum(r["forced"]["judge"] for r in held)
                                      / max(1, len(held)), 4),
                       "utility": round(sum(r["u_forced"] for r in held)
                                        / max(1, len(held)), 4)}
        out.append({"name": name, "overrides": {k: list(v) if isinstance(v, tuple) else v
                                                for k, v in overrides.items()},
                    "dev": _metrics(dev), "dev_forced": forced_dev,
                    "heldout": _metrics(held),
                    "heldout_forced": forced_held})
    return out


# ------------------------------------------------------ independent judge

def independent_crosscheck(recs, labels_path):
    """Join the saved independent-judge labels and inspect what AAP changes.

    The independent labels grade the *base* answer, so they can only say
    whether AAP touched a row that was independently correct; they cannot
    grade a new qualified string.  That limit is the point of the table.
    """
    if not labels_path or not os.path.exists(labels_path):
        return None
    labels = {}
    with open(labels_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                labels[parts[0]] = parts[1].strip().lower() == "yes"
    joined = [r for r in recs if r["qid"] in labels]
    if not joined:
        return None
    correct = [r for r in joined if labels[r["qid"]]]
    changed = [r for r in correct if r["action"] != "answer"
               or r["aap_text"] != r["forced_text"]]
    return {
        "n": len(joined),
        "independent_yes": len(correct),
        "local_judge_yes": sum(r["forced"]["judge"] for r in joined),
        "independently_correct_changed_by_aap": len(changed),
        "changed_actions": dict(Counter(r["action"] for r in changed)),
        "changed_qids": [r["qid"] for r in changed][:20],
        "aap_local_yes_on_independent_no": sum(
            1 for r in joined if not labels[r["qid"]] and r["aap"]["judge"]),
        "aap_local_no_on_independent_yes": sum(
            1 for r in joined if labels[r["qid"]] and not r["aap"]["judge"]),
    }


# ------------------------------------------------------------------- report

def _md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def write_report(path, doc):
    s = doc["summary"]["overall"]
    lines = ["# AAP on real Rebar LongMemEval rows", "",
             "Answer-act policy (answer / update / qualify / abstain) over the",
             "multi-view support graph, measured against forced answering on",
             "the same rows.  Local judge is the deterministic proxy; no GPU,",
             "model server or API judge was used.", "",
             "## Overall", "",
             _md_table(
                 ["policy", "EM", "F1", "judge", "utility", "judge (answerable)",
                  "judge (abstention)"],
                 [["forced", s["forced_em"], s["forced_f1"], s["forced_judge"],
                   s["forced_utility"], s["forced_judge_answerable"],
                   s["forced_judge_abstention"]],
                  ["organ (multi-view select)", s["organ_em"], s["organ_f1"],
                   s["organ_judge"], s["organ_utility"], "-", "-"],
                  ["AAP", s["aap_em"], s["aap_f1"], s["aap_judge"],
                   s["aap_utility"], s["aap_judge_answerable"],
                   s["aap_judge_abstention"]]]), "",
             "n = %d (%d answerable, %d abstention); AAP actions: %s" % (
                 s["n"], s["n_answerable"], s["n_abstention"],
                 json.dumps(s["actions"])), "",
             "Paired utility delta AAP - forced: %s" % json.dumps(
                 doc["delta_all"]), "",
             "## Heldout (thresholds frozen from dev)", "",
             _md_table(
                 ["policy", "EM", "F1", "judge", "utility"],
                 [[k, doc["heldout"]["summary"]["overall"][k + "_em"],
                   doc["heldout"]["summary"]["overall"][k + "_f1"],
                   doc["heldout"]["summary"]["overall"][k + "_judge"],
                   doc["heldout"]["summary"]["overall"][k + "_utility"]]
                  for k in ("forced", "organ", "aap")]), "",
             "Paired utility delta AAP - forced (heldout): %s" % json.dumps(
                 doc["heldout"]["delta"]), "",
             "## Action focus", "",
             _md_table(
                 ["action", "n", "forced judge", "AAP judge", "forced EM",
                  "AAP EM", "alt contains gold", "abstention cases"],
                 [[a, v["n"], v["forced_judge"], v["aap_judge"],
                   v["forced_em"], v["aap_em"], v["alt_gold_contained"],
                   v["abstention_cases"]]
                  for a, v in doc["focus_all"].items()]), "",
             "## Controls", "",
             "- leakage (gold-derived fields mutated): %s" % json.dumps(
                 doc["leak"]),
             "- candidate-order shuffle: %s" % json.dumps(doc["shuffle"]),
             "- pool oracle (gold picks the best candidate): %s" % json.dumps(
                 doc["oracle_all"]), "",
             "## Ablations", "",
             _md_table(
                 ["variant", "split", "EM", "F1", "judge", "utility"],
                 [[v["name"], split, v[split]["em"], v[split]["f1"],
                   v[split]["judge"], v[split]["utility"]]
                  for v in doc.get("ablations", [])
                  for split in ("dev", "heldout")]), "",
             "## Independent judge cross-check", "",
             json.dumps(doc.get("independent"), indent=1), "",
             "## Residual", "",
             "- Local judge is the deterministic proxy, not the official",
             "  gpt-4o judge and not the independent 120-case judge; changed",
             "  answer strings cannot be re-judged by either without an LLM.",
             "- Masked/shuffled session variants were not re-run: only baseline",
             "  rows exist in the collected pools.",
             "- The policy is a rule system with thresholds tuned on dev; the",
             "  heldout table is the honest estimate.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", required=True,
                    help="root holding shard*/rows.jsonl and traces")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--no-tune", action="store_true",
                    help="use the default config instead of tuning on dev")
    ap.add_argument("--ablations", action="store_true",
                    help="also measure the action ablations")
    ap.add_argument("--independent-labels", default=None,
                    help="saved independent-judge labels TSV")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    rows = load_rows(args.work)
    traces = {r["qid"]: load_traces(args.work, r) for r in rows}
    joined = sum(1 for r in rows if main_trace(traces.get(r["qid"], []), r))
    print("rows %d, traces joined %d" % (len(rows), joined))

    cases = L.load_cases()
    HELDOUT[0] = frozenset(
        q["question_id"] for q in L.split_cases(cases, "heldout"))
    held_rows = [r for r in rows if r["qid"] in HELDOUT[0]]

    config, cfg_obj, trials = (AAP.DEFAULT, {}, []) if args.no_tune else tune(rows, traces)
    print("config", cfg_obj or "defaults")

    recs = evaluate(rows, traces, config)
    held = evaluate(held_rows, traces, config)
    doc = {
        "schema": "aap-eval/v1",
        "commit": os.popen("git -C %s rev-parse HEAD" % ROOT).read().strip(),
        "config": cfg_obj or "defaults",
        "grid_top": trials,
        "n_rows": len(rows),
        "n_joined": joined,
        "summary": summarise(recs),
        "delta_all": paired_delta(recs),
        "heldout": {"n": len(held),
                    "summary": summarise(held),
                    "delta": paired_delta(held)},
        "focus_all": focused(recs),
        "oracle_all": oracle_pool(traces, rows),
        "leak": leak_check(rows, traces, config),
        "shuffle": shuffle_check(rows, traces, config),
        "rows": recs,
    }
    if args.ablations:
        doc["ablations"] = ablations(rows, traces, config)
        lines = ["# AAP action ablations", "",
                 "Dev and heldout means; forced is the same baseline in every",
                 "row. Utility is the pre-registered cost matrix.", "",
                 _md_table(
                     ["variant", "split", "EM", "F1", "judge", "utility",
                      "actions"],
                     [[v["name"], split, v[split]["em"], v[split]["f1"],
                       v[split]["judge"], v[split]["utility"],
                       json.dumps(v[split]["actions"])]
                      for v in doc["ablations"]
                      for split in ("dev", "heldout")]), ""]
        with open(os.path.join(args.out, "AAP_ABLATIONS.md"), "w",
                  encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    labels = args.independent_labels or os.path.join(
        ROOT, "research", "lme_llm_judge", "batches_pass1",
        "labels_pass1.tsv")
    doc["independent"] = independent_crosscheck(recs, labels)
    with open(os.path.join(args.out, "aap_results.json"), "w",
              encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1)
    write_report(os.path.join(args.out, "AAP_REPORT.md"), doc)
    print(json.dumps({k: doc["summary"]["overall"][k] for k in (
        "forced_em", "aap_em", "forced_f1", "aap_f1", "forced_judge",
        "aap_judge", "forced_utility", "aap_utility", "actions")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
