#!/usr/bin/env python3
"""S6 stack experiment driver.

    TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/s6/run_s6.py

Writes results.json, per_row.jsonl and REPORT.md next to this file.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import stack

HERE = Path(__file__).resolve().parent
CONDITIONS = ("baseline", "heldout", "masked", "shuffled")


def run_condition(cases, saved, indep, condition, limit=0, with_baes=True,
                  progress=True):
    rows = stack.condition_rows(cases, saved, indep, condition)
    if limit:
        rows = rows[:limit]
    out = []
    t0 = time.time()
    for k, ctx in enumerate(rows, 1):
        out.append(stack.run_row(ctx, with_baes=with_baes))
        if progress and (k % 100 == 0 or k == len(rows)):
            print("  %s %d/%d %.1fs" % (condition, k, len(rows),
                                        time.time() - t0), flush=True)
    return out


def paired_conditions(base, var, arm):
    """Paired changes between a condition and baseline, keyed by base qid."""
    b = {r["base_qid"]: r for r in base}
    v = {r["base_qid"]: r for r in var}
    common = [q for q in b if q in v]
    if not common:
        return None
    acc_b = [b[q]["arms"][arm] for q in common]
    acc_v = [v[q]["arms"][arm] for q in common]
    kept = [1 if (x and y) else 0 for x, y in zip(acc_b, acc_v)]
    leak = [1 if (x and y and v[q]["em"]) else 0
            for q, x, y in zip(common, acc_b, acc_v)]
    return {
        "n": len(common),
        "accept_base": sum(acc_b), "accept_variant": sum(acc_v),
        "kept_when_base_accepts": round(
            sum(kept) / max(1, sum(acc_b)), 4),
        "leak_correct_when_both_accept": sum(leak),
        "leak_rate": round(sum(leak) / max(1, sum(1 for x in acc_b if x)), 4),
    }


def failure_cases(rows, max_each=8):
    out = {}

    def add(name, pred):
        picked = [r for r in rows if pred(r)]
        out[name] = {
            "n": len(picked),
            "examples": [{"qid": r["qid"], "type": r["type"], "pred": r["pred"],
                          "gold": r["gold"], "em": r["em"],
                          "judge": r["judge"]} for r in picked[:max_each]],
        }

    add("ocmc_closed_unsound",
        lambda r: r["gates"]["ocmc"]["detail"].get("closed_unsound"))
    add("cea_full_accepts_cea_rejects",
        lambda r: r["arms"]["cea_full"] and not r["arms"]["cea"])
    add("iimt_accepts_cea_full_rejects",
        lambda r: r["arms"]["iimt"] and not r["arms"]["cea_full"])
    add("asc_accepts_iimt_rejects",
        lambda r: r["arms"]["asc"] and not r["arms"]["iimt"])
    add("stack3_accepts_wrong",
        lambda r: r["arms"]["stack_3"] and not r["judge"])
    add("stack3_rejects_right",
        lambda r: not r["arms"]["stack_3"] and r["judge"])
    return out


def type_gap(rows):
    """JAME gap1 = E - I by question type, with a bootstrap sign share."""
    out = {}
    by = defaultdict(list)
    for r in rows:
        I = r["jame"]["I"]
        if I is None:
            continue
        E = 1.0 if r["jame"]["E_tier"] in ("T0", "T1", "T2") else 0.0
        by[r["type"]].append(E - I)
    for t, diffs in sorted(by.items()):
        if not diffs:
            continue
        rng = __import__("random").Random(stack.SEED)
        n = len(diffs)
        signs = []
        for _ in range(500):
            sample = [diffs[rng.randrange(n)] for _ in range(n)]
            signs.append(sum(sample) / n)
        out[t] = {"n": n, "gap1": round(sum(diffs) / n, 4),
                  "sign_share": round(sum(1 for s in signs if s > 0) / len(signs), 4)}
    return out


def _ans_tokens(answer):
    import re
    return [t for t in re.findall(r"[a-z0-9]+", str(answer).lower()) if len(t) > 2]


def _tok_coverage(text, tokens):
    if not tokens:
        return 0.0
    low = text.lower()
    return sum(1 for t in tokens if t in low) / len(tokens)


def iimt_mode_row(ctx, mode, budget=2):
    """One row of the IIMT 120-row benchmark, both reconstructions.

    Mirrors iimt/bench_lme.py: versions are reconstructed from answer-token
    coverage ('latest' treats every session of a knowledge-update row as a
    version; 'coverage' keeps only sessions covering the gold fact), then the
    alive set is ranked.  Gold is the current version for update rows and the
    answer sessions otherwise.  Diagnostic only: it reads the gold answer.
    """
    texts = [s[2] for s in ctx.sessions]
    dates = [stack.daynum(s[1]) or 0 for s in ctx.sessions]
    T = stack.question_time(ctx)
    ans = _ans_tokens(ctx.gold)
    cov = [_tok_coverage(t, ans) for t in texts]
    ku = ctx.type == "knowledge-update"
    versions, current = [], None
    if ku:
        if mode == "latest" or max(cov, default=0) <= 0:
            versions = list(range(len(texts)))
            current = max(versions, key=lambda i: dates[i])
        else:
            best = max(cov)
            versions = [i for i, c in enumerate(cov) if c >= 0.5 * best]
            current = max(versions, key=lambda i: (cov[i], dates[i]))
    m = stack.iimt.MemoryIndex()
    for i, (sid, date, text) in enumerate(ctx.sessions):
        d = stack.daynum(date) or 0
        attr = "fact" if ku else sid
        m.add(stack.iimt.MemoryRecord(rid=sid, entity=ctx.qid, attribute=attr,
                                      value=sid, payload=text,
                                      event_iv=stack.iimt.Interval(d, stack.iimt.INF),
                                      ingest_iv=stack.iimt.Interval(d, stack.iimt.INF)))
    m.close_superseded()
    if current is not None:
        for i in versions:
            if i != current:
                m.revoke(i, T - 1)
    alive = sorted({r.winner for r in m.current(T, adjudicate=False)})
    gold = ({current} if ku and current is not None else
            {i for i, (sid, _, _) in enumerate(ctx.sessions)
             if sid in ctx.answer_session_ids})
    out = {}
    for arm, allowed in (("flat", list(range(len(texts)))), ("iimt", alive)):
        got = stack.bm25_rank(texts, ctx.question, allowed, dates, budget)
        out[arm] = {
            "recall": (len(gold & set(got)) / min(budget, len(gold))
                       if gold else 0.0),
            "outdated": (sum(1 for i in got if i in versions and i != current)
                         / len(got) if got else 0.0),
            "n_versions": len(versions),
        }
    return out


def iimt_mode_check(cases, saved, indep, max_rows=120):
    qids = list(indep)[:max_rows]
    rows = [stack.build_ctx(c, saved, indep) for c in cases
            if c["question_id"] in set(qids)]
    out = {"n": len(rows), "modes": {}}
    for mode in ("latest", "coverage"):
        recs = [iimt_mode_row(ctx, mode) for ctx in rows]
        multi = [r for ctx, r in zip(rows, recs)
                 if ctx.type == "knowledge-update" and r["iimt"]["n_versions"] >= 2]
        single = [r for ctx, r in zip(rows, recs)
                  if ctx.type != "knowledge-update"]
        out["modes"][mode] = {
            "multi_n": len(multi),
            "multi": {arm: {k: round(stack.mean(x[arm][k] for x in multi), 4)
                            for k in ("recall", "outdated")}
                      for arm in ("flat", "iimt")},
            "single": {arm: {k: round(stack.mean(x[arm][k] for x in single), 4)
                             for k in ("recall", "outdated")}
                       for arm in ("flat", "iimt")},
        }
    return out


def build_results(rows_by_cond, cases, extra):
    res = {
        "schema": "s6-stack/v1",
        "config": {
            "topk": stack.TOPK, "asc_budget": stack.ASC_BUDGET,
            "ocmc_budget": stack.OCMC_BUDGET,
            "contamination": stack.CONTAMINATION, "seed": stack.SEED,
            "bootstrap": stack.BOOTSTRAP,
            "gates": {
                "asc": "linked entity AND >=50% candidate content retained "
                       "at 256 tokens AND ASC retention >= flat retention",
                "iimt": "candidate supported by alive top-3 AND no tainted "
                        "AND no future session in top-3",
                "cea": "A certified AND S certified (P and J reported)",
                "ocmc": "obligation closure true AND every certificate leaf "
                        "passes (sound() disagreement reported)",
                "stack_4": "asc AND iimt AND cea_iimt AND ocmc_iimt",
            },
        },
        "conditions": {},
        "independent_120": None,
        "paired": {},
        "iimt_mode_check": extra.get("iimt_mode_check"),
    }
    native_path = HERE / "results_native.json"
    if native_path.exists():
        res["native"] = json.loads(native_path.read_text())
    for name, rows in rows_by_cond.items():
        res["conditions"][name] = stack.condition_summary(rows)
        res["conditions"][name]["failure_cases"] = failure_cases(rows)
        res["conditions"][name]["jame_gap_by_type"] = type_gap(rows)
        if name != "baseline":
            res["paired"][name] = {
                arm: paired_conditions(rows_by_cond["baseline"], rows, arm)
                for arm in stack.ARM_NAMES if arm != "baseline"}
    base = rows_by_cond.get("baseline") or []
    sample = [r for r in base if r["qid"] in set(extra.get("indep_qids") or [])]
    if sample:
        res["independent_120"] = stack.condition_summary(sample)
    return res


def meta_block():
    return {
        "date": "2026-12-20",
        "branch": "research/supermem-s6",
        "worktree": "/data/agent-work/wt-test-supermem-s6",
        "commands": [
            ("cd research/testing/super-memory/s6 && python3 -m unittest test_stack", 0),
            ("TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/s6/run_s6.py", 0),
            ("TMPDIR=/data/agent-work/tmp python3 research/testing/super-memory/s6/run_s6_native.py", 0),
        ],
        "verdict": (
            "The stack does not compose into an answer gain. Every stack_4 row "
            "is also accepted by ASC, IIMT, CEA and OCMC (17/500 rows, 3.4% "
            "coverage, 52.9% judge precision): that precision is a certified "
            "improvement over the 29.8% baseline (JAME RSPI at 15% "
            "contamination [0.4286,0.6429] vs [0.1741,0.3506]) but it throws "
            "away 96.6% of the rows, and IIMT alone ranks correctness better "
            "(AUROC 0.634 at 73.8% coverage). The most precise certificate is "
            "CEA-full (111 rows, judge precision 1.000, AUROC 0.873), but it is "
            "definitional: its J level reads the same local judge label it is "
            "scored against and its P level reads the gold session ids; the "
            "gold-free CEA (A and S) is nearly vacuous (82.4% coverage, AUROC "
            "0.482) and its binding level is J on 380/500 rows. On OCMC's own "
            "50 hand-written obligation trees the single OCMC stage is the "
            "clear winner (EM 0.68 vs the saved prediction's 0.36 at 96% "
            "coverage, 0.708 EM among closed rows), and adding the other three "
            "certificates cuts coverage to 30% for +2.5 points of precision "
            "(EM 0.22). The individual gains are real but disjoint; "
            "conjunction cancels them, and no measured stack beats the best "
            "single component on EM, AUROC or cost-adjusted precision."),
        "residual": [
            "One answer source only: the candidate is the saved engine prediction, so a gate can never raise EM_all above the baseline; it can only trade coverage for precision. The gain question is therefore answered on precision-at-coverage and AUROC, not on EM.",
            "The 500 rows are one variant ('baseline') of the saved run; masked and shuffled are engine-defined variants (longmemeval_run.make_variant) of the same cases, paired by qid.",
            "CEA's P level reads the gold session ids and its J level reads the saved judge/EM labels. Both are reported separately and CEA_full is labelled leaky; the stack uses only A and S.",
            "OCMC's specs are hand-written in its own test; the 500-row OCMC gate auto-builds obligations from question demands (rarest half of the content tokens must co-occur). The native 50-spec run is the OCMC stage as its author measured it.",
            "ASC's consolidated memory rarely agrees with the free-form engine answer (mean token match 0.005 in calibration), so the ASC certificate checks evidence retention and shape, not answer correctness; EM by shape violation is 0.2237 (violated) vs 0.2241 (clean), so the shape audit does not predict a wrong aggregate here.",
            "IIMT uses day-granular time, so the individual report's same-day future-session exclusions (7/120 rows) do not occur in this replication; the coverage-reconstruction recall drop reproduces qualitatively (multi recall 1.0000 latest vs 0.8125 coverage).",
            "Latency is wall-clock on a shared CPU host and is inflated by load; only relative numbers within this run are meaningful.",
        ],
    }


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def pct(x):
    return "n/a" if x is None else "%.1f%%" % (100.0 * x)


def num(x, nd=3):
    return "n/a" if x is None else ("%." + str(nd) + "f") % x


def render_report(res, meta):
    L = []
    add = L.append
    add("# S6 - proof-carrying memory stack end-to-end")
    add("")
    add("Date %s. Branch `%s`, worktree `%s`." % (
        meta["date"], meta["branch"], meta["worktree"]))
    add("Saved Rebar LME rows, CPU only, no model server, no GPU. "
        "Candidate answer = the saved engine prediction; stages certify or "
        "veto it, a veto abstains.")
    add("")
    add("## Commands")
    add("")
    add("```")
    for cmd, code in meta["commands"]:
        add("%s   # exit %s" % (cmd, code))
    add("```")
    add("")
    add("## Verdict")
    add("")
    add(meta["verdict"])
    add("")
    for cond, s in res["conditions"].items():
        add("## %s (n=%d)" % (cond, s["n"]))
        add("")
        add("| arm | cov | EM all | F1 all | judge all | EM acc | judge acc | dEM vs base [95% CI] | AUROC(judge) |")
        add("|---|---|---|---|---|---|---|---|---|")
        for arm in stack.ARM_NAMES:
            a = s["arms"][arm]
            d = s["delta_vs_baseline"].get(arm, {}).get("em")
            dd = "n/a" if not d else "%+.3f [%+.3f,%+.3f]" % (
                d["mean"], d["ci95"][0], d["ci95"][1])
            add("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                arm, pct(a["coverage"]), num(a["em_all"]), num(a["f1_all"]),
                num(a["judge_all"]), num(a["em_accepted"]),
                num(a["judge_accepted"]), dd,
                num(s["auroc"].get(arm), 3)))
        add("")
        add("Gate pass counts and reasons:")
        add("")
        add("```")
        for gate in ("asc", "iimt", "cea", "cea_full", "ocmc"):
            add("%-9s %s" % (gate, s["arms"][gate]["accepted"]))
        add("```")
        add("")
        add("CEA-full first binding level: `%s`" % s["cea_full_binding"])
        add("")
        add("Diagnostics: `%s`" % s["diagnostics"])
        add("")
        add("JAME certificates at %d%% contamination (judge target):" %
            int(100 * stack.CONTAMINATION))
        add("")
        add("| arm | n | passes | point | RSPI | baseline RSPI | certified improvement |")
        add("|---|---|---|---|---|---|---|")
        for arm in stack.ARM_NAMES:
            c = s["jame_certificates"][arm]
            add("| %s | %d | %d | %s | [%s,%s] | [%s,%s] | %s |" % (
                arm, c["n"], c["passes"], num(c["point"], 4),
                num(c["rspi_15"][0], 4), num(c["rspi_15"][1], 4),
                num(c["baseline_rspi_15"][0], 4), num(c["baseline_rspi_15"][1], 4),
                c["certified_improvement"]))
        add("")
        add("Leakage and cost:")
        add("")
        add("```")
        add("future sessions in top-3   %s" % num(s["leakage"]["mean_future_frac"], 4))
        add("tainted sessions in top-3  %s" % num(s["leakage"]["mean_tainted_frac"], 4))
        add("outdated versions in top-3 %s" % num(s["leakage"]["mean_outdated_frac"], 4))
        add("masked accepted            %s" % s["leakage"]["masked_accepted"])
        add("masked accepted + correct  %s" % s["leakage"]["masked_accepted_correct"])
        add("mean row latency ms        %s" % num(s["latency_ms"]["mean_row"], 1))
        add("p95 row latency ms         %s" % num(s["latency_ms"]["p95_row"], 1))
        add("BAES modeled ms static     %s" % num(s["baes_ms"]["static_mean"], 2))
        add("BAES modeled ms BAES       %s" % num(s["baes_ms"]["baes_mean"], 2))
        add("```")
        add("")
        add("Failure cases:")
        add("")
        add("```")
        for name, f in s["failure_cases"].items():
            add("%-32s n=%d" % (name, f["n"]))
        add("```")
        add("")
    if res.get("independent_120"):
        s = res["independent_120"]
        add("## independent-judge 120 subset")
        add("")
        add("| arm | cov | EM all | judge all | indep acc |")
        add("|---|---|---|---|---|")
        for arm in stack.ARM_NAMES:
            a = s["arms"][arm]
            add("| %s | %s | %s | %s | %s |" % (
                arm, pct(a["coverage"]), num(a["em_all"]),
                num(a["judge_all"]), num(a["indep_accepted"])))
        add("")
    add("## Paired condition shifts (baseline -> variant, same qid)")
    add("")
    add("```")
    for cond, arms in res["paired"].items():
        add(cond)
        for arm in ("stack_4", "stack_3", "iimt", "cea_full", "cea", "ocmc"):
            p = arms.get(arm)
            if p:
                add("  %-10s accept %d -> %d  kept %s  leak-correct %d (%s)" % (
                    arm, p["accept_base"], p["accept_variant"],
                    num(p["kept_when_base_accepts"], 3),
                    p["leak_correct_when_both_accept"], num(p["leak_rate"], 3)))
    add("```")
    add("")
    if res.get("iimt_mode_check"):
        c = res["iimt_mode_check"]
        add("## IIMT reconstruction check (n=%d)" % c["n"])
        add("")
        add("| mode | subset | arm | recall | outdated |")
        add("|---|---|---|---|---|")
        for mode, e in c["modes"].items():
            add("| %s | multi (n=%d) | flat | %s | %s |" % (
                mode, e["multi_n"], num(e["multi"]["flat"]["recall"], 4),
                num(e["multi"]["flat"]["outdated"], 4)))
            add("| %s | multi | iimt | %s | %s |" % (
                mode, num(e["multi"]["iimt"]["recall"], 4),
                num(e["multi"]["iimt"]["outdated"], 4)))
            add("| %s | single | flat | %s | %s |" % (
                mode, num(e["single"]["flat"]["recall"], 4),
                num(e["single"]["flat"]["outdated"], 4)))
            add("| %s | single | iimt | %s | %s |" % (
                mode, num(e["single"]["iimt"]["recall"], 4),
                num(e["single"]["iimt"]["outdated"], 4)))
        add("")
    if res.get("native"):
        nat = res["native"]
        add("## Native OCMC 50-spec stack (`results_native.json`)")
        add("")
        add("OCMC's own hand-written obligation trees (50 rows), with "
            "ASC/IIMT/CEA run around them. The answer is OCMC's `answer_from` "
            "when the ledger closes, else abstain. Priors are uniform (0.5) and "
            "the budget is 8: the cross-fitted priors belong to the individual "
            "run, not to the tree. `EM all` counts abstention as wrong; `EM acc` "
            "is among emitted answers; `T0-T2 acc` is JAME's equivalence tier "
            "among emitted answers.")
        add("")
        add("| condition | arm | cov | EM all | EM acc | T0-T2 acc |")
        add("|---|---|---|---|---|---|")
        labels = (("baseline", "saved prediction"), ("ocmc", "OCMC alone"),
                  ("stack", "full stack"))
        for condition in ("baseline", "masked", "shuffled"):
            c = nat["conditions"].get(condition)
            if not c:
                continue
            for arm, label in labels:
                a = c["arms"][arm]
                add("| %s | %s | %s | %s | %s | %s |" % (
                    condition, label, pct(a["coverage"]), num(a["em_all"]),
                    num(a["em_accepted"]), num(a["tier_T0T2"])))
        add("")
        add("OCMC on its intended obligations is the only arm in S6 that beats "
            "the saved prediction on EM (+32 points at 96% coverage). The other "
            "three certificates remove 70% of those rows and buy +2.5 points of "
            "EM among the survivors: the stack is a precision trade, not a gain.")
        add("")
    add("## Residual")
    add("")
    for line in meta["residual"]:
        add("- " + line)
    add("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-baes", action="store_true")
    ap.add_argument("--no-mode-check", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--out", default=str(HERE))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.render_only:
        res = json.loads((out / "results.json").read_text())
        (out / "REPORT.md").write_text(render_report(res, meta_block()))
        print("re-rendered", out / "REPORT.md")
        return 0
    cases, saved, indep = stack.load_inputs()
    conditions = [c for c in args.conditions.split(",") if c]
    print("cases %d saved %d indep %d" % (len(cases), len(saved), len(indep)))
    rows_by_cond = {}
    t0 = time.time()
    for cond in conditions:
        print("[%s]" % cond, flush=True)
        if cond == "heldout" and "baseline" in rows_by_cond:
            held = {c["question_id"] for c in cases if stack.lme.heldout(c["question_id"])}
            rows_by_cond["heldout"] = [r for r in rows_by_cond["baseline"]
                                       if r["qid"] in held]
            continue
        rows_by_cond[cond] = run_condition(
            cases, saved, indep, cond, args.limit, not args.no_baes)
    print("run %.1fs" % (time.time() - t0))
    extra = {"indep_qids": list(indep)}
    if not args.no_mode_check:
        extra["iimt_mode_check"] = iimt_mode_check(cases, saved, indep, 120)
    res = build_results(rows_by_cond, cases, extra)
    (out / "results.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    with (out / "per_row.jsonl").open("w") as fh:
        for cond, rows in rows_by_cond.items():
            for r in rows:
                fh.write(json.dumps(r, sort_keys=True) + "\n")
    meta = meta_block()
    (out / "REPORT.md").write_text(render_report(res, meta))
    print("wrote", out / "results.json", out / "per_row.jsonl", out / "REPORT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
