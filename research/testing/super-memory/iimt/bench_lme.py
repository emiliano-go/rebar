#!/usr/bin/env python3
"""120 saved LongMemEval rows through IIMT.

Rows: research/lme_llm_judge/per_case_pass1.csv (120 independently judged
cases) joined to results_pass1.json for question/gold/pred and to
/data/longmemeval/data/longmemeval_oracle.json for the saved sessions.

Versions are reconstructed from supersession metadata: on knowledge-update
rows every session that discusses the same fact (answer-token coverage >= half
the best session) becomes a version of one lineage, and the best-covered,
latest session is the current version.  Other row types carry no supersession
metadata, so each session is its own single-version lineage.

Arms share one per-row BM25 scorer:
  flat  - all saved sessions, top-k
  date  - sessions dated <= question date, top-k
  iimt  - sessions alive at the question date (event & ingest clocks), top-k
  iimt1 - adjudicated winner only

Run: TMPDIR=/data/agent-work/tmp python3 bench_lme.py --out results
"""
import argparse
import csv
import json
import os
import sys

from bench_common import (bootstrap_ci, dump_json, fmt_ci, fmt_pct, mean,
                          norm_answer_tokens, paired_diffs, parse_question_date,
                          ratio_reduction, token_coverage)
from iimt import INF, BM25, Interval, MemoryIndex, MemoryRecord, tokenize

ARMS = ("flat", "date", "iimt", "iimt1")
DATASET = "/data/longmemeval/data/longmemeval_oracle.json"
JUDGE_DIR = "research/lme_llm_judge"


def load_rows(root):
    rows = {r["qid"]: r for r in
            json.load(open(os.path.join(root, JUDGE_DIR, "results_pass1.json")))["rows"]}
    order = [r["qid"] for r in csv.DictReader(
        open(os.path.join(root, JUDGE_DIR, "per_case_pass1.csv")))]
    return [rows[q] for q in order]


def rank(bm25, qi, allowed, budget, seq_date):
    scored = [(bm25.score(qi, di), seq_date[di], di) for di in allowed]
    scored.sort(key=lambda z: (z[0], z[1]), reverse=True)
    return [di for _, _, di in scored[:budget]]


def evaluate_row(row, sample, budget, revoke_outdated, current_mode="latest"):
    sessions = list(zip(sample["haystack_session_ids"],
                        sample["haystack_dates"],
                        sample["haystack_sessions"]))
    parsed = [(sid, parse_question_date(dt), " ".join(m["content"] for m in sess))
              for sid, dt, sess in sessions]
    parsed.sort(key=lambda z: z[1])
    texts = [p[2] for p in parsed]
    dates = [p[1] for p in parsed]
    T = parse_question_date(sample["question_date"])
    answer = sample["answer"]
    ans_tokens = norm_answer_tokens(answer)
    cov = [token_coverage(t, ans_tokens) for t in texts]
    qtype = sample["question_type"]
    ku = qtype == "knowledge-update"
    versions = []
    current = None
    if ku:
        if current_mode == "latest" or max(cov, default=0) <= 0:
            # dataset-type semantics: a knowledge-update row's later session is
            # the updated version of the earlier one
            versions = list(range(len(texts)))
            current = max(versions, key=lambda i: dates[i])
        else:
            # answer-coverage semantics: only sessions that discuss the fact are
            # versions; the best-covered, latest one is current
            best = max(cov)
            versions = [i for i, c in enumerate(cov) if c >= 0.5 * best]
            current = max(versions, key=lambda i: (cov[i], dates[i]))
    m = MemoryIndex()
    for i, (sid, dt, text) in enumerate(parsed):
        attr = "fact" if i in versions else sid
        m.add(MemoryRecord(rid=sid, entity=row["qid"], attribute=attr, value=sid,
                           payload=text, event_iv=Interval(dt, INF),
                           ingest_iv=Interval(dt, INF)))
    m.close_superseded()
    if revoke_outdated and current is not None:
        for i in versions:
            if i != current:
                m.revoke(i, T - 1)
    alive = {r.winner for r in m.current(T, adjudicate=False)}
    resolved = m.current(T)
    winners = {r.winner for r in resolved}
    reason = next((r.reason for r in resolved if r.winner in winners), "none")
    bm25 = BM25([tokenize(t) for t in texts] + [tokenize(row["question"])])
    qi = bm25.n - 1
    gold_sessions = set(sample["answer_session_ids"])
    allowed = {
        "flat": list(range(len(texts))),
        "date": [i for i, d in enumerate(dates) if d <= T],
        "iimt": sorted(alive),
        "iimt1": sorted(winners),
        "flat_taint": list(range(len(texts))),
    }
    if ku and current is not None:
        gold = {current}
        gold_kind = "current-version"
    else:
        gold = {i for i, (sid, _, _) in enumerate(parsed) if sid in gold_sessions}
        gold_kind = "answer-session"
    out = dict(qid=row["qid"], type=qtype, ku=ku, n_sessions=len(texts),
               n_versions=len(versions), has_current=current is not None,
               gold_kind=gold_kind, reason=reason, arms={})
    tainted = set(m.tainted_at(T))
    for arm in ARMS + ("flat_taint",):
        got = rank(bm25, qi, allowed[arm], budget, dates)
        hit = len(gold & set(got))
        recall = hit / min(budget, len(gold)) if gold else 0.0
        outdated = sum(1 for s in got if s in versions and s != current)
        out["arms"][arm] = dict(
            recall=recall,
            outdated=outdated / len(got) if got else 0.0,
            stale1=0 if (got and got[0] in gold) else 1,
            tainted=sum(1 for s in got if s in tainted) / len(got) if got else 0.0,
            returned=len(got))
    return out


def summarize(rows, results):
    sub = {"multi": [r for r in results if r["ku"] and r["n_versions"] >= 2],
           "single": [r for r in results if not r["ku"]],
           "all": results}
    out = {}
    for name, rs in sub.items():
        entry = dict(n=len(rs), arms={})
        for arm in ARMS:
            entry["arms"][arm] = {k: mean(r["arms"][arm][k] for r in rs)
                                  for k in ("recall", "outdated", "stale1", "tainted")}
        for base in ("flat", "date"):
            drec = paired_diffs([r["arms"]["iimt"]["recall"] for r in rs],
                                [r["arms"][base]["recall"] for r in rs])
            dout = paired_diffs([r["arms"]["iimt"]["outdated"] for r in rs],
                                [r["arms"][base]["outdated"] for r in rs])
            entry["vs_" + base] = dict(
                d_recall=mean(drec), ci_recall=bootstrap_ci(drec),
                d_outdated=mean(dout), ci_outdated=bootstrap_ci(dout),
                outdated_reduction=ratio_reduction(entry["arms"][base]["outdated"],
                                                   entry["arms"]["iimt"]["outdated"]))
        v = entry["vs_flat"]
        vd = entry["vs_date"]
        if name == "single":
            # prediction 3: IIMT must tie a simple date filter on single-version rows
            entry["pass_vs_date"] = dict(
                tie=(abs(vd["d_recall"]) <= 0.01 and abs(vd["d_outdated"]) <= 0.01),
                pass_=bool(abs(vd["d_recall"]) <= 0.01 and abs(vd["d_outdated"]) <= 0.01))
        else:
            entry["pass_vs_flat"] = dict(
                recall_gain=v["d_recall"] >= 0.05 and v["ci_recall"][0] > 0,
                outdated_cut=v["outdated_reduction"] >= 0.5 and v["ci_outdated"][1] < 0,
                pass_=bool((v["d_recall"] >= 0.05 and v["ci_recall"][0] > 0) or
                           (v["outdated_reduction"] >= 0.5 and v["ci_outdated"][1] < 0)))
        out[name] = entry
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--out", default="results")
    ap.add_argument("--budget", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = load_rows(args.root)
    samples = {r["question_id"]: r for r in json.load(open(args.dataset))}
    missing = [r["qid"] for r in rows if r["qid"] not in samples]
    if missing:
        print("missing %d rows in dataset: %r" % (len(missing), missing[:5]))
    kept = [r for r in rows if r["qid"] in samples]
    result = dict(budget=args.budget, n_rows=len(kept), modes={})
    print("LME: %d rows, budget %d, oracle sessions" % (len(kept), args.budget))
    for mode in ("latest", "coverage"):
        plain = [evaluate_row(r, samples[r["qid"]], args.budget, False, mode) for r in kept]
        revoked = [evaluate_row(r, samples[r["qid"]], args.budget, True, mode) for r in kept]
        summary = summarize(kept, plain)
        summary_revoked = summarize(kept, revoked)
        reasons = {}
        for r in plain:
            st = reasons.setdefault(r["reason"], [0, 0])
            st[0] += 1
            st[1] += 0 if r["arms"]["iimt"]["recall"] >= 1.0 else 1
        result["modes"][mode] = dict(
            summary=summary, summary_revoked=summary_revoked,
            reasons={k: dict(n=v[0], iimt_recall_miss=v[1] / v[0] if v[0] else 0.0)
                     for k, v in sorted(reasons.items())},
            per_type={t: dict(
                n=sum(1 for r in plain if r["type"] == t),
                recall_flat=mean([r["arms"]["flat"]["recall"] for r in plain if r["type"] == t]),
                recall_iimt=mean([r["arms"]["iimt"]["recall"] for r in plain if r["type"] == t]),
                outdated_flat=mean([r["arms"]["flat"]["outdated"] for r in plain if r["type"] == t]),
                outdated_iimt=mean([r["arms"]["iimt"]["outdated"] for r in plain if r["type"] == t]))
                for t in sorted({r["type"] for r in plain})},
            rows=[dict(qid=r["qid"], type=r["type"], n_versions=r["n_versions"],
                       arms={a: {k: round(v, 4) for k, v in r["arms"][a].items()}
                             for a in ARMS})
                  for r in plain])
        print("\n=== current-version reconstruction: %s ===" % mode)
        for name in ("multi", "single", "all"):
            e = summary[name]
            print("\n[%s subset] n=%d" % (name, e["n"]))
            print("  arm    recall  outdated  stale@1  tainted")
            for a in ARMS:
                x = e["arms"][a]
                print("  %-6s %.3f   %.3f     %.3f    %.3f"
                      % (a, x["recall"], x["outdated"], x["stale1"], x["tainted"]))
            for base in ("flat", "date"):
                c = e["vs_" + base]
                print("  iimt-%s: d_recall %+.3f CI %s | d_outdated %+.3f CI %s | outdated cut %s"
                      % (base, c["d_recall"], fmt_ci(c["ci_recall"]), c["d_outdated"],
                         fmt_ci(c["ci_outdated"]), fmt_pct(c["outdated_reduction"])))
            if "pass_vs_flat" in e:
                print("  pass vs flat:", e["pass_vs_flat"])
            if "pass_vs_date" in e:
                print("  pass vs date (prediction 3):", e["pass_vs_date"])
        print("\n[revocation overlay: outdated versions revoked]")
        for name in ("multi", "all"):
            e = summary_revoked[name]
            print("  %s: flat tainted %.3f -> iimt tainted %.3f | flat outdated %.3f -> iimt outdated %.3f"
                  % (name, e["arms"]["flat"]["tainted"], e["arms"]["iimt"]["tainted"],
                     e["arms"]["flat"]["outdated"], e["arms"]["iimt"]["outdated"]))
        print("\n[adjudication reasons]")
        for reason, e in result["modes"][mode]["reasons"].items():
            print("  %-10s n=%-4d iimt recall miss %.3f" % (reason, e["n"], e["iimt_recall_miss"]))
        print("\n[per type]")
        for t, e in result["modes"][mode]["per_type"].items():
            print("  %-26s n=%-3d recall %.3f->%.3f  outdated %.3f->%.3f"
                  % (t, e["n"], e["recall_flat"], e["recall_iimt"],
                     e["outdated_flat"], e["outdated_iimt"]))
    dump_json(os.path.join(args.out, "lme120.json"), result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
