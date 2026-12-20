#!/usr/bin/env python3
"""Synthetic version benchmark for IIMT.

Generates facts with controlled version counts, overlapping event intervals,
out-of-order ingest, authority conflicts and source revocations, then compares
three retrieval arms that share one BM25 scorer:

  flat  - top-k over every record (classic vector-store + metadata filter shape)
  date  - top-k over records whose event start is <= consumer time (simple date filter)
  iimt  - top-k over the adjudicated, taint-filtered versions alive at consumer time

Metrics per query: recall of the current winner, outdated (non-current) fraction
of what was returned, top-1 staleness and tainted fraction.

Run: TMPDIR=/data/agent-work/tmp python3 bench_synthetic.py --out results
"""
import argparse
import os
import random
import sys
import time

from bench_common import (bootstrap_ci, dump_json, fmt_ci, fmt_pct, mean,
                          paired_diffs, ratio_reduction)
from iimt import (COMPLETED, INF, ONGOING, STANDING, BM25, Interval, MemoryIndex,
                  MemoryRecord, tokenize)

ARMS = ("flat", "date", "iimt", "iimt1")


def generate(seed, n_multi, n_single, revoke_frac=0.35):
    """Return (record dicts in arrival order, facts, revocations)."""
    rng = random.Random(seed)
    recs = []
    facts = []
    revocations = []
    for i in range(n_multi + n_single):
        multi = i < n_multi
        entity, attribute = "ent%04d" % i, "attr%04d" % i
        nv = rng.choice([2, 3, 4]) if multi else 1
        base = rng.randrange(0, 2000)
        starts = sorted(rng.sample(range(base, base + 300), nv))
        consumer = max(starts) + 100
        vids = []
        for v in range(nv):
            ev_lo = starts[v]
            aspect = rng.choices([STANDING, ONGOING, COMPLETED], [0.7, 0.15, 0.15])[0]
            ev_hi = (INF if aspect in (STANDING, ONGOING)
                     else ev_lo + rng.randrange(40, 160))
            ing_lo = ev_lo + rng.randrange(0, 80)
            authority = rng.choice([0, 0, 1, 1, 2, 3])
            repeat = 2 if (v < nv - 1 and rng.random() < 0.5) else 1
            payload = (entity + " " + attribute + " ") * repeat + "value v%d detail" % v
            vids.append(len(recs))
            recs.append(dict(entity=entity, attribute=attribute, value="v%d" % v,
                             payload=payload, ev=(ev_lo, ev_hi), ing=(ing_lo, INF),
                             aspect=aspect, authority=authority))
        # a late-arriving version: event time is in the past, ingest starts after T
        if multi and rng.random() < 0.3:
            ev_lo = starts[0] + rng.randrange(0, 100)
            vids.append(len(recs))
            recs.append(dict(entity=entity, attribute=attribute, value="late",
                             payload=entity + " " + attribute + " late detail",
                             ev=(ev_lo, ev_lo + 60), ing=(consumer + rng.randrange(1, 50), INF),
                             aspect=STANDING, authority=rng.choice([0, 1, 2])))
        # revoke one version, then re-derive the fact from an untainted source
        if multi and rng.random() < revoke_frac:
            victim = rng.choice(vids)
            r = recs[victim]["ing"][0] + rng.randrange(1, 15)
            r = min(r, consumer - 3)
            revocations.append((victim, r))
            vids.append(len(recs))
            recs.append(dict(entity=entity, attribute=attribute, value="rederived",
                             payload=entity + " " + attribute + " rederived detail",
                             ev=recs[victim]["ev"], ing=(r + 1, INF),
                             aspect=STANDING, authority=rng.choice([0, 1, 2])))
        facts.append(dict(entity=entity, attribute=attribute, multi=multi,
                          consumer=consumer, vids=vids))
    # arrival order = ingest start (ties keep generation order)
    order = sorted(range(len(recs)), key=lambda k: (recs[k]["ing"][0], k))
    remap = {old: new for new, old in enumerate(order)}
    ordered = [recs[o] for o in order]
    for f in facts:
        f["vids"] = [remap[v] for v in f["vids"]]
    revocations = [(remap[v], r) for v, r in revocations]
    return ordered, facts, revocations


def build_index(recs, revocations):
    m = MemoryIndex()
    for i, r in enumerate(recs):
        m.add(MemoryRecord(rid="r%d" % i, entity=r["entity"], attribute=r["attribute"],
                           value=r["value"], payload=r["payload"],
                           event_iv=Interval(*r["ev"]), ingest_iv=Interval(*r["ing"]),
                           aspect=r["aspect"], authority=r["authority"]))
    m.close_superseded()
    for seq, at in revocations:
        m.revoke(seq, at)
    return m


def rank(m, bm25, qi, allowed, budget):
    scored = [(bm25.score(qi, di), m.records[di].seq, di) for di in allowed]
    scored.sort(key=lambda z: (z[0], z[1]), reverse=True)
    return [di for _, _, di in scored[:budget]]


def run(seed, n_multi, n_single, budget):
    recs, facts, revocations = generate(seed, n_multi, n_single)
    m = build_index(recs, revocations)
    docs = [tokenize(r["payload"]) for r in recs]
    queries = [tokenize(f["entity"] + " " + f["attribute"]) for f in facts]
    bm25 = BM25(docs + queries)
    keys = ("recall", "recall_resolved", "outdated", "stale1", "tainted", "returned")
    reasons = {}
    per = {a: {k: [] for k in keys} for a in ARMS}
    records = m.records
    for fi, f in enumerate(facts):
        T = f["consumer"]
        lineage = set(f["vids"])
        alive = {r.winner for r in m.current(T, adjudicate=False)} & lineage
        winners = {s for s in m.winners(T) if s in lineage}
        if not alive:
            continue
        # world-current gold: latest event version still alive and ingested
        gold_latest = max(alive, key=lambda s: (records[s].event_iv.lo,
                                                records[s].ingest_iv.lo, s))
        winner = max(winners, key=lambda s: (records[s].authority,
                                             records[s].ingest_iv.lo, s))
        resolution = [r for r in m.current(T) if r.winner in lineage][0]
        st = reasons.setdefault(resolution.reason, [0, 0])
        st[0] += 1
        st[1] += 0 if winner == gold_latest else 1
        allowed = {
            "flat": list(range(len(records))),
            "date": [s for s in range(len(records)) if records[s].event_iv.lo <= T],
            "iimt": sorted(alive),
            "iimt1": sorted(winners),
        }
        qi = bm25.n - len(queries) + fi
        tainted = set(m.tainted_at(T))
        for arm in ARMS:
            got = rank(m, bm25, qi, allowed[arm], budget)
            per[arm]["recall"].append(1 if gold_latest in got else 0)
            per[arm]["recall_resolved"].append(1 if winner in got else 0)
            lin = [s for s in got if s in lineage]
            out = sum(1 for s in lin if s not in alive)
            per[arm]["outdated"].append(out / len(lin) if lin else 0.0)
            per[arm]["stale1"].append(0 if (got and got[0] == gold_latest) else 1)
            per[arm]["tainted"].append(
                sum(1 for s in got if s in tainted) / len(got) if got else 0.0)
            per[arm]["returned"].append(len(got))
    n_queries = len(per["flat"]["recall"])
    # subset masks over kept queries (facts with a winner at consumer time)
    masks = {"multi": [], "single": []}
    k = 0
    for f in facts:
        T = f["consumer"]
        if not (set(f["vids"]) & {r.winner for r in m.current(T, adjudicate=False)}):
            continue
        masks["multi" if f["multi"] else "single"].append(k)
        k += 1

    out = dict(seed=seed, n_multi=n_multi, n_single=n_single, budget=budget,
               n_queries=n_queries, n_records=len(records),
               n_revocations=len(revocations), taint_work=m.taint_work,
               reasons={k: dict(n=v[0], winner_mismatch=v[1] / v[0] if v[0] else 0.0)
                        for k, v in sorted(reasons.items())},
               subsets={},
               arms={a: {k: mean(per[a][k]) for k in
                         ("recall", "recall_resolved", "outdated", "stale1", "tainted", "returned")}
                     for a in ARMS})
    for subset, idx in masks.items():
        sub = {}
        for a in ARMS:
            sub[a] = {k: mean(per[a][k][i] for i in idx) for k in
                      ("recall", "recall_resolved", "outdated", "stale1", "tainted")}
        drec = paired_diffs([per["iimt"]["recall"][i] for i in idx],
                            [per["flat"]["recall"][i] for i in idx])
        dout = paired_diffs([per["iimt"]["outdated"][i] for i in idx],
                            [per["flat"]["outdated"][i] for i in idx])
        drec_date = paired_diffs([per["iimt"]["recall"][i] for i in idx],
                                 [per["date"]["recall"][i] for i in idx])
        dout_date = paired_diffs([per["iimt"]["outdated"][i] for i in idx],
                                 [per["date"]["outdated"][i] for i in idx])
        sub["vs_flat"] = dict(
            d_recall=mean(drec), ci_recall=bootstrap_ci(drec),
            d_outdated=mean(dout), ci_outdated=bootstrap_ci(dout),
            outdated_reduction=ratio_reduction(sub["flat"]["outdated"], sub["iimt"]["outdated"]))
        sub["vs_date"] = dict(
            d_recall=mean(drec_date), ci_recall=bootstrap_ci(drec_date),
            d_outdated=mean(dout_date), ci_outdated=bootstrap_ci(dout_date),
            outdated_reduction=ratio_reduction(sub["date"]["outdated"], sub["iimt"]["outdated"]))
        sub["n"] = len(idx)
        sub["pass_vs_flat"] = decide(sub["vs_flat"], subset == "multi")
        out["subsets"][subset] = sub
    return out


def decide(c, multi):
    drec, (rlo, rhi) = c["d_recall"], c["ci_recall"]
    dout, (olo, ohi) = c["d_outdated"], c["ci_outdated"]
    if multi:
        return dict(recall_gain=(drec >= 0.05 and rlo > 0),
                    outdated_cut=(c["outdated_reduction"] >= 0.5 and ohi < 0),
                    pass_=bool((drec >= 0.05 and rlo > 0) or
                               (c["outdated_reduction"] >= 0.5 and ohi < 0)))
    tie = abs(drec) <= 0.01 and abs(dout) <= 0.01
    return dict(recall_gain=drec > 0.01, outdated_cut=dout < -0.01, tie=tie, pass_=tie)


def latency_experiment(sizes=(20000, 100000), n_queries=200, seed=5):
    from iimt import IntervalTreap
    rows = []
    for n in sizes:
        rng = random.Random(seed)
        tr = IntervalTreap()
        ivs = []
        for i in range(n):
            lo = rng.randrange(0, 10 * n)
            hi = lo + 1 + rng.randrange(1, 100)
            tr.insert(lo, hi, i)
            ivs.append((lo, hi))
        qs = [rng.randrange(0, 10 * n) for _ in range(n_queries)]
        tr.visits = 0
        dt = dt_lin = float("inf")
        ks = hits = []
        for _ in range(3):
            t0 = time.perf_counter()
            ks = [len(tr.stab(t)) for t in qs]
            dt = min(dt, time.perf_counter() - t0)
            t1 = time.perf_counter()
            hits = [sum(1 for lo, hi in ivs if lo <= t < hi) for t in qs]
            dt_lin = min(dt_lin, time.perf_counter() - t1)
        assert ks == hits
        rows.append(dict(n=n, queries=n_queries,
                         stab_us=1e6 * dt / n_queries,
                         scan_us=1e6 * dt_lin / n_queries,
                         speedup=dt_lin / dt if dt else 0.0,
                         visits_per_query=tr.visits / (n_queries * 3),
                         hits_per_query=mean(hits)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", default="7,11,23")
    ap.add_argument("--multi", type=int, default=300)
    ap.add_argument("--single", type=int, default=300)
    ap.add_argument("--budget", type=int, default=3)
    ap.add_argument("--latency", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = [run(int(s), args.multi, args.single, args.budget) for s in args.seeds.split(",")]
    latency = latency_experiment() if args.latency else []
    result = dict(runs=runs, latency=latency,
                  config=dict(seeds=args.seeds, multi=args.multi, single=args.single,
                              budget=args.budget))
    dump_json(os.path.join(args.out, "synthetic.json"), result)

    print("synthetic: %d records/run, budget %d, %d runs" %
          (runs[0]["n_records"], args.budget, len(runs)))
    for subset in ("multi", "single"):
        print("\n[%s-version subset]" % subset)
        print("  arm    recall  resolved  outdated  stale@1  tainted")
        for a in ARMS:
            s = runs[0]["subsets"][subset][a]
            print("  %-6s %.3f   %.3f     %.3f     %.3f    %.3f" %
                  (a, s["recall"], s["recall_resolved"], s["outdated"], s["stale1"],
                   s["tainted"]))
        for base in ("flat", "date"):
            c = runs[0]["subsets"][subset]["vs_" + base]
            print("  iimt-%s: d_recall %+.3f CI %s | d_outdated %+.3f CI %s | outdated cut %s"
                  % (base, c["d_recall"], fmt_ci(c["ci_recall"]), c["d_outdated"],
                     fmt_ci(c["ci_outdated"]), fmt_pct(c["outdated_reduction"])))
        print("  pass vs flat:", runs[0]["subsets"][subset]["pass_vs_flat"])
    print("\n[adjudication reasons, run 0]")
    for reason, e in runs[0]["reasons"].items():
        print("  %-10s n=%-4d winner != latest-gold %.3f" % (reason, e["n"], e["winner_mismatch"]))
    if latency:
        print("\n[stab latency]")
        for r in latency:
            print("  n=%-7d stab %.1f us  scan %.1f us  speedup %.1fx  visits/q %.1f  hits/q %.2f"
                  % (r["n"], r["stab_us"], r["scan_us"], r["speedup"],
                     r["visits_per_query"], r["hits_per_query"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
