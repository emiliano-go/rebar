#!/usr/bin/env python3
"""Run Bible QA 150 + NIAH needles + negative NIAH questions on one archive."""
import argparse, collections, json, os, resource, signal, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

class QTimeout(Exception):
    pass
def _alarm(signum, frame):
    raise QTimeout()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", required=True)
    ap.add_argument("--archive", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=float, default=90.0)
    args = ap.parse_args()
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = args.archive
    from bible150_data import CATS
    from tool_system.engine_inproc import ToolCtl
    m = json.load(open(args.meta))
    signal.signal(signal.SIGALRM, _alarm)
    t0 = time.time()
    c = ToolCtl(user="bible3", data=args.data)
    init_s = time.time() - t0
    out = open(args.out, "w")
    rows = []
    idx = 0
    first_q = None
    t_all = time.time()
    def ask(cat, q, exp, group, extra=None):
        nonlocal idx, first_q
        idx += 1
        t = time.time()
        timed_out = False
        try:
            signal.setitimer(signal.ITIMER_REAL, args.timeout)
            r = c.handle(q)
            signal.setitimer(signal.ITIMER_REAL, 0)
        except QTimeout:
            signal.setitimer(signal.ITIMER_REAL, 0)
            timed_out = True
            r = {"status": "timeout", "reason": "timeout"}
        except Exception as e:
            signal.setitimer(signal.ITIMER_REAL, 0)
            r = {"status": "error", "reason": repr(e)[:300]}
        dt = time.time() - t
        if first_q is None:
            first_q = round(dt, 3)
        val = str(r.get("value") or "")
        vlow = val.lower()
        if timed_out:
            verdict = "TIMEOUT"
        elif group == "bible_open":
            if r.get("status") == "abstain" and str(r.get("reason", "")).startswith("not_answerable_from_archive"):
                verdict = "OPEN_ABSTAIN"
            elif r.get("status") == "done":
                verdict = "OPEN_ANSWER"
            else:
                verdict = "OPEN_OTHER"
        elif group == "niah_neg":
            verdict = "NEG_OK" if ("VAULT-" not in val.upper()) else "NEG_BAD"
        elif group == "niah":
            if r.get("status") == "done" and any(e.lower() in vlow for e in exp):
                verdict = "PASS" if "VAULT-" in val.upper() else "PASS_NONVAULT"
                if extra and extra.get("code") and extra["code"].lower() in vlow:
                    verdict = "PASS"
                else:
                    verdict = "PASS_OTHER_CODE"
            else:
                verdict = "FAIL"
        else:
            verdict = "PASS" if (r.get("status") == "done" and any(e.lower() in vlow for e in exp)) else "FAIL"
        rec = {"group": group, "cat": cat, "q": q, "exp": exp, "status": r.get("status"),
               "tool": r.get("tool"), "action": r.get("action"), "reason": r.get("reason"),
               "verdict": verdict, "value": val, "source": r.get("source"),
               "qualified": r.get("qualified"), "detail": r.get("detail"),
               "sec": round(dt, 3), "idx": idx}
        if extra:
            rec.update(extra)
        if "VAULT-" in val.upper():
            rec["contains_vault"] = True
            # codes present (limit 5)
            import re as _re
            rec["vault_codes"] = _re.findall(r"VAULT-[A-Z0-9-]+", val.upper())[:5]
        rows.append(rec)
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(idx, group, verdict, round(dt, 2), cat[:12], "|", q[:70], flush=True)
    for cat, qs in CATS:
        for q, exp in qs:
            ask(cat, q, exp, "bible_closed" if exp is not None else "bible_open")
    for nd in m["needles"]:
        q = "What does the sealed record for sector %s read?" % nd["sector"]
        ask("NIAH / sealed record", q, [nd["code"]], "niah",
            {"needle_index": nd["i"], "sector": nd["sector"], "code": nd["code"],
             "doc_fraction": nd["doc_fraction"], "byte_offset": nd["byte_offset"]})
    for k, word in enumerate(["ZEPHYR", "UMBRA", "DRIFT", "XENON", "WILLOW"]):
        sector = "%s-999%d" % (word, k)
        q = "What does the sealed record for sector %s read?" % sector
        ask("NIAH / negative", q, [], "niah_neg", {"sector": sector})
    out.close()
    total_s = time.time() - t_all
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    def by_group(g):
        return [r for r in rows if r["group"] == g]
    def stats(rs):
        if not rs:
            return {}
        ts = sorted(r["sec"] for r in rs)
        return {"n": len(rs), "median_s": round(ts[len(ts)//2], 3),
                "p95_s": round(ts[min(len(ts)-1, int(len(ts)*0.95))], 3),
                "max_s": round(ts[-1], 3), "mean_s": round(sum(ts)/len(ts), 3)}
    summary = {
        "scale": args.scale, "archive": args.archive, "data": args.data,
        "meta": args.meta, "timeout": args.timeout, "init_s": round(init_s, 3),
        "first_query_s": first_q, "total_s": round(total_s, 2), "peak_rss_mb": round(rss_mb, 1),
        "bible_closed": {"n": len(by_group("bible_closed")),
                         "pass": sum(r["verdict"] == "PASS" for r in by_group("bible_closed")),
                         "latency": stats([r for r in by_group("bible_closed") if r["idx"] > 1]),
                         "latency_all": stats(by_group("bible_closed"))},
        "bible_open": {"n": len(by_group("bible_open")),
                       "verdicts": dict(collections.Counter(r["verdict"] for r in by_group("bible_open"))),
                       "latency": stats([r for r in by_group("bible_open") if r["idx"] > 1])},
        "niah": {"n": len(by_group("niah")),
                 "verdicts": dict(collections.Counter(r["verdict"] for r in by_group("niah"))),
                 "latency": stats([r for r in by_group("niah") if r["idx"] > 1]),
                 "latency_all": stats(by_group("niah"))},
        "niah_neg": {"n": len(by_group("niah_neg")),
                     "verdicts": dict(collections.Counter(r["verdict"] for r in by_group("niah_neg"))),
                     "latency": stats(by_group("niah_neg"))},
    }
    json.dump(summary, open(args.out + ".summary.json", "w"), indent=1)
    print("SUMMARY", json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
