#!/usr/bin/env python3
"""Round-level retrieval measurement on the LongMemEval oracle slice.

The round layer (organ-rs/src/rounds.rs) indexes a session as rounds - a
user turn plus the turns answering it - and can expand a query with
deterministic key/fact/time postings and neighbour rounds under a byte
budget. This harness measures what that buys on the real oracle cases,
against the section-level search it derives from:

  * session recall   - gold sessions retrieved / gold sessions,
  * round precision  - retrieved rounds that belong to a gold session,
  * turn recall      - turns of a gold session covered by a hit / its turns,
  * gold kept        - cases where every gold session has a hit (strict)
                       and where at least one does (any),
  * budget drops     - neighbour rounds refused by the byte budget,
  * latency / RSS    - per-query wall time and the daemon's peak RSS.

Every case is an isolated archive built from the session documents of the
oracle haystack; the same case is asked through `search` and through
`rounds-search` over one long-lived `serve` daemon, so the comparison is
paired. Nothing is trained or tuned here and the gold is only read for
scoring - the round index itself never sees it.

Run:
  python3 tool_system/lme_rounds_eval.py --limit 100
  python3 tool_system/lme_rounds_eval.py --sample 100 --split heldout
"""
import argparse
import collections
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.environ.get("REBAR_LME_DATA", "/data/longmemeval/data/longmemeval_oracle.json")


def organ_bin(explicit=None):
    if explicit:
        return explicit
    env = os.environ.get("REBAR_ORGAN_RS_BIN")
    if env:
        return env
    for prof in ("release", "debug"):
        p = os.path.join(ROOT, "organ-rs", "target", prof, "rebar-organ")
        if os.path.exists(p):
            return p
    raise SystemExit("no rebar-organ binary: build organ-rs or set REBAR_ORGAN_RS_BIN")


def session_markdown(sid, date, turns):
    from organ.consumer.ingest import session_markdown as sm
    raw = sm(sid, date, turns)
    return raw.decode("latin-1") if isinstance(raw, (bytes, bytearray)) else str(raw)


def split_of(qid, seed=0):
    """Stable 80/20 split by question id hash (same idea as qa_bench)."""
    import hashlib
    h = hashlib.sha256(("%s:%d" % (qid, seed)).encode()).hexdigest()
    return "heldout" if int(h[:8], 16) % 5 == 0 else "dev"


def select(cases, args):
    if args.qid:
        wanted = set(args.qid)
        cases = [q for q in cases if q["question_id"] in wanted]
    if args.split != "all":
        cases = [q for q in cases if split_of(q["question_id"], args.seed) == args.split]
    if args.sample:
        import random
        rng = random.Random(args.seed)
        by = collections.defaultdict(list)
        for q in cases:
            by[q["question_type"]].append(q)
        for bucket in by.values():
            rng.shuffle(bucket)
        order = sorted(by)
        picked = []
        while len(picked) < args.sample and any(by[t] for t in order):
            for t in order:
                if by[t] and len(picked) < args.sample:
                    picked.append(by[t].pop())
        cases = picked
    if args.limit:
        cases = cases[:args.limit]
    return cases


def norm_id(s):
    """The archive stores doc ids lowercased (the Rust organ's id rule)."""
    return str(s).lower()


def turn_of(section):
    last = str(section).rsplit(" > ", 1)[-1]
    tok = last.split()[0] if last.split() else ""
    return int(tok) if tok.isdigit() else None


def start_daemon(binary, archive):
    p = subprocess.Popen([binary, "serve", archive], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, bufsize=1)
    p.stdin.write(json.dumps({"op": "ping"}) + "\n")
    p.stdin.flush()
    hello = p.stdout.readline()
    if "ok" not in hello:
        p.kill()
        raise RuntimeError("daemon ping failed")
    return p


def call(proc, obj):
    t0 = time.perf_counter()
    proc.stdin.write(json.dumps(obj) + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    dt = time.perf_counter() - t0
    if not line:
        raise RuntimeError("daemon closed")
    return json.loads(line), dt


def peak_rss_kb(pid):
    try:
        for line in open("/proc/%d/status" % pid, encoding="latin-1"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def run_case(q, binary, work, args):
    folder = os.path.join(work, "case_%s" % q["question_id"])
    shutil.rmtree(folder, ignore_errors=True)
    archive = os.path.join(folder, "archive")
    os.makedirs(folder, exist_ok=True)
    dates = q.get("haystack_dates") or []
    ids = q.get("haystack_session_ids") or []
    sessions = q.get("haystack_sessions") or []
    n_turns = {}
    doc_ids = []
    if not sessions:
        return None
    gold_raw = [norm_id(g) for g in (q.get("answer_session_ids") or [])]
    pairs = [(norm_id(ids[si]) if si < len(ids) else ("s%03d" % si),
              dates[si] if si < len(dates) else "unknown date", sess)
             for si, sess in enumerate(sessions)]
    # Counterfactuals of the same case, like qa_bench's --variant: masked
    # removes the evidence sessions (does the answer still leak in from
    # elsewhere?), shuffled reverses their order (is retrieval positional?).
    if args.variant == "masked":
        pairs = [p for p in pairs if p[0] not in set(gold_raw)]
    elif args.variant == "shuffled":
        pairs.reverse()
    subprocess.run([binary, "init", archive, "--shards", "1"], check=True,
                   capture_output=True, text=True)
    for si, (sid, dt, sess) in enumerate(pairs):
        path = os.path.join(folder, "s%03d.md" % si)
        with open(path, "w", encoding="latin-1") as fh:
            fh.write(session_markdown(sid, dt, sess))
        subprocess.run([binary, "ingest", archive, path, "--id", sid], check=True,
                       capture_output=True, text=True)
        doc_ids.append(sid)
        n_turns[sid] = sum(1 for t in sess if str(t.get("content", "")).strip())
    gold = [g for g in gold_raw if g in doc_ids]
    proc = start_daemon(binary, archive)
    try:
        # warm the round sidecar: the first call builds and persists it
        _, build_s = call(proc, {"op": "rounds", "action": "rebuild"})
        search_lat, rounds_lat = [], []
        base_hits = None
        round_hits = None
        round_meta = None
        for _ in range(args.repeat):
            base, dt = call(proc, {"op": "search", "query": q["question"], "k": args.k})
            search_lat.append(dt)
            res, dt = call(proc, {"op": "rounds", "query": q["question"], "k": args.k,
                                  "neighbors": args.neighbors, "budget": args.budget,
                                  "expand": not args.no_expand, "time": not args.no_time})
            rounds_lat.append(dt)
            base_hits, round_hits, round_meta = base, res["hits"], res
        rss = peak_rss_kb(proc.pid)
    finally:
        proc.kill()
        proc.wait()
    gold_set = set(gold)

    base_sessions = []
    base_turns = collections.defaultdict(set)
    for h in base_hits or []:
        sid = h.get("doc_id")
        if sid not in base_sessions:
            base_sessions.append(sid)
        t = turn_of(h.get("section", ""))
        if t is not None:
            base_turns[sid].add(t)
    round_sessions = []
    round_turns = collections.defaultdict(set)
    gold_rounds = 0
    gold_bytes = 0
    for h in round_hits or []:
        r = h["round"]
        sid = r["doc_id"]
        if sid not in round_sessions:
            round_sessions.append(sid)
        for t in range(r["turn_start"], r["turn_end"] + 1):
            round_turns[sid].add(t)
        if sid in gold_set:
            gold_rounds += 1
            gold_bytes += max(0, r["end"] - r["start"])

    def recall(found):
        return len(gold_set & set(found)) / len(gold_set) if gold_set else 0.0

    def turn_recall(turns):
        if not gold_set:
            return 0.0
        vals = []
        for g in gold_set:
            n = n_turns.get(g, 0)
            vals.append(min(1.0, len(turns.get(g, ())) / n) if n else 0.0)
        return sum(vals) / len(vals)

    def strict(found):
        return 1.0 if gold_set and gold_set <= set(found) else 0.0

    def any_gold(found):
        return 1.0 if gold_set & set(found) else 0.0

    # Masked-evidence leakage: with the gold sessions removed, does a
    # retrieved session still contain the gold answer verbatim?
    answer_leak = 0
    if args.variant == "masked" and gold_raw:
        def norm_text(x):
            return " ".join(str(x).lower().split())
        ga = norm_text(q.get("answer", ""))
        if len(ga) >= 4:
            texts = {sid: norm_text(" ".join(str(t.get("content", "")) for t in sess))
                     for sid, _, sess in pairs}
            answer_leak = int(any(ga in texts.get(h["round"]["doc_id"], "")
                                  for h in (round_hits or [])))
    row = {
        "qid": q["question_id"], "type": q["question_type"], "abst": "_abs" in q["question_id"],
        "variant": args.variant, "answer_leak": answer_leak,
        "n_sessions": len(pairs), "n_gold": len(gold_set),
        "n_turns": sum(n_turns.values()),
        "base_session_recall": recall(base_sessions),
        "round_session_recall": recall(round_sessions),
        "base_turn_recall": turn_recall(base_turns),
        "round_turn_recall": turn_recall(round_turns),
        "base_strict": strict(base_sessions), "round_strict": strict(round_sessions),
        "base_any": any_gold(base_sessions), "round_any": any_gold(round_sessions),
        "round_precision": (gold_rounds / len(round_hits)) if round_hits else 0.0,
        "gold_rounds": gold_rounds, "gold_bytes": gold_bytes,
        "n_round_hits": len(round_hits or []),
        "base_hits": len(base_hits or []),
        "neighbors_added": round_meta.get("neighbors_added", 0),
        "neighbor_bytes": round_meta.get("neighbor_bytes", 0),
        "dropped_by_budget": round_meta.get("dropped_by_budget", 0),
        "expanded_rounds": round_meta.get("expanded_rounds", 0),
        "matched_keys": round_meta.get("matched_keys", 0),
        "matched_facts": round_meta.get("matched_facts", 0),
        "window": round_meta.get("window"),
        "search_ms": 1000 * statistics.median(search_lat),
        "rounds_ms": 1000 * statistics.median(rounds_lat),
        "build_ms": 1000 * build_s,
        "rss_kb": rss,
    }
    shutil.rmtree(folder, ignore_errors=True)
    return row


def summarize(rows, stream=sys.stdout):
    def mean(key, rs=None):
        rs = rows if rs is None else rs
        return (sum(r[key] for r in rs) / len(rs)) if rs else 0.0

    n = len(rows)
    print("cases %d  gold sessions %.1f/case  turns %.1f/case" % (
        n, mean("n_gold"), mean("n_turns")), file=stream)
    print("  %-28s %8s %8s" % ("metric", "sections", "rounds"), file=stream)
    for label, b, r in [
        ("session recall", "base_session_recall", "round_session_recall"),
        ("turn recall", "base_turn_recall", "round_turn_recall"),
        ("all gold kept (strict)", "base_strict", "round_strict"),
        ("any gold kept", "base_any", "round_any"),
    ]:
        print("  %-28s %8.3f %8.3f" % (label, mean(b), mean(r)), file=stream)
    print("  %-28s %8s %8.3f" % ("round precision", "-", mean("round_precision")), file=stream)
    print("  %-28s %8s %8.1f" % ("neighbours added", "-", mean("neighbors_added")), file=stream)
    print("  %-28s %8s %8.1f" % ("neighbour bytes", "-", mean("neighbor_bytes")), file=stream)
    print("  %-28s %8s %8.2f" % ("budget drops", "-", mean("dropped_by_budget")), file=stream)
    print("  %-28s %8.1f %8.1f" % ("latency ms (median)", mean("search_ms"), mean("rounds_ms")), file=stream)
    print("  %-28s %8s %8.1f" % ("sidecar build ms", "-", mean("build_ms")), file=stream)
    print("  %-28s %8s %8.0f" % ("daemon peak RSS MB", "-", mean("rss_kb") / 1024.0), file=stream)
    win = sum(1 for r in rows if r["round_session_recall"] > r["base_session_recall"])
    lose = sum(1 for r in rows if r["round_session_recall"] < r["base_session_recall"])
    tie = n - win - lose
    print("  paired session recall: rounds wins %d, loses %d, ties %d" % (win, lose, tie), file=stream)
    if any(r.get("variant") == "masked" for r in rows):
        leak = sum(r["answer_leak"] for r in rows) / len(rows) if rows else 0.0
        print("  masked-evidence answer leak: %.3f (%d/%d cases)" % (
            leak, sum(r["answer_leak"] for r in rows), len(rows)), file=stream)
    print("  by type:", file=stream)
    for t in sorted(set(r["type"] for r in rows)):
        rs = [r for r in rows if r["type"] == t]
        print("    %-26s n=%3d base=%.3f rounds=%.3f turn base=%.3f rounds=%.3f" % (
            t, len(rs), mean("base_session_recall", rs), mean("round_session_recall", rs),
            mean("base_turn_recall", rs), mean("round_turn_recall", rs)), file=stream)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--organ-bin", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--qid", action="append", default=None)
    ap.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--neighbors", type=int, default=1)
    ap.add_argument("--budget", type=int, default=16384)
    ap.add_argument("--no-expand", action="store_true")
    ap.add_argument("--no-time", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--variant", choices=["baseline", "masked", "shuffled"], default="baseline",
                    help="counterfactual: masked removes evidence sessions, shuffled reverses them")
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "lme_rounds_eval"))
    ap.add_argument("--json", default=None, help="write the per-case rows here")
    args = ap.parse_args(argv)
    binary = organ_bin(args.organ_bin)
    cases = select(json.load(open(args.data, encoding="utf-8")), args)
    os.makedirs(args.work, exist_ok=True)
    rows = []
    out = open(args.json, "w", encoding="utf-8") if args.json else None
    try:
        for i, q in enumerate(cases):
            row = run_case(q, binary, args.work, args)
            if row is None:
                continue
            rows.append(row)
            if out:
                out.write(json.dumps(row) + "\n")
                out.flush()
            if (i + 1) % 10 == 0:
                print("... %d/%d" % (i + 1, len(cases)), file=sys.stderr)
    finally:
        if out:
            out.close()
        shutil.rmtree(args.work, ignore_errors=True)
    summarize(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
