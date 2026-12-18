#!/usr/bin/env python3
"""Full-run LongMemEval evaluator over the oracle slice.

Runs every case in an isolated worker (one process per case, one directory
per case, one organ archive per case), writes each finished row to
``<work>/rows.jsonl`` as it arrives, and reports exact EM/F1 per question
type plus the abstention split. A case that crashes or hangs becomes an
error row instead of killing the run, and a re-run with ``--resume`` skips
the cases already in ``rows.jsonl``.

Honest scope: importing longmemeval_run sets REBAR_DECODER=0, so this
measures the deterministic QA track (consumer + facts layer), not the
neural decoder. Grading is normalized EM/F1, not the official LLM judge;
``--sample`` gives a deterministic type-balanced slice for smoke runs.

Run: python3 qa_bench.py [--limit N] [--workers W] [--out qa_bench.json]
"""
import argparse
import functools
import json
import multiprocessing
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import longmemeval_run as L  # noqa: E402  (sets REBAR_DECODER=0)


def select_cases(cases, limit=None, sample=None, qids=None, seed=0):
    picked = list(cases)
    if qids:
        wanted = set(qids)
        known = {q["question_id"] for q in picked}
        missing = wanted - known
        if missing:
            raise SystemExit("unknown question ids: %s" % sorted(missing))
        picked = [q for q in picked if q["question_id"] in wanted]
    if sample:
        picked = stratified_sample(picked, sample, seed=seed)
    if limit:
        picked = picked[:limit]
    return picked


def stratified_sample(cases, n, seed=0):
    """Deterministic, type-balanced subsample of n cases."""
    if n >= len(cases):
        return list(cases)
    import random
    rng = random.Random(seed)
    by_type = {}
    for q in cases:
        by_type.setdefault(q["question_type"], []).append(q)
    for bucket in by_type.values():
        rng.shuffle(bucket)
    order = sorted(by_type)
    picked = []
    while len(picked) < n:
        progressed = False
        for t in order:
            if by_type[t] and len(picked) < n:
                picked.append(by_type[t].pop())
                progressed = True
        if not progressed:
            break
    return picked


def _run_job(job, work, timeout):
    """Pool entry point: a job is one (index, case) tuple."""
    index, q = job
    return L.run_case(index, q, work, timeout=timeout)


def _exec(jobs, workers, work, timeout):
    """Yield rows, one fresh process per case when workers > 1."""
    if workers <= 1:
        for index, q in jobs:
            yield L.run_case(index, q, work, timeout=timeout)
        return
    # spawn, not fork: a worker must not inherit the parent's tool-server
    # pipes (or any live archive handle) from a previous in-process run.
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=workers, maxtasksperchild=1) as pool:
        fn = functools.partial(_run_job, work=work, timeout=timeout)
        it = pool.imap_unordered(fn, jobs, chunksize=1)
        while True:
            try:
                # the worker's own deadline fires first; this is the
                # backstop for a call that cannot be interrupted
                row = it.next(timeout=timeout + 60)
            except StopIteration:
                return
            except multiprocessing.TimeoutError:
                raise RuntimeError(
                    "a worker stopped responding for %ss" % (timeout + 60))
            yield row


def run(limit=None, workers=4, work=None, sample=None, qids=None,
        timeout=600, resume=False, validate=True, log=print):
    """Run the selected cases; return (summary, rows).

    ``summary['work']`` is the scratch root that was used.
    """
    cases = L.load_cases()
    if validate:
        errors, warnings = L.validate_cases(cases)
        for w in warnings:
            log("DATA-WARN %s" % w)
        if errors:
            raise SystemExit("dataset problems:\n  " + "\n  ".join(errors))
    picked = select_cases(cases, limit=limit, sample=sample, qids=qids)
    work = work or tempfile.mkdtemp(
        prefix="lme_qa_", dir=os.environ.get("TMPDIR"))
    os.makedirs(work, exist_ok=True)
    rows_path = os.path.join(work, "rows.jsonl")
    rows = []
    if resume and os.path.exists(rows_path):
        with open(rows_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue  # a torn last line from a killed run
        expected = {q["question_id"] for q in picked}
        stray = {r["qid"] for r in rows} - expected
        if stray:
            log("RESUME-WARN dropping %d rows outside this selection "
                "(%s); rows.jsonl keeps them" % (len(stray),
                                                 ", ".join(sorted(stray)[:3])))
            rows = [r for r in rows if r["qid"] in expected]
    done = {r["qid"] for r in rows}
    jobs = [(i, q) for i, q in enumerate(picked)
            if q["question_id"] not in done]
    started = time.time()
    attempts = 0
    with open(rows_path, "a" if resume else "w", encoding="utf-8") as out:
        while jobs and attempts < 3:
            attempts += 1
            finished = set()
            try:
                for row in _exec(jobs, workers, work, timeout):
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.append(row)
                    finished.add(row["index"])
            except Exception as exc:  # a dead pool: keep what finished
                log("RUN-ERROR %s: %s" % (type(exc).__name__, exc))
            jobs = [(i, q) for i, q in jobs if i not in finished]
    rows.sort(key=lambda r: r.get("index", 0))
    summary = L.summarise(rows)
    summary["work"] = work
    summary["elapsed_s"] = round(time.time() - started, 1)
    summary["requested"] = len(picked)
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0,
                    help="first N cases (0 = all)")
    ap.add_argument("--workers", type=int, default=4,
                    help="isolated worker processes (1 = serial in-process)")
    ap.add_argument("--sample", type=int, default=0,
                    help="deterministic type-balanced N-case slice")
    ap.add_argument("--qid", action="append", default=None,
                    help="only this question id (repeatable)")
    ap.add_argument("--timeout", type=float, default=600,
                    help="per-case wall clock limit in seconds")
    ap.add_argument("--work", default=None,
                    help="scratch root (default: a fresh temp dir)")
    ap.add_argument("--resume", action="store_true",
                    help="skip cases already in <work>/rows.jsonl")
    ap.add_argument("--out", default=None,
                    help="result JSON (default: <work>/qa_bench.json)")
    args = ap.parse_args(argv)
    summary, rows = run(limit=args.limit or None, workers=args.workers,
                        work=args.work, sample=args.sample or None,
                        qids=args.qid, timeout=args.timeout,
                        resume=args.resume)
    L.print_summary(summary)
    diag = L.diagnose(rows)
    L.print_diagnostics(diag)
    out = args.out or os.path.join(summary["work"], "qa_bench.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "diagnostics": diag, "rows": rows},
                  fh, indent=1)
    print("wrote %s" % out)
    print("QA-BENCH-DONE")
    return 0 if summary["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
