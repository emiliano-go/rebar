#!/usr/bin/env python3
"""Full-run LongMemEval evaluator over the oracle slice.

Runs every case in an isolated worker (one process per case, one directory
per case, one organ archive per case), writes each finished row to
``<work>/rows.jsonl`` as it arrives, and reports exact EM/F1 per question
type plus the abstention split. A case that crashes or hangs becomes an
error row instead of killing the run, and a re-run with ``--resume`` skips
the cases already in ``rows.jsonl``.

Honest scope: the deterministic QA track (consumer + facts layer) is the
default; ``--decoder 1`` opts the neural intent decoder in. Grading is
normalized EM/F1, not the official LLM judge; ``--sample`` gives a
deterministic type-balanced slice for smoke runs.

``--judge`` adds the LongMemEval judge harness (``lme_judge.py``) beside the
EM/F1 headline: the official per-type judge prompts with either an
OpenAI-compatible backend or a conservative local proxy that is always
labelled an approximation.  EM/F1/gold are never touched by it.

Generalization probes (``--variant``) are counterfactuals of the same
cases, graded with the same scorer and paired on the base question id:
``masked``/``masked_turns`` remove the evidence, ``shuffled`` reorders the
sessions, ``noise`` adds an irrelevant session.  A correct ``masked``
answer is an anti-benchmaxxing signal, and ``--split heldout`` is a stable
20% slice that is never part of the dev split.

``--repeat N`` runs the same selection N times and reports determinism
(per-field flips, per-type flips, metric spread), because a benchmark whose
verdict flips between identical runs cannot support a comparison.
``--compare PREV.json --gate`` pairs the new report with an earlier one and
exits 3 when EM, judge accuracy or a per-type EM regresses past the
tolerance (optionally widened by the measured noise).

Run: python3 qa_bench.py [--limit N] [--workers W] [--variant all]
     [--split heldout] [--repeat 2] [--compare prev.json --gate]
     [--out qa_bench.json]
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
import lme_judge as J  # noqa: E402
import lme_report as R  # noqa: E402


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


def _job_key(q):
    """The (row qid, seed, repeat) a job writes; used for resume."""
    qid = (q["_base_qid"] if q.get("_variant", "baseline") == "baseline"
           else "%s::%s" % (q["_base_qid"], q["_variant"]))
    return qid, q.get("_seed", 0), q.get("_repeat", 0)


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
    # REBAR_LME_POOL selects the process model:
    #   reuse      one long-lived worker, client closed between cases
    #              (default: measured 100 cases with identical rows, -14% CPU)
    #   spawn      one fresh interpreter per case (strictest isolation)
    #   forkserver fresh worker forked from a preloaded server (same isolation,
    #              imports paid once)
    method = os.environ.get("REBAR_LME_POOL", "reuse")
    ctx = multiprocessing.get_context(
        "forkserver" if method == "forkserver" else "spawn")
    with ctx.Pool(processes=workers,
                  maxtasksperchild=None if method == "reuse" else 1) as pool:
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


def _variant_jobs(picked, variants, seed, repeats=1):
    """(index, case) jobs for every requested variant and repeat of a case."""
    kinds = []
    for v in variants or ("baseline",):
        for kind in (("baseline",) + L.VARIANT_KINDS if v == "all" else (v,)):
            if kind not in kinds:
                kinds.append(kind)
    jobs = []
    for q in picked:
        for kind in kinds:
            for rep in range(max(1, int(repeats))):
                case = L.make_variant(q, kind, seed=seed)
                case["_repeat"] = rep
                jobs.append((len(jobs), case))
    return jobs


def run(limit=None, workers=4, work=None, sample=None, qids=None,
        timeout=600, resume=False, validate=True, variants=None,
        split="all", seed=0, judge=None, judge_sample=None, repeat=1,
        log=print):
    """Run the selected cases; return (summary, rows).

    ``variants`` is a list of baseline/masked/masked_turns/shuffled/noise
    (or ``all``).  The headline summary is the baseline rows; every other
    variant is reported through ``summary['generalization']``, paired on
    the base question id.  ``summary['work']`` is the scratch root used.
    """
    cases = L.load_cases()
    if validate:
        errors, warnings = L.validate_cases(cases)
        for w in warnings:
            log("DATA-WARN %s" % w)
        if errors:
            raise SystemExit("dataset problems:\n  " + "\n  ".join(errors))
    picked = L.split_cases(
        select_cases(cases, limit=limit, sample=sample, qids=qids), split)
    jobs = _variant_jobs(picked, variants, seed, repeats=repeat)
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
        expected = {_job_key(q) for _, q in jobs}
        stray = [r for r in rows
                 if (r["qid"], r.get("seed", 0), r.get("repeat", 0))
                 not in expected]
        if stray:
            log("RESUME-WARN dropping %d rows outside this selection; "
                "rows.jsonl keeps them" % len(stray))
            rows = [r for r in rows if r not in stray]
    done = {(r["qid"], r.get("seed", 0), r.get("repeat", 0)) for r in rows}
    todo = [(i, q) for i, q in jobs if _job_key(q) not in done]
    started = time.time()
    attempts = 0
    with open(rows_path, "a" if resume else "w", encoding="utf-8") as out:
        while todo and attempts < 3:
            attempts += 1
            finished = set()
            try:
                for row in _exec(todo, workers, work, timeout):
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    rows.append(row)
                    finished.add(row["index"])
            except Exception as exc:  # a dead pool: keep what finished
                log("RUN-ERROR %s: %s" % (type(exc).__name__, exc))
            todo = [(i, q) for i, q in todo if i not in finished]
    rows.sort(key=lambda r: r.get("index", 0))
    base_rows = [r for r in rows if r.get("variant") == "baseline"
                 and not r.get("repeat")]
    summary = L.summarise(base_rows or rows)
    summary["headline_variant"] = "baseline" if base_rows else (
        rows[0].get("variant") if rows else "baseline")
    # Repeats are identical probes; pairing them would count one case twice.
    summary["generalization"] = L.generalization_report(
        [r for r in rows if not r.get("repeat")])
    summary["work"] = work
    summary["elapsed_s"] = round(time.time() - started, 1)
    summary["requested"] = len(jobs)
    summary["split"] = split
    summary["seed"] = seed
    summary["repeat"] = max(1, int(repeat))
    summary["variants"] = sorted({r.get("variant") for r in rows})
    summary["run_meta"] = {
        "schema": R.SCHEMA, "harness": "qa_bench",
        "dataset_sha256": R.dataset_digest(cases),
        "split": split, "seed": seed, "variants": summary["variants"],
        # One repeat is one selection; the repeat count is carried beside it,
        # so a repeated run stays comparable with a single run.
        "requested": len(jobs) // max(1, int(repeat)),
        "repeat": max(1, int(repeat)),
    }
    if repeat > 1:
        runs = [[r for r in rows
                 if r.get("variant") == "baseline"
                 and int(r.get("repeat") or 0) == i] for i in range(repeat)]
        summary["determinism"] = R.determinism(runs)
    if judge is not None:
        # Judge the headline rows only: variants are generalization probes and
        # an API judge would multiply their cost for no headline gain.
        targets = base_rows or [r for r in rows if not r.get("repeat")]
        judged, judge_summary = J.judge_rows(targets, judge, sample=judge_sample)
        by_key = {(r["qid"], r.get("seed", 0), r.get("repeat", 0)): r
                  for r in judged}
        rows = [by_key.get((r["qid"], r.get("seed", 0), r.get("repeat", 0)), r)
                for r in rows]
        summary["judge"] = judge_summary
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
    ap.add_argument("--variant", action="append", default=None,
                    choices=["baseline", "masked", "masked_turns",
                             "shuffled", "noise", "all"],
                    help="generalization probe (repeatable; all = every kind)")
    ap.add_argument("--split", choices=["all", "dev", "heldout"],
                    default="all",
                    help="stable 20%% held-out split (default all)")
    ap.add_argument("--seed", type=int, default=0,
                    help="deterministic variant seed")
    ap.add_argument("--timeout", type=float, default=600,
                    help="per-case wall clock limit in seconds")
    ap.add_argument("--work", default=None,
                    help="scratch root (default: a fresh temp dir)")
    ap.add_argument("--resume", action="store_true",
                    help="skip cases already in <work>/rows.jsonl")
    ap.add_argument("--out", default=None,
                    help="result JSON (default: <work>/qa_bench.json)")
    ap.add_argument("--judge", choices=["none", "local", "api"], default=None,
                    help="LongMemEval judge backend (default: "
                         "REBAR_LME_JUDGE_BACKEND or none)")
    ap.add_argument("--judge-model", default=None,
                    help="judge model id (default: REBAR_LME_JUDGE_MODEL or "
                         "the official gpt-4o-2024-08-06)")
    ap.add_argument("--judge-base-url", default=None,
                    help="OpenAI-compatible root; point it at a local server "
                         "for a local judge model")
    ap.add_argument("--judge-sample", type=int, default=0,
                    help="stratified rows for the proxy agreement/kappa check "
                         "(0 = every judged row)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the selection N times and report determinism")
    ap.add_argument("--compare", default=None,
                    help="previous report JSON to compare against")
    ap.add_argument("--gate", action="store_true",
                    help="fail (exit 3) when the comparison regresses")
    ap.add_argument("--max-em-drop", type=float, default=0.02,
                    help="allowed overall EM drop in the gate")
    ap.add_argument("--max-judge-drop", type=float, default=0.05,
                    help="allowed judge-accuracy drop in the gate")
    ap.add_argument("--max-type-em-drop", type=float, default=None,
                    help="allowed per-type EM drop (default: the overall)")
    ap.add_argument("--noise-factor", type=float, default=0.0,
                    help="widen the gate by this many measured-noise spreads")
    ap.add_argument("--answer", default=None,
                    help="override REBAR_FUSION_ANSWER for this run "
                         "(adds optional modes; verify,render,trace always "
                         "run)")
    ap.add_argument("--decoder", choices=("0", "1"), default=None,
                    help="override REBAR_DECODER for this run (the neural "
                         "intent decoder; needs a checkpoint and the Rust "
                         "library in the server's environment)")
    ap.add_argument("--fusion", default=None,
                    help="override REBAR_FUSION for this run (fused decode "
                         "modes; grammar,trace always run)")
    args = ap.parse_args(argv)
    if args.answer is not None:
        os.environ["REBAR_FUSION_ANSWER"] = args.answer
    # The runner pins REBAR_DECODER to 0 at import; REBAR_LME_DECODER is the
    # opt-in every worker reads after that pin, so it must be set before the
    # pool is spawned.
    if args.decoder is not None:
        os.environ["REBAR_LME_DECODER"] = args.decoder
    if args.fusion is not None:
        os.environ["REBAR_FUSION"] = args.fusion
    backend = J.make_backend(args.judge, model=args.judge_model,
                             base_url=args.judge_base_url)
    harness = J.JudgeHarness(backend) if backend else None
    summary, rows = run(limit=args.limit or None, workers=args.workers,
                        work=args.work, sample=args.sample or None,
                        qids=args.qid, timeout=args.timeout,
                        resume=args.resume, variants=args.variant,
                        split=args.split, seed=args.seed, judge=harness,
                        judge_sample=args.judge_sample or None,
                        repeat=args.repeat)
    L.print_summary(summary)
    J.print_judge_summary(summary.get("judge"), summary)
    base_rows = [r for r in rows if r.get("variant") == "baseline"
                 and not r.get("repeat")]
    diag = L.diagnose(base_rows or rows)
    L.print_diagnostics(diag)
    L.print_generalization(summary["generalization"])
    if summary.get("determinism"):
        R.print_determinism(summary["determinism"])
    cases = L.load_cases()
    summary["clusters"] = R.cluster_errors(base_rows or rows, cases)
    summary["headroom"] = R.headroom(base_rows or rows, cases)
    R.print_headroom(summary["headroom"])
    out = args.out or os.path.join(summary["work"], "qa_bench.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "diagnostics": diag, "rows": rows},
                  fh, indent=1)
    print("wrote %s" % out)
    gate_result = None
    if args.compare:
        prev = json.load(open(args.compare, encoding="utf-8"))
        comparison = R.compare(
            prev, {"summary": summary, "rows": rows},
            noise=summary.get("determinism"),
            name_a=args.compare, name_b=out)
        if args.gate:
            gate_result = R.gate(
                comparison, max_em_drop=args.max_em_drop,
                max_judge_drop=args.max_judge_drop,
                max_type_em_drop=args.max_type_em_drop,
                noise_factor=args.noise_factor)
        R.print_comparison(comparison, gate_result)
    print("QA-BENCH-DONE")
    if gate_result is not None and not gate_result["pass"]:
        return 3
    return 0 if not any(r.get("error") for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
