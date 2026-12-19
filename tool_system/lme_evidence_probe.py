#!/usr/bin/env python3
"""Evidence-shape probe for LongMemEval retrieval, without a decoder.

For every selected case this runs the real deterministic QA pipeline
(``longmemeval_run.run_case``: ingest, teach, ask) and records what the
retrieval layer actually handed to the answer code.  The recording is a
monkeypatch of each consumer module's ``ranked_spans`` binding, so nothing in
the pipeline changes and no extra retrieval call is made.

Reported per case and aggregated per question type:

    answer-session recall   retrieved sessions (by span file name) that
                            carry a ``has_answer`` turn / evidence sessions
    evidence-turn recall    retrieved turn ordinals that are marked turns
    gold kept               the gold answer is a token subsequence of any
                            retrieved span text, of the top span, and of the
                            context-package excerpts
    top-1 in evidence       the first span comes from an evidence session
    budget pressure         package evidence count and dropped_by_budget

It also prints the fused-answer record the pipeline returned (matched /
missed fields) so a policy run can be compared with a policy-off run.

Run: python3 lme_evidence_probe.py [--sample N] [--limit N] [--qid ID]
     [--split all|dev|heldout] [--work DIR] [--out FILE]
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import longmemeval_run as L  # noqa: E402  (sets REBAR_DECODER=0)

TRACE = []


def _record(query, pkg):
    pkg = pkg or {}
    evidence = pkg.get("evidence") or []
    return {
        "query": str(query or ""),
        "pkg_evidence": [{"doc_id": e.get("doc_id"), "section": e.get("section") or "",
                          "excerpt": e.get("excerpt") or "",
                          "truncated": bool(e.get("truncated"))} for e in evidence],
        "dropped": int(((pkg.get("verification") or {}).get("dropped_by_budget") or 0)),
        "conflicts": len((pkg.get("verification") or {}).get("conflicts") or []),
    }


# The consumer runs inside the MCP tool-server child, so an in-process
# monkeypatch cannot see it.  The probe puts this directory on PYTHONPATH;
# site loads sitecustomize in the child, which installs an import hook that
# wraps RustOrgan.context_package and appends one JSON line per retrieval to
# REBAR_LME_TRACE_OUT.  Nothing in the child's behaviour changes.
_SITECUSTOMIZE = r"""
import importlib.util, json, os, sys

_OUT = os.environ.get("REBAR_LME_TRACE_OUT")
if _OUT:
    import importlib.machinery

    def _patch(module):
        cls = getattr(module, "RustOrgan", None)
        if cls is None or getattr(cls, "_lme_traced", False):
            return
        _orig = cls.context_package

        def context_package(self, query=None, k=20, doc_ids=None, budget=32768,
                            intent="answer", refs=None, include_versions=False):
            pkg = _orig(self, query=query, k=k, doc_ids=doc_ids,
                        budget=budget, intent=intent, refs=refs,
                        include_versions=include_versions)
            try:
                ev = (pkg or {}).get("evidence") or []
                ver = (pkg or {}).get("verification") or {}
                row = {"archive": self.archive, "query": str(query or ""),
                       "k": int(k), "budget": int(budget),
                       "intent": str(intent),
                       "evidence": [{"doc_id": e.get("doc_id"),
                                     "section": e.get("section") or "",
                                     "excerpt": e.get("excerpt") or "",
                                     "truncated": bool(e.get("truncated"))}
                                    for e in ev],
                       "dropped": int(ver.get("dropped_by_budget") or 0),
                       "conflicts": len(ver.get("conflicts") or [])}
                with open(_OUT, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
            except Exception:
                pass
            return pkg

        cls.context_package = context_package
        cls._lme_traced = True

    class _Finder:
        def find_spec(self, fullname, path=None, target=None):
            # the consumer is imported both as organ.consumer.rust_organ and
            # flat as rust_organ depending on the entry point: patch either.
            if not fullname.endswith("rust_organ") or fullname in sys.modules:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                return None
            loader = spec.loader

            class _Loader:
                def create_module(self, spec):
                    return loader.create_module(spec)

                def exec_module(self, module):
                    loader.exec_module(module)
                    _patch(module)

            spec.loader = _Loader()
            return spec

    sys.meta_path.insert(0, _Finder())
"""


def install_trace(work):
    """Write the child-side tracer; return the trace file path."""
    tradir = os.path.join(work, "_trace")
    os.makedirs(tradir, exist_ok=True)
    with open(os.path.join(tradir, "sitecustomize.py"), "w", encoding="utf-8") as fh:
        fh.write(_SITECUSTOMIZE)
    out = os.path.join(work, "trace.jsonl")
    os.environ["REBAR_LME_TRACE_OUT"] = out
    parts = [tradir] + [p for p in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(parts)
    return out


def _job(payload):
    """Pool entry point: one (index, case) in its own process."""
    index, q, work, timeout = payload
    return L.run_case(index, q, work, timeout=timeout)


def _read_trace(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
    except OSError:
        pass
    return rows


_SESS_RE = re.compile(r"\bs(\d{3})\b")
_ORD_RE = re.compile(r">\s*(\d+)\s+(?:User|Assistant)\b", re.I)


def _session_of(name):
    m = _SESS_RE.search(str(name))
    return int(m.group(1)) if m else None


def _ordinal_of(section):
    m = _ORD_RE.search(str(section))
    return int(m.group(1)) if m else None


def _turn_ordinals(session):
    """haystack turn index -> heading ordinal.

    ``session_markdown`` numbers turns over the turns it writes, and it
    skips a turn with empty content, so the ordinal in a heading is not
    always the index in ``haystack_sessions``. Comparing the two directly
    under-counts evidence in a session that has an empty turn; this replays
    the writer's numbering instead.
    """
    out, n = {}, 0
    for ti, turn in enumerate(session or []):
        if not str((turn or {}).get("content", "")).strip():
            continue
        out[ti] = n
        n += 1
    return out


def _subseq(needle, hay):
    n, h = needle.split(), hay.split()
    if not n:
        return True
    return any(h[i:i + len(n)] == n for i in range(max(0, len(h) - len(n) + 1)))


def analyse(q, row, trace):
    sessions = q.get("haystack_sessions") or []
    ev_sessions, ev_turns = set(), set()
    for si, sess in enumerate(sessions):
        ordinals = _turn_ordinals(sess)
        for ti, turn in enumerate(sess or []):
            if turn.get("has_answer"):
                ev_sessions.add(si)
                if ti in ordinals:
                    ev_turns.add((si, ordinals[ti]))
    got_sessions, got_turns = set(), set()
    texts, pkg_texts = [], []
    dropped = 0
    conflicts = 0
    for call in trace:
        if str(call.get("query") or "").lower().startswith(
                ("remember that", "yes")):
            continue          # a teaching call, not a question retrieval
        for ev in call["evidence"]:
            si = _session_of(ev["doc_id"])
            if si is None:
                si = _session_of(ev["section"])
            if si is not None:
                got_sessions.add(si)
            od = _ordinal_of(ev["section"])
            if si is not None and od is not None:
                got_turns.add((si, od))
            pkg_texts.append(ev["excerpt"])
            texts.append(ev["excerpt"])
        dropped += call["dropped"]
        conflicts += call["conflicts"]
    gold = L.norm(q.get("answer") or "")
    ask = [c for c in trace if not str(c.get("query") or "").lower().startswith(
        ("remember that", "yes"))]
    top = ask[0]["evidence"][0] if ask and ask[0]["evidence"] else None
    top_si = None
    if top:
        top_si = _session_of(top["doc_id"])
        if top_si is None:
            top_si = _session_of(top["section"])
    n_ev = max(1, len(ev_sessions))
    n_et = max(1, len(ev_turns))
    return {
        "qid": q.get("question_id"), "type": q.get("question_type"),
        "abst": L.is_abstention(q.get("question_id")),
        "n_sessions": len(sessions),
        "n_evidence_sessions": len(ev_sessions),
        "n_evidence_turns": len(ev_turns),
        "session_recall": len(got_sessions & ev_sessions) / float(n_ev),
        "turn_recall": len(got_turns & ev_turns) / float(n_et),
        "gold_any": int(_subseq(gold, " ".join(texts))),
        "gold_top": int(bool(top) and _subseq(gold, top["excerpt"])),
        "gold_pkg": int(_subseq(gold, " ".join(pkg_texts))),
        # The same three against SQuAD-normalized text: the raw comparison
        # misses a gold that differs only in case, articles or punctuation,
        # which is exactly the difference the harness's EM/F1 ignores.
        "gold_norm": int(_subseq(gold, L.norm(" ".join(texts)))),
        "gold_top_norm": int(bool(top) and _subseq(gold, L.norm(top["excerpt"]))),
        "gold_pkg_norm": int(_subseq(gold, L.norm(" ".join(pkg_texts)))),
        "top1_in_evidence": int(top_si in ev_sessions) if top_si is not None else 0,
        "n_spans": sum(len(c["evidence"]) for c in trace),
        "n_pkg": sum(len(c["evidence"]) for c in trace),
        "dropped_by_budget": dropped,
        "conflicts": conflicts,
        "em": row.get("em", 0), "f1": row.get("f1", 0.0),
        "status": row.get("status"), "reason": row.get("reason"),
        "pred": row.get("pred", ""),
        "fusion": row.get("fusion") or {},
    }


def bucket(rows, report_rows, cases):
    """Per harness error bucket, the probe's coverage averages.

    The harness report classifies each row into one observable bucket
    (no overlap, partial overlap, abstained with the gold present, ...);
    joining that with this probe's rows shows whether a bucket is a
    retrieval loss (session/turn recall low) or an answer loss (evidence
    present, gold kept, EM still 0). Pairing is on the question id and the
    bucket rule is the harness's own, so no bucket is specific to one id.
    """
    from lme_report import BUCKET_ORDER, classify
    case_by = {q.get("question_id"): q for q in cases or []}
    probe = {r["qid"]: r for r in rows}
    agg = {}
    for rr in report_rows:
        qid = rr.get("qid")
        pr = probe.get(qid)
        if pr is None:
            continue
        case = case_by.get(qid)
        b = classify(rr, L.case_text(case) if case else None)
        a = agg.setdefault(b, {"n": 0, "session_recall": 0.0, "turn_recall": 0.0,
                               "gold_norm": 0.0, "top1_in_evidence": 0.0, "em": 0.0})
        a["n"] += 1
        for key in ("session_recall", "turn_recall", "gold_norm",
                    "top1_in_evidence", "em"):
            a[key] += float(pr.get(key) or 0)
    for a in agg.values():
        for key in ("session_recall", "turn_recall", "gold_norm",
                    "top1_in_evidence", "em"):
            a[key] = round(a[key] / a["n"], 4)
    return {b: agg[b] for b in BUCKET_ORDER if b in agg}


def _avg(rows, key, pred=lambda r: True):
    vals = [r[key] for r in rows if pred(r)]
    return sum(vals) / len(vals) if vals else 0.0


def summarize(rows):
    ans = [r for r in rows if not r["abst"] and r["n_evidence_turns"]]
    out = {"n": len(rows), "n_answerable_evidence": len(ans),
           "session_recall": _avg(ans, "session_recall"),
           "turn_recall": _avg(ans, "turn_recall"),
           "gold_any": _avg(ans, "gold_any"),
           "gold_top": _avg(ans, "gold_top"),
           "gold_pkg": _avg(ans, "gold_pkg"),
           "gold_norm": _avg(ans, "gold_norm"),
           "gold_top_norm": _avg(ans, "gold_top_norm"),
           "gold_pkg_norm": _avg(ans, "gold_pkg_norm"),
           "top1_in_evidence": _avg(ans, "top1_in_evidence"),
           "em": _avg(ans, "em"), "f1": _avg(ans, "f1"),
           "dropped_by_budget": sum(r["dropped_by_budget"] for r in rows),
           "conflicts": sum(r["conflicts"] for r in rows),
           "fusion_matched": sum(len((r["fusion"] or {}).get("matched") or [])
                                 for r in rows),
           "fusion_missed": sum(len((r["fusion"] or {}).get("missed") or [])
                                for r in rows),
           "fusion_traced": sum(1 for r in rows if r["fusion"]),
           "per_type": {}}
    for t in sorted({r["type"] for r in rows}):
        rs = [r for r in ans if r["type"] == t]
        if not rs:
            continue
        out["per_type"][t] = {
            "n": len(rs),
            "session_recall": _avg(rs, "session_recall"),
            "turn_recall": _avg(rs, "turn_recall"),
            "gold_any": _avg(rs, "gold_any"),
            "gold_top": _avg(rs, "gold_top"),
            "gold_pkg": _avg(rs, "gold_pkg"),
            "gold_norm": _avg(rs, "gold_norm"),
            "gold_top_norm": _avg(rs, "gold_top_norm"),
            "gold_pkg_norm": _avg(rs, "gold_pkg_norm"),
            "top1_in_evidence": _avg(rs, "top1_in_evidence"),
            "em": _avg(rs, "em"), "f1": _avg(rs, "f1"),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", type=int, default=0,
                    help="deterministic type-balanced N-case slice")
    ap.add_argument("--limit", type=int, default=0, help="first N cases")
    ap.add_argument("--qid", action="append", default=None)
    ap.add_argument("--split", choices=["all", "dev", "heldout"], default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--workers", type=int, default=4,
                    help="isolated worker processes (1 = serial in-process)")
    ap.add_argument("--work", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None,
                    help="qa_bench report JSON to bucket these rows by")
    args = ap.parse_args(argv)

    import tempfile
    cases = L.load_cases()
    if args.qid:
        want = set(args.qid)
        cases = [q for q in cases if q["question_id"] in want]
    cases = L.split_cases(cases, args.split)
    if args.sample:
        # same deterministic, type-balanced rule as qa_bench
        import random
        rng = random.Random(args.seed)
        by_type = {}
        for q in cases:
            by_type.setdefault(q["question_type"], []).append(q)
        for bucket in by_type.values():
            rng.shuffle(bucket)
        order = sorted(by_type)
        picked = []
        while len(picked) < min(args.sample, len(cases)):
            progressed = False
            for t in order:
                if by_type[t] and len(picked) < args.sample:
                    picked.append(by_type[t].pop())
                    progressed = True
            if not progressed:
                break
        cases = picked
    if args.limit:
        cases = cases[:args.limit]

    work = args.work or tempfile.mkdtemp(prefix="lme_probe_",
                                        dir=os.environ.get("TMPDIR"))
    os.makedirs(work, exist_ok=True)
    trace_path = install_trace(work)
    if os.path.exists(trace_path):
        os.remove(trace_path)
    jobs = [(i, q, work, args.timeout) for i, q in enumerate(cases)]
    done = []
    if args.workers <= 1:
        for job in jobs:
            done.append(_job(job))
            if len(done) % 10 == 0:
                print("  %d/%d" % (len(done), len(jobs)), file=sys.stderr)
    else:
        import multiprocessing
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(processes=args.workers, maxtasksperchild=1) as pool:
            for row in pool.imap_unordered(_job, jobs, chunksize=1):
                done.append(row)
                if len(done) % 10 == 0:
                    print("  %d/%d" % (len(done), len(jobs)), file=sys.stderr)
    trace = _read_trace(trace_path)
    by_arch = {}
    for rec in trace:
        by_arch.setdefault(rec.get("archive"), []).append(rec)
    rows = [analyse(q, row, by_arch.get(
        os.path.join(work, "qa_%04d" % i, "organ"), []))
        for i, q in enumerate(cases) for row in done if row["index"] == i]
    summary = summarize(rows)
    print(json.dumps(summary, indent=1))
    if args.report:
        with open(args.report, encoding="utf-8") as fh:
            report = json.load(fh)
        print("BUCKETS")
        for name, a in bucket(rows, report.get("rows") or [],
                              L.load_cases()).items():
            print("  %-24s n=%3d sess=%.3f turn=%.3f goldN=%.3f top1ev=%.3f em=%.3f"
                  % (name, a["n"], a["session_recall"], a["turn_recall"],
                     a["gold_norm"], a["top1_in_evidence"], a["em"]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": summary, "rows": rows}, fh, indent=1)
        print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
