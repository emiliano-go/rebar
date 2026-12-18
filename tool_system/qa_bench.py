#!/usr/bin/env python3
"""Answer-quality benchmark (roadmap Phase 0): LongMemEval oracle slice
through the deterministic consumer stack — dated episodic ingest via
_docs_ingest plus the facts teacher (per-session REBAR_BASE_DATE), then
the raw question through handle(). Permanent version of the lme_episodic
run; the machinery (fresh_ctl, teach_from_text, em_f1) is reused from
longmemeval_run so the two tracks grade identically.

Honest scope: importing longmemeval_run sets REBAR_DECODER=0, so this
measures the deterministic QA track (consumer + facts layer), not the
neural decoder. Grading is normalized EM/F1, not an LLM judge.

Run: python3 qa_bench.py [--limit N] [--out qa_bench.json]
"""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

import longmemeval_run as L  # noqa: E402  (sets REBAR_DECODER=0, defines DATA/WORK)


def _case(job):
    """One instance, in its own process.

    The organ archive and the data root are read by the MCP server when it
    starts, not when a call runs, so they must be set before the first
    ``ToolCtl`` call in this process and the process must not be reused.
    ``run`` forks one fresh worker per case for exactly that reason: setting
    the variables mid-run (the old loop) left every case ingesting into the
    live workspace archive and reading it back.
    """
    i, q = job
    folder = os.path.join(L.WORK, 'qa_%d' % i)
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(folder)
    archive = os.path.join(folder, "organ")
    os.environ["REBAR_ORGAN_RS_ARCHIVE"] = archive
    os.environ["REBAR_DATA_ROOT"] = folder
    os.environ.pop('REBAR_BASE_DATE', None)
    try:
        ctl = L.fresh(70000 + i)
        taught = set()
        dates = q.get('haystack_dates') or []
        for si, sess in enumerate(q['haystack_sessions']):
            if si < len(dates):
                m = re.match(r"(\d{4})/(\d{2})/(\d{2})", dates[si])
                if m:
                    os.environ['REBAR_BASE_DATE'] = '%s-%s-%s' % m.groups()
            for turn in sess:
                L.teach_from_text(ctl, turn['content'], taught,
                                  turn['role'])
        os.environ.pop('REBAR_BASE_DATE', None)
        for si, sess in enumerate(q['haystack_sessions']):
            dt = dates[si] if si < len(dates) else 'unknown date'
            lines = ['# %s' % dt, '']
            for turn in sess:
                lines.append('%s: %s' % (turn['role'].capitalize(),
                                         turn['content']))
                lines.append('')
            open(os.path.join(folder, 's%03d.md' % si), 'w',
                 encoding='utf-8').write('\n'.join(lines))
        ingest = None
        try:
            ingest = ctl._docs_ingest(folder)
        except Exception as exc:  # counted, never silently scored as a miss
            ingest = {"status": "error", "detail": str(exc)}
        # A done ingest that still left no archive in the per-case folder is
        # the redirect failing silently, which is the failure this isolates.
        ingest_ok = (isinstance(ingest, dict)
                     and ingest.get("status") == "done"
                     and os.path.isdir(archive))
        abst = q['question_id'].endswith('_abs')
        r = ctl.handle(q['question'])
        st = r.get('status')
        pred = ''
        if st == 'done':
            if r.get('records'):
                pred = str(r['records'][0].get('value', ''))
            if not pred:
                pred = str(r.get('answer') or r.get('value') or '')
        row = {'qid': q['question_id'], 'type': q['question_type'],
               'abst': abst, 'status': st, 'pred': pred,
               'gold': q['answer'], 'ingest_ok': bool(ingest_ok),
               # diagnostics, never scored: what the turn actually did, so a
               # per-type miss can be read as "abstained on a tool it does
               # not have" instead of only "pred was empty".
               'tool': r.get('tool'), 'reason': r.get('reason'),
               'n_records': len(r.get('records') or []),
               'ingest_status': (ingest or {}).get("status")
               if isinstance(ingest, dict) else str(ingest)}
        if abst:
            row['ok'] = 1 if st == 'abstain' else 0
            row['em'] = row['f1'] = 0.0
        else:
            em, f1 = L.em_f1(pred, [q['answer']]) if pred else (0, 0.0)
            row['em'], row['f1'] = em, f1
            row['ok'] = 0
        return row
    finally:
        # End the shared server with this process so the next case starts
        # one that reads its own archive.
        try:
            from rebartools import mcp_client as _mcp
            _mcp.client().close()
        except Exception:
            pass
        os.environ.pop("REBAR_ORGAN_RS_ARCHIVE", None)
        os.environ.pop("REBAR_DATA_ROOT", None)


def _summarise(rows):
    per_type = {}
    for row in rows:
        t = per_type.setdefault(row['type'],
                                {'n': 0, 'em': 0, 'f1': 0.0, 'ans': 0,
                                 'no_answer': 0, 'reasons': {},
                                 'abs_ok': 0, 'abs_n': 0})
        t['n'] += 1
        t['em'] += row['em']
        t['f1'] += row['f1']
        if row['abst']:
            t['abs_n'] += 1
            t['abs_ok'] += row['ok']
        elif row['pred']:
            t['ans'] += 1
        else:
            # answerable, and the turn produced nothing to grade: the reason
            # is the useful part of that miss
            t['no_answer'] += 1
            why = str(row.get('reason') or row.get('status') or 'empty')
            t['reasons'][why] = t['reasons'].get(why, 0) + 1
    ans = [r for r in rows if not r['abst']]
    abs_rows = [r for r in rows if r['abst']]
    return {
        "n": len(rows),
        "em": sum(r['em'] for r in ans) / max(len(ans), 1),
        "f1": sum(r['f1'] for r in ans) / max(len(ans), 1),
        "n_answerable": len(ans),
        "abstain_ok": [sum(r['ok'] for r in abs_rows), len(abs_rows)],
        "ingest_ok": [sum(r['ingest_ok'] for r in rows), len(rows)],
        "per_type": {t: {"n": v['n'],
                         "em": v['em'] / max(v['n'] - v['abs_n'], 1),
                         "f1": v['f1'] / max(v['n'] - v['abs_n'], 1),
                         "answered": v['ans'],
                         "no_answer": v['no_answer'],
                         "no_answer_reasons": dict(sorted(
                             v['reasons'].items())),
                         "abs_ok": [v['abs_ok'], v['abs_n']]}
                     for t, v in sorted(per_type.items())},
    }


def run(limit=None, workers=1):
    """Episodic LongMemEval over the first `limit` instances (all if None)."""
    d = json.load(open(L.DATA))
    if limit:
        d = d[:limit]
    jobs = list(enumerate(d))
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        with multiprocessing.Pool(processes=workers,
                                  maxtasksperchild=1) as pool:
            rows = pool.map(_case, jobs)
    else:
        rows = [_case(job) for job in jobs]
    return _summarise(rows), rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0,
                    help="first N instances (0 = all)")
    ap.add_argument("--workers", type=int, default=4,
                    help="fresh processes per case (1 = serial in-process)")
    ap.add_argument("--out", default=os.path.join(L.WORK, "qa_bench.json"))
    args = ap.parse_args(argv)
    summary, rows = run(args.limit or None, workers=args.workers)
    print('QA-BENCH n=%d EM %.3f F1 %.3f (answerable n=%d) abstention %d/%d '
          'isolated ingest %d/%d'
          % (summary["n"], summary["em"], summary["f1"],
             summary["n_answerable"], summary["abstain_ok"][0],
             summary["abstain_ok"][1], summary["ingest_ok"][0],
             summary["ingest_ok"][1]))
    for t, v in summary["per_type"].items():
        print('  %-24s n=%-3d EM %.3f F1 %.3f ans=%-3d abs_ok %d/%d'
              % (t, v["n"], v["em"], v["f1"], v["answered"],
                 v["abs_ok"][0], v["abs_ok"][1]))
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "rows": rows}, fh, indent=1)
    print("wrote %s" % args.out)
    print("QA-BENCH-DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
