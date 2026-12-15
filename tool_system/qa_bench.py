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


def run(limit=None):
    """Episodic LongMemEval over the first `limit` instances (all if None)."""
    d = json.load(open(L.DATA))
    if limit:
        d = d[:limit]
    rows = []
    per_type = {}
    os.environ.pop('REBAR_BASE_DATE', None)
    for i, q in enumerate(d):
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
        folder = os.path.join(L.WORK, 'qa_%d' % i)
        shutil.rmtree(folder, ignore_errors=True)
        os.makedirs(folder)
        for si, sess in enumerate(q['haystack_sessions']):
            dt = dates[si] if si < len(dates) else 'unknown date'
            lines = ['# %s' % dt, '']
            for turn in sess:
                lines.append('%s: %s' % (turn['role'].capitalize(),
                                         turn['content']))
                lines.append('')
            open(os.path.join(folder, 's%03d.md' % si), 'w',
                 encoding='utf-8').write('\n'.join(lines))
        # The organ archive is process-global unless redirected; without
        # this every benchmark case would ingest into (and read) the live
        # workspace archive instead of the per-case folder.
        _old_archive = os.environ.get("REBAR_ORGAN_RS_ARCHIVE")
        _old_root = os.environ.get("REBAR_DATA_ROOT")
        os.environ["REBAR_ORGAN_RS_ARCHIVE"] = os.path.join(folder, "organ")
        os.environ["REBAR_DATA_ROOT"] = folder
        try:
            ctl._docs_ingest(folder)
        except Exception:
            pass
        finally:
            if _old_archive is None:
                os.environ.pop("REBAR_ORGAN_RS_ARCHIVE", None)
            else:
                os.environ["REBAR_ORGAN_RS_ARCHIVE"] = _old_archive
            if _old_root is None:
                os.environ.pop("REBAR_DATA_ROOT", None)
            else:
                os.environ["REBAR_DATA_ROOT"] = _old_root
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
               'gold': q['answer']}
        if abst:
            row['ok'] = 1 if st == 'abstain' else 0
            row['em'] = row['f1'] = 0.0
        else:
            em, f1 = L.em_f1(pred, [q['answer']]) if pred else (0, 0.0)
            row['em'], row['f1'] = em, f1
            row['ok'] = 0
        rows.append(row)
        t = per_type.setdefault(row['type'],
                                {'n': 0, 'em': 0, 'f1': 0.0, 'ans': 0,
                                 'abs_ok': 0, 'abs_n': 0})
        t['n'] += 1
        t['em'] += row['em']
        t['f1'] += row['f1']
        if abst:
            t['abs_n'] += 1
            t['abs_ok'] += row['ok']
        elif pred:
            t['ans'] += 1
    ans = [r for r in rows if not r['abst']]
    abs_rows = [r for r in rows if r['abst']]
    summary = {
        "n": len(rows),
        "em": sum(r['em'] for r in ans) / max(len(ans), 1),
        "f1": sum(r['f1'] for r in ans) / max(len(ans), 1),
        "n_answerable": len(ans),
        "abstain_ok": [sum(r['ok'] for r in abs_rows), len(abs_rows)],
        "per_type": {t: {"n": v['n'],
                         "em": v['em'] / max(v['n'] - v['abs_n'], 1),
                         "f1": v['f1'] / max(v['n'] - v['abs_n'], 1),
                         "answered": v['ans'],
                         "abs_ok": [v['abs_ok'], v['abs_n']]}
                     for t, v in sorted(per_type.items())},
    }
    return summary, rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=0,
                    help="first N instances (0 = all)")
    ap.add_argument("--out", default=os.path.join(L.WORK, "qa_bench.json"))
    args = ap.parse_args(argv)
    summary, rows = run(args.limit or None)
    print('QA-BENCH n=%d EM %.3f F1 %.3f (answerable n=%d) abstention %d/%d'
          % (summary["n"], summary["em"], summary["f1"],
             summary["n_answerable"], summary["abstain_ok"][0],
             summary["abstain_ok"][1]))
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
