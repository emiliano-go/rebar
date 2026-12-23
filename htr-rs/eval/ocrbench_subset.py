#!/usr/bin/env python3
"""OCRBench subset runner: filter by dataset name before running the organ."""
import json, os, re, sys, time
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, 'bench/multibench'))
from common import configure_env  # noqa: E402
configure_env()
from organ.visual_organ import analyze_image  # noqa: E402

DATA = os.path.join(os.environ.get('REBAR_MULTIBENCH_DATA', '/data/agent-work/tmp/multibench-data'), 'ocrbench/data/test-00000-of-00001.parquet')
OUT = sys.argv[1]
DATASETS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['IAM']
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 50

def norm(s):
    s = str(s).lower().strip()
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'[^\w\s%.+-]', '', s)
    return s.strip()

all_rows = pq.read_table(DATA).to_pylist()
rows = []
for _d in DATASETS:
    rows.extend([r for r in all_rows if r['dataset'] == _d][:LIMIT])
out = []
for i, item in enumerate(rows):
    td = f'/data/agent-work/tmp/ocrb_sub_{os.getpid()}_{i}'
    os.makedirs(td, exist_ok=True)
    p = os.path.join(td, 'page.png')
    with open(p, 'wb') as fh:
        fh.write(item['image']['bytes'])
    t0 = time.perf_counter()
    res = analyze_image(p, question=item['question'])
    ms = (time.perf_counter() - t0) * 1000
    gold = item['answer'] if isinstance(item['answer'], list) else [item['answer']]
    pred = res.get('answer') or ''
    ocr_text = (res.get('ocr') or {}).get('text') or ''
    out.append({'dataset': item['dataset'], 'type': item['question_type'],
                'question': item['question'], 'gold': gold, 'pred': pred[:500],
                'ocr_text': ocr_text[:2000],
                'exact': int(any(norm(pred) == norm(g) for g in gold)),
                'line_recall': int(any(norm(g) and norm(g) in norm(ocr_text) for g in gold)),
                'abstained': bool(res.get('abstained')), 'reason': res.get('reason'),
                'ms': round(ms, 2)})
    try:
        os.unlink(p); os.rmdir(td)
    except OSError:
        pass
    print(i, item['dataset'], 'exact', out[-1]['exact'], 'recall', out[-1]['line_recall'], flush=True)

n = max(1, len(out))
summary = {
    'n': len(out), 'datasets': DATASETS,
    'accuracy': round(sum(r['exact'] for r in out) / n, 4),
    'line_recall': round(sum(r['line_recall'] for r in out) / n, 4),
    'abstain_rate': round(sum(r['abstained'] for r in out) / n, 4),
    'latency_ms': {'mean': round(sum(r['ms'] for r in out) / n, 1),
                   'p50': round(sorted(r['ms'] for r in out)[n // 2], 1)},
    'by_dataset': {},
    'items': out,
}
for r in out:
    d = summary['by_dataset'].setdefault(r['dataset'], {'n': 0, 'exact': 0, 'recall': 0, 'ms': 0})
    d['n'] += 1; d['exact'] += r['exact']; d['recall'] += r['line_recall']; d['ms'] += r['ms']
for d in summary['by_dataset'].values():
    d['exact'] = round(d['exact'] / d['n'], 4); d['recall'] = round(d['recall'] / d['n'], 4)
    d['ms'] = round(d['ms'] / d['n'], 1)
json.dump(summary, open(OUT, 'w'), indent=1)
print(json.dumps({k: summary[k] for k in ('n', 'accuracy', 'line_recall', 'abstain_rate', 'latency_ms', 'by_dataset')}, indent=1))
