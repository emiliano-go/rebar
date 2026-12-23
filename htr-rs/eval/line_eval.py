#!/usr/bin/env python3
"""Line-detection recall/precision on FUNSD pages: Tesseract segmentation vs
the Rust HTR detector, against the human word boxes grouped into gold lines."""
import io, json, os, subprocess, sys
import pyarrow.parquet as pq
from PIL import Image

PAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'train'
DATA_ROOT = os.environ.get('REBAR_MULTIBENCH_DATA', '/data/agent-work/tmp/multibench-data')
PQ = f'{DATA_ROOT}/funsd/data/{SPLIT}-00000-of-00001.parquet'
BIN = os.environ.get('REBAR_HTR_BIN', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'target', 'release', 'rebar-htr'))
OUT = 'funsd_pages'
os.makedirs(OUT, exist_ok=True)

def group_lines(words, boxes):
    rows = sorted(zip(boxes, words), key=lambda wb: (wb[0][1], wb[0][0]))
    lines = []
    for box, word in rows:
        x0, y0, x1, y1 = box
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        cy = (y0 + y1) / 2; h = max(1, y1 - y0)
        for ln in lines:
            ly0 = min(b[1] for b in ln['boxes']); ly1 = max(b[3] for b in ln['boxes'])
            lcy = (ly0 + ly1) / 2; lh = max(1, ly1 - ly0)
            if abs(cy - lcy) <= 0.5 * min(h, lh):
                ln['boxes'].append([x0, y0, x1, y1]); ln['words'].append(word); break
        else:
            lines.append({'boxes': [[x0, y0, x1, y1]], 'words': [word]})
    for ln in lines:
        ln['bbox'] = [min(b[0] for b in ln['boxes']), min(b[1] for b in ln['boxes']),
                      max(b[2] for b in ln['boxes']), max(b[3] for b in ln['boxes'])]
        del ln['boxes']
    return lines

def tess_lines(path):
    env = dict(os.environ, OMP_THREAD_LIMIT='4')
    try:
        p = subprocess.run(['tesseract', path, 'stdout', '--psm', '3', 'tsv'],
                           capture_output=True, text=True, timeout=240, env=env)
    except subprocess.TimeoutExpired:
        return []
    rows = {}
    for i, line in enumerate(p.stdout.splitlines()):
        if i == 0: continue
        c = line.split('\t')
        if len(c) < 12 or c[0] != '5': continue
        key = (c[1], c[2], c[3])
        try:
            l, t, w, h = int(c[6]), int(c[7]), int(c[8]), int(c[9])
        except ValueError: continue
        if not c[11].strip(): continue
        if key not in rows: rows[key] = [l, t, l + w, t + h]
        else:
            b = rows[key]; b[0] = min(b[0], l); b[1] = min(b[1], t)
            b[2] = max(b[2], l + w); b[3] = max(b[3], t + h)
    return [list(v) for v in rows.values()]

def ov(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))

def match(gold, det, vfrac=0.5, hfrac=0.5):
    used = set(); ious = []
    for g in gold:
        gw, gh = max(1, g[2] - g[0]), max(1, g[3] - g[1])
        best = None; best_iou = 0
        for j, d in enumerate(det):
            if j in used: continue
            dw, dh = max(1, d[2] - d[0]), max(1, d[3] - d[1])
            vo = ov(g[1], g[3], d[1], d[3]) / min(gh, dh)
            ho = ov(g[0], g[2], d[0], d[2]) / min(gw, dw)
            inter = ov(g[0], g[2], d[0], d[2]) * ov(g[1], g[3], d[1], d[3])
            iou = inter / max(1, (g[2]-g[0])*(g[3]-g[1]) + (d[2]-d[0])*(d[3]-d[1]) - inter)
            if vo >= vfrac and ho >= hfrac and iou > best_iou:
                best = j; best_iou = iou
        if best is not None:
            used.add(best); ious.append(best_iou)
    return len(ious), used, ious

pages = pq.read_table(PQ).slice(0, PAGES).to_pylist()
agg = {'gold': 0, 'tess_det': 0, 'tess_hit': 0, 'htr_det': 0, 'htr_hit': 0, 'tess_iou': [], 'htr_iou': []}
per_page = []
for page in pages:
    img = Image.open(io.BytesIO(page['image']['bytes'])).convert('L')
    path = os.path.join(OUT, f"page_{page['id']}.png")
    img.save(path)
    gold = group_lines(page['words'], page['bboxes'])
    gold_boxes = [l['bbox'] for l in gold]
    tl = tess_lines(path)
    hl = json.loads(subprocess.run([BIN, 'detect', '--image', path, '--json'],
                                   capture_output=True, text=True, timeout=120).stdout)['lines']
    hb = [[b['bbox'][0], b['bbox'][1], b['bbox'][0] + b['bbox'][2], b['bbox'][1] + b['bbox'][3]] for b in hl]
    th, tu, ti = match(gold_boxes, tl)
    hh, hu, hi = match(gold_boxes, hb)
    agg['gold'] += len(gold_boxes); agg['tess_det'] += len(tl); agg['tess_hit'] += th
    agg['htr_det'] += len(hb); agg['htr_hit'] += hh
    agg['tess_iou'] += ti; agg['htr_iou'] += hi
    per_page.append({'page': page['id'], 'gold': len(gold_boxes), 'tess': len(tl), 'tess_hit': th,
                     'htr': len(hb), 'htr_hit': hh})
    print(per_page[-1], flush=True)
g = max(1, agg['gold'])
print(json.dumps({
    'pages': len(pages), 'gold_lines': agg['gold'],
    'tesseract': {'detected': agg['tess_det'], 'recall': round(agg['tess_hit']/g, 4),
                  'precision': round(agg['tess_hit']/max(1, agg['tess_det']), 4),
                  'mean_iou': round(sum(agg['tess_iou'])/max(1, len(agg['tess_iou'])), 4)},
    'htr_detector': {'detected': agg['htr_det'], 'recall': round(agg['htr_hit']/g, 4),
                     'precision': round(agg['htr_hit']/max(1, agg['htr_det']), 4),
                     'mean_iou': round(sum(agg['htr_iou'])/max(1, len(agg['htr_iou'])), 4)},
}, indent=1))
