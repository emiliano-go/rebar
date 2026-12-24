#!/usr/bin/env python3
"""CER / exact-match / word-recall for HTR outputs against gold text."""
import json, sys

def edit(a, b):
    if not a: return len(b)
    if not b: return len(a)
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1):
            cur.append(min(prev[j]+1, cur[j-1]+1, prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]

def norm(s):
    return ' '.join((s or '').lower().split())

def cer(pred, gold):
    p,g = norm(pred), norm(gold)
    return edit(p,g)/max(1,len(g))

def wer(pred, gold):
    p,g = norm(pred).split(), norm(gold).split()
    return edit(p,g)/max(1,len(g))

def summarize(rows, keys):
    out={}
    for k in keys:
        cs=[cer(r.get(k,''), r['gold']) for r in rows]
        ws=[wer(r.get(k,''), r['gold']) for r in rows]
        ex=sum(1 for r in rows if norm(r.get(k,''))==norm(r['gold']))
        out[k]={'cer':round(sum(cs)/len(cs),4),'wer':round(sum(ws)/len(ws),4),
                'exact':round(ex/len(rows),4),'n':len(rows)}
    return out

if __name__=='__main__':
    man=[json.loads(l) for l in open(sys.argv[1])]
    htr={r['image']:r for r in (json.loads(l) for l in open(sys.argv[2]))}
    tess={r['image']:r for r in json.load(open(sys.argv[3]))}
    rows=[]
    for m in man:
        img=m['image']
        if img not in htr: continue
        rows.append({**m,'htr_raw':htr[img].get('htr_raw'),'htr_text':htr[img].get('htr_text'),
                     'tess':tess.get(img,{}).get('tess_text','')})
    res=summarize(rows,['tess','htr_raw','htr_text'])
    print(json.dumps(res,indent=1))
    # breakdown by whether tesseract was empty (the fallback trigger)
    empty=[r for r in rows if not norm(r['tess'])]
    if empty:
        print('tesseract-empty lines:',len(empty), json.dumps(summarize(empty,['htr_raw','htr_text']),indent=1))
