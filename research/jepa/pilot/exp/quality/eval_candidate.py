import json, sys, os, numpy as np
sys.path.insert(0, os.getcwd())
from organ import semantic_route as sr
from organ import semantic_autotrain as at
q=json.load(open('research/jepa/pilot/exp/matrix/t3_queries.json'))
pos=q['positives']; neg=q['negatives']
st=sr._ensure_locked()
if st is None: raise SystemExit('no artifact')
classes=st['classes']; W=st['W']; b=st['b']; mu=st['mu']; sd=st['sd']; thr=st['threshold']; mar=st['margin']
tools=set(at.load_tools().keys())
import torch
def probs_for(texts):
    norms=[sr.normalize_text(t) for t in texts]
    rows=[[sr.EOT]+list(sr._encode(n if n is not None else '')) + sr.TOOL_PREFIX for n in norms]
    lens=[len(r) for r in rows]; width=max(lens)
    ids=torch.zeros((len(rows),width),dtype=torch.long)
    for i,r in enumerate(rows): ids[i,:len(r)]=torch.tensor(r)
    st['captured'].clear()
    with torch.no_grad(): st['model'](ids)
    H=st['captured'][-1]
    out=[]
    for i in range(len(rows)):
        if norms[i] is None:
            out.append(None); continue
        h=H[i,:lens[i]].detach().to(torch.float32).cpu().numpy()
        x=sr._row_feature(st,h); x=(x-mu)/sd
        logits=W@x+b
        z=logits-np.max(logits); e=np.exp(z); p=e/np.sum(e)
        out.append(p)
    return norms,out
rows=pos+neg
norms,ps=probs_for([r['text'] for r in rows])
def metrics(rows, ps, guard=True):
    n=len(rows); tool=0; act=0; routed=0; rawtool=0; rawact=0
    for r,p in zip(rows,ps):
        if p is None:
            continue
        top=int(np.argmax(p)); label=classes[top]
        toolp,actp=label.split(':')
        if 'tool' in r:
            rawtool += toolp==r['tool']; rawact += (toolp==r['tool'] and actp==r['action'])
        ok=True
        if guard:
            nrm=sr.normalize_text(r['text'])
            ok = nrm is not None and not (sr._text_too_short(nrm) or sr._text_too_long(nrm) or sr._negated(nrm) or sr._text_low_quality(nrm))
        p1=float(p[top]); p2=float(np.sort(p)[-2]) if len(p)>1 else 0.0; margin=p1-p2
        rr = ok and label!='none:none' and p1>=thr and margin>=mar and toolp in tools
        if rr:
            routed+=1
            if 'tool' in r:
                tool += toolp==r['tool']; act += (toolp==r['tool'] and actp==r['action'])
    out={'n':n,'routed':round(routed/n,4)}
    if 'tool' in rows[0]:
        out.update(tool=round(tool/n,4), action=round(act/n,4), raw_tool=round(rawtool/n,4), raw_action=round(rawact/n,4), cond_tool=round(tool/max(1,routed),4), cond_action=round(act/max(1,routed),4))
    return out
mp=metrics(pos,ps[:len(pos)]); mn=metrics(neg,ps[len(pos):])
from collections import Counter
sub={'total':mn['routed']}
# by subtype
idx=len(pos); by={}
for r,p in zip(neg, ps[len(pos):]):
    if p is None:
        d=by.setdefault(r.get('subtype') or r.get('type') or 'other',[0,0]); d[0]+=1; continue
    top=int(np.argmax(p)); label=classes[top]; p1=float(p[top]); p2=float(np.sort(p)[-2]); margin=p1-p2
    nrm=sr.normalize_text(r['text'])
    ok = nrm is not None and not (sr._text_too_short(nrm) or sr._text_too_long(nrm) or sr._negated(nrm) or sr._text_low_quality(nrm))
    rr = ok and label!='none:none' and p1>=thr and margin>=mar and label.split(':')[0] in tools
    st_=r.get('subtype') or r.get('type') or 'other'
    d=by.setdefault(st_,[0,0]); d[0]+=1; d[1]+=int(rr)
print(json.dumps({'artifact':os.environ.get('REBAR_SEMANTIC_HEAD','default'),'tau':thr,'margin':mar,'positives':mp,'negatives':mn,'neg_by_subtype':{k:{'n':v[0],'frr':round(v[1]/max(1,v[0]),3)} for k,v in by.items()}}, indent=1))
