import json, sys, os, numpy as np
sys.path.insert(0, os.getcwd())
from organ import semantic_route as sr
q=json.load(open('research/jepa/pilot/exp/matrix/t3_queries.json'))
pos=q['positives']; neg=q['negatives']
ART=os.environ.get('REBAR_SEMANTIC_HEAD', 'organ/semantic_head.npz')
if ART != 'organ/semantic_head.npz': sr.reset_cache()
st=sr._ensure_locked()
classes=st['classes']; W=st['W']; b=st['b']; mu=st['mu']; sd=st['sd']
thr=st['threshold']; mar=st['margin']
def probs_for(texts):
    norms=[sr.normalize_text(t) for t in texts]
    norms2=[n if n is not None else '' for n in norms]
    rows=[[sr.EOT]+list(sr._encode(n)) + sr.TOOL_PREFIX for n in norms2]
    import torch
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
        x=sr._row_feature(st,h)
        x=(x-mu)/sd
        logits=W@x+b
        z=logits-np.max(logits); e=np.exp(z); p=e/np.sum(e)
        out.append(p)
    return norms, out
texts=[r['text'] for r in pos+neg]
norms,ps=probs_for(texts)
npos=len(pos)
def diagnose(rows, ps):
    from collections import Counter
    c=Counter(); raw_ok=0; raw_tool=0
    fails=[]
    for r,p in zip(rows,ps):
        n=sr.normalize_text(r['text'])
        if p is None:
            c['norm_none']+=1; continue
        reason=None
        if n is None: reason='norm_none'
        elif sr._text_too_short(n): reason='short'
        elif sr._text_too_long(n): reason='long'
        elif sr._negated(n): reason='negated'
        elif sr._text_low_quality(n): reason='ood'
        top=int(np.argmax(p)); label=classes[top]
        p1=float(p[top]); p2=float(np.sort(p)[-2]) if len(p)>1 else 0.0
        margin=p1-p2
        if reason is None:
            if label=='none:none': reason='none'
            elif p1<thr: reason='tau'
            elif margin<mar: reason='margin'
        c[reason or 'routed']+=1
        tool=label.split(':')[0]; action=label.split(':')[1]
        if 'tool' in r:
            raw_tool += tool==r['tool']
            raw_ok += (tool==r['tool'] and action==r['action'])
            if reason not in ('routed',) and reason not in ('ood','negated','short','long'):
                fails.append((r['tool'],r['action'],n,label,round(p1,3),round(margin,3),reason))
    return c, raw_tool, raw_ok, fails
c,rt,ra,fails=diagnose(pos, ps[:npos])
print('POS n',npos,'reasons',dict(c))
print('raw tool', round(rt/npos,3),'raw joint',round(ra/npos,3))
print('sample tau/margin fails:', fails[:12])
c2,_,_,_=diagnose(neg, ps[npos:])
print('NEG reasons',dict(c2))
# per-tool routed vs raw argmax on positives
from collections import defaultdict
pt=defaultdict(lambda:[0,0,0])
for r,p in zip(pos,ps[:npos]):
    top=int(np.argmax(p)); label=classes[top]
    n=sr.normalize_text(r['text'])
    ok_guard = n is not None and not (sr._text_too_short(n) or sr._text_too_long(n) or sr._negated(n) or sr._text_low_quality(n))
    p1=float(p[top]); p2=float(np.sort(p)[-2]); margin=p1-p2
    routed = ok_guard and label!='none:none' and p1>=thr and margin>=mar
    pt[r['tool']][0]+=1
    pt[r['tool']][1]+= (label.split(':')[0]==r['tool'])
    pt[r['tool']][2]+= routed
for t,(n,raw,routed) in sorted(pt.items()):
    print('%-14s n=%3d raw=%.2f routed=%.2f'%(t,n,raw/n,routed/n))
json.dump({'pos_reasons':dict(c),'neg_reasons':dict(c2),'raw_tool':rt/npos,'raw_joint':ra/npos}, open('research/jepa/pilot/exp/quality/diag.json','w'), indent=1)
