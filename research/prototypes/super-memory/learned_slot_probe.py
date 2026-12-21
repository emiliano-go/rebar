#!/usr/bin/env python3
"""Learned slot tagger over hashed n-gram features (cycle 30).

Instead of hand-written noun/verb rules, train a 4-class token tagger
(other/entity/attribute/value) on synthetic template sentences with hashed
n-gram features (memory-first lookup-table style, CPU numpy only). Then apply it
to LME evidence, build an (entity, attribute) -> value table, and query with the
question's tagged slots.

PRE-REGISTERED (before the run):
  survive if synthetic token macro-F1 >= .80
         AND LME r@10 >= .20
         AND r@10 - cross-entity control r@10 >= .10
  kill    if synthetic F1 < .60 OR margin < .05
No LongMemEval data is used for training. Writes learned-slot-probe.json.
"""
import json, math, random, re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
MAIN=Path('/home/eclipse/Documents/GitHub/rebar')
ROWS=MAIN/'research/lme_llm_judge/qa_bench_main_full_local.json'
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/learned-slot-probe.json')
F=2048; NC=4; EPOCHS=30; BATCH=512
NOUNS=['bike','lamp','kettle','couch','phone','jacket','mug','plant','desk','camera','guitar','printer','sketch','notebook','headphones','sneakers','backpack','watch','project','meeting','invoice','recipe','ticket','hotel','book']
VERBS=['bought','used','cleaned','fixed','returned','borrowed','painted','moved','packed','visited','cooked','watched','played','wrote','called','met','took','left','ordered','canceled']
ADJS=['red','blue','heavy','small','wooden','broken','new','old','quiet','bright']
COLORS=['red','blue','green','black','white','silver']
PLACES=['denver','tokyo','miami','seattle','paris','lisbon']
VALUES=[str(i) for i in range(1,21)]+COLORS+['january','february','march','april','may','june','2023','2024','2025']
def crc(w):
    h=2166136261
    for b in w.encode(): h=((h^b)*16777619)&0xffffffff
    return h % F
def feats(ws,i):
    w=ws[i]
    out=[f"w={w}",f"suf={w[-3:]}",f"pos={min(i,5)}"]
    if i: out.append(f"p={ws[i-1]}")
    if i+1<len(ws): out.append(f"n={ws[i+1]}")
    return [crc(x) for x in out]
def synth(rng,n):
    data=[]
    for _ in range(n):
        noun=rng.choice(NOUNS); verb=rng.choice(VERBS); val=rng.choice(VALUES)
        k=rng.randrange(5)
        if k==0: ws=['i',verb,'the',noun,'for',val,'dollars']; lab=[0,2,0,1,0,3,0]
        elif k==1: ws=['my',noun,'is',val]; lab=[0,1,0,3]
        elif k==2: ws=['the',noun,'was',rng.choice(ADJS)]; lab=[0,1,0,3]
        elif k==3: ws=['i','went','to',rng.choice(PLACES),'on',val]; lab=[0,2,0,1,0,3]
        else: ws=['i',verb,'the',noun,'on',val]; lab=[0,2,0,1,0,3]
        data.append((ws,lab))
    return data
def encode(data):
    X=[];Y=[]
    for ws,lab in data:
        for i in range(len(ws)):
            X.append(feats(ws,i)); Y.append(lab[i])
    return X,Y
def dense(Fs):
    X=np.zeros((len(Fs),F),dtype=np.float32)
    for r,fs in enumerate(Fs):
        for f in fs: X[r,f]+=1.0
    return X
def train(X,Y):
    W=np.zeros((F,NC),dtype=np.float32); b=np.zeros(NC,dtype=np.float32)
    opt_m=np.zeros_like(W); opt_v=np.zeros_like(W); bm=np.zeros_like(b); bv=np.zeros_like(b)
    t=0
    for ep in range(EPOCHS):
        idx=np.random.default_rng(ep).permutation(len(Y))
        for s in range(0,len(Y),BATCH):
            j=idx[s:s+BATCH]; xb=X[j]; yb=Y[j]
            logits=xb@W+b; logits-=logits.max(1,keepdims=True)
            p=np.exp(logits); p/=p.sum(1,keepdims=True)
            p[np.arange(len(yb)),yb]-=1
            gW=xb.T@p/len(yb); gb=p.mean(0)
            t+=1
            for (prm,gr,m,v) in ((W,gW,opt_m,opt_v),(b,gb,bm,bv)):
                m[:]=.9*m+.1*gr; v[:]=.999*v+.001*gr*gr
                prm-=0.01*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return W,b
def predict(W,b,ws):
    X=dense([feats(ws,i) for i in range(len(ws))]); return (X@W+b).argmax(1)
def norm(s):
    s=str(s).lower().strip(); s=re.sub(r'[^a-z0-9 ]+',' ',s); return re.sub(r'\s+',' ',s).strip()
def match(gold,val):
    g,v=norm(gold),norm(val)
    if not g or not v: return False
    if g==v or g in v or v in g: return True
    gn,vn=re.findall(r'\d+(?:\.\d+)?',g),re.findall(r'\d+(?:\.\d+)?',v)
    return bool(gn and vn and set(gn)&set(vn))
def main():
    rng=random.Random(0); np.random.seed(0)
    tr=synth(rng,2000); te=synth(rng,500)
    Xt,Yt=encode(tr); Xv,Yv=encode(te)
    W,b=train(dense(Xt),np.array(Yt))
    pred=dense(Xv).dot(W)+b; pred=pred.argmax(1)
    f1s=[]
    for c in range(NC):
        tp=np.sum((pred==c)&(np.array(Yv)==c)); fp=np.sum((pred==c)&(np.array(Yv)!=c)); fn=np.sum((pred!=c)&(np.array(Yv)==c))
        f1s.append(2*tp/max(2*tp+fp+fn,1))
    syn_f1=float(np.mean(f1s))
    # LME table
    rows=json.loads(ROWS.read_text())['rows']; hits={1:0,5:0,10:0}; ctrl={1:0,5:0,10:0}; n=0
    for r in rows:
        d=DOCS/f"qa_{r['index']:04d}"/'docs'
        if not d.exists(): continue
        table=defaultdict(list)
        for p in sorted(d.glob('*.md')):
            for s in re.split(r'(?<=[.!?])\s+|\n+',p.read_text(errors='ignore')):
                ws=re.findall(r'[a-z]+',s.lower())
                if len(ws)<3: continue
                tg=predict(W,b,ws); ents=[]; attrs=[]; vals=[]; cur=None; buf=[]
                for w,c in zip(ws,tg):
                    if c==cur: buf.append(w)
                    else:
                        if cur==1: ents.append(' '.join(buf))
                        elif cur==2: attrs.append(' '.join(buf))
                        elif cur==3: vals.append(' '.join(buf))
                        cur=c; buf=[w]
                if cur==1: ents.append(' '.join(buf))
                elif cur==2: attrs.append(' '.join(buf))
                elif cur==3: vals.append(' '.join(buf))
                for e in ents:
                    for a in attrs:
                        for v in vals: table[(e,a)].append(v)
        if not table: continue
        qws=re.findall(r'[a-z]+',r['question'].lower()); qt=predict(W,b,qws)
        qe=' '.join(w for w,c in zip(qws,qt) if c==1); qa=' '.join(w for w,c in zip(qws,qt) if c==2)
        def rank(ent):
            vals=[]
            for (e,a),vs in table.items():
                if a==qa and (not ent or e==ent): vals+=vs
            return [v for v,_ in Counter(vals).most_common()]
        rk=rank(qe); subs=sorted({k[0] for k in table}); ce=random.Random(r['index']).choice(subs)
        rkc=rank(ce); n+=1
        for k in (1,5,10): hits[k]+=any(match(r['gold'],v) for v in rk[:k])
        for k in (1,5,10): ctrl[k]+=any(match(r['gold'],v) for v in rkc[:k])
    r10=round(hits[10]/n,4) if n else 0; c10=round(ctrl[10]/n,4) if n else 0
    res={'synthetic_macro_f1':round(syn_f1,4),'lme_n':n,'r1':round(hits[1]/n,4) if n else 0,
         'r5':round(hits[5]/n,4) if n else 0,'r10':r10,'control_r10':c10,'margin':round(r10-c10,4),
         'survive':(syn_f1>=.80 and r10>=.20 and r10-c10>=.10),'kill':(syn_f1<.60 or (r10-c10)<.05)}
    OUT.write_text(json.dumps(res,indent=1)); print(json.dumps(res,indent=1))
if __name__=='__main__': main()
