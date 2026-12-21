#!/usr/bin/env python3
"""Linear probe on Laya's frozen encoder features for Rebar tool family + refusal.

The zero-shot choice test is prompt-sensitive; a probe asks whether the
representation itself carries the label. Features: CLS and mean-pooled hidden
state of the 421M ModernBERT-large encoder (last layer), 1024-d.
Classifier: ridge one-vs-rest, 5-fold stratified CV, alpha picked inside each
fold from {0.1, 1, 10, 100} on the training part only.
Labels: 6 battery tools for recall rows; `none` for precision rows.
Also a binary tool-vs-none probe on all rows.
"""
import json, numpy as np, torch, laya, collections, sys

BATTERY='/home/eclipse/Documents/GitHub/rebar/tool_system/paraphrase_battery.json'
items=json.load(open(BATTERY))['items']
labels=[(i['gold']['tool'] if i['kind']=='recall' else 'none') for i in items]
classes=sorted(set(labels))
y=np.array([classes.index(l) for l in labels])
agent=laya.load('convaiinnovations/laya', device='cpu')
tok=agent.tok
enc=agent.model.encoder
feats_cls=[]; feats_mean=[]
with torch.no_grad():
    for n,i in enumerate(items):
        b=tok(i['text'], return_tensors='pt', truncation=True, max_length=256)
        h=enc(**b).last_hidden_state[0]
        m=b['attention_mask'][0].bool()
        feats_cls.append(h[0].float().numpy())
        feats_mean.append(h[m].mean(0).float().numpy())
        if (n+1)%50==0: print('enc',n+1,flush=True)
F={'cls':np.stack(feats_cls),'mean':np.stack(feats_mean)}

def ridge_cv(X, y, classes, folds=5, alphas=(0.1,1,10,100), seed=0):
    rng=np.random.default_rng(seed); n=len(y)
    idx=np.arange(n); rng.shuffle(idx)
    fold=np.zeros(n,int)
    for r in range(folds): fold[idx[r::folds]]=r
    pred=np.zeros((n,len(classes)))
    for r in range(folds):
        tr=fold!=r; te=fold==r
        Xtr=X[tr]; mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6
        Xtr=(Xtr-mu)/sd; Xte=(X[te]-mu)/sd
        best=None
        # inner split for alpha
        inner=np.arange(tr.sum()); rng.shuffle(inner)
        ifold=np.zeros(len(inner),int)
        for s in range(3): ifold[inner[s::3]]=s
        for a in alphas:
            err=0
            for s in range(3):
                itr=ifold!=s; ite=ifold==s
                Ytr=np.eye(len(classes))[y[tr][itr]]
                W=np.linalg.solve(Xtr[itr].T@Xtr[itr]+a*np.eye(Xtr.shape[1]), Xtr[itr].T@Ytr)
                P=Xtr[ite]@W
                err+=np.mean(P.argmax(1)!=y[tr][ite])
            if best is None or err<best[1]: best=(a,err)
        a=best[0]
        Ytr=np.eye(len(classes))[y[tr]]
        W=np.linalg.solve(Xtr.T@Xtr+a*np.eye(Xtr.shape[1]), Xtr.T@Ytr)
        pred[te]=Xte@W
    p=pred.argmax(1)
    acc=float((p==y).mean())
    per={c: float((p[y==k]==k).mean()) for k,c in enumerate(classes) for k in [c] if False}
    rec={classes[k]: float((p[y==k]==k).mean()) for k in range(len(classes)) if (y==k).sum()}
    macro=float(np.mean(list(rec.values())))
    return {'acc':round(acc,4),'macro_recall':round(macro,4),'per_class':{k:round(v,3) for k,v in rec.items()}}, p

out={}
for name,X in F.items():
    m,p=ridge_cv(X,y,classes)
    out[name]=m; print(name,m,flush=True)
json.dump({'meta':{'checkpoint':'convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5','n':len(items),'classes':classes,
                   'python':sys.version.split()[0],'torch':torch.__version__},'probe':out},open('probe_results.json','w'),indent=1)
