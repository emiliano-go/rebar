#!/usr/bin/env python3
"""Grouped 5-fold probe on Laya encoder features (no paraphrase leakage).

Groups: (tool, action, sorted check values) for recall rows, so every paraphrase
of the same underlying request lands in one fold; precision rows are their own
groups. Same ridge one-vs-rest classifier as exp_probe.py.
"""
import json, numpy as np, torch, laya, sys
items=[i for i in json.load(open('/home/eclipse/Documents/GitHub/rebar/tool_system/paraphrase_battery.json'))['items'] if i['kind']=='recall']
labels=[(i['gold']['tool'] if i['kind']=='recall' else 'none') for i in items]
groups=[]
for i in items:
    if i['kind']=='recall':
        g=(i['gold']['tool'], str(i['gold'].get('action')), json.dumps(i['gold'].get('check') or {}, sort_keys=True))
    else:
        g=('none', str(i['text']))
    groups.append(g)
classes=sorted(set(labels)); y=np.array([classes.index(l) for l in labels])
agent=laya.load('convaiinnovations/laya', device='cpu'); tok=agent.tok; enc=agent.model.encoder
F=[]
with torch.no_grad():
    for i in items:
        b=tok(i['text'], return_tensors='pt', truncation=True, max_length=256)
        h=enc(**b).last_hidden_state[0]; m=b['attention_mask'][0].bool()
        F.append(h[m].mean(0).float().numpy())
X=np.stack(F)

def grouped_folds(groups, folds=5, seed=0):
    uniq=sorted(set(groups)); rng=np.random.default_rng(seed); rng.shuffle(uniq)
    assign={g:k%folds for k,g in enumerate(uniq)}
    return np.array([assign[g] for g in groups])
fold=grouped_folds(groups)
alphas=(0.1,1,10,100); pred=np.zeros((len(y),len(classes)))
for r in range(5):
    tr=fold!=r; te=fold==r
    mu=X[tr].mean(0); sd=X[tr].std(0)+1e-6
    Xtr=(X[tr]-mu)/sd; Xte=(X[te]-mu)/sd
    # inner grouped split
    inner_groups=[g for g,f in zip(groups,tr) if f]
    ifold=grouped_folds(inner_groups,3,seed=1)
    best=None
    for a in alphas:
        err=0
        for s in range(3):
            itr=ifold!=s; ite=ifold==s
            Y=np.eye(len(classes))[y[tr][itr]]
            W=np.linalg.solve(Xtr[itr].T@Xtr[itr]+a*np.eye(Xtr.shape[1]),Xtr[itr].T@Y)
            err+=np.mean((Xtr[ite]@W).argmax(1)!=y[tr][ite])
        if best is None or err<best[1]: best=(a,err)
    a=best[0]; Y=np.eye(len(classes))[y[tr]]
    W=np.linalg.solve(Xtr.T@Xtr+a*np.eye(Xtr.shape[1]),Xtr.T@Y)
    pred[te]=Xte@W
p=pred.argmax(1)
rec={classes[k]:round(float((p[y==k]==k).mean()),3) for k in range(len(classes)) if (y==k).sum()}
out={'acc':round(float((p==y).mean()),4),'macro_recall':round(float(np.mean(list(rec.values()))),4),'per_class':rec,
     'n_groups':len(set(groups)),'n':len(y),'fold_sizes':[int((fold==r).sum()) for r in range(5)]}
print(json.dumps(out,indent=1))
json.dump({'meta':{'checkpoint':'convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5','grouped':True,
                   'python':sys.version.split()[0],'torch':torch.__version__},'probe_meanpool_grouped':out},open('probe_grouped6_results.json','w'),indent=1)
