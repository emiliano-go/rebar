#!/usr/bin/env python3
"""Argument-value selection on Rebar's paraphrase battery with Laya 0.6.0 English.

One row per (battery item, checked field). Candidates: the gold value plus 3
deterministic decoys of the same field drawn from the battery, excluding any
string that already occurs in the request text.

Two typed interfaces:
  choice  one question "Which <field> does this request mention?" over 4 values
  noul    one yes/no per candidate "Does this request mention the <field> '<v>'?"
          ranked by P(true)

PRE-REGISTERED (before the run):
  GO   if choice_top1 >= 0.80 AND noul_top1 >= 0.80 AND noul_pairwise >= 0.90
  KILL if choice_top1 <= 0.50 OR noul_pairwise <= 0.70
  else GREY.
"""
import json, random, statistics, sys, time
from collections import Counter, defaultdict
import laya

reg=None
items=json.load(open('/home/eclipse/Documents/GitHub/rebar/tool_system/paraphrase_battery.json'))['items']
rows=[]
for it in items:
    if it['kind']!='recall': continue
    for field, val in (it['gold'].get('check') or {}).items():
        rows.append((it, field, val))
# decoy pools per field from every checked value
pool=defaultdict(set)
for it in items:
    for f,v in (it['gold'].get('check') or {}).items(): pool[f].add(v)
rng=random.Random(0)
cases=[]
for it, field, gold in rows:
    text=it['text'].lower()
    dec=[v for v in sorted(pool[field], key=str) if v!=gold and str(v).lower() not in text]
    rng.shuffle(dec)
    cands=[gold]+dec[:3]
    if len(cands)<2: continue
    rng.shuffle(cands)
    cases.append({'id':it['id'],'field':field,'gold':gold,'cands':cands,'text':it['text']})
print('cases', len(cases), Counter(c['field'] for c in cases), flush=True)

agent=laya.load('convaiinnovations/laya', device='cpu')
ART={'item':'item','amount':'amount','who':'person','title':'title','value':'value'}[cases[0]['field']] if False else None

def art(f): return {'item':'item','amount':'amount','who':'person','title':'title','value':'value'}[f]

choice_q={}
for f in set(c['field'] for c in cases):
    pass
# one choice call per case (candidate set differs)
res=[]
t0=time.time()
for n,c in enumerate(cases):
    f=c['field']; a=art(f)
    q={'arg':{'type':'choice','instructions':'Which %s does this request mention?'%a,
              'criteria':{str(v):str(v) for v in c['cands']}}}
    o=agent.predict(c['text'],q)['answers']['arg']
    nq={('v%d'%i):{'type':'noul','instructions':"Does this request mention the %s '%s'?"%(a,v),
                   'criteria':{'true':'yes, the request mentions it','false':'no, it does not'}}
        for i,v in enumerate(c['cands'])}
    no=agent.predict(c['text'],nq)['answers']
    ptrue={str(v):no['v%d'%i]['noul'] for i,v in enumerate(c['cands'])}
    rank=sorted(ptrue,key=lambda k:-ptrue[k])
    res.append({'id':c['id'],'field':f,'gold':str(c['gold']),'cands':[str(v) for v in c['cands']],
                'choice':o['choice'],'p_choice_gold':o['probabilities'].get(str(c['gold'])),
                'noul_top1':rank[0],'p_noul_gold':ptrue[str(c['gold'])],
                'noul_pairwise':statistics.mean(1.0 if ptrue[str(c['gold'])]>ptrue[str(d)] else 0.0 for d in c['cands'] if str(d)!=str(c['gold']))})
    if (n+1)%20==0: print(n+1,'done',round(time.time()-t0,1),'s',flush=True)
out={'meta':{'checkpoint':'convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5',
             'laya_commit':'9b405a99f7b0de710d5bb27ff2621a7f86ef7db6','n':len(res),
             'python':sys.version.split()[0],'torch':__import__('torch').__version__,
             'transformers':__import__('transformers').__version__},
     'metrics':{'choice_top1':round(sum(r['choice']==r['gold'] for r in res)/len(res),4),
                'noul_top1':round(sum(r['noul_top1']==r['gold'] for r in res)/len(res),4),
                'noul_pairwise':round(statistics.mean(r['noul_pairwise'] for r in res),4),
                'by_field':{f:{'n':sum(1 for r in res if r['field']==f),
                               'choice_top1':round(sum(r['choice']==r['gold'] for r in res if r['field']==f)/max(1,sum(1 for r in res if r['field']==f)),3),
                               'noul_top1':round(sum(r['noul_top1']==r['gold'] for r in res if r['field']==f)/max(1,sum(1 for r in res if r['field']==f)),3)}
                           for f in sorted(set(r['field'] for r in res))}},
     'rows':res}
json.dump(out,open('arg_span_results.json','w'),indent=1)
print(json.dumps(out['metrics'],indent=1))
