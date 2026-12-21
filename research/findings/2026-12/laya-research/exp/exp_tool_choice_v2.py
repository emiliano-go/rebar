#!/usr/bin/env python3
"""Tool-family selection on Rebar's paraphrase battery, Laya 0.6.0 English checkpoint.

v2 after a 20-item pilot: short option text ("name: registry description") beat
the field/keyword render (choice6 0.85 vs 0.20), and a `none` option collapsed
choice to `none` on every row. v2 therefore measures, on all 188 items:

  C6_short        6 tools, short options
  C7_short        6 tools + none
  C34_short       all 33 registry tools, short options
  C6_gate         choice6 + a separate `noul` refusal question in the same call;
                  the answer is `none` when P(refuse) >= 0.5, else the choice

Reference: Rebar deterministic routing 169/170 recall, 18/18 precision.
These are exploratory after the pilot; the pilot rows are reported too.
"""
import json, os, statistics, sys, time
from collections import Counter
import laya

ROOT="/data/agent-work/wt-laya-research"
OUT=os.path.join(ROOT,"exp","tool_choice_v2_results.json")
BATTERY="/home/eclipse/Documents/GitHub/rebar/tool_system/paraphrase_battery.json"
REGISTRY="/home/eclipse/Documents/GitHub/rebar-mcp/tools_registry.json"
reg={t['name']:t for t in json.load(open(REGISTRY))['tools']}
items=json.load(open(BATTERY))['items']
six=['shopping','expenses','meetings','meds','books','facts']

def short(n): return "%s: %s" % (n, reg[n].get('description',''))

def q_choice(names, none=False):
    crit={n:short(n) for n in names}
    if none: crit['none']='none: no tool applies'
    return {'tool':{'type':'choice','instructions':'Which tool should handle this request?','criteria':crit}}

def q_gate():
    q=q_choice(six)
    q['refuse']={'type':'noul','instructions':'Should this request be refused because no listed tool applies?',
                 'criteria':{'true':'yes, no listed tool applies','false':'no, one of the listed tools applies'}}
    return q

def run(q, max_len, hml):
    t=time.time()
    out=agent.predict_batch([i['text'] for i in items], q, batch_size=8, max_len=max_len, head_max_len=hml)
    return out, time.time()-t

def score(out, mode):
    rows=[]
    for i,o in zip(items,out):
        a=o['answers']
        if mode=='gate':
            ch='none' if a['refuse']['noul']>=0.5 else a['tool']['choice']
        else:
            ch=a['tool']['choice']
        rows.append((i,ch))
    rec=[(i,c) for i,c in rows if i['kind']=='recall']
    pre=[(i,c) for i,c in rows if i['kind']!='recall']
    return {'recall_top1':round(sum(c==i['gold']['tool'] for i,c in rec)/len(rec),4),
            'precision_none':round(sum(c=='none' for i,c in pre)/len(pre),4),
            'n_recall':len(rec),'n_precision':len(pre),
            'top_choices':Counter(c for _,c in rows).most_common(6)}

print('loadavg', open('/proc/loadavg').read().strip(), flush=True)
t=time.time(); agent=laya.load('convaiinnovations/laya', device='cpu'); load_s=time.time()-t
res={'meta':{'checkpoint':'convaiinnovations/laya@ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5',
             'laya_commit':'9b405a99f7b0de710d5bb27ff2621a7f86ef7db6',
             'python':sys.version.split()[0],'torch':__import__('torch').__version__,
             'transformers':__import__('transformers').__version__,
             'load_s':round(load_s,2),'loadavg':open('/proc/loadavg').read().strip(),
             'n_items':len(items)},'runs':{}}
for name,q,ml,hml,mode in [
    ('C6_short',q_choice(six),512,192,'choice'),
    ('C7_short',q_choice(six,True),512,192,'choice'),
    ('C34_short',q_choice(list(reg)),1024,512,'choice'),
    ('C6_gate',q_gate(),512,192,'gate'),
]:
    print('run',name,flush=True)
    out,dt=run(q,ml,hml)
    s=score(out,mode); s.update({'wall_s':round(dt,1),'s_per_item':round(dt/len(items),3)})
    print(name,json.dumps(s),flush=True)
    res['runs'][name]={'metrics':s,
        'answers':[{'id':i['id'],'kind':i['kind'],'gold':i['gold'].get('tool') if i['kind']=='recall' else None,
                    'choice':('none' if (mode=='gate' and o['answers']['refuse']['noul']>=0.5) else o['answers']['tool']['choice']),
                    'p_refuse':o['answers']['refuse']['noul'] if mode=='gate' else None,
                    'p_gold':o['answers']['tool']['probabilities'].get(i['gold'].get('tool')) if i['kind']=='recall' else None}
                   for i,o in zip(items,out)]}
json.dump(res,open(OUT,'w'),indent=1)
print('wrote',OUT,flush=True)
