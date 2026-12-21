#!/usr/bin/env python3
"""Serving-budget composition model (cycle 15).

Pivots to the measured decode/serving wins: row packing (bandwidth),
pool elision (compute), KV/prefix admission. The model is deliberately a
bottleneck model, not a simulator: step = max(weight/row_speedup,
compute_after_pool_elision, kv) + fixed.

PRE-REGISTERED (before the run):
  survive if pool elision after row packing gives >= 1.2x over row packing
  alone in the base scenario
  kill if < 1.1x, or if KV becomes the binding term after elision
Inputs are measured elsewhere; the composition is MODELED, not measured.
"""
import json
from pathlib import Path
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/serving-budget.json')
BASE={'weight':22.0,'compute':7.0,'kv':1.5,'fixed':0.9}
ROW=4.5
SCEN={'conservative':2.0,'base':3.0,'optimistic':4.0}
def step(w,c,k,f): return max(w,c,k)+f
res={'baseline_ms':round(step(BASE['weight'],BASE['compute'],BASE['kv'],BASE['fixed']),2),'row_speedup_measured':ROW,'scenarios':{}}
base=step(BASE['weight'],BASE['compute'],BASE['kv'],BASE['fixed'])
pack_only=step(BASE['weight']/ROW,BASE['compute'],BASE['kv'],BASE['fixed'])
for name,cut in SCEN.items():
    c=max(BASE['compute']-cut,0.5)
    s=step(BASE['weight']/ROW,c,BASE['kv'],BASE['fixed'])
    res['scenarios'][name]={'compute_after_elision':c,'step_ms':round(s,2),
                            'speedup_vs_base':round(base/s,2),
                            'over_row_packing':round(pack_only/s,2),
                            'binding':max([('weight',BASE['weight']/ROW),('compute',c),('kv',BASE['kv'])],key=lambda x:x[1])[0]}
res['row_packing_only']={'step_ms':round(pack_only,2),'speedup_vs_base':round(base/pack_only,2)}
res['survive']=all(v['over_row_packing']>=1.2 for v in res['scenarios'].values())
res['kill']=any(v['over_row_packing']<1.1 or v['binding']=='kv' for v in res['scenarios'].values())
OUT.write_text(json.dumps(res,indent=1)); print(json.dumps(res,indent=1))
