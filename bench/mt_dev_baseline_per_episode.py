#!/usr/bin/env python3
"""Fresh-process production MT baseline with per-episode validity (dev split)."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'tool_system')); sys.path.insert(0, ROOT)
from collections import Counter
from organ.head_registry import apply_defaults as _apply_defaults
_apply_defaults()

from mt_oracle_ablations import (load_entries, dev_rows, MultiTurnAgent, Env,
    _multi_turn_functions, user_text, norm_call, multi_turn_checker, MODEL_NAME, DATA)
e,p=load_entries(); rows=dev_rows(e,p)
results=[]; valid=0; total_turns=0; ex_calls=0; ex_state=0; by=Counter(); errs=Counter()
for cat,entry,poss in rows:
    funcs,holdout=_multi_turn_functions(entry,DATA)
    agent=MultiTurnAgent(entry,cat,funcs,holdout)
    gt_env=Env(entry,cat,model_name='mt_basegt_%s'%entry['id'].replace('-','_'))
    decoded=[]
    for ti in range(len(entry['question'])):
        if ti in holdout:
            agent.add_functions(holdout[ti]); query=''
        else:
            query=user_text({'question':[entry['question'][ti]]})
        steps=agent.turn(query,injected=ti in holdout); decoded.append(steps)
        gold=poss[ti] if ti<len(poss) else []
        got=[c for step in steps for c in step]
        total_turns+=1
        ex_calls+=int([norm_call(x) for x in got]==[norm_call(x) for x in gold])
        for c in gold:
            try: gt_env.execute([c])
            except Exception: pass
        ex_state+=int(agent._state_digest(agent.env.instances)==agent._state_digest(gt_env.instances))
    try:
        chk=multi_turn_checker(decoded,poss,entry,cat,'mt_base_check_%s'%entry['id'].replace('-','_'))
        ok=bool(chk.get('valid')); err='' if ok else (chk.get('error_type') or 'invalid')
    except Exception as exc:
        ok=False; err='adapter_error:%s'%type(exc).__name__
    valid+=int(ok); by[cat]+=int(ok); errs[err]+=1
    results.append({'id':entry['id'],'category':cat,'valid':ok,'error':err,'decoded':decoded})
out={'valid':valid,'episodes':len(rows),'accuracy':valid/len(rows),'by_category':dict(by),
     'error_types':dict(errs),'per_turn':{'exact_calls':ex_calls,'exact_state':ex_state,'total':total_turns,
     'exact_calls_rate':ex_calls/total_turns,'exact_state_rate':ex_state/total_turns},'results':results}
print(json.dumps(out,indent=2,sort_keys=True))
