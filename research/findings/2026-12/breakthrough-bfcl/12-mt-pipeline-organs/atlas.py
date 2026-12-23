import json, os, sys, re, ast
sys.path.insert(0,'tool_system')
os.environ.setdefault('TMPDIR','/data/agent-work/tmp/wt-mt-run')
import bfcl_official as O
from bfcl_runner import _multi_turn_with_agent
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
from bfcl_support import load_instances, load_possible_answers, _data_dir

def parse(call):
    s=str(call).strip(); m=re.match(r'^([A-Za-z_][\w\.]*)\s*\((.*)\)$', s, re.S)
    if not m: return (s,())
    try:
        node=ast.parse('f('+m.group(2)+')',mode='eval').body
        return (m.group(1), tuple(sorted((kw.arg, ast.dump(kw.value)) for kw in node.keywords)))
    except Exception: return (m.group(1), (('raw',m.group(2)),))

O._prepare_bfcl(); O._setup_work(); dd=_data_dir()
out=[]
for cat in O.MULTI_TURN:
    entries=load_instances(os.path.join(dd,'BFCL_v3_%s.json'%cat))
    possible=load_possible_answers(dd,cat)
    for e in entries:
        dt,tm=_multi_turn_with_agent(cat,e,dd)
        ch=multi_turn_checker(dt, possible.get(e['id'],[]), e, cat, O.MODEL_NAME)
        rec={'id':e['id'],'cat':cat,'valid':bool(ch.get('valid')),
             'err':ch.get('error_type')}
        if not rec['valid']:
            det=ch.get('details') or {}
            diffs=det.get('differences') or {}
            rec['diff_keys']={k:(str(v.get('model'))[:200],str(v.get('ground_truth'))[:200]) for k,v in diffs.items()} if isinstance(diffs,dict) else str(diffs)[:300]
            if det.get('missing_items') is not None:
                rec['missing']=[str(x)[:160] for x in det.get('missing_items') or []][:6]
            ff=None
            for i,m in enumerate(tm):
                got=[parse(x) for st in (dt[i] if i<len(dt) else []) for x in st]
                want=[parse(x) for x in (possible.get(e['id'],[])[i] if i<len(possible.get(e['id'],[])) else [])]
                if got!=want: ff=i; rec['ff']=i; rec['ff_got']=[x for st in dt[i] for x in st]; rec['ff_want']=possible.get(e['id'],[])[i]; break
            rec['turns']=len(dt)
            rec['last_trace']=tm[ff]['trace'][-4:] if ff is not None and ff<len(tm) else []
        out.append(rec)
        print('.',end='',flush=True)
    print(' done',cat,flush=True)
json.dump(out,open('/data/agent-work/tmp/wt-mt-run/atlas.json','w'),default=str,indent=0)
