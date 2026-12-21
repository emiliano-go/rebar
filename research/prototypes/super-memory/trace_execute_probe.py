#!/usr/bin/env python3
"""Trace-then-execute probe (cycle 32).

Mechanism: instead of answering a count, the arm emits an event trace
(session | short text), and a deterministic executor counts unique traced
events. The stack-task evidence says tracing is much easier than concluding;
this tests whether that holds for memory.

PRE-REGISTERED (before the run), 8 multi-session count rows:
  survive if count exact >= .50 AND session precision >= .70
  kill    if count exact < .20 OR session precision < .50
CPU only, one thread, no product code. Writes trace-execute-probe.json.
"""
import json, os, re, sys
from pathlib import Path
import torch
MAIN='/home/eclipse/Documents/GitHub/rebar'
sys.path.insert(0,os.path.join(MAIN,'model'))
from loader import load_arm
CKPT=os.path.join(MAIN,'models/rebar-intent-v3d.pt')
ROWS=os.path.join(MAIN,'research/lme_llm_judge/qa_bench_main_full_local.json')
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/trace-execute-probe.json')
def ids_of(t): return torch.tensor([[b for b in t.encode()]])
def main():
    torch.set_num_threads(1)
    model,_=load_arm(CKPT); model.eval()
    rows=json.load(open(ROWS))['rows']
    ms=[r for r in rows if r['type']=='multi-session' and not r['abst'] and str(r['gold']).strip().isdigit()][:8]
    out=[]; n=0; exact=0; got=0; good=0
    for r in ms:
        d=DOCS/f"qa_{r['index']:04d}"/'docs'
        parts=[]
        for p in sorted(d.glob('*.md'))[:4]:
            txt=p.read_text(errors='ignore')
            parts.append(f"[{p.stem}] "+re.sub(r'\s+',' ',txt)[:400])
        ctx='\n'.join(parts)
        prompt=(f"Question: {r['question']}\nMemory:\n{ctx}\n"
                f"List each relevant event as: <session> | <short text>\nEvents:\n")
        ids=[b for b in prompt.encode()]
        gen=[]
        for _ in range(32):
            with torch.no_grad(): o=model(torch.tensor([ids]))
            lg=(o[0] if isinstance(o,tuple) else o)[0,-1]
            b=int(lg.argmax())
            if b>255: break
            ids.append(b); gen.append(b)
            if bytes(gen).endswith(b'\n\n'): break
        text=bytes(gen).decode('utf-8','ignore')
        traced=[l.split('|')[0].strip(' []') for l in text.splitlines() if '|' in l]
        traced=[t for t in traced if t]
        gold_sessions=set(r['answer_session_ids'] or [])
        got+=len(traced); good+=sum(1 for t in traced if any(t in g or g in t for g in gold_sessions))
        cnt=len(set(traced)); g=int(str(r['gold']).strip())
        n+=1; exact+=int(cnt==g)
        out.append({'qid':r['qid'],'gold':g,'count':cnt,'traced':traced[:8],'raw':text[:120]})
    prec=good/max(got,1); ce=exact/max(n,1)
    res={'rows':n,'traced':got,'traced_from_gold_sessions':good,'session_precision':round(prec,4),
         'count_exact':round(ce,4),'survive':(ce>=.50 and prec>=.70),'kill':(ce<.20 or prec<.50),'per_row':out}
    OUT.write_text(json.dumps(res,indent=1)); print(json.dumps({k:v for k,v in res.items() if k!='per_row'},indent=1))
    for x in out: print(x)
if __name__=='__main__': main()
