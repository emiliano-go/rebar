#!/usr/bin/env python3
"""Per-event binary certification probe (cycle 31).

Mechanism: instead of choosing an aggregate count, certify each candidate event
with a yes/no question and let a deterministic counter count the accepted ones.
Binary certification may be easier for a 3M arm than 13-way count selection.

PRE-REGISTERED (before the run), 12 multi-session count rows, up to 8 candidates:
  survive if event precision >= .70 AND count exact >= .50
  kill    if event precision < .50 OR count exact < .20
Precision = accepted candidates from gold sessions / accepted candidates.
CPU only, one thread, no product code. Writes event-certify-probe.json.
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
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/event-certify-probe.json')
STOP=set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all very""".split())
def content(t): return {w for w in re.findall(r'[a-z]+',t.lower()) if w not in STOP and len(w)>2}
def ids_of(t): return torch.tensor([[b for b in t.encode()]])
def main():
    torch.set_num_threads(1)
    model,_=load_arm(CKPT); model.eval()
    rows=json.load(open(ROWS))['rows']
    ms=[r for r in rows if r['type']=='multi-session' and not r['abst'] and str(r['gold']).strip().isdigit()]
    rows_used=[]; acc_n=0; acc_gold=0; exact=0; n=0
    for r in ms[:12]:
        gold=int(str(r['gold']).strip()); qc=content(r['question'])
        d=DOCS/f"qa_{r['index']:04d}"/'docs'
        cands=[]
        for p in sorted(d.glob('*.md')):
            sess=p.name
            for s in re.split(r'(?<=[.!?])\s+|\n+',p.read_text(errors='ignore')):
                s=s.strip()
                if 20<len(s)<300 and len(qc & content(s))>=1:
                    cands.append((sess,s))
        if not cands: continue
        # cap 8, spread across sessions
        seen=set(); cap=[]
        for sess,s in cands:
            if sess in seen and len(cap)>=4: continue
            seen.add(sess); cap.append((sess,s))
            if len(cap)>=8: break
        acc=[]
        for sess,s in cap:
            prompt=f"Question: {r['question']}\nEvent: {s}\nDoes this event count toward the answer? Answer yes or no.\nAnswer:"
            with torch.no_grad(): out=model(ids_of(prompt))
            lg=(out[0] if isinstance(out,tuple) else out)[0,-1].float()
            lp=torch.log_softmax(lg,-1)
            yes=float(lp[ord('y')]); no=float(lp[ord('n')])
            if yes>no: acc.append((sess,s))
        gold_sessions=set(r['answer_session_ids'] or [])
        acc_n+=len(acc); acc_gold+=sum(1 for sess,_ in acc if sess in gold_sessions)
        exact+=int(len(acc)==gold); n+=1
        rows_used.append({'qid':r['qid'],'gold':gold,'accepted':len(acc),'n_cand':len(cap),
                          'accepted_gold_sessions':sum(1 for sess,_ in acc if sess in gold_sessions)})
    prec=acc_gold/max(acc_n,1); ce=exact/max(n,1)
    res={'rows':n,'accepted':acc_n,'accepted_from_gold_sessions':acc_gold,
         'event_precision':round(prec,4),'count_exact':round(ce,4),
         'survive':(prec>=.70 and ce>=.50),'kill':(prec<.50 or ce<.20),'per_row':rows_used}
    OUT.write_text(json.dumps(res,indent=1)); print(json.dumps(res,indent=1))
if __name__=='__main__': main()
