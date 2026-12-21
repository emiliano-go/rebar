#!/usr/bin/env python3
"""DMAV transfer test on saved LongMemEval multi-session rows, full breakdown.

Pre-registered kill (cycle 10): the maintained count view must beat the flat
reader's EM on addressable (numeric-gold) rows. If it does not, the DMAV LME
branch is killed even though the maintenance itself is exact.

Ledger reconstruction variants (diagnostic, not new candidates):
  ov2       all evidence sentences with >=2 question content-word overlaps
  ov3       all evidence sentences with >=3 overlaps
  ov2_user  >=2 overlaps and only user turns
The view is the count of matching events. Delta correctness is checked by
maintaining the count per session and comparing with the batch count.

CPU only, no model. Writes deltaview-lme.json.
"""
import json, re
from collections import Counter
from pathlib import Path
MAIN=Path('/home/eclipse/Documents/GitHub/rebar')
ROWS=MAIN/'research/lme_llm_judge/qa_bench_main_full_local.json'
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/deltaview-lme.json')
STOP=set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all""".split())
def stem(w):
    w=w.lower()
    for s in ('ing','ed','es','s'):
        if len(w)>4 and w.endswith(s): return w[:-len(s)]
    return w
def content(t): return {stem(w) for w in re.findall(r'[a-z]+',t.lower()) if w not in STOP and len(w)>2}
def parse_docs(idx):
    d=DOCS/f"qa_{idx:04d}"/'docs'; out=[]
    for p in sorted(d.glob('*.md')):
        for line in p.read_text(errors='ignore').splitlines():
            m=re.match(r'^## (\d+) (User|Assistant)', line)
            role=m.group(2) if m else None
            if role:
                out.append((p.name, role, line))
            elif out:
                sn, ro, tx = out[-1]; out[-1]=(sn, ro, tx+' '+line)
    return out
def sents(t):
    t=re.sub(r'^#+ .*$','',t,flags=re.M)
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',t) if len(x.strip())>12]
def gold_form(g):
    g=str(g).strip()
    if g.isdigit(): return 'numeric'
    if len(g.split())<=4: return 'short'
    if 'prefer' in g.lower(): return 'rubric'
    if ',' in g or ';' in g: return 'list'
    return 'sentence'
def main():
    rows=json.loads(ROWS.read_text())['rows']
    ms=[r for r in rows if r['type']=='multi-session']
    out=[]
    for r in ms:
        gold=str(r['gold']).strip(); g=int(gold) if gold.isdigit() else None
        words=content(r['question'])
        turns=parse_docs(r['index'])
        variants={}
        for name,thr,useronly in [('ov2',2,False),('ov3',3,False),('ov2_user',2,True)]:
            ev=[]
            for sn,role,tx in turns:
                if useronly and role!='User': continue
                for s in sents(tx):
                    if len(words & content(s))>=thr: ev.append((sn,s))
            per=Counter(sn for sn,_ in ev); maintained=0; ok=True
            for sn,c in per.items():
                maintained+=c
                if maintained!=sum(v for k,v in per.items() if k<=sn): ok=False
            variants[name]={'count':len(ev),'distinct':len({v for _,v in ev}),'delta_ok':ok}
        out.append({'qid':r['qid'],'gold':g,'gold_raw':gold,'form':gold_form(gold),
                    'em':int(r['em']),'pred':r['pred'],'n_sessions':r['n_sessions'],**variants})
    def rate(xs,f): return round(sum(1 for x in xs if f(x))/max(len(xs),1),4)
    addr=[x for x in out if x['gold'] is not None]
    res={'rows':len(out),'addressable_numeric':len(addr),
         'flat_em_all':rate(out,lambda x:x['em']),'flat_em_addr':rate(addr,lambda x:x['em'])}
    for name in ('ov2','ov3','ov2_user'):
        res[name]={'exact_addr':rate(addr,lambda x,n=name:x[name]['count']==x['gold']),
                   'within1_addr':rate(addr,lambda x,n=name:abs(x[name]['count']-x['gold'])<=1),
                   'within5_addr':rate(addr,lambda x,n=name:abs(x[name]['count']-x['gold'])<=5),
                   'mae_addr':round(sum(abs(x[name]['count']-x['gold']) for x in addr)/max(len(addr),1),2),
                   'delta_ok_all':all(x[name]['delta_ok'] for x in out)}
    res['kill']=res['ov2']['exact_addr']<=res['flat_em_addr']
    # breakdown by gold form and by count-view error bucket (ov2)
    forms={}
    for f in sorted({x['form'] for x in out}):
        xs=[x for x in out if x['form']==f]
        forms[f]={'n':len(xs),'flat_em':rate(xs,lambda x:x['em']),
                  'ov2_exact':rate([x for x in xs if x['gold'] is not None],lambda x:x['ov2']['count']==x['gold']) if any(x['gold'] is not None for x in xs) else None}
    res['by_form']=forms
    buckets={'exact':[],'off1':[],'off2_5':[],'off_gt5':[]}
    for x in addr:
        e=abs(x['ov2']['count']-x['gold'])
        k='exact' if e==0 else 'off1' if e==1 else 'off2_5' if e<=5 else 'off_gt5'
        buckets[k].append(x)
    res['by_view_error']={k:{'n':len(v),'flat_em':rate(v,lambda x:x['em'])} for k,v in buckets.items()}
    res['flat_correct_dmav_wrong']=sum(1 for x in addr if x['em'] and x['ov2']['count']!=x['gold'])
    res['flat_wrong_dmav_correct']=sum(1 for x in addr if not x['em'] and x['ov2']['count']==x['gold'])
    OUT.write_text(json.dumps({'summary':res,'rows':out},indent=1))
    print(json.dumps(res,indent=1))
if __name__=='__main__': main()
