#!/usr/bin/env python3
"""State-transition ledger probe (cycle 14).

Substrate change: store add/remove transitions of the user's world instead of
mentions. A sentence "I bought a bike" adds bike; "I returned the bike" removes
it. The answer to "how many X" is the size of the maintained set, not the number
of mentions.

PRE-REGISTERED (before the run), on numeric-addressable multi-session rows:
  survive if exact >= flat EM + .10 AND MAE < 5
  kill    if exact <= flat EM
  otherwise inconclusive
CPU only, no model. Writes state-probe.json.
"""
import json, re
from collections import Counter
from pathlib import Path
MAIN=Path('/home/eclipse/Documents/GitHub/rebar')
ROWS=MAIN/'research/lme_llm_judge/qa_bench_main_full_local.json'
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/state-probe.json')
STOP=set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all very
really also then there here one two three""".split())
ADD={'buy':'buy','bought':'buy','get':'get','got':'get','purchase':'buy','purchased':'buy','acquire':'buy','acquired':'buy',
'adopt':'adopt','adopted':'adopt','rescue':'rescue','rescued':'rescue','receive':'receive','received':'receive',
'order':'order','ordered':'order','find':'find','found':'find','start':'start','started':'start','join':'join','joined':'join',
'make':'make','made':'make','build':'build','built':'build','plant':'plant','planted':'plant','win':'win','won':'win',
'add':'add','added':'add','keep':'keep','kept':'keep'}
REMOVE={'sell':'sell','sold':'sell','return':'return','returned':'return','lose':'lose','lost':'lose','give':'give','gave':'give',
'donate':'donate','donated':'donate','cancel':'cancel','canceled':'cancel','drop':'drop','dropped':'drop','break':'break','broke':'break',
'finish':'finish','finished':'finish','leave':'leave','left':'leave','remove':'remove','removed':'remove','delete':'delete','deleted':'delete'}
def content(t): return {w for w in re.findall(r'[a-z]+',t.lower()) if w not in STOP and len(w)>2}
def user_sents(idx):
    d=DOCS/f"qa_{idx:04d}"/'docs'; out=[]
    for p in sorted(d.glob('*.md')):
        txt=p.read_text(errors='ignore')
        for part in re.split(r'(?=^## \d+ (?:User|Assistant))',txt,flags=re.M):
            m=re.match(r'^## \d+ (User|Assistant)',part)
            if m and m.group(1)=='User':
                for s in re.split(r'(?<=[.!?])\s+|\n+',part):
                    if len(s.strip())>10: out.append(s.strip())
    return out
def transitions(s):
    toks=re.findall(r'[a-z]+',s.lower()); out=[]
    for i,w in enumerate(toks):
        if w in ADD or w in REMOVE:
            obj=[x for x in toks[i+1:i+6] if x not in STOP and len(x)>2]
            if obj:
                out.append((+1 if w in ADD else -1, obj[0]))
    return out
def main():
    rows=json.loads(ROWS.read_text())['rows']; out=[]
    for r in rows:
        if r['type']!='multi-session': continue
        gold=str(r['gold']).strip()
        if not gold.isdigit(): continue
        g=int(gold); ss=user_sents(r['index']); bal=Counter(); adds=Counter(); rems=Counter()
        for s in ss:
            for sign,obj in transitions(s):
                bal[obj]+=sign; (adds if sign>0 else rems)[obj]+=1
        qc=content(r['question'])
        rel=[e for e in bal if set(re.findall(r'[a-z]+',e)) & qc]
        out.append({'qid':r['qid'],'gold':g,'em':int(r['em']),
                    'net_total':sum(max(v,0) for v in bal.values()),
                    'net_rel':sum(max(bal[e],0) for e in rel) if rel else 0,
                    'add_total':sum(adds.values()),'remove_total':sum(rems.values()),
                    'n_rel':len(rel)})
    n=len(out); flat=sum(x['em'] for x in out)/n
    def m(k): return {'exact':round(sum(x[k]==x['gold'] for x in out)/n,4),
                     'within5':round(sum(abs(x[k]-x['gold'])<=5 for x in out)/n,4),
                     'mae':round(sum(abs(x[k]-x['gold']) for x in out)/n,2)}
    res={'n':n,'flat_em':round(flat,4),'net_total':m('net_total'),'net_rel':m('net_rel'),
         'add_total':m('add_total')}
    res['survive']={k:(res[k]['exact']>=flat+.10 and res[k]['mae']<5) for k in ('net_total','net_rel','add_total')}
    res['kill']={k:(res[k]['exact']<=flat) for k in ('net_total','net_rel','add_total')}
    OUT.write_text(json.dumps({'summary':res,'rows':out},indent=1))
    print(json.dumps(res,indent=1))
if __name__=='__main__': main()
