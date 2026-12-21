#!/usr/bin/env python3
"""Pattern-induced event ledger probe (cycle 13).

Instead of bag-of-words sentence overlap, induce verb-object event patterns
from the evidence itself and count only events whose frame matches the
question. Three specifications, from strict to loose.

PRE-REGISTERED (before the run), on numeric-addressable multi-session rows:
  survive if pattern exact-count accuracy >= flat EM + .10 AND MAE < 5
  kill    if pattern exact-count accuracy <= flat EM
  otherwise inconclusive
CPU only, no model. Writes pattern-probe.json.
"""
import json, re
from collections import Counter
from pathlib import Path
MAIN=Path('/home/eclipse/Documents/GitHub/rebar')
ROWS=MAIN/'research/lme_llm_judge/qa_bench_main_full_local.json'
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/pattern-probe.json')
STOP=set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all very
really also then there here one two three""".split())
VERBS={'buy':'buy','bought':'buy','get':'get','got':'get','go':'go','went':'go','run':'run','ran':'run',
 'eat':'eat','ate':'eat','drink':'drink','drank':'drink','write':'write','wrote':'write','take':'take','took':'take',
 'give':'give','gave':'give','meet':'meet','met':'meet','leave':'leave','left':'leave','find':'find','found':'find',
 'lose':'lose','lost':'lose','build':'build','built':'build','break':'break','broke':'break','make':'make','made':'make',
 'read':'read','sell':'sell','sold':'sell','tell':'tell','told':'tell','think':'think','thought':'think',
 'bring':'bring','brought':'bring','catch':'catch','caught':'catch','teach':'teach','taught':'teach',
 'spend':'spend','spent':'spend','send':'send','sent':'send','keep':'keep','kept':'keep','hold':'hold','held':'hold',
 'win':'win','won':'win','wear':'wear','wore':'wear','use':'use','used':'use','visit':'visit','visited':'visit',
 'cook':'cook','cooked':'cook','fix':'fix','fixed':'fix','clean':'clean','cleaned':'clean','return':'return','returned':'return',
 'borrow':'borrow','borrowed':'borrow','paint':'paint','painted':'paint','move':'move','moved':'move','pack':'pack','packed':'pack',
 'attend':'attend','attended':'attend','watch':'watch','watched':'watch','play':'play','played':'play','call':'call','called':'call',
 'order':'order','ordered':'order','cancel':'cancel','canceled':'cancel','start':'start','started':'start','finish':'finish','finished':'finish',
 'join':'join','joined':'join','replace':'replace','replaced':'replace','upgrade':'upgrade','upgraded':'upgrade','adopt':'adopt','adopted':'adopt',
 'rescue':'rescue','rescued':'rescue','plant':'plant','planted':'plant','repair':'repair','repaired':'repair','lead':'lead','led':'lead',
 'work':'work','worked':'work','pick':'pick','picked':'pick','give':'give','live':'live','lived':'live'}
def stem(w):
    w=w.lower()
    for s in ('ing','ed','es','s'):
        if len(w)>4 and w.endswith(s): return w[:-len(s)]
    return w
def content(t): return {stem(w) for w in re.findall(r'[a-z]+',t.lower()) if w not in STOP and len(w)>2}
def turns(idx):
    d=DOCS/f"qa_{idx:04d}"/'docs'; out=[]
    for p in sorted(d.glob('*.md')):
        txt=p.read_text(errors='ignore')
        for part in re.split(r'(?=^## \d+ (?:User|Assistant))',txt,flags=re.M):
            m=re.match(r'^## \d+ (User|Assistant)',part)
            if m: out.append((p.name,m.group(1),part))
    return out
def sents(t):
    t=re.sub(r'^#+ .*$','',t,flags=re.M)
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',t) if len(x.strip())>12]
def frames(s):
    toks=re.findall(r"[a-z]+",s.lower()); out=[]
    for i,w in enumerate(toks):
        v=VERBS.get(w)
        if not v: continue
        obj=[x for x in toks[i+1:i+7] if x not in STOP and len(x)>2]
        if obj: out.append((v,obj[0],tuple(obj[:3])))
    return out
def main():
    rows=json.loads(ROWS.read_text())['rows']
    out=[]
    for r in rows:
        if r['type']!='multi-session': continue
        gold=str(r['gold']).strip()
        if not gold.isdigit(): continue
        g=int(gold); qv={VERBS[w] for w in re.findall(r'[a-z]+',r['question'].lower()) if w in VERBS}
        qc=content(r['question']); ev=[]
        for sn,role,tx in turns(r['index']):
            for s in sents(tx):
                for v,head,obj in frames(s): ev.append((sn,v,head,obj))
        pat_sessions=Counter((v,head) for sn,v,head,obj in ev)
        variants={
          'verb': [e for e in ev if e[1] in qv],
          'verb_obj': [e for e in ev if e[1] in qv and (qc & set(e[3]))],
          'verb_obj_rec': [e for e in ev if e[1] in qv and (qc & set(e[3])) and pat_sessions[(e[1],e[2])]>=2],
        }
        out.append({'qid':r['qid'],'gold':g,'em':int(r['em']),**{k:len(v) for k,v in variants.items()},
                    'n_frames':len(ev),'q_verbs':sorted(qv)})
    n=len(out); flat=sum(x['em'] for x in out)/n
    res={'n':n,'flat_em':round(flat,4)}
    for k in ('verb','verb_obj','verb_obj_rec'):
        res[k]={'exact':round(sum(x[k]==x['gold'] for x in out)/n,4),
                'within5':round(sum(abs(x[k]-x['gold'])<=5 for x in out)/n,4),
                'mae':round(sum(abs(x[k]-x['gold']) for x in out)/n,2)}
    res['survive']={k:(res[k]['exact']>=flat+.10 and res[k]['mae']<5) for k in ('verb','verb_obj','verb_obj_rec')}
    res['kill']={k:(res[k]['exact']<=flat) for k in ('verb','verb_obj','verb_obj_rec')}
    OUT.write_text(json.dumps({'summary':res,'rows':out},indent=1))
    print(json.dumps(res,indent=1))
if __name__=='__main__': main()
