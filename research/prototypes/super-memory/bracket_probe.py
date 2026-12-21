#!/usr/bin/env python3
"""Bracketed aggregation probe (cycle 12).

Instead of committing to one event-extraction specification, compute the
aggregate under several and return the interval
    [count(intersection), count(union)].
If the interval is narrow, answer; if wide, abstain or ask. This is a
set-valued answer mechanism, not a maintained single view.

PRE-REGISTERED (before the run):
  survive  if gold is inside the bracket on >= .60 of addressable rows
           AND median bracket width <= 5
  kill     if coverage < .40 OR median width > 10
  otherwise inconclusive
Baseline: the flat reader's EM on the same rows.

CPU only, no model. Writes bracket-probe.json.
"""
import json, re, statistics
from collections import Counter
from pathlib import Path
MAIN=Path('/home/eclipse/Documents/GitHub/rebar')
ROWS=MAIN/'research/lme_llm_judge/qa_bench_main_full_local.json'
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/bracket-probe.json')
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
        cur=None
        for line in p.read_text(errors='ignore').splitlines():
            m=re.match(r'^## (\d+) (User|Assistant)',line)
            if m: cur=[p.name,m.group(2),line]
            elif cur is not None: cur[2]+=' '+line
            if line.startswith('## 0') and cur: pass
        # simpler: treat each file as one session, split turns by header
        txt=p.read_text(errors='ignore')
        for part in re.split(r'(?=^## \d+ (?:User|Assistant))',txt,flags=re.M):
            m=re.match(r'^## \d+ (User|Assistant)',part)
            if m: out.append((p.name,m.group(1),part))
    return out
def sents(t):
    t=re.sub(r'^#+ .*$','',t,flags=re.M)
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',t) if len(x.strip())>12]
def main():
    rows=json.loads(ROWS.read_text())['rows']
    ms=[r for r in rows if r['type']=='multi-session']
    out=[]
    for r in ms:
        gold=str(r['gold']).strip()
        if not gold.isdigit(): continue
        g=int(gold); words=content(r['question']); turns=parse_docs(r['index'])
        sets={}
        for name,thr,user in [('ov2',2,False),('ov3',3,False),('ov2u',2,True)]:
            ev=set()
            for sn,role,tx in turns:
                if user and role!='User': continue
                for s in sents(tx):
                    if len(words & content(s))>=thr: ev.add((sn,re.sub(r'\W+',' ',s.lower()).strip()))
            sets[name]=ev
        inter=set.intersection(*sets.values()); union=set.union(*sets.values())
        lo,hi=len(inter),len(union)
        out.append({'qid':r['qid'],'gold':g,'em':int(r['em']),'lo':lo,'hi':hi,'width':hi-lo,
                    'covered':lo<=g<=hi,'counts':{k:len(v) for k,v in sets.items()}})
    n=len(out); cov=sum(x['covered'] for x in out)/n
    med=statistics.median(x['width'] for x in out)
    flat=sum(x['em'] for x in out)/n
    narrow=[x for x in out if x['width']<=5]
    res={'n':n,'coverage':round(cov,4),'median_width':med,'flat_em':round(flat,4),
         'narrow_n':len(narrow),'narrow_coverage':round(sum(x['covered'] for x in narrow)/max(len(narrow),1),4),
         'mean_lo':round(sum(x['lo'] for x in out)/n,2),'mean_hi':round(sum(x['hi'] for x in out)/n,2),
         'mean_gold':round(sum(x['gold'] for x in out)/n,2),
         'survive':cov>=.60 and med<=5,'kill':cov<.40 or med>10}
    OUT.write_text(json.dumps({'summary':res,'rows':out},indent=1))
    print(json.dumps(res,indent=1))
if __name__=='__main__': main()
