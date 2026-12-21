#!/usr/bin/env python3
"""Conditional-memory answer probe (cycle 27).

Substrate: a hashed n-gram lookup table over evidence sentences. Query with the
question's n-grams, retrieve candidate answer values from matching sentences,
rank by weighted shared n-grams. This tests whether lookup-table memory can
manufacture the answer pool better than the fused reader pool.

PRE-REGISTERED (before the run), on 500 saved rows:
  survive if gold r@10 >= .20
  kill    if gold r@10 < .12
Baselines: saved fused pool gold recall .178, saved contains_gold .256.
CPU only, stdlib. Writes engram-answer-probe.json.
"""
import json, math, re
from collections import Counter, defaultdict
from pathlib import Path
MAIN=Path('/home/eclipse/Documents/GitHub/rebar')
ROWS=MAIN/'research/lme_llm_judge/qa_bench_main_full_local.json'
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/engram-answer-probe.json')
STOP=set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all very
really also then there here""".split())
def toks(t): return [w for w in re.findall(r"[a-z]+",t.lower()) if w not in STOP and len(w)>1]
def grams(ws,n=3):
    out=set()
    for k in range(1,n+1):
        for i in range(len(ws)-k+1): out.add(tuple(ws[i:i+k]))
    return out
def norm(s):
    s=str(s).lower().strip(); s=re.sub(r"[^a-z0-9 ]+"," ",s); return re.sub(r"\s+"," ",s).strip()
def match(gold,val):
    g,v=norm(gold),norm(val)
    if not g or not v: return False
    if g==v or g in v or v in g: return True
    gn,vn=re.findall(r"\d+(?:\.\d+)?",g),re.findall(r"\d+(?:\.\d+)?",v)
    return bool(gn and vn and set(gn)&set(vn))
def candidates(s):
    out=set()
    for m in re.finditer(r"\b\d+(?:\.\d+)?\b",s): out.add(m.group(0))
    for m in re.finditer(r"\bthe ([a-z][a-z ]{1,30})",s.lower()):
        p=m.group(1).strip()
        if p: out.add(p)
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})\b",s): out.add(m.group(1))
    for m in re.finditer(r"['\"]([^'\"]{2,40})['\"]",s): out.add(m.group(1))
    return out
def main():
    rows=json.loads(ROWS.read_text())['rows']; hits={1:0,5:0,10:0}; n=0; shuf={1:0,5:0,10:0}
    per=[]
    for r in rows:
        d=DOCS/f"qa_{r['index']:04d}"/'docs'
        if not d.exists(): continue
        sents=[]
        for p in sorted(d.glob('*.md')):
            for s in re.split(r'(?<=[.!?])\s+|\n+',p.read_text(errors='ignore')):
                if 15<len(s)<400: sents.append(s)
        sents=sents[:120]
        cand=[]  # (value, grams)
        df=Counter()
        for s in sents:
            ws=toks(s); gs=grams(ws)
            for g in gs: df[g]+=1
            for v in candidates(s): cand.append((v,gs))
        if not cand: continue
        qg=grams(toks(r['question']))
        score=defaultdict(float)
        for v,gs in cand:
            sc=sum(1.0/math.log(2+df[g]) for g in (qg & gs))
            if sc>score[norm(v)]: score[norm(v)]=sc
        ranked=[v for v,_ in sorted(score.items(),key=lambda x:-x[1])]
        n+=1
        for k in (1,5,10): hits[k]+=any(match(r['gold'],v) for v in ranked[:k])
        # shuffled-question control
        import random
        qq=toks(r['question']); random.Random(0).shuffle(qq)
        qgs=grams(qq); sc2=defaultdict(float)
        for v,gs in cand:
            s2=sum(1.0/math.log(2+df[g]) for g in (qgs & gs))
            if s2>sc2[norm(v)]: sc2[norm(v)]=s2
        ranked2=[v for v,_ in sorted(sc2.items(),key=lambda x:-x[1])]
        for k in (1,5,10): shuf[k]+=any(match(r['gold'],v) for v in ranked2[:k])
        per.append({'qid':r['qid'],'type':r['type'],'gold':r['gold'],'top10':ranked[:10]})
    res={'n':n,'r1':round(hits[1]/n,4),'r5':round(hits[5]/n,4),'r10':round(hits[10]/n,4),
         'shuffled_r10':round(shuf[10]/n,4),'baseline_fused_pool':.178,'baseline_contains_gold':.256,
         'survive':hits[10]/n>=.20,'kill':hits[10]/n<.12}
    OUT.write_text(json.dumps({'summary':res,'rows':per},indent=1))
    print(json.dumps(res,indent=1))
if __name__=='__main__': main()
