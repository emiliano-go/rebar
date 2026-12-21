#!/usr/bin/env python3
"""Exact entity-attribute slot keying probe (cycle 29).

Builds a relational table from evidence sentences: key = (subject head, verb),
value = object phrase / number. Queries with the question's (entity, verb).
Control: same verb, but the entity is replaced by a random subject head from the
same row's table, so the control cannot share the row-specific entity signal.

PRE-REGISTERED (before the run), 500 saved rows:
  survive if r@10 >= .20 AND r@10 - cross_entity_control_r@10 >= .10
  kill    if margin < .05
CPU only, stdlib. Writes slot-key-probe.json.
"""
import json, math, random, re
from collections import Counter, defaultdict
from pathlib import Path
MAIN=Path('/home/eclipse/Documents/GitHub/rebar')
ROWS=MAIN/'research/lme_llm_judge/qa_bench_main_full_local.json'
DOCS=Path('/data/agent-work/tmp/lme_qa_llm_judge_full')
OUT=Path('/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/slot-key-probe.json')
STOP=set("""a an the i me my we our you your it its this that these those is are was were be been
to of in on at for from with and or but do does did have has had how many number much what which who
when where why can could should would will just about into over under more most some any all very
really also then there here""".split())
VERBS=set("""buy bought get got use used lead led work worked spend spent make made read sell sold
return returned lose lost give gave adopt adopted rescue rescued receive received order ordered
find found start started join joined build built plant planted win won keep kept clean cleaned
fix fixed paint painted move moved pack packed visit visited cook cooked watch watched play played
write wrote call called meet met take took leave left cancel canceled add added remove removed
finish finished attend attended run ran eat ate drink drank""".split())
def stem(w):
    for s in ('ing','ed','es','s'):
        if len(w)>4 and w.endswith(s): return w[:-len(s)]
    return w
def toks(t): return re.findall(r'[a-z]+',t.lower())
def norm(s):
    s=str(s).lower().strip(); s=re.sub(r'[^a-z0-9 ]+',' ',s); return re.sub(r'\s+',' ',s).strip()
def match(gold,val):
    g,v=norm(gold),norm(val)
    if not g or not v: return False
    if g==v or g in v or v in g: return True
    gn,vn=re.findall(r'\d+(?:\.\d+)?',g),re.findall(r'\d+(?:\.\d+)?',v)
    return bool(gn and vn and set(gn)&set(vn))
def slot(s):
    ws=toks(s); vi=None
    for i,w in enumerate(ws):
        if w in VERBS: vi=i; break
    if vi is None: return None
    head=[w for w in ws[:vi] if w not in STOP and len(w)>2]
    obj=[w for w in ws[vi+1:] if w not in STOP and len(w)>1][:4]
    if not head or not obj: return None
    return stem(head[-1]), ws[vi], " ".join(obj[:3]), obj[0]
def qslot(q):
    ws=toks(q); vi=None
    for i,w in enumerate(ws):
        if w in VERBS: vi=i; break
    if vi is None: return None, None
    ents=[w for w in ws[:vi] if w not in STOP and len(w)>2]
    return (stem(ents[-1]) if ents else None), ws[vi]
def main():
    rows=json.loads(ROWS.read_text())['rows']; hits={1:0,5:0,10:0}; ctrl={1:0,5:0,10:0}; n=0
    for r in rows:
        d=DOCS/f"qa_{r['index']:04d}"/'docs'
        if not d.exists(): continue
        table=defaultdict(list)
        for p in sorted(d.glob('*.md')):
            for s in re.split(r'(?<=[.!?])\s+|\n+',p.read_text(errors='ignore')):
                if not (15<len(s)<400): continue
                sl=slot(s)
                if sl:
                    subj,v,val,head=sl
                    table[(subj,v)].append(val)
                    table[(subj,v)].append(head)
        if not table: continue
        qe,qv=qslot(r['question'])
        if qv is None: continue
        def rank(entity):
            keys=[k for k in table if k[1]==qv and (entity is None or k[0]==entity)]
            if not keys: keys=[k for k in table if k[0]==entity] if entity else []
            vals=[]
            for k in keys: vals+=table[k]
            c=Counter(vals)
            return [v for v,_ in c.most_common()]
        ranked=rank(qe)
        subs=sorted({k[0] for k in table})
        ent_ctrl=random.Random(r['index']).choice(subs) if subs else None
        ranked_c=rank(ent_ctrl)
        n+=1
        for k in (1,5,10): hits[k]+=any(match(r['gold'],v) for v in ranked[:k])
        for k in (1,5,10): ctrl[k]+=any(match(r['gold'],v) for v in ranked_c[:k])
    r10=round(hits[10]/n,4); c10=round(ctrl[10]/n,4)
    res={'n':n,'r1':round(hits[1]/n,4),'r5':round(hits[5]/n,4),'r10':r10,
         'control_r10':c10,'margin':round(r10-c10,4),'baseline_fused_pool':.178,
         'survive':(r10>=.20 and r10-c10>=.10),'kill':(r10-c10)<.05}
    OUT.write_text(json.dumps({'summary':res},indent=1)); print(json.dumps(res,indent=1))
if __name__=='__main__': main()
