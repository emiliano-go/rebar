#!/usr/bin/env python3
"""Build production chooser features for a SQuAD v2 evaluation slice."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from organ.grounded import choose, engine
from organ.grounded.quote import spans
SRC=Path('/data/agent-work/grounded_training/squad_v2_eval_rows.jsonl')
OUT=Path('/data/agent-work/grounded_training/squad_v2_eval_features.jsonl')
rows=[json.loads(l) for l in SRC.read_text().splitlines() if l.strip()]
reader,ranker,verifier=engine._models()
with OUT.open('w') as fh:
 for idx,row in enumerate(rows):
  q=row['question']; ctx=row['context']; docs=[ctx]; pool=spans(docs)
  if not pool: continue
  sents=[docs[s.src][s.start:s.start+s.length] for s in pool]
  feats=choose.features(q,docs,pool,reader,ranker,verifier)
  golds=[str(g).lower() for g in row.get('gold') or []]
  labels=[int(any(g in s.lower() for g in golds)) if golds else 0 for s in sents]
  for s,f,y in zip(sents,feats,labels):
   fh.write(json.dumps({'row_id':row['row_id'],'split':'squad_eval','domain':row['domain'],'source':row['source'],
                        'question':q,'sentence':s,'features':f,'label':y,'gold':golds,
                        'row_kind':row['kind']})+'\n')
  if idx%20==0: print('processed',idx,'/',len(rows),flush=True)
print('wrote',OUT,flush=True)
