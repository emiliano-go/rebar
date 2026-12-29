#!/usr/bin/env python3
"""Counterfactual proof: new token-budget windows on the same v8 rows."""
import collections,json,sys
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from organ.grounded import choose, engine
from organ.grounded.quote import spans
ROWS=Path('/data/agent-work/bigloop-eval/bible/v8_run/stages.jsonl')
rows=[json.loads(l) for l in ROWS.read_text().splitlines() if l.strip()]
reader,ranker,_=engine._models()
raw=Tokenizer.from_file(str(ROOT/'models'/'rust'/'reader'/'tokenizer.json')); raw.no_truncation()
c=collections.Counter()
for r in rows:
 docs=[]
 for text in r.get('passages') or []:
  body=text.split('\n',1)[1] if text.startswith('###') and '\n' in text else text
  if body.strip(): docs.append(body)
 pool=spans(docs); sents=[docs[s.src][s.start:s.start+s.length] for s in pool]
 if not sents: continue
 ranked=dict(zip(range(len(sents)),(float(x) for x in ranker(r['q'],sents))))
 read=sorted(range(len(sents)),key=lambda i:-ranked[i])[:choose.READ]
 regions=choose._reader_regions(r['q'],docs,pool,read,reader)
 c['regions']+=len(regions)
 for a,b in regions:
  text=choose._text(r['q'],docs,pool,a,b)
  enc=raw.encode(r['q'],text); n=len(enc.ids)
  c['regions_over_budget']+=int(n>reader.max_length)
  last=min(reader.max_length,n)-1
  while last>=0 and enc.sequence_ids[last]!=1: last-=1
  cutoff=enc.offsets[last][1] if last>=0 else 0
  for i in read:
   if a<=i<=b:
    c['read_candidates']+=1
    if n>reader.max_length and pool[i].start-pool[a].start>=cutoff:
     c['read_candidates_after_cutoff']+=1
print(json.dumps(dict(c),indent=2))
