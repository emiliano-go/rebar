#!/usr/bin/env python3
"""Cycle-10 recent-only arXiv ingestion (<= 6 months) for memory revision/views/provenance."""
import json, re, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
API="https://export.arxiv.org/api/query"; NS={"a":"http://www.w3.org/2005/Atom"}
DATE="submittedDate:[202606210000 TO 202612210000]"
QUERIES=[
 ("ivm", f'(cat:cs.DB OR cat:cs.AI OR cat:cs.CL) AND (abs:"incremental view maintenance" OR abs:"materialized view") AND {DATE}'),
 ("memory-revision", f'(cat:cs.CL OR cat:cs.AI) AND (abs:"memory revision" OR abs:"state revision" OR abs:"dependency-aware") AND {DATE}'),
 ("derivation-cert", f'(cat:cs.AI OR cat:cs.CL) AND (abs:"derivation certificate" OR abs:"provenance" AND abs:invalidation) AND {DATE}'),
 ("aggregate-memory", f'(cat:cs.CL OR cat:cs.AI) AND (abs:aggregate OR abs:aggregation) AND abs:memory AND {DATE}'),
]
out=[]
for name,q in QUERIES:
    params={"search_query":q,"start":0,"max_results":12,"sortBy":"relevance"}
    url=API+"?"+urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            xml=urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"rebar-research/1.0"}),timeout=60).read(); break
        except Exception as e:
            print(name,"retry",attempt,e,flush=True); time.sleep(15)
    else:
        print(name,"FAILED",flush=True); continue
    root=ET.fromstring(xml); n=0
    for e in root.findall("a:entry",NS):
        def tx(t):
            x=e.find("a:"+t,NS); return re.sub(r"\s+"," ",x.text or "").strip() if x is not None else ""
        aid=tx("id").rsplit("/",1)[-1].split("v")[0]
        out.append({"query":name,"id":aid,"title":tx("title"),"published":tx("published")[:10],
                    "summary":tx("summary"),"url":f"https://arxiv.org/abs/{aid}"})
        n+=1
    print(name,n,flush=True); time.sleep(10)
# dedupe
seen={}
for x in out: seen.setdefault(x["id"],x)
res=sorted(seen.values(),key=lambda x:x["published"],reverse=True)
Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/fresh-ingest2.json").write_text(json.dumps(res,indent=1))
print("total",len(res))
