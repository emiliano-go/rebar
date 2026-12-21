#!/usr/bin/env python3
"""Targeted fresh arXiv ingestion for cycle 9 (binding, associative memory, reranking)."""
import json, re, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
API="https://export.arxiv.org/api/query"; NS={"a":"http://www.w3.org/2005/Atom"}
DATE="submittedDate:[202512010000 TO 202612210000]"
QUERIES=[
 ("binding", f'(cat:cs.CL OR cat:cs.AI) AND (abs:"semantic binding" OR abs:"entity binding" OR abs:"operand binding") AND {DATE}'),
 ("assoc-memory", f'(cat:cs.CL OR cat:cs.AI) AND abs:"associative memory" AND {DATE}'),
 ("rerank", f'(cat:cs.CL OR cat:cs.IR) AND abs:reranking AND (abs:memory OR abs:retrieval) AND {DATE}'),
 ("copy-pointer", f'(cat:cs.CL) AND (abs:"copy mechanism" OR abs:"pointer network") AND abs:memory AND {DATE}'),
]
old=set()
try:
    d=json.loads(Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/scan.json").read_text())
    old={p["id"].split("v")[0] for p in d["papers"]}
except Exception: pass
out=[]
for name,q in QUERIES:
    params={"search_query":q,"start":0,"max_results":15,"sortBy":"relevance"}
    url=API+"?"+urllib.parse.urlencode(params)
    for attempt in range(3):
        try:
            xml=urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"rebar-research/1.0"}),timeout=60).read()
            break
        except Exception as e:
            print(name,"retry",attempt,e,flush=True); time.sleep(15)
    else:
        print(name,"FAILED",flush=True); continue
    root=ET.fromstring(xml); n=0
    for e in root.findall("a:entry",NS):
        def tx(t):
            x=e.find("a:"+t,NS); return re.sub(r"\s+"," ",x.text or "").strip() if x is not None else ""
        aid=tx("id").rsplit("/",1)[-1].split("v")[0]
        if aid in old: continue
        out.append({"query":name,"id":aid,"title":tx("title"),"published":tx("published")[:10],
                    "summary":tx("summary"),"url":f"https://arxiv.org/abs/{aid}"})
        n+=1
    print(name,n,flush=True); time.sleep(10)
Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/fresh-ingest.json").write_text(json.dumps(out,indent=1))
print("total",len(out))
