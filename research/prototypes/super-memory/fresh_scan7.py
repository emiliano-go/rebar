#!/usr/bin/env python3
import json, re, time, urllib.parse, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
API="https://export.arxiv.org/api/query"; NS={"a":"http://www.w3.org/2005/Atom"}
DATE="submittedDate:[202606210000 TO 202612210000]"
QS=[("moe-elide", f'(cat:cs.LG OR cat:cs.CL) AND (abs:"expert pruning" OR abs:"expert merging" OR abs:"MoE inference" OR abs:"expert offloading") AND {DATE}'),("weight-stream", f'(cat:cs.LG OR cat:cs.PF) AND (abs:"weight streaming" OR abs:"bandwidth-bound" OR abs:"row packing") AND {DATE}'),("exec-agg", f'(cat:cs.CL OR cat:cs.AI) AND (abs:"executable aggregation" OR abs:"answer program" OR abs:"event ledger") AND {DATE}'),
    ("view-cert", f'(cat:cs.DB OR cat:cs.AI) AND (abs:"certified" OR abs:"certificate") AND abs:"view" AND {DATE}')]
out=[]
for name,q in QS:
    url=API+"?"+urllib.parse.urlencode({"search_query":q,"start":0,"max_results":10,"sortBy":"relevance"})
    for a in range(3):
        try:
            xml=urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"rebar-research/1.0"}),timeout=60).read(); break
        except Exception as e:
            print(name,"retry",a,e,flush=True); time.sleep(15)
    else: continue
    root=ET.fromstring(xml); n=0
    for e in root.findall("a:entry",NS):
        def tx(t):
            x=e.find("a:"+t,NS); return re.sub(r"\s+"," ",x.text or "").strip() if x is not None else ""
        aid=tx("id").rsplit("/",1)[-1].split("v")[0]
        out.append({"query":name,"id":aid,"title":tx("title"),"published":tx("published")[:10],"summary":tx("summary"),"url":f"https://arxiv.org/abs/{aid}"}); n+=1
    print(name,n,flush=True); time.sleep(10)
seen={}
for x in out: seen.setdefault(x["id"],x)
res=sorted(seen.values(),key=lambda x:x["published"],reverse=True)
Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/fresh-ingest7.json").write_text(json.dumps(res,indent=1))
print("total",len(res))
