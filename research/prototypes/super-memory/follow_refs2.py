#!/usr/bin/env python3
import json, time, urllib.request
from pathlib import Path
SEEDS=["2612.03740","2609.29661"]
out=[]
for s in SEEDS:
    url=f"https://api.semanticscholar.org/graph/v1/paper/arXiv:{s}/references?fields=title,year,externalIds,publicationDate&limit=60"
    try:
        d=json.load(urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"rebar-research/1.0"}),timeout=60))
    except Exception as e:
        print(s,"ERR",e); continue
    for r in d.get("data",[]):
        c=r.get("citedPaper",{}); ax=(c.get("externalIds") or {}).get("ArXiv")
        if not ax: continue
        out.append({"seed":s,"id":ax,"title":c.get("title"),"date":c.get("publicationDate") or str(c.get("year"))})
    print(s,len(d.get("data",[]))); time.sleep(3)
seen={}
for x in out: seen.setdefault(x["id"],x)
res=sorted(seen.values(),key=lambda x:x["date"] or "",reverse=True)
Path("/data/agent-work/wt-super-memory/research/findings/2026-12/super-memory/citation-follow2.json").write_text(json.dumps(res,indent=1))
recent=[x for x in res if (x["date"] or "")>="2026-06-21"]
print("total",len(res),"recent",len(recent))
for x in recent[:15]: print(x["id"],x["date"],x["title"][:95])
