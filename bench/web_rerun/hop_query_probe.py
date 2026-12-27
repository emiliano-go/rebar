#!/usr/bin/env python3
"""Oracle HopSpec query probe: do annotated correct hop queries retrieve their
annotated intermediate answers in top-4 fetched pages?  Engine-agnostic:
injected search/fetch only; base gate cache read-only; new observations in
bench/web_cache_hop_probe.  This measures the ceiling for deterministic
HopSpec query formulation, not a learned planner."""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(ROOT / "bench")]
import bfcl_v4_official as V4
from organ import web_ircot, web_reasoning, web_research
from organ.web_cache import WebCache, _key

class LayeredCache:
    def __init__(self, base, extra): self.base=base; self.extra=extra
    def search(self, q, snippets, t, fn):
        k=_key("search",q,bool(snippets),round(float(t),3))
        for c in (self.base,self.extra):
            v=c._read("search",k)
            if v is not None: return v
        v=list(fn() or []); self.extra._write("search",k,v); return v
    def fetch(self,u,t,fn):
        k=_key("fetch",u,round(float(t),3))
        for c in (self.base,self.extra):
            v=c._read("fetch",k)
            if v is not None: return str(v)
        v=fn(); self.extra._write("fetch",k,v); return v

def main():
    V4.V3._prepare_bfcl(); V4.install_v4_checker_shims(); V4.V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults; snapshot_mock_defaults()
    checker=V4._official_agentic_checker()
    ann=json.load(open(ROOT/"bench"/"web_rerun"/"hop_annotations.json"))
    timeout=8.0; max_pages=4
    cache=LayeredCache(WebCache(ROOT/"bench"/"web_cache_norm_full"),
                       WebCache(ROOT/"bench"/"web_cache_hop_probe"))
    def search(q): return list(cache.search(q,False,timeout,
        lambda: V4.local_web_search(q,timeout_s=timeout,snippets=False)) or [])
    def fetch(u,t=None):
        tt=timeout if t is None else float(t)
        return cache.fetch(u,tt,lambda: web_research._fetch_page_html(u,tt)) or ""
    def page_text(hit):
        u=str(hit.get("url") or "").strip(); body=""
        if u:
            try: body=fetch(u,timeout)
            except Exception: body=""
        if not body: return "", ""
        try: ps=web_ircot._collect_ircot([hit],1,1,lambda uu,tt: body,timeout)
        except Exception: ps=[]
        pt="\n".join(str(getattr(p,"text","") or "") for p in ps)
        try: clean=web_reasoning._clean_html(body) if "<" in body else body
        except Exception: clean=body
        return pt, clean
    out=[]
    total_hops=0; found_hops=0; all_rows=[]; final_rows=[]
    for rid, rec in ann.items():
        hop_logs=[]; row_all=True
        for hi,hop in enumerate(rec["chain"]):
            ans=str(hop.get("answer") or ""); q=str(hop.get("query") or "")
            if ans.startswith("UNKNOWN") or not q:
                hop_logs.append({"index":hi,"query":q,"target":ans,"skipped":True})
                row_all=False; continue
            hits=search(q)[:max_pages]
            found_rank=None; found_url=None; ctx=""; fetched=0
            pats=[ans] if hi < len(rec["chain"])-1 else list(rec.get("gold") or [ans])
            for rank,h in enumerate(hits,1):
                pt,clean=page_text(h)
                if not pt and not clean: continue
                fetched+=1
                text=pt+"\n"+clean
                hit=False
                for pat in pats:
                    if not pat: continue
                    if re.fullmatch(r"\d+", str(pat)):
                        m=re.search(r"(?<!\d)"+re.escape(str(pat))+r"(?!\d)",text)
                    else:
                        m=re.search(re.escape(str(pat)),text,re.I)
                    if m:
                        hit=True; ctx=" ".join(text[max(0,m.start()-80):m.start()+len(str(pat))+100].split())[:280]; break
                if hit:
                    found_rank=rank; found_url=str(h.get("url") or ""); break
            hit_ok=found_rank is not None and found_rank<=4
            if hit_ok: found_hops+=1
            else: row_all=False
            if hi==len(rec["chain"])-1: final_hit=hit_ok
            total_hops+=1
            hop_logs.append({"index":hi,"query":q,"target":ans,"found_rank":found_rank,
                             "found_url":found_url,"fetched":fetched,"hit_top4":hit_ok,"context":ctx,
                             "top_titles":[str(x.get("title") or "") for x in hits[:4]]})
            print(f"{rid} hop{hi} {'HIT' if hit_ok else 'MISS'} rank={found_rank} tgt={ans[:35]!r} q={q[:60]!r}",flush=True)
        final_rows.append({"id":rid,"final_hit":hop_logs[-1].get("hit_top4",False) if hop_logs else False})
        all_rows.append({"id":rid,"all_hops_hit":row_all,"hops":hop_logs})
        out.append({"id":rid,"gold":rec.get("gold"),"all_hops_hit":row_all,"hops":hop_logs})
    inter_total=sum(1 for r in out for h in r["hops"] if not h.get("skipped") and h["index"]<len(r["hops"])-1)
    inter_found=sum(1 for r in out for h in r["hops"] if not h.get("skipped") and h["index"]<len(r["hops"])-1 and h.get("hit_top4"))
    summary={"n_rows":len(out),"hops_total":total_hops,"hops_found_top4":found_hops,
             "intermediate_hops_total":inter_total,"intermediate_hops_found_top4":inter_found,
             "rows_all_hops_hit":sum(1 for r in out if r["all_hops_hit"]),
             "rows_final_hit":sum(1 for x in final_rows if x["final_hit"]),
             "ids_all_hops_hit":[r["id"] for r in out if r["all_hops_hit"]],
             "ids_final_hit":[x["id"] for x in final_rows if x["final_hit"]]}
    Path(ROOT/"bench"/"web_rerun"/"hop_query_probe.json").write_text(json.dumps({"summary":summary,"rows":out},indent=2))
    print("SUMMARY",json.dumps(summary,indent=2))
if __name__=="__main__": main()
