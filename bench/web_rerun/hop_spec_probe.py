#!/usr/bin/env python3
"""Evaluate deterministic HopSpec query generation with oracle anchors.

The parser receives only the question.  To isolate query formulation (from
reader extraction errors), anchors are oracle-filled from the annotation chain;
comparison uses annotated targets.  Injected search/fetch only; top-4 fetch.
"""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(ROOT / "bench")]
import bfcl_v4_official as V4
from organ import web_ircot, web_reasoning, web_research
from organ.web_cache import WebCache, _key
from organ.web_hop_spec import parse_hop_specs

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
    ann=json.load(open(ROOT/"bench"/"web_rerun"/"hop_annotations.json"))
    entries={e["id"]:e for e in V4.load_instances(V4.dataset_path("web_search_no_snippet",V4.data_dir()))}
    timeout=8.0; max_pages=4
    cache=LayeredCache(WebCache(ROOT/"bench"/"web_cache_norm_full"),
                       WebCache(ROOT/"bench"/"web_cache_hop_spec"))
    def search(q): return list(cache.search(q,False,timeout,
        lambda: V4.local_web_search(q,timeout_s=timeout,snippets=False)) or [])
    def fetch(u,t=None):
        tt=timeout if t is None else float(t)
        return cache.fetch(u,tt,lambda: web_research._fetch_page_html(u,tt)) or ""
    def get_text(hit):
        u=str(hit.get("url") or "").strip(); body=""
        if u:
            try: body=fetch(u,timeout)
            except Exception: body=""
        if not body: return "",""
        try: ps=web_ircot._collect_ircot([hit],1,1,lambda uu,tt: body,timeout)
        except Exception: ps=[]
        pt="\n".join(str(getattr(p,"text","") or "") for p in ps)
        try: clean=web_reasoning._clean_html(body) if "<" in body else body
        except Exception: clean=body
        return pt,clean
    out=[]; hops_total=0; hops_found=0; intermediate_total=0; intermediate_found=0
    for rid,rec in ann.items():
        q=V4.V3.user_text(entries[rid]); specs=parse_hop_specs(q); chain=rec["chain"]
        count_ok=(len(specs)==len(chain) and len(specs)>0)
        row_logs=[]; row_all=count_ok; prev=""
        for i,hop in enumerate(chain):
            ans=str(hop.get("answer") or ""); annq=hop.get("query")
            if i>=len(specs):
                row_logs.append({"index":i,"target":ans,"error":"missing spec","hit_top4":False}); continue
            spec=specs[i]
            own_answers=[str(x.get("answer") or "") for x in chain[:i]]
            query=spec.query.replace("{anchor}",prev)
            for ai,aval in enumerate(own_answers):
                query=query.replace("{a%d}"%ai, aval)
            query=query.strip()
            target=ans
            pats=[target] if i<len(chain)-1 else list(rec.get("gold") or [target])
            if target.startswith("UNKNOWN"):
                row_logs.append({"index":i,"query":query,"target":target,"hit_top4":False,"skipped":True}); row_all=False
                prev=target; continue
            hits=search(query)[:max_pages] if query else []
            found_rank=None; found_url=None; context=""
            for rank,h in enumerate(hits,1):
                pt,clean=get_text(h); text=pt+"\n"+clean
                if not text: continue
                hit=False
                for pat in pats:
                    if not pat: continue
                    if re.fullmatch(r"\d+",str(pat)):
                        m=re.search(r"(?<!\d)"+re.escape(str(pat))+r"(?!\d)",text)
                    else:
                        m=re.search(re.escape(str(pat)),text,re.I)
                    if m:
                        hit=True; context=" ".join(text[max(0,m.start()-80):m.start()+len(str(pat))+100].split())[:280]; break
                if hit:
                    found_rank=rank; found_url=str(h.get("url") or ""); break
            ok=found_rank is not None
            hops_total+=1; hops_found+=int(ok)
            if i<len(chain)-1:
                intermediate_total+=1; intermediate_found+=int(ok)
            if not ok: row_all=False
            row_logs.append({"index":i,"query":query,"target":target,"auto_query":annq,
                             "found_rank":found_rank,"found_url":found_url,"hit_top4":ok,
                             "context":context,"spec":spec.to_dict()})
            print(f"{rid} hop{i} {'HIT' if ok else 'MISS'} rank={found_rank} tgt={target[:32]!r} q={query[:75]!r}",flush=True)
            prev=ans
        out.append({"id":rid,"count_ok":count_ok,"parsed":len(specs),"annotated":len(chain),
                    "all_hops_hit":row_all,"hops":row_logs})
    s={"n":len(out),"count_mismatch":[r["id"] for r in out if not r["count_ok"]],
       "hops_total":hops_total,"hops_found_top4":hops_found,
       "intermediate_total":intermediate_total,"intermediate_found_top4":intermediate_found,
       "rows_all_hops_hit":sum(1 for r in out if r["all_hops_hit"]),
       "ids_all_hops_hit":[r["id"] for r in out if r["all_hops_hit"]]}
    Path(ROOT/"bench"/"web_rerun"/"hop_spec_probe.json").write_text(json.dumps({"summary":s,"rows":out},indent=2))
    print("SUMMARY",json.dumps(s,indent=2))
if __name__=="__main__": main()
