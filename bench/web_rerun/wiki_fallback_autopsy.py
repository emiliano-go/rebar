#!/usr/bin/env python3
"""Wikipedia title/extract fallback autopsy on the 18 acquisition-failure rows.

At each resolved hop, keep top-3 reader spans (plus the original hop answer) and
issue the downstream hop/final query per candidate, using the original trace's
subquestion templates with the resolved entity substituted.  Counts rows whose
final fetched passage pool now contains the BFCL gold (strict checker; loose
date/demonym diagnostics separately)."""
from __future__ import annotations

import argparse, json, os, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(ROOT / "bench")]

import bfcl_v4_official as V4
from organ import web_ircot, web_research, web_reasoning
from organ.web_cache import WebCache
from organ.web_reasoning import Passage

IDS = [
 "web_search_11","web_search_12","web_search_15","web_search_17","web_search_18",
 "web_search_21","web_search_22","web_search_25","web_search_27","web_search_28",
 "web_search_29","web_search_30","web_search_31","web_search_32","web_search_33",
 "web_search_34","web_search_37","web_search_39",
]
MONTHS = ("January","February","March","April","May","June","July","August",
          "September","October","November","December")


def loose_forms(gold):
    forms=[str(g) for g in gold or []]
    for g in gold or []:
        g=str(g)
        m=re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})",g)
        if m and 1<=int(m.group(1))<=12:
            forms += ["%s %d, %s"%(MONTHS[int(m.group(1))-1],int(m.group(2)),m.group(3)),
                      "%d %s %s"%(int(m.group(2)),MONTHS[int(m.group(1))-1],m.group(3))]
        m=re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})",g)
        if m and 1<=int(m.group(2))<=12:
            forms += ["%s %d, %s"%(MONTHS[int(m.group(2))-1],int(m.group(3)),m.group(1)),
                      "%d %s %s"%(int(m.group(3)),MONTHS[int(m.group(2))-1],m.group(1))]
    return forms


def clean_ans(a):
    a = " ".join(str(a or "").split()).strip(" \t\n.;:,")
    if not a or len(a) > 64 or len(a.split()) > 12:
        return ""
    if "?" in a or a.lower().startswith(("which ","who ","what ","where ","how ","when ","is ","are ")):
        return ""
    if "[unk]" in a.lower() or "wikipedia" in a.lower():
        return ""
    return a


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",default=str(ROOT/"bench"/"web_rerun"/"wiki_fallback_autopsy.json"))
    ap.add_argument("--max-branches",type=int,default=15)
    ap.add_argument("--max-cands",type=int,default=5)
    args=ap.parse_args()

    V4.V3._prepare_bfcl(); V4.install_v4_checker_shims(); V4.V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults
    snapshot_mock_defaults()
    checker=V4._official_agentic_checker()
    entries=V4.load_instances(V4.dataset_path("web_search_no_snippet",V4.data_dir()))
    poss=V4.load_possible_list("web_search_no_snippet",V4.data_dir())
    by={e["id"]:(e,poss[i]) for i,e in enumerate(entries)}
    rows_by={}
    for p in (ROOT/"bench"/"web_rerun"/"packets_devguard_0_40.jsonl",):
        for line in p.read_text().splitlines():
            r=json.loads(line); rows_by[r["id"]]=r
    cache=WebCache(os.environ.get("REBAR_WEB_CACHE_DIR",str(ROOT/"bench"/"web_cache_norm_full")))
    timeout=8.0; max_pages=4
    from organ.web_ircot import get_qa_reader, _reader_passages, rank_passages, _collect_ircot
    qa=get_qa_reader()

    def search(q):
        return list(cache.search(q,False,timeout,
            lambda: V4.local_web_search(q,timeout_s=timeout,snippets=False)) or [])
    def fetch(u, t=None):
        tt = timeout if t is None else float(t)
        return cache.fetch(u,tt,lambda: web_research._fetch_page_html(u,tt)) or ""
    def check(text,gold):
        if not text or not gold: return False
        try: return bool(checker(str(text),gold).get("valid"))
        except Exception: return False
    def loose(text,gold):
        low=(text or "").lower()
        return any(f.lower() in low for f in loose_forms(gold))
    def apply_repl(q, repls):
        for old,new in repls:
            if old and new and old.lower()!=new.lower():
                q=re.sub(re.escape(old),lambda m:new,q,flags=re.I)
        return q
    wiki_cache=WebCache(os.environ.get("REBAR_WEB_WIKI_CACHE",str(ROOT/"bench"/"web_cache_wiki")))
    _STOP=set("who what which where when why how is are was were did do does the a an of in on at to for from by with as that this these those about into over after before and or".split())

    def wiki_json(url):
        def _get():
            req=urllib.request.Request(url,headers={"User-Agent":"rebar-wiki-fallback/1.0 (research; open data)"})
            with urllib.request.urlopen(req,timeout=timeout) as resp:
                return resp.read().decode("utf-8","replace")
        try:
            raw=wiki_cache.fetch(url,timeout,_get)
            return json.loads(raw) if raw else {}
        except Exception:
            return {}

    def wiki_query(q):
        toks=re.findall(r"[A-Za-z0-9][A-Za-z0-9'’&._-]*",q)
        words=[w for w in toks if w.lower() not in _STOP]
        return " ".join(words)[:200] or q[:200]

    def wiki_search(q,limit=5):
        s=wiki_query(q)
        url=("https://en.wikipedia.org/w/api.php?action=query&list=search"
             "&format=json&utf8=1&srlimit=%d&srsearch=%s" %
             (limit,urllib.parse.quote(s)))
        data=wiki_json(url)
        out=[]
        for h in ((data.get("query") or {}).get("search") or []):
            t=" ".join(str(h.get("title") or "").split())
            if t: out.append(t)
        return out

    def clean_wiki_title(t):
        t=re.sub(r"\s*-\s*Wikipedia\s*$","",t,flags=re.I).strip()
        if not t or t.lower() in ("wikipedia","main page") or "(disambiguation)" in t.lower():
            return ""
        return t

    def wiki_extract(title):
        url=("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
             "&explaintext=1&redirects=1&format=json&utf8=1&titles=%s" %
             urllib.parse.quote(title))
        data=wiki_json(url)
        pages=(data.get("query") or {}).get("pages") or {}
        for pid,p in pages.items():
            if str(pid) in ("-1","0"): continue
            ex=p.get("extract")
            if ex:
                return " ".join(str(ex).split())
        return ""

    def extract_candidates(q,title,index):
        ex=wiki_extract(title)
        if not ex: return []
        # paragraph / sliding window passages for the MiniLM reader
        chunks=[]; cur=""
        for para in re.split(r"(?<=[.!?])\s+",ex):
            if len(cur)+len(para)>900 and cur:
                chunks.append(cur); cur=para
            else:
                cur=(cur+" "+para).strip()
            if len(chunks)>=4: break
        if cur and len(chunks)<4: chunks.append(cur)
        ps=[Passage(text=c,url="https://en.wikipedia.org/wiki/"+urllib.parse.quote(title.replace(" ","_")),
                    title=title,hop=1,rank=index+i,kind="prose") for i,c in enumerate(chunks)]
        if not ps: return []
        try:
            qa.answer(q,ps)
        except Exception:
            return []
        out=[]
        for c in (getattr(qa,"last_candidates",[]) or []):
            a=clean_ans(c.get("answer"))
            if a and a.lower() not in [x.lower() for x in out]: out.append(a)
            if len(out)>=3: break
        return out

    def response(path):
        with open(path) as f: return json.load(f)

    base={}
    for f in ("oracle_topic_direct_guard_0_20.json","oracle_topic_direct_dev_20_40.json"):
        d=response(ROOT/"bench"/"web_rerun"/f)
        for r in d["rows"]: base[r["id"]]=r
    out=[]; flipped=[]; loose_flipped=[]
    for rid in IDS:
        entry,gold=by[rid]; pack=rows_by[rid]
        events=[e for e in pack.get("events",[]) if e.get("role") in ("subject","hop","final_subject","final")]
        final_e=next((e for e in reversed(events) if e.get("role")=="final"),None)
        res_events=[e for e in events if e.get("role")!="final"]
        if final_e is None:
            print("NO FINAL",rid); continue
        qcache={}
        def hop_candidates(q,kind):
            if q in qcache: return qcache[q]
            try: hits=search(q)
            except Exception: hits=[]
            try: ps=web_ircot._collect_ircot(hits,1,max_pages,fetch,timeout)
            except Exception: ps=[]
            ranked=rank_passages(ps,q,kind or "plain")[:8] if ps else []
            got=qa.answer(q,_reader_passages(ranked,ps)) if ranked else None
            reader_c=[]
            for c in (getattr(qa,"last_candidates",[]) or []):
                a=clean_ans(c.get("answer"))
                if a and a.lower() not in [x.lower() for x in reader_c]:
                    reader_c.append(a)
                if len(reader_c)>=3: break
            # Wikipedia title fallback (top-3) + MiniLM reader over top-2 extracts
            wt=[]; meta={"wiki_query":wiki_query(q),"wiki_titles":[],"extract_spans":[]}
            try:
                for t in wiki_search(q,5):
                    ct=clean_wiki_title(t)
                    if ct and ct.lower() not in [x.lower() for x in wt]:
                        wt.append(ct)
                    if len(wt)>=3: break
            except Exception:
                wt=[]
            meta["wiki_titles"]=list(wt)
            ext_c=[]
            for i,t in enumerate(wt[:2]):
                try: ec=extract_candidates(q,t,i)
                except Exception: ec=[]
                meta["extract_spans"].extend(ec)
                for a in ec:
                    if a.lower() not in [x.lower() for x in ext_c]: ext_c.append(a)
            # union: original answer is added by caller; here prefer wiki titles,
            # then reader spans, then extract spans, cap max_cands.
            cands=[]
            for a in list(wt)+list(reader_c)+list(ext_c):
                if a and a.lower() not in [x.lower() for x in cands]:
                    cands.append(a)
                if len(cands)>=args.max_cands: break
            meta["reader_candidates"]=list(reader_c)
            qcache[q]=(cands,ps,got,meta)
            return qcache[q]
        # resolve events sequentially with branching
        branches=[([], [])]  # (replacements, trace)
        for e in res_events:
            orig=clean_ans(e.get("answer"))
            newb=[]
            for repls, tr in branches:
                q=apply_repl(str(e.get("subquestion") or e.get("query") or ""),repls).rstrip("?")[:240]
                cands,_,_,meta=hop_candidates(q,e.get("expected") or "plain")
                if orig and orig.lower() not in [c.lower() for c in cands]:
                    cands=[orig]+cands[:max(0,args.max_cands-1)]
                else:
                    cands=cands[:args.max_cands]
                if not orig:
                    # original subquestion did not contain an entity to substitute
                    newb.append((repls,tr+[(e.get("role"),q,"",[],meta)])); continue
                for c in cands:
                    if not c: continue
                    newb.append((repls+[(orig,c)],tr+[(e.get("role"),q,c,cands,meta)]))
            # dedupe branches by repl + q
            seen=set(); cap=[]
            for repls,tr in newb:
                key=tuple(repls)
                if key in seen: continue
                seen.add(key); cap.append((repls,tr))
            branches=cap[:args.max_branches]
        # final branch pool
        found_strict=False; found_loose=False; hit_branch=None
        for repls,tr in branches:
            fq=apply_repl(str(final_e.get("subquestion") or final_e.get("query") or ""),repls).rstrip("?")[:240]
            try: hits=search(fq)
            except Exception: hits=[]
            try: ps=web_ircot._collect_ircot(hits,1,max_pages,fetch,timeout)
            except Exception: ps=[]
            text="\n".join(str(getattr(p,"text","") or "") for p in ps)
            st=check(text,gold)
            lo=loose(text,gold)
            if st:
                found_strict=True
                hit_branch={"final_query":fq,"replacements":repls,"trace":tr,"n_passages":len(ps),
                            "gold_contexts":"; ".join(
                                " ".join(text[max(0,m.start()-80):m.start()+120].split())
                                for g in gold for m in [re.search(re.escape(str(g)),text,re.I)] if m)[:500]}
                break
            if lo and not found_loose:
                found_loose=True
                hit_branch={"final_query":fq,"replacements":repls,"trace":tr,"n_passages":len(ps),
                            "semantic":True,"gold_contexts":"; ".join(
                                " ".join(text[max(0,m.start()-80):m.start()+120].split())
                                for g in gold for m in [re.search(re.escape(str(g)),text,re.I)] if m)[:500]}
        base_strict=bool(base[rid].get("passage_any"))
        base_loose=base_strict
        if found_strict and not base_strict: flipped.append(rid)
        if found_loose and not base_loose and rid not in flipped: loose_flipped.append(rid)
        rec={"id":rid,"gold":gold,"baseline_passage_any":base_strict,
             "fanout_strict_hit":found_strict,"fanout_loose_hit":found_loose,
             "hit_branch":hit_branch,"n_branches":len(branches),
             "branches":[{"repl":r,"trace":t} for r,t in branches]}
        out.append(rec)
        print(rid,"base",base_strict,"strict",found_strict,"loose",found_loose,
              "branches",len(branches),"hit",(hit_branch or {}).get("final_query"),flush=True)
    summary={"n":len(out),"strict_flips":len(flipped),"strict_ids":flipped,
             "loose_flips":len(loose_flipped),"loose_ids":loose_flipped}
    Path(args.out).write_text(json.dumps({"summary":summary,"rows":out},indent=2))
    print("SUMMARY",json.dumps(summary,indent=2))

if __name__=="__main__":
    main()
