#!/usr/bin/env python3
"""Offline reader eval on the 18 annotated acquisition rows.

Uses oracle previous answers only to fill parser anchors; queries and natural
asks come from the deterministic HopSpec parser.  Replays cached search/fetch
top-4, reads with a chosen MiniLM reader, applies the deterministic type gate,
and reports per-hop/final extraction against annotated targets.  Eval only:
never trains, never reads holdout.
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system"), str(ROOT / "bench")]
os.environ.setdefault("REBAR_WEB_QA_RUNTIME", "torch")
import bfcl_v4_official as V4
from organ import web_ircot, web_reasoning, web_research
from organ.web_cache import WebCache, _key
from organ.web_hop_spec import parse_hop_specs, canonical_kind, validate_hop_answer
from organ.web_ircot import ExtractiveQAReader, collect_pages_reranked, rank_passages, _reader_passages, plan_question


class LayeredCache:
    def __init__(self, base, extra):
        self.base, self.extra = base, extra
    def search(self, q, snippets, t, fn):
        k = _key("search", q, bool(snippets), round(float(t), 3))
        for c in (self.base, self.extra):
            v = c._read("search", k)
            if v is not None:
                return v
        v = list(fn() or [])
        self.extra._write("search", k, v)
        return v
    def fetch(self, u, t, fn):
        k = _key("fetch", u, round(float(t), 3))
        for c in (self.base, self.extra):
            v = c._read("fetch", k)
            if v is not None:
                return str(v)
        v = fn()
        self.extra._write("fetch", k, v)
        return v


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9%]+", " ", str(s or "").lower()).split())


def match(ans, targets):
    a = norm(ans)
    if not a:
        return False, False
    strict = loose = False
    for t in targets:
        n = norm(t)
        if not n:
            continue
        if a == n:
            strict = True
        if a and n and (a in n or n in a) and min(len(a), len(n)) >= 3:
            loose = True
    return strict, loose


def fill(template, resolved):
    s = str(template or "")
    for i, val in enumerate(resolved):
        s = s.replace("{a%d}" % i, str(val))
    if resolved:
        s = s.replace("{anchor}", str(resolved[-1]))
    s = " ".join(s.split())
    if s and not s.endswith("?"):
        s += "?"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepset/minilm-uncased-squad2")
    ap.add_argument("--out", default="bench/web_rerun/hop_reader_eval.json")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=100)
    args = ap.parse_args()
    V4.V3._prepare_bfcl(); V4.install_v4_checker_shims(); V4.V3._setup_work()
    from bfcl_isolation import snapshot_mock_defaults; snapshot_mock_defaults()
    ann = json.load(open(ROOT / "bench/web_rerun/hop_annotations.json"))
    entries = {e["id"]: e for e in V4.load_instances(V4.dataset_path("web_search_no_snippet", V4.data_dir()))}
    timeout = 8.0; max_pages = 4; hop_passages = 8
    cache = LayeredCache(WebCache(ROOT / "bench/web_cache_norm_full"),
                         WebCache(ROOT / "bench/web_cache_hop_reader_eval"))
    def search(q): return list(cache.search(q, False, timeout,
        lambda: V4.local_web_search(q, timeout_s=timeout, snippets=False)) or [])
    def fetch(u, t=None):
        tt = timeout if t is None else float(t)
        return cache.fetch(u, tt, lambda: web_research._fetch_page_html(u, tt)) or ""
    reader = ExtractiveQAReader(model_name=args.model, local_files_only=True)
    out_rows = []
    n_hops = n_strict = n_loose = 0
    n_inter = n_inter_strict = n_inter_loose = 0
    n_rows = n_all_strict = n_all_loose = n_final_strict = n_final_loose = 0
    for rid, rec in ann.items():
        idx = int(rid.rsplit("_", 1)[1])
        if idx < args.start or idx >= args.end:
            continue
        qtext = V4.V3.user_text(entries[rid])
        plan = plan_question(qtext)
        specs = parse_hop_specs(qtext)
        chain = rec["chain"]
        if len(specs) != len(chain) or not specs:
            out_rows.append({"id": rid, "error": "parser-count", "parsed": len(specs), "annotated": len(chain)})
            n_rows += 1
            continue
        histories = [str(h.get("answer") or "") for h in chain]
        logs = []; row_strict = row_loose = True
        for i, (spec, hop) in enumerate(zip(specs, chain)):
            hist = histories[:i]
            query = str(spec.query or "")
            ask = fill(str(spec.ask or ""), hist)
            for ai, val in enumerate(hist):
                query = query.replace("{a%d}" % ai, val)
            if hist:
                query = query.replace("{anchor}", hist[-1])
            query = " ".join(query.split())
            if not ask or re.search(r"\{[^}]*\}", ask) or re.search(r"\{[^}]*\}", query):
                logs.append({"house": i, "error": "placeholder"}); row_strict = row_loose = False; continue
            kind = canonical_kind(spec.target_type, plan.final_kind if spec.final else "name")
            hits = search(query)[:10]
            passages = collect_pages_reranked(query, hits, i + 1, max_pages, fetch, timeout)
            ranked = rank_passages(passages, query, kind)[:hop_passages]
            got = reader.answer(ask, _reader_passages(ranked, passages))
            cands = []
            if got:
                cands.append(got)
            cands.extend(list(reader.last_candidates or []))
            best = None; best_score = -1e9
            for c in cands:
                if not isinstance(c, dict):
                    continue
                a = " ".join(str(c.get("answer") or "").split()).strip()
                if not a:
                    continue
                ok, _ = validate_hop_answer(a, spec, hist, plan.final_kind if spec.final else "name")
                if not ok:
                    continue
                sc = float(c.get("score") or 0)
                if sc > best_score:
                    best = {**c, "answer": a}; best_score = sc
            targets = [hop["answer"]] if i < len(chain) - 1 else list(rec.get("gold") or [hop["answer"]])
            raw = " ".join(str(got.get("answer") or "").split()) if got else ""
            chosen = best["answer"] if best else ""
            strict, loose = match(chosen, targets)
            raw_strict, raw_loose = match(raw, targets)
            if i < len(chain) - 1:
                n_inter += 1; n_inter_strict += int(strict); n_inter_loose += int(loose)
            else:
                n_final_strict += int(strict); n_final_loose += int(loose)
            n_hops += 1; n_strict += int(strict); n_loose += int(loose)
            if not strict:
                row_strict = False
            if not loose:
                row_loose = False
            logs.append({"hop": i, "kind": kind, "query": query, "ask": ask,
                         "targets": targets, "raw": raw, "raw_score": got.get("score") if got else None,
                         "chosen": chosen, "strict": strict, "loose": loose,
                         "raw_strict": raw_strict, "raw_loose": raw_loose,
                         "cands": [{"answer": str(c.get("answer") or "")[:80],
                                    "score": round(float(c.get("score") or 0), 3)}
                                   for c in sorted(cands, key=lambda x: float(x.get("score") or 0), reverse=True)[:5]]})
        out_rows.append({"id": rid, "chosen_all_strict": row_strict, "chosen_all_loose": row_loose, "hops": logs})
        n_rows += 1; n_all_strict += int(row_strict); n_all_loose += int(row_loose)
    s = {"model": args.model, "rows": n_rows,
         "hops_total": n_hops, "hop_strict": n_strict, "hop_loose": n_loose,
         "intermediate_total": n_inter, "intermediate_strict": n_inter_strict,
         "intermediate_loose": n_inter_loose,
         "final_strict": n_final_strict, "final_loose": n_final_loose,
         "rows_all_hops_strict": n_all_strict, "rows_all_hops_loose": n_all_loose,
         "ids_all_hops_strict": [r["id"] for r in out_rows if r.get("chosen_all_strict")],
         "ids_all_hops_loose": [r["id"] for r in out_rows if r.get("chosen_all_loose")]}
    Path(ROOT / args.out).write_text(json.dumps({"summary": s, "rows": out_rows}, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
