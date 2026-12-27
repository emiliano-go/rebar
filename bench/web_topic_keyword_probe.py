#!/usr/bin/env python3
"""Probe: topic -> search -> first page -> SEO/title keywords -> search again.

Measures structural availability and retrieval behavior on NEW topics (not
BFCL).  Live search/fetch; results are diagnostic, not a gate.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tool_system")]

import bfcl_v4_official as V4  # noqa: E402
from organ import web_research  # noqa: E402

STOP = frozenset("""
a an the of in on at to for from with by and or that this these those it its
their his her as is are was were be been being do does did what which who whom
whose where when why how many much more most other others your you our we they
can could should would may might will just also than then into about over under
best top guide tips ways way how-to page blog post article site website 2024
2025 2026 2023 2022
""".split())
TOKEN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")
DOMAIN_RE = re.compile(r"^[a-z0-9.-]+$")


class PageMeta(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = ""
        self._in_title = False
        self.meta = {}
        self.headings = []
        self._heading = None
        self._buf = []

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            d = {k.lower(): (v or "") for k, v in attrs}
            key = (d.get("name") or d.get("property") or "").lower()
            if key and key not in self.meta:
                self.meta[key] = d.get("content", "")
        elif tag in ("h1", "h2"):
            self._heading = tag
            self._buf = []

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag in ("h1", "h2") and self._heading == tag:
            txt = " ".join("".join(self._buf).split())
            if txt:
                self.headings.append((tag, txt))
            self._heading = None
            self._buf = []

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        if self._heading:
            self._buf.append(data)


def norm(s: str) -> str:
    return " ".join((s or "").split())


def terms(text: str, limit: int = 0):
    out = []
    for tok in TOKEN.findall((text or "").lower()):
        if tok in STOP or tok.isdigit() or len(tok) < 2:
            continue
        if tok not in out:
            out.append(tok)
    return out[:limit] if limit else out


def domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def parse_page(html: str) -> PageMeta:
    p = PageMeta()
    try:
        p.feed(html or "")
    except Exception:
        pass
    p.title = norm(p.title)
    return p


def extract_page_keywords(page: PageMeta):
    raw_title = page.title
    # Headline = title before a site/separator suffix.
    headline = re.split(r"\s+[|\-–—:]\s+", raw_title)[0] if raw_title else ""
    if not headline and page.headings:
        headline = next((t for tag, t in page.headings if tag == "h1"), "")
    title_terms = terms(headline, 6) or terms(raw_title, 6)
    meta_kw_raw = norm(page.meta.get("keywords", ""))
    meta_phrases = [norm(x) for x in re.split(r"[,;]", meta_kw_raw) if norm(x)]
    desc = norm(page.meta.get("description") or
                page.meta.get("og:description") or "")
    heading_text = " ".join(t for _, t in page.headings[:6])
    if meta_phrases:
        seo_source = "meta_keywords"
        seo_terms = []
        for phrase in meta_phrases:
            for w in terms(phrase):
                if w not in seo_terms:
                    seo_terms.append(w)
            if len(seo_terms) >= 6:
                break
    elif desc:
        seo_source = "meta_description"
        seo_terms = terms(desc, 6)
    elif heading_text:
        seo_source = "headings"
        seo_terms = terms(heading_text, 6)
    else:
        seo_source = "none"
        seo_terms = []
    combined = []
    for w in title_terms[:3] + seo_terms[:3]:
        if w not in combined:
            combined.append(w)
    return {
        "raw_title": raw_title,
        "headline": headline,
        "title_terms": title_terms,
        "meta_keywords_raw": meta_kw_raw,
        "meta_keywords_count": len(meta_phrases),
        "meta_description": desc,
        "seo_source": seo_source,
        "seo_terms": seo_terms,
        "combined_terms": combined,
        "h1": next((t for tag, t in page.headings if tag == "h1"), ""),
        "h2": [t for tag, t in page.headings if tag == "h2"][:5],
    }


def topic_overlap(topic: str, hits, k: int = 5) -> float:
    tt = set(terms(topic))
    if not tt or not hits:
        return 0.0
    vals = []
    for h in hits[:k]:
        ht = set(terms(str(h.get("title") or "") + " " +
                       str(h.get("snippet") or "")))
        vals.append(len(tt & ht) / max(1, len(tt)))
    return sum(vals) / len(vals)


def search(q: str, timeout: float):
    try:
        return list(V4.local_web_search(q, timeout_s=timeout, snippets=True) or [])
    except Exception:
        return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=8.0)
    ap.add_argument("--out", default="")
    ap.add_argument("--topics", default="")
    args = ap.parse_args()
    topics = [t.strip() for t in args.topics.split("|") if t.strip()] or [
        "remote work best practices",
        "lithium iron phosphate battery recycling",
        "urban heat island mitigation",
        "sourdough starter hydration",
        "Mediterranean diet evidence",
        "Rust ownership and borrowing",
        "sleep hygiene recommendations",
        "direct air carbon capture",
        "Roman concrete durability",
        "small team software engineering",
        "how to start a bicycle repair shop",
        "best smart home hubs 2026",
    ]

    rows = []
    agg = Counter()
    for topic in topics:
        t0 = time.time()
        initial = search(topic, args.timeout)
        topic_terms = set(terms(topic))
        agg["topics"] += 1
        if not initial:
            agg["initial_search_empty"] += 1
            rows.append({"topic": topic, "error": "initial search empty"})
            print("EMPTY", topic, flush=True)
            continue
        anchor = initial[0]
        anchor_url = str(anchor.get("url") or "")
        anchor_dom = domain(anchor_url)
        html = ""
        try:
            html = web_research._fetch_page_html(anchor_url, args.timeout) or ""
        except Exception as exc:
            html = ""
            fetch_err = "%s: %s" % (type(exc).__name__, exc)
        else:
            fetch_err = "" if html else "empty"
        page = parse_page(html) if html else PageMeta()
        kw = extract_page_keywords(page) if html else {}
        agg["fetch_ok"] += int(bool(html))
        if html:
            agg["title_present"] += int(bool(kw.get("raw_title")))
            agg["meta_keywords_present"] += int(bool(kw.get("meta_keywords_raw")))
            agg["meta_desc_present"] += int(bool(kw.get("meta_description")))
            agg["h1_present"] += int(bool(kw.get("h1")))
            agg["seo_source_" + (kw.get("seo_source") or "none")] += 1
        variants = {}
        if kw:
            variants = {
                "title": " ".join(kw["title_terms"]),
                "seo": " ".join(kw["seo_terms"]),
                "combined": " ".join(kw["combined_terms"]),
            }
        initial_urls = {str(h.get("url") or "") for h in initial}
        initial_doms = {domain(str(h.get("url") or "")) for h in initial}
        variant_rows = {}
        for name, q in variants.items():
            if not q:
                variant_rows[name] = {"query": "", "skipped": True}
                continue
            hits = search(q, args.timeout)
            doms = [domain(str(h.get("url") or "")) for h in hits[:5]]
            top = hits[0] if hits else {}
            rec = {
                "query": q,
                "n": len(hits),
                "top_title": str(top.get("title") or ""),
                "top_url": str(top.get("url") or ""),
                "top_domain": domain(str(top.get("url") or "")),
                "same_domain_as_anchor": bool(doms and doms[0] == anchor_dom),
                "anchor_in_top5": anchor_dom in doms,
                "new_urls_top5": len({str(h.get("url") or "")
                                      for h in hits[:5]} - initial_urls),
                "distinct_domains_top5": len({d for d in doms if d}),
                "topic_overlap_top5": round(topic_overlap(topic, hits), 3),
                "top_matches_initial_top": bool(
                    hits and initial and str(top.get("url") or "") ==
                    str(initial[0].get("url") or "")),
                "query_includes_domain_token": (
                    anchor_dom.split(".")[0] in (q or "").split()),
                "titles_top3": [str(h.get("title") or "")[:100]
                                for h in hits[:3]],
            }
            variant_rows[name] = rec
            agg["followup_empty"] += int(not hits)
            agg["followup_" + name + "_same_domain_top1"] += int(
                rec["same_domain_as_anchor"])
            agg["followup_" + name + "_anchor_in_top5"] += int(
                rec["anchor_in_top5"])
            agg["followup_" + name + "_domain_token"] += int(
                rec["query_includes_domain_token"])
            agg["followup_" + name + "_new_urls"] += rec["new_urls_top5"]
            agg["overlap_title_sum"] += rec["topic_overlap_top5"]
            agg["followup_" + name + "_ok"] += 1
        row = {
            "topic": topic,
            "anchor_url": anchor_url,
            "anchor_title": str(anchor.get("title") or ""),
            "anchor_snippet": str(anchor.get("snippet") or ""),
            "anchor_backend": str(anchor.get("backend") or ""),
            "fetch_ok": bool(html),
            "fetch_error": fetch_err if not html else "",
            "page": kw,
            "initial_n": len(initial),
            "initial_domains": sorted(initial_doms),
            "initial_topic_overlap_top5": round(topic_overlap(topic, initial), 3),
            "initial_top_titles": [str(h.get("title") or "")[:100]
                                   for h in initial[:3]],
            "variants": variant_rows,
            "elapsed_s": round(time.time() - t0, 2),
        }
        rows.append(row)
        print("TOPIC", topic, "fetch", bool(html), "meta_kw", bool(kw.get("meta_keywords_raw")),
              "src", kw.get("seo_source"), "title_terms", kw.get("title_terms"),
              "seo_terms", kw.get("seo_terms"), flush=True)
        for name, rec in variant_rows.items():
            if rec.get("skipped"):
                print("  ", name, "SKIP", flush=True)
                continue
            print("  %-8s q=%r n=%d top=%r same_dom=%s anchor5=%s new=%d overlap=%s"
                  % (name, rec["query"], rec["n"], rec["top_title"][:70],
                     rec["same_domain_as_anchor"], rec["anchor_in_top5"],
                     rec["new_urls_top5"], rec["topic_overlap_top5"]),
                  flush=True)
    total = max(1, agg["topics"])
    fetches = max(1, agg["fetch_ok"])
    summary = {
        "topics": agg["topics"],
        "initial_search_empty": agg["initial_search_empty"],
        "fetch_ok_rate": round(agg["fetch_ok"] / total, 3),
        "title_present_rate_given_fetch": round(agg["title_present"] / fetches, 3),
        "meta_keywords_present_rate": round(agg["meta_keywords_present"] / fetches, 3),
        "meta_desc_present_rate": round(agg["meta_desc_present"] / fetches, 3),
        "h1_present_rate": round(agg["h1_present"] / fetches, 3),
        "seo_sources": {k[len("seo_source_"):]: agg[k]
                        for k in agg if k.startswith("seo_source_")},
        "followup_empty_total": agg["followup_empty"],
    }
    for name in ("title", "seo", "combined"):
        n = max(1, agg["followup_" + name + "_ok"])
        summary["followup_" + name] = {
            "n": agg["followup_" + name + "_ok"],
            "same_domain_top1_rate": round(
                agg["followup_" + name + "_same_domain_top1"] / n, 3),
            "anchor_in_top5_rate": round(
                agg["followup_" + name + "_anchor_in_top5"] / n, 3),
            "query_domain_token_rate": round(
                agg["followup_" + name + "_domain_token"] / n, 3),
            "avg_new_urls_top5": round(
                agg["followup_" + name + "_new_urls"] / n, 2),
        }
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))
    out = {"summary": summary, "rows": rows,
           "elapsed_total_s": round(time.time(), 2)}
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
