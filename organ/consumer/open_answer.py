"""Bounded gather -> read -> extract/compare -> verify -> concise answer.

Inputs are the already-gathered results from the full-model web reader and
grounded research organs.  This module deterministically extracts candidate
claims from those results, ranks them, checks agreement/conflict, and returns
a concise 1-3 sentence answer with citations.  It never generates new facts:
every answer sentence is a cleaned sentence from a cited source.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import open_qa as _oq
from . import answer_style as _style

_BOILER = re.compile(
    r"Bible Version ESV CSB KJV|How to get right with God|Home Content Index|"
    r"Outline of Bible-related topics|Bible portal|Retrieved from|"
    r"From Wikipedia, the free encyclopedia|Jump to|Skip to main content|"
    r"Topics Random Verse|Follow topic|Sign up to start|Start saving|"
    r"Bible > Top10|Lists ◄|The Good Book Blog|Share on|Click to share|"
    r"Main article:|See also|External links|References|Bibliography|"
    r"Further information|Wikimedia Commons|Wikiquote|Wikisource|"
    r"Follow author|Log In|Log in|Subscribe|Newsletter|"
    r"Follow this topic|Follow this author|Updated May|Published:|"
    r"Page (?:not found|last edited)|Creation date|Categories:|"
    r"Retrieved from \"https?://|"
    r"^\s*\[?\d+\]?\s*\[?[^\]]*\]?\s*$",
    re.I)
_BOILER_HOSTS = ("developer.mozilla.org", "stackoverflow.com", "mdn")

def _clean_claim(s: str) -> str:
    s = " ".join(str(s or "").split())
    s = s.replace("**", "").replace("__", "")
    s = re.sub(r"^\s*(?:[-*•]+|\d+[.)])\s*", "", s)
    s = re.sub(r"\[\s*\d+\s*\]", "", s)
    s = re.sub(r"\[\s*[a-z]+\s*\]", "", s, flags=re.I)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = re.sub(r"\s*\([^)]*$", "", s)
    s = s.strip(" \t\r\n-")
    return s

def _sentences(text: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", " ".join(str(text or "").split()))
    return [x.strip() for x in raw if x.strip()]

def _source_map(result: Dict[str, Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    srcs = result.get("sources")
    if isinstance(srcs, list):
        for s in srcs:
            if isinstance(s, dict):
                out.append({"url": str(s.get("url") or ""),
                            "title": str(s.get("title") or "")})
    if not out and result.get("source"):
        out.append({"url": str(result.get("source") or ""), "title": ""})
    if not out and isinstance(srcs, str):
        for m in re.finditer(r"\[([^\]]+)\]\((https?://[^)]+)\)", srcs):
            out.append({"url": m.group(2), "title": m.group(1)})
    return out

def _claims_from_result(question: str, result: Dict[str, Any]) -> List[Dict[str, Any]]:
    mode = str(result.get("query_mode") or result.get("tool") or "")
    query = str(result.get("query") or "")
    smap = _source_map(result)
    primary = smap[0]["url"] if smap else str(result.get("source") or "")
    value = str(result.get("value") or "")
    claims: List[Dict[str, Any]] = []
    # stop before the source-list block produced by the research organ
    body = re.split(r"\n\s*(?:\*\*)?Sources(?:\*\*)?\s*:?\s*\n", value, maxsplit=1,
                    flags=re.I)[0]
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("**") and "Sources" in line:
            break
        for sent in _sentences(line):
            text = _clean_claim(sent)
            if len(text) < 30 or len(text) > 420:
                continue
            low = text.lower()
            if text.endswith("?") or _BOILER.search(text):
                continue
            if re.search(r"\b(?:may refer to|can refer to|disambiguation)\b", low):
                continue
            # map citations if the sentence carries them, else primary source
            cites = []
            raw_cites = re.findall(r"\[(\d+)\]", sent)
            for c in raw_cites:
                idx = int(c) - 1
                if 0 <= idx < len(smap) and smap[idx]["url"]:
                    cites.append(smap[idx]["url"])
            if not cites:
                cites = [primary] if primary else []
            url = cites[0] if cites else ""
            title = ""
            for s in smap:
                if s["url"] == url:
                    title = s["title"]
                    break
            if any(h in url.lower() for h in _BOILER_HOSTS):
                continue
            # A search-result title followed immediately by the page's first
            # sentence is common; drop the duplicated title so the claim is
            # judged on its own sentence content.
            tbase = re.split(r"\s+[-|–—]\s+", title or "")[0].strip()
            if tbase and len(text) > len(tbase) + 15 and text.lower().startswith(tbase.lower()):
                rest = text[len(tbase):].lstrip(" :-–—|").strip()
                if len(rest) >= 30:
                    text = _clean_claim(rest)
            claims.append({"text": text, "url": url, "title": title,
                           "cites": cites, "mode": mode, "query": query})
    return claims

def _question_terms(q: str) -> List[str]:
    return _oq._terms(q)

def _proper_names(text: str) -> List[str]:
    try:
        names = _style._names(text, "", set(), set())
    except Exception:
        _fell_back()
        names = []
    # translation/version acronyms (NKJV, ESV, ...) are also concrete claims
    for m in re.finditer(r"\b[A-Z]{2,5}\b", str(text or "")):
        w = m.group(0)
        if w not in ("BIBLE", "LORD", "GOD") and w not in names:
            names.append(w)
    return names

def _has_answer_shape(q: str, text: str) -> bool:
    low = (q or "").lower()
    t = (text or "").lower()
    if re.search(r"\bhow many\b|\bhow long\b|\bhow old\b", low):
        return bool(re.search(r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|century|centuries)\b", t))
    if re.search(r"\bwhen\b|\bcanon", low):
        return bool(re.search(r"\b\d{2,4}\b|\b(?:bc|bce|ad|ce|century|centuries|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|twentieth|twenty-first)\b", t))
    if re.search(r"\bwho\b|\bperson\b|\bwrote\b|\bprophet\b", low):
        return bool(_proper_names(text))
    return True

def _term_hits(q: str, text: str) -> int:
    low = (text or "").lower()
    hits = 0
    for t in _question_terms(q):
        alts = _oq._TOPIC_ALIASES.get(t, [t])
        if any((len(a) >= 4 and (a in low or (len(a) >= 5 and a[:5] in low))) or
               (len(a) < 4 and a in low) for a in alts):
            hits += 1
    return hits

def _score_claim(q: str, claim: Dict[str, Any], subjective: bool) -> float:
    text = claim["text"]
    low = text.lower()
    hay = (text + " " + claim.get("title", "") + " " + claim.get("url", "")).lower()
    score = 0.0
    terms = _question_terms(q)
    for t in terms:
        alts = _oq._TOPIC_ALIASES.get(t, [t])
        for a in alts:
            if len(a) >= 4 and (a in hay or (len(a) >= 5 and a[:5] in hay)):
                score += 2.0
                break
            if len(a) < 4 and a in hay:
                score += 1.0
                break
    # declarative prose is worth more than a bare title/list row
    if re.search(r"\b(?:is|are|was|were|has|have|had|can|could|did|does|means|refers|wrote|written|attributes|defines|describes|became|established|contains|considered|according)\b", low):
        score += 1.5
    if 70 <= len(text) <= 240:
        score += 1.0
    elif len(text) < 45:
        score -= 1.0
    elif len(text) > 300:
        score -= 2.0
    if _has_answer_shape(q, text):
        score += 1.0
    else:
        score -= 0.5
    if subjective:
        score += 0.5
    if claim.get("url", "").lower().find("wikipedia.org") >= 0:
        score += 0.5
    # penalize title-like strings without a verb
    if not re.search(r"\b(?:is|are|was|were|has|have|had|did|does|can|means|refers|wrote|written|established|became|for|to|of)\b", low):
        score -= 1.0
    if subjective:
        ql = (q or "").lower()
        if re.search(r"\b(?:who|person|greatest|book|verse|translation)\b", ql):
            pn = _proper_names(text)
            if pn:
                score += min(2, len(pn)) * 0.4
    return score

def _dedupe(claims: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: List[set] = []
    for c in claims:
        toks = set(re.findall(r"[a-z0-9]+", c["text"].lower()))
        dup = False
        for s in seen:
            if not toks or not s:
                continue
            inter = len(toks & s)
            union = len(toks | s)
            if union and inter / union >= 0.72:
                dup = True
                break
        if not dup:
            seen.append(toks)
            out.append(c)
    return out

def _topic_pattern(q: str):
    low = (q or "").lower()
    if re.search(r"greatest (?:person|man|figure|character)", low) or re.search(r"who was the greatest", low):
        return re.compile(r"\bgreatest\b(?:\s+\w+){0,4}\s+(?:person|people|man|men|character|characters|figure|figures|leader|leaders|individual)", re.I)
    if "most important book" in low:
        return re.compile(r"\bimportant\b(?:\s+\w+){0,3}\s+books?\b", re.I)
    if "best translation" in low:
        return re.compile(r"\b(?:best|accurate|reliable|trusted)\b(?:\s+\w+){0,3}\s+translations?\b|\btranslations?\b(?:\s+\w+){0,3}\b(?:best|accurate|reliable|trusted)\b", re.I)
    if "best verse" in low:
        return re.compile(r"\b(?:best|popular|quoted|famous|read|known)\b(?:\s+\w+){0,3}\s+verses?\b|\bverses?\b(?:\s+\w+){0,3}\b(?:best|popular|quoted|famous|read|known)\b", re.I)
    if "best summary" in low:
        return re.compile(r"\b(?:summar(?:y|ies)|one[- ]sentence|overview)\b", re.I)
    m = re.search(r"\bbible(?:'s|’s)? stance on\s+([a-z]+)", low)
    if m:
        topic = re.escape(m.group(1))
        return re.compile(r"(?:\bbible\b|\bscripture\b|\bchristian\b).{0,180}" + topic + r"|" + topic + r".{0,180}(?:\bbible\b|\bscripture\b|\bchristian\b)", re.I)
    return None

def _citation_sentence(sentence: str, idx: int) -> str:
    s = sentence.rstrip()
    if s.endswith((".", "?", "!")):
        return "%s [%d]" % (s[:-1], idx) + s[-1]
    return "%s [%d]." % (s, idx)

def synthesize(question: str, results: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Extract and assemble a concise, cited answer from gathered results."""
    if not results:
        return None
    claims: List[Dict[str, Any]] = []
    for r in results:
        if not isinstance(r, dict) or r.get("status") != "done":
            continue
        claims.extend(_claims_from_result(question, r))
    claims = _dedupe(claims)
    if not claims:
        return None
    subjective = _oq.is_subjective(question)
    documented = []
    for c in claims:
        sc = _score_claim(question, c, subjective)
        documented.append((sc, c))
    documented.sort(key=lambda x: -x[0])
    # require at least one relevant, source-backed sentence
    top = [(sc, c) for sc, c in documented if sc >= 2.5 and c.get("url")]
    if not top:
        return None
    terms = _question_terms(question)
    need_hits = min(2, max(1, len(terms)))
    tpat = _topic_pattern(question)
    if tpat is not None:
        top = [(sc, c) for sc, c in top if tpat.search(c["text"])]
    top = [(sc, c) for sc, c in top if _term_hits(question, c["text"]) >= need_hits]
    fallback_used = False
    if not top:
        fb = [(sc, c) for sc, c in documented if c.get("url") and sc >= 2.0]
        if not fb:
            return None
        top = fb[:1]
        fallback_used = True
    selected: List[Dict[str, Any]] = []
    for sc, c in top:
        if len(selected) >= (1 if subjective else 2):
            break
        if any(c["url"] == s["url"] and c["text"] == s["text"] for s in selected):
            continue
        if selected:
            if c["url"] == selected[0]["url"]:
                continue
            toks = set(re.findall(r"[a-z0-9]+", c["text"].lower()))
            existing = set(re.findall(r"[a-z0-9]+", selected[0]["text"].lower()))
            if toks and len(toks & existing) / max(1, len(toks)) >= 0.80:
                continue
            if sc < top[0][0] - 2.0:
                continue
        selected.append(c)
    # verify: keep only claims with a real source and question overlap
    selected = [c for c in selected if c.get("url") and (fallback_used or _has_answer_shape(question, c["text"]))]
    if not selected:
        return None
    # assemble sentences + unique citation URLs
    urls: List[str] = []
    sentences: List[str] = []
    for c in selected:
        if c["url"] not in urls:
            urls.append(c["url"])
        idx = urls.index(c["url"]) + 1
        sentences.append(_citation_sentence(c["text"], idx))
    prefix = ""
    if subjective:
        prefix = ("This is a subjective or interpretive question, so there is no "
                  "single objective answer. ")
    answer = prefix + " ".join(sentences[:2])
    src_lines = ["[%d] %s" % (i + 1, u) for i, u in enumerate(urls)]
    value = answer + "\n\nSources: " + "; ".join(src_lines)
    modes = {c.get("mode") for c in selected}
    if "research" in modes and "web" in modes:
        tool = "web+research"
    elif "research" in modes:
        tool = "research"
    else:
        tool = "web"
    return {"value": value, "source": urls[0], "sources": urls,
            "tool": tool, "qualified": bool(subjective)}


def fallback_answer(question: str, results: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A last concise, cited answer when strict scoring finds no candidate."""
    if not results:
        return None
    claims: List[Dict[str, Any]] = []
    for r in results:
        if isinstance(r, dict) and r.get("status") == "done":
            claims.extend(_claims_from_result(question, r))
    if not claims:
        return None
    c = claims[0]
    if not c.get("url"):
        return None
    subjective = _oq.is_subjective(question)
    prefix = ("This is a subjective or interpretive question, so there is no "
              "single objective answer. " if subjective else "")
    text = _citation_sentence(c["text"], 1)
    value = prefix + text + "\n\nSources: [1] " + c["url"]
    modes = {c.get("mode")}
    tool = "research" if "research" in modes else "web"
    return {"value": value, "source": c["url"], "sources": [c["url"]],
            "tool": tool, "qualified": bool(subjective)}
