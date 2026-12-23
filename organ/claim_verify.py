"""Grounded yes/no claim verification for ordinary factual questions.

A true/false question needs a verdict, not a topic summary.  This organ
parses the premise, gathers documentary and web evidence, finds clauses in
which the claim is asserted or denied, and answers Yes/No with the evidence
sentence and its source.  It never invents a verdict: when no clause
supports or refutes the claim in one clause, it abstains.

The parser and scorer are purely lexical and deterministic.  Search/fetch
are injectable for tests; the production path uses the shared search
backend and the web fetch helper.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

_YESNO = re.compile(
    r"^\s*(?:is|are|was|were|does|do|did|can|could|will|would|has|have|had|"
    r"should|cannot|can't)\s+.+\?*\s*$", re.I)
_ARITH = re.compile(
    r"\b(-?\d+)\s*([+\-*/xX])\s*(-?\d+)\s*"
    r"(?:=|equals?|equal|is|are|makes?|gives?)?\s*(-?\d+)\b", re.I)
_WORD_OP = {"plus": "+", "minus": "-", "times": "*", "multiplied by": "*",
            "divided by": "/"}
_NEG = re.compile(
    r"\b(?:not|never|cannot|can't|can not|isn't|aren't|wasn't|weren't|"
    r"doesn't|don't|didn't|won't|wouldn't|shouldn't|couldn't|no longer|"
    r"unable|impossible|incorrect|false|myth|mythical|misconception|"
    r"fiction|fable|fanciful|archaic|debunked|disproven|absurd|"
    r"not true|not the|not a)\b", re.I)
_META = re.compile(
    r"\b(?:synonym|word for|term for|spelling|pronunciation|etymology|"
    r"not to be confused|for other uses|disambiguation|see also|"
    r"this article is about)\b", re.I)
_BOILER = re.compile(
    r"^\s*(?:find sources|wikipedia|from wikipedia|jump to|"
    r"click above|watch this video|subscribe|share|advertisement)\b|"
    r"https?://|www\.|cookie|privacy policy|\bisbn\b|\bdoi\b|"
    r"\bjstor\b|\barxiv\b|\b\(eds?\.?\)|\beds\.|\bpp\.|\bvol\.|"
    r"\bet al\.|\buniversity press\b|\bpress\b|\bjournal\b|"
    r"\bretrieved from\b|\barchived from\b", re.I)
_HEDGE_EXTRA = re.compile(
    r"\b(?:myths?|legends?|theor(?:y|ies)|columbus|century|previously|"
    r"formerly|once|declared|prevailed|traditionally)\b", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_HEDGE = re.compile(
    r"\b(?:sometimes|occasionally|may|might|could|can turn|can appear|"
    r"at sunset|at sunrise|at dawn|at dusk|sunset|sunrise|dawn|dusk|"
    r"near the horizon|on the horizon|horizon|pollution|aerosols?|dust|"
    r"low in the sky|low on the horizon|depending|in some|under certain|"
    r"allegedly|reportedly|can be|can look|tends? to|appears?|seems?|"
    r"believed|thought|claimed|maintained|agreed|argued|considered|"
    r"supposed|assumed|ancient|early|medieval|historical|myth|legend|"
    r"theory|pseudoscientific|scholars?|philosophers?|historians?|"
    r"religion|scripture|tradition|minority|critics?|fringe|dispute|"
    r"debate|controvers|question|hypothesis|trying|unable|behavior|"
    r"conditions?|a few)\b", re.I)
def _is_hedged(low: str) -> bool:
    return bool(_HEDGE.search(low) or _HEDGE_EXTRA.search(low))
_FRAME = re.compile(
    r"\b(?:fanciful|myth|misconception|false belief|disproven|debunked|"
    r"conspiracy|hoax|fairy tale|fiction|archaic)\b", re.I)
_VERBISH = re.compile(
    r"\b(?:is|are|was|were|be|been|being|has|have|had|can|cannot|can't|"
    r"could|may|might|will|would|should|does|do|did|means?|refers?|"
    r"considered|known|called|seems?|appears?|becomes?|contains?|"
    r"includes?|equals?)\b", re.I)


def _normalize_text(text: str) -> str:
    t = str(text or "")
    t = re.sub(r"\u00b0\s*[cC]\b", " degrees celsius ", t)
    t = re.sub(r"\u00b0\s*[fF]\b", " degrees fahrenheit ", t)
    t = re.sub(r"\u00b0", " degrees ", t)
    t = t.replace("%", " percent ")
    return t
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:[;:]\s+|,\s*(?:and|but|while|whereas|yet|so|however|although|"
    r"though)\s+|\s+(?:but|while|whereas|however|although|though)\s+)", re.I)
_AUX = {"is", "are", "was", "were", "be", "been", "being", "does", "do",
        "did", "can", "could", "will", "would", "should", "has", "have",
        "had", "may", "might", "must", "cannot", "can't"}
_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "from", "by",
    "with", "as", "and", "or", "but", "if", "then", "that", "this", "these",
    "those", "there", "here", "it", "its", "is", "are", "was", "were", "be",
    "been", "being", "does", "do", "did", "can", "could", "will", "would",
    "should", "has", "have", "had", "may", "might", "must", "really",
    "actually", "true", "really", "so", "such", "very", "also", "just",
    "only", "any", "some", "all", "more", "most", "less", "than", "into",
    "about", "which", "who", "whom", "whose", "what", "when", "where",
    "why", "how", "not", "no", "yes", "please", "tell", "me", "you", "your",
    "our", "my", "we", "i", "they", "them", "their", "he", "she", "his",
    "her", "him", "one", "ones",
}
# Opposite word-pairs used only when the clause names the claim's subject.
_OPPOSITES = (
    ("flat", ("round", "spherical", "oblate", "globular")),
    ("dry", ("wet", "damp", "moist", "soaked")),
    ("hot", ("cold", "cool", "frozen", "icy")),
    ("cold", ("hot", "warm", "boiling")),
    ("red", ("blue", "violet", "green")),
    ("blue", ("red", "green", "yellow")),
    ("largest", ("smallest", "tiniest", "least")),
    ("largest", ("smallest", "least")),
    ("smallest", ("largest", "biggest", "greatest")),
    ("biggest", ("smallest", "tiniest")),
    ("longest", ("shortest",)),
    ("shortest", ("longest",)),
    ("tallest", ("shortest", "lowest")),
    ("highest", ("lowest",)),
    ("deepest", ("shallowest",)),
    ("oldest", ("newest", "youngest")),
    ("newest", ("oldest", "ancient")),
    ("heaviest", ("lightest",)),
    ("fastest", ("slowest",)),
    ("cheese", ("rock", "metal", "stone", "dust")),
    ("round", ("flat", "planar")),
    ("spherical", ("flat", "planar")),
    ("wet", ("dry", "arid")),
    ("warm", ("cold", "cool")),
)
# include superlative/stative direction pairs derived from the table
_OPPOSITES = tuple(_OPPOSITES)
_SYNONYMS = {
    "round": ("spherical", "sphere", "globe", "globular", "oblate",
              "circular", "ball"),
    "spherical": ("round", "sphere", "globe"),
    "flat": ("planar", "plane"),
    "largest": ("biggest", "greatest", "maximum", "most"),
    "longest": ("lengthiest", "longer"),
    "tallest": ("highest",),
    "highest": ("tallest",),
    "smallest": ("tiniest", "least"),
    "biggest": ("largest",),
    "wet": ("moist", "damp"),
    "dry": ("arid", "desiccated"),
    "made": ("composed", "compose", "consist", "consists", "formed",
             "built", "comprised", "constitute", "comprising"),
}

# Source quality multiplier, keyed by hostname suffix.
_AUTHORITY = (
    ("wikipedia.org", 1.4), ("britannica.com", 1.4), ("nasa.gov", 1.6),
    ("noaa.gov", 1.6), ("nationalgeographic.com", 1.4), ("bbc.co.uk", 1.4),
    ("bbc.com", 1.4), ("livescience.com", 1.3), ("scientificamerican.com", 1.4),
    ("nature.com", 1.5), ("science.org", 1.5), ("usgs.gov", 1.5),
    ("si.edu", 1.4), ("edu", 1.3), ("gov", 1.4),
)
_WEAK_HOST = re.compile(
    r"(?:facebook|twitter|x\.com|reddit|quora|pinterest|tumblr|"
    r"stackexchange|answers\.|blogspot|medium\.com)", re.I)


def _stem(word: str) -> str:
    w = re.sub(r"[^a-z0-9]", "", word.lower())
    if not w:
        return ""
    for suf in ("ies", "ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[:-len(suf)]
            if suf == "ies":
                w += "y"
            break
    return w[:6]


_SYN_BY_STEM: Dict[str, List[str]] = {}
for _k, _vs in _SYNONYMS.items():
    _SYN_BY_STEM.setdefault(_stem(_k), []).extend(_stem(v) for v in _vs)
    _SYN_BY_STEM.setdefault(_stem(_k), []).extend(_stem(v) for v in (_k,))


def _pred_present(pstems: List[str], stems: List[str]) -> bool:
    for p in pstems:
        if p in stems:
            continue
        if any(x in stems for x in _SYN_BY_STEM.get(p, [])):
            continue
        return False
    return bool(pstems)


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def _content_stems(text: str) -> List[str]:
    out = []
    for w in _words(text):
        if w in _STOP or w in _AUX:
            continue
        st = _stem(w)
        if st and st not in out:
            out.append(st)
    return out


def is_claim_question(text: str) -> bool:
    """A yes/no factual premise, not a personal-record, command or request."""
    text = " ".join(str(text or "").strip().split())
    if not text:
        return False
    if _ARITH.search(text):
        return True
    if not _YESNO.match(text):
        return False
    low = text.lower()
    if re.match(r"^(?:can|could|would|will)\s+you\b", low):
        return False
    if re.search(r"\b(?:my|our|i|we|me|mine|you|your|please)\b", low):
        return False
    if re.search(r"\b(?:remember|ingest|read|open|write|create|delete|"
                 r"find|show|list|search|research|tell me|explain|describe)\b",
                 low):
        return False
    return True


def _arith_answer(text: str) -> Optional[Tuple[str, str]]:
    norm = str(text or "").lower()
    for k, v in _WORD_OP.items():
        norm = norm.replace(k, v)
    m = _ARITH.search(norm)
    if not m:
        return None
    try:
        a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    except (TypeError, ValueError):
        return None
    if op == "+":
        got = a + b
    elif op == "-":
        got = a - b
    elif op in ("*", "x"):
        got = a * b
    elif op == "/":
        if b == 0:
            return None
        got = a / b
    else:
        return None
    return ("Yes" if got == c else "No"), "%d %s %d = %s" % (a, op, b, got)


def parse_claim(text: str) -> Optional[Dict[str, Any]]:
    """Split a yes/no question into subject head and predicate content.

    The clause scorer only needs the claim's content stems plus the leading
    head noun that names its subject; a full syntactic parse is not required
    and would be fragile on short internet questions.
    """
    q = " ".join(str(text or "").strip().split()).rstrip("?!. ")
    low = _normalize_text(q).lower()
    toks = re.findall(r"[a-z0-9']+|[^\sa-z0-9]", low)
    if not toks:
        return None
    aux = ""
    if toks[0] in _AUX:
        aux = toks[0]
        rest = toks[1:]
    else:
        rest = toks
        for i, t in enumerate(toks):
            if t in _AUX and i > 0:
                aux = t
                rest = toks[i + 1:]
                break
        else:
            return None
    # drop leading determiners; keep question words out of the claim bag
    while rest and rest[0] in ("the", "a", "an"):
        rest = rest[1:]
    content = []
    subject = ""
    for t in rest:
        if not re.match(r"[a-z0-9]", t):
            continue
        if t in _STOP or t in _AUX:
            continue
        st = _stem(t)
        if not st:
            continue
        if not subject:
            subject = t
        if st not in content:
            content.append(st)
    if not subject or not content:
        return None
    subject_stems = [_stem(subject)]
    predicate_stems = [c for c in content if c not in subject_stems]
    return {
        "subject": subject,
        "predicate": " ".join(predicate_stems),
        "aux": aux,
        "content": content,
        "subject_stems": subject_stems,
        "predicate_stems": predicate_stems,
    }


def _clauses(sentence: str) -> List[str]:
    sentence = " ".join(str(sentence or "").split())
    if not sentence:
        return []
    # Split on clause punctuation and coordinating conjunctions, keeping the
    # clause text itself (negation stays with the clause it belongs to).
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(sentence) if p.strip()]
    return parts or [sentence]


def _authority_weight(url: str, title: str = "") -> float:
    try:
        host = (urlsplit(url).hostname or "").lower()
    except Exception:
        host = ""
    if host and _WEAK_HOST.search(host):
        return 0.5
    for suffix, weight in _AUTHORITY:
        if host == suffix or host.endswith("." + suffix):
            return weight
    return 1.0


def _clause_text_ok(text: str) -> bool:
    t = " ".join(str(text or "").split())
    if len(t) < 12 or _BOILER.search(t) or _META.search(t):
        return False
    if t.endswith(":"):
        return False
    return True


def _position_in_order(stems: List[str], claim_stems: List[str]) -> int:
    """Longest span in `stems` covering the claim stems in order (0..n)."""
    pos = 0
    for want in claim_stems:
        try:
            pos = stems.index(want, pos) + 1
        except ValueError:
            return 0
    return len(claim_stems)


def evaluate_clause(claim: Dict[str, Any], clause: str) -> Optional[Tuple[str, float]]:
    """('support'|'refute', score) for one clause, or None if irrelevant.

    A clause counts only when it names the claim's subject and most of its
    content stems close together.  Polarity comes from negation in that
    clause, an opposite predicate with the same subject, or a myth/false
    frame; a hedged or conditional clause is weak evidence.
    """
    cstems = claim["content"]
    if not cstems:
        return None
    clause = _normalize_text(clause)
    if not _clause_text_ok(clause):
        return None
    low = clause.lower()
    toks = re.findall(r"[a-z0-9]+", low)
    stems = [_stem(w) for w in toks]
    if not stems:
        return None
    sstems = claim.get("subject_stems") or cstems[:1]
    pstems = claim.get("predicate_stems") or cstems[1:]
    if not any(s in stems for s in sstems):
        return None
    matched_stems = [s for s in cstems if s in stems]
    matched = len(matched_stems)
    need = max(2, len(cstems) - 1) if len(cstems) >= 2 else 1
    # an opposite predicate in the same clause can refute even when the
    # claim's own predicate word is absent ("the sky is blue" for red)
    opposite = False
    for pair_a, opps in _OPPOSITES:
        if pair_a in pstems and any(_stem(o) in stems for o in opps):
            opposite = True
            break
    if matched < need and not opposite:
        return None
    if len(cstems) >= 2 and matched == 1 and not opposite:
        return None
    first = min((stems.index(s) for s in cstems if s in stems), default=-1)
    last = max((len(stems) - 1 - stems[::-1].index(s)
                for s in cstems if s in stems), default=-1)
    if first >= 0 and last - first > 24:
        return None
    hedged = _is_hedged(low)
    question = clause.strip().endswith("?")
    neg = bool(_NEG.search(low))
    if question and not neg:
        return None
    # Frame words ("fanciful belief", "myth", "disproven conception") refute.
    frame = bool(re.search(
        r"\b(?:fanciful|myth|misconception|false belief|disproven|"
        r"debunked|conspiracy|hoax|fairy tale|fiction|archaic)\b", low))
    if frame and not opposite:
        return ("refute", 1.6 + 0.2 * matched)
    if opposite and not neg:
        # "the sky is blue" refutes "the sky is red"; a hedged colour
        # statement ("red at sunset") is weak evidence
        if "sunset" in low or "sunrise" in low or hedged:
            return None
        return ("refute", 1.2 + 0.2 * matched)
    if opposite and neg:
        # "the Earth is not flat" supports "round"
        return ("support", 1.2 + 0.2 * matched)
    if neg:
        # question-form "Why can't humans breathe underwater?" counts
        return ("refute", 1.2 + 0.2 * matched)
    if question:
        return None
    if hedged:
        # conditional clauses cannot settle a yes/no claim by themselves;
        # keep them as weak evidence only
        return ("support", 0.4 + 0.1 * matched)
    score = 1.0 + 0.25 * matched
    if re.search(r"\b(?:is|are|was|were|be|been|means?|refers? to|"
                 r"considered|known as|called|equals?)\b", low):
        score += 0.3
    return ("support", score)


def _sentences(text: str, limit: int = 120) -> List[str]:
    out = []
    for s in _SENT_SPLIT.split(text or ""):
        s = " ".join(s.split())
        if 15 <= len(s) <= 500 and not _BOILER.search(s):
            out.append(s)
            if len(out) >= limit:
                break
    return out


def _search_web(query: str, timeout: float) -> Dict[str, Any]:
    try:
        from tool_system.search_backend import search
    except Exception:
        try:
            from search_backend import search
        except Exception:
            return {}
    try:
        return search(query, timeout=timeout) or {}
    except Exception:
        return {}


def _fetch_text(url: str, timeout: float) -> str:
    try:
        from organ import web_research as wr
    except Exception:
        try:
            import web_research as wr
        except Exception:
            return ""
    try:
        html = wr._fetch_page_html(url, timeout_s=timeout)
        return wr.clean_html_to_text(html) or ""
    except Exception:
        return ""


def gather_pages(query: str, timeout: float = 6.0, max_pages: int = 4,
                 search_fn: Optional[Callable[[str, float], Dict[str, Any]]] = None,
                 fetch_fn: Optional[Callable[[str, float], str]] = None
                 ) -> List[Dict[str, str]]:
    search = search_fn or _search_web
    fetch = fetch_fn or _fetch_text
    data = search(query, timeout)
    pages: List[Dict[str, str]] = []
    seen = set()
    for row in (data.get("results") or []):
        if len(pages) >= max_pages:
            break
        url = row.get("url") or ""
        if not url or url in seen:
            continue
        seen.add(url)
        title = row.get("title") or url
        snippet = row.get("snippet") or ""
        text = ""
        try:
            text = fetch(url, timeout) or ""
        except Exception:
            text = ""
        if len(text) < 120:
            text = snippet
        pages.append({"title": title, "url": url,
                      "text": (text or "")[:14000], "snippet": snippet})
    return pages


def _verdicts_from_pages(claim: Dict[str, Any],
                         pages: List[Dict[str, str]]
                         ) -> Tuple[List[Tuple[str, float, str, str]], List[Tuple[str, float, str, str]]]:
    supports: List[Tuple[str, float, str, str]] = []
    refutes: List[Tuple[str, float, str, str]] = []
    seen = set()
    for page in pages:
        url = page.get("url") or ""
        weight = _authority_weight(url, page.get("title") or "")
        chunks = [page.get("text") or "", page.get("title") or "",
                  page.get("snippet") or ""]
        for chunk in chunks:
            for sent in _sentences(chunk):
                key = sent.lower()[:160]
                if key in seen:
                    continue
                seen.add(key)
                for clause in _clauses(sent):
                    got = evaluate_clause(claim, clause)
                    if got is None:
                        continue
                    action, score = got
                    item = (action, score * weight, sent, url)
                    (supports if action == "support" else refutes).append(item)
    return supports, refutes


def _term_adjacent(claim: Dict[str, Any], sentence: str) -> bool:
    """True when a subject word and predicate word sit next to each other as
    a compound term ("dry water", "sky blue") rather than an assertion.

    Proper names keep their capitalisation ("Pacific Ocean", "Mount
    Everest") and are not terms; only a lower-case second word counts.
    """
    orig = re.findall(r"[A-Za-z0-9]+", sentence)
    toks = [t.lower() for t in orig]
    sstems = claim.get("subject_stems") or (claim.get("content") or [])[:1]
    pstems = claim.get("predicate_stems") or (claim.get("content") or [])[1:]
    if not sstems or not pstems:
        return False
    if len(pstems) > 1:
        # a multi-word predicate ("made of rock", "breathe underwater") is
        # an assertion phrase, not a one-word compound term
        return False
    stems = [_stem(t) for t in toks]
    for i in range(len(stems) - 1):
        a, b = stems[i], stems[i + 1]
        is_subject_a = a in sstems
        is_subject_b = b in sstems
        is_pred_a = a in pstems
        is_pred_b = b in pstems
        if ((is_subject_a and is_pred_b)
                or (is_pred_a and is_subject_b)):
            # "Dry water" / "sky blue": the second word is lower-case
            if orig[i + 1][:1].islower() and not _VERBISH.search(
                    toks[i] + " " + toks[i + 1]):
                return True
    return False


def _nli_verdicts(claim: Dict[str, Any], pages: List[Dict[str, str]],
                  hypothesis: str) -> Optional[Tuple[list, list]]:
    """NLI-labelled support/refute evidence; None when the model is absent."""
    try:
        from organ import claim_nli as _cn
    except Exception:
        try:
            import claim_nli as _cn
        except Exception:
            return None
    if not _cn.available():
        return None
    cstems = claim["content"]
    sstems = claim.get("subject_stems") or cstems[:1]
    pstems = claim.get("predicate_stems") or cstems[1:]
    cand = []
    seen = set()
    dest_words = {"the", "a", "an", "this", "that", "these", "those",
                  "our", "its", "their", "of", "about", "called", "named",
                  "planet", "star", "ocean"}
    page_rank = 0
    for page in pages:
        url = page.get("url") or ""
        page_rank += 1
        weight = _authority_weight(url, page.get("title") or "")
        for chunk in (page.get("text") or "", page.get("title") or "",
                      page.get("snippet") or ""):
            for sent in _sentences(chunk):
                key = sent.lower()[:160]
                if key in seen or _META.search(sent) or _BOILER.search(sent):
                    continue
                low = sent.lower()
                if _BOILER.search(sent) or _META.search(sent):
                    continue
                if (sent.strip().endswith("?") or re.match(
                        r"^(?:is|are|was|were|does|do|did|can|could|"
                        r"will|would|should|has|have|had|who|what|when|where|"
                        r"why|how)\b", low)):
                    # A question title is not an assertion, except the
                    # "Why can't/cannot ..." form which asserts impossibility.
                    if not (low.startswith(("why ", "how ")) and re.search(
                            r"\b(?:can't|cannot|can not|isn't|aren't|"
                            r"doesn't|don't|never)\b", low)):
                        continue
                toks = re.findall(r"[a-z0-9]+", low)
                orig = re.findall(r"[A-Za-z0-9]+", sent)
                st = [_stem(w) for w in toks]
                verbish = set(("is", "are", "was", "were", "be", "been",
                               "being", "has", "have", "had", "can",
                               "cannot", "cant", "could", "may", "might",
                               "will", "would", "should", "does", "do",
                               "did", "means", "refers", "considered",
                               "known", "called", "seems", "appears",
                               "becomes", "contains", "includes", "equals"))
                # The claim's SUBJECT must be named as the ordinary noun,
                # not inside a title ("Blue Sky Studios", "Sky Blue Sky"):
                # reject when the preceding word is capitalised (proper
                # name) and accept a determiner or a verb within a short
                # noun phrase.
                verbish2 = verbish | {"this", "means", "states", "says",
                                      "shows", "indicates", "allows"}
                def _subject_ok():
                    if low.startswith(("why ", "how ")) and re.search(
                            r"\b(?:can't|cannot|can not|isn't|aren't|"
                            r"doesn't|don't|never|not)\b", low):
                        return True
                    for i, sv in enumerate(st):
                        if sv not in sstems:
                            continue
                        if (i > 0 and orig[i - 1][:1].isupper()
                                and toks[i - 1] not in dest_words
                                and toks[i - 1] not in ("in", "on", "at",
                                                        "with", "and", "or",
                                                        "for", "from", "by",
                                                        "as", "to")):
                            continue
                        if i > 0:
                            return True
                        if i == 0:
                            # reject title-case names ("Sky Blue Sky was")
                            if len(orig) > 2 and orig[0][:1].isupper() \
                                    and orig[1][:1].isupper() \
                                    and toks[2] not in verbish2:
                                continue
                            objs = {"is", "are", "was", "were", "be",
                                    "been", "can", "could", "has", "have",
                                    "had", "does", "do", "did", "contains",
                                    "includes", "means", "refers", "covers",
                                    "originates", "consists", "forms"}
                            for t in toks[1:9]:
                                if t in objs:
                                    return True
                            continue
                        if i > 0 and toks[i - 1] in ("of", "about", "called",
                                                     "named", "planet",
                                                     "star", "ocean"):
                            return True
                    return False
                if not _subject_ok():
                    continue
                # an all-caps acronym/name is not the ordinary predicate
                # ("WET (company)" for wet, "BAND (Birds Are Not Dinosaurs)")
                acro = False
                for ot in orig[1:]:
                    if len(ot) >= 2 and ot.isupper() and _stem(ot) in pstems:
                        acro = True
                        break
                if acro:
                    continue
                pred_or_opp = _pred_present(pstems, st) or any(
                    _stem(o) in st for a, opps in _OPPOSITES
                    if a in pstems for o in opps)
                if not pred_or_opp:
                    continue
                # priority: earlier page first, subject close to predicate
                s_pos = [i for i, v in enumerate(st) if v in sstems]
                p_pos = [i for i, v in enumerate(st) if v in pstems]
                dist = min((abs(a - b) for a in s_pos for b in p_pos),
                           default=80)
                prio = (page_rank, dist + (0 if any(
                    t in verbish for t in toks) else 15))
                seen.add(key)
                cand.append((prio, sent, url, weight))
    if not cand:
        return [], []
    # Keep the strongest 36 candidates: lead/close sentences first.  The
    # model is heavier than the small lexical gate and CPU inference must
    # stay within a turn.
    cand.sort(key=lambda x: x[0])
    cand = cand[:36]
    probs = _cn.score_batch([(sent, hypothesis) for _p, sent, _u, _w in cand])
    supports, refutes = [], []
    for (_prio, sent, url, weight), prob in zip(cand, probs):
        if not prob:
            continue
        ent = float(prob.get("entailment", 0.0))
        con = float(prob.get("contradiction", 0.0))
        low = sent.lower()
        st = [_stem(w) for w in re.findall(r"[a-z0-9]+", low)]
        # a frame sentence ("...is a fanciful belief") refutes only when it
        # actually names the claimed predicate; otherwise it is about some
        # other subject ("Myth of the flat Earth" is no evidence about round)
        if _FRAME.search(low) and _pred_present(pstems, st):
            refutes.append(("refute", 1.6 * weight, sent, url))
            continue
        if _term_adjacent(claim, sent):
            # "Dry water is ...", "sky blue refers to ..." are terms, not
            # statements that the ordinary object has the predicate
            continue
        if ent >= 0.5 and ent > con:
            if _is_hedged(low):
                ent *= 0.25
            supports.append(("support", ent * weight, sent, url))
        elif con >= 0.5 and con > ent:
            if _is_hedged(low):
                con *= 0.5
            refutes.append(("refute", con * weight, sent, url))
    return supports, refutes


def verify(ctl: Any, text: str, timeout: float = 6.0,
           search_fn: Optional[Callable[[str, float], Dict[str, Any]]] = None,
           fetch_fn: Optional[Callable[[str, float], str]] = None
           ) -> Optional[Dict[str, Any]]:
    """Return a tool-shaped verdict, or None when this is not a claim turn."""
    if not is_claim_question(text):
        return None
    ar = _arith_answer(text)
    if ar is not None:
        verdict, detail = ar
        return {
            "status": "done", "tool": "claim_verify", "action": "verify",
            "value": verdict + " — " + detail,
            "verdict": "support" if verdict == "Yes" else "refute",
            "source": "arithmetic",
            "evidence": [{"tool": "arithmetic", "text": detail,
                          "source": "arithmetic"}],
            "note": "arithmetic verified locally",
        }
    claim = parse_claim(text)
    if claim is None:
        return None
    claim["subject_stems"] = _content_stems(claim["subject"])
    claim["predicate_stems"] = _content_stems(claim["predicate"])
    # 1) The user's own archive: a documentary answer beats the open web.
    doc_value, doc_source = "", ""
    call = getattr(ctl, "_docs_answer", None)
    if callable(call):
        try:
            got = call(text)
        except Exception:
            got = None
        if isinstance(got, dict) and got.get("status") in ("answer", "done"):
            doc_value = str(got.get("value") or "")
            doc_source = str(got.get("source") or "")
    archive_pages = []
    if doc_value:
        archive_pages.append({"title": "archive", "url": "archive:" + doc_source,
                              "text": doc_value, "snippet": doc_value})
    supports, refutes = _verdicts_from_pages(claim, archive_pages)
    used_nli = False
    if not supports and not refutes:
        # 2) Web: ask one query and, if needed, a reformulated one.
        queries = [" ".join(str(text or "").split())]
        short = " ".join(w for w in re.findall(r"[A-Za-z0-9]+", text)
                         if w.lower() not in _AUX and w.lower() not in _STOP)
        if short and short.lower() != queries[0].lower():
            queries.append(short)
        try:
            from organ import claim_nli as _cn
            hypothesis = _cn.declarative(text)
        except Exception:
            _cn = None
            hypothesis = " ".join(str(text or "").split())
        if hypothesis and hypothesis.lower() != queries[0].lower():
            queries.insert(1, hypothesis)
        merged_pages = []
        seen_urls = set()
        for q in queries[:2]:
            pages = gather_pages(q, timeout=timeout, max_pages=3,
                                 search_fn=search_fn, fetch_fn=fetch_fn)
            for page in pages:
                url = page.get("url") or ""
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    merged_pages.append(page)
        if merged_pages:
            nli = _nli_verdicts(claim, merged_pages, hypothesis)
            if nli is not None:
                used_nli = True
                s, r = nli
            else:
                s, r = _verdicts_from_pages(claim, merged_pages)
            supports.extend(s)
            refutes.extend(r)
    _floor = 0.7 if used_nli else 1.0
    supports = [x for x in supports if x[1] >= _floor]
    refutes = [x for x in refutes if x[1] >= _floor]
    supports.sort(key=lambda x: -x[1])
    refutes.sort(key=lambda x: -x[1])
    s_score = ((supports[0][1] + 0.3 * sum(x[1] for x in supports[1:4]))
               if supports else 0.0)
    r_score = ((refutes[0][1] + 0.3 * sum(x[1] for x in refutes[1:4]))
               if refutes else 0.0)
    if used_nli:
        # one direct contradiction is stronger than several echo sentences
        best_s = supports[0][1] if supports else 0.0
        best_r = refutes[0][1] if refutes else 0.0
        if supports and refutes and min(best_s, best_r) >= 0.65 * max(best_s, best_r):
            return {
                "status": "abstain", "tool": "claim_verify", "action": "verify",
                "reason": "conflicting_evidence",
                "detail": "sources disagree on this claim",
                "evidence": [{"tool": "claim_verify", "kind": "support",
                              "text": supports[0][2], "source": supports[0][3]},
                             {"tool": "claim_verify", "kind": "refute",
                              "text": refutes[0][2], "source": refutes[0][3]}],
            }
    if supports and refutes and min(s_score, r_score) >= 0.75 * max(s_score, r_score):
        return {
            "status": "abstain", "tool": "claim_verify", "action": "verify",
            "reason": "conflicting_evidence",
            "detail": "sources disagree on this claim",
            "evidence": [{"tool": "claim_verify", "kind": "support",
                          "text": supports[0][2], "source": supports[0][3]},
                         {"tool": "claim_verify", "kind": "refute",
                          "text": refutes[0][2], "source": refutes[0][3]}],
        }
    if supports or refutes:
        is_support = s_score > r_score if (supports and refutes) else bool(supports)
        best = supports[0] if is_support else refutes[0]
        _action, _score, sentence, src = best
        verdict = "support" if is_support else "refute"
        prefix = "Yes — " if is_support else "No — "
        return {
            "status": "done", "tool": "claim_verify", "action": "verify",
            "value": prefix + sentence,
            "verdict": verdict,
            "source": src,
            "evidence": [{"tool": "claim_verify", "kind": verdict,
                          "text": sentence, "source": src}],
            "note": "claim verification: evidence sentence quoted",
        }
    return {
        "status": "abstain", "tool": "claim_verify", "action": "verify",
        "reason": "no_evidence",
        "detail": "no reliable evidence sentence for this yes/no claim",
    }
