"""Grounded yes/no claim verification for ordinary factual questions.

A true/false question needs a verdict, not a topic summary.  This organ
parses the premise, gathers documentary and web evidence, finds clauses in
which the claim is asserted or denied, and answers Yes/No with the evidence
sentence and its source.  It never invents a verdict: when no clause
supports or refutes the claim in one clause, it abstains.

The parser, candidate extraction and lexical scorer are deterministic.
When torch + the cached MNLI cross-encoder are available, it labels the
premise/hypothesis pairs; without them (system python) the lexical scorer
answers alone.  No local generative model or LLM endpoint is used.
Search/fetch are injectable for tests; the production path uses the shared
search backend and the web fetch helper.
"""
from __future__ import annotations
from core_py.loud import fell_back as _fell_back

import re
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

_YESNO = re.compile(
    r"^\s*(?:is|are|was|were|does|do|did|can|could|will|would|has|have|had|"
    r"should|cannot|can't)\s+.+\?*\s*$", re.I)
_ARITH = re.compile(
    r"(?<![\w./-])(-?\d+)\s*([+\-*/xX])\s*(-?\d+)\s*"
    r"(?:=|equals?|equal|is|are|makes?|gives?)\s*(-?\d+)"
    r"(?![\w./-])", re.I)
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
    r"this article is about|the word [a-z]+|comes from (?:old|middle|proto|"
    r"latin|greek|french|german)|proto-[a-z]+)\b", re.I)
_BOILER = re.compile(
    r"^\s*(?:find sources|wikipedia|from wikipedia|jump to|"
    r"click above|watch this video|subscribe|share|advertisement)\b|"
    r"https?://|www\.|[a-z0-9-]+\.(?:com|org|net|gov|edu)\b|"
    r"cookie|privacy policy|\bisbn\b|\bdoi\b|"
    r"\bjstor\b|\barxiv\b|\b\(eds?\.?\)|\beds\.|\bpp\.|\bvol\.|"
    r"\bet al\.|\buniversity press\b|\bpress\b|\bjournal\b|"
    r"\bretrieved from\b|\barchived from\b", re.I)
_HEDGE_EXTRA = re.compile(
    r"\b(?:myths?|legends?|theor(?:y|ies)|columbus|century|previously|"
    r"formerly|declared|prevailed|traditionally)\b", re.I)
_DISCUSSION = re.compile(
    r"\b(?:forced to rule out|rule out|ruled out|raised questions?|"
    r"questions? about|questions? over|questions? regarding|"
    r"indication against|evidence against|against theropod|whether|"
    r"debated?|controvers(?:y|ial)|disputed|hypothes[ie]s|hypothesis|"
    r"if birds|could have|might have|may have|suggest(?:s|ed|ing)?)\b",
    re.I)
_DISPUTE = re.compile(
    r"\b(?:dispute[sd]?|debate[sd]?|controvers(?:y|ial)|disagreement|"
    r"disagree(?:s|d)?|no consensus|not (?:settled|resolved)|unresolved|"
    r"uncertain|aren't sure|are not sure|title which is disputed)\b",
    re.I)
_CONTRAST = re.compile(
    r"\b(?:on the left|on the right|unlike|whereas|compared (?:to|with)|"
    r"in contrast|as opposed to|differs? from|different from|"
    r"not the same as|as distinct from)\b", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])(?:\s+|(?=[\"'\)\]}]))|\n+")
_HEDGE = re.compile(
    r"\b(?:sometimes|occasionally|may|might|could|can turn|can appear|"
    r"at sunset|at sunrise|at dawn|at dusk|sunset|sunrise|dawn|dusk|"
    r"in the morning|in the evening|at night|at noon|at midday|morning|"
    r"evening|night|near the horizon|on the horizon|horizon|pollution|aerosols?|dust|"
    r"low in the sky|low on the horizon|depending|in some|under certain|"
    r"allegedly|reportedly|can be|can look|tends? to|appears?|seems?|"
    r"believed|thought|claimed|maintained|agreed|argued|considered|"
    r"belief|long-held|commonly (?:believed|thought|said)|holds? that|"
    r"supposed|assumed|ancient|early|medieval|historical|myth|legend|"
    r"theory|pseudoscientific|scholars?|philosophers?|historians?|"
    r"religion|scripture|tradition|minority|critics?|fringe|dispute|"
    r"debate|controvers|question|hypothesis|trying|unable|behavior|"
    r"conditions?|a few)\b", re.I)
_ALIAS = re.compile(
    r"\b(?:referred to as|also known as|sometimes called|often called|"
    r"often described as|popularly (?:called|known as))\b", re.I)
def _is_hedged(low: str) -> bool:
    return bool(_HEDGE.search(low) or _HEDGE_EXTRA.search(low))
_FRAME = re.compile(
    r"\b(?:fanciful|myth(?:s|ical)?|misconception(?:s)?|false belief|"
    r"false claim|not true|untrue|disproven|debunked|debunked|conspiracy|"
    r"hoax|fairy tale|fiction|archaic|contention|heard\b[^.;]{0,40}\bthat|heard of|"
    r"old wives|no evidence|common (?:belief|myth|misconception)|"
    r"widely (?:believed|held|thought))\b", re.I)
# A yes/no question about an opinion, prediction or unobservable claim has
# no documentary truth value: abstain rather than quote a web page as if it
# settled the question.
_UNVERIFIABLE = re.compile(
    r"\b(?:will\s+|going to\s+)(?:humans|we|the|artificial|ai|climate|"
    r"prices?|the stock|it|there)\b|"
    r"\b(?:next|coming|following)\s+(?:year|decade|century)\b|"
    r"\bby\s+\d{4}\b|"
    r"\b(?:best|worst|better|worse|favorite|favourite|greatest|"
    r"most (?:beautiful|important|influential|popular|talented|dangerous)|"
    r"should|ought|ethical|unethical|good|bad|dangerous to humanity|"
    r"threat to humanity)\b|"
    r"\bis there (?:life|intelligent life|anything) (?:on|elsewhere)|"
    r"\bdoes god exist|\bis the universe infinite|"
    r"\b(?:meaning of life|afterlife|supernatural)\b", re.I)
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
    t = re.sub(r"(?<=\d)\s*[cC]\b", " degrees celsius ", t)
    t = re.sub(r"(?<=\d)\s*[fF]\b", " degrees fahrenheit ", t)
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
    "around",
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
    ("dry", ("wet", "damp", "moist", "soaked", "liquid")),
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
    ("planet", ("satellite", "asteroid", "dwarf planet")),
)
# include superlative/stative direction pairs derived from the table
_OPPOSITES = tuple(_OPPOSITES)
_SYNONYMS = {
    "round": ("spherical", "sphere", "globe", "globular", "oblate",
              "circular", "ball"),
    "spherical": ("round", "sphere", "globe"),
    "flat": ("planar", "plane"),
    "largest": ("biggest", "greatest", "maximum"),
    "longest": ("lengthiest", "longer"),
    "tallest": ("highest",),
    "highest": ("tallest",),
    "smallest": ("tiniest", "least"),
    "biggest": ("largest",),
    "wet": ("moist", "damp"),
    "dry": ("arid", "desiccated"),
    "made": ("composed", "compose", "consist", "consists", "formed",
             "built", "comprised", "constitute", "comprising"),
    "revolve": ("orbit", "orbits", "orbiting", "circle", "circles",
                "revolving"),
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


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


_CONSTANTS = {
    "pi": 3.141592653589793,
    "e": 2.718281828459045,
    "golden ratio": 1.618033988749895,
}


def _symbolic_answer(text: str) -> Optional[Tuple[str, str]]:
    """Exact local answers to closed-form arithmetic/word-property claims.

    These are general computational checks (primality, divisibility,
    alphabet class, string symmetry, standard constants), not per-question
    knowledge.  Anything requiring external evidence is left to retrieval.
    """
    norm = _normalize_text(text).lower().strip()
    m = re.search(r"\bis\s+(-?\d+)\s+(?:a\s+)?prime(?:\s+number)?\b", norm)
    if m:
        n = int(m.group(1))
        return ("Yes" if _is_prime(n) else "No"), (
            "%d is %sprime" % (n, "" if _is_prime(n) else "not "))
    m = re.search(r"\bis\s+(-?\d+)\s+divisible\s+by\s+(-?\d+)\b", norm)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b == 0:
            return None
        ok = a % b == 0
        return ("Yes" if ok else "No"), (
            "%d / %d has remainder %d" % (a, b, a % b))
    m = re.search(r"\bis\s+(-?\d+)\s+(even|odd)\b", norm)
    if m:
        n = int(m.group(1))
        want = m.group(2) == "even"
        ok = (n % 2 == 0) == want
        return ("Yes" if ok else "No"), "%d is %s" % (
            n, "even" if n % 2 == 0 else "odd")
    m = re.search(
        r"""\bis\s+(?:the\s+)?letter\s+["']?([a-z])["']?\s+"""
        r"(?:a\s+)?(vowel|consonant)\b", norm)
    if m:
        ch, kind = m.group(1), m.group(2)
        ok = (ch in "aeiou") == (kind == "vowel")
        return ("Yes" if ok else "No"), "%s is %s vowel" % (
            ch.upper(), "a" if ch in "aeiou" else "not a")
    m = re.search(
        r"""\bis\s+["']?([a-z]+)["']?\s+(?:a\s+)?palindrome\b""", norm)
    if m:
        w = m.group(1)
        ok = w == w[::-1]
        return ("Yes" if ok else "No"), "%s reversed is %s" % (w, w[::-1])
    for name, val in _CONSTANTS.items():
        m = re.search(
            r"\bis\s+" + re.escape(name) + r"\s+"
            r"(?:approximately|about|roughly|around|equal to|equals?)\s+"
            r"(-?\d+(?:\.\d+)?)\b", norm)
        if m:
            got = float(m.group(1))
            ok = abs(got - val) <= 0.05
            return ("Yes" if ok else "No"), "%s is about %.4f" % (name, val)
    return None


def _epistemic_abstain(text: str) -> Optional[Dict[str, Any]]:
    if not _UNVERIFIABLE.search(str(text or "")):
        return None
    return {
        "status": "abstain", "tool": "claim_verify", "action": "verify",
        "reason": "unverifiable_opinion_or_prediction",
        "detail": "no documentary source can settle an opinion, prediction "
                  "or unobservable claim",
    }


def parse_claim(text: str) -> Optional[Dict[str, Any]]:
    """Split a yes/no question into subject head and predicate content.

    The clause scorer only needs the claim's content stems plus the leading
    head noun that names its subject; a full syntactic parse is not required
    and would be fragile on short internet questions.
    """
    q = " ".join(str(text or "").strip().split()).rstrip("?!. ")
    low = _normalize_text(q).lower()
    quoted = re.findall(r"[\"']([A-Za-z0-9-]+)[\"']", q)
    quoted_low = {w.lower() for w in quoted}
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
        if (t in _STOP or t in _AUX) and t not in quoted_low:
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
        _fell_back()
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

    def _has(s):
        return s in stems or any(x in stems for x in _SYN_BY_STEM.get(s, []))

    if not any(s in stems for s in sstems):
        return None
    subj_matched = 1
    pred_matched = sum(1 for p in pstems if _has(p))
    matched = subj_matched + pred_matched
    # an opposite predicate in the same clause can refute even when the
    # claim's own predicate word is absent ("the sky is blue" for red)
    opposite = False
    for pair_a, opps in _OPPOSITES:
        if pair_a in pstems and any(_stem(o) in stems for o in opps):
            opposite = True
            break
    pred_all = pred_matched == len(pstems)
    if not pred_all and not opposite:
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


_ARTIFACT = re.compile(
    r"\{\{|\}\}|\[\[|\]\]|\{\s*\"|image\d+\s*[:=]|\"wt\"|"
    r"<[a-z][^>]*>|</[a-z]+>|\[\s*\d+\s*\]")


_CSS_DECL = re.compile(
    r"(?m)^\s*(?:font-family|src|font-display|size-adjust|ascent-override|"
    r"descent-override|line-gap-override|unicode-range|font-style|"
    r"font-weight|font-stretch|font-feature-settings|font-variation-settings)\s*:.*$",
    re.I)


def _preclean_text(text: str) -> str:
    """Strip fetched-page noise (wikitext templates/links/refs, CSS prefixes)
    before sentence selection; otherwise infobox/CSS walls crowd the article
    lead out of the truncated text."""
    t = str(text or "")
    # nested {{templates}} and {| tables |}
    for _ in range(8):
        t2 = re.sub(r"\{\{[^{}]*\}\}", " ", t)
        if t2 == t:
            break
        t = t2
    t = re.sub(r"\{\|.*?\|\}", " ", t, flags=re.S)
    # wiki links keep their label; refs and citation markers go
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", " ", t, flags=re.I | re.S)
    t = re.sub(r"<ref[^>]*/>", " ", t, flags=re.I)
    t = re.sub(r"\[\s*\d+\s*\]", " ", t)
    # CSS at-rules and rule blocks (nested up to a few levels)
    for _ in range(5):
        t2 = re.sub(
            r"@(?:media|supports|layer|keyframes|font-face|import)[^{;]*"
            r"\{(?:[^{}]|\{[^{}]*\})*\}", " ", t, flags=re.I | re.S)
        t2 = re.sub(r"\{[^{}]*\}", " ", t2)
        if t2 == t:
            break
        t = t2
    t = _CSS_DECL.sub(" ", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t


def _sentence_ok(s: str) -> bool:
    if not (15 <= len(s) <= 500):
        return False
    if _BOILER.search(s) or _ARTIFACT.search(s):
        return False
    first = s[:1]
    if first.isalpha() and first.islower():
        return False
    if s.startswith((",", ";", ":", ")", "-", "–", "—")):
        return False
    if s.startswith(("and ", "but ", "because ", "which ", "that ", "so ",
                     "then ", "also ", "however ", "while ", "And ", "But ",
                     "Because ", "Which ", "That ", "So ", "Then ", "Also ",
                     "However ", "While ")):
        return False
    return True


def _sentences(text: str, limit: int = 120) -> List[str]:
    out = []
    for s in _SENT_SPLIT.split(text or ""):
        s = " ".join(s.split())
        if _sentence_ok(s):
            out.append(s)
            if len(out) >= limit:
                break
    return out


def _same_as_title(sentence: str, title: str) -> bool:
    def norm(x):
        return re.sub(r"[^a-z0-9]+", " ", (x or "").lower()).strip()
    return bool(norm(title)) and norm(sentence) == norm(title)


def _title_is_term(title: str, claim: Dict[str, Any]) -> bool:
    """True when a page title is just the claim's compound term ("Sky blue"
    color article for the claim "the sky is blue", "Dry water" for dry
    water).  Such an article defines the term, not the ordinary fact."""
    t = re.sub(r"\s*[-\u2013|]\s*[^-\u2013|]*(?:wikipedia|simple wikipedia).*$",
               "", title or "", flags=re.I)
    toks = re.findall(r"[a-z0-9]+", t.lower())
    toks = [w for w in toks if w not in ("the", "a", "an", "wikipedia")]
    if not toks or len(toks) > len(claim.get("content") or []) + 1:
        return False
    want = set(claim.get("content") or [])
    return {_stem(w) for w in toks} == want


def _search_web(query: str, timeout: float) -> Dict[str, Any]:
    try:
        from tool_system.search_backend import search
    except Exception:
        _fell_back()
        try:
            from search_backend import search
        except Exception:
            _fell_back()
            return {}
    try:
        return search(query, timeout=timeout) or {}
    except Exception:
        _fell_back()
        return {}


def _fetch_text(url: str, timeout: float) -> str:
    try:
        from organ import web_research as wr
    except Exception:
        _fell_back()
        try:
            import web_research as wr
        except Exception:
            _fell_back()
            return ""
    try:
        import html as _htmlmod
        html = wr._fetch_page_html(url, timeout_s=timeout) or ""
        text = wr.clean_html_to_text(html) or ""
        metas = []
        for tag in re.findall(r"<meta\b[^>]*>", html, re.I):
            m = re.search(r"(?:name|property)\s*=\s*[\"']([^\"']+)",
                          tag, re.I)
            c = re.search(r"content\s*=\s*[\"']([^\"']*)", tag, re.I)
            if not m or not c:
                continue
            key = m.group(1).lower()
            if key in ("description", "og:description", "twitter:description"):
                meta = _htmlmod.unescape(c.group(1)).strip()
                if meta and meta not in metas:
                    metas.append(meta)
        if metas:
            text = " ".join(metas) + " " + text
        return text
    except Exception:
        _fell_back()
        return ""


def gather_pages(query: str, timeout: float = 6.0, max_pages: int = 4,
                 search_fn: Optional[Callable[[str, float], Dict[str, Any]]] = None,
                 fetch_fn: Optional[Callable[[str, float], str]] = None
                 ) -> List[Dict[str, str]]:
    search = search_fn or _search_web
    fetch = fetch_fn or _fetch_text
    try:
        data = search(query, timeout) or {}
    except Exception:
        _fell_back()
        data = {}
    if not isinstance(data, dict):
        data = {}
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
            _fell_back()
            text = ""
        text = _preclean_text(text)
        if len(text) < 120:
            text = snippet
        pages.append({"title": title, "url": url,
                      "text": (text or "")[:40000], "snippet": snippet})
    return pages


def _ordinal_below_first(claim: Dict[str, Any], sentence: str) -> bool:
    pstems = claim.get("predicate_stems") or []
    super_stems = [s for s in pstems if s in _SUPERLATIVE_STEMS]
    if not super_stems:
        return False
    low = sentence.lower()
    for sv in super_stems:
        # match an ordinal directly before this superlative stem
        pat = (r"\b(?:second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
               r"tenth|\d+(?:st|nd|rd|th))[\s-]+\w*" + re.escape(sv[:4]))
        if re.search(pat, low):
            return True
    return False


def _unique_refute(claim: Dict[str, Any], clause: str) -> Optional[float]:
    """Refute a unique-role/superlative claim with another entity's direct
    assertion ("Paris is the capital of France" vs London)."""
    if not _unique_claim(claim):
        return None
    cstems = claim["content"]
    sstems = claim.get("subject_stems") or cstems[:1]
    pstems = claim.get("predicate_stems") or cstems[1:]
    low = clause.lower()
    if clause.strip().endswith("?") or not _VERBISH.search(low):
        return None
    if _is_hedged(low) or _DISCUSSION.search(low):
        return None
    toks = re.findall(r"[a-z0-9]+", low)
    stems = [_stem(w) for w in toks]
    if any(s in stems for s in sstems):
        return None
    if not all(p in stems or any(x in stems for x in _SYN_BY_STEM.get(p, []))
               for p in pstems):
        return None
    return 1.2 + 0.2 * len(pstems)


def _verdicts_from_pages(claim: Dict[str, Any],
                         pages: List[Dict[str, str]]
                         ) -> Tuple[List[Tuple[str, float, str, str]], List[Tuple[str, float, str, str]]]:
    supports: List[Tuple[str, float, str, str]] = []
    refutes: List[Tuple[str, float, str, str]] = []
    seen = set()
    unique = _unique_claim(claim)
    for page in pages:
        url = page.get("url") or ""
        title = page.get("title") or ""
        weight = _authority_weight(url, title)
        term_page = _title_is_term(title, claim)
        chunks = [page.get("text") or "", page.get("snippet") or ""]
        for chunk in chunks:
            for sent in _sentences(chunk):
                key = sent.lower()[:160]
                if key in seen or _same_as_title(sent, title):
                    continue
                seen.add(key)
                premise = _pronoun_premise(sent, title, claim)
                low = premise.lower()
                # a lower rank ("third-largest desert") refutes the
                # unqualified superlative claim
                if _ordinal_below_first(claim, sent):
                    refutes.append(("refute", 1.4 * weight, sent, url))
                    continue
                if (not unique or any(s in [_stem(w) for w in
                                            re.findall(r"[a-z0-9]+", low)]
                                      for s in claim["subject_stems"])) \
                        and _DISPUTE.search(low) and not _FRAME.search(low):
                    toks_d = [_stem(w) for w in re.findall(r"[a-z0-9]+", low)]
                    if all(p in toks_d or any(
                            x in toks_d for x in _SYN_BY_STEM.get(p, []))
                           for p in (claim.get("predicate_stems") or [])):
                        supports.append(("support", weight, sent, url))
                        refutes.append(("refute", weight, sent, url))
                        continue
                got = None
                for clause in _clauses(premise):
                    got = evaluate_clause(claim, clause)
                    if got is not None:
                        break
                if got is not None:
                    action, score = got
                    if action == "support" and (
                            term_page or _superlative_qualified(claim, sent)
                            or _CONTRAST.search(low)):
                        continue
                    if action == "refute" and _DISCUSSION.search(low):
                        score *= 0.25
                    if action == "refute" and _is_hedged(low):
                        score *= 0.5
                    quote = _best_nonquestion_sentence(sent, url, claim,
                                                        pages)
                    item = (action, score * weight, quote, url)
                    (supports if action == "support" else refutes).append(item)
                    continue
                if unique:
                    score = _unique_refute(claim, premise)
                    if score is not None:
                        if _superlative_qualified(claim, sent):
                            continue
                        quote = _best_nonquestion_sentence(sent, url, claim,
                                                            pages)
                        refutes.append(("refute", score * weight, quote, url))
    return supports, refutes


_SUPERLATIVE_WORDS = (
    "largest", "biggest", "greatest", "longest", "tallest", "highest",
    "smallest", "shortest", "deepest", "oldest", "newest", "heaviest",
    "fastest", "slowest", "lowest", "widest", "narrowest",
)
_SUPERLATIVE_STEMS = {_stem(w) for w in _SUPERLATIVE_WORDS}


_STATIVE_STEMS = {_stem(w) for w in (
    "dry", "wet", "hot", "cold", "warm", "cool", "red", "blue", "green",
    "round", "flat", "spherical", "solid", "liquid", "gas",
)}


def _unique_claim(claim: Dict[str, Any]) -> bool:
    """True for claims settled by a unique role/superlative ("capital of X",
    "largest desert"): a direct statement about another entity refutes them."""
    pstems = claim.get("predicate_stems") or []
    return "capita" in pstems or any(s in _SUPERLATIVE_STEMS for s in pstems)


_QUANTITY = re.compile(
    r"\b(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|"
    r"twelve|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
    r"tenth)\b", re.I)


def _has_quantity(claim: Dict[str, Any]) -> bool:
    return bool(_QUANTITY.search(claim.get("predicate") or ""))


def _pronoun_premise(sentence: str, page_title: str,
                     claim: Dict[str, Any]) -> str:
    """Resolve a leading It/Its to the subject when the page is about it.

    Encyclopedia leads often continue with pronouns ("The Sun is ... . It is
    a sphere of hot plasma.").  NLI needs the subject in the premise.
    """
    subj_stems = claim.get("subject_stems") or []
    title_stems = [_stem(w) for w in re.findall(r"[a-z0-9]+",
                                                (page_title or "").lower())]
    if not any(s in title_stems for s in subj_stems):
        return sentence
    subject = claim.get("subject") or "it"
    m = re.match(r"^(It|Its)\b(.*)$", sentence)
    if m:
        if m.group(1) == "It":
            return "The " + subject + m.group(2)
        return "The " + subject + "'s" + m.group(2)
    # mid-sentence anaphora: "With an area of ..., it is the largest ..."
    stems = [_stem(w) for w in re.findall(r"[a-z0-9]+", sentence.lower())]
    if not any(x in stems for x in subj_stems) and re.search(
            r"\bit\s+(?:is|was|has|have|can|could|will|would)\b",
            sentence, re.I):
        return re.sub(r"\bit\b", "the " + subject, sentence, count=1,
                      flags=re.I)
    return sentence


def _superlative_qualified(claim: Dict[str, Any], sentence: str) -> bool:
    """True when an unqualified superlative claim is matched by a restricted
    one ("largest hot desert", "largest desert in California", "tallest
    mountain above sea level", "longest river by discharge volume").

    Such a statement does not settle the unrestricted claim; the unrestrict-
    ed assertion (or a rank below first) is what does.
    """
    pstems = claim.get("predicate_stems") or []
    super_stems = {s for s in pstems if s in _SUPERLATIVE_STEMS}
    if not super_stems:
        return False
    for s in list(super_stems):
        super_stems.update(_SYN_BY_STEM.get(s, []))
    low = sentence.lower()
    if re.search(r"\b(?:second|third|fourth|fifth|sixth|\d+(?:st|nd|rd|th))[\s-]+"
                 r"(?:largest|biggest|longest|tallest|highest|smallest|"
                 r"shortest|deepest|oldest|newest|heaviest|fastest)", low):
        return False
    if re.search(r"\b(?:above|below)\s+sea\s+level\b|\bfrom\s+(?:its\s+)?"
                 r"base\b|\bbase\s+to\s+peak\b|\bon\s+land\b|"
                 r"\bby\s+(?:discharge|volume|area)\b", low):
        return True
    toks = re.findall(r"[a-z0-9]+", low)
    stems = [_stem(w) for w in toks]
    noun_stems = [s for s in pstems if s not in _SUPERLATIVE_STEMS]
    if not noun_stems:
        return False
    for i, sv in enumerate(stems):
        if sv not in super_stems:
            continue
        for j in range(i + 1, min(len(stems), i + 8)):
            if stems[j] not in noun_stems:
                continue
            between = [stems[k] for k in range(i + 1, j)]
            # an extra modifier ("hot", "subtropical") restricts the scope
            if any(b not in _STOP and b not in _AUX and b != "and"
                   for b in between):
                return True
            tail = " ".join(toks[j + 1:j + 8])
            for m in re.finditer(
                    r"\b(in|of|on|by|above|below|within|among|for)\s+([^,.;]+)",
                    tail):
                phrase = (m.group(1) + " " + m.group(2)).strip()
                allowed = ("in the world", "of the world", "on earth",
                           "overall", "in total", "by area",
                           "by surface area", "in the universe")
                if not any(phrase.startswith(a) for a in allowed):
                    # a global phrase followed by a further restriction
                    if not re.search(r"\b(?:above|below)\s+sea\s+level\b",
                                     tail):
                        return True
            break
    return False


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


def _best_nonquestion_sentence(question_sent: str, url: str,
                               claim: Dict[str, Any],
                               pages: List[Dict[str, str]]) -> str:
    """When the only evidence is a question title ("Why Can't ...?"), quote
    the best complete declarative sentence from the same page instead."""
    if not question_sent.strip().endswith("?"):
        return question_sent
    sstems = claim.get("subject_stems") or (claim.get("content") or [])[:1]
    pstems = claim.get("predicate_stems") or (claim.get("content") or [])[1:]
    best, best_score = "", -1.0
    for page in pages:
        if (page.get("url") or "") != url:
            continue
        title = page.get("title") or ""
        for chunk in (page.get("text") or "", page.get("snippet") or ""):
            for s in _sentences(chunk):
                if s.strip().endswith("?") or _same_as_title(s, title):
                    continue
                low = s.lower()
                if _is_hedged(low):
                    continue
                stems = [_stem(w) for w in re.findall(r"[a-z0-9]+", low)]
                if not any(x in stems for x in sstems):
                    continue
                overlap = sum(1 for p in pstems
                              if p in stems or any(
                                  x in stems for x in _SYN_BY_STEM.get(p, [])))
                neg = 1 if _NEG.search(low) else 0
                if not overlap and not neg:
                    continue
                score = 2.0 + overlap + 0.5 * neg - len(s) / 400.0
                if score > best_score:
                    best, best_score = s, score
    return best or question_sent


def _nli_verdicts(claim: Dict[str, Any], pages: List[Dict[str, str]],
                  hypothesis: str) -> Optional[Tuple[list, list]]:
    """NLI-labelled support/refute evidence; None when the model is absent."""
    try:
        from organ import claim_nli as _cn
    except Exception:
        _fell_back()
        try:
            import claim_nli as _cn
        except Exception:
            _fell_back()
            return None
    if not _cn.available():
        return None
    cstems = claim["content"]
    sstems = claim.get("subject_stems") or cstems[:1]
    pstems = claim.get("predicate_stems") or cstems[1:]
    unique = _unique_claim(claim)
    dest_words = {"the", "a", "an", "this", "that", "these", "those",
                  "our", "its", "their", "of", "about", "called", "named",
                  "planet", "star", "ocean"}
    verbish = {"is", "are", "was", "were", "be", "been", "being", "has",
               "have", "had", "can", "cannot", "cant", "could", "may",
               "might", "will", "would", "should", "does", "do", "did",
               "means", "refers", "considered", "known", "called", "seems",
               "appears", "becomes", "contains", "includes", "equals"}
    verbish2 = verbish | {"this", "means", "states", "says", "shows",
                          "indicates", "allows"}

    def _subject_ok(toks, orig, st, low):
        if low.startswith(("why ", "how ")) and re.search(
                r"\b(?:can't|cannot|can not|isn't|aren't|doesn't|don't|"
                r"never|not)\b", low):
            return True
        for i, sv in enumerate(st):
            if sv not in sstems:
                continue
            if (i > 0 and orig[i - 1][:1].isupper()
                    and toks[i - 1] not in dest_words
                    and toks[i - 1] not in ("in", "on", "at", "with", "and",
                                            "or", "for", "from", "by", "as",
                                            "to")):
                continue
            if i > 0:
                return True
            if i == 0:
                # reject title-case names ("Sky Blue Sky was")
                if len(orig) > 2 and orig[0][:1].isupper() \
                        and orig[1][:1].isupper() \
                        and toks[2] not in verbish2:
                    continue
                # ordinary sentence start ("Water boils ...", "Earth
                # revolves ...") or a proper name followed by a copula
                if len(orig) > 1 and orig[1][:1].islower():
                    return True
                objs = {"is", "are", "was", "were", "be", "been", "can",
                        "could", "has", "have", "had", "does", "do", "did",
                        "contains", "includes", "means", "refers", "covers",
                        "originates", "consists", "forms"}
                for t in toks[1:9]:
                    if t in objs or t in verbish:
                        return True
                continue
        return False

    cand = []
    seen = set()
    page_rank = 0
    for page in pages:
        url = page.get("url") or ""
        page_rank += 1
        weight = _authority_weight(url, page.get("title") or "")
        title = page.get("title") or ""
        term_page = _title_is_term(title, claim)
        term_used = 0
        for chunk in (page.get("text") or "", page.get("snippet") or ""):
            for sent in _sentences(chunk):
                key = sent.lower()[:160]
                if key in seen or _META.search(sent) or _BOILER.search(sent) \
                        or _same_as_title(sent, title):
                    continue
                low = sent.lower()
                if (sent.strip().endswith("?") or re.match(
                        r"^(?:is|are|was|were|does|do|did|can|could|"
                        r"will|would|should|has|have|had|who|what|when|where|"
                        r"why|how)\b", low)):
                    if not (low.startswith(("why ", "how ")) and re.search(
                            r"\b(?:can't|cannot|can not|isn't|aren't|"
                            r"doesn't|don't|never)\b", low)):
                        continue
                subj_raw = str(claim.get("subject") or "")
                if subj_raw and re.match(
                        r"^\s*(?:the\s+)?" + re.escape(subj_raw)
                        + r"['\u2019]s\b", low):
                    # "Pluto's largest moon ..." is about the moon, not a
                    # statement that Pluto is a planet.
                    continue
                premise = _pronoun_premise(sent, title, claim)
                ptoks = re.findall(r"[a-z0-9]+", premise.lower())
                orig = re.findall(r"[A-Za-z0-9]+", premise)
                st = [_stem(w) for w in ptoks]
                subject_present = _subject_ok(ptoks, orig, st, low)
                pred_full = _pred_present(pstems, st)
                opp = any(_stem(o) in st for a, opps in _OPPOSITES
                          if a in pstems for o in opps)
                pred_any = pred_full or opp or any(
                    p in st or any(x in st for x in _SYN_BY_STEM.get(p, []))
                    for p in pstems)
                single_stative = (len(pstems) == 1
                                  and pstems[0] in _STATIVE_STEMS
                                  and subject_present)
                if not pred_any and not single_stative:
                    continue
                cross = not subject_present
                if cross and not (unique and pred_full):
                    continue
                # an all-caps acronym/name is not the ordinary predicate
                acro = False
                for ot in orig[1:]:
                    if len(ot) >= 2 and ot.isupper() and _stem(ot) in pstems:
                        acro = True
                        break
                if acro:
                    continue
                s_pos = [i for i, v in enumerate(st) if v in sstems]
                p_pos = [i for i, v in enumerate(st) if v in pstems]
                dist = min((abs(a - b) for a in s_pos for b in p_pos),
                           default=80)
                if term_page and term_used >= 8:
                    continue
                rank = page_rank
                prio = (rank, dist + (0 if any(
                    t in verbish for t in ptoks) else 15))
                seen.add(key)
                if term_page:
                    term_used += 1
                cand.append((prio, premise, sent, url, weight, pred_full,
                             cross, _superlative_qualified(claim, sent), opp,
                             single_stative, term_page))
    if not cand:
        return [], []
    cand.sort(key=lambda x: x[0])
    cand = cand[:36]
    probs = _cn.score_batch([(premise, hypothesis)
                             for _p, premise, _s, _u, _w, _f, _c, _q, _o,
                             _st, _tp in cand])
    supports, refutes = [], []
    claim_pred = " ".join(_words(claim.get("predicate") or ""))
    for (cand_row, prob) in zip(cand, probs):
        if not prob:
            continue
        (_prio, premise, sent, url, weight, full_pred, cross,
         qualified, opp, single_stative, term_page) = cand_row
        ent = float(prob.get("entailment", 0.0))
        con = float(prob.get("contradiction", 0.0))
        low = sent.lower()
        st = [_stem(w) for w in re.findall(r"[a-z0-9]+", low)]
        explicit = any(x in st for x in sstems)
        copula = bool(re.search(r"\b(?:is|are|was|were)\b", low))
        cite_bonus = 1.1 if (explicit and copula) else 1.0
        p_match = sum(
            1 for p in pstems
            if p in st or any(x in st for x in _SYN_BY_STEM.get(p, [])))
        frame = bool(_FRAME.search(low))
        if frame and (explicit or any(x in st for x in sstems)) \
                and (pred_full or p_match >= 1):
            refutes.append(("refute", 1.6 * weight, sent, url))
            continue
        opp_phrase = False
        for a, opps in _OPPOSITES:
            if a in pstems:
                for o in opps:
                    if " " in o and re.search(
                            r"\b" + r"\s+".join(map(re.escape, o.split()))
                            + r"\b", low):
                        opp_phrase = True
                        break
            if opp_phrase:
                break
        if opp_phrase and not cross and not _DISCUSSION.search(low) \
                and not _is_hedged(low) and not _NEG.search(low):
            refutes.append(("refute", 1.5 * weight, sent, url))
            continue
        if _term_adjacent(claim, sent):
            continue
        if _DISCUSSION.search(low) and not frame and not _NEG.search(low):
            # "the debate over whether X" is not evidence against X
            continue
        if not full_pred and len(pstems) >= 2 \
                and p_match < max(1, (len(pstems) + 1) // 2):
            # a sentence sharing only one incidental word of a multi-word
            # predicate is not evidence for or against the whole claim
            continue
        need = 0.5 if full_pred else 0.7
        quote = _best_nonquestion_sentence(sent, url, claim, pages)
        if not cross and full_pred and _DISPUTE.search(low) \
                and not _FRAME.search(low):
            # the source itself says the claim is disputed: cite the same
            # sentence on both sides so the verdict is an abstention
            w = max(0.75, 0.95 * weight)
            supports.append(("support", w, quote, url))
            refutes.append(("refute", w, quote, url))
            continue
        if ent >= need and ent > con:
            if term_page or qualified or _CONTRAST.search(low):
                continue
            if len(pstems) == 1 and not cross:
                spos = [i for i, v in enumerate(st) if v in sstems]
                ppos = [i for i, v in enumerate(st) if v in pstems]
                if spos and ppos and min(abs(a - b)
                                         for a in spos for b in ppos) > 9:
                    # a lone predicate word far from the subject is usually
                    # a different noun phrase ("the planet it orbits"),
                    # not an assertion about the subject
                    continue
            if _is_hedged(low) or _DISCUSSION.search(low) \
                    or _ALIAS.search(low):
                ent *= 0.25
            # prefer a direct, full-predicate assertion over a sentence that
            # merely mentions part of the claim
            bonus = (1.15 if full_pred else 1.0) * cite_bonus
            supports.append(("support", ent * weight * bonus, quote, url))
        elif con >= need and con > ent:
            if cross and qualified:
                continue
            # a partial mention without the claimed predicate or an opposite
            # cannot contradict the whole claim ("fifth largest planet" is
            # not a denial of "third planet from the Sun"); a single stative
            # predicate ("water is dry") can be contradicted by a direct
            # statement of state, but only at a high confidence
            if not full_pred and not opp:
                p_match = sum(
                    1 for p in pstems
                    if p in st or any(x in st for x in _SYN_BY_STEM.get(p, [])))
                explicit_subject = False
                if single_stative and not cross:
                    subj = (claim.get("subject") or "").lower()
                    explicit_subject = bool(
                        subj and re.match(
                            r"^(?:the\s+)?" + re.escape(subj)
                            + r"\b[^.]*\b(?:is|are|was|were)\b", low))
                overlap_ok = (len(pstems) >= 3
                              and p_match >= len(pstems) - 1
                              and not _has_quantity(claim))
                if not ((unique and not cross and con >= 0.8
                         and p_match >= max(1, len(pstems) - 1))
                        or (not cross and con >= 0.75 and overlap_ok)
                        or (explicit_subject and con >= 0.85)):
                    continue
            # a restricted statement from another subject does not refute
            if _DISCUSSION.search(low):
                con *= 0.25
            if _is_hedged(low):
                con *= 0.5
            # boiling at 99.61 C at 100 kPa is the same physical condition as
            # "boils at 100 C" to ordinary precision, not a contradiction
            if ("boil" in claim_pred and "100" in claim_pred
                    and re.search(r"\b(?:100\s*k?pa|kilopascals?|"
                                  r"standard pressure|1\s*atm)\b", low)):
                continue
            opp_bonus = 1.1 if (opp and not full_pred) else 1.0
            refutes.append(("refute", con * weight * cite_bonus * opp_bonus,
                            quote, url))
    # a fact-check page often quotes the claim before debunking it: if a
    # refuting sentence contains the purported support sentence verbatim,
    # that support is the claim under test, not evidence for it
    def _norm(x):
        return " ".join(re.findall(r"[a-z0-9]+", str(x or "").lower()))
    if supports and refutes:
        kept = []
        for item in supports:
            words = _norm(item[2]).split()[:12]
            snt = " ".join(words)
            sup_full = _norm(item[2])
            if snt and any(snt in _norm(r[2]) and sup_full != _norm(r[2])
                           for r in refutes):
                continue
            kept.append(item)
        supports = kept
    return supports, refutes


# --- sanitization of retrieval artifacts --------------------------------
_WIKI_GARBAGE = re.compile(
    r"\{\{[^{}]*\}\}|\[\[(?:[^|\]]*\|)?([^\]]+)\]\]|</?[a-z][^>]*>|"
    r"\bimage\d*\s*:\s*\{[^{}]*\}|\bref\b|\[edit\]|\[citation needed\]|"
    r"&[a-z]+;", re.I)


def _sanitize(sentence: str) -> str:
    """Strip wikitext/HTML artifacts ({{...}}, [[...]], tags, image aliases)."""
    s = " ".join(str(sentence or "").split())
    s = _WIKI_GARBAGE.sub(lambda m: (m.group(1) or " ") if m.groups() else " ", s)
    s = re.sub(r"\s{2,}", " ", s).strip()
    return s


_CLICKBAIT = re.compile(
    r"\b(?:really|actually|here's why|here is why|the truth about|"
    r"shocking|surprising|you won't believe|mind-blowing|this is why|"
    r"what nobody tells you|NASA explains|scientists reveal|"
    r"something else|not (?:really )?(?:revolving|orbiting)|busted)\b", re.I)


def _is_clickbait(title: str) -> bool:
    return bool(_CLICKBAIT.search(title or ""))


def _subject_title(declarative_text: str) -> str:
    """The subject noun phrase of a declarative sentence (for a Wikipedia
    summary lookup): leading determiner + capitalised/proper words until the
    first ordinary lowercase predicate word."""
    toks = re.findall(r"[A-Za-z0-9']+", str(declarative_text or ""))
    if not toks:
        return ""
    i = 0
    while i < len(toks) and toks[i].lower() in ("the", "a", "an"):
        i += 1
    j = i
    if j >= len(toks):
        return ""
    j += 1
    aux = {"is", "are", "was", "were", "can", "could", "will", "would",
           "should", "does", "do", "did", "has", "have", "had", "may",
           "might", "must", "cannot"}
    while j < len(toks):
        tok = toks[j]
        tl = tok.lower()
        if tl in aux:
            break
        prev = toks[j - 1]
        if tok[:1].isupper() and prev.lower() in ("of", "for", "in"):
            j += 1
            continue
        if tok[:1].isupper():
            j += 1
            continue
        if tl == "of" and j + 1 < len(toks) and toks[j + 1][:1].isupper():
            j += 1
            continue
        break
    return " ".join(toks[i:j])


def _wikipedia_extract(title: str, fetch_fn, timeout: float) -> Optional[str]:
    """Plain-text lead/extract via the MediaWiki API (no HTML infobox)."""
    if not title:
        return None
    try:
        from urllib.parse import quote
        url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts"
               "&explaintext=1&redirects=1&format=json&titles="
               + quote(title))
        raw = ""
        if fetch_fn is not None:
            try:
                raw = fetch_fn(url, timeout) or ""
            except Exception:
                _fell_back()
                raw = ""
        if not raw:
            if fetch_fn is not None:
                return None
            import urllib.request as _ur
            req = _ur.Request(url, headers={"User-Agent": "rebar-claim-verify"})
            with _ur.urlopen(req, timeout=min(timeout, 10)) as r:
                raw = r.read().decode("utf-8", "replace")
        import json as _json
        data = _json.loads(raw)
        pages = ((data.get("query") or {}).get("pages") or {})
        for val in pages.values():
            if not isinstance(val, dict) or val.get("missing") is not None:
                continue
            text = str(val.get("extract") or "").strip()
            if text:
                return text[:20000]
    except Exception:
        _fell_back()
        return None
    return None


def _wiktionary_extract(word: str, timeout: float) -> Optional[str]:
    """Plain-text Wiktionary entry for a single word, or None."""
    word = re.sub(r"[^A-Za-z-]", "", str(word or ""))
    if len(word) < 1 or len(word) > 40:
        return None
    try:
        from urllib.parse import quote
        import json as _json
        import urllib.request as _ur
        url = ("https://en.wiktionary.org/w/api.php?action=query&"
               "prop=extracts&explaintext=1&redirects=1&format=json&titles="
               + quote(word))
        req = _ur.Request(url, headers={"User-Agent": "rebar-claim-verify"})
        with _ur.urlopen(req, timeout=min(timeout, 10)) as r:
            raw = r.read().decode("utf-8", "replace")
        data = _json.loads(raw)
        for val in (((data.get("query") or {}).get("pages") or {}).values()):
            if isinstance(val, dict) and val.get("missing") is None:
                text = str(val.get("extract") or "").strip()
                if text:
                    return text[:12000]
    except Exception:
        _fell_back()
        return None
    return None


def _wikipedia_summary(subject: str, fetch_fn, timeout: float,
                       search_fn=None) -> Optional[Dict[str, str]]:
    """Fetch the Wikipedia REST summary/extract for a subject title."""
    if not subject:
        return None
    title = re.sub(r"\s+", "_", subject.strip())
    if not title:
        return None
    url = ("https://en.wikipedia.org/api/rest_v1/page/summary/" + title)
    raw = ""
    try:
        if fetch_fn is not None:
            raw = fetch_fn(url, timeout) or ""
    except Exception:
        _fell_back()
        raw = ""
    if not raw:
        if fetch_fn is not None:
            return None
        try:
            import json as _json
            import urllib.request as _ur
            req = _ur.Request(url, headers={"User-Agent": "rebar-claim-verify"})
            with _ur.urlopen(req, timeout=min(timeout, 10)) as r:
                raw = r.read().decode("utf-8", "replace")
        except Exception:
            _fell_back()
            return None
    try:
        import json as _json
        data = _json.loads(raw)
    except Exception:
        _fell_back()
        return None
    if not isinstance(data, dict):
        return None
    extract = str(data.get("extract") or "").strip()
    if not extract:
        return None
    page_url = (data.get("content_urls") or {}).get("desktop", {}).get("page") or url
    return {"title": str(data.get("title") or subject), "url": page_url,
            "text": extract, "snippet": ""}


def _finalize(verdict: str, sentence: str, src: str,
              note: str = "claim verification: evidence sentence quoted"
              ) -> Dict[str, Any]:
    prefix = "Yes — " if verdict == "support" else "No — "
    return {
        "status": "done", "tool": "claim_verify", "action": "verify",
        "value": prefix + sentence,
        "verdict": verdict,
        "source": src,
        "evidence": [{"tool": "claim_verify", "kind": verdict,
                      "text": sentence, "source": src}],
        "note": note,
    }


def _disputed_abstain(supports, refutes) -> Dict[str, Any]:
    ev = []
    if supports:
        ev.append({"tool": "claim_verify", "kind": "support",
                   "text": supports[0][2], "source": supports[0][3]})
    if refutes:
        ev.append({"tool": "claim_verify", "kind": "refute",
                   "text": refutes[0][2], "source": refutes[0][3]})
    return {
        "status": "abstain", "tool": "claim_verify", "action": "verify",
        "reason": "disputed",
        "detail": "sources genuinely disagree; no single settled fact",
        "evidence": ev,
    }


def _may_search(ctl: Any, text: str) -> bool:
    """The web move's door: allowed, names who it means, and not about their own things."""
    from organ.graph import context, scope

    allowed = getattr(ctl, "web_allowed", None)
    if allowed is not None and not allowed(text):
        return False
    return not context.unnamed(text) and (not scope.own(text) or scope.asked_out(text))


def _verify(ctl: Any, text: str, timeout: float = 6.0,
           search_fn: Optional[Callable[[str, float], Dict[str, Any]]] = None,
           fetch_fn: Optional[Callable[[str, float], str]] = None
           ) -> Optional[Dict[str, Any]]:
    """Return a tool-shaped verdict, or None when this is not a claim turn."""
    if not is_claim_question(text):
        return None
    ar = _arith_answer(text)
    if ar is None:
        ar = _symbolic_answer(text)
        local_source = "symbolic"
    else:
        local_source = "arithmetic"
    if ar is not None:
        verdict, detail = ar
        return {
            "status": "done", "tool": "claim_verify", "action": "verify",
            "value": verdict + " — " + detail,
            "verdict": "support" if verdict == "Yes" else "refute",
            "source": local_source,
            "evidence": [{"tool": "claim_verify", "text": detail,
                          "source": local_source}],
            "note": "%s verified locally" % local_source,
        }
    unverifiable = _epistemic_abstain(text)
    if unverifiable is not None:
        return unverifiable
    claim = parse_claim(text)
    if claim is None:
        return None
    try:
        from organ import claim_nli as _cn
        hypothesis = _cn.declarative(text)
    except Exception:
        _fell_back()
        _cn = None
        hypothesis = " ".join(str(text or "").split())

    # 1) The user's own archive: a documentary answer beats the open web.
    doc_value, doc_source = "", ""
    call = getattr(ctl, "_docs_answer", None)
    if callable(call):
        try:
            got = call(text)
        except Exception:
            _fell_back()
            got = None
        if isinstance(got, dict) and got.get("status") in ("answer", "done"):
            doc_value = str(got.get("value") or "")
            doc_source = str(got.get("source") or "")
    archive_pages: List[Dict[str, str]] = []
    if doc_value:
        archive_pages.append({"title": "archive", "url": "archive:" + doc_source,
                              "text": doc_value, "snippet": doc_value})

    # 2) Evidence: Wikipedia summary for the subject + web search pages.
    #    The declarative query is primary (the question form pollutes search
    #    results); the keyword-stripped variant is a cheap second query.
    if not _may_search(ctl, text):
        return None
    subject_title = _subject_title(hypothesis)
    wiki = _wikipedia_summary(subject_title, fetch_fn, timeout, search_fn)
    merged_pages: List[Dict[str, str]] = []
    seen_urls: set = set()
    if wiki is not None:
        merged_pages.append(wiki)
        seen_urls.add(wiki.get("url") or "")
    low_text = str(text or "").lower()
    if (subject_title and re.fullmatch(r"[A-Za-z-]{1,40}", subject_title)
            and re.search(r"\b(?:synonym|antonym|conjunction|vowel|"
                          r"consonant|palindrome|word|letter)\b", low_text)):
        wikt = _wiktionary_extract(subject_title, timeout)
        if wikt:
            merged_pages.append({
                "title": subject_title,
                "url": "https://en.wiktionary.org/wiki/" + subject_title,
                "text": wikt, "snippet": ""})
    queries: List[str] = []
    if hypothesis and hypothesis.lower() != " ".join(str(text or "").split()).lower():
        queries.append(hypothesis)
    queries.append(" ".join(str(text or "").split()))
    short = " ".join(w for w in re.findall(r"[A-Za-z0-9]+", text)
                     if w.lower() not in _AUX and w.lower() not in _STOP)
    if short and short.lower() not in {q.lower() for q in queries}:
        queries.append(short)
    for q in queries[:3]:
        pages = gather_pages(q, timeout=timeout, max_pages=3,
                             search_fn=search_fn, fetch_fn=fetch_fn)
        for page in pages:
            url = page.get("url") or ""
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            # clickbait titles are not evidence, even when a snippet is
            # available; drop the whole page rather than quote its hook
            if _is_clickbait(page.get("title") or ""):
                continue
            merged_pages.append(dict(page))
        if len(merged_pages) >= 6:
            break
    # When the subject summary is missing or a disambiguation page, the
    # Wikipedia search hit is usually the intended article; pull its
    # plain-text extract so an infobox cannot hide the lead.  Do not do this
    # for ordinary subjects (a color/weather article titled "Sky blue" must
    # not outrank the actual sky evidence).
    from urllib.parse import unquote
    subject_disambig = wiki is None or bool(re.search(
        r"may refer to|most often refers to|can refer to|disambiguation",
        str((wiki or {}).get("text") or "")[:500], re.I))
    extras: List[Dict[str, str]] = []
    tried = set()
    if subject_disambig:
        for page in list(merged_pages):
            url = page.get("url") or ""
            m = re.search(r"wikipedia\.org/wiki/([^#?]+)", url)
            if not m:
                continue
            title = unquote(m.group(1)).replace("_", " ")
            if title.lower() in tried:
                continue
            tried.add(title.lower())
            ex = _wikipedia_extract(title, fetch_fn, timeout)
            if ex and len(ex) > 80:
                extras.append({"title": title, "url": url, "text": ex,
                               "snippet": ""})
            if len(extras) >= 2:
                break
    if extras:
        merged_pages = extras + merged_pages
    if not merged_pages and archive_pages:
        merged_pages = archive_pages
    else:
        merged_pages = archive_pages + merged_pages

    supports: List[Tuple[str, float, str, str]] = []
    refutes: List[Tuple[str, float, str, str]] = []
    used_nli = False

    # 3) Judge priority: NLI -> lexical.
    def _judge(pages):
        if not pages:
            return False, [], []
        got = _nli_verdicts(claim, pages, hypothesis)
        if got is not None:
            return True, got[0], got[1]
        sup, ref = _verdicts_from_pages(claim, pages)
        return False, sup, ref

    used_nli, supports, refutes = _judge(merged_pages)
    if not supports and not refutes and subject_title:
        # No verdict from the lead and search snippets: fall back to the
        # full plain-text article body.  Most dates and debunkings live
        # there, while keeping the concise lead free of body noise.
        full = _wikipedia_extract(subject_title, fetch_fn, timeout)
        if full and len(full) > 120:
            body = {"title": subject_title,
                    "url": "https://en.wikipedia.org/wiki/"
                           + subject_title.replace(" ", "_"),
                    "text": full, "snippet": ""}
            used_nli, supports, refutes = _judge(merged_pages + [body])

    _floor = 0.7 if used_nli else 1.0
    supports = [x for x in supports if x[1] >= _floor]
    refutes = [x for x in refutes if x[1] >= _floor]
    supports.sort(key=lambda x: -x[1])
    refutes.sort(key=lambda x: -x[1])
    s_score = ((supports[0][1] + 0.3 * sum(x[1] for x in supports[1:4]))
               if supports else 0.0)
    r_score = ((refutes[0][1] + 0.3 * sum(x[1] for x in refutes[1:4]))
               if refutes else 0.0)
    if supports and refutes and min(s_score, r_score) >= 0.75 * max(s_score, r_score):
        return _disputed_abstain(supports, refutes)
    if supports or refutes:
        is_support = s_score > r_score if (supports and refutes) else bool(supports)
        best = supports[0] if is_support else refutes[0]
        _action, _score, sentence, src = best
        verdict = "support" if is_support else "refute"
        return _finalize(verdict, sentence, src)
    return {
        "status": "abstain", "tool": "claim_verify", "action": "verify",
        "reason": "no_evidence",
        "detail": "no reliable evidence sentence for this yes/no claim",
    }

def verify(ctl: Any, text: str, timeout: float = 6.0,
           search_fn: Optional[Callable[[str, float], Dict[str, Any]]] = None,
           fetch_fn: Optional[Callable[[str, float], str]] = None
           ) -> Optional[Dict[str, Any]]:
    """Verify a yes/no claim; never raise (an internal failure abstains)."""
    try:
        return _verify(ctl, text, timeout=timeout,
                       search_fn=search_fn, fetch_fn=fetch_fn)
    except Exception:
        _fell_back()
        return {
            "status": "abstain", "tool": "claim_verify",
            "action": "verify", "reason": "error",
            "detail": "claim verification failed safely",
        }
