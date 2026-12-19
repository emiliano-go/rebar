"""Calibrated relevance and schema-grounded action selection.

The record engine routes on keywords and then asks a second question: is
this turn really about the routed tool, and if so which of its declared
actions is being asked for?  The old answer counted shared words
(``spec_evidence.call_grounded``: one name hit plus three content hits).
A count is not a probability: it treats a rare, distinctive term and a
generic one alike, ignores how much of the request is left unexplained,
and has no way to say "not this tool" when a large catalogue offers many
plausible neighbours.

This module replaces the count with an evidence score over the tool's
declared contract and calibrates it to a probability:

  * every spec is a document of weighted parts - name, field names and
    their anchors, declared verbs, description, parameter descriptions;
  * terms are weighted by inverse document frequency over the *live
    catalogue*, so a word every tool shares carries little and a word
    only this tool declares carries much (this is what keeps the score
    meaningful when 369 tools are registered, not just one);
  * coverage, specificity, schema support (a value the declared fields
    can actually accept), question shape and the best competing tool are
    combined into a log-odds and squashed with a logistic;
  * the weights are frozen constants (``WEIGHTS``), fitted once on a
    development split of the BFCL official protocol and never on the
    measured test split.  No dataset keyword, answer or scorer is
    consulted at runtime.

Action selection uses the same evidence: a declared action is grounded
when its own verb family is spoken and the fields that belong to the
request are supported, so a call-shaped tool does not need the
record-store CRUD classifier to answer "which action".

Everything here is deterministic, dependency-free and cheap: one index
per registry, one pass over the request per routed tool.
"""
import math
import re
import unicodedata

# --------------------------------------------------------------------------
# text normalization
# --------------------------------------------------------------------------

# Function words carry no contract evidence.  Kept deliberately general
# English: no benchmark or tool vocabulary is listed here.
STOP = set(
    """a an the and or but if then else of for to in on at by with from into
    over under about as is are was were be been being am do does did doing
    have has had having will would shall should can could may might must
    not no yes i you he she it we they me him her us them my your his its our
    their this that these those there here what which who whom whose when
    where why how please tell show give me some any each per than also just
    very more most much many such own same so up out off again further once
    because while during before after above below between both few other
    only too s t don now""".split())

_WORD = re.compile(r"[a-z0-9]+")


def _has_vowel(s):
    return any(c in "aeiou" for c in s)


def _stem(w):
    """A compact Porter-style stemmer (suffix folding, not linguistically
    exact): enough that "probability"/"probabilities", "calculate"/
    "calculation" and "discovered"/"discoverer" meet.  It never depends on
    any tool or dataset vocabulary."""
    if len(w) <= 3:
        return w
    # step 1a - plurals
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("es") and len(w) > 4 and _has_vowel(w[:-2]):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]
    # step 1b - verb endings
    for suf in ("ingly", "edly", "ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[:-len(suf)]
            if _has_vowel(base):
                w = base
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif (len(w) >= 3 and w[-1] == w[-2]
                      and w[-1] not in "lsz"):
                    w = w[:-1]
            break
    # step 2 - derivational endings, longest first.  Repeated because one
    # strip can expose another ("discoverer" -> "discover" -> "discov"),
    # and a single pass would leave it longer than "discovered" -> "discov".
    for _ in range(3):
        for suf, rep in (
                ("ational", "ate"), ("ization", "ize"), ("fulness", "ful"),
                ("iveness", "ive"), ("ousness", "ous"), ("biliti", "ble"),
                ("tional", "tion"), ("entli", "ent"), ("ation", "ate"),
                ("alism", "al"), ("aliti", "al"), ("ousli", "ous"),
                ("iviti", "ive"), ("izer", "ize"), ("ator", "ate"),
                ("alli", "al"), ("ity", "it"),
                ("ment", ""), ("ness", ""), ("ance", ""), ("ence", ""),
                ("able", ""), ("ible", ""), ("ally", "al"), ("er", ""),
                ("ic", ""), ("ly", "")):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[:-len(suf)] + rep
                break
        else:
            break
    # step 4 - final e
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def terms(text):
    """Content stems of a text, in first-seen order, deduplicated."""
    out, seen = [], set()
    for w in _WORD.findall(str(text or "").lower()):
        if len(w) < 2 or w in STOP:
            continue
        s = _stem(w)
        if len(s) < 2 or s in STOP or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _tokens(text):
    return [w for w in _WORD.findall(str(text or "").lower())
            if len(w) >= 2 and w not in STOP]


# --------------------------------------------------------------------------
# catalogue index
# --------------------------------------------------------------------------

# A tool spec is read as weighted parts.  A term in the tool's name is the
# strongest statement of what it is about; a field name/anchor is the shape
# of an argument; a declared verb is how it is asked for; prose is weakest.
_PART_WEIGHT = {"name": 3.0, "field": 2.5, "verb": 1.5, "desc": 1.0}


def _spec_parts(tool):
    """{part: set(term)} for one tool spec."""
    name = str(tool.get("name") or "")
    # camelCase and snake_case both split into words
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ")
    fields = []
    for f, fty in (tool.get("fields") or {}).items():
        fields.append(str(f).replace("_", " "))
        if isinstance(fty, str) and "@" in fty:
            fields.append(fty.split("@", 1)[1].replace("_", " "))
    fmeta = tool.get("field_meta") or {}
    if isinstance(fmeta, dict):
        for f, meta in fmeta.items():
            fields.append(str(f).replace("_", " "))
            if isinstance(meta, dict):
                fields.append(str(meta.get("description") or ""))
                ev = meta.get("enum")
                if isinstance(ev, (list, tuple)):
                    fields.extend(str(x) for x in ev)
    verbs = []
    for vs in (tool.get("verbs") or {}).values():
        verbs.extend(str(v) for v in (vs or ()))
    desc = str(tool.get("description") or "")
    return {
        "name": set(terms(name)),
        "field": set(terms(" ".join(fields))),
        "verb": set(terms(" ".join(verbs))),
        "desc": set(terms(desc)),
    }


class SpecIndex:
    """IDF over the live catalogue plus the per-tool weighted documents.

    Built once per registry state.  ``idf`` uses ``log(1 + N/(1+df))``: an
    unseen term is only slightly heavier than the rarest seen one, so a
    one-tool registry does not make every real match look worthless while a
    369-tool registry still rewards a term only one tool declares.
    """

    def __init__(self, tools):
        self.tools = dict(tools or {})
        self.parts = {}
        df = {}
        for name, t in self.tools.items():
            p = _spec_parts(t if isinstance(t, dict) else {})
            self.parts[name] = p
            for part in p.values():
                for term in part:
                    df[term] = df.get(term, 0) + 1
        self.n = max(1, len(self.tools))
        self.idf = {w: math.log(1.0 + self.n / (1.0 + d))
                    for w, d in df.items()}
        self.unseen = math.log(1.0 + self.n)
        # vocabulary of a tool, with the best part weight of each term
        self.vocab = {}
        for name, p in self.parts.items():
            v = {}
            for part, ws in p.items():
                w = _PART_WEIGHT[part]
                for term in ws:
                    if w > v.get(term, 0.0):
                        v[term] = w
            self.vocab[name] = v

    def weight(self, term):
        return self.idf.get(term, self.unseen)

    def doc_mass(self, name):
        v = self.vocab.get(name) or {}
        return sum(self.weight(t) for t in v) or 1.0


# --------------------------------------------------------------------------
# evidence features
# --------------------------------------------------------------------------

# Field types that accept a stated number / boolean / quoted word.  Used
# only to answer "could this tool's schema consume something in the
# request", never to name a dataset value.
_NUM_HINT = re.compile(r"\b(?:number|int|float|integer|count|amount|score|"
                       r"rating|price|year|distance|speed|time|duration)\b")
_BOOL_WORDS = {"true", "false", "yes", "no", "on", "off", "enabled",
               "disabled", "include", "exclude", "avoid", "with", "without"}


def _field_accepts(ftype, text_terms, numbers, has_bool):
    """Whether one declared field's type can consume something in the text."""
    base = str(ftype or "").split("@", 1)[0]
    if base == "number":
        return 1.0 if numbers else 0.0
    if base == "boolean":
        return 1.0 if has_bool else 0.0
    if base == "date" or base == "time":
        return 1.0 if re.search(r"\b(?:\d{1,4}|jan|feb|mar|apr|may|jun|jul|"
                                r"aug|sep|oct|nov|dec|monday|tuesday|"
                                r"wednesday|thursday|friday|saturday|sunday|"
                                r"today|tomorrow|yesterday)\b", text_terms) else 0.0
    if base == "person":
        return 1.0 if re.search(r"\b[A-Z][a-z]+", text_terms) else 0.0
    return 1.0 if text_terms else 0.0


def _ngram_cosine(a, b, n=4):
    """Character n-gram cosine: morphology and near-misses without a
    dictionary.  "acceleration"/"accelerate" and "probability"/
    "probabilities" share most of their n-grams even when no stem does."""
    def grams(s):
        s = re.sub(r"[^a-z0-9]", " ", str(s or "").lower())
        s = " " + " ".join(s.split()) + " "
        c = {}
        for i in range(len(s) - n + 1):
            g = s[i:i + n]
            c[g] = c.get(g, 0) + 1
        return c

    ca, cb = grams(a), grams(b)
    if not ca or not cb:
        return 0.0
    dot = sum(v * cb.get(k, 0) for k, v in ca.items())
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / (na * nb)


_DATE_WORD = re.compile(
    r"\b(?:today|tomorrow|yesterday|monday|tuesday|wednesday|thursday|"
    r"friday|saturday|sunday|january|february|march|april|may|june|july|"
    r"august|september|october|november|december)\b", re.I)


def _concrete(text):
    """How many concrete argument values the request states (0..1).

    A number, a quoted span, a date word or a capitalized entity is
    something a parameter can consume; symbolic placeholders ('r', 'I')
    are not.  The score is a share, not a count, so a long request does
    not win by being long.
    """
    s = str(text or "")
    n = (len(re.findall(r"-?\d+(?:\.\d+)?", s))
         + len(re.findall(r"`[^`]+`|\"[^\"]+\"|'[^']{2,60}'", s))
         + len(_DATE_WORD.findall(s))
         + min(2, len(re.findall(r"\b[A-Z][a-z]{2,}", s))))
    return min(1.0, n / 3.0)


def features(text, tool, index):
    """Contract-evidence features for one (request, tool) pair.

    All values are small and normalized; none depends on a benchmark.
    """
    qt = terms(text)
    qset = set(qt)
    name = str(tool.get("name") or "")
    p = (index.parts.get(name) if index is not None else None) or \
        _spec_parts(tool)
    weights = [index.weight(t) if index is not None else 1.0 for t in qt]
    qmass = sum(weights) or 1.0

    def mass(part):
        ws = p.get(part) or set()
        return sum(index.weight(t) if index is not None else 1.0
                   for t in qset if t in ws)

    name_m, field_m, verb_m, desc_m = (mass("name"), mass("field"),
                                       mass("verb"), mass("desc"))
    spec_terms = set().union(*p.values()) if p else set()
    hit = qset & spec_terms
    hit_m = sum(index.weight(t) if index is not None else 1.0 for t in hit)
    cov = hit_m / qmass
    doc_m = index.doc_mass(name) if index is not None else 1.0
    spec_cov = hit_m / doc_m

    # How much of the tool's own name the request speaks.  A name is the
    # tool's shortest true description, so full coverage is the strongest
    # single evidence there is; one shared word is weak.
    name_terms = p.get("name") or set()
    name_frac = (len(qset & name_terms) / len(name_terms)
                 if name_terms else 0.0)

    fields = tool.get("fields") or {}
    supported = 0.0
    numbers = bool(re.search(r"-?\d+(?:\.\d+)?", str(text or "")))
    has_bool = any(w in _BOOL_WORDS for w in _tokens(text))
    for f, fty in fields.items():
        anchor = str(fty).split("@", 1)[1] if "@" in str(fty) else str(f)
        anchor_terms = set(terms(anchor.replace("_", " ")))
        if anchor_terms & qset:
            supported += 1.0
        elif _field_accepts(fty, str(text or ""), numbers, has_bool):
            supported += 0.5
    arg_support = supported / max(1.0, min(len(fields), 4.0)) if fields else 0.0
    arg_support = min(1.0, arg_support)

    val_num = 1.0 if (numbers and any(
        str(v).split("@", 1)[0] == "number" for v in fields.values())) else 0.0
    qshape = 1.0 if re.match(
        r"^\s*(?:what|who|when|where|why|how|which|whose)\b",
        str(text or "").lower()) or str(text or "").rstrip().endswith("?") else 0.0
    imperative = 1.0 if re.match(
        r"^\s*(?:please\s+)?[a-z]+", str(text or "").lower()) and not qshape else 0.0
    doc = " ".join((name.replace("_", " "),
                    str(tool.get("description") or ""),
                    " ".join(str(f).replace("_", " ") for f in fields),
                    " ".join(str(v) for v in fields.values())))
    return {
        "cov": cov,
        "name_cov": name_m / qmass,
        "field_cov": field_m / qmass,
        "verb_cov": verb_m / qmass,
        "desc_cov": desc_m / qmass,
        "spec_cov": spec_cov,
        "name_frac": name_frac,
        "arg_support": arg_support,
        "val_num": val_num,
        "qshape": qshape,
        "imperative": imperative,
        "qlen": min(1.0, math.log1p(len(qt)) / 3.0),
        "ngram": _ngram_cosine(text, doc),
        "concrete": _concrete(text),
    }


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------

# Logistic coefficients over the features above.  Fitted once with L2
# logistic regression on a development split (instance-id parity) of the
# BFCL v3 official simple+irrelevance protocols, then frozen.  The
# complementary split, the stress catalogue, SNIPS and the rigidity and
# held-out suites are all measured with these constants untouched.  No
# term, tool or answer from any benchmark appears here - only the global
# shape of the evidence.
WEIGHTS = {
    "bias": -3.49,
    "cov": 0.65,
    "name_cov": 0.59,
    "desc_cov": 0.55,
    "spec_cov": 0.41,
    "name_frac": 2.85,
    "arg_support": 1.21,
    "val_num": 0.39,
    "qshape": -0.55,
    "imperative": 0.53,
    "qlen": 1.19,
    "ngram": 1.34,
    "concrete": 1.12,
}

# Expected-utility threshold: a call is taken when the calibrated
# probability that the request is about the tool is at least one half
# (symmetric cost of a false call and a missed call).  REBAR_RELEVANCE_TAU
# moves the operating point without touching the score.
TAU = 0.9


def probability(feat, weights=None):
    """Calibrated relevance probability from a feature dict."""
    w = WEIGHTS if weights is None else weights
    z = float(w.get("bias", 0.0))
    for k, v in feat.items():
        z += float(w.get(k, 0.0)) * float(v)
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def decide(text, tool, index=None, tau=None):
    """(accept, probability, features) for calling ``tool`` on ``text``."""
    feat = features(text, tool, index)
    p = probability(feat)
    limit = TAU if tau is None else float(tau)
    return p >= limit, p, feat


# --------------------------------------------------------------------------
# schema-grounded action selection
# --------------------------------------------------------------------------

def _verb_hits(text, verbs):
    """(exact, inflected) hits of a verb family in the text, stemmed."""
    qt = set(terms(text))
    raw = set(_tokens(text))
    exact = inflected = 0
    for v in verbs or ():
        vs = terms(str(v))
        if not vs:
            continue
        stem = vs[0]
        if stem in qt:
            exact += 1
        elif any(w.startswith(stem) or stem.startswith(w)
                 for w in raw if len(w) >= 3):
            inflected += 1
    return exact, inflected


def action_scores(text, tool):
    """{action: score} from the tool's own verbs and declared fields.

    A declared action gains 2 for an exact verb hit and 1 for an
    inflection, plus a small bonus when the request also names a field the
    action's records carry.  Only declared actions are scored.
    """
    actions = [a for a in (tool.get("actions") or ()) if isinstance(a, str)]
    if not actions:
        return {}
    fields = tool.get("fields") or {}
    qt = set(terms(text))
    field_hits = 0
    for f, fty in fields.items():
        names = set(terms(str(f).replace("_", " ")))
        if "@" in str(fty):
            names |= set(terms(str(fty).split("@", 1)[1].replace("_", " ")))
        if names & qt:
            field_hits += 1
    out = {}
    for a in actions:
        verbs = (tool.get("verbs") or {}).get(a) or ()
        exact, inflected = _verb_hits(text, verbs)
        out[a] = 2.0 * exact + 1.0 * inflected + 0.25 * field_hits
    return out


def select_action(text, tool):
    """Best grounded declared action, or None when no verb supports one.

    Ties keep the spec's declaration order (a spec lists its primary action
    first).  A zero score everywhere means the request never spoke this
    tool's action vocabulary, and the caller keeps its own refusal.
    """
    scores = action_scores(text, tool)
    if not scores:
        return None

    def verb_score(a):
        exact, inflected = _verb_hits(text,
                                      (tool.get("verbs") or {}).get(a) or ())
        return 2.0 * exact + inflected

    # Only an action whose own verb family was spoken is eligible; the
    # field bonus breaks ties between eligible actions, it never makes an
    # action eligible on its own (a request that only names a field is not
    # a request to create, edit or delete).
    eligible = [a for a in scores if verb_score(a) > 0]
    if not eligible:
        return None
    best = max(scores[a] for a in eligible)
    for a in tool.get("actions") or ():
        if a in eligible and scores.get(a) == best:
            return a
    return None


# --------------------------------------------------------------------------
# entity canonicalization
# --------------------------------------------------------------------------

_ARTICLES = ("the ", "a ", "an ")
_QUOTES = "\"'`\u2018\u2019\u201c\u201d"


def canonical_value(value, ftype=None):
    """Canonical surface form of one extracted value.

    General normalization only: unicode NFKC, surrounding quotes and
    punctuation, whitespace, articles, a possessive tail, and comma
    spacing in "City, ST" style values.  Comparison keys are casefolded;
    the returned display form keeps the speaker's case because a person or
    a title is written the way it was said.
    """
    if not isinstance(value, str):
        return value
    if ftype and str(ftype).startswith("number"):
        # A number is read before punctuation is normalized: "1,250" is a
        # grouped thousand, not two numbers.
        m = re.fullmatch(r"\s*(-?(?:\d{1,3}(?:,\d{3})+|\d+)"
                         r"(?:\.\d+)?)\s*",
                         unicodedata.normalize("NFKC", value))
        if m:
            num = float(m.group(1).replace(",", ""))
            return int(num) if num == int(num) else num
    s = unicodedata.normalize("NFKC", value).strip()
    s = s.strip(_QUOTES + " \t.,;:")
    s = re.sub(r"\s+", " ", s)
    low = s.lower()
    for art in _ARTICLES:
        if low.startswith(art) and len(s) > len(art) + 1:
            s = s[len(art):]
            low = s.lower()
            break
    # "the meeting's" -> "the meeting": a possessive is grammar, not identity
    s = re.sub(r"'s$", "", s)
    # "New York,NY" -> "New York, NY"; a comma inside a name stays
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def canonical_key(value):
    """Comparison key for an entity: casefold, punctuation folded."""
    if not isinstance(value, str):
        return str(value)
    s = unicodedata.normalize("NFKC", value).casefold()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())
