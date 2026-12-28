"""Deterministic relevance gate: should this request reach a tool at all?

The gate answers one question before a tool call is made or kept: does the
request ask for something one of the *offered* tools can do?  It reads only
the request text and the tool menu (names, descriptions, declared parameters,
actions and verbs) - never a gold label, a checker state or the benchmark
category the turn came from.

Why a gate and not a classifier over the tool head
--------------------------------------------------
The two failure directions are measured separately and they are not
symmetric.  On the official BFCL v3 run the planner calls when it should not
(irrelevance) far more often than it stays silent when it should call
(relevance), and the no-call set is 50x larger than the call set.  A single
threshold therefore cannot be optimal for both: keeping a call costs a wrong
call in a no-call turn, dropping one costs a missing call in a call turn.
The gate exposes one calibrated score and three entry points with explicit
margins:

``decide``
    the balanced reading: should a call be made, and to which tool.
``veto``
    strict: keep an already planned call only when the gate is positive
    about *that* tool and the call's required values are grounded.  Used
    where a call is the expensive error.
``propose``
    lenient: name the best tool and bind only values the request states,
    when the request is actionable but the planner produced nothing.  Used
    where silence is the expensive error.

The margins are policy, not evidence: they are constants in this file and
the same score feeds all three.

Evidence
--------
For one tool the gate reads its contract as a weighted document:

* name terms (the object words carry the identity, generic operation verbs
  such as get/calculate/find carry none),
* the description,
* each declared parameter's name, anchor and description, plus enum values.

Terms are IDF-weighted over the live menu, so a word every tool shares
counts little and a word only this tool declares counts much.  The score
combines name coverage, description coverage, required-parameter coverage,
how much of the request the tool explains at all, and verb compatibility.
A small contrast table (in/out, internal/external, boiling/freezing, ...)
catches requests that name the opposite operation.

Uncertainty is honest: no tool above the margin means ``should_call`` is
False with ``why == "no_tool"``; an actionable request with a tool but an
unfillable required slot says ``missing_required``; a request that is not a
request at all (code to write, a description to read) says ``no_action``.
Nothing is invented: ``propose`` binds a value only from a span the request
states or a declared default.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

# --------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------

#: Function words carry no contract evidence.
STOP = frozenset(
    """a an the and or but if then else of for to in on at by with from into
    over under about as is are was were be been being am do does did doing
    have has had having will would shall should can could may might must
    not no yes i you he she it we they me him her us them my your his its our
    their this that these those there here what which who whom whose when
    where why how please tell show give me some any each per than also just
    very more most much many such own same so up out off again further once
    because while during before after above below between both few other
    only too don now s t""".split())

_WORD = re.compile(r"[a-z0-9]+")


def _words(text):
    """Split camelCase, snake_case, dots and digits into lower-case words."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(text or ""))
    text = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return [w for w in re.split(r"[^A-Za-z0-9]+", text.lower()) if w]


def _has_vowel(s):
    return any(c in "aeiou" for c in s)


def _stem(w):
    """Compact Porter-style suffix folding (deliberately not exact)."""
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("es") and len(w) > 4 and _has_vowel(w[:-2]):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")) and len(w) > 3:
        w = w[:-1]
    for suf in ("ingly", "edly", "ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[:-len(suf)]
            if _has_vowel(base):
                w = base
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif len(w) >= 3 and w[-1] == w[-2] and w[-1] not in "lsz":
                    w = w[:-1]
            break
    for _ in range(3):
        for suf, rep in (
                ("ational", "ate"), ("ization", "ize"), ("fulness", "ful"),
                ("iveness", "ive"), ("ousness", "ous"), ("biliti", "ble"),
                ("tional", "tion"), ("entli", "ent"), ("ation", "ate"),
                ("alism", "al"), ("aliti", "al"), ("ousli", "ous"),
                ("iviti", "ive"), ("izer", "ize"), ("ator", "ate"),
                ("alli", "al"), ("ity", "it"), ("ment", ""), ("ness", ""),
                ("ance", ""), ("ence", ""), ("able", ""), ("ible", ""),
                ("ally", "al"), ("er", ""), ("ic", ""), ("ly", "")):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[:-len(suf)] + rep
                break
        else:
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def terms(text):
    """Content stems of a text, first-seen order, deduplicated."""
    out, seen = [], set()
    for w in _words(text):
        if len(w) < 2 or w in STOP:
            continue
        s = _stem(w)
        if len(s) < 2 or s in STOP or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


#: Generic operation verbs: they say a call happened, not which tool.
GENERIC_OPS = frozenset(terms("""
get find search calculate compute create make add update delete remove set
list show tell give retrieve send book buy order play run execute process
generate analyze convert determine check perform predict estimate measure
return obtain fetch provide query ask answer call use help want need like
identify solve render
"""))

#: Verb families: what a request asks the tool to *do*.
_FAMILY = {
    "read": frozenset("""get find search list show tell retrieve query check
        fetch obtain return predict estimate measure calculate compute analyze
        convert determine inspect look""".split()),
    "write": frozenset("""create make add update delete remove set send submit
        book buy reserve order post put patch cancel schedule""".split()),
    "auth": frozenset("login logout authenticate sign register".split()),
    "act": frozenset("""play run execute process generate render solve start
        stop open close""".split()),
}

#: Opposite operations.  A tool that declares one side while the request
#: asks for the other is a conflict, not weak evidence.
_CONTRAST = tuple((_stem(a), _stem(b)) for a, b in (
    ("in", "out"), ("internal", "external"), ("boiling", "freezing"),
    ("buy", "sell"), ("create", "delete"), ("add", "remove"),
    ("get", "set"), ("open", "close"), ("start", "stop"),
    ("include", "exclude"), ("before", "after"), ("login", "logout"),
    ("import", "export"), ("encode", "decode"), ("encrypt", "decrypt"),
    ("min", "max"), ("ascending", "descending"),
))

#: Number words the request may use where a schema wants a number.
_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}

_MONTHS = ("january february march april may june july august september "
           "october november december").split()

_NUM_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
#: Quoted spans.  The ASCII apostrophe is deliberately not a quote: it is
#: far more often a contraction ("don't") than a delimiter, and reading
#: "t" out of "don't" is an invented value.
_QUOTED_RE = re.compile(r"[\"`\u201c]([^\"`\u201c\u201d\n]{1,120})[\"`\u201d]")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_URL_RE = re.compile(r"https?://[^\s)\]>]+|\b[\w-]+(?:\.[\w-]+)+/[\w./?=&%-]*")
_DATE_RE = re.compile(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b|"
                      r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b")

#: Request shape.
_IMPERATIVE = frozenset("""
add book buy calculate call cancel check close compute create delete determine
disable download enable estimate execute fetch filter find generate get give
go grep help install list load log login logout make move open order play plot
post print process provide pull push query read release remove rename render
reserve reset retrieve return run save schedule search send set show sort
start stop submit summarize tell toggle track transfer turn update upload
validate view watch write
""".split())
_REQUEST_CUE = re.compile(
    r"\b(?:can|could|would|will) you\b|\bplease\b|\b(?:i|we)\s*(?:'d|would)?\s*"
    r"(?:like|want|need|am looking|'m looking)\b|\bhelp me\b|\blet me\b|"
    r"\bwhat(?:'s| is| are)\b|\bhow (?:many|much|do|can|should)\b|"
    r"\bwhich\b|\bwho\b|\bwhen\b|\bwhere\b|\bdo you\b|\bis there\b|"
    r"\bare there\b|\bany\b", re.I)
#: A request to write code or an explanation, not to run a tool.
_CODE_RE = re.compile(
    r"\b(?:write|create|make|generate|implement|give me|build|design)\b"
    r"[^.;!?]{0,60}\b(?:code|script|function|program|class|snippet|regex|"
    r"algorithm|query)\b|\bpython\b[^.;!?]{0,30}\b(?:code|script|function)\b|"
    r"\bhow (?:do|can|would|should) (?:i|you|we)\b[^.;!?]{0,40}\b(?:write|"
    r"implement|create|build)\b", re.I)
#: Declarative prose: an API description, a role prompt, a pasted article.
_PROSE_RE = re.compile(
    r"\b(?:is designed to|provides access to|can be used to|is expected to|"
    r"you are (?:a|an|expected)|your task is|designed to interpret)\b", re.I)


@dataclass(frozen=True)
class _Tool:
    """One offered tool, read only through its declared contract."""
    name: str
    name_terms: tuple
    object_terms: tuple
    desc_terms: tuple
    param_terms: tuple
    doc_terms: frozenset
    required: tuple              # ((param, decl), ...)
    props: dict                  # param -> decl
    actions: tuple
    verbs: frozenset


def _tool_view(name, entry):
    spec = entry[0] if isinstance(entry, tuple) else entry
    spec = spec or {}
    params = spec.get("parameters") or {}
    props = params.get("properties") or {}
    required = []
    for p in params.get("required") or ():
        p = str(p)
        required.append((p, props.get(p) or {}))
    name_terms = tuple(terms(str(name).replace(".", " ")))
    object_terms = tuple(t for t in name_terms if t not in GENERIC_OPS)
    desc_terms = tuple(terms(spec.get("description") or ""))
    param_terms = []
    for p, decl in props.items():
        param_terms.extend(terms(str(p).replace("_", " ")))
        if isinstance(decl, dict):
            param_terms.extend(terms(decl.get("description") or ""))
            for e in decl.get("enum") or ():
                param_terms.extend(terms(str(e)))
    verbs = set()
    for vs in (spec.get("verbs") or {}).values():
        for v in vs or ():
            verbs.update(terms(str(v)))
    actions = tuple(str(a) for a in (spec.get("actions") or ()))
    doc = set(name_terms) | set(desc_terms) | set(param_terms)
    for a in actions:
        doc.update(terms(a))
    doc.update(verbs)
    return _Tool(
        name=str(name), name_terms=name_terms, object_terms=object_terms,
        desc_terms=desc_terms, param_terms=tuple(param_terms),
        doc_terms=frozenset(doc), required=tuple(required), props=dict(props),
        actions=actions, verbs=frozenset(verbs))


@dataclass(frozen=True)
class GateDecision:
    """One gate reading.  ``why`` is a fixed reason code, never prose."""
    should_call: bool
    tool: str | None
    confidence: float
    why: str


@dataclass(frozen=True)
class CallVerdict:
    """One planned call judged: keep it, or drop it for a named reason."""
    tool: str | None
    keep: bool
    why: str


try:
    from .policy_config import value as _policy_value
except ImportError:  # flat import path (script/test)
    from policy_config import value as _policy_value

#: Configured gate margins (configs/runtime_policy.json; provenance records
#: the BFCL-derived calibration).  Neutral fallbacks keep the gate closed.
VETO_MARGIN = float(_policy_value("relevance_gate", "veto_margin", 1.0))
RESCUE_MARGIN = float(_policy_value("relevance_gate", "rescue_margin", 1.0))
RESCUE_QUERY_COVERAGE = float(
    _policy_value("relevance_gate", "rescue_query_coverage", 1.0))


class RelevanceGate:
    """Score the request against the offered menu and decide.

    ``specs`` maps a tool name to either a spec dict or the
    ``(spec, arg_map, dropped)`` triple the BFCL adapter builds; only the
    spec is read.  ``state`` is accepted for a stateful caller but nothing
    in this gate reads it - the decision is a pure function of text and
    menu, so it is reproducible and testable in isolation.
    """

    def __init__(self, specs, state=None):
        self.state = state
        self.tools = {name: _tool_view(name, entry)
                      for name, entry in (specs or {}).items()}
        df = {}
        for tool in self.tools.values():
            for term in tool.doc_terms:
                df[term] = df.get(term, 0) + 1
        self.n = max(1, len(self.tools))
        # An unseen term is only slightly heavier than the rarest seen one:
        # a one-tool menu must not make every real match look worthless.
        self.idf = {t: math.log(1.0 + self.n / (1.0 + d))
                    for t, d in df.items()}
        self.unseen = math.log(1.0 + self.n)

    # -- evidence ---------------------------------------------------------
    def _weight(self, term):
        return self.idf.get(term, self.unseen)

    def _coverage(self, want, have):
        want = [w for w in want]
        if not want:
            return 1.0
        total = sum(self._weight(w) for w in want)
        if total <= 0:
            return 1.0
        return sum(self._weight(w) for w in want if w in have) / total

    def _contrasts(self, query_terms, tool):
        """Opposite-operation words: the tool declares one, the request the other."""
        hits = []
        have = set(query_terms)
        for a, b in _CONTRAST:
            if a in tool.doc_terms and b in have and a not in have:
                hits.append(a + "/" + b)
            elif b in tool.doc_terms and a in have and b not in have:
                hits.append(b + "/" + a)
        return hits

    def evidence(self, query):
        """Ranked ``[(tool, score, parts)]`` for one request; parts is a dict."""
        qterms = terms(query)
        qset = set(qterms)
        ranked = []
        for name, tool in self.tools.items():
            name_cov = self._coverage(tool.object_terms or tool.name_terms,
                                      qset)
            desc_cov = self._coverage(tool.desc_terms, qset)
            req_terms = []
            for p, decl in tool.required:
                req_terms.extend(terms(p.replace("_", " ")))
                if isinstance(decl, dict):
                    req_terms.extend(terms(decl.get("description") or ""))
            param_cov = self._coverage(req_terms, qset)
            query_cov = self._coverage(qterms, tool.doc_terms)
            family = _families(qset)
            tool_family = _families(tool.verbs | set(tool.name_terms))
            verb = 1.0 if (family & tool_family) else 0.0
            conflicts = self._contrasts(qset, tool)
            score = (0.40 * name_cov + 0.15 * desc_cov + 0.10 * param_cov
                     + 0.25 * query_cov + 0.10 * verb
                     )
            ranked.append((name, round(score, 6), {
                "name": round(name_cov, 3), "desc": round(desc_cov, 3),
                "param": round(param_cov, 3), "query": round(query_cov, 3),
                "verb": verb, "conflict": tuple(conflicts)}))
        ranked.sort(key=lambda r: (-r[1], r[0]))
        return ranked

    # -- shape ------------------------------------------------------------
    @staticmethod
    def _shape(query):
        """(is_request, is_code, is_prose) for one request text."""
        text = str(query or "")
        first = (_words(text) or [""])[0]
        is_code = bool(_CODE_RE.search(text))
        is_prose = bool(_PROSE_RE.search(text))
        is_request = bool(first in _IMPERATIVE or _REQUEST_CUE.search(text))
        return is_request, is_code, is_prose

    # -- decision ---------------------------------------------------------
    def decide(self, query, margin=None):
        """The balanced reading: call the best tool, or abstain with a reason."""
        margin = VETO_MARGIN if margin is None else margin
        is_request, is_code, is_prose = self._shape(query)
        if is_code:
            return GateDecision(False, None, 0.0, "no_action")
        ranked = self.evidence(query)
        if not ranked:
            return GateDecision(False, None, 0.0, "no_tool")
        name, score, parts = ranked[0]
        # An opposite operation is a conflict even when the conflicted tool
        # is not the top scorer: the request asked for the other direction.
        conflicted = [(n, s) for n, s, p in ranked if p["conflict"]]
        if parts["conflict"] or (
                conflicted and conflicted[0][1] >= margin):
            hit = name if parts["conflict"] else conflicted[0][0]
            return GateDecision(False, hit, 0.0, "action_not_allowed")
        if not is_request:
            return GateDecision(False, name, round(min(1.0, max(0.0, score)), 3),
                                "no_action" if is_prose else "no_tool")
        if score < margin:
            return GateDecision(False, name, round(min(1.0, max(0.0, score)), 3),
                                "no_tool")
        return GateDecision(True, name, round(min(1.0, max(0.0, score)), 3),
                            "safe")

    # -- call level -------------------------------------------------------
    def veto(self, query, calls):
        """Strict: keep only calls the gate is positive about and grounded.

        Returns ``(kept, verdicts)``; ``verdicts`` has one entry per input
        call in order, so a caller can report exactly what was dropped and
        why.
        """
        decision = self.decide(query, margin=VETO_MARGIN)
        kept, verdicts = [], []
        for call in calls or ():
            if not isinstance(call, dict) or len(call) != 1:
                verdicts.append(CallVerdict(None, False, "malformed"))
                continue
            tool, args = next(iter(call.items()))
            why = self._veto_reason(query, decision, tool, args)
            verdicts.append(CallVerdict(tool, why == "", why))
            if why == "":
                kept.append(call)
        return kept, verdicts

    def _veto_reason(self, query, decision, tool, args):
        view = self.tools.get(tool)
        if view is None:
            return "no_tool"
        if not decision.should_call or decision.tool != tool:
            return "no_tool" if decision.why == "no_tool" else decision.why
        for param, decl in view.required:
            if param not in (args or {}):
                return "missing_required"
            if not grounded(args.get(param), query, decl):
                return "ungrounded_value"
        return ""

    # -- proposal ---------------------------------------------------------
    def propose(self, query):
        """Lenient: the best tool with only grounded values, or None.

        A proposed call is never a guess of a value: each argument is either
        a span the request states, a declared enum member the request names
        or a declared default.  Missing required arguments stay missing -
        the proposal is evidence, not a fabricated call.
        """
        is_request, is_code, _prose = self._shape(query)
        if is_code or not is_request:
            return None
        ranked = self.evidence(query)
        if not ranked:
            return None
        name, score, parts = ranked[0]
        if parts["conflict"] or score < RESCUE_MARGIN:
            return None
        if parts["query"] < RESCUE_QUERY_COVERAGE and parts["name"] < 0.5:
            return None
        tool = self.tools[name]
        args = binder(query, tool)
        return {name: args} if args else None


def _families(word_set):
    out = set()
    for fam, members in _FAMILY.items():
        if word_set & members:
            out.add(fam)
    return out


# --------------------------------------------------------------------------
# grounding and binding
# --------------------------------------------------------------------------
def _numbers(text):
    """Every number the text states, digits and words."""
    out = set()
    for m in _NUM_RE.finditer(str(text or "")):
        out.add(m.group(0))
        try:
            out.add(str(int(float(m.group(0)))))
            out.add(str(float(m.group(0))))
        except ValueError:
            pass
    for w in _words(text):
        if w in _NUM_WORDS:
            out.add(str(_NUM_WORDS[w]))
    return out


def _date_grounded(value, query):
    """Whether a date-like value is stated by the request (None if not a date).

    A canonical date may be grounded by its written form ("2023-05-06") or by
    the month name plus day number the request uses ("May 6th 2023").
    """
    text = str(value)
    m = _DATE_RE.search(text)
    if not m:
        return None
    if m.group(1):
        y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
    else:
        mo, d = int(m.group(4)), int(m.group(5))
    low = (query or "").lower()
    if text in (query or ""):
        return True
    if not 1 <= mo <= 12 or _MONTHS[mo - 1] not in low:
        return False
    return str(d) in _numbers(query) or _ordinal(d) in low


def _ordinal(n):
    if 10 <= n % 100 <= 20:
        suf = "th"
    else:
        suf = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return "%d%s" % (n, suf)


def grounded(value, query, decl=None):
    """Whether a call value is stated by the request (or is a declared default).

    ``None``/booleans/empty containers carry no claim and are grounded.  A
    number must appear in the request; a string must share most of its
    content with it; a container is grounded when every element is.  A
    declared default equal to the value is grounded by the schema itself.
    """
    decl = decl or {}
    if value is None or value is True or value is False or value == [] \
            or value == {} or value == "":
        return True
    if "default" in decl and value == decl["default"]:
        return True
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value) in _numbers(query) or (
            str(int(value)) if float(value).is_integer() else str(value)
        ) in _numbers(query)
    if isinstance(value, (list, tuple)):
        return all(grounded(v, query, decl.get("items") or {}) for v in value)
    if isinstance(value, dict):
        nested = (decl.get("properties") or {})
        return all(grounded(v, query, nested.get(k) or {})
                   for k, v in value.items())
    text = str(value)
    date = _date_grounded(text, query)
    if date is not None:
        return date
    if _EMAIL_RE.fullmatch(text) or _URL_RE.fullmatch(text):
        return text in (query or "")
    vt = terms(text)
    if not vt:
        return True
    qset = set(terms(query))
    hit = sum(1 for t in vt if t in qset)
    return hit / len(vt) >= 0.5


def _spans(query):
    """Values the request literally states, with a rough type per span."""
    text = str(query or "")
    out = []
    for m in _QUOTED_RE.finditer(text):
        out.append(("string", m.group(1).strip(), m.start()))
    for m in _EMAIL_RE.finditer(text):
        out.append(("string", m.group(0), m.start()))
    for m in _URL_RE.finditer(text):
        out.append(("string", m.group(0), m.start()))
    for m in _DATE_RE.finditer(text):
        out.append(("string", m.group(0), m.start()))
    for m in _NUM_RE.finditer(text):
        out.append(("number", m.group(0), m.start()))
    for w in _words(text):
        if w in _NUM_WORDS:
            out.append(("number", str(_NUM_WORDS[w]), text.lower().find(w)))
    return out


def binder(query, tool):
    """Bind declared parameters from spans the request states.

    Only literal evidence is used, in priority order per parameter: an enum
    member named by the request, a quoted/URL/email/date/number span whose
    type fits the declaration, then a declared default.  A parameter with no
    evidence is omitted rather than guessed.
    """
    spans = _spans(query)
    used = set()
    qterms = set(terms(query))
    args = {}
    for param, decl in tool.props.items():
        decl = decl if isinstance(decl, dict) else {}
        ptype = str(decl.get("type") or "").lower()
        enum = [str(e) for e in (decl.get("enum") or ())]
        if enum:
            hit = [e for e in enum if terms(e) and
                   all(t in qterms for t in terms(e))]
            if len(hit) == 1:
                args[param] = hit[0]
                continue
        if ptype in ("integer", "number", "float"):
            nums = [s for s in spans if s[0] == "number" and s[2] not in used]
            if nums:
                pick = nums[0][1] if len(nums) == 1 else _pick_number(
                    query, param, [n[1] for n in nums])
                chosen = next(s for s in nums if s[1] == pick)
                used.add(chosen[2])
                args[param] = chosen[1]
                continue
        if ptype == "boolean":
            low = (query or "").lower()
            if re.search(r"\b(?:yes|true|enable|include|with)\b", low):
                args[param] = True
            elif re.search(r"\b(?:no|false|disable|exclude|without)\b", low):
                args[param] = False
            elif "default" in decl:
                args[param] = decl["default"]
            continue
        quoted = [s for s in spans if s[0] == "string" and s[2] not in used]
        if quoted and ptype in ("string", "array", "object", "dict", ""):
            anchor = param.replace("_", " ").lower()
            pos = (query or "").lower().find(anchor)
            chosen = min(quoted, key=lambda s: abs(s[2] - pos)) \
                if pos >= 0 else quoted[0]
            used.add(chosen[2])
            args[param] = chosen[1]
            continue
        if "default" in decl and ptype not in ("array", "object", "dict"):
            args[param] = decl["default"]
    return args


def _pick_number(query, param, nums):
    """The number nearest the parameter's own word in the request."""
    low = (query or "").lower()
    anchor = param.replace("_", " ")
    pos = low.find(anchor)
    if pos < 0:
        return nums[0]
    best, best_d = nums[0], None
    for n in nums:
        p = low.find(n)
        if p < 0:
            continue
        d = abs(p - pos)
        if best_d is None or d < best_d:
            best, best_d = n, d
    return best
