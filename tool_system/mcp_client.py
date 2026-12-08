"""Harness-provided MCP tools, consumed the way a model consumes them.

The harness sends an OpenAI `tools` array with every turn. Until now the organ
read only the user's text and dropped that array, so no harness tool was
reachable by construction. This module turns the array into one of three
outcomes and nothing else:

  * a `tool_calls` entry naming a shortlisted function, whose every argument
    appears verbatim in the user's own words;
  * a plain answer, when the turn is a tool result coming back;
  * nothing at all, which leaves the turn to the record tools and the web.

Nothing here executes a tool, and nothing invents a value. An argument that
cannot be found in the user's text is left out, and a call missing a required
argument is refused rather than guessed. That is the same rule the record
tools already obey, applied to a catalogue the organ did not write.

Off unless REBAR_MCP_TOOLS is set, because a 3M router over a hundred foreign
functions is a different product from the one that ships today.
"""
import hashlib
import json
import re

STOP = set("""a an the and or of to for with about on in at by from is are be
been was were do does did please can could would should will you your my me i
it its this that these those there here what which who whom when where why how
some any all just also very""".split())

# property-name or description hints that pick an extractor
DATE_HINT = re.compile(r"date|day|when|due|deadline|start|end|birthday|"
                       r"schedul", re.I)
TIME_HINT = re.compile(r"\btime\b|hour|clock|at\s+\d", re.I)
MONEY_HINT = re.compile(r"amount|price|cost|total|budget|value|salary|fee|"
                        r"spend", re.I)
NUM_HINT = re.compile(r"count|number|qty|quantity|limit|size|age|id$|"
                      r"year|page|top_k|max", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL = re.compile(r"https?://[^\s'\"<>]+")
# a path is not a url: "/etc/hosts" and "./notes.md" are what people say
PATHISH = re.compile(r"(?:^|[\s\"'(])([~./][\w./-]{2,})")
# where a stated title stops being the title
TRAIL = re.compile(r"\s+(?:on|in|at|from|to|for|with|about|by|please|thanks|"
                   r"and)\b.*$", re.I)
# local copies of the organ's two numeric patterns: importing tool_ctl would
# pull the model stack into the request path for a regex
RE_MONEY = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)|"
                      r"(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks)\b")
RE_MONEY_BARE = re.compile(r"\b(?:(?:spent|paid|pay|cost|costs|charged|charge|"
                           r"worth|for|of)\s+)(?:\$|usd\s*)?"
                           r"(\d+(?:[.,]\d{1,2})?)\b")
RE_NUM = re.compile(r"\b(\d+)\b")
QUOTED = re.compile(r"[\"'“”]([^\"'“”]{1,80})[\"'“”]")
CUE = ("titled", "called", "named", "saying", "for", "to", "about", "with",
       "regarding", "into")


def _tokens(s):
    return {w for w in re.findall(r"[a-z0-9_]+", (s or "").lower())
            if len(w) >= 3 and w not in STOP}


def _fn(tool):
    """The function body of an OpenAI tool entry, or None if it is not one."""
    if not isinstance(tool, dict):
        return None
    f = tool.get("function") if tool.get("type") == "function" else tool
    if not isinstance(f, dict) or not isinstance(f.get("name"), str):
        return None
    if not f["name"]:
        return None
    return f


def shortlist(text, tools, k=5):
    """The few offered functions this turn could plausibly mean.

    Lexical only, and deliberately conservative: a function that shares no word
    with the request is not a candidate, so an unrecognised request yields an
    empty shortlist and the organ abstains instead of calling something wild.
    """
    want = _tokens(text)
    if not want:
        return []
    scored = []
    for t in tools or []:
        f = _fn(t)
        if f is None:
            continue
        have = _tokens(f.get("name")) | _tokens(f.get("description"))
        overlap = want & have
        if not overlap:
            continue
        scored.append((sum(len(w) for w in overlap), f["name"], f))
    scored.sort(key=lambda r: (-r[0], r[1]))
    return [f for _, _, f in scored[:k]]


def _score(f, text, low):
    """Keyword evidence for one function, mirroring tool_ctl.route's weights.

    Same formula the record tools are ranked with - length-weighted, name hits
    doubled - so a harness function competes on the organ's own terms.
    """
    n = 0.0
    name_words = [w for w in re.findall(r"[a-z0-9]+", f["name"].lower())
                  if len(w) >= 3 and w not in STOP]
    for w in name_words:
        if re.search(r"\b%s\b" % re.escape(w), low):
            n += 2.0 * len(w)
    desc = _tokens(f.get("description"))
    for w in desc:
        if re.search(r"\b%s\b" % re.escape(w), low):
            n += 1.0 * len(w)
    return n


def _phrase(text, hint=""):
    """A contiguous span of the user's own words, for a plain string argument.

    Contiguous on purpose: the value has to be something the user actually
    said, not a sentence assembled out of their vocabulary.
    """
    m = QUOTED.search(text)
    if m:
        return m.group(1).strip()
    if re.search(r"path|file|dir|folder", hint, re.I):
        m = PATHISH.search(text)
        if m:
            return m.group(1).rstrip(".,;:")
    for c in CUE:
        m = re.search(r"\b%s\s+([^,.;!?]{2,70})" % c, text, re.I)
        if m:
            span = m.group(1).strip()
            return (TRAIL.sub("", span).strip() or span)
    return None


def _bool(text, ps):
    low = text.lower()
    if re.search(r"\b(no|false|not|don'?t|never)\b", low):
        return False
    if re.search(r"\b(yes|true|always|do)\b", low):
        return True
    return ps.get("default") if isinstance(ps.get("default"), bool) else None


def _money(text):
    """A figure the words actually state: marked, spent, or plainly given."""
    m = RE_MONEY.search(text)
    if m is not None:
        return m.group(1) or m.group(2)
    m = RE_MONEY_BARE.search(text)
    if m is not None:
        return m.group(1).replace(",", ".")
    return None


def extract(ctl, text, f):
    """Schema-typed arguments, every one a substring of what the user said.

    Returns (args, missing). When a required argument cannot be found, the
    caller must refuse: a call with a guessed subject is worse than no call.
    """
    params = f.get("parameters") or {}
    props = params.get("properties") or {}
    required = params.get("required") or []
    args = {}
    for name, ps in props.items():
        if not isinstance(ps, dict):
            ps = {}
        typ = ps.get("type") or "string"
        hint = "%s %s" % (name, ps.get("description") or "")
        val = None
        derived = False
        enum = ps.get("enum")
        if isinstance(enum, list) and enum:
            low = text.lower()
            for e in enum:
                if isinstance(e, str) and re.search(
                        r"\b%s\b" % re.escape(e.lower()), low):
                    val = e
                    break
        if val is None and typ in ("number", "integer"):
            raw = _money(text) if MONEY_HINT.search(hint) else None
            if raw is None:
                m = RE_NUM.search(text)
                raw = m.group(1) if m is not None else None
            if raw is not None:
                val = float(raw) if ("." in raw or typ == "number") else int(raw)
        if val is None and typ == "boolean":
            val = _bool(text, ps)
        if val is None and typ == "string":
            if EMAIL.search(text) and re.search(r"mail|address", hint, re.I):
                val = EMAIL.search(text).group(0)
            elif URL.search(text) and re.search(
                    r"url|link|href|site|page", hint, re.I):
                val = URL.search(text).group(0)
            elif DATE_HINT.search(hint):
                val = ctl.ex_date(text)
                derived = val is not None
            elif TIME_HINT.search(hint):
                val = ctl.ex_time(text)
                derived = val is not None
            elif MONEY_HINT.search(hint):
                val = _money(text)
                derived = val is not None
            elif NUM_HINT.search(hint):
                m = RE_NUM.search(text)
                val = m.group(1) if m is not None else None
                derived = val is not None
            elif name in required or (
                    re.search(r"\b%s\b" % re.escape(name.replace("_", " ")),
                              text, re.I)
                    and re.search(r"title|name|summar|label|subject|body|"
                                  r"content|message|query|text|note|desc",
                                  hint, re.I)):
                # a free-text field takes the user's own phrase. Anything else
                # that is not required is left absent, so a title is never
                # copied into the body and an unparsed time is never the title.
                val = _phrase(text, hint)
        if val is None or val == "":
            continue
        if isinstance(val, str) and not derived:
            # the doctrine: an argument the user never said is not an argument.
            # a canonical date or time is exempt because it is the organ's own
            # reading of a span the user did say - the copy gate's exemption
            if val.lower() not in text.lower():
                continue
        args[name] = val
    missing = [r for r in required if r not in args]
    return args, missing


def _last_tool_message(messages):
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "tool":
            return m
        if isinstance(m, dict) and m.get("role") == "user":
            return None
    return None


def _summarise(msg):
    body = str(msg.get("content") or "").strip()
    if not body:
        return "The tool came back empty."
    head = body if len(body) <= 500 else body[:500].rstrip() + " ..."
    return head


def turn(ctl, text, tools, messages):
    """Decide one turn over the harness's own tool list.

    Returns None to leave the turn to the record tools, or a dict with
    `content`, `tool_calls` and `trace`.
    """
    back = _last_tool_message(messages)
    if back is not None:
        # a tool result is evidence to report, never a request to route again;
        # without this the organ would re-decide the same user text forever
        return {"content": _summarise(back), "tool_calls": None,
                "trace": "A tool result came back, so this turn reports it "
                         "instead of deciding again."}
    text = (text or "").strip()
    if not text or not tools:
        return None
    cands = shortlist(text, tools)
    if not cands:
        return None
    low = text.lower()
    ranked = sorted(((_score(f, text, low), f["name"], f) for f in cands),
                    key=lambda r: (-r[0], r[1]))
    ranked = [r for r in ranked if r[0] > 0]
    if not ranked:
        return None
    top = ranked[0][0]
    best = [r for r in ranked if r[0] == top]
    if len(best) > 1:
        return {"content": "", "tool_calls": None,
                "trace": "Two offered tools scored the same (%s); abstained "
                         "rather than pick one." % ", ".join(r[1] for r in best)}
    f = ranked[0][2]
    args, missing = extract(ctl, text, f)
    if missing:
        return {"content": "", "tool_calls": None,
                "trace": "%s was the best match but %s could not be found in "
                         "your words; refused rather than guessed."
                         % (f["name"], ", ".join(missing))}
    # a stable id: hash() is salted per process, so the same turn would carry a
    # different id on the next request and the harness could not match results
    digest = hashlib.sha1(("%s:%s" % (f["name"], text)).encode("utf-8")).hexdigest()
    call = {"id": "call_rebar_%s" % digest[:12],
            "type": "function",
            "function": {"name": f["name"],
                         "arguments": json.dumps(args, ensure_ascii=False)}}
    return {"content": "",
            "tool_calls": [call],
            "trace": "Offered %d harness tools; %s won the shortlist and every "
                     "argument came from your words." % (len(tools), f["name"])}
