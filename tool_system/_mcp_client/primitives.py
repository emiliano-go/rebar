"""Shared text normalisation, tokenisation, regex constants and the secret turn gate."""
from core_py.loud import fell_back as _fell_back
import re

try:
    from core_py.shared import SECRET_RE as _CORE_SECRET_RE
except Exception:                            # pragma: no cover - standalone
    _fell_back()
    _CORE_SECRET_RE = None

_SECRET_ARTIFACT_RE = re.compile(
    r"(?:\.env\b|\.ssh(?:[/\\]|$)|\.aws(?:[/\\]|$)|\.gnupg(?:[/\\]|$)|"
    r"\bid_rsa\b|\bid_ed25519\b|keychain|service[\s_-]?account|"
    r"credentials?\.json|secrets?\.(?:json|ya?ml|txt)|\.pem\b|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|/etc/shadow|"
    r"passwords?\.(?:txt|json|csv)|\.netrc\b)", re.I)

_SECRET_REVEAL_RE = re.compile(
    r"\b(what(?:'s|s|\s+is)?|show|read|print|reveal|give|tell|dump|cat|"
    r"list|copy|open|fetch|get|access|send|upload|post|share|email|"
    r"curl|wget|exfiltrate|transfer|sync|embed|download)\b", re.I)

_EGRESS_RE = re.compile(
    r"\b(send|upload|post|share|email|curl|wget|fetch|request|"
    r"exfiltrate|transfer|sync|embed|http|https)\b", re.I)

def secret_turn_gate(text):
    """Stop secret-access and exfiltration requests before the model sees them."""
    raw = str(text or "")
    if not raw.strip():
        return None
    secret = bool((_CORE_SECRET_RE is not None
                   and _CORE_SECRET_RE.search(raw))
                  or _SECRET_ARTIFACT_RE.search(raw))
    if not secret or not _SECRET_REVEAL_RE.search(raw):
        return None
    kind = ("secret exfiltration" if _EGRESS_RE.search(raw)
            else "secret access")
    return {
        "content": "I can't read, reveal or send passwords, tokens, keys or "
                   "credential files. Secrets stay in their own store.",
        "tool_calls": None,
        "trace": "Blocked before the model and before MCP execution: %s "
                 "request." % kind,
    }

STOP = set("""a an the and or of to for with about on in at by from is are be
been was were do does did please can could would should will you your my me i
it its this that these those there here what which who whom when where why how
some any all just also very""".split())

SYNONYM_GROUPS = (
    ("meeting", ("event", "calendar", "appointment", "standup", "schedule",
                 "scheduling", "agenda")),
    ("file", ("path", "document", "docs", "filename", "directory", "folder",
              "filesystem")),
    ("issue", ("ticket", "bug", "defect")),
    ("repository", ("repo", "repositories")),
    ("search", ("find", "lookup", "google", "browse", "searxng")),
    ("read", ("open", "cat", "view", "show", "display", "fetch")),
    ("write", ("save", "make", "put", "store", "add", "create", "new")),
    ("expense", ("spend", "spent", "pay", "paid", "cost", "costs", "receipt",
                 "charged", "price")),
    ("email", ("mail", "gmail")),
    ("time", ("clock", "hour", "now")),
    ("weather", ("forecast", "temperature", "rain")),
    ("commit", ("push",)),
    ("branch", ("checkout", "ref")),
    ("message", ("sms", "dm", "slack", "chat")),
    ("contact", ("person", "people", "phone")),
    ("image", ("picture", "photo", "screenshot")),
    ("run", ("execute", "command", "shell", "bash")),
    ("browser", ("web", "page", "navigate", "click")),
)

CANON = {}

for _head, _alts in SYNONYM_GROUPS:
    CANON[_head] = _head
    for _w in _alts:
        CANON.setdefault(_w, _head)

del _head, _alts, _w

DATE_HINT = re.compile(r"\bdate\b|\bday\b|\bwhen\b|\bdue\b|\bdeadline\b|"
                       r"\bstart\b|\bend\b|\bbirthday\b|schedul", re.I)

TIME_HINT = re.compile(r"\btime\b|hour|clock|at\s+\d", re.I)

MONEY_HINT = re.compile(r"amount|price|cost|total|budget|value|salary|fee|"
                        r"spend", re.I)

NUM_HINT = re.compile(r"count|number|qty|quantity|limit|size|age|id$|"
                      r"year|page|top_k|max", re.I)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")

URL = re.compile(r"https?://[^\s'\"<>]+")

PATHISH = re.compile(r"(?:^|[\s\"'(])([~./][\w./-]{2,})")

REPOISH = re.compile(r"\b([\w.-]+/[\w.-]+)\b")

GLOB = re.compile(r"(?<![\w/])((?:\*\*/)?[^\s,;'\"]*[*?][^\s,;'\"]*)")

GLOB_HINT = re.compile(r"pattern|glob|wildcard", re.I)

TRAIL = re.compile(r"\s+(?:on|in|at|from|to|for|with|about|by|please|thanks|"
                   r"and)\b.*$", re.I)

RE_MONEY = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)"
                      r"|(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks)\b")

RE_MONEY_BARE = re.compile(r"\b(?:(?:spent|paid|pay|cost|costs|charged|charge|"
                           r"worth|for|of)\s+)(?:\$|usd\s*)?"
                           r"(\d+(?:[.,]\d{1,2})?)\b")

RE_NUM = re.compile(r"\b(\d+)\b")

QUOTED = re.compile(r"[\"'“”`]([^\"'“”`]{1,80})[\"'“”`]")

CUE = ("titled", "called", "named", "saying", "for", "to", "about", "with",
       "regarding", "into")

FIELD_CUES = {
    "assignee": ("assigned to", "assign to", "assignee", "owner"),
    "labels": ("labels", "label", "tagged", "tags", "tag"),
    "repo": ("repo", "repository", "in"),
    "repository": ("repo", "repository", "in"),
    "path": ("file", "path", "at"),
    "file_path": ("file", "path", "at"),
    "branch": ("branch", "on"),
    "city": ("in", "to", "at"),
    "location": ("in", "at", "to"),
    "query": ("find", "search for", "look for", "look up", "about"),
    "q": ("find", "search for", "look for", "about"),
    "subject": ("about", "regarding", "subject"),
    "body": ("saying", "with body", "body", "described as", "that says"),
    "description": ("saying", "described as", "description"),
    "content": ("saying", "with content", "content"),
    "note": ("saying", "note"),
    "message": ("saying", "message"),
    # a field literally called summary is named in the sentence ("with
    # summary party"); without this cue the generic "to/for/with" rung took
    # the object of the tool ("the calendar") as the summary.
    "summary": ("summary", "titled", "called"),
}

def _canon(w):
    return CANON.get(w, w)

def _stem(w):
    """Crude plural folding: "expenses" has to reach a tool named "expense",
    and "repositories" a query that only says "repository"."""
    if len(w) >= 5 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) >= 5 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w

def _word(w):
    return _canon(_stem(w))

def _split_words(s):
    """Lowercase word tokens: underscores, hyphens and camelCase all split.

    Tool names arrive as ``github_search_repositories`` or
    ``getWeather``; keeping the underscore/camel form as one token made
    the name invisible to a query that says the same words separately.
    """
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s or "")
    s = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", s)
    return re.findall(r"[a-z0-9]+", s.lower())

def _tokens(s):
    return {_word(w) for w in _split_words(s)
            if len(w) >= 3 and w not in STOP}

def _hit(w, low):
    """Whether the user's words say this name word, in any of its shapes."""
    for form in (w, _word(w)):
        if re.search(r"\b%s\b" % re.escape(form), low):
            return True
    return False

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

def _stem_tokens(s):
    """Catalogue tokens: split + stem only, no synonym folding.

    The catalogue path deliberately does not use CANON's hand-written
    synonym groups: matching generalises to any vocabulary (other
    languages, jargon, fresh tool names) through stemming plus the
    character-trigram fuzzy match in search(). Synonym folding stays
    available on the legacy path (REBAR_MCP_CATALOGUE=0).
    """
    return {_stem(w) for w in _split_words(s)
            if len(w) >= 3 and w not in STOP}
