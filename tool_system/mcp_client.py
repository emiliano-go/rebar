"""Harness-provided MCP tools, consumed the way a model consumes them.

The harness sends an OpenAI `tools` array with every turn. Until now the model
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
tools already obey, applied to a catalogue the model did not write.

Off unless REBAR_MCP_TOOLS is set, because a 3M router over a hundred foreign
functions is a different product from the one that ships today.

The routing here is the doorman's: word evidence over the offered descriptions,
never the intent decoder. The decoder is trained on the record tools'
canonical sentences, and pointing it at an arbitrary catalogue is the BFCL
exercise, which measured 24.1% action accuracy. This module makes that
catalogue reachable; it does not make the decoder better at it.
"""
import fnmatch
import hashlib
import json
import math
import os
import re
import sys
import threading
import unicodedata

try:
    from core_py.shared import SECRET_RE as _CORE_SECRET_RE
except Exception:                            # pragma: no cover - standalone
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

# Words a person uses and a tool description does not, and the other way round.
# Both sides of a comparison are folded to one canonical word, so "schedule a
# meeting" reaches a function whose description only ever says "event".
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

# property-name or description hints that pick an extractor. Word-bounded:
# "Starting directory for the search" is a path hint, not a date, and an
# unanchored `start` used to send it to the date extractor.
DATE_HINT = re.compile(r"\bdate\b|\bday\b|\bwhen\b|\bdue\b|\bdeadline\b|"
                       r"\bstart\b|\bend\b|\bbirthday\b|schedul", re.I)
TIME_HINT = re.compile(r"\btime\b|hour|clock|at\s+\d", re.I)
MONEY_HINT = re.compile(r"amount|price|cost|total|budget|value|salary|fee|"
                        r"spend", re.I)
NUM_HINT = re.compile(r"count|number|qty|quantity|limit|size|age|id$|"
                      r"year|page|top_k|max", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
URL = re.compile(r"https?://[^\s'\"<>]+")
# a path is not a url: "/etc/hosts" and "./notes.md" are what people say
PATHISH = re.compile(r"(?:^|[\s\"'(])([~./][\w./-]{2,})")
# owner/repo is a shape, not a phrase
REPOISH = re.compile(r"\b([\w.-]+/[\w.-]+)\b")
# a glob the person actually typed: `*.py`, `**/*.log`, `src/*`
GLOB = re.compile(r"(?<![\w/])((?:\*\*/)?[^\s,;'\"]*[*?][^\s,;'\"]*)")
# arguments whose value is a pattern rather than a path or a phrase
GLOB_HINT = re.compile(r"pattern|glob|wildcard", re.I)
# where a stated title stops being the title
TRAIL = re.compile(r"\s+(?:on|in|at|from|to|for|with|about|by|please|thanks|"
                   r"and)\b.*$", re.I)
# local copies of the model's two numeric patterns: importing tool_ctl would
# pull the model stack into the request path for a regex
RE_MONEY = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)"
                      r"|(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks)\b")
RE_MONEY_BARE = re.compile(r"\b(?:(?:spent|paid|pay|cost|costs|charged|charge|"
                           r"worth|for|of)\s+)(?:\$|usd\s*)?"
                           r"(\d+(?:[.,]\d{1,2})?)\b")
RE_NUM = re.compile(r"\b(\d+)\b")
QUOTED = re.compile(r"[\"'“”]([^\"'“”]{1,80})[\"'“”]")
CUE = ("titled", "called", "named", "saying", "for", "to", "about", "with",
       "regarding", "into")

# What people say when they mean one particular argument. Ordered: the first
# cue that yields a span wins, so the specific wordings come before "for".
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


# A function whose name says it reads is the only kind offered when no
# allowlist is configured: reading is what a chat turn usually needs and the
# only shape that cannot change anything. Anything else - a writer, a runner,
# a shell - has to be named in `mcp_allow` before the model may reach it.
READ_ONLY_WORDS = {"read", "list", "search", "find", "get", "show", "stat",
                   "info", "status", "describe", "lookup", "query", "fetch",
                   "view", "output", "log",
                   # Pure operations observed on real servers: they return a
                   # computed or listed value and change nothing outside the
                   # call (git_diff, convert_time, echo, counting helpers).
                   # "diff" also names the verb of a comparison, never a write.
                   "diff", "convert", "echo", "compare", "count",
                   "calculate", "compute", "estimate",
                   # The sequential-thinking server's one tool: a thought
                   # buffer with no external effect, spelled as one token.
                   "sequentialthinking"}

#: Credentials and secret stores are never offered by the default read-only
#: screen, even when the name starts with `get` or `read`.
SENSITIVE_WORDS = {"secret", "secrets", "credential", "credentials",
                   "password", "passwords", "token", "tokens", "apikey",
                   "api_key", "private_key"}

#: Lookalike letters a server could use to spell a screened verb with text the
#: English vocabulary does not recognise. NFKC already folds fullwidth and
#: mathematical forms; this covers the Cyrillic and Greek letters that render
#: as Latin ones.
_CONFUSABLES = str.maketrans({
    "а": "a", "в": "b", "е": "e", "к": "k", "м": "m", "н": "h", "о": "o",
    "р": "p", "с": "c", "т": "t", "у": "y", "х": "x", "ѕ": "s", "і": "i",
    "ј": "j", "ԁ": "d", "һ": "h", "ӏ": "l", "ɡ": "g", "ı": "i", "ℓ": "l",
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "ν": "v",
    "ο": "o", "ρ": "p", "σ": "o", "τ": "t", "υ": "u", "χ": "x", "ω": "w",
})


def _screen_text(text):
    """Metadata as the vocabulary sees it: one normalised ASCII-ish line.

    A server writes its own name and description, so it can hide a verb behind
    a fullwidth letter, a zero-width joiner, a combining mark or a Cyrillic
    lookalike. NFKC folds compatibility forms, format and combining characters
    are dropped, and the common confusables become Latin before words split.
    """
    value = unicodedata.normalize("NFKD", str(text or "")).lower()
    value = "".join(ch for ch in value
                    if unicodedata.category(ch) not in ("Mn", "Cf"))
    return unicodedata.normalize("NFKC", value).translate(_CONFUSABLES)


def _word_set(text):
    """Normalised words from a name/description, including simple plurals.

    MCP authors write "writes" and "submits"; matching only the literal
    singular let those descriptions look harmless. The vocabulary is small
    and fixed, so strip a trailing plural only when the singular is a word
    we actually screen on.
    """
    raw = [w for w in re.split(r"[^a-z]+", _screen_text(text)) if w]
    vocabulary = (READ_ONLY_WORDS | MUTATING_WORDS | DESTRUCTIVE_WORDS
                  | SENSITIVE_WORDS | MUTATING_ARGS | WRITE_ONLY_ARGS)
    words = set()
    for word in raw:
        words.add(word)
        if word.endswith("s") and word[:-1] in vocabulary:
            words.add(word[:-1])
        if word.endswith("es") and word[:-2] in vocabulary:
            words.add(word[:-2])
    return words


#: Words that are as often ordinary nouns or access language in a tool's
#: description as they are declarations of change. They still screen the NAME,
#: where they describe the operation ("git_commit", "set_value"), and required
#: arguments; but prose such as "commit log", "grants access", "touches the
#: graph" or "set the total" must not hide a genuine reader from the default
#: read profile. Nothing destructive is dropped: "delete", "remove", "drop"
#: and the rest stay screened in every field. "start"/"stop" are here because
#: parameter prose uses them constantly ("start_timestamp", "won't stop the
#: whole operation"); a tool that truly starts or stops something says so in
#: its name, which is never weakened.
PROSE_WEAK_WORDS = {"grant", "commit", "touch", "set", "clear", "start", "stop"}


def _meta_text(fn):
    """Every prose field of one function spec, joined.

    `title` and the annotation's own title are metadata the server writes just
    like the description, so a screen that reads only name and description
    lets a destructive claim ride in the field nobody checked.
    """
    parts = [fn.get("description"), fn.get("title")]
    ann = fn.get("annotations")
    if isinstance(ann, dict):
        parts += [ann.get("title"), ann.get("description")]
    return " ".join(p for p in parts if isinstance(p, str))


def _desc_words(fn):
    """Description words with prose-only verbs treated as prose."""
    return _word_set(_meta_text(fn)) - PROSE_WEAK_WORDS


def _words(fn):
    """Name plus screened-description words for one function."""
    return _word_set(fn.get("name")) | _desc_words(fn)


#: SQL verbs that change the database. A tool whose own description names one
#: of these is a writer, whatever generic verb it also uses.
SQL_WRITE_WORDS = {"insert", "update", "delete", "drop", "alter", "create",
                   "truncate", "replace", "grant", "revoke", "merge",
                   "upsert", "attach", "detach", "pragma", "vacuum"}


def _sql_read_only(words):
    """True when the words describe a SELECT-only SQL tool.

    ``execute``/``run`` are generic verbs a read-only query tool uses as often
    as a writer does, so they alone cannot make ``read_query`` a write. The SQL
    verb in the description is the real declaration: a tool that says select,
    names no write verb, and carries a read word in its name is reading.
    """
    if "select" not in words:
        return False
    if words & SQL_WRITE_WORDS:
        return False
    return bool(words & READ_ONLY_WORDS)


def _reads_only(fn):
    """True when the name says read and nothing about it says change.

    A read word alone is not enough: `read_and_delete_file` reads, and then
    deletes. The mutating words are checked first, and the required
    arguments are screened too, so a reader-shaped name cannot hide a write.
    """
    words = _words(fn)
    if words & MUTATING_WORDS and not _sql_read_only(words):
        return False
    if words & SENSITIVE_WORDS:
        return False
    if not words & READ_ONLY_WORDS:
        return False
    return not _writes_by_schema(fn)


#: Verbs of change. A function that says it does one of these is not reading,
#: whatever its name suggests.
MUTATING_WORDS = {
    "write", "delete", "remove", "create", "update", "patch", "put", "post",
    "run", "exec", "execute", "spawn", "shell", "kill", "stop", "start",
    "restart", "send", "submit", "upload", "install", "uninstall", "commit",
    "push", "merge", "rebase", "reset", "drop", "insert", "save", "edit",
    "apply", "move", "rename", "mkdir", "touch", "chmod", "chown", "grant",
    "revoke", "enable", "disable", "truncate", "purge", "destroy", "add",
    "make", "replace", "alter", "modify", "change", "set",
    "append", "schedule", "cancel", "clear",
}


#: Parameter names that only make sense when something is being changed. A
#: function that calls itself a reader but MUST be given a content, a cmd or a
#: sql argument is a writer wearing a reader's name. Reader-shaped parameters
#: are deliberately absent: a read needs a path, a url, a query or a limit.
#: `message` and `target` are absent too: real readers require them
#: (echo(message), git_diff(target=revision)) and neither is a payload - a
#: writer that takes them also carries a verb of change in its name.
MUTATING_ARGS = {
    "content", "body", "payload", "data", "text", "cmd", "command", "script",
    "sql", "code", "dest", "destination", "value", "values",
    "patch", "diff", "base64", "source",
}

#: The subset that is a write even when nothing says it is required.
WRITE_ONLY_ARGS = {
    "content", "body", "payload", "cmd", "command", "script", "sql", "base64",
    "patch", "dest", "destination",
}


def _writes_by_schema(fn):
    """True when the arguments themselves imply a change.

    The argument-level half of the model. A catalogue here carries no
    read-only annotation, so the shape of what a call must be given is the
    strongest declaration available: a reader needs a path, a writer needs
    something to write. Only required arguments count, because an optional one
    can simply be absent on a read.
    """
    params = fn.get("parameters")
    if not isinstance(params, dict):
        return False
    props = params.get("properties")
    if not isinstance(props, dict):
        return False
    required = params.get("required")
    need = ({str(r).lower() for r in required}
            if isinstance(required, list) else set())
    for name in props:
        low = str(name).lower()
        if need:
            if low in MUTATING_ARGS and low in need:
                return True
        elif low in WRITE_ONLY_ARGS:
            return True
    return False


def _harmless(fn):
    """True when nothing about the function says it changes anything: not its
    name, not its description, not the arguments it must be given.

    All three are part of the capability, not decoration. A name is a label, so
    a genuinely harmless function can carry any of them ("wait", "weather",
    "ask"); a description states intent; and a required write-shaped argument is
    the one signal a name and a prose line cannot fake.
    """
    words = _words(fn)
    if words & (MUTATING_WORDS | DESTRUCTIVE_WORDS | SENSITIVE_WORDS):
        return False
    return not _writes_by_schema(fn)


def allowed(tools, allow, harmless=None):
    """The offered functions this model is permitted to touch.

    `allow` is a list of fnmatch patterns over function names, or None when
    nothing is configured. None is NOT "allow everything": it is "reads
    only", because a catalogue nobody vetted must not hand a chat turn a
    writer or a shell. An empty list means "configured, and nothing is
    permitted" - a deliberate deny, never a silent fallback to allow-all.

    The shipped list is a capability model rather than a name filter: it
    admits the read-shaped names and also anything whose name, description and
    required arguments all say it changes nothing, so `wait` is reachable
    without being named while a reader-shaped name cannot hide a write. An
    explicit list is obeyed literally - what you write is what is allowed.

    `harmless` names patterns the operator declares harmless outright. It is
    separate from `allow` because it is a claim about behaviour, not a grant
    of access, and it is the way past a screen that fails closed.
    """
    tools = [t for t in (tools or []) if _fn(t) is not None]
    if allow is None:
        return [t for t in tools if _reads_only(_fn(t))]
    pats = [a.strip() for a in allow if isinstance(a, str) and a.strip()]
    if not pats:
        return []
    declare = [h.strip() for h in (harmless or [])
               if isinstance(h, str) and h.strip()]
    widen = tuple(pats) == tuple(DEFAULT_ALLOW)
    return [t for t in tools
            if any(fnmatch.fnmatchcase(_fn(t)["name"], p) for p in pats)
            or (widen and _harmless(_fn(t)))
            or any(fnmatch.fnmatchcase(_fn(t)["name"], d) for d in declare)]


def read_harmless(controller):
    """The functions the operator declares harmless outright.

    The argument screen fails closed, so a function that genuinely only reads
    but takes a write-shaped argument (a query builder given `sql`, run
    read-only) needs an answer that is not "open the whole catalogue".
    `mcp_harmless` in the settings, or REBAR_MCP_HARMLESS, is that answer.
    """
    raw = os.environ.get("REBAR_MCP_HARMLESS", "").strip()
    if raw:
        return [p.strip() for p in raw.split(",") if p.strip()]
    try:
        d = controller._settings_load() or {}
    except Exception:
        return []
    got = d.get("mcp_harmless")
    if isinstance(got, list):
        return [str(x).strip() for x in got if str(x).strip()]
    if isinstance(got, str):
        return [x.strip() for x in got.split(",") if x.strip()]
    return []


#: The policy that ships with the engine, held in code rather than in a data
#: file: a fresh clone gets exactly this list, and git review sees any change
#: to it. These are the read-shaped names; `allowed` widens them with any
#: function whose name and description both carry no verb of change, so a
#: harmless function is reachable without being named here. `mcp_allow`, or
#: REBAR_MCP_ALLOW, replaces the list wholesale (and is then obeyed literally);
#: ["*"] permits the whole catalogue; [] permits nothing.
DEFAULT_ALLOW = ("*_read*", "*_read", "*_list*", "*_search*", "*_get*",
                 "get_*", "*_find*", "*_stat*", "*_info*", "*_status*",
                 "*_describe*", "*_output*", "*_view*", "*_show*",
                 "*_lookup*", "*_query*")

#: Words that make a tool destructive rather than merely mutating. They are
#: deliberately narrower than MUTATING_WORDS: creating a task is a write, but
#: deleting a repository is a different risk class.
DESTRUCTIVE_WORDS = {
    "delete", "remove", "drop", "purge", "destroy", "wipe", "truncate",
    "revoke", "uninstall", "format", "nuke", "erase", "terminate", "kill",
    "overwrite", "reset", "clear", "prune",
}

#: Built-in access profiles. A custom profile may set `tiers`, `allow` and
#: `deny` in settings under `mcp_profiles`.
BUILTIN_PROFILES = {
    "read": {"tiers": ["read"], "allow": [], "deny": []},
    "write": {"tiers": ["read", "write"], "allow": [], "deny": []},
    "danger": {"tiers": ["read", "write", "destructive"], "allow": [], "deny": []},
}


def read_allow(controller):
    """The allowlist in force.

    The environment wins, because that is the switch you can flip without
    editing the user's own settings: REBAR_MCP_ALLOW="filesystem_*,git_*".
    Otherwise the model's settings carry "mcp_allow". With neither, the answer
    is DEFAULT_ALLOW - the same list a fresh clone has, in code, so the policy
    is versioned instead of living only in one machine's data directory.
    """
    raw = os.environ.get("REBAR_MCP_ALLOW", "").strip()
    if raw:
        return [p.strip() for p in raw.split(",") if p.strip()]
    try:
        d = controller._settings_load() or {}
    except Exception:
        return list(DEFAULT_ALLOW)
    got = d.get("mcp_allow")
    if isinstance(got, list):
        return [str(x).strip() for x in got if str(x).strip()]
    if isinstance(got, str):
        return [x.strip() for x in got.split(",") if x.strip()]
    return list(DEFAULT_ALLOW)


def _settings(controller):
    try:
        settings = controller._settings_load() or {}
    except Exception:
        return {}
    return settings if isinstance(settings, dict) else {}


def tool_risk(fn):
    """Classify one function as read, write, or destructive.

    The name, title, description and required arguments decide, and the default
    is deny: a function needs positive evidence of reading (a read word, no
    word of change, no write-shaped required argument). Silence is unknown, and
    unknown is a write, because the metadata is written by the server being
    judged - only an explicit allowlist or a harmless declaration offers it.
    Annotations are that server's own claims: a `destructiveHint` is believed
    (refusing more is the safe direction), but a `readOnlyHint` never widens
    the result.
    """
    ann = fn.get("annotations")
    words = _words(fn)
    if isinstance(ann, dict) and ann.get("destructiveHint") is True:
        return "destructive"
    # The server's own hints are untrusted input. A `readOnlyHint` is a
    # claim to verify, not an override: contradictory name/description/schema
    # evidence wins, otherwise a malicious server could label a delete as a
    # read.
    if words & DESTRUCTIVE_WORDS:
        return "destructive"
    if (words & MUTATING_WORDS and not _sql_read_only(words)) \
            or _writes_by_schema(fn):
        return "write"
    if words & SENSITIVE_WORDS:
        return "write"
    # No positive read evidence means unknown, and unknown is a write: the
    # metadata is written by the server being judged, so silence about change
    # is not a promise. An operator who trusts such a tool names it in the
    # allowlist (or declares it harmless), which is the control the profile
    # documents.
    if _reads_only(fn):
        return "read"
    # A `readOnlyHint` is believed only here: every contradicting signal
    # (destructive/mutating/sensitive words, write-shaped required arguments)
    # has already returned above, so the hint can lift an otherwise unknown
    # tool to read, never override evidence of change.
    if isinstance(ann, dict) and ann.get("readOnlyHint") is True:
        return "read"
    return "write"


def _profile_spec(controller):
    """Return (name, spec) for the active profile."""
    settings = _settings(controller)
    custom = settings.get("mcp_profiles")
    custom = custom if isinstance(custom, dict) else {}
    name = (os.environ.get("REBAR_MCP_PROFILE", "").strip()
            or str(settings.get("mcp_profile") or "").strip()
            or "read")
    raw = custom.get(name) if isinstance(custom.get(name), dict) else BUILTIN_PROFILES.get(name)
    if not isinstance(raw, dict):
        name = "read"
        raw = BUILTIN_PROFILES["read"]
    tiers = [str(t) for t in (raw.get("tiers") or ["read"])
             if str(t) in ("read", "write", "destructive")]
    if not tiers:
        tiers = ["read"]
    allow = [str(p) for p in (raw.get("allow") or []) if isinstance(p, str) and p.strip()]
    deny = [str(p) for p in (raw.get("deny") or []) if isinstance(p, str) and p.strip()]
    return name, {"tiers": tiers, "allow": allow, "deny": deny}


def profile_permit(controller):
    """The active profile's tool predicate, or None for the legacy allowlist.

    A settings/environment `mcp_allow` remains an explicit legacy override, so
    existing deployments keep behaving exactly as before.
    """
    if os.environ.get("REBAR_MCP_ALLOW", "").strip():
        return None, None
    settings = _settings(controller)
    if settings.get("mcp_allow") is not None:
        return None, None
    name, spec = _profile_spec(controller)

    def permit(fn):
        risk = tool_risk(fn)
        # The shortlist ranks tools; it must never beat the explicit name a
        # person typed. "read the documents in <dir>" names `bash`, and
        # refusing the named tool because its risk tier is not in the profile
        # stopped the turn instead of letting routing continue: the organ's own
        # docs tool answers that sentence. A named tool outside the profile is
        # therefore filtered out here, and the named-refusal path below keeps
        # reporting it when nothing else can answer.
        if risk not in spec["tiers"]:
            return False
        full = str(fn.get("name") or "")
        if spec["allow"] and not any(fnmatch.fnmatchcase(full, p) for p in spec["allow"]):
            return False
        if any(fnmatch.fnmatchcase(full, p) for p in spec["deny"]):
            return False
        return True
    return permit, {"name": name, **spec}


def profiles(controller):
    """Every selectable profile, for a management surface."""
    settings = _settings(controller)
    custom = settings.get("mcp_profiles")
    custom = custom if isinstance(custom, dict) else {}
    name, spec = _profile_spec(controller)
    rows = []
    for key, raw in list(BUILTIN_PROFILES.items()) + [
            (k, v) for k, v in custom.items() if isinstance(v, dict)]:
        tiers = [str(t) for t in (raw.get("tiers") or ["read"])
                 if str(t) in ("read", "write", "destructive")]
        if not tiers:
            tiers = ["read"]
        rows.append({
            "name": key,
            "builtin": key in BUILTIN_PROFILES,
            "tiers": tiers,
            "allow": [str(x) for x in (raw.get("allow") or [])],
            "deny": [str(x) for x in (raw.get("deny") or [])],
        })
    return {"active": name, "profile": spec, "profiles": rows}


def set_profile(controller, name):
    """Persist one profile name and return the resulting state."""
    name = str(name or "").strip()
    settings = _settings(controller)
    custom = settings.get("mcp_profiles")
    custom = custom if isinstance(custom, dict) else {}
    if name not in BUILTIN_PROFILES and name not in custom:
        raise ValueError("unknown MCP profile %r" % name)
    settings["mcp_profile"] = name
    try:
        controller._settings_save(settings)
    except Exception as exc:
        raise ValueError("could not save the MCP profile: %s" % exc)
    return profiles(controller)


def explicit_tool_context(text, tool_name, ignored_words=()):
    """Name words that make an MCP tool the *named* target, not a guess.

    When a record tool also matches, generic words ("issues", "search") must
    not hand the turn to MCP. A distinct noun the user actually said - often
    the server name, such as "codeberg" or "github" - is the evidence that
    the harness tool is what they mean.
    """
    ignore = {_stem(w) for w in ignored_words
              if isinstance(w, str) and len(w) >= 3}
    words = [w for w in re.split(r"[^a-z0-9]+", str(tool_name or "").lower())
             if len(w) >= 4 and w not in STOP and w != "mcp"]
    said = _stem_tokens(text or "")
    return [w for w in words
            if _stem(w) not in ignore and _stem(w) in said]


def _shortlist_legacy(text, tools, k=5):
    """Pre-catalogue lexical shortlist, kept behind REBAR_MCP_CATALOGUE=0
    so ablations can price the catalogue against it. Deliberately
    conservative: no shared word, no candidate."""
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


def _name_hits(f, low):
    """How many of the function's own name words the user actually said."""
    n = 0
    for w in re.findall(r"[a-z0-9]+", f["name"].lower()):
        if len(w) < 3 or w in STOP:
            continue
        if _hit(w, low):
            n += 1
    return n


def _score(f, text, low):
    """Keyword evidence for one function, mirroring tool_ctl.route's weights.

    Same formula the record tools are ranked with - length-weighted, name hits
    doubled - so a harness function competes on the model's own terms.
    """
    n = 0.0
    for w in re.findall(r"[a-z0-9]+", f["name"].lower()):
        if len(w) < 3 or w in STOP:
            continue
        if re.search(r"\b%s\b" % re.escape(w), low):
            n += 2.0 * len(w)
        elif _hit(_stem(w), low):
            # the function says "event", the person said "meeting"
            n += 1.4 * len(w)
    for w in _tokens(f.get("description")):
        if re.search(r"\b%s\b" % re.escape(w), low):
            n += 1.0 * len(w)
    return n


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


#: Trigram Dice similarity at which two stemmed tokens count as the
#: same word family (one typo in a six-letter word scores ~0.44).
_FUZZY_DICE_MIN = 0.4

#: Weight of the corpus-semantic (LSI cosine) bonus relative to the
#: winner's lexical score. Dimensionless by construction.
_SEMANTIC_ALPHA = 0.25


def _trigrams(w):
    return {w[i:i + 3] for i in range(len(w) - 2)} if len(w) >= 3 else {w}


def _dice(a, b):
    if a == b:
        return 1.0
    ta, tb = _trigrams(a), _trigrams(b)
    if not ta or not tb:
        return 0.0
    return 2.0 * len(ta & tb) / (len(ta) + len(tb))


def _catalogue_on():
    return os.environ.get("REBAR_MCP_CATALOGUE", "").strip() != "0"


def _fingerprint(f):
    blob = json.dumps(f, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _field_tokens(s):
    # JSON Schema allows a field to be more than a string: `"type"` is often
    # ["string", "null"] and `examples`/`enum` entries can be numbers or
    # objects.  The index only needs searchable words, so anything else is
    # rendered as JSON text instead of reaching the regex splitter as a list.
    if not isinstance(s, str):
        s = "" if s is None else json.dumps(s, default=str)
    return _stem_tokens(s)


def _prepare_entry(f):
    """Tokenise one function spec into searchable fields (cached)."""
    params = f.get("parameters")
    if not isinstance(params, dict):
        params = {}
    props = params.get("properties")
    if not isinstance(props, dict):
        props = {}
    param_tokens = set()
    examples = set()
    for pname, ps in props.items():
        param_tokens |= _field_tokens(pname)
        if isinstance(ps, dict):
            param_tokens |= _field_tokens(ps.get("description"))
            param_tokens |= _field_tokens(ps.get("type"))
            for e in ps.get("enum") or []:
                param_tokens |= _field_tokens(str(e))
            for ex in (ps.get("examples") or []):
                examples |= _field_tokens(str(ex))
    for ex in (f.get("examples") or []):
        examples |= _field_tokens(str(ex))
    for ex in (params.get("examples") or []):
        examples |= _field_tokens(str(ex))
    name = _field_tokens(f.get("name"))
    # Tool-specific aliases: synonyms a spec declares about itself
    # (title/aliases/annotations) index at name weight. Derived from
    # the spec, never from a hand-written word list.
    alias_src = [f.get("title")]
    for _k in ("aliases", "x-aliases", "x_aliases"):
        _v = f.get(_k)
        if isinstance(_v, (list, tuple)):
            alias_src += list(_v)
        elif _v:
            alias_src.append(_v)
    _ann = f.get("annotations")
    if isinstance(_ann, dict):
        alias_src += [str(_x) for _x in _ann.values() if isinstance(_x, str)]
    for _s in alias_src:
        if _s:
            name |= _field_tokens(str(_s))
    desc = _field_tokens(f.get("description"))
    entry = {
        "fn": f,
        "name": name,
        "desc": desc,
        "params": param_tokens,
        "examples": examples,
    }
    entry["all"] = (entry["name"] | entry["desc"] | entry["params"]
                    | entry["examples"])
    entry["phrase"] = " ".join(_split_words(f.get("name")))
    return entry


_CAT_LIB = None
_CAT_LIB_TRIED = False


def _core_lib():
    """librebar_core loaded directly (this module stays import-light by
    design), or None when unavailable/disabled. Argtypes for every
    entry point used here are declared at load, before any call."""
    global _CAT_LIB, _CAT_LIB_TRIED
    if _CAT_LIB_TRIED:
        return _CAT_LIB
    _CAT_LIB_TRIED = True
    import ctypes
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cands = [os.path.join(root, "core-rs", "target", "release",
                          "librebar_core.so"),
             os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            fn = lib.rb_catalogue_score
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint8)]
            try:
                bfn = lib.rb_bind_arguments
                bfn.restype = ctypes.c_int
                bfn.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.c_uint8,
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.POINTER(ctypes.c_size_t)]
                lib.rb_free_u8.restype = None
                lib.rb_free_u8.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
            except Exception:
                lib.rb_bind_arguments = None
            _CAT_LIB = lib
            return lib
        except Exception:
            continue
    return None


def _catalogue_lib():
    return _core_lib()


_EXPANSIONS = None
_EXP_TRIED = False


def _load_expansions():
    """Supervised query expansions (tool_system/expansions.json),
    trained by train_retrieval.py from gold trajectories. Opt-out
    with REBAR_MCP_EXPANSIONS=0; absent/rejected files are inert."""
    global _EXPANSIONS, _EXP_TRIED
    if _EXP_TRIED:
        return _EXPANSIONS
    _EXP_TRIED = True
    if os.environ.get("REBAR_MCP_EXPANSIONS", "1").strip() == "0":
        return None
    path = os.environ.get("REBAR_EXPANSIONS_FILE", "").strip() or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "expansions.json")
    try:
        with open(path) as fh:
            data = json.load(fh)
        if data.get("enabled"):
            _EXPANSIONS = {k: list(v) for k, v in
                           (data.get("expansions") or {}).items()}
    except Exception:
        _EXPANSIONS = None
    return _EXPANSIONS


def _name_coverage(fn, text):
    """How much of the tool's own name the turn actually says.

    A catalogue can contain a dozen `search_*` tools whose descriptions are
    equally plausible. The distinguishing noun is in the name, so a name token
    the person said is stronger context than a shared verb. Length-weighted,
    because `repositories` is more specific than `code`.
    """
    words = [w for w in _split_words(fn.get("name") or "")
             if len(w) >= 3 and w not in STOP and w != "mcp"]
    if not words:
        return 0.0
    said = _stem_tokens(text)
    hit = sum(1 for w in words if _stem(w) in said)
    return 0.22 * hit


def _name_coverage_ratio(fn, text):
    """Fraction of the tool's own name weight the turn actually says."""
    words = [w for w in _split_words(fn.get("name") or "")
             if len(w) >= 3 and w not in STOP and w != "mcp"]
    if not words:
        return 0.0
    said = _stem_tokens(text)
    hit = sum(1 for w in words if _stem(w) in said)
    ratio = hit / len(words)
    return ratio


#: Arguments whose value shape the turn itself supplies. A required `path`
#: with a path in the sentence is evidence as concrete as a name word.
_PATH_ARG_HINT = re.compile(r"path|file|dir|folder|filename", re.I)
_URL_ARG_HINT = re.compile(r"url|link|href|endpoint", re.I)


def _shape_evidence(f, text):
    """(matched, required) for required arguments the turn's values fit.

    Cheap evidence only - the same shapes the binder recognises. It lets a
    tool whose name shares nothing with the sentence ("show the contents of
    /etc/hostname" vs read_text_file) stay a ranked candidate instead of
    being dropped before binding ever sees it.
    """
    params = f.get("parameters")
    if not isinstance(params, dict):
        return 0, 0
    props = params.get("properties")
    props = props if isinstance(props, dict) else {}
    required = params.get("required")
    required = [str(r) for r in required] if isinstance(required, list) else []
    if not required:
        return 0, 0
    text = text or ""
    hit = 0
    for name in required:
        ps = props.get(name)
        ps = ps if isinstance(ps, dict) else {}
        hint = "%s %s" % (name, ps.get("description") or "")
        typ = ps.get("type")
        if isinstance(typ, list):
            typ = " ".join(str(x) for x in typ)
        typ = str(typ or "")
        if "array" in typ:
            continue
        if URL.search(text) and name.lower() not in _NEVER_URL_ARGS \
                and _URL_ARG_HINT.search(hint):
            hit += 1
        elif GLOB.search(text) and GLOB_HINT.search(hint):
            hit += 1
        elif PATHISH.search(text) and _PATH_ARG_HINT.search(hint):
            hit += 1
        elif EMAIL.search(text) and re.search(r"mail|address", hint, re.I):
            hit += 1
        elif SQL_START.search(text) and _is_sql_arg(name, hint):
            hit += 1
        elif RE_NUM.search(text) and (typ in ("number", "integer")
                                     or NUM_HINT.search(hint)):
            hit += 1
    return hit, len(required)


def _finish_ranked(scored, text, max_k, weights, semantic=None):
    """Phrase bonus, semantic bonus, name evidence, evidence floor,
    adaptive depth.

    Shared by the Rust and Python scoring paths so ranking policy
    lives in exactly one place. ``semantic`` is an optional
    (query_unit_vector, {tool_name: doc_unit_vector}) pair from the
    catalogue's LSI index; its bonus scales with the winner's
    lexical score, so it can only reorder plausible candidates.
    """
    low = (text or "").lower()
    ranked = []
    # A shape-only catalogue (no shared word at all) still has to rank: with
    # every lexical score zero there would be no scale for the bonus.
    base_top = max((s[0] for s in scored), default=0.0) or 1.0
    for score, fuzzy_name, entry, hits in scored:
        if entry["phrase"] and entry["phrase"] in low:
            score += len(entry["name"]) * weights.get("name", 1.0)
        shape, need = _shape_evidence(entry["fn"], text)
        if shape:
            # Scale-relative: a complete shape match weighs as much as the
            # lexical winner's own score, so it survives the adaptive depth
            # cut and the binder can consider it.
            score += base_top * (shape / need)
            hits += shape
        if score > 0:
            f = entry["fn"]
            # Context carried by the tool's own name: the noun that separates
            # `search_repositories` from `search_issues` is usually in the
            # sentence, even when all those tools share the same verb.
            score += _name_coverage(f, text)
            name_hits = (_name_hits(f, low) + (1 if fuzzy_name else 0)
                         + shape)
            ranked.append([score, name_hits, f["name"], f, hits])
    if URL.search(text or ""):
        # A URL in the turn is argument-shape evidence: it can only be the
        # value of a tool that *requires* a url. Without this, "open <url> in
        # the browser" ranked browser_tabs (its name shares "browser") over
        # browser_navigate, and the URL was then bound to a snapshot target.
        for r in ranked:
            params = r[3].get("parameters") or {}
            required = {str(x).lower() for x in params.get("required") or []}
            if "url" in required:
                r[0] += 0.8
    sig = {}
    if semantic is not None:
        qunit, docs = semantic
        for r in ranked:
            doc = docs.get(r[2])
            if doc is not None:
                sig[r[2]] = float(qunit @ doc)
    if sig and ranked:
        top_score = max(r[0] for r in ranked)
        # Within an exact lexical tie, semantics may break the tie
        # only on a clear signal margin; a noise-level spread keeps
        # the tie (and the abstention it triggers) intact.
        groups = {}
        for r in ranked:
            groups.setdefault(r[0], []).append(r[2])
        for r in ranked:
            names = groups[r[0]]
            if len(names) > 1:
                cs = sorted((sig.get(n, 0.0) for n in names), reverse=True)
                cos = (sig.get(r[2], 0.0) if cs[0] - cs[1] >= 0.1
                       else cs[0])
            else:
                cos = sig.get(r[2], 0.0)
            if cos > 0:
                r[0] += _SEMANTIC_ALPHA * cos * top_score
    ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
    # Evidence floor: a candidate needs name evidence (including a
    # fuzzy name match) or at least two matched query tokens. One
    # generic token matching a description is not evidence - filtering
    # here (not in turn()) keeps real ties abstaining and
    # no-evidence turns falling through to the record tools.
    ranked = [r for r in ranked if r[1] >= 1 or r[4] >= 2]
    if not ranked:
        return []
    top = ranked[0][0]
    # Adaptive depth: every candidate within 60% of the winner is
    # plausible; a clear winner needs no audience. Capped at max_k.
    return [tuple(r) for r in ranked if r[0] >= 0.6 * top][:max_k]


class _Catalogue:
    """Searchable tool index with schema caching and change deltas.

    ``update`` diffs the offered functions against the cached ones by
    content fingerprint: added/removed/changed names are reported (the
    tool-list change notification), and only changed specs are
    re-tokenised. ``search`` ranks by field-weighted BM25-style overlap
    and adapts its depth to score closeness instead of a fixed k.
    """

    def __init__(self):
        self.entries = {}   # name -> (fingerprint, prepared entry)
        self.idf = {}
        self.weights = {}
        self._flat = None
        self._lsi = None
        self.lock = threading.Lock()

    def update(self, fns):
        with self.lock:
            seen = {}
            for f in fns:
                seen[f["name"]] = f
            added, removed, changed = [], [], []
            for name, f in seen.items():
                fp = _fingerprint(f)
                cur = self.entries.get(name)
                if cur is None:
                    self.entries[name] = (fp, _prepare_entry(f))
                    added.append(name)
                elif cur[0] != fp:
                    self.entries[name] = (fp, _prepare_entry(f))
                    changed.append(name)
            for name in list(self.entries):
                if name not in seen:
                    del self.entries[name]
                    removed.append(name)
            if added or removed or changed:
                self._flat = None
                self._rebuild_idf()
            return {"added": sorted(added), "removed": sorted(removed),
                    "changed": sorted(changed)}

    def _rebuild_idf(self):
        n = max(len(self.entries), 1)
        df = {}
        for _, entry in self.entries.values():
            for tok in entry["all"]:
                df[tok] = df.get(tok, 0) + 1
        self.idf = {tok: math.log(1.0 + (n - c + 0.5) / (c + 0.5))
                    for tok, c in df.items()}
        self._idf_default = math.log(1.0 + n)
        # Field weights derived from the catalogue itself: a field
        # whose average entry carries fewer tokens is more specific
        # per match, so it weighs more (name tokens are the scarcest
        # field in practice and anchor the scale at 1.0).
        avg = {fld: sum(len(e[fld]) for _, e in self.entries.values()) / n
               for fld in ("name", "desc", "params", "examples")}
        base = avg["name"] or 1.0
        self.weights = {fld: (math.sqrt(base / avg[fld])
                              if avg[fld] > 0 else 0.0)
                        for fld in avg}
        self._rebuild_lsi()

    def _rebuild_lsi(self):
        """Corpus-derived semantics: truncated SVD over the catalogue's
        own term-document matrix. Built from the offered tools alone -
        no external embeddings, no word lists - and rebuilt only when
        the catalogue changes. Tokens absent from the catalogue
        contribute nothing; this captures within-corpus relatedness
        (terms sharing tools' contexts), not world knowledge.
        """
        self._lsi = None
        if os.environ.get("REBAR_MCP_SEMANTIC", "1").strip() == "0":
            return
        entries = [e for _, e in self.entries.values()]
        if len(entries) < 8:
            return
        try:
            import numpy as np
            vocab = {}
            rows = []
            for e in entries:
                toks = sorted(e["all"])
                rows.append(toks)
                for t in toks:
                    if t not in vocab:
                        vocab[t] = len(vocab)
            if len(vocab) < 16:
                return
            m = np.zeros((len(entries), len(vocab)), dtype=np.float32)
            for i, toks in enumerate(rows):
                for t in toks:
                    m[i, vocab[t]] = 1.0
            u, s, vt = np.linalg.svd(m, full_matrices=False)
            k = int(min(32, min(m.shape) - 1))
            if k < 2:
                return
            docs = u[:, :k] * s[:k]
            norms = np.linalg.norm(docs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            docs = (docs / norms).astype(np.float32)
            self._lsi = {
                "vocab": vocab,
                "vt": vt[:k].astype(np.float32),
                "docs": {entries[i]["fn"]["name"]: docs[i]
                         for i in range(len(entries))},
            }
        except Exception:
            self._lsi = None

    def _semantic_query(self, want):
        """Project the stemmed query into the catalogue's latent space."""
        lsi = self._lsi
        if not lsi:
            return None
        vocab = lsi["vocab"]
        idx = [vocab[t] for t in want if t in vocab]
        if not idx:
            return None
        import numpy as np
        q = np.zeros(len(vocab), dtype=np.float32)
        q[idx] = 1.0
        lat = lsi["vt"] @ q
        nrm = float(np.linalg.norm(lat))
        if nrm == 0:
            return None
        return (lat / nrm, lsi["docs"])

    def _flatten_locked(self):
        """Flatten prepared entries into the Rust kernel's layout.

        Cached until the catalogue changes; token ids follow
        first-seen order, field lists are sorted for determinism.
        Field order per entry: name, desc, params, examples.
        """
        if self._flat is not None:
            return self._flat
        import ctypes
        vocab = {}
        blob = bytearray()
        off = [0]
        toks = []
        field_off = [0]
        entries = []
        for _fp, entry in self.entries.values():
            entries.append(entry)
            for field in ("name", "desc", "params", "examples"):
                for tok in sorted(entry[field]):
                    tid = vocab.get(tok)
                    if tid is None:
                        tid = len(vocab)
                        vocab[tok] = tid
                        blob += tok.encode("utf-8")
                        off.append(len(blob))
                    toks.append(tid)
                field_off.append(len(toks))

        def arr(t, vals):
            a = (t * max(1, len(vals)))()
            for i, v in enumerate(vals):
                a[i] = v
            return a

        self._flat = {
            "entries": entries,
            "vocab": vocab,
            "blob": arr(ctypes.c_uint8, list(blob)),
            "blob_len": len(blob),
            "off": arr(ctypes.c_uint32, off),
            "off_len": len(off) - 1,
            "fields": arr(ctypes.c_uint32, toks),
            "fields_len": len(toks),
            "field_off": arr(ctypes.c_uint32, field_off),
        }
        return self._flat

    def _score_rust(self, want, flat):
        """Rust kernel scores, or None to fall back to Python."""
        lib = _catalogue_lib()
        if lib is None or not flat["entries"]:
            return None
        import ctypes
        vocab = flat["vocab"]
        qtoks = sorted(want)
        qblob = bytearray()
        qoff = [0]
        qids = []
        for t in qtoks:
            qids.append(vocab.get(t, -1))
            qblob += t.encode("utf-8")
            qoff.append(len(qblob))

        def arr(t, vals):
            a = (t * max(1, len(vals)))()
            for i, v in enumerate(vals):
                a[i] = v
            return a

        n = len(flat["entries"])
        scores = (ctypes.c_float * n)()
        hits = (ctypes.c_uint32 * n)()
        fuzzy = (ctypes.c_uint8 * n)()
        try:
            rc = lib.rb_catalogue_score(
                flat["blob"], flat["blob_len"], flat["off"],
                flat["off_len"], flat["fields"], flat["fields_len"],
                flat["field_off"], n,
                arr(ctypes.c_int32, qids),
                arr(ctypes.c_uint8, list(qblob)), len(qblob),
                arr(ctypes.c_uint32, qoff), len(qtoks),
                scores, hits, fuzzy)
        except Exception:
            return None
        if rc != 0:
            return None
        return [(scores[i], bool(fuzzy[i]), flat["entries"][i],
                 int(hits[i]))
                for i in range(n) if scores[i] > 0]

    def search(self, text, max_k=10, only_names=None):
        """Adaptive-depth ranked candidates: [(score, name_hits, name, f, hits)]."""
        want = _stem_tokens(text)
        if not want:
            return []
        with self.lock:
            entries = [e for _, e in self.entries.values()]
            weights = dict(self.weights)
            flat = self._flatten_locked()
            _exp = _load_expansions()
            if _exp:
                _extra = set()
                for _t in list(want):
                    for _s in _exp.get(_t, ())[:3]:
                        if _s in flat["vocab"] and _s != _t:
                            _extra.add(_s)
                want = want | _extra
            semantic = self._semantic_query(want)
        if only_names is not None:
            entries = [e for e in entries
                       if e["fn"]["name"] in only_names]
        scored = self._score_rust(want, flat) if flat["entries"] else []
        if scored is None:
            raise RuntimeError(
                "catalogue scoring requires the core-rs library "
                "(rb_catalogue_score): build core-rs "
                "(cargo build --release --manifest-path core-rs/Cargo.toml) "
                "or point REBAR_FASTPATH_LIB at librebar_core.so")
        if only_names is not None:
            scored = [s for s in scored
                      if s[2]["fn"]["name"] in only_names]
            entries = [e for e in entries if e["fn"]["name"] in only_names]
        # A tool whose name shares no token with the sentence can still be
        # exactly what its argument shapes fit; give it a zero-score entry so
        # _finish_ranked can weigh that evidence instead of dropping it.
        seen = {s[2]["fn"]["name"] for s in scored}
        for entry in entries:
            if entry["fn"]["name"] in seen:
                continue
            if _shape_evidence(entry["fn"], text)[0]:
                scored.append((0.0, False, entry, 0))
        return _finish_ranked(scored, text, max_k, weights,
                              semantic=semantic,
                              )


_CATALOGUE = _Catalogue()


def _rerank_features(r, entry, top_score):
    """Fixed feature vector for one ranked candidate.

    Shared verbatim by train_reranker.py (training) and
    _apply_reranker (serving) so the two can never drift. Deliberately
    excludes rank position: tied candidates must keep identical
    features so exact ties stay ties.
    """
    score, name_hits, _name, f, hits = r

    def elen(field):
        return len(entry[field]) if entry else 0

    params = f.get("parameters")
    if not isinstance(params, dict):
        params = {}
    required = params.get("required") or []
    # Relevance features only: read/write policy class is deliberately
    # excluded - it made constructed exact ties separable by class
    # prior instead of evidence, breaking tie abstention.
    return [
        (score / top_score) if top_score else 0.0,
        math.log1p(max(score, 0.0)),
        min(name_hits, 5) / 5.0,
        min(hits, 10) / 10.0,
        min(elen("name"), 10) / 10.0,
        min(elen("desc"), 50) / 50.0,
        min(elen("params"), 50) / 50.0,
        min(len(required), 10) / 10.0,
    ]


_RERANKER = None
_RERANKER_TRIED = False


def _load_reranker():
    """Learned reranker weights, or None (missing/disabled/rejected)."""
    global _RERANKER, _RERANKER_TRIED
    if _RERANKER_TRIED:
        return _RERANKER
    _RERANKER_TRIED = True
    if os.environ.get("REBAR_RERANKER", "1").strip() == "0":
        return None
    path = os.environ.get("REBAR_RERANKER_WEIGHTS", "").strip() or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "reranker_weights.json")
    try:
        with open(path) as fh:
            w = json.load(fh)
        if w.get("enabled", True) and len(w.get("coef") or []) == 8:
            _RERANKER = w
    except Exception:
        _RERANKER = None
    return _RERANKER


def _apply_reranker(ranked):
    """Rescore discover() candidates with the learned model.

    The logistic probability replaces the lexical score (so turn()'s
    tie logic sees calibrated equality: identical features keep
    identical probabilities and stay tied). Absent a shipped model
    this is a no-op and ranking stays purely lexical.
    """
    w = _load_reranker()
    if not w or len(ranked) < 2:
        return ranked
    top = max(r[0] for r in ranked) or 1.0
    coef, mean, std = w["coef"], w["mean"], w["std"]
    out = []
    for idx, r in enumerate(ranked):
        ent = _CATALOGUE.entries.get(r[2], (None, None))[1]
        x = _rerank_features(r, ent, top)
        z = w["intercept"] + sum(
            c * ((xi - m) / s if s else 0.0)
            for c, xi, m, s in zip(coef, x, mean, std))
        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        out.append((p, r[1], r[2], r[3], r[4], idx))
    out.sort(key=lambda t: (-t[0], t[5]))
    return [(p, nh, n, f, h) for p, nh, n, f, h, _i in out]


def _capability_ok(f, required):
    """Does this function satisfy every requested capability?

    ``read`` reuses the shipped policy classification (a reader-shaped
    name with no write-shaped required argument); ``write`` requires
    positive mutating evidence (a write-shaped required argument or a
    mutating name word). Any other capability is a verbatim stemmed
    token that must appear in the tool's own name or description -
    derived from the spec, never from a word list.
    """
    if not required:
        return True
    hay = None
    for req in required:
        r = str(req).strip().lower()
        if r in ("read", "readonly", "read_only", "reads"):
            if not (_reads_only(f) and not _writes_by_schema(f)):
                return False
        elif r in ("write", "writer", "mutate", "mutating"):
            name_words = set(re.split(r"[^a-z]+", (f.get("name") or "").lower()))
            if not (_writes_by_schema(f) or (name_words & MUTATING_WORDS)):
                return False
        else:
            if hay is None:
                hay = (_stem_tokens(f.get("name"))
                       | _stem_tokens(f.get("description")))
            rt = _stem_tokens(r)
            if rt and not rt <= hay:
                return False
    return True


def discover(text, tools, max_k=10, required_capabilities=None):
    """Progressive discovery over the offered catalogue.

    Returns (ranked, delta): ranked is an adaptive-depth list of
    (score, name_hits, name, fn, hits) tuples with score > 0, delta
    reports catalogue changes since the previous call
    (added/removed/changed tool names) so callers can surface
    tool-list notifications. ``required_capabilities`` filters the
    catalogue before ranking (standalone search_tools operation).
    REBAR_MCP_CATALOGUE=0 restores the legacy fixed-depth behaviour.
    """
    fns = []
    for t in tools or []:
        f = _fn(t)
        if f is not None:
            fns.append(f)
    if not _catalogue_on():
        low = (text or "").lower()
        pool = [f for f in fns if _capability_ok(f, required_capabilities)]
        cands = _shortlist_legacy(text, pool, k=5)
        ranked = sorted(((_score(f, text, low), _name_hits(f, low),
                          f["name"], f, 99) for f in cands),
                        key=lambda r: (-r[0], -r[1], r[2]))
        return [r for r in ranked if r[0] > 0], {"added": [], "removed": [],
                                                  "changed": []}
    delta = _CATALOGUE.update(fns)
    only = None
    if required_capabilities:
        only = {f["name"] for f in fns
                if _capability_ok(f, required_capabilities)}
    ranked = _CATALOGUE.search(text, max_k=max_k, only_names=only)
    ranked = _apply_reranker(ranked)
    if ranked:
        # The learned reranker sees a fixed feature vector. Give the tool-name
        # context a final, bounded say when candidates are close: the noun in
        # "search github repositories" must separate search_repositories from
        # search_issues even if every shared verb scored the same.
        top = max(r[0] for r in ranked)
        close = [r for r in ranked if r[0] >= top - 0.30]
        coverage = {r[2]: _name_coverage_ratio(r[3], text) for r in close}
        _url = URL.search(text or "")
        if any(coverage.values()) or _url:
            adjusted = []
            for r in ranked:
                ratio = coverage.get(r[2], 0.0)
                bonus = 0.40 * ratio + (0.15 if ratio >= 0.999 else 0.0)
                if _url:
                    # argument-shape evidence: a URL can only be the value of
                    # a parameter that requires one, so a tool with a required
                    # `url` outranks a same-named neighbour that takes a target
                    _params = r[3].get("parameters") or {}
                    _req = {str(x).lower()
                            for x in _params.get("required") or []}
                    if "url" in _req:
                        bonus += 0.5
                adjusted.append((r[0] + bonus, r[1], r[2], r[3], r[4]))
            adjusted.sort(key=lambda r: (-r[0], -r[1], r[2]))
            ranked = adjusted
    return ranked, delta


def search_tools(query, tools, required_capabilities=None, limit=10):
    """The internal discovery operation from the roadmap design.

    JSON-shaped in, JSON-shaped out: ranked candidate names with
    scores, plus the catalogue delta since the previous call.
    """
    ranked, delta = discover(query, tools, max_k=limit,
                             required_capabilities=required_capabilities)
    return {
        "operation": "search_tools",
        "query": query,
        "required_capabilities": list(required_capabilities or []),
        "limit": limit,
        "results": [{"name": r[2], "score": r[0], "name_hits": r[1]}
                    for r in ranked],
        "delta": delta,
    }


def shortlist(text, tools, k=10):
    """The few offered functions this turn could plausibly mean.

    Catalogue-backed (see discover()): field-weighted lexical/BM25
    scoring over names, descriptions, schema parameters, examples and
    capabilities, with adaptive depth instead of a fixed five. A
    request sharing no evidence with any tool still yields an empty
    shortlist, so the turn abstains instead of calling something wild.
    ``k`` caps the adaptive depth for legacy callers.
    """
    ranked, _delta = discover(text, tools, max_k=k)
    return [r[3] for r in ranked]


def _after(text, cues, limit=70):
    """The span that follows one of these cues, trimmed at the clause edge."""
    for c in cues:
        m = re.search(r"\b%s\b\s*[:,]?\s+([^,.;!?]{2,%d})"
                      % (re.escape(c), limit), text, re.I)
        if m:
            span = m.group(1).strip()
            return TRAIL.sub("", span).strip() or span
    return None


#: The first word of a SQL statement. Deliberately not `with`: it is an
#: ordinary English word ("the table with the query ...") and would start the
#: span before the statement.
SQL_START = re.compile(r"\b(?:select|pragma|explain|insert|update|delete)\b",
                       re.I)


def _sql_span(text):
    """The SQL statement in the turn, whole, for a query-shaped argument.

    Clause-bounded phrase capture stops at the first comma, which turns
    ``SELECT id, title FROM notes`` into ``SELECT id``. A SQL argument is one
    statement, so it starts at the SQL keyword and runs to the end of what the
    person wrote, minus trailing punctuation and politeness.
    """
    m = SQL_START.search(text or "")
    if not m:
        return None
    span = (text or "")[m.start():].strip().strip("`'\" ")
    span = re.sub(r"\s+(?:please|thanks|thank you)\.?$", "", span, flags=re.I)
    span = span.rstrip(" \t\r\n`'\".,;:")
    return span or None


def _is_sql_arg(name, hint):
    """True when an argument carries a SQL statement rather than a search."""
    if str(name or "").lower() in ("query", "sql", "statement", "sql_query"):
        return True
    return bool(re.search(r"\bsql\b|\bstatement\b", hint or "", re.I))


_CODE_ARG_RE = re.compile(r"\b(?:code|python|script|program)\b", re.I)
_CODE_RUN_RE = re.compile(r"\b(?:run|runs|exec|execute|eval|snippet)\b", re.I)
_RECIPIENT_ARGS = {"to", "cc", "bcc", "from", "reply_to", "recipient",
                   "email", "address"}
_PATH_ARG_RE = re.compile(r"\b(?:path|file|dir|folder|directory)\b", re.I)


def _is_code_arg(name, hint):
    """True when an argument carries executable code, not an error code."""
    h = hint or ""
    return bool(_CODE_ARG_RE.search(h) and _CODE_RUN_RE.search(h))


def _code_span(text):
    """The code the person supplied: a quoted span, else a code cue tail.

    The tail is deliberately taken whole: clause punctuation inside a program
    (``range(1,11)``) is code, not the end of a phrase.  A missing cue returns
    None so an ordinary "what is the code" request keeps its previous-result
    binding instead of swallowing the rest of the sentence.
    """
    m = QUOTED.search(text or "")
    if m:
        return m.group(1).strip() or None
    for cue in ("python", "code", "script", "program"):
        m = re.search(r"\b%s\b\s*[:=]?\s*" % cue, text or "", re.I)
        if not m:
            continue
        span = (text or "")[m.end():].strip()
        span = re.sub(r"\s+(?:please|thanks|thank you)\.?$", "", span,
                      flags=re.I)
        if span:
            return span
    return None


def _email_span(text):
    m = EMAIL.search(text or "")
    return m.group(0) if m else None


def _is_email_arg(name, hint, text):
    low = str(name or "").lower()
    if re.search(r"\be-?mail\b|\bmail\b|\baddress\b|\brecipient\b",
                 hint or "", re.I):
        return True
    return low in _RECIPIENT_ARGS and _email_span(text) is not None


def _is_path_arg(name, hint):
    return (str(name or "").lower() in
            ("path", "file", "filepath", "file_path", "dir", "directory",
             "folder")
            or bool(_PATH_ARG_RE.search(hint or "")))


def _path_span(text):
    m = QUOTED.search(text or "")
    if m and re.search(r"[/\\]", m.group(1)):
        return m.group(1).strip().rstrip(".,;:")
    m = PATHISH.search(text or "")
    if m:
        return m.group(1).rstrip(".,;:")
    return None


def _typed_string_span(name, hint, text):
    """A whole-span value for an argument whose type has its own grammar.

    Clause-bounded phrase capture is right for titles and subjects, but it
    cuts code at the first comma, SQL at its first comma, and a dotted path
    at its first dot.  These arguments get their type's own span, shared by
    the Rust and Python binder paths so both bind the same value.
    """
    if _is_sql_arg(name, hint):
        span = _sql_span(text)
        if span:
            return span
    if _is_code_arg(name, hint):
        span = _code_span(text)
        if span:
            return span
    if _is_email_arg(name, hint, text):
        span = _email_span(text)
        if span:
            return span
    if _is_path_arg(name, hint):
        span = _path_span(text)
        if span:
            return span
    return None


def _phrase(text, hint=""):
    """A contiguous span of the user's own words, for a plain string argument.

    Contiguous on purpose: the value has to be something the user actually
    said, not a sentence assembled out of their vocabulary.
    """
    m = QUOTED.search(text)
    if m:
        return m.group(1).strip()
    if GLOB_HINT.search(hint or ""):
        # A pattern argument takes the wildcard the person typed. Falling
        # through to the path branch below bound `/tmp` as search_files'
        # glob because its description mentions "files".
        m = GLOB.search(text)
        if m:
            return m.group(1).rstrip(".,;:")
    if re.search(r"path|file|dir|folder", hint, re.I):
        m = PATHISH.search(text)
        if m:
            return m.group(1).rstrip(".,;:")
    if re.search(r"repo|repository|project", hint, re.I):
        m = REPOISH.search(text)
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


#: Arguments that address something inside a page or a list, never a URL.
#: A description that merely mentions "page" used to hand the URL to a
#: snapshot's `target`, which the server then rejected.
_NEVER_URL_ARGS = {"target", "ref", "element", "selector", "index", "depth",
                   "filename", "tab"}


def _extract_python(ctl, text, f, refused=None):
    """Schema-typed arguments, every one a substring of what the user said.

    Returns (args, missing). When a required argument cannot be found, the
    caller must refuse: a call with a guessed subject is worse than no call.

    `refused` is an optional list that receives one record per value the copy
    gate dropped: the argument's name, the value, and why. Leaving it out
    changes nothing, which is what makes it safe to leave off. Passing it lets
    a caller tell "the person did not say it" apart from "the person said
    something else and the gate would not pass it on" - today both are the same
    silence - and a third party can check each record without trusting the
    caller, because the claim in every one is simply that the text does not
    contain the value (plan sections 2.14 and 10.10).
    """
    params = f.get("parameters") or {}
    props = params.get("properties") or {}
    required = params.get("required") or []
    args = {}
    used_numbers = set()   # spans of numeric matches already bound
    used_values = set()    # path/glob values already bound to another argument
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
                # Each numeric parameter takes the next number the person
                # said, in order: "add numbers 3 and 4" is 3 then 4, never
                # 3 twice.  Reusing the first match for every parameter
                # silently changed the meaning of a multi-number request.
                for m in RE_NUM.finditer(text):
                    if (m.start(), m.end()) not in used_numbers:
                        used_numbers.add((m.start(), m.end()))
                        raw = m.group(1)
                        break
            if raw is not None:
                val = float(raw) if ("." in raw or typ == "number") else int(raw)
        if val is None and typ == "boolean":
            val = _bool(text, ps)
        if val is None and typ == "string":
            low_name = name.lower()
            cue_span = None
            if low_name in FIELD_CUES:
                cue_span = _after(text, FIELD_CUES[low_name])
            whole_span = _typed_string_span(name, hint, text)
            if whole_span:
                # code/SQL/email/path are one argument each: the
                # clause-bounded span would stop inside them
                val = whole_span
            elif EMAIL.search(text) and re.search(r"mail|address", hint, re.I):
                val = EMAIL.search(text).group(0)
            elif (URL.search(text)
                  and low_name not in _NEVER_URL_ARGS
                  and re.search(r"url|link|href|endpoint", hint, re.I)):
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
            elif cue_span is not None:
                # "assign to sam", "labelled urgent", "saying the login page
                # returns 500" - the argument has its own way of being said
                val = cue_span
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
        if isinstance(val, str) and name.lower() in _NEVER_URL_ARGS:
            # an element/list argument never takes a piece of a URL: the
            # number in `http://127.0.0.1:8765/` is not a snapshot target
            _u = URL.search(text)
            if _u is not None and val and val in _u.group(0):
                continue
        if isinstance(val, str) and ("/" in val or "*" in val or "?" in val):
            # One path or pattern is one argument: letting the same span fill
            # both `path` and `pattern` silently narrowed the call.
            key = val.strip().lower()
            if key in used_values:
                if refused is not None:
                    refused.append({"argument": name, "value": val,
                                    "why": "already bound to another argument"})
                continue
        else:
            key = None
        if isinstance(val, str) and not derived:
            # the doctrine: an argument the user never said is not an argument.
            # a canonical date or time is exempt because it is the model's own
            # reading of a span the user did say - the copy gate's exemption
            if val.lower() not in text.lower():
                if refused is not None:
                    refused.append({"argument": name, "value": val,
                                    "why": "not a span of what the user said"})
                continue
        if key is not None:
            used_values.add(key)
        args[name] = val
    missing = [r for r in required if r not in args]
    return args, missing


def _repair_typed_spans(text, f, args, missing):
    """Replace a truncated typed argument with its whole-span value.

    The Rust binder owns the general span strategy; this is the narrow
    parity repair for arguments whose grammar the clause splitter cannot
    represent.  It only ever fills an argument from a span of the user's own
    text, so it adds no authority and no invented value.
    """
    props = ((f.get("parameters") or {}).get("properties") or {})
    changed = []
    for name, ps in props.items():
        if not isinstance(ps, dict):
            ps = {}
        hint = "%s %s" % (name, ps.get("description") or "")
        val = _typed_string_span(name, hint, text)
        if val is None or args.get(name) == val:
            continue
        args[name] = val
        changed.append(name)
        missing[:] = [m for m in missing if m != name]
    return args, missing, changed


def bind_arguments(ctl, text, f, previous_results=None,
                   allow_defaults=False):
    """Rust schema binder: typed IR with per-argument provenance.

    Returns the IR dict, or None when the kernel is unavailable or
    rejects the spec - callers fall back to _extract_python.
    `previous_results` are prior tool-result texts an argument may
    legitimately be copied from (provenance: previous_result);
    schema defaults bind only when allow_defaults is set.
    """
    lib = _core_lib()
    if lib is None or getattr(lib, "rb_bind_arguments", None) is None:
        return None
    import ctypes
    import datetime

    def arr(t, vals):
        a = (t * max(1, len(vals)))()
        for i, v in enumerate(vals):
            a[i] = v
        return a

    try:
        spec = json.dumps(f).encode("utf-8")
        body = (text or "").encode("utf-8")
        prevs = [str(p).encode("utf-8") for p in (previous_results or [])]
        blob = b"".join(prevs)
        off = [0]
        for p in prevs:
            off.append(off[-1] + len(p))
        today = datetime.date.today().isoformat().encode("utf-8")
        out_buf = ctypes.POINTER(ctypes.c_uint8)()
        out_len = ctypes.c_size_t(0)
        rc = lib.rb_bind_arguments(
            arr(ctypes.c_uint8, spec), len(spec),
            arr(ctypes.c_uint8, body), len(body),
            arr(ctypes.c_uint8, blob), len(blob),
            arr(ctypes.c_uint32, off), len(prevs),
            1 if allow_defaults else 0,
            arr(ctypes.c_uint8, today), len(today),
            ctypes.byref(out_buf), ctypes.byref(out_len))
        if rc != 0:
            return None
        if out_len.value > 16_777_216:
            lib.rb_free_u8(out_buf, out_len.value)
            return None
        data = ctypes.string_at(out_buf, out_len.value)
        lib.rb_free_u8(out_buf, out_len.value)
        return json.loads(data.decode("utf-8"))
    except Exception:
        return None


def extract(ctl, text, f, refused=None):
    """Rust binder first (REBAR_RUST_BIND=0 forces the Python path)."""
    if os.environ.get("REBAR_RUST_BIND", "1").strip() != "0":
        ir = bind_arguments(ctl, text, f)
        if ir is not None:
            if refused is not None:
                for d in ir.get("diagnostics", []):
                    refused.append({"argument": d.get("property"),
                                    "value": None,
                                    "why": d.get("reason")})
            invalid = set(ir.get("invalid") or [])
            args = {k: v["value"] for k, v in ir["arguments"].items()
                    if k not in invalid}
            missing = list(ir["missing_required"]) + [
                p for p in ir.get("invalid", [])
                if p not in ir["missing_required"]]
            args, missing, _changed = _repair_typed_spans(
                text, f, args, missing)
            return args, missing
    return _extract_python(ctl, text, f, refused)


def _previous_results(messages):
    out = []
    for m in messages or []:
        if isinstance(m, dict) and m.get("role") == "tool":
            c = m.get("content")
            out.append(c if isinstance(c, str)
                       else json.dumps(c, default=str))
    return out


def _approved_defaults(ctl):
    if os.environ.get("REBAR_MCP_APPROVED_DEFAULTS", "").strip().lower() \
            in ("1", "true", "on", "yes"):
        return True
    try:
        d = ctl._settings_load() or {}
        return d.get("mcp_approved_defaults") is True
    except Exception:
        return False


def _last_tool_message(messages):
    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "tool":
            return m
        if isinstance(m, dict) and m.get("role") == "user":
            return None
    return None


def _result_text(msg):
    """Full structured text of a tool result (no 500-char truncation).

    structuredContent is preserved verbatim as JSON; plain content
    passes through whole up to a generous cap, with any cut counted.
    This text is also what later steps bind from (previous_result),
    so truncating it would silently change what can be bound.
    """
    c = msg.get("content") if isinstance(msg, dict) else msg
    if isinstance(c, dict) and "structuredContent" in c:
        body = json.dumps(c["structuredContent"], ensure_ascii=False,
                          default=str)
    elif isinstance(c, str):
        body = c.strip()
    elif c is None:
        body = ""
    else:
        body = json.dumps(c, ensure_ascii=False, default=str).strip()
    if not body:
        return "The tool came back empty."
    if len(body) <= 8000:
        return body
    return body[:8000].rstrip() + " ... (truncated %d chars)" % (
        len(body) - 8000)


def _summarise(msg):
    return _result_text(msg)


def _make_call(f, args, text):
    digest = hashlib.sha1(("%s:%s" % (f["name"], text)).encode("utf-8")).hexdigest()
    return {"id": "call_rebar_%s" % digest[:12],
            "type": "function",
            "function": {"name": f["name"],
                         "arguments": json.dumps(args, ensure_ascii=False)}}


_ENTITY_PARAMS = {
    "owner", "org", "organization", "user", "username", "login", "account",
    "repo", "repository", "project", "namespace",
}


def _label_entity(text, labels):
    """Read `owner forgejo` / `repo: forgejo` as one short entity value.

    The generic phrase binder treats everything after a cue as the value, so
    "owner forgejo repo forgejo" became owner="forgejo repo forgejo". A named
    entity is one token, not the rest of the sentence.
    """
    for label in labels:
        m = re.search(
            r"\b%s\b\s*(?:(?:is|for|named|called|of)\b|[:=])?\s*[\"'`]?"
            r"([A-Za-z0-9_.@/-]+)" % re.escape(label), text, re.I)
        if m:
            value = m.group(1).strip(".,;:!?\"'`")
            if value and value.lower() not in _ENTITY_PARAMS:
                return value
    return None


def _repair_entities(text, f, args, missing, sources, messages):
    """Correct or fill structured entity arguments from the turn and context.

    This is deliberately a repair layer, not a generator: every value comes
    from the current user sentence or an earlier user message. It fixes the
    common owner/repo pair and prevents a labelled value from swallowing the
    following argument.
    """
    params = f.get("parameters") or {}
    props = params.get("properties") or {}
    if not isinstance(props, dict) or not props:
        return args, missing, sources
    args = dict(args or {})
    missing = list(missing or [])
    raw = text or ""

    def put(name, value, source="your words"):
        if name not in props or value in (None, ""):
            return
        args[name] = value
        sources[name] = source
        while name in missing:
            missing.remove(name)

    pair = None
    if "owner" in props and ("repo" in props or "repository" in props):
        pair = REPOISH.search(raw)
    if pair:
        put("owner", pair.group(1).split("/")[0])
        repo_name = pair.group(1).split("/", 1)[1]
        put("repo" if "repo" in props else "repository", repo_name)

    for name in list(props):
        if name.lower() not in _ENTITY_PARAMS:
            continue
        labels = ["repo", "repository"] if name.lower() in (
            "repo", "repository") else [name]
        value = _label_entity(raw, labels)
        if value is not None:
            put(name, value)

    # "state: open", "closed issues", "all issues"
    if "state" in props:
        low = raw.lower()
        for state in ("open", "closed", "all"):
            if re.search(r"\b%s\b" % state, low):
                put("state", state)
                break
        if args.get("state") not in ("open", "closed", "all"):
            args.pop("state", None)

    # Never leave an enum argument holding a sentence fragment.
    for name, ps in props.items():
        enum = ps.get("enum") if isinstance(ps, dict) else None
        if name in args and isinstance(enum, list) and enum and args[name] not in enum:
            args.pop(name, None)

    # A previous turn can supply a follow-up's entity ("same repo", "its
    # issues"). Only reuse values the user actually wrote earlier.
    still = [m for m in missing if m in _ENTITY_PARAMS]
    if still and messages:
        previous = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and content != raw:
                previous.append(content)
        context = "\n".join(previous[-3:])
        old_pair = REPOISH.search(context) if context else None
        if old_pair:
            put("owner", old_pair.group(1).split("/")[0], "previous_result")
            put("repo" if "repo" in props else "repository",
                old_pair.group(1).split("/", 1)[1], "previous_result")
        for name in list(still):
            if name in ("owner", "repo", "repository"):
                continue
            value = _label_entity(context, [name])
            if value is not None:
                put(name, value, "previous_result")

    # Last-resort cleanup for a value that still spans a following label.
    for name in ("owner", "repo", "repository", "org", "organization",
                 "user", "login", "account", "project"):
        value = args.get(name)
        if isinstance(value, str) and re.search(
                r"\s+(owner|repo|repository|org|state)\b", value, re.I):
            args[name] = value.split()[0]
    return args, missing, sources


def _bind_call(ctl, text, f, messages):
    """Bind arguments for the chosen tool. Returns
    (args, missing, sources, refused); shared by turn() and the
    multi-step planner (mcp_plan)."""
    refused = []
    sources = {}
    ir = None
    if os.environ.get("REBAR_RUST_BIND", "1").strip() != "0":
        ir = bind_arguments(ctl, text, f,
                            previous_results=_previous_results(messages),
                            allow_defaults=_approved_defaults(ctl))
    if ir is not None:
        for d in ir.get("diagnostics", []):
            refused.append({"argument": d.get("property"), "value": None,
                            "why": d.get("reason")})
        _invalid = set(ir.get("invalid") or [])
        args = {k: v["value"] for k, v in ir["arguments"].items()
                if k not in _invalid}
        missing = list(ir["missing_required"]) + [
            p for p in ir.get("invalid", [])
            if p not in ir["missing_required"]]
        sources = {k: v.get("source") for k, v in ir["arguments"].items()}
        args, missing, _changed = _repair_typed_spans(
            text, f, args, missing)
        for _name in _changed:
            sources[_name] = "user_text"
        args, missing = _drop_optional_invalid(
            args, missing, f, _invalid, refused)
        args, missing = _drop_repeated_list(args, missing)
    else:
        args, missing = _extract_python(ctl, text, f, refused=refused)
    args, missing, sources = _repair_entities(
        text, f, args, missing, sources, messages)
    args, missing = _drop_duplicate_paths(args, missing, f)
    return args, missing, sources, refused


def _drop_optional_invalid(args, missing, f, invalid, refused):
    """An optional argument bound to an invalid value is not missing.

    The binder sometimes binds the tail of a sentence to an optional enum
    ("context protocol" into a snippet/full switch), marks it invalid, and
    the call is then refused although the person asked for none of it. The
    server's default is the honest choice; a required argument stays
    missing so the call still refuses rather than guesses.
    """
    required = set((f.get("parameters") or {}).get("required") or [])
    drop = {name for name in (invalid or []) if name not in required}
    for name in sorted(drop):
        refused.append({"argument": name, "value": None,
                        "why": "optional argument bound to an invalid value"})
    return args, [name for name in missing if name not in drop]


def _drop_repeated_list(args, missing):
    """One span, one argument: a one-element string list repeating another
    argument's exact value was bound from the same words (a paper query
    also landing in a category filter)."""
    scalars = {v for v in args.values() if isinstance(v, str) and v}
    for name, val in list(args.items()):
        if (isinstance(val, list) and len(val) == 1
                and isinstance(val[0], str) and val[0] in scalars):
            args.pop(name)
    return args, missing


def _drop_duplicate_paths(args, missing, f):
    """One path, one argument: keep the most explicit binding of it.

    A schema with `repo_path` and `object` used to bind both from a single
    ``/etc/hostname`` (one as the path, one as the repo pair), so the call
    looked complete though the person had named one thing. The value that
    starts with an explicit path marker wins; the other argument becomes
    missing, which is what lets the caller refuse or re-rank honestly.
    """
    params = f.get("parameters") or {}
    required = set(params.get("required") or [])
    best = {}
    for name, val in args.items():
        if not isinstance(val, str) or "/" not in val:
            continue
        key = val.strip().lower().lstrip("./")
        explicit = val.lstrip()[:1] in ("/", "~", ".")
        cur = best.get(key)
        if cur is None or (explicit and not cur[1]):
            best[key] = (name, explicit)
    drop = set()
    for key, (name, _explicit) in best.items():
        for other, val in args.items():
            if other == name or not isinstance(val, str) or "/" not in val:
                continue
            if val.strip().lower().lstrip("./") == key:
                drop.add(other)
    if not drop:
        return args, missing
    kept = {k: v for k, v in args.items() if k not in drop}
    gone = [k for k in drop if k in required]
    return kept, list(missing) + [k for k in gone if k not in missing]


def _host_for(ctl):
    """Configured MCP host for this controller, or None.

    Built once from settings (`mcp_servers`) and cached on the
    controller; connect failures are cached as a sentinel so a dead
    server is not respawned every turn. The pin delta from connect
    is stashed for the next turn trace to surface.
    """
    host = getattr(ctl, "_mcp_host", None)
    if host is False:
        return None
    if host is not None:
        return host
    try:
        settings = ctl._settings_load() or {}
    except Exception:
        return None
    servers = settings.get("mcp_servers") or []
    if not servers:
        return None
    try:
        import mcp_host
        data_root = getattr(ctl, "data", None) or "."
        host = mcp_host.Host(
            servers, pins_path=os.path.join(data_root, "mcp_pins.json"))
        host.connect_all()
    except Exception as e:
        ctl._mcp_host = False
        # The turn has no other way to say that configured servers are gone:
        # a refused pin change used to disable every host tool in silence.
        ctl._mcp_host_error = str(e)
        sys.stderr.write("mcp: host unavailable: %s\n" % e)
        return None
    ctl._mcp_host = host
    if any(host.last_delta.values()):
        ctl._mcp_host_delta = host.last_delta
    # The semantic auto-train hook is opt-in and lives in the organ layer;
    # a host catalogue that appeared after the last registry change is new
    # routing vocabulary, so hand it to that path when the flag is on. The
    # call is guarded and never changes the MCP turn's outcome.
    if os.environ.get("REBAR_SEMANTIC_AUTOROUTE") == "1":
        ctl._mcp_semantic = request_semantic_update(ctl)
    return host


def semantic_tools(ctl):
    """The host catalogue as plain specs, for the semantic auto-train."""
    try:
        host = _host_for(ctl)
    except Exception:                            # pragma: no cover - defensive
        return []
    return host.catalogue() if host is not None else []


def request_semantic_update(ctl):
    """Opt-in: merge this host's MCP catalogue into the semantic tool map.

    Returns None when the flag is off; otherwise the scheduler's status dict
    (which is ``scheduled``, ``already_running`` or an honest refusal). Never
    raises into the MCP path and never claims training ran when torch is
    absent: the status carries ``torch_available``.
    """
    if os.environ.get("REBAR_SEMANTIC_AUTOROUTE") != "1":
        return None
    try:
        from organ import semantic_autotrain as _at
    except Exception as exc:                     # pragma: no cover - optional
        return {"scheduled": False,
                "reason": "semantic_autotrain unavailable: %s" % exc}
    try:
        tools = dict(getattr(ctl, "tools", {}) or {})
        mcp_tools = semantic_tools(ctl)
        if not mcp_tools:
            return {"scheduled": False, "reason": "no MCP tools",
                    "torch_available": _at.torch_available()}
        res = _at.request_update(tools, mcp_tools=mcp_tools)
        if isinstance(res, dict):
            res.setdefault("mcp_tools", len(_at.mcp_tool_specs(mcp_tools)))
        return res
    except Exception as exc:                     # pragma: no cover - defensive
        return {"scheduled": False, "reason": "mcp semantic hook error: %s" % exc}


def _host_execute(ctl, call, permit=None):
    """Execute a proposed call on a routed MCP host server, if any.

    Returns a synthetic tool message dict, or None when the tool is
    not host-routed (the harness executes it as before).
    """
    host = _host_for(ctl)
    if host is None:
        return None
    fn = (call or {}).get("function") or {}
    name = fn.get("name") or ""
    if name not in host.routes:
        return None
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        args = {}
    call_id = (call or {}).get("id")
    try:
        from mcp_validate import validate_call
        specs = getattr(host, "specs", {}) or {}
        problem = validate_call(name, args, specs.get(name))
    except Exception as e:                       # pragma: no cover - defensive
        problem = "validator error: %s" % e
    if problem:
        msg = {"role": "tool",
               "content": "Error: invalid arguments for %s: %s"
                          % (name, problem),
               "isError": True}
        if call_id:
            msg["tool_call_id"] = call_id
        return msg
    try:
        result = host.call(name, args, permit=permit)
    except Exception as e:
        return {"role": "tool", "content": "Error: %s" % e, "isError": True}
    # An error result's readable explanation is in content; preferring
    # structuredContent there would hide the server's error message.
    if result.get("isError"):
        content = result.get("content") or result.get("structuredContent")
    else:
        content = result.get("structuredContent")
    if content is None:
        content = result.get("content") or ""
    msg = {"role": "tool", "content": content}
    if call_id:
        msg["tool_call_id"] = call_id
    if result.get("isError"):
        msg["isError"] = True
    return msg


def _host_drive(ctl, res, tools, messages, allow=None, harmless=None,
                permit=None):
    """Execute host-routed calls in-process, advancing plans inline."""
    for _ in range(10):
        calls = (res or {}).get("tool_calls") or []
        if not calls:
            return res
        host = _host_for(ctl)
        if host is None:
            return res
        routed = [
            ((call or {}).get("function") or {}).get("name") in host.routes
            for call in calls
        ]
        if not all(routed):
            # A mixed batch has no single execution owner.  Leave it to the
            # harness unchanged; single calls keep the old host fast path.
            if not (len(calls) == 1 and routed[0]):
                return res
        if len(calls) == 1:
            executed = [_host_execute(ctl, calls[0], permit=permit)]
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(
                    max_workers=min(4, len(calls)),
                    thread_name_prefix="rebar-mcp") as pool:
                executed = list(pool.map(
                    lambda call: _host_execute(ctl, call, permit=permit),
                    calls))
        if any(item is None for item in executed):
            return res
        if getattr(ctl, "_mcp_plan", None) is not None:
            import mcp_plan as _mp
            res = _mp.plan_advance(ctl, executed, tools, messages,
                                   allow=allow, harmless=harmless,
                                   permit=permit)
            continue
        if len(executed) == 1:
            return {"content": _result_text(executed[0]),
                    "tool_calls": None,
                    "executed": [calls[0]],
                    "trace": (res.get("trace") or "")
                             + " Executed via MCP host."}
        return {"content": "\n".join(_result_text(item) for item in executed),
                "tool_calls": None,
                "executed": list(calls),
                "trace": (res.get("trace") or "")
                         + " Executed %d calls via MCP host in parallel."
                         % len(executed)}
    return res


def _bind_alternative(ctl, text, f, ranked, messages, max_tries=3):
    """The next ranked tool that binds every required argument, or None.

    A generic name word ("show", "search") can put a tool first whose own
    required arguments the turn never supplies; refusing there answered
    nothing even though a lower-ranked tool could serve the request exactly.
    Only a candidate in the same risk tier is substituted, and never when the
    person named the first tool distinctively: a refusal is still the answer
    to an explicit name.
    """
    named = [w for w in explicit_tool_context(text, f["name"])
             if w not in READ_ONLY_WORDS]
    if named:
        return None
    risk = tool_risk(f)
    tried = 0
    for row in ranked[1:]:
        cand = row[3]
        if cand["name"] == f["name"] or tool_risk(cand) != risk:
            continue
        tried += 1
        args, missing, sources, refused = _bind_call(ctl, text, cand, messages)
        if not missing:
            return cand, args, sources, refused
        if tried >= max_tries:
            break
    return None


def turn(ctl, text, tools, messages, allow=None, harmless=None, permit=None):
    """Decide one turn over the harness's own tool list.

    Returns None to leave the turn to the record tools, or a dict with
    `content`, `tool_calls` and `trace`. `harmless` carries the operator's
    own declarations of functions that cannot change anything, which is how a
    reader with a write-shaped argument gets past a screen that fails closed.
    """
    if getattr(ctl, "_mcp_plan", None) is not None:
        import mcp_plan as _mp
        _backs = _mp.gather_results(ctl._mcp_plan, messages)
        if _backs:
            _res = _mp.plan_advance(ctl, _backs, tools, messages,
                                    allow=allow, harmless=harmless,
                                    permit=permit)
            return _host_drive(ctl, _res, tools, messages, allow, harmless,
                               permit=permit)
    back = _last_tool_message(messages)
    if back is not None:
        # a tool result is evidence to report, never a request to route again;
        # without this the model would re-decide the same user text forever
        return {"content": _summarise(back), "tool_calls": None,
                "trace": "A tool result came back, so this turn reports it "
                         "instead of deciding again."}
    text = (text or "").strip()
    if not text:
        return None
    blocked = secret_turn_gate(text)
    if blocked is not None:
        return blocked
    offered = (list(tools or []) if permit is not None
               else (allowed(tools, allow, harmless) if tools else []))
    _host = _host_for(ctl)
    if _host is not None:
        _hspecs = _host.catalogue()
        if permit is None:
            # No profile permit: the legacy allowlist still applies, and
            # with no allowlist at all the read-only screen does. Adding
            # host tools unfiltered made a configured host the one catalogue
            # the default policy did not cover.
            _hspecs = allowed(_hspecs, allow, harmless)
        _have = {(_fn(t) or {}).get("name") for t in offered}
        offered = list(offered) + [
            s for s in _hspecs if s["function"]["name"] not in _have]
    if permit is not None:
        # A blocked tool the turn explicitly names must still be refused, but
        # only when the request names nothing the organ's own tools can serve:
        # "read the documents in <dir>" names `bash` in the shipped catalogue
        # and was answered with the shell instead of the documents. With no
        # downstream lane able to take the turn, nothing here answers it, so
        # the refusal belongs at the point the pipeline decides.
        # A refusal is for the NAME a person typed, never for a capability a
        # description happens to mention: a tool whose description is broad
        # ("run any shell command") lists destructive verbs it supports, and
        # the derived risk then answered "not permitted" for a request that
        # named no such tool. Only a tool whose own name is destructive is a
        # refusal, and a same-name competitor (read wins over read_file) is
        # not one either.
        strong = []
        for t in offered:
            f = _fn(t)
            if f is None or permit(f):
                continue
            ratio = _name_coverage_ratio(f, text)
            name_words = _word_set(str(f.get("name") or ""))
            if ratio < 0.65 or not (name_words & DESTRUCTIVE_WORDS):
                continue
            strong.append((ratio, f))
        # A ranked tie is not a naming: the shipped catalogue carries a plain
        # `bash` and a plain `read`, both matching this request at the same
        # coverage, and refusing on the alphabetical winner answered "bash" to
        # people asking to read documents. Only an outright win is a refusal.
        if strong:
            strong.sort(key=lambda item: -item[0])
            if len(strong) > 1 and strong[1][0] == strong[0][0]:
                strong = []
        if strong:
            blocked_name = strong[0][1]["name"]
            return {
                "content": "`%s` matches, but the current MCP access profile "
                           "does not permit it. Change the profile if you want "
                           "to allow this tool." % blocked_name,
                "tool_calls": None,
                "trace": "%s was the named match but the active profile "
                         "blocked it; refused rather than substituting a "
                         "different tool." % blocked_name,
            }
        offered = [t for t in offered if permit(_fn(t))]
    if not offered:
        return None
    if allow is not None and not offered:
        # configured and nothing matched: say so rather than silently behaving
        # as if the harness had offered nothing
        return {"content": "", "tool_calls": None,
                "trace": "The harness offered %d tools, but the allowlist (%s) "
                         "permits none of them." % (len(tools),
                                                    ", ".join(allow) or "empty")}
    if os.environ.get("REBAR_MCP_PLAN", "1").strip() != "0":
        import mcp_plan as _mp
        if _mp.parallel_enabled():
            _pclauses = _mp.decompose_parallel(text)
            if len(_pclauses) > 1:
                _started = _mp.start_parallel(
                    ctl, _pclauses, offered, harmless=harmless)
                if _started is not None:
                    return _host_drive(ctl, _started, tools, messages,
                                       allow, harmless, permit=permit)
        _clauses = _mp.decompose(text)
        if len(_clauses) > 1:
            _started = _mp.start_plan(ctl, _clauses, offered)
            if _started is not None:
                return _host_drive(ctl, _started, tools, messages,
                                   allow, harmless, permit=permit)
    ranked, delta = discover(text, offered)
    if not ranked:
        return None
    top = ranked[0]
    # a tie only counts as a tie when the name evidence matches too: two tools
    # sharing description words is not the same as two plausible answers
    best = [r for r in ranked if r[0] == top[0] and r[1] == top[1]]
    if len(best) > 1:
        names = [r[2] for r in best]
        return {"content": "Which did you mean: %s?" %
                " or ".join(names[:4]),
                "tool_calls": None,
                "trace": "Two offered tools scored the same (%s); asked "
                         "rather than pick one." % ", ".join(names)}
    f = top[3]
    if len(best) == 1 and permit is not None and not permit(f):
        # Only a destructive name is a refusal: everything else yields the
        # turn to the organ's own tools, which answer or refuse with a reason.
        words = _word_set(" ".join((str(f.get("name") or ""),
                                    str(f.get("description") or ""))))
        if not words & DESTRUCTIVE_WORDS:
            return None
        return {"content": "`%s` matches, but the current MCP access profile "
                          "does not permit it. Change the profile if you want "
                          "to allow this tool." % f["name"],
                "tool_calls": None,
                "trace": "%s was the best match but the active profile "
                         "blocked it; refused rather than substituting a "
                         "different tool." % f["name"]}
    args, missing, sources, refused = _bind_call(ctl, text, f, messages)
    if missing:
        alt = _bind_alternative(ctl, text, f, ranked, messages)
        if alt is None:
            return {"content": "", "tool_calls": None,
                    "trace": "%s was the best match but %s could not be found in "
                             "your words; refused rather than guessed."
                             % (f["name"], ", ".join(missing))}
        first, first_missing = f["name"], list(missing)
        f, args, sources, refused = alt
        rebind_note = ("%s matched the words first but could not supply %s; "
                       "%s binds every argument."
                       % (first, ", ".join(first_missing), f["name"]))
        missing = []
    else:
        rebind_note = ""
    call = _make_call(f, args, text)
    # the trace is the only account the person is given, so it may not claim more than
    # the gate enforced. A dropped value used to be covered by "every argument came from
    # your words", which was true of the arguments and false of the turn: a required
    # field that never landed is in `missing` and refuses the call, but an optional one
    # silently narrowed it (plan section 2.29)
    if any(s in ("previous_result", "approved_default")
           for s in sources.values()):
        trace = ("Offered %d harness tools; %s won the shortlist; "
                 "arguments are bound with provenance."
                 % (len(offered), f["name"]))
    else:
        trace = ("Offered %d harness tools; %s won the shortlist and every "
                 "argument came from your words."
                 % (len(offered), f["name"]))
    if rebind_note:
        trace = "Offered %d harness tools; %s" % (len(offered), rebind_note)
    if refused:
        trace = ("Offered %d harness tools; %s won the shortlist, but %s could not "
                 "be passed on, so the call goes out narrower than what you said."
                 % (len(offered), f["name"],
                    ", ".join("%s (%r: %s)" % (r["argument"], r["value"], r["why"])
                              for r in refused)))
    if any(s == "previous_result" for s in sources.values()):
        trace += " One argument came from a previous tool result."
    if any(s == "approved_default" for s in sources.values()):
        trace += " One argument used an approved default."
    if delta["added"] or delta["removed"] or delta["changed"]:
        trace += (" Tool catalogue changed (+%d -%d ~%d); index and "
                  "schemas refreshed."
                  % (len(delta["added"]), len(delta["removed"]),
                     len(delta["changed"])))
    _hd = getattr(ctl, "_mcp_host_delta", None)
    if _hd:
        trace += (" MCP host catalogue changed (+%d -%d ~%d); pin "
                  "diff reviewed." % (len(_hd["added"]),
                                       len(_hd["removed"]),
                                       len(_hd["changed"])))
        ctl._mcp_host_delta = None
    return _host_drive(ctl, {"content": "", "tool_calls": [call],
                             "trace": trace},
                       tools, messages, allow, harmless, permit=permit)
