"""Read-only screening, risk profiles and tool allow-lists."""
from core_py.loud import fell_back as _fell_back
import fnmatch

import os

import re

import unicodedata
from .primitives import STOP, _fn, _stem, _stem_tokens

READ_ONLY_WORDS = {"read", "list", "search", "find", "get", "show", "stat",
                   "info", "status", "describe", "lookup", "query", "fetch",
                   "view", "output", "log",
                   # Pure operations observed on real servers: they return a
                   # computed or listed value and change nothing outside the
                   # call (git_diff, convert_time, echo, counting helpers).
                   # "diff" also names the verb of a comparison, never a write.
                   "diff", "convert", "echo", "compare", "count",
                   "calculate", "compute", "estimate"}
# A tool whose name declares nothing is unknown, and unknown is a write: one
# server's tool is not read-only because someone recognised its name. An
# operator who trusts it names it in mcp_allow or declares it harmless.

SENSITIVE_WORDS = {"secret", "secrets", "credential", "credentials",
                   "password", "passwords", "token", "tokens", "apikey",
                   "api_key", "private_key"}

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

MUTATING_ARGS = {
    "content", "body", "payload", "data", "text", "cmd", "command", "script",
    "sql", "code", "dest", "destination", "value", "values",
    "patch", "diff", "base64", "source",
}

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
        _fell_back()
        return []
    got = d.get("mcp_harmless")
    if isinstance(got, list):
        return [str(x).strip() for x in got if str(x).strip()]
    if isinstance(got, str):
        return [x.strip() for x in got.split(",") if x.strip()]
    return []

DEFAULT_ALLOW = ("*_read*", "*_read", "*_list*", "*_search*", "*_get*",
                 "get_*", "*_find*", "*_stat*", "*_info*", "*_status*",
                 "*_describe*", "*_output*", "*_view*", "*_show*",
                 "*_lookup*", "*_query*")

DESTRUCTIVE_WORDS = {
    "delete", "remove", "drop", "purge", "destroy", "wipe", "truncate",
    "revoke", "uninstall", "format", "nuke", "erase", "terminate", "kill",
    "overwrite", "reset", "clear", "prune",
}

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
        _fell_back()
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
        _fell_back()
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
