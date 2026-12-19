"""Per-request language scope for a server that serves several languages.

The install's language is not the session's language. One server can hold a
Spanish-speaking member and an English-speaking one at the same time, and the
organisation archive both search is indexed for every language at once. This
module holds the one per-turn value as a context variable - never a process
global - so two threads handling two people cannot read each other's choice.

What the scope does *not* do is change retrieval: what an archive returns for
a query is a property of the archive and the query, not of who asked. The
locale only decides the language of the agent's own wording.

A code is a language subtag: "es", "es-UY" and "ES_uy" all scope to "es".
An unsupported or malformed value is ignored (the turn keeps the install
default) instead of failing a request over a display preference.
"""
import contextlib
import contextvars
import os
import sys

try:
    from core_py import language_packs as _LP
except ImportError:  # flat script path: make the repository root importable
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from core_py import language_packs as _LP

# The set is pack data, never a tuple maintained beside the packs: a language
# becomes a locale by declaring `"locale": {"supported": true}`.
SUPPORTED = _LP.supported_locales() or ("en",)
DEFAULT = _LP.default_locale() if _LP.default_locale() in SUPPORTED else "en"
HEADER = "X-Rebar-Locale"

_current = contextvars.ContextVar("rebar_locale", default=None)


def normalize(code):
    """A supported language subtag, or None when the value is not one."""
    if not isinstance(code, str):
        return None
    primary = code.strip().lower().replace("_", "-").split("-")[0]
    return primary if primary in SUPPORTED else None


def from_request(headers=None, body=None):
    """The locale one request asks for: header first, then the JSON body."""
    got = None
    if headers is not None:
        try:
            got = headers.get(HEADER) or headers.get(HEADER.lower())
        except AttributeError:
            got = None
    if got is None and isinstance(body, dict):
        got = body.get("locale") or body.get("language")
    return normalize(got)


def current():
    """The locale scoped to this turn, or None when nothing scoped it."""
    return _current.get()


def effective():
    """The locale to answer in: the turn's, else the install's, else English."""
    return current() or normalize(os.environ.get("REBAR_LANG")) or DEFAULT


def use(code):
    """Scope a locale to this context; returns a token for reset()."""
    return _current.set(normalize(code))


def reset(token):
    """Undo one use(); a token from another context is ignored."""
    if token is None:
        return
    try:
        _current.reset(token)
    except (ValueError, RuntimeError):
        # The token belongs to a different context (a thread pool reused the
        # callable): dropping the scope is safer than raising in a finally.
        pass


@contextlib.contextmanager
def scoped(code):
    """Hold one locale for the duration of a block."""
    token = use(code)
    try:
        yield effective()
    finally:
        reset(token)
