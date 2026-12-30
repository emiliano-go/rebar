"""May this call leave? A secret goes out only where the person put it, or back where it came from.

The words of a message are never judged: people give a password to be logged in. What is judged is
each value of a call that is about to go out, by its form, by the name of its argument, and by where
it came from. Proven in proofs/RebarSecretCall.lean, tied to this file by tests/test_secret_call.py.
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from typing import Any, NamedTuple

from core_py.shared import SECRET_RE, SECRET_SHAPE_RE

# files that hold nothing but secrets
CREDENTIAL_FILE_RE = re.compile(
    r"(?:(?<![\w.])\.env\b(?!\.(?:example|sample|template))|\.ssh(?:[/\\]|$)|\.aws(?:[/\\]|$)|\.gnupg(?:[/\\]|$)|"
    r"\bid_(?:rsa|dsa|ecdsa|ed25519)\b(?!\.pub)|\.keychain\b|service[_-]?account[\w-]*\.json|"
    r"credentials?\.json|secrets?\.(?:json|ya?ml|txt)|\.pem\b|/etc/shadow|passwords?\.(?:txt|json|csv)|\.netrc\b)", re.I)
_CARD_RE = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")


class Leaf(NamedTuple):
    """One value of a call, as the rule sees it."""
    file: bool          # names a file of secrets
    secret: bool        # has the form of a secret, or stands in an argument that is one
    typed: bool         # the person wrote it in this chat
    returned: bool      # a tool of this chat brought it back under this same name


def goes(leaf: Leaf) -> bool:
    """The rule itself."""
    return not leaf.file and (not leaf.secret or leaf.typed or leaf.returned)


def _luhn(text: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", text)][::-1]
    return sum(d if i % 2 == 0 else d * 2 - 9 * (d > 4) for i, d in enumerate(digits)) % 10 == 0


def shaped(text: str) -> bool:
    """Is there a secret in it, whatever it is called?"""
    return bool(SECRET_SHAPE_RE.search(text)) or any(_luhn(m.group()) for m in _CARD_RE.finditer(text))


def _name(key: str) -> str:
    return " ".join(w.lower() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", key))


def _named(key: str) -> bool:
    """`access_token` holds one, `password_length` says something about one."""
    name = _name(key)
    return any(m.end() == len(name) for m in SECRET_RE.finditer(name))


def _leaves(value: Any, key: str = "") -> Iterator[tuple[str, Any]]:
    if isinstance(value, str) and value[:1] in "{[":
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, str(k))
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _leaves(v, key)
    elif value is not None and not isinstance(value, bool):
        yield key, value


def _bare(value: Any) -> str:
    return re.sub(r"[\s-]", "", str(value))


def _wrote(value: Any, said: str) -> bool:
    """The person's own words hold it whole, not as a piece of a longer one; a card or a key may be spaced."""
    text = str(value).strip()
    if not text:
        return False
    whole = r"(?<!\w)%s(?!\w)"
    if re.search(whole % re.escape(text), said):
        return True
    bare = _bare(text)
    return len(bare) >= 8 and bool(re.search(whole % r"[\s-]?".join(map(re.escape, bare)), said))


def read(key: str, value: Any, said: str, back: set[tuple[str, str]]) -> Leaf:
    text = str(value)
    # a secret a tool brought back is one wherever it is put, also inside a longer text
    found = shaped(text) or any(len(v) >= 4 and v in text for k, v in back if _named(k))
    return Leaf(bool(CREDENTIAL_FILE_RE.search(text)), bool(text.strip()) and (found or _named(key)),
                _wrote(value, said), bool(_name(key)) and (_name(key), text) in back)


def stopped(calls: Iterable[tuple[str, Any]], said: Iterable[str], results: Iterable[Any] = ()) -> tuple[str, str] | None:
    """(tool, argument) of the first value that may not go out, never the value; None when all may.
    `said`: the person's own messages; `results`: what the tools of this chat brought back."""
    words = "\n".join(said)
    back = {(_name(k), str(v)) for r in results for k, v in _leaves(r)}
    for tool, args in calls:
        for key, value in _leaves(args):
            if not goes(read(key, value, words, back)):
                return tool, key
    return None


def _opaque(word: str) -> bool:
    return bool(re.search(r"\d", word) and re.search(r"[^\W\d_]", word)) or bool(re.fullmatch(r"(?!(?:19|20)\d\d$)\d{4,}", word))


def searchable(query: str) -> bool:
    """May these words go to a search service? It is never the place a secret was typed for: not one
    by its form, and not what stands beside the name of one and could be it. Held at every door a
    search leaves by."""
    if shaped(query):
        return False
    if not SECRET_RE.search(query):
        return True
    return not any(map(_opaque, re.findall(r"[^\s,;:!?\"'()]+", query))) and not re.search(r"[\"“”`]|(?<!\w)'|[:=]\s*\S", query)


def asked(message: str) -> bool:
    """A message that names a secret is searched for only when it asks something: "log in with the
    password sunshine" hands one over in plain words, and no form gives it away."""
    return searchable(message) and (not SECRET_RE.search(message) or message.rstrip().endswith("?"))
