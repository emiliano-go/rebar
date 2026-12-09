"""The words a question must contain before an answer shape can be chosen.

An install speaks one language. The pack is chosen once, when the process starts,
from REBAR_LANG; nothing here switches per question and no answer is assembled
from two languages, because a store that answers half in one and half in the
other is a store whose answers read as guesses.

A pack is data: the marker phrases for each answer shape, the interrogatives that
own their question, and the words that mean a price or a time. Adding a language
is a new module beside en.py, not an edit inside the answer paths.

The default is English. A code that is not shipped refuses at load and names what
does ship, because falling back to English silently would answer a question in a
language the caller did not ask for and call that support.

What a pack does not yet cover: the answer prose ("the document ..."), the
abstain reasons, and the date parser's month names still speak English. Nor is a
pack the whole of a language: the sixteen record tools declare their keywords and
nouns in English in the registry, so a Spanish question about a record is read
correctly by a pack and never reaches a tool - measured on 08/12/26, every Spanish
record question in a five-question probe refused `no_tool`. So a non-English pack
would classify and answer in English, and for the record tools it would not route
at all. That gap is named here rather than hidden, because a pack that quietly
only half works is worse than no pack.
"""

import importlib
import os

DEFAULT = "en"

# es.py exists and holds the Spanish markers that used to sit inline in qtype.
# It is not shipped, and the reason changed on 08/12/26: the pack's
# classification is measured now (lang_test.py reads a sixteen-question battery
# 16/16 where an English install reads 0/16), so what holds it back is the other
# half - answer prose, abstain reasons, month names and the record tools'
# declared vocabulary all speak English. Naming it in SHIPPED is the act of
# claiming it.
SHIPPED = ("en",)


def code():
    """The language this install speaks, as a lowercase code."""
    return (os.environ.get("REBAR_LANG", DEFAULT) or DEFAULT).strip().lower() or DEFAULT


def load(name=None):
    """-> the module holding one language's markers.

    Raises ValueError for a code that does not ship, so a mistyped install
    setting fails where it is read instead of quietly answering in English.
    """
    wanted = (name or code()).strip().lower()
    if wanted not in SHIPPED:
        deferred = ""
        if wanted == "es":
            deferred = ("; es is deferred work, not shipped: its classification "
                        "is measured, but the answers would come back in English")
        raise ValueError(
            "REBAR_LANG=%s is not a shipped language pack (shipped: %s)%s"
            % (wanted, ", ".join(SHIPPED), deferred))
    return importlib.import_module("rebar_lang." + wanted)
