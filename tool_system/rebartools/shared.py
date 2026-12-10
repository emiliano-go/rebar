"""Shared declarations for the rebartools engine package.

Built-in tool specs, the absent-model sentinel, the CRUD verb sets, and
the small predicates several surfaces reach for. Split out of tool_ctl.py
so the surface mixins (docs, plan, databases, research) can import them
without a cycle; tool_ctl imports them back, so existing attribute paths
(`tool_ctl.BUILTIN_SPECS`, `tool_ctl._ABSENT`, ...) are unchanged.
"""
import os
import re
import sys

class _Absent(object):
    """Stand-in for a model this build does not carry.

    Every attribute exists so no code path raises an AttributeError, every call
    answers with itself, and the object is falsy so an `if` on it simply does
    not run. That is what makes the record engine usable without the pipeline
    that used to be wired into it - the pipeline's branches go quiet instead of
    taking the whole engine down with an ImportError.
    """

    def __getattr__(self, name):
        return self

    def __call__(self, *a, **k):
        return self

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __getitem__(self, k):
        return self

    def search(self, *a, **k):
        return None

    def match(self, *a, **k):
        return None

    def group(self, *a, **k):
        return None

    def __str__(self):
        return ""


_ABSENT = _Absent()

def _model_path():
    """Where the model's own modules live, when one is installed beside us.

    This engine is standalone: records, routing, typed extraction, archives.
    The plan compiler, the document parts, the web fetcher and the intent
    decoder belong to the model that routes to the tools, not to the tools. When
    that model is present its directory joins the path, so those lazy imports
    resolve exactly as they did before the move; when it is not, the branches
    that need them go quiet instead of taking the engine down.
    """
    env = os.environ.get("REBAR_MODEL_DIR")
    if env and os.path.isdir(env):
        return env
    td = os.environ.get("REBAR_TOOL_DATA")
    if td:
        cand = os.path.dirname(os.path.abspath(td))
        if os.path.isdir(cand):
            return cand
    # a model that is running us will have its own API module on the path
    # already - that directory is the model, whatever our own location is
    for entry in sys.path:
        if entry and os.path.isfile(os.path.join(entry, "rebar_api.py")):
            return entry
    return None


_MODEL_DIR = _model_path()

CREATE_VERBS = ("schedule", "book", "add", "create", "set up", "log", "record", "remember", "file", "open", "approve", "remind", "spend", "spent", "paid", "put", "toss", "grab", "blew", "took")
EDIT_VERBS = ("move", "reschedule", "edit", "change", "push", "update", "mark", "flag")
DELETE_VERBS = ("cancel", "delete", "remove", "drop", "scratch", "forget")
QUERY_VERBS = ("what", "which", "show", "list", "when", "how much", "how many", "who")

QUESTION_SHAPE = re.compile(r"^\s*(what|who|when|where|why|how|which|whose)\b|.\?\s*$",
                            re.IGNORECASE)

RE_ISO = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
RE_TIME = re.compile(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}|\bnoon\b)")

def _verb_hit(low, verbs):
    padded = " " + low + " "
    toks = _verb_tokens(low)
    for v in verbs:
        if (" %s " % v) in padded or low.startswith(v + " ") or v in toks:
            return True
    return False

def _cond_writes(cond):
    """Does the condition itself instruct a write?

    'add milk to my list' would write, so it cannot serve as a condition.
    'milk is added' instructs nothing: the write verb is a participle, and
    the clause is a lookup of what is already on record. Refusing the second
    owes the reader a wrong answer, so the participle test comes first."""
    low = cond.lower()
    if re.search(r"\b(?:is|are|was|were|be|been|being|gets?|got|has|have|had)"
                 r"\s+(?:\w+(?:ed|en)|added|bought|logged|recorded|done|set)\b",
                 low):
        return False
    return _verb_hit(low, CREATE_VERBS + EDIT_VERBS + DELETE_VERBS)

# archive and the one network call declare what they do, in the registry's own
# vocabulary, so a policy can hold them to it and a person can read it.
BUILTIN_SPECS = {
    "docs": {
        "version": "1.0",
        "description": "The owner's documents: index them, answer from them, "
                       "file a received copy, forget the archive.",
        "actions": ["ingest", "query", "save", "forget"],
        "capability": {"level": "local",
                       "privileges": ["read", "local_write", "destructive"]},
    },
    "web": {
        "version": "1.0",
        "description": "One page fetched from the network, only when the "
                       "rules refuse.",
        "actions": ["query"],
        "capability": {"level": "network",
                       "privileges": ["read", "external_read"]},
    },
    "databases": {
        "version": "1.0",
        "description": "The owner's connected databases: connect a file, "
                       "ask questions of it in plain words. Read-only.",
        "actions": ["connect", "query"],
        "capability": {"level": "local",
                       "privileges": ["read", "local_write"]},
    },
}


def _verb_tokens(low):
    """Token set with inflection variants: added->add, cancelled->cancel,
    booked->book, scheduling->schedule, moves->move. A natural request must
    not misroute just because its verb is inflected."""
    toks = set()
    for w in low.split():
        toks.add(w)
        if w.endswith("s") and len(w) > 3:
            toks.add(w[:-1])
        if w.endswith("ed") and len(w) > 4:
            stem = w[:-2]
            toks.add(stem)
            if len(stem) > 2 and stem[-1] == stem[-2]:
                toks.add(stem[:-1])
            toks.add(w[:-1])
        if w.endswith("ied") and len(w) > 4:
            toks.add(w[:-3] + "y")
        if w.endswith("d") and not w.endswith("ed") and len(w) > 3:
            toks.add(w[:-1])
        if w.endswith("ing") and len(w) > 5:
            toks.add(w[:-3])
            toks.add(w[:-3] + "e")
    return toks
