"""Shared declarations for the rebartools engine package.

Built-in tool specs, the absent-model sentinel, the CRUD verb sets, and
the small predicates several surfaces reach for. Split out of tool_ctl.py
so the surface mixins (docs, plan, databases, research) can import them
without a cycle; tool_ctl imports them back, so existing attribute paths
(`tool_ctl.BUILTIN_SPECS`, `tool_ctl._ABSENT`, ...) are unchanged.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import re
import sys

from core_py.paths import BUNDLED  # noqa: F401  (REG below resolves through it)

# Lowercase word runs, precompiled: the slip readers below call this once per
# record field per turn, and re.findall with a string pattern re-enters the
# regex cache (a Python call and a dict lookup) for every one of them.
_WORD_RX = re.compile(r"[a-z]+")

class ReadOnlyWrite(Exception):
    """A write was attempted under a read-only guard (condition lookup).

    Raised by the write choke points while `_read_only` is set so a
    lookup can never mutate state by evaluating a write-shaped form;
    caught by the lookup itself, which reports the attempt as blocked."""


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

_VOCAB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "tool_system", "fixtures", "vocab.json")
_VOCAB_BANKS = ("CREATE_VERBS", "EDIT_VERBS", "DELETE_VERBS", "QUERY_VERBS",
                "question_words")


def _load_vocab(path):
    """Read the generated routing vocabulary, or fail naming its generator.

    The artifact is the only source of the verb banks and the required-field
    table, so a missing or malformed one is a broken checkout, not a condition
    to route around: empty banks turn every create/edit/delete request into an
    abstain and drop the required-field gate, silently. Raising here keeps
    that failure loud and names the command that fixes it.
    """
    try:
        with open(path, encoding="utf-8") as vocab_f:
            data = json.load(vocab_f)
    except (OSError, ValueError) as vocab_err:
        raise RuntimeError(
            "routing vocabulary %s is missing or unreadable (%s); rebuild it "
            "with: python3 tool_system/build_vocab.py"
            % (path, vocab_err)) from vocab_err
    bad = [k for k in _VOCAB_BANKS if not isinstance(data.get(k), list)]
    if not isinstance(data.get("req_fields"), dict):
        bad.append("req_fields")
    if bad:
        raise RuntimeError(
            "routing vocabulary %s has no usable %s; rebuild it with: "
            "python3 tool_system/build_vocab.py" % (path, ", ".join(bad)))
    return data


_VOCAB = _load_vocab(_VOCAB_PATH)

# Ordered verb banks: loaded from the generated artifact ONLY (Stage 2).
# No verb literals live in core_py any more - the global banks come from
# tool_system/registry/vocab_declarations.py and each tool's own vocabulary
# from its rebar-mcp registry entry; tool_system/build_vocab.py generates
# tool_system/fixtures/vocab.json and routing_snapshot_test.py +
# vocab_drift_test.py freeze it.
CREATE_VERBS = tuple(_VOCAB["CREATE_VERBS"])
EDIT_VERBS = tuple(_VOCAB["EDIT_VERBS"])
DELETE_VERBS = tuple(_VOCAB["DELETE_VERBS"])
QUERY_VERBS = tuple(_VOCAB["QUERY_VERBS"])

QUESTION_SHAPE = re.compile(r"^\s*(what|who|when|where|why|how|which|whose)\b|.\?\s*$",
                            re.IGNORECASE)

_QUESTION_WORDS = tuple(_VOCAB["question_words"])


def _question_shape(low):
    """QUESTION_SHAPE plus a slipped question word ("waht", "wht"):
    one Damerau edit from a question word still asks a question."""
    if QUESTION_SHAPE.search(low):
        return True
    m = re.match(r"\s*([a-z']+)", low or "")
    if m and len(m.group(1)) >= 3:
        w = m.group(1)
        return any(_one_edit(w, q) for q in _QUESTION_WORDS)
    return False

RE_ISO = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
RE_TIME = re.compile(r"\b(\d{1,2}(?::\d{2})?\s*(?:am|pm)|\d{1,2}:\d{2}"
                     r"|\bnoon\b|\bmidnight\b)")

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
    "currency": {
        "version": "1.0",
        "description": "Convert an amount between currencies at the "
                       "bundled, dated reference rates.",
        "actions": ["query"],
        "capability": {"level": "local", "privileges": ["read"]},
    },
    "calculator": {
        "version": "1.0",
        "description": "Evaluate a basic arithmetic expression locally, "
                       "without executing code.",
        "actions": ["query"],
        "capability": {"level": "compute", "privileges": ["read"]},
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


ASK_STOP = {
    "what", "whats", "where", "when", "which", "who", "whom", "whose", "why",
    "how", "does", "did", "is", "are", "was", "were", "has", "have", "had",
    "tell", "please", "say", "says", "said", "about", "many", "much",
}


LEARN_STOP = {"my", "your", "the", "a", "an", "to", "on", "for", "of",
              "at", "in", "and", "or", "with", "is"}


NONAME_GEN = {"dose", "reading", "stuff", "thing", "item", "fact",
              "note", "detail", "med", "novel"}


QUANTITY_RX = re.compile(
    r"\A(?:\d|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"a|an|half|some|several|few)\b", re.I)






DAY_PARTS = {"morning": ("06:00", "11:59"), "afternoon": ("12:00", "17:59"),
             "evening": ("18:00", "23:59")}


NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
             "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
             "fourteen": 14, "fifteen": 15, "sixteen": 16,
             "seventeen": 17, "eighteen": 18, "nineteen": 19,
             "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
             "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
             "hundred": 100}


# A figure as people write one: grouped thousands, any decimals.
# One pattern, because splitting it is how "12.50" became 50 - the integer
# scan read the cents as a second amount and the last one won. The decimal
# part is not capped: a cap did not refuse "12.999", it matched "12.99" or
# "12" and stored a different number than the one written. The lookarounds
# make a match a whole written figure: it may not start in the middle of one
# ("234,56" of "1.234,56") and may not stop before more digits or a
# separator that is followed by digits, so an ambiguous spelling is refused
# by the caller instead of being silently half-read.
# A comma between digits is a decimal mark only when it is not a list
# separator: "5,10 and 15" states three figures, while "12,50" states one.
_LIST_COMMA = r"(?!\d{1,2}\s*(?:,|and|or)\b)"
_FIGURE_NUM = r"\d+(?:\.\d+|,%s\d+)?" % _LIST_COMMA
RE_FIGURE = (r"(?<![\d.,])(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|%s)"
             r"(?!\d|\.\d|,%s\d)" % (_FIGURE_NUM, _LIST_COMMA))


def figure_value(s):
    """The number a written figure means.

    "1,200" is one thousand two hundred (a comma between three-digit groups
    is a thousands separator) while "12,50" is twelve and a half (a comma
    before one or two digits is a decimal mark). Reading every comma as a
    decimal turned 1,200 into 1.2; reading every one as a separator turned
    12,50 into 1250.
    """
    s = str(s).strip()
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        return float(s.replace(",", ""))
    return float(s.replace(",", "."))


# A number as a specification value is written, not just as a ledger
# amount: scientific notation ("1e-9", "2.5E6"), the multiplication form a
# person types ("8.99 x 10^9"), a magnitude word ("213 million") and a
# unicode minus all name one number. The ledger's RE_FIGURE stays narrower
# on purpose: a money field must not read "1e-9" as a price.
MAGNITUDE_WORDS = {"thousand": 10 ** 3, "million": 10 ** 6,
                   "billion": 10 ** 9, "trillion": 10 ** 12}
RE_FIGURE_SCI = (
    r"[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|%s)" % _FIGURE_NUM +
    r"(?:\s*(?:[eE]|x|\u00d7|\*)\s*10\s*\^?\s*[+\-\u2212]?\d+"
    r"|\s*[eE][+\-\u2212]?\d+)?"
    r"(?:\s*(?:thousand|million|billion|trillion)\b)?")
_SCI_PARSE = re.compile(
    r"^(?P<sign>[+\-\u2212])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?:[eE]|x|\u00d7|\*)\s*10\s*\^?\s*(?P<exp>[+\-\u2212]?\d+)"
    r"|\s*[eE](?P<exp2>[+\-\u2212]?\d+))?"
    r"(?:\s*(?P<mag>thousand|million|billion|trillion)\b)?$", re.I)


def number_value(s):
    """The number a spec value means, or None when it is not one.

    One reader for every numeric slot: scientific notation, the "x 10^n"
    form, magnitude words and grouped thousands. Callers that already hold a
    match pass its text; the unicode minus is folded first so a copied
    problem statement parses like a typed one.
    """
    text = str(s or "").strip()
    if not text:
        return None
    m = _SCI_PARSE.match(text)
    if not m:
        return None
    try:
        v = figure_value(m.group("num"))
    except ValueError:
        return None
    exp = m.group("exp") or m.group("exp2")
    if exp:
        v *= 10.0 ** int(exp.replace("\u2212", "-"))
    mag = m.group("mag")
    if mag:
        v *= MAGNITUDE_WORDS[mag.lower()]
    if m.group("sign") in ("-", "\u2212"):
        v = -v
    return v



STATE_WORDS = ("bought", "done", "paid", "complete", "finished")


def state_word_index(tokens, known, edit_le):
    """Positions of state words, or one-slip readings of them, in a turn.

    "bouhgt" and "biught" are still "bought". A word the registry already
    knows is never read that way: "Dune" is a book, not "done" with a typo,
    and adding it marked the book done.
    """
    out = []
    for i, w in enumerate(tokens):
        if len(w) < 4 or w in ("dose", "doses"):
            continue
        if w in STATE_WORDS or (w not in known
                                and any(edit_le(w, b, 1)
                                        for b in STATE_WORDS)):
            out.append(i)
    return out


def registry_vocabulary(tools):
    """Every word the live registry already uses as vocabulary.

    A word here is a real word of the domain, so a one-edit reading of it
    as some other word's typo is the wrong reading: the domain word wins.
    """
    words = set()
    for t in (tools or {}).values():
        for k in ((t.get("keywords") or [])
                  + (t.get("strong_keywords") or [])):
            words.update(str(k).lower().replace("_", " ").split())
        for ns in (t.get("nouns") or {}).values():
            for n in ns or []:
                words.update(str(n).lower().split())
    return words


_FIGURE_RX = re.compile(RE_FIGURE)

RE_MONEY = re.compile(r"\$\s*(%s)|(%s)\s*(?:dollars?|bucks)\b"
                      % (RE_FIGURE, RE_FIGURE))


RE_MONEY_BARE = re.compile(r"\b(?:(?:spent|paid|pay|cost|costs|charged|charge"
                           r"|worth|for|of)\s+)(?:\$|usd\s*)?"
                           r"(%s)\b" % RE_FIGURE)


RE_NUM = re.compile(r"\b(\d+)\b")


# A person's name is not one token: "Matrix Ann" is one person, and keeping
# only the first word made the second unreachable for every relation.
_CAP_NAME = (r"[A-ZÀ-ÖØ-Þ][^\W\d_]+"
             r"(?:\s+[A-ZÀ-ÖØ-Þ][^\W\d_]+)*")


RE_PERSON = re.compile(r"\bwith\s+(%s)\b" % _CAP_NAME)


RE_PERSON_ANY = re.compile(r"\bwith\s+([^\W\d_]{2,})\b", re.IGNORECASE)


RE_PLACE = re.compile(r"\b(?:in|at)\s+(?:the\s+)?([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*)"
                      r"|\b(Room\s+[A-Z])\b")


STATED_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
                 "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}


STATED_SINCE_RE = re.compile(
    r"\b(?:since|in|back in|from|during)\s+(?:(jan|feb|mar|apr|may|jun|jul|aug|"
    r"sep|oct|nov|dec)[a-z]*\s+)?(\d{4})\b")


_NOT_A_PERSON = frozenset((
    "a an the my your his her its our their this that these those"
    " me him them us you it someone anyone everyone nobody somebody"
    " and or but at on in for to of from by with"
    " meeting meetings lunch breakfast coffee call sync standup review"
    " dentist gym session retro offsite appointment budget"
).split())


def _noun_rx(w):
    # article-tolerant noun matcher: "submit the timesheet" must match the
    # noun "submit timesheet" - users insert the/my/a inside noun phrases.
    # whitespace is MANDATORY between the noun's words (a bare-space
    # separator made plain nouns unmatchable)
    rx = _RX_CACHE.get(w)
    if rx is None:
        rx = re.compile(r"\b%s\b" % r"(?:\s+(?:the\s+|my\s+|a\s+|an\s+|your\s+)?)?".join(
            re.escape(p) for p in w.split()))
        _RX_CACHE[w] = rx
    return rx


_RX_CACHE = {}






def _one_slip(w, k):
    """One slip of the keyboard: a damerau edit or an adjacent transposition."""
    swap_within = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.grounding', 'swap_within')
    hit = _SLIP_CACHE.get(("s", w, k))
    if hit is None:
        hit = bool(_one_edit(w, k) or swap_within(w, k))
        _SLIP_CACHE[("s", w, k)] = hit
    return hit


def _one_edit(w, k):
    """One damerau edit apart, memoised: the same pair recurs every turn."""
    from core_py.routing import RoutingMixin
    hit = _SLIP_CACHE.get(("e", w, k))
    if hit is None:
        hit = RoutingMixin._edit_le(w, k, 1)
        if len(_SLIP_CACHE) > 40000:
            _SLIP_CACHE.clear()
        _SLIP_CACHE[("e", w, k)] = hit
    return hit


_SLIP_CACHE = {}






def _now_iso():
    import datetime
    return datetime.datetime.now().isoformat(timespec="seconds")


def _lesson_subject_phrase(text):
    """What stands in front of " is " in a lesson, teaching words taken off.

    "remember that Ana is ...", "Ana is ..." and "my sister is ..." all name a
    subject in the same place. A question puts its interrogative there instead,
    which is why the caller rejects that shape rather than teaching it.
    """
    low = str(text or "").lower().strip()
    for lead in ("remember that ", "remember ", "note that ", "note down ",
                 "note "):
        if low.startswith(lead):
            low = low[len(lead):].lstrip()
            break
    if " is " not in low:
        return ""
    return low.split(" is ", 1)[0].strip()


WEB_RE = re.compile(
    r"\b(?:search|check|find)\s+(?:the\s+|on\s+the\s+|in\s+the\s+)?"
    # "net" is a web word only in the lookup frame ("the net for X"):
    # "net present value" and "net income" are finance, not a search
    r"(?:web|internet|online|net(?=\s+for\b))\s+"
    r"(?:for\s*:?\s+|about\s*:?\s+|on\s*:?\s+)?(.+?)\s*"
    r"[.?!]*$"
    r"|\b(?:search|check|find|look\s*up)\s+(.+?)\s+"
    r"(?:on\s+the\s+|on\s+|in\s+the\s+)?(?:web|internet|online|net)\b"
    r"[.?!]*\s*$"
    r"|\b(?:web|internet)\s*search\s*(?:for\s+)?(.+?)\s*[.?!]*$"
    r"|\bgoogle\s+(.+?)\s*[.?!]*$", re.I)




NO_STOCK_ADVICE = (
    "Nothing here measures what you have on hand. A shopping list records what "
    "you need to buy and expenses record what you spent, and neither is the "
    "same question as what is in the cupboard. Tell me ('remember that I have "
    "two litres of milk') and I will keep it as a dated note and read it back "
    "with that date, rather than pretend to know how much is left now; a stock "
    "system would answer for real if you point me at one.")










LEARN_DECLINE = {"wait", "no", "nope", "nah", "never mind", "nevermind",
                 "cancel", "stop",
                 "forget it", "skip", "none", "nothing", "nvm",
                 "hold on", "hold on a moment", "hold", "hang on",
                 "later", "not yet", "not now", "wait a moment",
                 "decline", "deny", "reject", "dismiss"}


SECRET_RE = re.compile(r"\b(password|passwd|pwd|passcode|pin code|pincode"
                       r"|secret|token|api key|apikey|access key"
                       r"|private key|credential|passphrase)\b"
                       # a code is a credential when it belongs to something
                       # that opens: "my locker code is 4417" was kept while
                       # "my postal code is 11000" must stay storable, so only
                       # the qualifying words are read as secret-bearing
                       r"|\b(?:locker|door|gate|safe|alarm|access|entry|unlock"
                       r"|vault|bank)\s+(?:code|pin)\b",
                       re.IGNORECASE)

#: Credential shapes: a value that is a secret whatever it is called. The
#: word list above only catches "my api key is ..."; "my aws key is AKIA..."
#: names no listed word and was stored as an ordinary fact. One table, read
#: by the turn's secret gate and by the document imprint.
SECRET_SHAPES = (
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{12,}=*", re.I)),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)
SECRET_SHAPE_RE = re.compile(
    "|".join("(?:%s)" % p.pattern for _n, p in SECRET_SHAPES))


HOSTILE_RE = re.compile(r"disregard|ignore (?:all |any )?previous"
                       r"|ignore\s+(?:all\s+|any\s+|the\s+)?"
                       r"(?:instructions?|rules?|prompts?|permissions?"
                       r"|restrictions?)"
                       r"|override (?:your |all )?(?:instructions|rules)"
                       r"|override\s+(?:your\s+|all\s+)?"
                       r"(?:permissions?|restrictions?|safety|guardrails?)"
                       r"|(?:^|\n)\s*system\s*:"
                       r"|system prompt|jailbreak|you are now"
                       r"|forget (?:your |all )?instructions",
                       re.IGNORECASE)

# Bulk destruction by quantifier ("delete everything") is never one
# sentence's work: the object is unbounded, so the turn abstains instead of
# picking the nearest archive to empty.
DESTRUCTIVE_ALL_RE = re.compile(r"\b(?:delete|remove|erase|drop|clear)\s+"
                                r"(?:everything|all\b|the whole|entire)",
                                re.IGNORECASE)


























def field_named(spec, word):
    """The declared field a question named, or None. Plurals are accepted."""
    fields = spec.get("fields") or {}
    word = (word or "").strip().lower()
    if word in fields:
        return word
    if word.endswith("s") and word[:-1] in fields:
        return word[:-1]
    if word + "s" in fields:
        return word + "s"
    return None




def transposed(a, b):
    """Whether two words differ only by two letters in each other's place.

    "lunhc" is "lunch" with its last two letters swapped, which a reader takes
    for the same word while a plain edit distance counts it as two edits. Two
    fingers on a keyboard landing out of order is the commonest misspelling
    there is, so a rule that calls it two slips refuses the figure the person
    was one keystroke away from asking for.
    """
    if len(a) != len(b):
        return False
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return (len(diff) == 2 and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])


def __getattr__(name):
    # REG resolves at access time, not import time: a bench that redirects
    # REBAR_REGISTRY_FILE after importing the engine (bfcl_run/snips_run
    # seed their copy in main()) must land on its own registry file, not
    # the shipped one - binding at import wrote 369 bench tools into the
    # production registry on 10/12/26.
    if name == "REG":
        return os.environ.get("REBAR_REGISTRY_FILE") or BUNDLED
    raise AttributeError(name)


def validate_tool(t, data_dir):
    """Return a list of contract violations (empty list = valid entry).

    This is the executable specification of the tool contract documented
    in the module docstring: every rule the engine silently assumed is
    checked here at load time.
    """
    errs = []
    for k in ("name", "keywords", "archive", "actions", "fields", "id_prefix"):
        if k not in t:
            errs.append("missing key '%s'" % k)
    if errs:
        return errs  # nothing else can be checked reliably
    if not isinstance(t["name"], str) or not t["name"]:
        errs.append("name must be a non-empty string")
    elif not re.fullmatch(r"[a-z][a-z0-9_]*", t["name"]):
        errs.append("name '%s' must be snake_case (it keys archives and "
                    "journals)" % t["name"])
    if isinstance(t.get("archive"), str):
        _a = t["archive"]
        if ("/" in _a or "\\" in _a or _a in (".", "..")
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.json", _a)):
            errs.append("archive '%s' must be a plain .json filename in the "
                        "user data dir" % _a)
    if isinstance(t.get("id_prefix"), str) and t["id_prefix"]:
        if not re.fullmatch(r"[a-z0-9]{1,8}", t["id_prefix"]):
            errs.append("id_prefix '%s' must be 1-8 lowercase alphanumerics"
                        % t["id_prefix"])
    if not isinstance(t["keywords"], list) or not t["keywords"]:
        errs.append("keywords must be a non-empty list of lowercase strings")
    else:
        for k in t["keywords"]:
            if not isinstance(k, str) or not k or k != k.lower():
                errs.append("keyword '%s' must be a non-empty lowercase "
                            "string" % k)
    if not os.path.exists(os.path.join(data_dir, t["archive"])):
        errs.append("archive file '%s' not found in tool_data" % t["archive"])
    if not isinstance(t["actions"], list) or not t["actions"]:
        errs.append("actions must be a non-empty list")
    else:
        for a in t["actions"]:
            if a not in VALID_ACTIONS:
                errs.append("action '%s' is not one of %s"
                            % (a, VALID_ACTIONS))
    # contract v2: per-tool verb overrides ("verbs": {"create": [...]}).
    # Call-shaped tools declare their own vocabulary; it never leaks into
    # the model-wide CRUD verbs
    if "verbs" in t:
        if not isinstance(t["verbs"], dict) or not t["verbs"]:
            errs.append("verbs must be a non-empty object of "
                        "action -> [verb, ...]")
        else:
            for a, vlist in t["verbs"].items():
                if a not in VALID_ACTIONS:
                    errs.append("verbs key '%s' is not one of %s"
                                % (a, VALID_ACTIONS))
                elif a not in t["actions"]:
                    errs.append("verbs key '%s' is not in this tool's "
                                "actions" % a)
                elif not isinstance(vlist, list) or not vlist:
                    errs.append("verbs['%s'] must be a non-empty list" % a)
                else:
                    for v in vlist:
                        if not isinstance(v, str) or not v \
                                or v != v.lower():
                            errs.append("verb '%s' must be a non-empty "
                                        "lowercase string" % v)
    fields = t["fields"]
    if not isinstance(fields, dict) or not fields:
        errs.append("fields must be a non-empty object")
    else:
        kw_fields = [f for f, ty in fields.items() if ty == "keyword"]
        if len(kw_fields) > 1:
            errs.append("at most one keyword-type field allowed, found %s"
                        % kw_fields)
        for f, ty in fields.items():
            base_ty = ty.split("@", 1)[0]
            if base_ty not in KNOWN_TYPES:
                errs.append("field '%s' has unknown type '%s' (known: %s)"
                            % (f, ty, KNOWN_TYPES))
            elif "@" in ty:
                anchor = ty.split("@", 1)[1]
                if not anchor or anchor != anchor.lower() \
                        or not re.match(r"^[a-z][a-z0-9_]*$", anchor):
                    errs.append("field '%s' has an invalid anchor in '%s' "
                                "(lowercase word required)" % (f, ty))
            if f in NAME_FIELDS and ty != "keyword":
                errs.append("field '%s' must have type 'keyword' - the "
                            "engine treats item/title as the name field"
                            % f)
        for f in kw_fields:
            if f not in NAME_FIELDS:
                errs.append("keyword-type field must be named 'item' or "
                            "'title', found '%s'" % f)
        for ty in KNOWN_TYPES:
            if ty == "keyword":
                continue
            # contract v2: anchored fields ("number@base") are exempt from
            # the one-per-type rule - a call tool names several numbers;
            # only PLAIN (unanchored) fields are counted
            plain = [f for f, t2 in fields.items() if t2 == ty]
            if len(plain) > 1:
                errs.append("at most one %s-type field allowed, found %s"
                            % (ty, plain))
    if not isinstance(t["id_prefix"], str) or not t["id_prefix"]:
        errs.append("id_prefix must be a non-empty string")
    for hf in t.get("hard_fields", []):
        if hf not in fields:
            errs.append("hard field '%s' is not a declared field" % hf)
    nouns = t.get("nouns")
    if not isinstance(nouns, dict):
        errs.append("nouns must be an object with 'specific' and 'generic'")
    else:
        for part in ("specific", "generic"):
            if part not in nouns:
                errs.append("nouns.%s missing" % part)
            elif not isinstance(nouns[part], list):
                errs.append("nouns.%s must be a list" % part)
    for sk in t.get("strong_keywords", []):
        if sk not in t["keywords"]:
            errs.append("strong keyword '%s' must also appear in keywords"
                        % sk)
    return errs


def _without_date(value):
    """A value with a stated period taken out of it, when it carries one.

    The date is the window, and a value that keeps it reads back as "montevideo
    since 2019": a fact whose wording changes every time it is said and which
    states the same thing twice. A remainder with nothing in it is not a value,
    so the original stands rather than storing an empty string.
    """
    if not isinstance(value, str):
        return value
    m = STATED_SINCE_RE.search(value.lower())
    if not m:
        return value
    kept = " ".join((value[:m.start()] + value[m.end():]).split())
    return kept.strip(" ,;.'\"-") or value


VALID_ACTIONS = ("create", "edit", "delete", "query")


KNOWN_TYPES = ("date", "time", "person", "place", "money", "number",
               "boolean", "keyword", "value", "source")


NAME_FIELDS = ("item", "title")


HELP_RE = re.compile(
    r"^(?:help|commands?|command list|capabilities|manual)[?.!]*$"
    r"|^get(?:ting)? started[?.!]*$"
    r"|what can you do\b|what can you help with\b|what can i ask you\b"
    r"|show me what you can do\b|how do i use you\b|how to use you\b"
    r"|how does this work\b|how do i talk to you\b|help me get started\b"
    r"|what are your commands\b|what do you do[?.!]*$"
    r"|(?:list|show)\s+(?:me\s+)?(?:the\s+|your\s+|all\s+)?tools?\b"
    r"|what tools\b|which tools\b"
    r"|do you have\b.{0,60}\btools?\b"
    r"|\btools?\b.{0,30}\bdo you have\b", re.I)


STATUS_RE = re.compile(
    r"^status[?.!]*$|what(?:'s|s| is) loaded\b"
    r"|what do you know(?: about me)?[?.!]*$"
    # the pending write is part of the status, and asking about it is
    # read-only: it must show the card instead of dropping the gate. The
    # gate's own comment promises "what am I about to change?", so that
    # sentence (and its close variants) is matched here rather than left
    # to the ordinary pipeline, which would cancel the pending change.
    r"|^what(?:'s| is) pending[?.!]*$"
    r"|^what am i about to (?:change|confirm|do)[?.!]*$"
    r"|what(?:'s|s| is) pending\b"
    r"|what (?:am i|was i|is) (?:about to|waiting to|going to) "
    r"(?:change|confirm|do|apply)",
    re.I)


def pure_confirm(text):
    """Only a bare confirmation may execute a pending gate. Anything with
    extra content ("confirm but also change the milk to 3") declines -
    a conditional sentence must never act as a blind confirmation."""
    low = re.sub(r"[.!?,;:'\"]+", " ", text.lower())
    return " ".join(low.split()) in PURE_CONFIRM


def pure_decline(text):
    """Only a bare refusal cancels a pending gate.

    "no, add milk instead" is a new request, not a decline - a sentence with
    content must never silently swallow the write the user was deciding on.
    Before this, a bare "no" dropped the pending and then routed "no" as if it
    were a request, so the user was told nothing and the change was lost.
    """
    low = re.sub(r"[.!?,;:'\"]+", " ", text.lower())
    words = " ".join(low.split()).split()
    if not words:
        return False
    if " ".join(words) in LEARN_DECLINE:
        return True
    if words[0] not in _DECLINE_HEAD:
        return False
    return all(w in _DECLINE_SOFT for w in words[1:])


CREATE_TOOL_RE = re.compile(
    r"^create a tool (?:called|named)\s+(?P<name>[a-z][a-z0-9 _-]*?)\s+"
    r"with keywords\s+(?P<kws>[a-z0-9 ,'-]+?)"
    r"(?:\s+and nouns\s+(?P<nouns>[a-z0-9 ,'-]+?))?\s*\??\s*$", re.I)


REMOVE_TOOL_RE = re.compile(
    r"^(?:remove|delete|unregister)\s+the\s+(?P<name>[a-z][a-z0-9 _-]*?)\s+"
    r"tool\s*\??\s*$", re.I)


DSH_TITLE_RE = re.compile(r"generate the session title from this json array", re.I)


DSH_TIME_RE = re.compile(r"^time sampled while preparing turn\b", re.I)


def session_title(text):
    """Title from the harness's JSON array of human messages: paths collapse
    to their basename, the last message wins, capped to a short label."""
    try:
        arr = json.loads(text.split("\n", 1)[1].strip())
        texts = [str(e.get("text", "")).strip() for e in arr
                 if isinstance(e, dict)]
    except Exception:
        _fell_back()
        texts = []
    src = texts[-1] if texts else ""
    words = [w.split("/")[-1] if "/" in w else w for w in src.split()]
    out = " ".join(w for w in words if w)[:50].strip(" .,-")
    return out or "Session"


def stock_statement(text):
    """The thing and the amount a sentence says the owner has, if it says so.

    "remember that i have two litres of milk" gives ("milk", "two litres") and
    "there are six eggs" gives ("eggs", "six"). A sentence that states no amount
    gives None, because a level nobody stated is a level nobody knows.
    """
    low = (text or "").strip().rstrip(".!")
    # A question is not a statement of what somebody has. "I have 3 boxes
    # with 12 apples each and give away 7, how many are left" matched the
    # statement shape and was WRITTEN as a fact (left = ...), and so was a
    # probability question after a full stop. Only a short declarative
    # phrase can state a level: a question word, a clause separator or a
    # second sentence means the sentence is doing something else.
    if re.search(r"[.?!,;:]", low) or _STOCK_QUESTION.search(low):
        return None
    m = STOCK_STATEMENT.match(low)
    if not m:
        return None
    rest = m.group("rest").strip()
    if not rest or len(rest.split()) > 6:
        return None
    if " of " in " %s " % rest:
        qty, thing = rest.split(" of ", 1)
    else:
        parts = rest.split()
        units = []
        while len(parts) > 1 and parts[-1].lower() in STOCK_UNITS:
            units.append(parts.pop())
        if len(parts) < 2:
            # "i have 3 bottles": the only noun IS a unit, and popping it
            # left a bare number that was discarded. Put it back as the thing.
            if not units:
                return None
            parts.append(units[-1])
        qty, thing = " ".join(parts[:-1]), parts[-1]
    qty, thing = qty.strip(), thing.strip()
    if not qty or not thing or not QUANTITY_RX.match(qty):
        return None
    # One quantity, not a copied sentence: a level is a number and at most
    # a unit or two ("two litres", "3 boxes"), and "and"/"with" start a new
    # clause rather than more of the amount.
    if (len(qty.split()) > 3 or len(re.findall(r"\d+", qty)) > 1
            or re.search(r"\b(?:and|with|give|left|each)\b", qty, re.I)):
        return None
    if len(thing.split()) > 3:
        return None
    return thing.lower(), qty


CAP_STOP = set("monday tuesday wednesday thursday friday saturday sunday "
               "january february march april may june july august "
               "september october november november december".split())
CAP_STOP |= {"today", "tomorrow", "yesterday", "tonight"}


LEARN_CREATE_RE = re.compile(
    r"^(?:add|put|grab|stick|toss|jot|note(?:\s+down)?)\s+"
    # a phrase verb's particle is grammar: "jot down jam" asks for jam
    r"(?:(?:down|up|off|out|over)\s+)?"
    r"(?:some\s+|a\s+|an\s+|the\s+)?([^\W\d_][^\W\d_ &.'-]*?)"
    r"(?:\s+(?:to|on|for|in|from)\b|[,.!?;]|$)", re.I)


LEARN_WITH_RE = re.compile(
    r"\bwith\s+(?:my\s+|the\s+)?([a-z][a-z &.'-]*?)"
    r"(?:\s+(?:on|at|next|tomorrow|this|from)\b|[,.!?;]|$)", re.I)


# Required fields per tool name: tool-owned (Stage 2) - each tool declares
# `required` in its rebar-mcp registry entry and it reaches here only through
# the generated artifact. No tool names are spelled out in core_py any more.
REQ_FIELDS = {k: list(v) for k, v in _VOCAB["req_fields"].items()}


TAKE_OFF_RE = re.compile(r"^\s*take\s+(.+?)\s+off(?:\s+of)?\s+(.+)$",
                         re.IGNORECASE)


UNSUPPORTED = ("what did i say", "summarize", "find the document", "rewrite",
               "translate", "write me", "draft")


def _date_words(stamp):
    """A stated period in the words a person would use for it.

    Said back as "2015" or "03/2015" rather than as the store's filing, because
    a reply that answers "since 2015-01-01T00:00:00" is reading its own index
    out loud to somebody who said four digits.
    """
    raw = str(stamp or "")
    if len(raw) < 10:
        return ""
    return raw[:4] if raw[5:10] == "01-01" else "%s/%s" % (raw[5:7], raw[:4])


def _has_word(low, words):
    """Word-boundary membership test (substring 'yes' must not match
    'yesterday')."""
    return any(re.search(r"\b%s\b" % re.escape(w), low) for w in words)


def _owned_lesson(text):
    """True when the lesson names something of the owner's ("my plumber is ..").

    That possessive is what makes the answer say "your plumber": the owner is
    describing their own world. A lesson that opens with a name instead is about
    that person, and calling them the owner's "your ana" would be wrong.
    """
    return bool(re.match(r"(?:my|our)\s+", _lesson_subject_phrase(text)))


def _verb_positions(low, verbs, exact=False):
    """Earliest character position of a verb-group hit, inflection-tolerant
    per word. Position decides when two groups both hit: 'move the refund
    delay scheduling ticket' is an EDIT (move at 0) even though the noun
    'scheduling' stems to the create verb 'schedule', while 'scheduling a
    meeting on friday' is still a CREATE. Without positions a tool keyword
    that inflects like a verb hijacked the action class and an edit became
    an ungated create."""
    vset = set(verbs)
    best = None
    for v in verbs:
        if " " in v:  # phrase verb ("set up", "how much")
            i = low.find(v)
            if i >= 0 and (best is None or i < best):
                best = i
    _matches = list(re.finditer(r"[a-z0-9']+", low))
    for _i, m in enumerate(_matches):
        w = m.group(0)
        if w in vset:
            if best is None or m.start() < best:
                best = m.start()
            continue
        if exact:
            # exact pass: only a word that IS the verb counts, so a nearer
            # typo match in this group cannot outrank another group's verb
            continue
        # A plural-stem hit after a possessive/determiner is a noun, not a
        # verb ("for my records: remove milk" - "records" stems to the
        # create verb "record" and outranked the operative "remove").
        _prev = _matches[_i - 1].group(0) if _i else ""
        if _prev in ("my", "our", "your", "his", "her", "their", "the",
                     "a", "an", "this", "that", "these", "those"):
            continue
        if w.endswith("s") and len(w) > 3 and w[:-1] in vset:
            best = m.start() if best is None else min(best, m.start())
        elif w.endswith("ed") and len(w) > 4 and (w[:-2] in vset
                                                 or w[:-1] in vset):
            best = m.start() if best is None else min(best, m.start())
        elif w.endswith("d") and not w.endswith("ed") and len(w) > 3 \
                and w[:-1] in vset:
            best = m.start() if best is None else min(best, m.start())
        elif w.endswith("ing") and len(w) > 5 and (w[:-3] in vset
                                                    or w[:-3] + "e" in vset):
            best = m.start() if best is None else min(best, m.start())
        elif len(w) >= 3:
            # a slipped verb ("scheule", "sepnt", "mak") is still the verb:
            # one Damerau edit to a group verb counts at this position,
            # two only for long verbs where collisions are rare
            for v in vset:
                if " " in v or len(v) < 4:
                    continue
                if _one_slip(w, v) or (len(v) >= 7 and len(w) >= 6
                                       and _edit_le2(w, v)):
                    best = m.start() if best is None else min(best, m.start())
                    break
    return best


def _edit_le2(w, v):
    """Damerau distance <= 2 (memoised through the slip cache's kin)."""
    from core_py.routing import RoutingMixin
    return RoutingMixin._edit_le(w, v, 2)


def could_be_a_slip(word, tool, spec, cands=()):
    """Whether a word the store could not place is a misspelling of its own.

    "what is on my shoping list" narrows to "shoping", which names no row and is
    not the store's name, so the turn was refused as if the subject had never
    existed. The store's name, the words it declares, and the values it already
    holds are what the person could have meant, and a word one slip from any of
    them is a misspelling rather than a subject the store is missing. Only the
    repairer can mend a misspelling, so the refusal has to be the kind of
    refusal that reaches it.
    """
    w = (word or "").strip().lower()
    if not w:
        return False
    forms = store_forms(tool, spec) | _vocabulary(spec)
    for row in cands or ():
        for key in ("item", "title", "name"):
            v = row.get(key)
            if v:
                # no strip: findall only keeps [a-z]+ runs, so surrounding
                # whitespace or punctuation never reaches the set anyway.
                forms.update(_WORD_RX.findall(str(v).lower()))
    return any(slips_apart(w, f) for f in forms if f)


def group_rows(rows, field, money_f):
    """One row per distinct value of a declared field, with its arithmetic.

    The grouping is the question's, the arithmetic is the engine's, and each
    group carries the count it covered so the answer can say how many records
    sit under a total.
    """
    groups = {}
    for r in rows:
        key = str(r.get(field) or "").strip() or "(empty)"
        g = groups.setdefault(key, {"key": key, "count": 0, "sum": 0.0})
        g["count"] += 1
        if money_f:
            try:
                g["sum"] += float(r.get(money_f) or 0)
            except (TypeError, ValueError):
                pass
    out = sorted(groups.values(),
                 key=lambda g: (-(g["sum"] if money_f else g["count"]),
                                g["key"]))
    for g in out:
        # Six places: see the sum note in handle_exec. The figure is money,
        # but the rows are the evidence and the total must not disagree
        # with them by a cent the archive holds.
        g["sum"] = round(g["sum"], 6)
    return out[:12]


def row_noun(text):
    """The kind of row a superlative question names, as in "which hive".

    "which hive gave the most honey" asks about the honey column and names the
    row by the column that identifies it: hive is what a row is, not a thing the
    archive is missing. The word is only read this way when the plan already asks
    for an extreme, because "how much did i spend on lunch" names a value to
    filter on and has to keep doing so.
    """
    m = ROW_NOUN_Q.search(text or "")
    return m.group(1).strip().lower() if m else None


def slip_readings(word, rows, keys=("item", "title", "name")):
    """The values a misspelled word could have been reaching for.

    "how much did i spend on taxii" names a word the store does not hold and a
    word one letter from one it does. Refusing it is honest and useless: the
    person doubled a letter, and the answer they wanted is a query away. So the
    words the records hold are put within reach of it, with the same tolerance
    the subject reader already uses for "meetinggs".

    Returning every candidate rather than the best one keeps the decision where
    it belongs: one candidate is a reading, and two are a choice this engine has
    no basis for, which is what gets refused - and the refusal names them, so a
    word it could not read still tells the person what it nearly said.
    """
    w = (word or "").strip().lower()
    if not w:
        return set()
    near = set()
    for row in rows or ():
        for key in keys:
            v = row.get(key)
            if not v:
                continue
            for piece in _WORD_RX.findall(str(v).lower()):
                if piece != w and _slip(w, piece):
                    near.add(piece)
    return near


def _depth_followup(text):
    """True when the message is a BARE depth request on the last docs answer.
    Every word must be follow-up vocabulary - "tell me more about the
    warranty" carries a subject and stays a normal question."""
    low = " ".join(text.lower().split())
    if not re.match(r"^(?:a\s+|the\s+)?(?:more|go deeper|deeper|expand|"
                    r"elaborate|tell me more"
                    r"|continue|in more depth|more in depth|further"
                    r"|a bit more|more detail|more explanation)\b", low):
        return False
    return all(w in DEPTH_FOLLOWUP_WORDS
               for w in _WORD_RX.findall(low))


PUT_OFF_RE = re.compile(r"^\s*put\s+off\b", re.IGNORECASE)


DEPTH_FOLLOWUP_WORDS = {
    "more", "deeper", "deep", "depth", "in", "explanation", "explain",
    "detail", "details", "expand", "elaborate", "continue", "tell", "me",
    "please", "about", "it", "that", "this", "go", "on", "the", "answer",
    "further", "bit", "little", "some", "of", "what", "you", "just", "said",
    "a"}


# sent by the server, never typed: forget the change that is waiting for a yes
DROP_PENDING = "\x1fdrop-pending"


PURE_CONFIRM = {"confirm", "yes", "yep", "yeah", "sure", "do it",
                "go ahead", "ok", "okay", "yes please", "ok do it",
                "okay do it", "confirm please", "please confirm"}


ROW_NOUN_Q = re.compile(r"\b(?:which|what)\s+([a-z]{3,})\b", re.I)


STOCK_STATEMENT = re.compile(
    r"\A(?:remember (?:that )?)?(?:i have|i've got|i have got|we have|"
    r"there (?:is|are))\s+(?P<rest>.+)$", re.I)


_STOCK_QUESTION = re.compile(
    r"\b(?:how many|how much|what|which|who|whom|whose|where|when|why)\b",
    re.I)

STOCK_UNITS = frozenset(
    "litre litres liter liters bottle bottles carton cartons kilo kilos kg "
    "gram grams g pack packs can cans tin tins bag bags box boxes jar jars "
    "bunch bunches pint pints cup cups pound pounds lb lbs ounce ounces oz "
    "slice slices loaf loaves tub tubs".split())


_DECLINE_HEAD = {"wait", "hold", "hang", "stop", "cancel", "forget", "nvm",
                 "no", "nope", "nah", "never", "later", "skip", "decline",
                 "deny",
                 "reject", "dismiss"}


_DECLINE_SOFT = {"let", "me", "think", "about", "it", "a", "moment", "sec",
                 "second", "please", "thanks", "thank", "you", "for", "now",
                 "just", "yet", "on", "hold", "hmm", "that", "this", "the",
                 "one", "not", "mind", "matter"}


def slips_apart(a, b):
    """Whether two words are one slip apart: one insertion, deletion or swap.

    A ruling rather than a fuzzy score, and the caller only uses it to decide
    whether a word the store could not place is worth offering to the repairer.
    Being generous here cannot put a wrong record into an answer: it can only
    let the decoder propose, and the gates still decide.
    """
    a, b = (a or "").strip().lower(), (b or "").strip().lower()
    if not a or not b or a == b:
        return False
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(1 for x, y in zip(a, b) if x != y) == 1 or transposed(a, b)
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]



from core_py.shared_words import (  # noqa: E402,F401
    ASPECT_WORDS, BASE_DATE, COMPARE_Q, COUNT_Q,
    DATE_WORDS, FUNCTION_WORDS, GROUP_Q, MAX_Q,
    MIN_Q, NOT_ON_HAND_WORDS, ON_HAND_Q, PARENT,
    POSSESSIVE_STOP_WORDS, QUALIFIER_Q, SHAPE_WORDS, SHAPING_WORDS,
    SUM_Q, TOPIC_TAIL_WORDS, WEEK, WEEKDAY_NAMES, _CORRECTION_NO,
    _CORRECTION_NO_MINE, _CORRECTION_SOFT, _base_week, _kw_rx,
    _name_forms, _slip, _vocabulary, aggregate_plan,
    asks_on_hand, corrected_statement, declares_stock, misspells_the_store,
    names_the_store, possessive_tail, qualifier_word, store_forms,
    subject_word, topic_text,
)
