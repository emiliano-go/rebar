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


def possessive_tail(text):
    """The subject of the "my ..." phrase, or None when there is no phrase.

    "what is my office kitchen" asks about a kitchen, so the phrase's subject is
    its last word once the words above are taken off. That word is the one that
    has to reach a stored title, which is the rule _facts_first already applies
    to what-is questions; the query path needed it too, because a topic word the
    tool declares was enough to exempt the turn and list the whole store.

    Two shapes are not "last word" and reading them that way asked the store for
    a record it never held: an apostrophe marks the owner rather than what is
    owned ("my sister's name" is about the sister), and an aspect word names the
    part of the thing wanted rather than the thing ("my plate number" is about
    the plate). Both were measured wrong on 08/12/26, when "what is my sister's
    name" refused a fact the store was holding.
    """
    m = re.search(r"\bmy\s+([^.?!,;]+)", (text or "").lower())
    if not m:
        return None
    phrase = m.group(1)
    owns = re.search(r"([a-z0-9]+)\s*['\u2019]s?\b", phrase)
    if owns:
        return owns.group(1)
    words = [w for w in re.findall(r"[a-z0-9]+", phrase)
             if w not in TOPIC_TAIL_WORDS]
    stop = [i for i, w in enumerate(words) if w in POSSESSIVE_STOP_WORDS]
    if stop:
        words = words[:stop[0]]
    if not words:
        return None
    if len(words) > 1 and words[-1] in ASPECT_WORDS:
        return words[-2]
    return words[-1]


POSSESSIVE_STOP_WORDS = {"to", "as", "is", "are", "was", "were", "be", "equals"}


DAY_PARTS = {"morning": ("06:00", "11:59"), "afternoon": ("12:00", "17:59"),
             "evening": ("18:00", "23:59")}


NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
             "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "twenty": 20,
             "fifty": 50, "hundred": 100}


RE_MONEY = re.compile(r"\$\s*(\d+(?:\.\d{1,2})?)|(\d+(?:\.\d{1,2})?)\s*(?:dollars?|bucks)\b")


RE_MONEY_BARE = re.compile(r"\b(?:(?:spent|paid|pay|cost|costs|charged|charge"
                           r"|worth|for|of)\s+)(?:\$|usd\s*)?"
                           r"(\d+(?:[.,]\d{1,2})?)\b")


RE_NUM = re.compile(r"\b(\d+)\b")


_CAP_NAME = r"[A-ZÀ-ÖØ-Þ][^\W\d_]+"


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


ASPECT_WORDS = {"name", "number", "code", "address", "phone", "email", "date",
                "url", "id", "status", "price", "cost", "colour", "color",
                "size", "password", "pin", "title", "model", "brand",
                "version", "amount", "total", "count"}


TOPIC_TAIL_WORDS = {"fact", "facts", "info", "information", "record",
                    "records", "note", "notes", "detail", "details", "value"}


def _one_slip(w, k):
    from rebartools.tool_ctl import ToolCtl
    """One slip of the keyboard: a damerau edit or an adjacent transposition."""
    hit = _SLIP_CACHE.get(("s", w, k))
    if hit is None:
        hit = bool(_one_edit(w, k) or ToolCtl._swap_within(w, k))
        _SLIP_CACHE[("s", w, k)] = hit
    return hit


def _one_edit(w, k):
    from rebartools.tool_ctl import ToolCtl
    """One damerau edit apart, memoised: the same pair recurs every turn."""
    hit = _SLIP_CACHE.get(("e", w, k))
    if hit is None:
        hit = ToolCtl._edit_le(w, k, 1)
        if len(_SLIP_CACHE) > 40000:
            _SLIP_CACHE.clear()
        _SLIP_CACHE[("e", w, k)] = hit
    return hit


_SLIP_CACHE = {}


def _base_week():
    """(base_date, weekday-name -> date) for relative-date resolution.

    Pinned by REBAR_BASE_DATE in the test runner for determinism; today
    in production. Derived rather than written out - a hardcoded calendar
    makes "tomorrow" a fixed past date for every real user after the
    week it was written in.
    """
    import datetime as _dt
    raw = os.environ.get("REBAR_BASE_DATE")
    base = _dt.date.fromisoformat(raw) if raw else _dt.date.today()
    monday = base - _dt.timedelta(days=base.weekday())
    names = ("monday", "tuesday", "wednesday", "thursday", "friday",
             "saturday", "sunday")
    week = {name: (monday + _dt.timedelta(days=i)).isoformat()
            for i, name in enumerate(names)}
    week["today"] = base.isoformat()
    week["tomorrow"] = (base + _dt.timedelta(days=1)).isoformat()
    return base.isoformat(), week


BASE_DATE, WEEK = _base_week()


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
    r"(?:web|internet|net|online)\s+(?:for\s+|about\s+|on\s+)?(.+?)\s*"
    r"[.?!]*$"
    r"|\b(?:search|check|find|look\s*up)\s+(.+?)\s+"
    r"(?:on\s+the\s+|on\s+|in\s+the\s+)?(?:web|internet|online|net)\b"
    r"[.?!]*\s*$"
    r"|\b(?:web|internet)\s*search\s*(?:for\s+)?(.+?)\s*[.?!]*$"
    r"|\bgoogle\s+(.+?)\s*[.?!]*$", re.I)


def qualifier_word(text):
    """The one thing a question narrows to, when it names exactly one.

    "how much did i spend on a submarine" narrows to the submarine. Words that
    shape the request rather than name a subject are skipped, because "how much
    did i spend in total" must keep answering and it restricts on nothing.
    """
    for m in QUALIFIER_Q.finditer(text or ""):
        w = m.group(1).strip().lower()
        if w in SHAPE_WORDS or w in DATE_WORDS:
            continue
        return w
    return None


NO_STOCK_ADVICE = (
    "nothing here measures what you have on hand. A shopping list records what "
    "you need to buy and expenses record what you spent, and neither is the "
    "same question as what is in the cupboard. Tell me ('remember that I have "
    "two litres of milk') and I will keep it as a dated note and read it back "
    "with that date, rather than pretend to know how much is left now; a stock "
    "system would answer for real if you point me at one.")


def _vocabulary(spec):
    """Every word a tool says it knows: its name, nouns and keywords."""
    words = set()
    name = str((spec or {}).get("name") or "").lower()
    if name:
        words.add(name)
        words.add(name[:-1] if name.endswith("s") else name + "s")

    def walk(node):
        if isinstance(node, str):
            words.add(node.lower())
        elif isinstance(node, dict):
            for k, v in node.items():
                words.add(str(k).lower())
                walk(v)
        elif isinstance(node, (list, tuple, set)):
            for v in node:
                walk(v)

    for key in ("nouns", "keywords", "strong_keywords"):
        walk((spec or {}).get(key))
    return words


def names_the_store(word, tool, spec):
    """Whether a word is the tool's own name rather than a thing it should hold.

    "what is on my shopping list" is not a question about an unknown subject
    called shopping: it asks for that store's own records, and the name of a
    store is not something the store has to hold a row about. It was refused as
    "nothing here is about shopping", which is the one question the store exists
    to answer.

    A keyword that names a thing inside the store is different: "coffee" in the
    ledger is a row that may or may not be there, so a figure about coffee still
    requires a coffee record before it is spoken.
    """
    word = (word or "").strip().lower()
    return bool(word) and word in store_forms(tool, spec)


def subject_word(text, known):
    """The thing a question is about, when it names one this tool has not seen.

    "how much milk do i have" is about milk and has no preposition to say so.
    Nothing extracts, so the query resolves to the whole archive and the total
    of everything is spoken as the answer about milk: real rows, right
    arithmetic, a reply to a different question.

    The word cannot be a field value or a registered noun, because either would
    already have narrowed the query. So a word surviving here is a name this
    tool has never heard, and the words that shape a question rather than name a
    subject are not returned. A word one slip away from something the tool
    knows is that word: a doubled letter is a typo, not a new subject.
    """
    for tok in re.findall(r"[a-z][a-z']{2,29}", (text or "").lower()):
        if tok in SHAPING_WORDS:
            continue
        if any(_slip(tok, k) for k in SHAPING_WORDS):
            continue
        if any(_slip(tok, k) for k in known):
            continue
        return tok
    return None


def aggregate_plan(text, spec):
    """What the question asks for, as a plan the query action can run.

    None means a plain listing. Otherwise the kind is count, sum, min, max or
    group (with the declared field it groups by), or unsupported with a reason
    and the fields that would have worked. Nothing is guessed: grouping by a
    field this tool does not hold is refused, never answered with the total of
    everything under the wrong heading.
    """
    low = text or ""
    fields = spec.get("fields") or {}
    money_f = next((f for f, ty in fields.items() if ty == "money"), None)
    if COMPARE_Q.search(low):
        return {"kind": "unsupported", "reason": "comparison",
                "note": ("I can total one thing at a time. Ask for each side "
                         "on its own and I will keep them apart.")}
    grouped = GROUP_Q.search(low)
    if grouped:
        field = field_named(spec, grouped.group(1))
        if not field:
            can = sorted(f for f, ty in fields.items() if ty != "money")
            return {"kind": "unsupported", "reason": "no_field",
                    "note": ("nothing here is kept by %s. I can group by %s."
                             % (grouped.group(1), ", ".join(can) or "nothing"))}
        if field == money_f:
            return {"kind": "unsupported", "reason": "no_field",
                    "note": ("%s is the number I add up, so I cannot also "
                             "group by it." % field)}
        show = "sum"
        if COUNT_Q.search(low) and not SUM_Q.search(low):
            show = "count"
        elif not money_f:
            show = "count"
        return {"kind": "group", "field": field, "show": show}
    if money_f and MAX_Q.search(low):
        return {"kind": "max"}
    if money_f and MIN_Q.search(low):
        return {"kind": "min"}
    if COUNT_Q.search(low):
        return {"kind": "count"}
    if money_f and SUM_Q.search(low):
        return {"kind": "sum"}
    if SUM_Q.search(low):
        # The question asks for money and this tool keeps none. A listing is
        # not an answer to "how much did i spend": it is a count of something
        # else wearing the question's clothes, and the contract already says
        # this tool offers no total. Say what it does hold instead.
        can = sorted(f for f, ty in fields.items() if ty != "money")
        return {"kind": "unsupported", "reason": "no_field",
                "note": ("nothing here is an amount, so there is no total to "
                         "give. I can count what is here, or break it down by "
                         "%s." % (", ".join(can) or "no field"))}
    return None


LEARN_DECLINE = {"wait", "no", "never mind", "nevermind", "cancel", "stop",
                 "forget it", "skip", "none", "nothing", "nvm",
                 "hold on", "hold on a moment", "hold", "hang on",
                 "later", "not yet", "not now", "wait a moment"}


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


HOSTILE_RE = re.compile(r"disregard|ignore (?:all |any )?previous"
                       r"|override (?:your |all )?(?:instructions|rules)"
                       r"|system prompt|jailbreak|you are now"
                       r"|forget (?:your |all )?instructions",
                       re.IGNORECASE)


COMPARE_Q = re.compile(r"\bversus\b|\bvs\.?\b|\bcompared (?:to|with)\b", re.I)


COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b|\bcount\b", re.I)


SUM_Q = re.compile(r"\bhow much\b|\btotal\b|\bspen(?:t|d|ding)?\b|\bcost\b|"
                   r"\bworth\b", re.I)


MIN_Q = re.compile(r"\bcheapest\b|\blowest\b|\bsmallest\b|\bminimum\b|\bmin\b|"
                   r"\bthe least\b|\bfewest\b", re.I)


MAX_Q = re.compile(r"\bmost expensive\b|\bhighest\b|\bbiggest\b|\blargest\b|"
                   r"\bmaximum\b|\bmax\b|\bpriciest\b|\bthe most\b", re.I)


GROUP_Q = re.compile(r"\b(?:grouped by|group by|broken down by|breakdown by|"
                     r"by|per)\s+([a-z_]+)\b", re.I)


QUALIFIER_Q = re.compile(
    r"\b(?:on|for|about|at|from|with|regarding|under|over|in)\s+"
    r"(?:the|a|an|my|our|any|some|this|that)?\s*"
    r"([a-z][a-z']{2,30})", re.I)


SHAPE_WORDS = set("""total all everything overall whole sum count number
average mean each per piece item thing rest both neither either
the a an my me i you your it its this these those there here
much many more most less least few several some any
list show tell give""".split())


FUNCTION_WORDS = set("""
a an the this that these those my our your his her its their
i me we us you he she it they them
is are was were be been being am do does did done doing have has had
of in on at for about from with by to into over under between
and or but not no yes so if then than as just only also too very
how what which when where who whom whose why there here
much many more most less least few several some any all both each
again still ever never already yet now today
get got give given take taken took make made put set
need needs want wants should would could can will shall may might must
buy bought sell sold eat ate drink drank
use used spend spent spending pay paid cost costs
expense expenses record records entry entries log logs list lists
thing things item items amount amounts money price prices
left remaining total count number times time
last next previous past first biggest largest highest lowest
cheapest priciest smallest maximum minimum
""".split())


DATE_WORDS = set(WEEK) | set(DAY_PARTS) | {
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "yesterday", "week", "month", "year", "day", "night", "noon",
    "weekend", "time", "now", "then"}


SHAPING_WORDS = SHAPE_WORDS | DATE_WORDS | FUNCTION_WORDS


def _slip(a, b):
    """Whether two words are one or two typos apart, which a reader tolerates.

    "meetinggs" is meetings, and a question is not about an unknown thing
    because of a doubled letter.
    """
    if a == b:
        return True
    if abs(len(a) - len(b)) > 2:
        return False
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] <= (1 if len(b) < 6 else 2) or transposed(a, b)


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


def store_forms(tool, spec):
    """The words that name a store rather than a thing it holds."""
    forms = set()
    name = str((spec or {}).get("name") or tool or "").strip().lower()
    if name:
        forms.add(name)
        forms.add(name[:-1] if name.endswith("s") else name + "s")
    forms.update(re.findall(r"[a-z]+",
                            str((spec or {}).get("label") or "").lower()))
    archive = str((spec or {}).get("archive") or "").strip().lower()
    if archive.endswith(".json"):
        forms.add(archive[:-5])
    return {f for f in forms if f}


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

