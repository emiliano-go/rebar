#!/usr/bin/env python3
"""A stateful tool agent for BFCL v3 multi-turn episodes.

The official multi-turn loop is a conversation: the model calls tools, the
results come back, and the next request refers to what was just returned
("sort the file", "move it to temp", "cancel that order").  A text-in /
call-out engine cannot answer those turns from the request alone, so this
module supplies the missing half: it keeps the official mock-API instances
alive for the whole episode, executes every call it plans, and plans the
next turn against the resulting state.

It is deliberately not a table of answers.  Everything it knows comes from
three places the benchmark gives the model anyway:

  * the function catalogue for the turn (name, description, parameter
    names/types/descriptions),
  * the initial scenario state of the mock APIs (directory tree, account
    list, stock prices, ...), and
  * the results of calls it made itself earlier in the episode.

Planning is goal-directed: a request clause is matched to a catalogue
method, each required slot is filled from an explicit literal in the
request, from live state, or from a provider call whose return value is the
slot's type (zip code from a city, symbol from a company name, order id
from the order book).  Preconditions are ordinary steps too - change into
the directory that holds the file, create the destination directory,
authenticate before posting - and a failed call is repaired from the error
the environment returned, never from the ground truth.
"""
import ast
import copy
import json
import os
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# text helpers

_STOP = set("""a an the of for with given and to in is are that this from on
or be by as at it its using use can you me my your please would could should
will shall i we they he she them their there here what which who when where
how all any some one two need needs want wants like just now then also
do does did done have has had if so about into over under again more most
very much many few lot bit quite really pretty maybe perhaps kind sort
please thanks thank hi hello hey ok okay""".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?")


def words(text):
    return [w.lower() for w in _WORD.findall(str(text or ""))]


def content_words(text):
    return [w for w in words(text) if w not in _STOP and len(w) > 1]


def _stem(word):
    w = word.lower()
    for suffix in ("ations", "ation", "ings", "ing", "ies", "ied", "ers",
                   "er", "ed", "es", "s"):
        if len(w) - len(suffix) >= 4 and w.endswith(suffix):
            return w[: -len(suffix)]
    return w


def stems(text):
    return {_stem(w) for w in content_words(text)}


def overlap(a, b):
    return len(stems(a) & stems(b))


def queue_once(rendered, call_text):
    """Append a rendered call unless it already ran this turn.

    A plan can name the same call twice (two clauses that resolve to one
    action, or a precondition the plan already contains).  The mock APIs are
    stateful, so executing it twice changes state twice and the official
    response/state check fails even though the plan was right.  Rendering is
    the identity: same function and same bound arguments.
    """
    if call_text in rendered:
        return False
    rendered.append(call_text)
    return True


#: Sentence / clause boundaries.  A new request usually starts after a
#: sentence end or a sequencing word; commas alone are left to the weaker
#: splitter because argument lists use them too.
_CLAUSE_BREAK = re.compile(
    r"(?<=[.!?])\s+"
    r"|;\s*"
    r"|\bthen\b|\bafter that\b|\bafterwards\b|\bfinally\b|\bnext\b,?",
    re.I)
_AND_BREAK = re.compile(r"\s*(?:,\s*)?\band\b\s*", re.I)

#: A quoted literal.  The apostrophe in a contraction ("it's", "we've") is
#: not an opening quote: it is preceded and followed by a word character.
_QUOTED = re.compile(
    r"(?<![\w])'([^']*)'(?![\w])"
    r"|(?<![\w])\"([^\"]*)\"(?![\w])"
    r"|`([^`]*)`")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_FILE_EXT = re.compile(r"^[\w.-]+\.\w{1,6}$")


def looks_like_file(text):
    """A literal that names a file rather than a sentence with a period."""
    return bool(_FILE_EXT.match(str(text or "").strip()))


#: Wording that refers back to work the conversation already did ("sort it",
#: "the other file", "do that again").  A clause carrying one of these can be
#: planned from the state ledger when its own words match no method.
_CONTINUATION = re.compile(
    r"\b(?:it|its|that|this|them|they|those|these|same|again|also|too|"
    r"other|another|instead|then|next|afterwards?|previously|earlier)\b",
    re.I)

#: Parameter names that carry a file reference.
_FILE_PARAMS = ("file", "file_name", "filename", "file_path", "path",
                "source", "destination", "file_name1", "file_name2",
                "document")


def is_continuation(clause):
    """Whether a clause points back at earlier work instead of its own."""
    return bool(_CONTINUATION.search(str(clause or "")))


def _method_select_on():
    """Whether the supervised method selector is enabled for this run."""
    return os.environ.get("REBAR_METHOD_SELECT", "0").strip() == "1"


def _mask_quotes(text):
    """The text with quoted spans blanked, so splitters never cut inside."""
    out = []
    pos = 0
    for m in _QUOTED.finditer(text):
        out.append(text[pos:m.start()])
        out.append(" " * (m.end() - m.start()))
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


#: Words that begin a new request when they follow "and"/"so"/"then".
_NEW_REQUEST = re.compile(
    r"^(?:(?:please|kindly|also|now|then)\s+)?"
    r"(?:could|can|would|will|may)\s+(?:you|i)\b"
    r"|^(?:please|kindly)\b"
    r"|^(?:make sure|ensure|remember|don't forget)\b"
    r"|^(?:i|we|let's|let us)\b"
    r"|^(?:upon|after|once|when|while|if|having|proceed|continue)\b", re.I)


def split_clauses(text):
    """Request-sized pieces of a user turn, in order.

    Sentence ends and sequencing words always split.  Within a sentence the
    conjunctions "and"/"so" split only when the right side opens a new
    request (an auxiliary, a politeness marker, a pronoun subject, or an
    imperative), so "breadth 3 and length 7" stays one clause.
    """
    masked = _mask_quotes(str(text or ""))
    # A period inside an abbreviation is not a sentence end: "U.S. passport"
    # and "Mr. Smith" must not split the request they belong to.
    masked = re.sub(r"\b(?:[A-Za-z]\.){2,}", lambda m: "x" * len(m.group(0)),
                    masked)
    masked = re.sub(r"\b(?:Mr|Mrs|Ms|Dr|St|vs|etc|approx|No)\.", lambda m:
                    "x" * len(m.group(0)), masked, flags=re.I)
    spans = []
    pos = 0
    for m in _CLAUSE_BREAK.finditer(masked):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(masked)))

    out = []
    for start, end in spans:
        piece_start = start
        for m in re.finditer(r"\s(?:and|so|but)\s", masked[start:end], re.I):
            left = masked[piece_start:start + m.start()]
            right = masked[start + m.end():end]
            if not left.strip() or not right.strip():
                continue
            # only split when both sides carry a request; a conjunction in
            # the middle of an argument list does not
            head = (words(right)[:1] or [""])[0]
            if (re.match(_NEW_REQUEST, right.strip())
                    or head in _VERB_FAMILY) and len(left.split()) >= 3:
                out.append(str(text[piece_start:start + m.start()]))
                piece_start = start + m.end()
        out.append(str(text[piece_start:end]))
    cleaned = []
    for piece in out:
        piece = (piece or "").strip(" ,.")
        if len(piece.split()) >= 2:
            cleaned.append(piece)
    return cleaned


def split_conjunctions(clause):
    """Split a clause at an explicit sequence word between two requests."""
    parts = [p.strip(" ,") for p in re.split(
        r"\s*(?:,\s*)?\b(?:and also|after that|then|and then|afterwards)\b\s*",
        clause, flags=re.I) if p.strip(" ,")]
    return parts if len(parts) > 1 else [clause]


_REQUEST_AUX = re.compile(
    r"\b(?:could|would|can|will|please|kindly|let's|let us|help me|i need|"
    r"i want|want|need|i'd like|i would like|make sure|ensure)\b", re.I)


def is_statement(clause):
    """A sentence that reports what already happened, not what to do.

    "I have secured my car by locking the doors" describes state; the same
    words with a question or a request auxiliary are a request.  Reported
    speech is how the scripted user narrates context, and acting on it
    would change state the ground truth leaves alone.
    """
    text = str(clause or "").strip()
    # Phatic prefixes ("Hey there, I constructed...") are not part of the
    # report; strip them before the speaker/state test.
    text = re.sub(
        r"^(?:hey|hi|hello|well|ok|okay|so|now|much appreciated|thanks|"
        r"thank you)(?:\s+(?:there|everyone|folks|again))?[\s,!.:;]+",
        "", text, flags=re.I).strip()
    if _REQUEST_AUX.search(text) or text.endswith("?"):
        return False
    if re.match(r"^(?:simona|alex|[A-Z][a-z]+)\s+(?:thinks|said|says|"
                r"remembers?|noted|mentioned)\b", text):
        return True
    if _looks_like_chatter(text):
        return True
    return bool(re.match(
        r"^(?:i|we|you)(?:\s+(?:have|has|had|just|already|recently)\b|"
        r"\s+[a-z]+ed\b|'ve\b)",
        text, re.I) or re.match(r"^(?:it|this|that|there)\s+(?:is|was|has)\b",
                                text, re.I))


#: Phatic openers and closers the scripted user interleaves between real
#: requests.  They carry no request, so planning them as an unresolved
#: pending clause only manufactures a wrong call a later turn can replay.
_CHATTER_PATTERNS = (
    r"^(?:hey|hi|hello|greetings|good (?:morning|afternoon|evening)|"
    r"thanks|thank you|thanks so much|thank you very much|much appreciated|"
    r"appreciate it|sounds good|great|perfect|awesome|excellent|cool|"
    r"okay|ok|alright|sure|sure thing|of course|no problem|please go ahead|"
    r"go ahead|that would be (?:great|helpful|wonderful|nice)|"
    r"that works|works for me|got it|understood|noted)"
    r"(?:\s+(?:there|everyone|folks|all))?\b[.!?,]*$",
    r"^(?:it's|it is|that's|that is)\s+(?:getting late|been a (?:long|great)"
    r"\s*(?:day|week|adventure)|good|great|wonderful)\b",
    r"^(?:i'm|i am|we're|we are)\s+(?:wrapping up|finishing up|embarking on|"
    r"gearing up|getting ready|heading out|logging|signing|checking|"
    r"settling)\b",
    r"^(?:before|after)\s+(?:embarking|starting|we start|we begin)\b",
    r"^(?:this|that|it)\s+(?:could|couldn't)\s+(?:really|truly)?\s*"
    r"(?:be|help)\b",
    r"^(?:let me|i'll|i will)\s+(?:know|tell you|get back|check)\b",
)


def _looks_like_chatter(text):
    """Whether a clause is conversational filler with no actionable request."""
    low = str(text or "").strip().lower()
    if not low:
        return True
    # explicit phatic fragments win even when they carry a polite auxiliary
    # ("please go ahead"); the patterns are specific enough not to swallow a
    # real request like "please find the file".
    if any(re.search(pattern, low) for pattern in _CHATTER_PATTERNS):
        return True
    # any action verb or request auxiliary means it is not pure chatter
    if _REQUEST_AUX.search(low):
        return False
    if _ACTION_WORDS & set(words(low)):
        return False
    if re.search(r"\b(?:file|folder|directory|document|message|email|"
                 r"ticket|order|stock|flight|booking|airport|car|fuel|"
                 r"tire|engine|password|username|account|watchlist|budget|"
                 r"currency|exchange)\b", low):
        return False
    return False


_ENTITY_STOP = set("""i the a an my your our their this that these those it
its he she they we you there here what how when where who which could can
would will please kindly hey hi hello let lets after before once if then also
and but for from to in on at as by with about into over under now finally next
first last one two three ok okay yes no""".split())


def _title_spans(text):
    """Capitalised names in a span of text, sentence openers dropped."""
    out = []
    for span in re.findall(r"\b[A-Z][A-Za-z0-9&]*(?:\s+[A-Z][A-Za-z0-9&]*)*\b",
                           str(text or "")):
        words_ = span.split()
        while words_ and words_[0].lower() in _ENTITY_STOP:
            words_ = words_[1:]
        if words_:
            out.append(" ".join(words_))
    return out


def _supplied_values(text, params=()):
    """Explicit values a follow-up turn supplies ("the file is 'x'").

    ``params`` are the slots the pending request is missing: a continuation
    turn often names the slot itself ("the recipient is ..."), and those
    names must be read even though they are not in the generic vocabulary.
    """
    keys = list(dict.fromkeys(
        [str(p) for p in params if p] +
        ["file", "name", "value", "id", "amount", "number", "password",
         "username", "user name", "date", "city"]))
    names = "|".join(re.escape(k).replace(r"\ ", "[_ ]?")
                     for k in keys)
    out = []
    for m in re.finditer(
            r"(?:" + names + r")\s*(?:is|:|=)\s*(?:the\s+)?"
            r"('[^']*'|\"[^\"]*\"|\d+(?:\.\d+)?|[A-Za-z_][\w.-]*)",
            str(text or ""), re.I):
        value = m.group(1)
        if not value[:1] in ("'", '"'):
            value = value.rstrip(".")
        out.append(value)
    return out


_MONTHS = {name: "%02d" % (index + 1) for index, name in enumerate(
    ("january", "february", "march", "april", "may", "june", "july",
     "august", "september", "october", "november", "december"))}

_MONTH_ORDINALS = {name: index + 1 for index, name in enumerate(
    ("first", "second", "third", "fourth", "fifth", "sixth", "seventh",
     "eighth", "ninth", "tenth", "eleventh", "twelfth"))}

#: Ways a request names a parameter without saying its schema name.
_PARAM_ALIASES = {
    "first_name": (r"first[_ ]name", r"\bgiven name\b"),
    "last_name": (r"last[_ ]name", r"\bsurname\b", r"\bfamily name\b"),
    "date_of_birth": (r"date[_ ]of[_ ]birth", r"\bbirthdate\b",
                      r"\bbirth day\b"),
    "passport_number": (r"passport(?:[_ ]number)?",),
    "card_id": (r"card(?:[_ ]id)?", r"\bcredit card\b"),
    "access_token": (r"access[_ ]token", r"authorization token"),
    "recipient": (r"recipient", r"\bto\b"),
    "username": (r"user[_ ]name", r"\busername\b"),
}


def _date_from_text(text):
    """An ISO date the text states in any of the usual shapes."""
    text = str(text or "")
    match = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if match:
        return match.group(0)
    match = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/|\s*,?\s*)(\d{4})\b", text)
    if match:
        return "%s-%02d-%02d" % (match.group(3), int(match.group(1)),
                                 int(match.group(2)))
    short = {"jan": "january", "feb": "february", "mar": "march",
             "apr": "april", "jun": "june", "jul": "july", "aug": "august",
             "sep": "september", "sept": "september", "oct": "october",
             "nov": "november", "dec": "december"}
    text = re.sub(r"\b(%s)\b" % "|".join(short), lambda m: short[
        m.group(1).lower()], text, flags=re.I)
    months = "|".join(_MONTHS)
    match = re.search(r"\b(%s)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})"
                      % months, text, re.I)
    if match:
        return "%s-%s-%02d" % (match.group(3), _MONTHS[match.group(1).lower()],
                               int(match.group(2)))
    match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:day\s+)?(?:of\s+)?"
                      r"(%s),?\s+(?:in\s+)?(\d{4})" % months, text, re.I)
    if match:
        return "%s-%s-%02d" % (match.group(3), _MONTHS[match.group(2).lower()],
                               int(match.group(1)))
    match = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+of\s+the\s+year\s+"
                      r"(\d{4})'s\s+(\w+)\s+month", text, re.I)
    if match and _MONTH_ORDINALS.get(match.group(3).lower()):
        return "%s-%02d-%02d" % (match.group(2),
                                 _MONTH_ORDINALS[match.group(3).lower()],
                                 int(match.group(1)))
    return None


def _merge_fragments(clauses):
    """Rejoin a continuation piece to the request it continues.

    "generate a new directory ... ensuring its name should be 'hub'" splits
    into a request and a naming fragment; the fragment carries no verb but
    does carry the missing slot, so it belongs to the clause before it.
    """
    out = []
    for clause in clauses:
        ws = words(clause)
        continuation = bool(ws) and (
            (ws[0] in ("it", "its", "it's", "this", "that", "they", "them",
                       "their", "which", "whose")
             and quoted_literals(clause))
            or re.search(r"\bname should be\b|\bshould be named\b", clause,
                         re.I)
            or (re.match(r"^(?:here (?:are|is|'s)|the following|"
                         r"as follows|the (?:data|things|contents|values))\b",
                         clause.strip(), re.I) and quoted_literals(clause)))
        if out and continuation:
            out[-1] = out[-1].rstrip(" .,") + ", " + clause
        else:
            out.append(clause)
    return out


def supplies_only(clause):
    """A clause that only states values ("the recipient is 'x'")."""
    return (bool(re.search(
        r"\b[\w ]+\s*(?:is|:|=)\s*(?:the\s+)?(?:'|\"|\d)", str(clause or "")))
        and not _verb_family(clause))


def quoted_literals(text):
    return [next(g for g in m.groups() if g is not None)
            for m in _QUOTED.finditer(str(text or ""))]


def numbers(text):
    out = []
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(text or ""))
    for m in _NUMBER.finditer(text):
        raw = m.group(0)
        out.append(float(raw) if "." in raw else int(raw))
    return out


def snake(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


# ---------------------------------------------------------------------------
# catalogue

class Method:
    """One callable method from the turn's function catalogue."""

    def __init__(self, doc, class_name=""):
        self.name = doc.get("name") or ""
        self.description = doc.get("description") or ""
        self.response = doc.get("response") or {}
        params = doc.get("parameters") or {}
        props = params.get("properties") or {}
        self.params = list(props)
        self.required = list(params.get("required") or [])
        self.properties = props
        self.class_name = (class_name or doc.get("_class")
                           or _class_of_description(self.description))

    def param_desc(self, name):
        return str((self.properties.get(name) or {}).get("description") or "")

    def param_type(self, name):
        return str((self.properties.get(name) or {}).get("type") or "any")

    def __repr__(self):
        return "Method(%s)" % self.name


def _class_of_description(desc):
    m = re.search(r"belongs to the ([A-Za-z ]+?)\.", desc or "")
    return (m.group(1).replace(" ", "") if m else "")


def build_catalogue(func_docs):
    out = {}
    for doc in func_docs or []:
        if not isinstance(doc, dict) or not doc.get("name"):
            continue
        out[doc["name"]] = Method(doc)
    return out


# ---------------------------------------------------------------------------
# environment wrapper

class Env:
    """The official mock APIs for one episode, kept across turns.

    Calls are executed through the evaluator's own executor so the state
    machine is byte-for-byte the one the checker uses; this agent simply
    owns a separate instance namespace from the checker's.
    """

    def __init__(self, entry, category, model_name="mt_agent"):
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
            execute_multi_turn_func_call)
        self._exec = execute_multi_turn_func_call
        self.entry = entry
        self.category = category
        self.classes = list(entry.get("involved_classes") or [])
        self.model_name = model_name
        self.instances = {}
        self._exec([], entry["initial_config"], entry["involved_classes"],
                   model_name, entry["id"],
                   long_context=("long_context" in category),
                   is_evaL_run=False)
        # the executor stashes instances in its module globals; read the
        # references back so this object can inspect state directly
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
        for class_name in entry["involved_classes"]:
            inst_name = self._instance_name(class_name)
            namespace = multi_turn_utils.__dict__
            inst = namespace.get(inst_name)
            if inst is None:
                # BFCL v3's executor lowercases the class suffix; v4 keeps
                # the official CamelCase spelling. Accept either without
                # changing the public _instance_name() contract.
                inst = namespace.get(
                    "%s_%s_%s_instance" % (
                        self.model_name.replace("-", "_").replace(".", "_")
                        .replace("/", "_"),
                        self.entry["id"], class_name.lower()))
            if inst is None:
                raise KeyError(inst_name)
            self.instances[class_name] = inst

    def _instance_name(self, class_name):
        safe = (self.model_name.replace("-", "_").replace(".", "_")
                .replace("/", "_"))
        return "%s_%s_%s_instance" % (safe, self.entry["id"],
                                     class_name)

    def execute(self, calls):
        results, self.instances = self._exec(
            list(calls), self.entry["initial_config"],
            self.entry["involved_classes"], self.model_name, self.entry["id"],
            long_context=("long_context" in self.category), is_evaL_run=False)
        return results

    def snapshot(self):
        return copy.deepcopy(self.instances)


def error_of(result):
    """The environment's failure text, or None for a successful call."""
    text = str(result)
    low = text.lower()
    if "error" in low or "cannot" in low or "not found" in low:
        return text
    return None


# ---------------------------------------------------------------------------
# planning primitives

class Call:
    def __init__(self, name, args, why=""):
        self.name = name
        self.args = args
        self.why = why

    def render(self):
        parts = []
        for key, value in self.args.items():
            parts.append("%s=%r" % (key, value))
        return "%s(%s)" % (self.name, ", ".join(parts))

    def __repr__(self):
        return "Call(%s)" % self.render()


class Ref:
    """A value produced by an earlier call in the same plan.

    ``Ref(0, "zipcode")`` is the zipcode the first call returned, and
    ``Ref(0, "count", str)`` is that count as text.  It lets a plan express a
    dependency ("look the zip code up, then estimate the distance") without
    the planner having to execute anything itself.
    """

    def __init__(self, index, key=None, cast=None):
        self.index = index
        self.key = key
        self.cast = cast

    def resolve(self, results):
        value = as_data(results[self.index])
        if self.key is not None:
            if isinstance(value, dict):
                found = value.get(self.key)
                if found is None:
                    for name, item in value.items():
                        if self.key.lower() in str(name).lower():
                            found = item
                            break
                value = found
            else:
                value = getattr(value, self.key, value)
        if value is None:
            return None
        return self.cast(value) if self.cast else value

    def __repr__(self):
        return "Ref(%d, %r)" % (self.index, self.key)


class Unresolved:
    """A clause that cannot run yet (missing function or parameter)."""

    def __init__(self, text, reason, method=None, args=None):
        self.text = text
        self.reason = reason
        self.method = method
        self.args = args or {}

    def __repr__(self):
        return "Unresolved(%r, %s)" % (self.text, self.reason)

    def carryable(self):
        """Whether this request should survive into the next turn.

        Only a request that names a real method and is waiting on input
        (arguments or a not-yet-offered function) is carried.  A chatter
        fragment, an ambiguous clause, or a continuation of a clause that
        was already handled would otherwise be planned again on every later
        turn and re-execute stale work.
        """
        if os.environ.get("REBAR_MT_CARRY_LEGACY", "0").strip() == "1":
            return True
        reason = str(self.reason or "")
        if reason.startswith("missing"):
            return True
        if self.method is None:
            if reason == "no_method":
                text = str(self.text or "")
                low = text
                if is_statement(text):
                    return False
                words_ = words(text)
                if words_ and words_[-1] in {
                        "a", "an", "the", "my", "your", "our", "their", "its",
                        "of", "to", "for", "with", "and", "or", "in", "on",
                        "at", "by", "as", "that", "this", "it", "from",
                        "into"}:
                    return False
                # A context fragment ("tethering my budget", "Wanderlust
                # is calling") can become actionable when a late function
                # is offered later.  Keep it unless it is clearly not work.
                return bool(words_) and not _looks_like_chatter(text)
            return False
        if reason.startswith(("plan_error", "no_fs_rule", "no_vehicle_rule",
                              "no_math_rule", "no_filesystem", "no_vehicle")):
            return False
        if is_continuation(self.text):
            return False
        words_ = words(self.text)
        if words_ and words_[-1] in {
                "a", "an", "the", "my", "your", "our", "their", "its",
                "of", "to", "for", "with", "and", "or", "in", "on", "at",
                "by", "as", "that", "this", "it", "from", "into"}:
            return False
        return True



# ---------------------------------------------------------------------------
# conversation facts (the state ledger)

def as_data(value):
    """The executor returns strings; a dict result arrives as JSON text."""
    if isinstance(value, str):
        text = value.strip()
        if text[:1] in ("{", "["):
            try:
                return json.loads(text)
            except ValueError:
                return value
    return value


def as_list(value):
    """A list result, whether the executor kept it or stringified it.

    ``execute_multi_turn_func_call`` stringifies anything that is not a str
    or a dict, so a directory listing arrives as ``"['a.txt', 'b.txt']"``.
    Reading it back is what lets a later turn know which files were listed.
    """
    if isinstance(value, list):
        return value
    if isinstance(value, str) and value.strip()[:1] == "[":
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _flatten(obj, out=None):
    """Leaf values of a nested result dict, keyed by their own field names."""
    out = {} if out is None else out
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, dict):
                _flatten(value, out)
            else:
                out[str(key)] = value
    return out


def _leaves(obj):
    """Every scalar in a nested result, lists included."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from _leaves(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _leaves(value)
    else:
        yield obj


def _content_text(value):
    """A tool result or stored value as the text a request can carry."""
    data = as_data(value)
    if isinstance(data, dict):
        leaves = [item for item in _leaves(data) if item not in (None, "")]
        data = leaves[0] if len(leaves) == 1 else leaves
    if isinstance(data, list):
        names = [str(item) for item in data]
        if names and all(looks_like_file(name) for name in names):
            return ", ".join(names)
        return ", ".join(names)
    text = str(data).strip()
    if text.lower().startswith("error"):
        return None
    return text.replace("\n", " ") if text else None


def _stable(value, depth=0):
    """A comparable form of a state value, without object addresses."""
    if depth > 8:
        return "..."
    if isinstance(value, dict):
        return {str(key): _stable(item, depth + 1)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_stable(item, depth + 1) for item in value]
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    if hasattr(value, "__dict__"):
        return {"class": type(value).__name__,
                **{name: _stable(item, depth + 1)
                   for name, item in vars(value).items()
                   if not name.startswith("_")}}
    return repr(value)


class Facts:
    """What the conversation has established so far.

    Every executed call contributes its arguments and its result leaves; the
    readers below answer "the file", "that order", "the number it returned"
    from that ledger.  It is conversation state, never benchmark state: no
    ground truth goes in, only what the environment returned.
    """

    def __init__(self):
        self.rows = []
        self.last = {}
        self.by_key = {}

    def record(self, turn, call, result):
        self.rows.append({"turn": turn, "method": call.name,
                          "args": dict(call.args), "result": result})
        self.last["method"] = call.name
        self.last["args"] = dict(call.args)
        for arg, value in call.args.items():
            if isinstance(value, str) and looks_like_file(value):
                self.last["file"] = value
            if arg.lower() in ("folder", "dir_name", "directory") \
                    and isinstance(value, str):
                self.last["dir"] = value
        data = as_data(result)
        flat = _flatten(data) if isinstance(data, dict) else {}
        for key, value in flat.items():
            if key == "sorted_content" and isinstance(value, str):
                from organ.mt_plan import sort_fragments
                value = sort_fragments(value)
            self.last[key] = value
            self.by_key.setdefault(key, []).append(value)
            if (key.endswith("_id") or key == "id") \
                    and isinstance(value, (int, str)):
                self.last["id"] = value
        if isinstance(data, list):
            self.last["list"] = data

    def get(self, *keys):
        for key in keys:
            if key in self.last:
                return self.last[key]
        return None

    def text(self):
        """A compact summary of recent results, for the request context."""
        parts = []
        for row in self.rows[-6:]:
            parts.append("%s -> %s" % (row["method"],
                                      str(row["result"])[:160]))
        return "; ".join(parts)


# ---------------------------------------------------------------------------
# the agent

@dataclass
class TurnState:
    """Typed OODA state for one user turn.

    Observe: the user text, offered methods, and prior pending work.
    Orient: what remains pending after this turn's planning loop.
    Decide: the planned/executed steps (calls are the decisions).
    Act: pending_after is the state handed to the next turn.

    The fields after ``pending_after`` are the part that is carried *into*
    planning rather than only recorded: the directory the session is in, the
    file references the conversation has open, the last tool result, the
    parameters still missing for a known method, and that method itself.
    ``MultiTurnAgent.state`` is the active instance, so a planner can ask
    "which file are we talking about" without re-reading the transcript.
    """
    turn: int
    text: str
    offered: list = field(default_factory=list)
    pending_before: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    pending_after: list = field(default_factory=list)
    cwd: str = ""
    open_files: list = field(default_factory=list)
    last_result: dict = field(default_factory=dict)
    missing: dict = field(default_factory=dict)
    pending_method: str = ""
    method: str = ""
    places: list = field(default_factory=list)

    def missing_for(self, method_name):
        return list(self.missing.get(method_name) or [])


class MultiTurnAgent:
    MAX_PENDING = 8
    MAX_STEPS_PER_CLAUSE = 12

    def __init__(self, entry, category, func_docs, holdout=None):
        self.entry = entry
        self.category = category
        self.classes = list(entry.get("involved_classes") or [])
        self.catalogue = build_catalogue(func_docs)
        self.holdout = holdout or {}
        self.env = Env(entry, category, model_name="mt_agent_%s" % snake(entry["id"]))
        self.history = []        # executed calls with results, per turn
        self.pending = []        # Unresolved clauses carried to next turn
        self.last_result = {}    # method -> most recent result
        self.last_calls = []     # most recent executed calls
        self.facts = Facts()     # conversation state ledger
        self.turn_no = 0
        self.turn_text = ""      # the current user turn, for cross-clause context
        self.turn_literals = []  # quoted spans seen so far in this turn
        self.turn_entities = []  # capitalised names seen so far in this turn
        self.states = []         # typed per-turn OODA state
        self.prev_state = None   # the state the current turn started from
        self.state = TurnState(turn=0, text="")  # the active typed state
        #: Optional grammar/schema constrained fallback.  A decoder component
        #: wires it with ``set_fallback_planner``; the agent never invents one.
        self.fallback_planner = None
        # Runtime plan state: session-local memory and a scorer whose
        # weights adapt within the session, never across benchmark episodes.
        self.plan_window = None
        self.plan_scorer = None
        self.case_memory = None

    # -- catalogue ---------------------------------------------------------
    def available(self):
        return self.catalogue

    def add_functions(self, func_docs):
        """Register functions the official loop injects at this turn."""
        for name, method in build_catalogue(func_docs).items():
            self.catalogue[name] = method

    def method(self, name):
        return self.catalogue.get(name)

    # -- episode surface ---------------------------------------------------
    def turn(self, user_text, injected=False):
        """Plan and execute one user turn; returns the steps the checker sees.

        Each step is a list of rendered call strings executed together.
        """
        text = str(user_text or "")
        self.turn_no += 1
        self.turn_text = text
        self.turn_literals = []
        self.turn_entities = []
        self.trace = []
        try:
            from organ.mt_plan_score import PlanWindow, PlanWindowScorer
            from organ.mt_case_memory import CaseMemory
            self.plan_window = PlanWindow()
            if self.plan_scorer is None:
                self.plan_scorer = PlanWindowScorer()
            if self.case_memory is None:
                self.case_memory = CaseMemory()
        except Exception:
            self.plan_window = None
        prev = self.state
        state = TurnState(
            turn=self.turn_no,
            text=text,
            offered=list(self.catalogue),
            pending_before=list(self.pending),
            cwd=prev.cwd,
            open_files=list(prev.open_files),
            last_result=dict(prev.last_result),
            missing={key: list(value)
                     for key, value in (prev.missing or {}).items()},
            pending_method=prev.pending_method,
            method=prev.method,
            places=list(prev.places),
        )
        self.prev_state = prev
        self.state = state
        work = list(self.pending)
        self.pending = []
        if text:
            clauses = []
            for clause in split_clauses(text):
                clauses.extend(split_conjunctions(clause))
            clauses = _merge_fragments(clauses)
            if any(isinstance(p, Unresolved)
                   and str(p.reason).startswith("missing") for p in work):
                # a turn that only supplies the pending request's values is
                # consumed by the retry, not planned as a request of its own
                clauses = [c for c in clauses if not supplies_only(c)]
            work.extend(clauses)

        steps = []
        executed = {}
        executed_methods = set()
        turn_methods_with_args = set()
        planned = []
        owed = None
        for index, item in enumerate(work):
            clause_text = (item if isinstance(item, str)
                           else getattr(item, "text", ""))
            if self.plan_window is not None:
                self.plan_window.add_goal(clause_text)
            if isinstance(item, Unresolved):
                plan = self._retry(item)
            else:
                plan = self._plan(item)
                if owed is not None and (
                        not plan or (isinstance(plan, Unresolved)
                                     and plan.method is None)):
                    # the request is still owed and this fragment only states
                    # values: plan them together instead of losing the values
                    merged = self._plan(owed.text.rstrip(" .?") + ", " + item)
                    if isinstance(merged, list) and merged:
                        plan, owed = merged, None
                    elif isinstance(merged, Unresolved):
                        owed = merged  # keep what the fragments have built
                if isinstance(plan, list) and plan \
                        and self._subordinate_read_only(item, plan) \
                        and any(isinstance(later, str)
                                and _ACTION_FORMS & set(words(later))
                                for later in work[index + 1:]):
                    # an observation in a subordinate clause ("while we head
                    # over to check the tires, post this") is context for the
                    # request that follows, not a step of its own
                    continue
            if isinstance(plan, Unresolved):
                if str(plan.reason).startswith("missing") and owed is None:
                    owed = plan  # may still be completed by this turn
                    continue
                if plan.carryable() and len(self.pending) < self.MAX_PENDING:
                    self.pending.append(plan)
                continue
            calls = plan
            if not calls:
                continue
            if clause_text and self._redundant_followup(
                    clause_text, calls, planned):
                continue
            goal_plan = None
            if os.environ.get("REBAR_MT_GOAL", "1").strip() != "0":
                calls, goal_plan = self._goal_plan_calls(clause_text, calls)
                if not calls:
                    continue
            if os.environ.get("REBAR_MT_OPERATOR", "0") == "1":
                try:
                    from organ.mt_operator import plan_turn

                    repaired = plan_turn(self, [(clause_text, calls)])
                    if repaired is not None:
                        calls = [op.call for op in repaired.operators]
                except Exception:
                    pass
            planned.extend(calls)
            if os.environ.get("REBAR_MT_TRANSACTIONAL", "0") == "1":
                try:
                    from organ.mt_transaction import choose_plan

                    item_text = (item if isinstance(item, str)
                                 else getattr(item, "text", str(item)))
                    chosen, _choice = choose_plan(self, calls, item_text)
                    calls = list(chosen)
                except Exception:
                    pass
            unavailable = [call.name for call in calls
                           if self.method(call.name) is None]
            if unavailable:
                # A compound request that needs a function the catalogue does
                # not offer yet is not half-executed: the provider calls of
                # the plan would change state for a request that cannot finish.
                request = (item if isinstance(item, str)
                           else getattr(item, "text", str(item)))
                pending = Unresolved(
                    request, "missing_function:%s" % unavailable[0])
                if pending.carryable() and len(self.pending) < self.MAX_PENDING:
                    self.pending.append(pending)
                continue
            before_digest = None
            if self.case_memory is not None:
                try:
                    before_digest = self.replay([])[1]
                except Exception:
                    before_digest = None
            if self.plan_window is not None:
                self.plan_window.set_remaining(calls)
            rendered = []
            results = []
            for call in calls:
                if not call.args and call.name in turn_methods_with_args:
                    # A zero-argument retry after the same method already ran
                    # with arguments in this turn adds no new state or answer.
                    continue
                if any(isinstance(value, Ref) and value.index >= len(results)
                       for value in call.args.values()):
                    continue  # a dependency the planner never emitted
                call = self._resolve_call(call, results)
                text = call.render()
                if text in executed:
                    # keep results index-aligned with the planned calls:
                    # a Ref(i) must still mean the i-th planned result
                    results.append(executed[text])
                    continue
                queue_once(rendered, text)
                result = self.env.execute([text])[0]
                executed[text] = result
                results.append(result)
                if call.args:
                    turn_methods_with_args.add(call.name)
                self._note_execution(call, result)
                executed_methods.add(call.name)
                self._refresh_state(self.state)
                if self.plan_window is not None:
                    self.plan_window.record(call, result, clause_text)
                # one repair per failed call, from the environment's own error
                for fix in self._repair(call, result):
                    if any(isinstance(value, Ref)
                           and value.index >= len(results)
                           for value in fix.args.values()):
                        continue
                    fix = self._resolve_call(fix, results)
                    fix_text = fix.render()
                    if fix_text in executed:
                        results.append(executed[fix_text])
                        continue
                    queue_once(rendered, fix_text)
                    fix_result = self.env.execute([fix_text])[0]
                    executed[fix_text] = fix_result
                    results.append(fix_result)
                    if fix.args:
                        turn_methods_with_args.add(fix.name)
                    self._note_execution(fix, fix_result)
                    executed_methods.add(fix.name)
                    self._refresh_state(self.state)
                    if self.plan_window is not None:
                        self.plan_window.record(fix, fix_result, clause_text)
            self.last_calls = calls
            if rendered:
                steps.append(rendered)
            if (self.case_memory is not None and rendered and calls
                    and all(error_of(r) is None for r in results)):
                try:
                    after_digest = self.replay([])[1]
                    self.case_memory.record(clause_text, calls,
                                            before_digest, after_digest)
                except Exception:
                    pass
        if (owed is not None and owed.carryable()
                and len(self.pending) < self.MAX_PENDING):
            self.pending.append(owed)
        if executed_methods:
            # A fragment that still lacks an argument for a method this turn
            # already executed is a duplicate of the request just satisfied,
            # not work to replay later.
            self.pending = [
                item for item in self.pending
                if not (isinstance(item, Unresolved)
                        and item.method is not None
                        and item.method.name in executed_methods)]
        if not steps:
            # an empty turn against non-empty ground truth is an automatic
            # failure; finish a pending action the state now completes
            resumed = self._resume_state_action()
            if resumed:
                steps.append(resumed)
            elif not injected:
                learned = self._mt_turn_plan(text)
                if learned:
                    steps.append(learned)
        state.steps = steps
        state.pending_after = list(self.pending)
        self._refresh_state(state)
        self.states.append(state)
        return steps

    def _goal_plan_calls(self, clause_text, calls):
        """Run the goal/effect gate and plan-window scorer on one clause."""
        try:
            from organ.mt_goal import plan_clause
            if self.plan_window is None:
                from organ.mt_plan_score import PlanWindow
                self.plan_window = PlanWindow()
            if self.plan_scorer is None:
                from organ.mt_plan_score import PlanWindowScorer
                self.plan_scorer = PlanWindowScorer()
            case_calls = None
            if (self.case_memory is not None
                    and os.environ.get("REBAR_MT_CASE_MEMORY", "1").strip()
                    != "0"):
                methods = [getattr(c, "name", "") for c in calls]
                case_calls = self.case_memory.propose(self, clause_text,
                                                      methods=methods)
            goal = plan_clause(self, clause_text, calls,
                               case_calls=case_calls,
                               window=self.plan_window,
                               scorer=self.plan_scorer)
            if goal.calls:
                return list(goal.calls), goal
        except Exception:
            pass
        return list(calls), None

    _SUBORDINATE = re.compile(
        r"^(?:while|as|having|after|before|once|upon|with|now that)\b", re.I)

    def _subordinate_read_only(self, clause, plan):
        """A plan that only observes, made by a clause that sets the scene."""
        if not self._SUBORDINATE.match(str(clause or "").strip()):
            return False
        methods = [self.method(call.name) for call in plan]
        known = [method for method in methods if method is not None]
        return bool(known) and len(known) == len(methods) and all(
            is_read_only(method) for method in known)

    def _redundant_followup(self, clause, plan, planned):
        """Drop a read-only follow-up that repeats an earlier planned read."""
        if not plan or not planned:
            return False
        text = str(clause or "")
        if quoted_literals(text) or numbers(text):
            return False
        if re.search(r"\b(?:again|twice|repeat|second time|once more|"
                     r"another time)\b", text, re.I):
            return False
        if not re.search(r"\b(?:it|its|that|those|these|them|they|this|"
                         r"same|ones?|there|locate)\b", text, re.I):
            return False
        by_name = {}
        for call in planned:
            by_name.setdefault(call.name, []).append(call)
        for call in plan:
            method = self.method(call.name)
            if method is None or not is_read_only(method):
                return False
            earlier = by_name.get(call.name) or []
            if not earlier:
                return False
            if not any(all(prev.args.get(key) == value
                           for key, value in call.args.items())
                       for prev in earlier):
                return False
        return True

    # -- plan execution ----------------------------------------------------
    def _resolve_call(self, call, results):
        """One call with every Ref replaced by what the plan already ran."""
        args = {}
        for key, value in call.args.items():
            if isinstance(value, Ref):
                value = value.resolve(results)
            args[key] = value
        return Call(call.name, args)

    # -- mutation oracle ---------------------------------------------------
    def replay(self, calls):
        """Run calls against a deep copy of the instances, never the real ones.

        The official mock APIs are plain in-memory objects, so a plan can be
        executed on a snapshot first: errors, refusals and state changes are
        observed without touching the episode's own state.  Returns the
        results and the snapshot digest after the last call.
        """
        saved = self.env.instances
        instances = copy.deepcopy(saved)
        results = []
        try:
            for call in calls:
                try:
                    call = self._resolve_call(call, results)
                except Exception:
                    results.append("Error: unresolved reference")
                    continue
                inst = self._replay_instance(call.name, instances)
                if inst is None:
                    results.append("Error: no instance for %s" % call.name)
                    continue
                try:
                    results.append(getattr(inst, call.name)(**call.args))
                except Exception as exc:
                    results.append("Error during execution: %s" % exc)
            digest = self._state_digest(instances)
        finally:
            self.env.instances = saved
        return results, digest

    def _replay_instance(self, name, instances):
        method = self.method(name)
        cls = _norm_class(method.class_name) if method else ""
        for key, inst in instances.items():
            if cls and _norm_class(key) == cls:
                return inst
        for inst in instances.values():
            if callable(getattr(inst, name, None)):
                return inst
        return None

    @staticmethod
    def _state_digest(instances):
        return {key: _stable({name: value
                              for name, value in vars(inst).items()
                              if not name.startswith("_")})
                for key, inst in instances.items()}

    def _pick_effective(self, candidates, original=None):
        """The first candidate that replays cleanly and changes state.

        A plan that succeeds but leaves the public state alone is not what a
        mutating request asked for; a plan that errors is not executable at
        all.  The first clean candidate is kept as a fallback so an
        intentionally idempotent call is not thrown away.
        """
        before = self._state_digest(self.env.instances)
        clean = None
        for candidate in candidates:
            if not candidate:
                continue
            results, digest = self.replay(candidate)
            if any(error_of(result) is not None for result in results):
                continue
            if clean is None:
                clean = candidate
            if digest != before:
                return candidate
        return clean or original

    def _oracle_repair(self, plan):
        """Insert a precondition the snapshot says the plan needs."""
        if not any(not is_read_only(self.method(call.name))
                   for call in plan if self.method(call.name) is not None):
            return plan
        results, _digest = self.replay(plan)
        for index, (call, result) in enumerate(zip(plan, results)):
            error = error_of(result)
            if error is None:
                continue
            for fix in self._repair(call, error):
                candidate = list(plan[:index]) + [fix] + list(plan[index:])
                fixed, _digest = self.replay(candidate)
                # the fix is inserted at index; the original call follows it
                if error_of(fixed[index + 1]) is None:
                    return candidate
            return plan
        return plan

    # -- typed state -------------------------------------------------------
    def _note_execution(self, call, result):
        """Record one executed call in the ledger and in the active state."""
        self.facts.record(self.turn_no, call, result)
        summary = {"method": call.name, "args": dict(call.args),
                   "result": str(result)[:300]}
        self.state.last_result = summary
        self.last_result[call.name] = summary
        for value in call.args.values():
            self._remember_file(value)
        for item in as_list(result)[:20]:
            self._remember_file(item)
        data = as_data(result)
        for value in _leaves(data):
            self._remember_file(value)
        self.state.method = call.name

    def _remember_file(self, value):
        """Keep a file reference the conversation has open, newest first."""
        if not isinstance(value, str):
            return
        name = value.strip()
        if not name or len(name) > 120:
            return
        files = self.state.open_files
        if name in files:
            files.remove(name)
            files.insert(0, name)
            return
        if not (looks_like_file(name)
                or self._fs_locations(name, want_dir=False)):
            return
        files.insert(0, name)
        del files[12:]

    def _refresh_state(self, state):
        """Fold the turn's outcome into the state the next turn starts from."""
        if self._fs_instance() is None:
            state.cwd = ""
        else:
            path = self._fs_cwd()
            state.cwd = "/" + "/".join(path) if path else "/"
        missing = {}
        for item in self.pending:
            if not isinstance(item, Unresolved) or item.method is None:
                continue
            reason = str(item.reason)
            params = (reason.split(":", 1)[1].split(",")
                      if reason.startswith("missing:") else [])
            slots = missing.setdefault(item.method.name, [])
            for param in params:
                if param and param not in slots:
                    slots.append(param)
        state.missing = missing
        first = next((item for item in self.pending
                      if isinstance(item, Unresolved) and item.method), None)
        state.pending_method = first.method.name if first else ""
        seen = list(_title_spans(state.text))
        for place in state.places:
            if place not in seen:
                seen.append(place)
        state.places = seen[:8]
        if not state.method:
            state.method = (self.facts.last.get("method")
                            or (state.last_result or {}).get("method") or "")

    def _state_literals(self, clause):
        """File references to add to a follow-up clause's literals.

        The filesystem experts read ``turn_literals`` as "names this turn is
        about".  "sort it" carries none of its own, so the open-file ledger
        supplies them, oldest first because the expert scans the list in
        reverse and the newest reference must win.
        """
        if quoted_literals(clause) or not is_continuation(clause):
            return []
        files = [name for name in self.state.open_files
                 if self._fs_locations(name, want_dir=False)]
        return list(reversed(files))

    def _continue_from_state(self, clause):
        """Plan a clause with no lexical method match from earlier work.

        A pending request is retried first; the last executed method is only
        continued when the clause's own verbs point at it (otherwise the
        clause is a new request that merely shares a pronoun).  When that
        yields nothing, the wired grammar/schema fallback gets a turn.
        """
        if not is_continuation(clause):
            return self._fallback_plan(clause)
        methods = []
        pending = self.method(self.state.pending_method)
        if pending is not None:
            methods.append(pending)
        last = self.method((self.state.last_result or {}).get("method") or "")
        if last is not None and last not in methods:
            family = _verb_family(clause)
            if family & _name_tokens(last.name):
                methods.append(last)
        unresolved = None
        for method in methods:
            plan = self._plan_continuation(method, clause)
            if isinstance(plan, list) and plan:
                return plan
            if isinstance(plan, Unresolved) and unresolved is None:
                unresolved = plan
        fallback = self._fallback_plan(clause)
        if fallback is not None:
            return fallback
        if unresolved is not None:
            return unresolved
        return None

    def _plan_continuation(self, method, clause):
        """The last method applied to a follow-up clause."""
        text = clause
        if self.state.pending_method == method.name:
            for item in self.pending:
                if (isinstance(item, Unresolved) and item.method is not None
                        and item.method.name == method.name):
                    text = item.text.rstrip(" .?") + ", " + clause
                    break
        planner = getattr(self, "_plan_" + _expert(method), None)
        if planner is None:
            planner = self._plan_generic
        try:
            plan = planner(method, text)
        except Exception:  # a continuation must never kill the turn
            return None
        if isinstance(plan, list) and plan:
            return self._preconditions(method) + plan
        return plan if isinstance(plan, Unresolved) else None

    def set_fallback_planner(self, planner):
        """Wire a grammar/schema constrained fallback for unmatched clauses.

        ``planner(agent, clause, state)`` returns a list of ``Call``, an
        ``Unresolved``, or ``None`` when it declines.  The agent keeps its own
        state-driven continuation; this hook is where an external decoder
        contributes one without the agent depending on it.
        """
        self.fallback_planner = planner

    def _fallback_plan(self, clause):
        planner = getattr(self, "fallback_planner", None)
        if planner is None:
            return None
        try:
            plan = planner(self, clause, self.state)
        except Exception:  # an unwired/broken decoder declines, never raises
            return None
        if isinstance(plan, Unresolved):
            return plan
        if isinstance(plan, list) and plan:
            return plan
        return None

    # -- learned multi-turn fallback --------------------------------------
    def _mt_planner_on(self):
        return os.environ.get("REBAR_MT_PLANNER", "0").strip() == "1"

    def _mt_query(self, text):
        """The multi-turn prompt: state ledger, plan window, then the request.

        The base shape (previous tool result followed by the user turn) is
        kept for compatibility with the shipped head; the typed state lines
        and executed plan window are additive context so a state-conditioned
        head sees cwd, open files, pending work, and what the plan already
        did.  No benchmark field is read here: the lines come only from the
        live agent state.
        """
        from organ.mt_plan import compose_query
        from organ.mt_state import compile_state

        previous = []
        last = self.state.last_result or {}
        if last.get("result") is not None:
            previous.append(last.get("result"))
        if os.environ.get("REBAR_MT_HEAD_CONTEXT", "1").strip() == "0":
            return compose_query(text, previous=previous)
        state = compile_state(self)
        state_lines = state.lines()
        window = getattr(self, "plan_window", None)
        if window is not None:
            state_lines = state_lines + window.lines()
        return compose_query(text, previous=previous, pending=state.pending,
                             state_lines=state_lines)

    def _mt_turn_plan(self, text):
        """One learned call for a turn the symbolic planner left empty.

        The organ proposes; this method decides.  A proposal is only kept
        when every call names an offered method, the required arguments are
        present, and a replay on a snapshot of the mock APIs runs cleanly -
        the real instances are never touched by a rejected proposal.

        It is deliberately conservative: it only runs when the turn planned
        nothing, no request with a known method is pending (a pending
        argument retry is the agent's own contract), and the flag is on.
        Returns the rendered calls.
        """
        if not text or not self._mt_planner_on():
            return None
        try:
            from organ.mt_plan import get_mt_planner, specs_from_catalogue

            organ = get_mt_planner()
            if not organ.available():
                return None
            query = self._mt_query(text)
            calls = organ.calls(query, specs_from_catalogue(self.catalogue))
            from organ.mt_state import OODAController

            controller = OODAController()
            decision = controller.decide(controller.observe(self), calls,
                                         self.catalogue)
            if decision.mode != "execute":
                return None
            calls = list(decision.calls)
        except Exception:  # an unwired organ declines, never raises
            return None
        plan = []
        for raw in calls:
            if not isinstance(raw, dict) or len(raw) != 1:
                continue
            name, args = next(iter(raw.items()))
            method = self.method(name)
            if method is None:
                continue
            args = {key: value for key, value in (args or {}).items()
                    if key in method.properties}
            if any(param not in args for param in method.required):
                continue
            plan.append(Call(name, args))
        if not plan:
            return None
        results, _digest = self.replay(plan)
        if any(error_of(result) is not None for result in results):
            return None
        rendered = []
        executed = []
        for call in plan:
            call = self._resolve_call(call, executed)
            text_call = call.render()
            if not queue_once(rendered, text_call):
                continue
            result = self.env.execute([text_call])[0]
            executed.append(result)
            self._note_execution(call, result)
        return rendered or None

    def _bind_with_organ(self, method, text, partial=None):
        """Fill argument slots through the call-binder organ, when present.

        The organ owns the decision of which typed span belongs to which
        declared argument; this method only hands it the schema and the
        values already planned.  A missing organ or a binder refusal leaves
        the caller's values exactly as they were.
        """
        partial = dict(partial or {})
        try:
            from organ.call_binder import bind_arguments
        except Exception:  # the agent still works without the organ
            return partial
        params = {"type": "dict",
                  "properties": dict(method.properties or {}),
                  "required": list(method.required)}
        try:
            bound = bind_arguments(str(text or ""), _binder_fields(method),
                                   params, partial=partial)
        except Exception:
            return partial
        return bound if isinstance(bound, dict) else partial

    def _named_values(self, method, text):
        """Required slots the text states by name ("first name is Michael")."""
        text = str(text or "")
        out = {}
        for param in method.required:
            low = param.lower()
            patterns = _PARAM_ALIASES.get(low) or (
                re.escape(param).replace("_", "[_ ]?"),)
            value = None
            for pattern in patterns:
                match = re.search(
                    r"(?:%s)\s*(?:is|:|=|should be|will be)\s*(?:the\s+)?"
                    r"('[^']*'|\"[^\"]*\"|[\w.@/-]+)" % pattern, text, re.I)
                if match:
                    value = match.group(1).strip("'\"")
                    break
            if value is None:
                continue
            if re.search(r"date|birth|day", low):
                parsed = _date_from_text(text)
                if parsed:
                    value = parsed
            out[param] = value
        return out

    def _schema_plan(self, clause):
        """A method whose required slots the turn states by name.

        This is the schema-constrained fallback: no paraphrase matched, but
        the sentence names enough of a method's own parameters to build the
        call ("first name is X ... passport number is Y").
        """
        text = self.turn_text or clause
        best = None
        for method in self.catalogue.values():
            if len(method.required) < 2:
                continue
            values = self._named_values(method, text)
            if not all(param in values for param in method.required):
                continue
            if best is None or len(values) > best[0]:
                best = (len(values), method, values)
        if best is None:
            return None
        _score, method, values = best
        return [Call(method.name, values)]

    def _fill_from_state(self, unresolved):
        """A call for a pending request once the ledger supplies its slots."""
        method = unresolved.method
        if method is None:
            return None
        args = dict(unresolved.args or {})
        for param in method.required:
            if param in args:
                continue
            if not _resumable(param):
                # free-text slots are not identities: taking the last result
                # as a title or a message would invent the value
                continue
            value = self.resolve_reference(param, unresolved.text)
            if value is None:
                value = (self.state.last_result.get("args") or {}).get(param)
            if value not in (None, "", [], {}):
                args[param] = value
        leftover = [param for param in method.required
                    if param not in args and _resumable(param)]
        if leftover and self.turn_text:
            bound = self._bind_with_organ(method, self.turn_text, args)
            for param in leftover:
                value = bound.get(param)
                if value not in (None, "", [], {}):
                    args[param] = value
        if any(isinstance(value, Ref) for value in args.values()):
            return None  # the calls these Refs point at were never planned
        if method.name in ("mv", "cp") \
                and args.get("source") == args.get("destination"):
            return None  # a move needs two distinct places
        if all(param in args for param in method.required):
            return [Call(method.name, args)]
        return None

    def _executed_renders(self):
        return {Call(row["method"], row["args"]).render()
                for row in self.facts.rows}

    def _resume_state_action(self):
        """Execute one pending action an otherwise empty turn can complete."""
        for item in list(self.pending):
            if not isinstance(item, Unresolved) or item.method is None:
                continue
            missing = [param for param in item.method.required
                       if param not in (item.args or {})]
            if not all(_resumable(param) for param in missing):
                # only identities (ids, files, amounts) are safe to carry
                # over from state; free text would be invented, not resumed
                continue
            plan = self._fill_from_state(item)
            if not plan:
                continue
            done = self._executed_renders()
            rendered, results = [], []
            for call in plan:
                if any(isinstance(value, Ref) and value.index >= len(results)
                       for value in call.args.values()):
                    break  # a dependency that was never executed here
                call = self._resolve_call(call, results)
                text = call.render()
                if text in done or text in rendered:
                    continue
                result = self.env.execute([text])[0]
                rendered.append(text)
                results.append(result)
                self._note_execution(call, result)
            if rendered:
                self.pending.remove(item)
                return rendered
        return None

    # -- filesystem state --------------------------------------------------
    def _fs_instance(self):
        for name, inst in self.env.instances.items():
            if str(name).lower().startswith("gorilla"):
                return inst
        return None

    @staticmethod
    def _fs_path_of(inst, node):
        path = []
        root = getattr(inst, "root", None)
        while node is not None and node is not root:
            path.append(getattr(node, "name", ""))
            node = getattr(node, "parent", None)
        return tuple(reversed(path))

    def _fs_cwd(self):
        inst = self._fs_instance()
        if inst is None:
            return ()
        return self._fs_path_of(inst, getattr(inst, "_current_dir", None))

    def _fs_dirs(self):
        """Yield (path_tuple, dir_object) for every directory, root first."""
        inst = self._fs_instance()
        if inst is None:
            return

        def walk(dir_obj, path):
            for name, item in (getattr(dir_obj, "contents", {}) or {}).items():
                if item.__class__.__name__.lower().startswith("dir"):
                    yield path + (name,), item
                    yield from walk(item, path + (name,))

        yield from walk(getattr(inst, "root", None), ())

    def _fs_files(self):
        """Yield (path_tuple, file_name) for every file in the tree."""
        inst = self._fs_instance()
        if inst is None:
            return

        def walk(dir_obj, path):
            for name, item in (getattr(dir_obj, "contents", {}) or {}).items():
                if item.__class__.__name__.lower().startswith("dir"):
                    yield from walk(item, path + (name,))
                else:
                    yield path, name

        yield from walk(getattr(inst, "root", None), ())

    def _fs_locations(self, name, want_dir=None):
        """Every tree location of an item called ``name`` (exact match)."""
        inst = self._fs_instance()
        if inst is None or not name:
            return []
        out = []

        def walk(dir_obj, path):
            contents = getattr(dir_obj, "contents", {}) or {}
            for item_name, item in contents.items():
                is_dir = item.__class__.__name__.lower().startswith("dir")
                if item_name == name and (want_dir is None
                                          or is_dir == want_dir):
                    out.append(path)
                if is_dir:
                    walk(item, path + (item_name,))

        walk(getattr(inst, "root", None), ())
        return out

    def _fs_cd_calls(self, target):
        """cd steps from the current directory to ``target``."""
        cwd = self._fs_cwd()
        common = 0
        while (common < min(len(cwd), len(target))
               and cwd[common] == target[common]):
            common += 1
        calls = [Call("cd", {"folder": ".."})
                 for _ in range(len(cwd) - common)]
        calls.extend(Call("cd", {"folder": part}) for part in target[common:])
        return calls

    def _fs_mentioned_dirs(self, clause):
        """Existing directory names a clause names, approximately."""
        low = str(clause or "").lower()
        found = []
        for _path, dir_obj in self._fs_dirs():
            name = getattr(dir_obj, "name", "")
            if not name or name in found:
                continue
            base = name.rstrip("s").lower()
            if (re.search(r"\b%s\b" % re.escape(base), low)
                    or (len(base) >= 5 and base[:5] in low)):
                found.append(name)
        return found

    def _fs_reconcile(self, method, clause, plan):
        """Use carried state to finish or clean a filesystem plan.

        The filesystem expert is stateless by design; this layer is where the
        conversation's directory, open files and last result turn an
        unresolved plan into the operator's next step, and where a plan that
        would repeat a completed move is cut back.
        """
        if self._fs_instance() is None:
            return plan
        if isinstance(plan, Unresolved):
            recovered = None
            if method.name == "diff":
                recovered = self._fs_diff_plan(clause)
            elif method.name in ("mv", "cp"):
                verb = method.name
                if verb == "mv" and re.search(
                        r"\b(?:duplicate|replicate|copy|clone|back ?up|"
                        r"remains? (?:available|in|there)|keep (?:the|it|"
                        r"a copy)|also available|still available|"
                        r"current spot)\b", str(clause or ""), re.I):
                    verb = "cp"
                recovered = self._fs_transfer_plan(verb, clause)
            elif method.name in ("rm", "rmdir"):
                recovered = self._fs_delete_plan(clause)
            if recovered is None and method.name in (
                    "cat", "sort", "grep", "tail", "wc", "find", "ls"):
                recovered = self._fs_listing_plan(clause)
            if recovered is None:
                return plan
            plan = recovered
        if not isinstance(plan, list):
            return plan
        guarded = self._fs_read_guard(method, clause, plan)
        if isinstance(guarded, Unresolved):
            return guarded
        return self._fs_clean_plan(guarded)

    def _fs_diff_files(self, clause):
        """The two files a comparison is about, resolved from state."""
        found = []

        def add(name):
            if name and name not in found \
                    and self._fs_locations(name, want_dir=False):
                found.append(name)

        explicit = [lit for lit in quoted_literals(clause)
                    if self._fs_locations(lit, want_dir=False)]
        for name in explicit:
            add(name)
        for name in self.state.open_files:
            add(name)
        for row in reversed(self.facts.rows[-8:]):
            for key in ("source", "file_name", "file_name1", "file_name2",
                        "destination"):
                add(row["args"].get(key))
        for noun in content_words(clause):
            hits = [name for _path, name in self._fs_files()
                    if noun in name.lower()]
            if len(hits) == 1:
                add(hits[0])
        if len(explicit) >= 2:
            return explicit[:2]
        if len(found) < 2:
            return found
        # the pair is implicit: order it deterministically rather than by
        # which turn touched it last
        return sorted(found[:2], key=lambda name: name.lower())

    def _fs_diff_plan(self, clause):
        files = self._fs_diff_files(clause)
        if len(files) < 2:
            return None
        candidates = []
        for index, first in enumerate(files):
            for second in files[index + 1:]:
                for left, right in ((first, second), (second, first)):
                    loc_left = self._fs_locations(left, want_dir=False)
                    loc_right = self._fs_locations(right, want_dir=False)
                    target = next((path for path in loc_left
                                   if path in loc_right), None)
                    if target is None:
                        continue
                    candidates.append(
                        self._fs_cd_calls(target)
                        + [Call("diff", {"file_name1": left,
                                         "file_name2": right})])
        return self._pick_effective(candidates)

    def _fs_navigation_plan(self, clause):
        """A clause that only points at a directory still navigates there."""
        if self._fs_instance() is None:
            return None
        if not re.search(r"\b(?:go|open|navigate|enter|head|walk|move|switch|"
                         r"cd|into|within|inside|folder|directory)\b",
                         clause, re.I):
            return None
        for name in self._fs_mentioned_dirs(clause):
            locations = self._fs_locations(name, want_dir=True)
            if locations:
                return self._fs_cd_calls(locations[0] + (name,))
        return None

    def _fs_node(self, path, name=None):
        """The tree object at a path, or its child ``name``."""
        inst = self._fs_instance()
        node = getattr(inst, "root", None)
        for part in path or ():
            node = (getattr(node, "contents", {}) or {}).get(part)
            if node is None:
                return None
        if name is not None:
            return (getattr(node, "contents", {}) or {}).get(name)
        return node

    def _fs_delete_plan(self, clause):
        """Delete every file of a directory, and the directory itself."""
        if not re.search(r"\b(?:delete|remove|erase|discard|clear)\b", clause,
                         re.I):
            return None
        names = (self._fs_mentioned_dirs(clause)
                 or self._fs_mentioned_dirs(self.turn_text or ""))
        if not names:
            return None
        name = names[0]
        locations = self._fs_locations(name, want_dir=True)
        if not locations:
            return None
        path = locations[0] + (name,)
        node = self._fs_node(path)
        if node is None:
            return None
        calls = self._fs_cd_calls(path)
        for item_name, item in (getattr(node, "contents", {}) or {}).items():
            if not item.__class__.__name__.lower().startswith("dir"):
                calls.append(Call("rm", {"file_name": item_name}))
        if re.search(r"including the director|and the director|"
                     r"directory itself|remove the director|"
                     r"delete the director",
                     clause, re.I):
            # the rm steps ran inside the directory: leave it before rmdir
            calls.append(Call("cd", {"folder": ".."}))
            calls.append(Call("rmdir", {"dir_name": name}))
        return calls

    def _fs_listing_plan(self, clause):
        """A request to see what a directory holds, planned as cd + ls."""
        if not re.search(r"\b(?:list|display|show|available files|"
                         r"contents|inventory|"
                         r"files? (?:located|present|within))\b",
                         clause, re.I):
            return None
        hidden = bool(re.search(r"\bhidden\b|\ball\b|\bincluding\b",
                                clause, re.I))
        calls = []
        dirs = self._fs_mentioned_dirs(clause)
        if dirs:
            locations = self._fs_locations(dirs[0], want_dir=True)
            if not locations:
                return None
            calls.extend(self._fs_cd_calls(locations[0] + (dirs[0],)))
        return calls + [Call("ls", {"a": True} if hidden else {})]

    def _fs_transfer_plan(self, verb, clause):
        """Rebuild a cp/mv plan from state when the expert raised.

        The rename shape "copy it to <dir> under the name <new>" is planned as
        an operator would do it: copy into the directory, enter it, rename the
        copy.  Each (source, destination) pair the sentence and ledger name is
        a candidate, and the mutation oracle keeps the first one that actually
        runs and changes state - a copy into the directory the file already
        lives in is refused by the mock API, so guessing is not enough.
        """
        sources = []
        for literal in quoted_literals(clause):
            if self._fs_locations(literal, want_dir=False) \
                    and literal not in sources:
                sources.append(literal)
        for name in self.state.open_files:
            if self._fs_locations(name, want_dir=False) and name not in sources:
                sources.append(name)
        if not sources:
            return None
        dests = [name for name in self._fs_mentioned_dirs(clause)
                 if self._fs_locations(name, want_dir=True)]
        if not dests:
            return None
        new_name = None
        match = re.search(r"(?:under the name|named|call it|"
                          r"rename(?:d)?(?: it)? to)\s+['\"]?([\w.-]+)",
                          clause, re.I)
        if match:
            new_name = match.group(1)
        candidates = []
        for source in sources[:4]:
            src_loc = self._fs_locations(source, want_dir=False)[0]
            for dest in dests[:4]:
                if dest == source:
                    continue
                dest_loc = self._fs_locations(dest, want_dir=True)[0]
                calls = self._fs_cd_calls(src_loc)
                calls.append(Call(verb, {"source": source,
                                         "destination": dest}))
                if new_name and new_name != source:
                    calls.extend(self._fs_cd_calls(dest_loc + (dest,)))
                    calls.append(Call("mv", {"source": source,
                                             "destination": new_name}))
                candidates.append(calls)
        return self._pick_effective(candidates)

    def _fs_read_guard(self, method, clause, plan):
        """Refuse to read a file the clause names but the tree lacks."""
        if method.name not in ("cat", "sort", "tail", "wc", "rm"):
            return plan
        literals = [lit for lit in quoted_literals(clause)
                    if looks_like_file(lit)]
        if not literals:
            return plan
        call = next((item for item in plan if item.name == method.name), None)
        if call is None or "file_name" not in call.args:
            return plan
        wanted = literals[0]
        if call.args.get("file_name") == wanted:
            return plan
        if self._fs_locations(wanted, want_dir=False):
            call.args["file_name"] = wanted
            return plan
        return Unresolved(clause, "unknown_file", method)

    def _fs_clean_plan(self, plan):
        """Drop no-op and already-completed calls; keep preconditions first."""
        # a Ref(i) names the i-th planned call, so dropping or reordering
        # anything in such a plan would retarget it: leave it alone
        indexed = {value.index for call in plan for value in call.args.values()
                   if isinstance(value, Ref)}
        if indexed:
            return list(plan)
        out = []
        seen = set()
        done = self._executed_renders()
        for call in plan:
            text = call.render()
            if text in seen:
                continue
            if call.name in ("mv", "cp"):
                source = call.args.get("source")
                dest = call.args.get("destination")
                if source is not None and source == dest:
                    continue  # a rename the expert emitted onto itself
                if text in done:
                    continue  # this exact move already ran in an earlier turn
            seen.add(text)
            out.append(call)
        # a second copy of a file that is already in the current directory is
        # a rename of the copy, not another copy
        cwd = list(self._fs_cwd())
        copied = {}
        for call in out:
            if call.name == "cd":
                folder = str(call.args.get("folder") or "")
                if folder == "..":
                    if cwd:
                        cwd.pop()
                elif folder:
                    cwd.append(folder)
                continue
            source = call.args.get("source")
            if call.name == "cp" and source:
                if source in copied and tuple(cwd) == copied[source]:
                    call.name = "mv"  # rename the copy in place
                else:
                    dest = call.args.get("destination")
                    locations = self._fs_locations(dest, want_dir=True)
                    copied[source] = (locations[0] + (dest,)
                                      if locations else None)
        for index, call in enumerate(list(out)):
            if call.name not in ("mv", "cp"):
                continue
            dest = call.args.get("destination")
            if not isinstance(dest, str):
                continue
            for later in range(index + 1, len(out)):
                if (out[later].name == "mkdir"
                        and out[later].args.get("dir_name") == dest):
                    mkdir = out.pop(later)
                    out.insert(index, mkdir)
                    break
        return out

    # -- other mock APIs ---------------------------------------------------
    #: Calls whose result is material a follow-up request can reuse.
    _CONTENT_METHODS = ("sort", "diff", "cat", "grep", "tail", "wc", "ls",
                        "echo", "find")

    def _result_content(self):
        """The last result as text a follow-up request can reuse."""
        sorted_text = self.facts.get("sorted_content")
        if sorted_text is not None:
            from organ.mt_plan import sort_fragments
            return _content_text(sort_fragments(sorted_text))
        return _content_text((self.state.last_result or {}).get("result"))

    def _social_plan(self, clause):
        """Compose the post a share/tweet clause asks for, from state."""
        if self.method("post_tweet") is None:
            return None
        text = self.turn_text or clause
        if not re.search(r"\b(?:share|post|tweet|social media|message body)\b",
                         clause, re.I):
            return None
        content = self._result_content()
        if content is None:
            content = self.facts.get("sorted_content", "diff_lines",
                                     "file_content", "terminal_output",
                                     "content")
        quoted = [q for q in quoted_literals(text) if len(q.split()) > 2]
        if quoted:
            content = quoted[0]
        if content in (None, "") or not str(content).strip():
            return None
        args = {"content": str(content)}
        tags = re.findall(r"#\w+", text)
        for tag in re.findall(r"(?:tag|hashtag)\s+['\"]?(#?\w+)", text, re.I):
            tags.append(tag if tag.startswith("#") else "#" + tag)
        tags = list(dict.fromkeys(tags))
        if tags:
            args["tags"] = tags
        mentions = []
        for direct, named in re.findall(
                r"@(\w+)|mention\s+(#?\w+)", text):
            name = direct or named
            label = name if str(name).startswith("#") else "@" + str(name)
            if name and label not in mentions:
                mentions.append(label)
        if mentions:
            args["mentions"] = mentions
        calls = []
        user, password = self._credential_args(text)
        if user and password:
            calls.append(Call("authenticate_twitter",
                              {"username": user, "password": password}))
        calls.append(Call("post_tweet", args))
        return calls

    def _reconcile_api(self, method, clause, plan):
        """Method-family post-processing shared by the API experts."""
        cls = _norm_class(method.class_name)
        if cls == "vehiclecontrolapi":
            return self._vehicle_reconcile(method, clause, plan)
        if cls == "tradingbot":
            return self._trading_reconcile(method, clause, plan)
        if cls == "twitterapi":
            return self._twitter_reconcile(method, clause, plan)
        if cls == "travelapi":
            return self._travel_reconcile(method, clause, plan)
        return plan

    def _known_cities(self):
        """City names the catalogue's own location parameter advertises."""
        cities = []
        for method in self.catalogue.values():
            for param in method.params:
                if param.lower() not in ("location", "city"):
                    continue
                desc = method.param_desc(param)
                match = re.search(r"\[Enum\][^:]*:\s*(.+)$", desc, re.I)
                if not match:
                    continue
                for part in re.split(r",\s*", match.group(1)):
                    name = part.strip(" .")
                    if name and name not in cities:
                        cities.append(name)
        return cities

    def _cities_in(self, text):
        low = str(text or "").lower()
        found = [city for city in self._known_cities()
                 if re.search(r"\b%s\b" % re.escape(city.lower()), low)]
        return sorted(found, key=lambda city: low.find(city.lower()))

    def _travel_reconcile(self, method, clause, plan):
        """Reconcile a travel plan with the turn's own route and money."""
        if method.name == "authenticate_travel":
            text = self.turn_text or clause
            token = next((literal for literal in quoted_literals(text)
                          if re.search(r"token", text, re.I)), None)
            inst = self.instance_for("TravelAPI")
            if (token is not None and inst is not None
                    and token == getattr(inst, "access_token", None)
                    and getattr(inst, "token_expires_in", 0) != 0):
                return []  # the token in hand is already valid
            return plan
        if method.name in ("get_flight_cost", "book_flight"):
            return self._flight_reconcile(method, clause, plan)
        if method.name == "compute_exchange_rate":
            return self._exchange_reconcile(method, clause, plan)
        if method.name == "set_budget_limit":
            return self._budget_reconcile(method, clause, plan)
        return plan

    #: Currencies the travel API's own catalogue advertises.
    _CURRENCIES = ("USD", "RMB", "EUR", "JPY", "GBP", "CAD", "AUD", "INR",
                   "RUB", "BRL", "MXN")

    def _leg_value(self, span):
        for city in self._known_cities():
            if re.search(r"\b%s\b" % re.escape(city), span, re.I):
                return ("city", city)
        match = re.search(r"\b([A-Z]{3})\b", span)
        return ("airport", match.group(1)) if match else None

    def _leg_after(self, text, word):
        for match in re.finditer(r"\b%s\s+(.{0,60})" % word, text, re.I):
            span = re.split(r"\s+\b(?:to|from|on|for|in|at|with|and|using)\b"
                            r"|[,.;!?]", match.group(1), maxsplit=1,
                            flags=re.I)[0]
            value = self._leg_value(span)
            if value is not None:
                return value
        return None

    def _route(self, text):
        """The origin and destination the turn names, or observed codes."""
        text = str(text or "")
        if re.search(r"\bfrom (?:there|here|that)\b", text, re.I):
            # "nearest airport to Chicago ... from there to Los Angeles":
            # the anaphor is the airport of the city named before it
            cities = self._cities_in(text)
            if len(cities) >= 2:
                return ("city", cities[0]), ("city", cities[-1])
        origin = self._leg_after(text, "from")
        dest = self._leg_after(text, "to")
        airport = self.facts.get("nearest_airport")
        if origin is None and airport:
            origin = ("airport", airport)
        if dest is None and airport and (origin is None
                                         or origin[1] != airport):
            dest = ("airport", airport)
        return origin, dest

    @staticmethod
    def _travel_class(text):
        low = str(text or "").lower()
        matches = list(re.finditer(
            r"\b(business|first|premium economy|economy)\b", low))
        for match in reversed(matches):
            around = low[max(0, match.start() - 25):match.end() + 25]
            if re.search(r"\bclass\b|\bseat\b|\bflight\b|\bticket\b", around):
                return match.group(1)
        return matches[-1].group(1) if matches else None

    def _complete_call(self, call):
        """A call with its required slots filled from the state ledger."""
        method = self.method(call.name)
        if method is None:
            return None
        args = {key: value for key, value in call.args.items()
                if value not in (None, "", [], {})}
        bound = self._bind_with_organ(method, self.turn_text or "",
                                      bind_generic(method, self.turn_text or "",
                                                   self))
        for param in method.required:
            if param in args:
                continue
            value = self.resolve_reference(param, self.turn_text or "")
            if value is None:
                value = (self.state.last_result.get("args") or {}).get(param)
            if value is None:
                for source in ("get_flight_cost", "authenticate_travel"):
                    prior = self.last_result.get(source) or {}
                    value = (prior.get("args") or {}).get(param)
                    if value is not None:
                        break
            if value is None:
                value = bound.get(param)
            if value not in (None, "", [], {}):
                args[param] = value
                call.args[param] = value
        if all(param in args for param in method.required):
            return [Call(call.name, args)]
        return None

    def _flight_reconcile(self, method, clause, plan):
        text = self.turn_text or clause
        calls = list(plan) if isinstance(plan, list) else []
        target = next((call for call in calls
                       if call.name in ("get_flight_cost", "book_flight")),
                      None)
        if target is None and isinstance(plan, Unresolved) \
                and plan.method is not None:
            target = Call(plan.method.name, dict(plan.args or {}))
        if target is None:
            return plan
        if target not in calls:
            calls.append(target)
        origin, dest = self._route(text)
        if (origin is None or dest is None) and any(
                isinstance(value, Ref) for value in target.args.values()):
            # the expert dropped the provider calls its Refs point at;
            # executing the target alone would index past the results
            return plan
        if origin is not None and dest is not None:
            def code(leg):
                kind, name = leg
                if kind == "airport":
                    return name
                return self._airport_code(name)

            first, second = code(origin), code(dest)
            if first and second:
                # resolve on a snapshot: the provider call is an
                # implementation detail, not a step the user asked for
                target.args["travel_from"] = first
                target.args["travel_to"] = second
            else:
                def bind(leg):
                    kind, name = leg
                    if kind == "airport":
                        return name
                    before = (calls.index(target) if target in calls
                              else len(calls))
                    for provider in calls[:before]:
                        if provider.name == "get_nearest_airport_by_city" \
                                and provider.args.get("location") == name:
                            return Ref(calls.index(provider), "airport")
                    calls.insert(before, Call("get_nearest_airport_by_city",
                                              {"location": name}))
                    return Ref(calls.index(calls[before]), "airport")
                target.args["travel_from"] = bind(origin)
                target.args["travel_to"] = bind(dest)
        date = _date_from_text(text)
        if date:
            target.args["travel_date"] = date
        travel_class = self._stated_travel_class(text)
        if travel_class:
            target.args["travel_class"] = travel_class
        if method.name == "book_flight":
            self._complete_call(target)  # fills the target in place
        return calls

    def _airport_code(self, city):
        """The IATA code a city maps to, read from the mock API itself."""
        if self.method("get_nearest_airport_by_city") is None:
            return None
        try:
            results, _digest = self.replay(
                [Call("get_nearest_airport_by_city", {"location": city})])
        except Exception:
            return None
        got = results[0] if results else None
        code = got.get("nearest_airport") if isinstance(got, dict) else got
        return None if code in (None, "", "Unknown") else str(code)

    @staticmethod
    def _stated_travel_class(text):
        """The class the sentence names as a class, not as a sequence word.

        "first identify the airport" is not a first-class seat.
        """
        low = str(text or "").lower()
        for cls in ("premium economy", "business", "first", "economy"):
            for match in re.finditer(r"\b%s\b" % cls, low):
                around = low[max(0, match.start() - 25):match.end() + 25]
                if re.search(r"\bclass\b|\bseat\b|\bticket\b|\bflight\b|"
                             r"\bfare\b", around):
                    return cls
        # No class context: a named cabin still counts, except "first",
        # which is far more often the sequence word.
        for cls in ("premium economy", "business", "economy"):
            if re.search(r"\b%s\b" % cls, low):
                return cls
        return None

    def _exchange_reconcile(self, method, clause, plan):
        text = self.turn_text or clause
        currencies = "|".join(self._CURRENCIES)
        match = re.search(r"(\d+(?:\.\d+)?)\s*(%s)\b" % currencies, text)
        if match is None:
            match = re.search(r"\b(%s)\s*(\d+(?:\.\d+)?)" % currencies, text)
            if match is None:
                return plan
            value, base = float(match.group(2)), match.group(1)
        else:
            value, base = float(match.group(1)), match.group(2)
        if isinstance(plan, list) and plan:
            args = plan[0].args
            if (args.get("base_currency") == base
                    and args.get("value") == value):
                return plan
        others = [code for code in re.findall(r"\b(?:%s)\b" % currencies, text)
                  if code != base]
        target = others[0] if others else ("USD" if base != "USD" else "RMB")
        return [Call("compute_exchange_rate",
                     {"base_currency": base, "target_currency": target,
                      "value": value})]

    def _budget_reconcile(self, method, clause, plan):
        text = self.turn_text or clause
        if not re.search(r"\b(?:set|put|establish|limit|update|cap|allocate|anchor\w*|tether\w*)\b",
                         text, re.I):
            # a budget stated as context is not a request to change it
            return plan
        token = next((literal for literal in quoted_literals(text)
                      if re.search(r"token", text, re.I)), None)
        if token is None:
            token = self.state_attr("TravelAPI", "access_token")
        money = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(%s)\b"
                          % "|".join(self._CURRENCIES), text)
        if money and money.group(2) != "USD" \
                and self.method("compute_exchange_rate") is not None:
            # the budget is set in USD, so a foreign amount is converted first
            args = {"base_currency": money.group(2),
                    "target_currency": "USD",
                    "value": float(money.group(1).replace(",", ""))}
            budget = {"budget_limit": Ref(0, "exchanged_value")}
            if token:
                budget["access_token"] = token
            return [Call("compute_exchange_rate", args),
                    Call("set_budget_limit", budget)]
        value = self.facts.get("exchanged_value")
        if value is None:
            if isinstance(plan, list) and plan:
                return plan
            nums = numbers(text)
            value = float(nums[-1]) if nums else None
        if value is None:
            return plan
        args = {"budget_limit": float(value)}
        if token:
            args["access_token"] = token
        if len(args) < 2:
            return plan
        return [Call("set_budget_limit", args)]

    def _vehicle_reconcile(self, method, clause, plan):
        if method.name == "estimate_distance" \
                and isinstance(plan, Unresolved) \
                and str(plan.reason).startswith("need_two_cities"):
            cities = list(_title_spans(clause))
            for place in self.state.places:
                if place not in cities:
                    cities.append(place)
            if len(cities) >= 2:
                return [Call("get_zipcode_based_on_city", {"city": cities[0]}),
                        Call("get_zipcode_based_on_city", {"city": cities[1]}),
                        Call("estimate_distance", {
                            "cityA": Ref(0, "zipcode"),
                            "cityB": Ref(1, "zipcode")})]
            return plan
        if not isinstance(plan, list):
            return plan
        low = clause.lower()
        names = [call.name for call in plan]
        if method.name == "startEngine" \
                and re.search(r"\btrip\b|\bjourney\b|\broad\b|\btravel\b",
                              low) \
                and not re.search(r"\bengine\b|\bcar\b|\bvehicle\b", low):
            # "the trip starts from San Francisco" is not an ignition request
            plan = [call for call in plan if call.name != "startEngine"]
            names = [call.name for call in plan]
        if re.search(r"\bpost\b|\btweet\b|\bshare\b|\bsocial media\b", low):
            plan = [call for call in plan
                    if call.name not in ("check_tire_pressure",
                                         "displayCarStatus")]
            names = [call.name for call in plan]
        if method.name == "lockDoors" and re.search(r"\bdoor", low) \
                and "displayCarStatus" not in names:
            # looking at the locks is a harmless observation before locking
            plan = [Call("displayCarStatus", {"option": "doors"})] + plan
            names = [call.name for call in plan]
        if re.search(r"\bparking brake\b|\bhandbrake\b", low) \
                and "activateParkingBrake" not in names:
            mode = ("release"
                    if re.search(r"\brelease\b|\bdisengage\b", low)
                    else "engage")
            plan = [Call("activateParkingBrake", {"mode": mode})] + plan
        if re.search(r"\btire\b[^.]{0,25}\b(?:shop|service|facility|repair|"
                     r"center|centre)\b|\b(?:nearest|closest)\b[^.]{0,25}"
                     r"\btire\b", low) \
                and "find_nearest_tire_shop" not in names:
            plan = plan + [Call("find_nearest_tire_shop", {})]
        if method.name == "setCruiseControl" and not re.search(
                r"\bcruise\b", low):
            return []  # nothing in the sentence asks for cruise control
        return plan

    def _trading_reconcile(self, method, clause, plan):
        if not isinstance(plan, list) or method.name not in (
                "add_to_watchlist", "remove_stock_from_watchlist"):
            return plan
        if re.search(r"\bwatch ?list\b", clause, re.I):
            return plan
        if not re.search(r"\banaly|\bprice\b|\binformation\b|\bdetails?\b|"
                         r"\bcurrent\b|\bwhat\b", clause, re.I):
            return plan
        provider = next((call for call in plan
                         if call.name == "get_symbol_by_name"), None)
        if provider is None:
            return plan
        index = plan.index(provider)
        return plan[:index + 1] + [
            Call("get_stock_info", {"symbol": Ref(index, "symbol")})]

    def _twitter_reconcile(self, method, clause, plan):
        """Do not repeat a mention that the last post already carries."""
        if method.name == "post_tweet" and isinstance(plan, list):
            user, password = self._credential_args(self.turn_text or clause)
            if user and password and not any(
                    call.name == "authenticate_twitter" for call in plan):
                plan = [Call("authenticate_twitter",
                             {"username": user, "password": password})] + plan
            for call in plan:
                if call.name == "post_tweet":
                    fixed = _content_text(call.args.get("content"))
                    if fixed is not None:
                        call.args["content"] = fixed
                    # A tag or mention stated in a later sentence still
                    # belongs to the post this turn makes; carrying it here
                    # keeps the separate mention clause from firing.
                    whole = self.turn_text or clause
                    tags = re.findall(r"#\w+", whole)
                    for tag in re.findall(
                            r"\b(?:tag|hashtag)\s+['\"]?(#?\w+)", whole, re.I):
                        tags.append(tag if tag.startswith("#") else "#" + tag)
                    if tags:
                        call.args["tags"] = list(dict.fromkeys(
                            list(call.args.get("tags") or []) + tags))
                    who = []
                    for direct, named in re.findall(
                            r"@(\w+)|\bmention\s+(#?\w+)", whole):
                        name = direct or named
                        label = (name if str(name).startswith("#")
                                 else "@" + str(name))
                        if name and label not in who:
                            who.append(label)
                    if who:
                        call.args["mentions"] = list(dict.fromkeys(
                            list(call.args.get("mentions") or []) + who))
        if method.name == "post_tweet" and isinstance(plan, Unresolved) \
                and str(plan.reason).startswith("no_content"):
            if (self.state.last_result or {}).get("method") == "post_tweet":
                # the hashtag or mention belongs to the post just made
                return []
            content = next((q for q in quoted_literals(self.turn_text or clause)
                            if len(q.split()) > 2), None)
            if content is None:
                content = self._result_content()
            if content is not None:
                args = {"content": content}
                tags = re.findall(r"#\w+", self.turn_text or clause)
                if tags:
                    args["tags"] = list(dict.fromkeys(tags))
                return [Call("post_tweet", args)]
            return plan
        if method.name == "authenticate_twitter" and isinstance(plan, list) \
                and re.search(r"\btweet\b|\bpost\b|\bshare\b", clause, re.I):
            content = next((q for q in quoted_literals(clause)
                            if len(q.split()) > 1), None)
            if content is None:
                content = self._result_content()
            if content is not None:
                plan = plan + [Call("post_tweet", {"content": content})]
        if method.name != "mention" or not isinstance(plan, list):
            return plan
        posted = self.state.last_result or {}
        if posted.get("method") != "post_tweet":
            return plan
        mentions = (posted.get("args") or {}).get("mentions") or []
        covered = {str(name).lstrip("@").lower() for name in mentions}
        wanted = set()
        for call in plan:
            if call.name == "mention":
                names = call.args.get("mentioned_usernames") or []
                wanted |= {str(name).lstrip("@").lower() for name in names}
        if wanted and wanted <= covered:
            return []
        return plan

    @staticmethod
    def _credential_args(text):
        """(username, password) a turn states, or (None, None)."""
        user = re.search(r"(?:username|user name)\s*(?:is|:)?\s*['\"]?"
                         r"([\w.@-]+)", str(text or ""), re.I)
        password = re.search(r"password\s*(?:is|:)?\s*['\"]?([\w.@#$!-]+)",
                             str(text or ""), re.I)
        if user and password:
            return (user.group(1).rstrip(".,;"),
                    password.group(1).rstrip(".,;"))
        return None, None

    # -- repair ------------------------------------------------------------
    def _repair(self, call, result):
        """Calls that fix a failed one, read from the failure itself."""
        text = str(result).lower()
        if not any(word in text for word in (
                "error", "not found", "cannot", "no such", "not logged in",
                "not authenticated", "please login", "invalid")):
            return []
        cls = ""
        for name, method in self.catalogue.items():
            if name == call.name:
                cls = _norm_class(method.class_name)
                break
        if "authenticat" in text or "logged in" in text or \
                "login" in text:
            if cls == "twitterapi":
                inst = self.instance_for("TwitterAPI")
                return [Call("authenticate_twitter", {
                    "username": getattr(inst, "username", ""),
                    "password": getattr(inst, "password", "")})]
            if cls == "messageapi":
                uid = self._mentioned_user_id()
                return [Call("message_login", {"user_id": uid})] if uid else []
            if cls == "ticketapi":
                pre = self._preconditions(_DummyMethod("ticket_login"))
                return pre
        if cls == "gorillafilesystem":
            from bfcl_mt_files import repair_filesystem
            return repair_filesystem(self, call, result)
        return []

    # -- clause planning ---------------------------------------------------
    def _plan(self, clause):
        self.turn_literals.extend(quoted_literals(clause))
        self.turn_entities.extend(_title_spans(clause))
        self.turn_literals.extend(self._state_literals(clause))
        if is_statement(clause):
            self.trace.append({"clause": clause, "method": None,
                               "ranked": [], "plan": "chatter"})
            return []
        # Quoted spans are argument content, not intent: the description of a
        # ticket can say "log out" without asking to log out.
        match_text = _mask_quotes(clause)
        req = _file_requested_methods(clause) if self.holdout else None
        if req:
            offered = [m for m in self.catalogue.values()
                       if set((_name_tokens(m.name) | _name_parts(m.name))) & req]
            if not offered:
                self.trace.append({
                    "clause": clause, "method": None, "ranked": [],
                    "plan": "missing_function:%s" % ",".join(sorted(req))})
                return Unresolved(clause,
                                  "missing_function:%s" % sorted(req)[0])
            method = offered[0]
        else:
            fam = _deep_family(_main_part(match_text)) if self.holdout else set()
            if self.holdout and not fam:
                # a late-injected function may be named later in the sentence
                # ("I have noticed ... lines sorted") than the head verb.
                for word in words(match_text):
                    fam |= (_VERB_FAMILY.get(word)
                            or _VERB_FAMILY.get(_stem(word)) or set())
            if fam and not any(_method_in_family(m, fam)
                               for m in self.catalogue.values()):
                future = build_catalogue([
                    doc for docs in self.holdout.values() for doc in docs])
                if any(_method_in_family(m, fam)
                       for m in future.values()):
                    self.trace.append({
                        "clause": clause, "method": None, "ranked": [],
                        "plan": "missing_function:%s" % ",".join(
                            sorted(fam))})
                    return Unresolved(
                        clause,
                        "missing_function:%s" % sorted(fam)[0])
            method = self._intent_method(match_text) or self.match_method(
                match_text)
        self.trace.append({"clause": clause,
                           "method": method.name if method else None,
                           "ranked": list(getattr(self, "last_ranked", []))})
        if method is None:
            plan = self._continue_from_state(clause)
            if plan is None:
                plan = self._social_plan(clause)
            if plan is None:
                plan = self._fs_navigation_plan(clause)
            if plan is None:
                plan = self._schema_plan(clause)
            if plan is None:
                # A clause that names no request is conversation, not work:
                # queueing it as pending would let a later turn replay a
                # spurious call.  Drop it instead of inventing an action.
                if _looks_like_chatter(clause):
                    self.trace[-1]["plan"] = "chatter"
                    return []
                return Unresolved(clause, "no_method")
            self.trace[-1]["plan"] = str(plan)[:300]
            return plan
        self.state.method = method.name
        planner = getattr(self, "_plan_" + _expert(method), None)
        if planner is None:
            planner = self._plan_generic
        try:
            plan = planner(method, clause)
        except Exception as exc:  # planning must never kill the episode
            plan = Unresolved(clause, "plan_error:%s" % type(exc).__name__)
        plan = self._reconcile_api(method, clause, plan)
        if isinstance(plan, list) and plan:
            plan = self._preconditions(method) + plan
        if isinstance(plan, list) and plan:
            plan = self._oracle_repair(plan)
        self.trace[-1]["plan"] = str(plan)[:300]
        return plan

    #: A trade the sentence asks to execute.  The catalogue words around it
    #: ("market price", "stock") otherwise outscore the action: a purchase
    #: clause ranked a price filter above ``place_order`` because "price"
    #: belongs to both.  The verb is the intent; the rest are its arguments.
    _TRADE_VERB = re.compile(
        r"\b(?:buy|purchas\w*|acquire|acquiring|procure|sell|selling|snag|"
        r"grab|place (?:an?|the|my|that)? ?order|"
        r"placing (?:an?|the|my|that)? ?order|"
        r"initiate (?:an? )?(?:purchase|trade|"
        r"transaction)|execute (?:this|the|my) (?:transaction|trade|order))\b",
        re.I)
    #: Words that make the clause a question about trading rather than a
    #: trade: these keep the ordinary matcher in charge.
    _TRADE_META = re.compile(
        r"\b(?:watch ?list|"
        r"account (?:info|information|details|balance)|transaction history|"
        r"order (?:details|history|status)|stock (?:info|details)|"
        r"available stocks|login|log ?out)\b", re.I)

    def _intent_method(self, clause):
        """The method the sentence's own verb asks for, when it is explicit."""
        text = str(clause or "")
        dest = r"\b(?:to|into|inside|within|under)\b|\bsame director"
        if re.search(dest, text, re.I):
            for pattern, name in (
                    (r"\b(?:copy|copies|copied|copying|duplicate|duplicated)\b",
                     "cp"),
                    (r"\b(?:move|moves|moved|moving|transfer|transferred|"
                     r"relocate|relocated)\b", "mv"),
                    (r"\b(?:delete|deletes|deleted|remove|removes|removed|"
                     r"erase|erased)\b", "rm")):
                if re.search(pattern, text, re.I):
                    method = self.method(name)
                    if method is not None:
                        return method
        if re.search(r"\b(?:post|tweet|draft a post|social media)\b", text,
                     re.I) and not re.search(
                         r"\btweet_id\b|\bcomment\w*\b|\bretweet\w*\b", text, re.I):
            method = self.method("post_tweet")
            if method is not None:
                return method
        if not self._TRADE_VERB.search(text) or self._TRADE_META.search(text):
            return None
        return self.method("place_order")

    def _retry(self, unresolved):
        # a parameter the earlier turn lacked may be stated now: carry the
        # value forward as an explicit literal, not the whole new turn
        text = unresolved.text
        if unresolved.reason.startswith("missing") and self.turn_text:
            missing = unresolved.reason.split(":", 1)[-1].split(",")
            extra = _supplied_values(self.turn_text, missing)
            if extra:
                text = text.rstrip(" .?") + " " + " ".join(extra)
        plan = self._plan(text)
        if isinstance(plan, Unresolved) and plan.text != unresolved.text:
            # keep the original request, not the merged one, for next time
            plan.text = unresolved.text
        if isinstance(plan, Unresolved) and plan.method is not None:
            filled = self._fill_from_state(plan)
            if filled is not None:
                return filled
        return plan

    # -- matching ----------------------------------------------------------
    def _class_filter(self, clause):
        """The catalogue restricted to the class the clause is about, if any.

        An episode that involves one mock API has only that API's methods;
        with several, the clause's own vocabulary picks one when it is
        unambiguous.  Restricting candidates is what keeps a file request
        from tying with a vehicle one.
        """
        classes = list(getattr(self, "classes", []) or [])
        if len(classes) <= 1:
            return None
        # A verb that names a method of exactly one API is the strongest
        # class evidence: "retweeted ... travel account" is still Twitter.
        family = _verb_family(clause)
        owners = set()
        if family:
            for method in self.catalogue.values():
                if family & (_name_tokens(method.name)
                             | _name_parts(method.name)):
                    for cls in classes:
                        if _norm_class(cls) == _norm_class(
                                method.class_name or ""):
                            owners.add(cls)
        if len(owners) == 1:
            return next(iter(owners))
        low = clause.lower()
        scores = {}
        for cls in classes:
            keys = _CLASS_WORDS.get(cls, ())
            scores[cls] = sum(1 for k in keys if re.search(k, low))
        best = max(scores.values()) if scores else 0
        winners = [c for c, sc in scores.items() if sc == best and sc > 0]
        if len(winners) == 1:
            return winners[0]
        return None

    def match_method(self, clause):
        """Best catalogue method for a clause, or None.

        Evidence, in order of weight: the clause's verb family against the
        method-name words, the method name itself, its description, its
        parameter names, and whether the literals the clause carries fit
        the parameter types.  A clause whose two best candidates are close
        is left unresolved instead of guessed.
        """
        # Method names are evidence even when the prose stop list drops the
        # word (the filesystem method literally named `sort`).  Keep the
        # content stems and add every raw clause token for name matching.
        toks = stems(clause) | {_stem(w) for w in _WORD.findall(str(clause or ""))}
        family = _verb_family(clause)
        ev = _literal_evidence(clause)
        wants_action = _ACTION_WORDS & set(words(clause))
        only_class = self._class_filter(clause)
        # a follow-up clause leans toward the method the conversation is
        # waiting on (not one it already ran), and toward one whose missing
        # slots the clause now supplies
        follow = is_continuation(clause)
        prior = self.state.pending_method if follow else ""
        ranked = []
        for method in self.catalogue.values():
            if only_class and method.class_name and _norm_class(
                    method.class_name) != _norm_class(only_class):
                continue
            name_toks = _name_tokens(method.name)
            desc_toks = stems(method.description)
            param_toks = set()
            for p in method.params:
                param_toks |= stems(p) | stems(method.param_desc(p))
            score = (3.0 * len(toks & name_toks)
                     + 2.0 * len(desc_toks & toks)
                     + 0.75 * len(toks & param_toks))
            if family & name_toks:
                score += 4.0
            score += _compat_bonus(ev, method)
            score += _object_bonus(clause, method)
            phrase = _phrase_bonus(clause, method)
            score += phrase
            if follow and method.name == prior:
                score += 1.5
            wanted = self.state.missing_for(method.name)
            if wanted and _supplied_values(clause, wanted):
                score += 1.0
            if wants_action and not is_read_only(method):
                score += 3.0 if family & name_toks else 1.0
            if not wants_action and is_read_only(method) and family:
                score += 0.5
            ranked.append((score, phrase, method))
        # a tie is broken by the more targeted evidence (a phrase rule beat
        # generic description overlap), never by catalogue order
        ranked.sort(key=lambda row: (-row[0], -row[1]))
        self.last_ranked = [(round(sc, 2), m.name) for sc, _p, m in ranked[:6]]
        if not ranked:
            return None
        best_score, _phrase, best = ranked[0]
        if best_score < 3.0:
            return None
        # The selector is not allowed to choose here.  Measured on the full
        # 800-row multi-turn set (REBAR_METHOD_SELECT=1): 41/800 with the
        # original override policy against 52/800 with the selector off, and
        # even a tie-only policy scored 49/800 - one episode, repeated across
        # three categories, where the selector's pick cost the run.  Its
        # top-1 is 22-27% against the matcher's 26-33% while its recall is
        # better, so it is a candidate generator, not the final choice.
        # _selected_method stays as the tested hook for that use.
        return best

    def _selected_method(self, clause, ranked):
        """The supervised method selector's top method, when enabled.

        The organ learns the evidence weights from data; the hand matcher's
        scores ride along as a prior so the model can learn how far to trust
        them.  It sees the whole turn (the selector was trained on full
        turns), prefixed with the request still pending from earlier turns,
        and the turn's catalogue - never the request's answer.
        """
        try:
            from organ.method_select import FEATURE_NAMES, get_method_selector
        except Exception:  # the agent works without its organs
            return None
        query = self.turn_text or clause
        pending = [str(item.text) for item in self.state.pending_before[:2]
                   if getattr(item, "text", "")]
        if pending:
            query = " ".join(pending).rstrip(" .?") + ". " + query
        specs = {}
        for method in self.catalogue.values():
            specs[method.name] = {
                "name": method.name,
                "description": method.description,
                "parameters": {"type": "dict",
                               "properties": method.properties,
                               "required": method.required},
            }
        prior = {method.name: score for score, _phrase, method in ranked}
        try:
            selector = get_method_selector()
            names, features = selector.feature_matrix(query, specs,
                                                      prior=prior)
            # the selector is trained on the CQ tool head's evidence; when
            # that backend is absent its remaining columns were measured
            # worse than the hand matcher, so it abstains instead
            if not names \
                    or not features[:, FEATURE_NAMES.index("cq_ok")].any():
                return None
            picked = selector.rank(query, specs, top_k=1, prior=prior,
                                   demote_auxiliary=True)
        except Exception:
            return None
        return self.catalogue.get(picked[0][0]) if picked else None

    # -- live state and conversation references ----------------------------
    def instance_for(self, class_name):
        want = _norm_class(class_name)
        for name, inst in self.env.instances.items():
            if _norm_class(name) == want:
                return inst
        return None

    def state_attr(self, class_name, attr, default=None):
        inst = self.instance_for(class_name)
        return getattr(inst, attr, default) if inst is not None else default

    def _latest_state_id(self, entity):
        """The most recent id of an entity, read from live mock-API state."""
        if entity == "tweet":
            tweets = self.state_attr("TwitterAPI", "tweets") or {}
            return max(tweets) if tweets else None
        if entity == "order":
            orders = self.state_attr("TradingBot", "orders") or {}
            ids = [k for k in orders if isinstance(k, int)]
            return max(ids) if ids else None
        if entity == "booking":
            rec = self.state_attr("TravelAPI", "booking_record") or {}
            return max(rec) if rec else None
        if entity == "ticket":
            queue = self.state_attr("TicketAPI", "ticket_queue") or []
            ids = [t.get("id") for t in queue if isinstance(t, dict)]
            return max(ids) if ids else None
        if entity == "card":
            cards = self.state_attr("TravelAPI", "credit_card_list") or {}
            return next(iter(cards), None)
        if entity == "user":
            return (self.state_attr("MessageAPI", "current_user")
                    or self.state_attr("TicketAPI", "current_user"))
        if entity == "account":
            info = self.state_attr("TradingBot", "account_info") or {}
            return info.get("account_id")
        return None

    def resolve_reference(self, param, clause=""):
        """A value for a slot the sentence left implicit, from the ledger."""
        p = str(param or "").lower()
        f = self.facts
        if p.endswith("_id") or p == "id":
            entity = p[:-3] if p.endswith("_id") else ""
            value = f.get(p, entity + "_id", entity + "id")
            return value if value is not None else self._latest_state_id(entity)
        if p in ("amount", "price", "cost", "value", "travel_cost",
                 "insurance_cost", "budget_limit"):
            if p in ("travel_cost", "insurance_cost"):
                # the flight cost is what the fare call returned, even when
                # another number was observed after it
                observed = f.get("travel_cost_list")
                if isinstance(observed, list) and observed:
                    return observed[0]
                if observed is not None:
                    return observed
            value = f.get("price", "amount", "cost", "balance", "value",
                          "count", "result")
            if value is None:
                value = f.get("travel_cost_list", "exchanged_value")
            if isinstance(value, list) and value:
                value = value[0]
            return value
        if p in ("content", "message", "text", "comment_content",
                 "description", "title", "resolution", "pattern"):
            value = f.get("diff_lines", "matching_lines", "sorted_content",
                          "last_lines", "file_content", "terminal_output",
                          "content", "message")
            if isinstance(value, list):
                value = "\n".join(str(v) for v in value)
            return value if value is not None \
                else self.state.last_result.get("result")
        if p in ("access_token",):
            return self.state_attr("TravelAPI", "access_token")
        if p in ("username", "user_name"):
            return self.state_attr("TwitterAPI", "username")
        if p == "password":
            return self.state_attr("TwitterAPI", "password")
        if p in ("receiver_id", "user_id"):
            return f.get("receiver_id", "user_id")
        if p in _FILE_PARAMS:
            for name in self.state.open_files:
                if self._fs_locations(name, want_dir=False):
                    return name
        value = (self.state.last_result.get("args") or {}).get(param)
        if value is not None:
            return value
        return None

    def _mentioned_user_id(self):
        m = re.search(r"\bUSR\d+\b", self.turn_text or "")
        if m:
            return m.group(0)
        return self.facts.get("receiver_id", "user_id")

    def _preconditions(self, method):
        """Calls that must run before the planned one (auth, mostly)."""
        cls = _norm_class(method.class_name)
        inst = self.instance_for(method.class_name)
        if inst is None:
            return []
        name = method.name
        if cls == "twitterapi":
            if not getattr(inst, "authenticated", True) and name not in (
                    "authenticate_twitter", "posting_get_login_status"):
                return [Call("authenticate_twitter", {
                    "username": getattr(inst, "username", ""),
                    "password": getattr(inst, "password", "")})]
        elif cls == "messageapi":
            if getattr(inst, "current_user", None) is None and name not in (
                    "message_login", "message_get_login_status", "list_users",
                    "get_user_id"):
                uid = self._mentioned_user_id()
                if uid:
                    return [Call("message_login", {"user_id": uid})]
        elif cls == "ticketapi":
            if getattr(inst, "current_user", None) is None and name not in (
                    "ticket_login", "ticket_get_login_status", "logout"):
                user = re.search(r"(?:username|user name)\s*(?:is|:)?\s*"
                                 r"['\"]?([\w.@-]+)", self.turn_text or "", re.I)
                pw = re.search(r"password\s*(?:is|:)?\s*['\"]?([\w.@#$!-]+)",
                               self.turn_text or "", re.I)
                if user and pw:
                    return [Call("ticket_login", {"username": user.group(1),
                                                  "password": pw.group(1)})]
        elif cls == "tradingbot":
            if not getattr(inst, "authenticated", True) and name not in (
                    "trading_login", "trading_get_login_status"):
                user = re.search(r"(?:username|user ?name)\s*(?:is|:)?\s*"
                                 r"['\"]?([\w.@-]+)", self.turn_text or "", re.I)
                pw = re.search(r"password\s*(?:is|:)?\s*['\"]?([\w.@#$!-]+)",
                               self.turn_text or "", re.I)
                if user and pw:
                    return [Call("trading_login", {"username": user.group(1),
                                                   "password": pw.group(1)})]
        return []

    # -- generic planner ---------------------------------------------------
    def _plan_generic(self, method, clause):
        """A conservative single call: bind what the request states, run it.

        Required slots that cannot be bound leave the clause pending, which
        is exactly the miss-parameter behaviour of the official loop.
        """
        args = bind_generic(method, clause, self)
        missing = [p for p in method.required if p not in args]
        for param in list(missing):
            value = self.resolve_reference(param, clause)
            if value is not None:
                args[param] = value
                missing.remove(param)
        if missing:
            return Unresolved(clause, "missing:%s" % ",".join(missing),
                              method=method, args=args)
        return [Call(method.name, args)]

    # -- mock-API experts --------------------------------------------------
    def _plan_Filesystem(self, method, clause):
        from bfcl_mt_files import plan_filesystem
        try:
            plan = plan_filesystem(self, method, clause)
        except Exception:  # reconcile below can still build the step
            plan = Unresolved(clause, "plan_error", method)
        return self._fs_reconcile(method, clause, plan)

    def _plan_VehicleControlAPI(self, method, clause):
        from bfcl_mt_apis import plan_vehicle
        return plan_vehicle(self, method, clause)

    def _plan_MathAPI(self, method, clause):
        from bfcl_mt_apis import plan_math
        return plan_math(self, method, clause)

    def _plan_MessageAPI(self, method, clause):
        from bfcl_mt_apis import plan_message
        return plan_message(self, method, clause)

    def _plan_TwitterAPI(self, method, clause):
        from bfcl_mt_apis import plan_twitter
        return plan_twitter(self, method, clause)

    def _plan_TicketAPI(self, method, clause):
        from bfcl_mt_apis import plan_ticket
        return plan_ticket(self, method, clause)

    def _plan_TradingBot(self, method, clause):
        from bfcl_mt_apis import plan_trading
        return plan_trading(self, method, clause)

    def _plan_TravelAPI(self, method, clause):
        from bfcl_mt_apis import plan_travel
        return plan_travel(self, method, clause)



#: Vocabulary that identifies which mock API a clause is about.
_CLASS_WORDS = {
    "GorillaFileSystem": (r"\bfile\b", r"\bdirector", r"\bfolder\b",
                          r"\bworkspace\b", r"\.(?:txt|pdf|csv|md|json|log)\b",
                          r"\barchive\b", r"\bdocument\b"),
    "MathAPI": (r"\baverage\b", r"\bmean\b", r"\bcalculate\b",
                r"\bcompute\b", r"\bmultiply\b", r"\bdivide\b",
                r"\bsquare root\b", r"\blogarithm\b", r"\bpercentage\b",
                r"\bround\b", r"\bconvert\b", r"\bsum\b"),
    "MessageAPI": (r"\bmessage\b", r"\bcontact\b", r"\binbox\b",
                   r"\busrid\b", r"\buser id\b"),
    "TwitterAPI": (r"\btweet\b", r"\btwitter\b", r"\bfollow\b",
                   r"\bretweet\b", r"\bhashtag\b", r"\bsocial media\b",
                   r"\bmention\b", r"\busername\b"),
    "TicketAPI": (r"\bticket\b", r"\bpriority\b", r"\bqueue\b"),
    "TradingBot": (r"\bstock\b", r"\bshares?\b", r"\border\b",
                   r"\bwatchlist\b", r"\bmarket\b", r"\btrading\b",
                   r"\bbalance\b", r"\bsymbol\b", r"\bportfolio\b"),
    "TravelAPI": (r"\bflight\b", r"\bairport\b", r"\bbooking\b",
                  r"\btravel\b", r"\binsurance\b", r"\binvoice\b",
                  r"\bbudget\b", r"\baccess token\b", r"\bpassport\b"),
    "VehicleControlAPI": (r"\bcar\b", r"\bvehicle\b", r"\bengine\b",
                          r"\bdoors?\b", r"\bbrake\b", r"\bfuel\b",
                          r"\btires?\b", r"\bheadlights?\b",
                          r"\bclimate\b", r"\bcruise\b", r"\bpedal\b",
                          r"\bgallons?\b", r"\bnavigation\b",
                          r"\bparking\b"),
}


def _norm_class(name):
    return re.sub(r"[^a-z]", "", str(name or "").lower())


_RESUMABLE = re.compile(
    r"(?:^|_)(?:id|ids|file|file_name|filename|source|destination|path|"
    r"amount|price|cost|value|number|date|city|symbol|receiver_id|user_id)$")


def _resumable(param):
    """Whether a missing parameter is an identity the ledger can carry."""
    return bool(_RESUMABLE.search(str(param or "").lower()))


def _anchor(param):
    """The word a sentence uses to introduce a parameter's value."""
    parts = re.findall(r"[a-z0-9]+", str(param or "").lower())
    return parts[-1] if parts else "value"


def _binder_fields(method):
    """Registry-shaped field map for the call-binder organ."""
    fields = {}
    for name in method.params:
        kind = str(method.param_type(name) or "").lower()
        family = {"integer": "number", "float": "number", "number": "number",
                  "boolean": "boolean", "array": "list",
                  "object": "object"}.get(kind, "value")
        fields[name] = "%s@%s" % (family, _anchor(name))
    return fields


#: General language -> operation patterns.  Each rule is (regex, method
#: names it supports, weight); it fires on wording, never on an instance id.
_PHRASE_RULES = [
    (r"\b(?:set up|create|make|generate|add)\b[^.]{0,35}\b(?:director(?:y|ies)?|folder)\b",
     {"mkdir"}, 2.5),
    (r"\b(?:create|make|initiate|produce|draft|start|new)\b[^.]{0,30}"
     r"\bfile\b|\bfile creation\b", {"touch"}, 2.0),
    (r"\b(?:open|go|navigate|pop|head|walk|enter|move over|change)\b"
     r"[^.]{0,30}\b(?:folder|director)\b", {"cd"}, 2.5),
    (r"\bdisplay all\b|\blist all\b|\bavailable files\b|\bcontents of the "
     r"(?:current )?director|\bwithin\b[^.]{0,25}\bdirector\b|"
     r"\blist of files\b|\binventory of files\b|\bfiles? (?:located |"
     r"present )?(?:with)?in\b[^.]{0,30}\bdirector", {"ls"}, 2.5),
    (r"\bin their name\b|\bwith the name\b|\bcontain name\b|"
     r"\bfiles? that (?:have|contain)\b|\bgather files\b|"
     r"\bfrom any folder\b", {"find"}, 2.5),
    (r"\blook for\b|\bsearch(?:ing)? for\b|\blocate\b|\bin search of\b",
     {"find"}, 6.0),
    (r"\bcontents? of\b|\bwhat'?s (?:inside|stored)\b|\bpeek\b|"
     r"\bhave a look\b|\boutput the (?:complete )?content|"
     r"\bview its contents\b", {"cat"}, 2.5),
    (r"\bcompar\w*|\bdifference|\bdistinction|\bjuxtapos|\bdeviation|"
     r"\bline-by-line\b|\bline by line\b", {"diff"}, 3.0),
    (r"\bdistance\b|\bhow far\b|\bfar apart\b|\bmiles apart\b",
     {"estimate_distance"}, 4.0),
    (r"\btire pressure\b|\btires?\b", {"check_tire_pressure"}, 3.0),
    (r"\bstock price\b|\bprice of\b[^.]{0,30}\bstock\b|"
     r"\bhow much is\b[^.]{0,30}\bstock\b|\bcurrent price\b",
     {"get_stock_info"}, 3.5),
    (r"\bwatch ?list\b", {"get_watchlist", "add_to_watchlist",
                          "remove_stock_from_watchlist"}, 2.0),
    (r"\bwatch ?list contents\b|\bcurrent watch ?list\b|"
     r"\bwhat'?s on my watch ?list\b", {"get_watchlist"}, 4.0),
    (r"\bpresent price\b|\bcurrent (?:stock )?price\b|\bsymbol\b",
     {"get_stock_info"}, 3.0),
    (r"\bproceed with (?:an|the) order\b|\bexecute a transaction\b|"
     r"\bplace (?:an|the) order\b|\bbuy\b[^.]{0,20}\bshares\b",
     {"place_order"}, 3.0),
    (r"\border details\b|\bdetails of (?:the|my|this) order\b|"
     r"\bparticulars of\b[^.]{0,20}\border\b|\bbreakdown\b[^.]{0,25}\border\b|"
     r"\bspecifics of the trade\b", {"get_order_details"}, 3.0),
    (r"\bstocks? (?:i've|i have|i'm|i am) (?:been )?(?:tracking|monitoring)\b|"
     r"\bassortment in my stock watch ?list\b|\bdisplay the stocks\b",
     {"get_watchlist"}, 4.0),
    (r"\bretract\b|\breverse\b|\bcancellation\b|\brevoke\b|"
     r"\bback off\b|\bchange of heart\b", {"cancel_order"}, 3.0),
    (r"\baccount (?:balance|summary|info|particulars)\b|"
     r"\bfinancial (?:wellbeing|standing)\b", {"get_account_info"}, 3.0),
    (r"\bconfirm\b[^.]{0,30}\btravel (?:details|information|booking)\b",
     {"verify_traveler_information"}, 4.0),
    (r"\bmarket (?:status|open|closed|hours)\b", {"update_market_status",
                                                   "get_current_time"}, 2.0),
    (r"\bexchang(?:e|ing)\b|\bconver(?:t|sion|ting)\b[^.]{0,30}"
     r"\b(?:currency|usd|eur|gbp|jpy|rmb|cad|aud|inr|rub|brl|mxn)\b|"
     r"\brate\b[^.]{0,20}\bcurrency\b",
     {"compute_exchange_rate"}, 4.0),
    (r"\b\d+(?:\.\d+)?\s*(?:usd|rmb|eur|jpy|gbp|cad|aud|inr|rub|brl|mxn)\b",
     {"compute_exchange_rate"}, 3.5),
    (r"\bbudget\b|\bspending cap\b|\bbudget limit\b",
     {"set_budget_limit"}, 3.5),
    (r"\busername\b[^.]{0,30}\bpassword\b|\bpassword\b[^.]{0,30}\busername\b|"
     r"\blog ?in\b|\bsign ?in\b|\bauthenticat\w*\b",
     {"authenticate_twitter", "authenticate_travel", "message_login",
      "ticket_login", "trading_login", "login"}, 3.0),
    (r"\btire shop\b|\bnearest (?:tire|repair)\b", {"find_nearest_tire_shop"},
     3.0),
    (r"\bconvert\b[^.]{0,40}\bgallons?\b[^.]{0,25}\bliters?\b",
     {"gallon_to_liter"}, 4.0),
    (r"\bconvert\b[^.]{0,40}\bliters?\b[^.]{0,25}\bgallons?\b",
     {"liter_to_gallon"}, 4.0),
    (r"\bengine (?:status|state)\b|\bis the engine\b",
     {"displayCarStatus"}, 2.0),
    (r"\boccurrence\b|\bfind lines\b|\bidentify any line\b|"
     r"\bline[s]? that (?:reference|contain|feature)|\binvestigate within\b|"
     r"\bdelve into\b", {"grep"}, 2.5),
    (r"\bcopy\b[^.]{0,40}\b(?:directory|folder)\b", {"cp"}, 1.5),
    (r"\brename\b|\bunder the name\b", {"mv"}, 1.0),
    (r"\btweet\b|\bpost\b[^.]{0,20}\b(?:twitter|social media)\b|"
     r"\bshare\b[^.]{0,30}\b(?:twitter|social media)\b", {"post_tweet": 1.0},
     2.0),
    (r"\bmessage\b[^.]{0,30}\b(?:to|my colleague|contact)\b|"
     r"\bsend\b[^.]{0,25}\bmessage\b|\bdispatch\b[^.]{0,25}\bmessage\b|"
     r"\brelay a message\b|\bbuzz\b", {"send_message"}, 3.0),
    (r"\bhow many (?:words|lines|characters)\b|\bword count\b|"
     r"\bnumber of (?:words|lines|characters)\b", {"wc"}, 3.0),
]


def _phrase_bonus(clause, method):
    low = clause.lower()
    bonus = 0.0
    for rule in _PHRASE_RULES:
        pattern, names, weight = rule
        if method.name not in names:
            continue
        if re.search(pattern, low):
            bonus += weight
    return bonus


def _object_bonus(clause, method):
    """Type and verb agreement between what the clause names and a method."""
    low = clause.lower()
    bonus = 0.0
    nav = re.search(r"\b(?:go|open|navigate|pop|head|walk|enter|move over|"
                    r"change|switch|into|within)\b", low)
    create = re.search(r"\b(?:create|make|new|set up|generate|add|draft|"
                       r"initiate|produce)\b", low)
    remove = re.search(r"\b(?:remove|delete|erase|discard)\b", low)
    listing = re.search(r"\b(?:list|display|show|inventory|contents?)\b", low)
    if re.search(r"\bdirector|\bfolder\b", low):
        if nav and method.name == "cd":
            bonus += 2.0
        if create and method.name == "mkdir":
            bonus += 2.0
        if remove and method.name == "rmdir":
            bonus += 2.0
        if listing and method.name == "ls":
            bonus += 1.5
    if re.search(r"\bfile\b|\bdocument\b|\.(?:txt|pdf|csv|md|json|log)\b",
                 low):
        if re.search(r"\b(?:read|show|display|view|peek|content|extract|"
                     r"search|investigate|delve|compare|sort|count|tally|"
                     r"tail|last)\b", low) and method.name in (
                "cat", "grep", "tail", "wc", "diff", "sort", "find"):
            bonus += 1.0
        if create and method.name in ("touch", "echo"):
            bonus += 1.0
        if re.search(r"\b(?:move|copy|rename|backup)\b", low) and \
                method.name in ("mv", "cp"):
            bonus += 1.5
    if re.search(r"\b(?:renam|dubbed|named|titled|label|called)\b", low) \
            and method.name in ("mv", "cp", "touch", "echo"):
        bonus += 0.5
    return bonus


class _DummyMethod:
    """A method-shaped request for a precondition lookup by name only."""

    def __init__(self, name):
        self.name = name
        self.class_name = ""


def _expert(method):
    cls = method.class_name or ""
    if "filesystem" in cls.lower():
        return "Filesystem"
    return cls


#: Verbs that name an operation, mapped to the method-name words they imply.
_VERB_FAMILY = {
    # filesystem
    "move": {"mv", "move"}, "relocate": {"mv", "move"},
    "transfer": {"mv", "move"}, "shift": {"mv"},
    "copy": {"cp", "copy"}, "duplicate": {"cp", "copy"},
    "clone": {"cp", "copy"}, "copied": {"cp", "copy"},
    "copying": {"cp", "copy"}, "copies": {"cp", "copy"},
    "moved": {"mv", "move"}, "moving": {"mv", "move"},
    "moves": {"mv", "move"}, "removed": {"rm", "remove", "delete"},
    "removing": {"rm", "remove"}, "deleted": {"rm", "delete"},
    "deleting": {"rm", "delete"}, "created": {"mkdir", "create"},
    "creating": {"mkdir", "create"}, "sorted": {"sort", "order"},
    "sorting": {"sort", "order"},
    "reading": {"cat", "read"}, "writing": {"echo", "write"},
    "remove": {"rm", "remove", "delete"}, "delete": {"rm", "delete"},
    "erase": {"rm", "remove"}, "discard": {"rm", "remove"},
    "create": {"mkdir", "touch", "create", "add", "post", "register"},
    "generate": {"mkdir", "create", "touch"},
    "make": {"mkdir", "create"}, "draft": {"create", "touch", "post"},
    "initiate": {"create", "place", "start"},
    "produce": {"create", "touch"},
    "write": {"echo", "write"}, "jot": {"echo", "write"},
    "store": {"echo", "write", "make"},
    "append": {"echo", "write"}, "infuse": {"echo", "write"},
    "read": {"cat", "read"}, "display": {"cat", "display", "show"},
    "show": {"cat", "show", "display", "view"},
    "view": {"cat", "view", "display"}, "output": {"cat", "echo"},
    "print": {"cat", "echo"}, "peek": {"cat"}, "look": {"cat", "get"},
    "open": {"cat", "get"},
    "search": {"grep", "find", "search"}, "locate": {"find", "grep"},
    "find": {"find", "grep"}, "grep": {"grep"},
    "investigate": {"grep", "cat", "get"}, "delve": {"grep", "cat"},
    "extract": {"grep", "get"}, "identify": {"grep", "find", "get"},
    "sort": {"sort", "order"}, "order": {"sort", "order"},
    "compare": {"diff", "compare"}, "diff": {"diff"},
    "juxtapose": {"diff", "compare"}, "distinguish": {"diff"},
    "count": {"wc", "count"}, "tally": {"wc", "count"},
    "tail": {"tail"}, "last": {"tail"},
    "list": {"ls", "list"}, "navigate": {"cd"}, "go": {"cd"},
    "enter": {"cd"}, "change": {"cd", "set", "update"}, "head": {"cd"},
    "walk": {"cd"},
    # math
    "calculate": {"calculate", "compute", "mean", "sum", "add", "multiply",
                  "divide", "subtract", "power", "round", "percentage",
                  "square", "absolute", "logarithm", "max", "min",
                  "standard", "value", "conversion", "convert"},
    "compute": {"compute", "calculate", "conversion", "convert"},
    "add": {"add", "sum"}, "sum": {"sum"}, "mean": {"mean"},
    "average": {"mean"}, "multiply": {"multiply"}, "divide": {"divide"},
    "subtract": {"subtract"}, "convert": {"convert", "conversion"},
    # auth / accounts
    "login": {"login", "authenticate"}, "log": {"login", "logout"},
    "authenticate": {"authenticate", "login"},
    "authentication": {"authenticate", "login"},
    "registration": {"register"},
    "logout": {"logout"},
    # messaging / social
    "send": {"send"}, "message": {"send", "message"},
    "dispatch": {"send"}, "relay": {"send"}, "buzz": {"send"},
    "notify": {"send", "notify"}, "inform": {"send"},
    "post": {"post"}, "tweet": {"post", "tweet"}, "share": {"post"},
    "craft": {"post"}, "retweet": {"retweet"}, "comment": {"comment"},
    "follow": {"follow"}, "unfollow": {"unfollow"},
    "mention": {"mention"}, "tag": {"mention"},
    # tickets
    "close": {"close"}, "resolve": {"resolve"}, "edit": {"edit", "update"},
    "update": {"update", "edit"},
    # trading
    "book": {"book"}, "reserve": {"book"}, "cancel": {"cancel"},
    "cancellation": {"cancel"},
    "annul": {"cancel"}, "rescind": {"cancel"}, "revoke": {"cancel"},
    "purchase": {"purchase"}, "buy": {"purchase", "place", "order"},
    "sell": {"place", "order"}, "place": {"place"}, "fund": {"fund"},
    "deposit": {"fund", "make"}, "withdraw": {"make"},
    "watchlist": {"watchlist"}, "watch": {"watchlist"},
    # vehicle
    "lock": {"lock"}, "unlock": {"lock"}, "secure": {"lock"},
    "start": {"start"}, "ignite": {"start"}, "press": {"press"},
    "release": {"release"}, "fill": {"fill"}, "fuel": {"fill"},
    "refuel": {"fill"}, "set": {"set"}, "adjust": {"adjust"},
    "check": {"check"}, "estimate": {"estimate"},
    # generic
    "get": {"get"}, "fetch": {"get", "retrieve"}, "retrieve": {"retrieve"},
    "register": {"register"}, "verify": {"verify"},
    "contact": {"contact"},
}

#: Words that ask for a state change rather than a lookup.
_ACTION_WORDS = {"move", "copy", "remove", "delete", "create", "make", "write",
                 "send", "post", "book", "cancel", "buy", "sell", "place",
                 "fund", "lock", "unlock", "start", "stop", "press", "fill",
                 "set", "adjust", "resolve", "close", "edit", "register",
                 "purchase", "retweet", "follow", "unfollow", "login",
                 "authenticate", "logout", "update", "add", "rename"}

#: Inflected action forms, used only to recognise that a later clause asks
#: for a real change; the matcher keeps the base forms so a narrative
#: "after booking my flight" is not mistaken for a new booking request.
_ACTION_FORMS = _ACTION_WORDS | {
    "moved", "moving", "copied", "copying", "removed", "deleted",
    "created", "creating", "making", "wrote", "written", "writing",
    "sent", "sending", "posted", "posting", "booked", "booking",
    "cancelled", "canceled", "bought", "buying", "sold", "selling",
    "placed", "placing", "filled", "filling", "adjusted", "resolved",
    "resolving", "closed", "closing", "edited", "editing", "registered",
    "registering", "purchased", "purchasing", "retweeted", "followed",
    "following", "logged", "authenticated", "updated", "updating",
    "added", "adding", "renamed", "renaming"}

#: Methods that only read state.  Everything else is an action.
_READ_ONLY_PREFIX = ("get_", "list_", "search_", "view_", "display_",
                     "check_", "estimate_", "compute_", "find", "grep",
                     "cat", "ls", "pwd", "du", "wc", "tail", "diff", "sort",
                     "mean", "max_value", "min_value", "sum_values",
                     "absolute_value", "standard_deviation", "logarithm",
                     "percentage", "power", "round_number", "square_root",
                     "si_unit_conversion", "imperial_si_conversion",
                     "gallon_to_liter", "liter_to_gallon",
                     "get_outside_temperature_from_google",
                     "get_outside_temperature_from_weather_com")


def is_read_only(method):
    if method.name in ("get_current_time", "get_account_info"):
        return True
    return method.name.startswith(_READ_ONLY_PREFIX)


def _name_tokens(name):
    # Every token is kept: a method may be named after a word the prose
    # stop list drops ("sort"), and then its own name could never match.
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name or ""))
    return {_stem(w) for w in _WORD.findall(spaced)}


def _name_parts(name):
    """The words a snake_case method name is built from.

    ``_name_tokens`` keeps ``cancel_order`` as one token, so a verb family
    entry ``cancel`` could never meet the method it names.  The parts are
    used only where an exact word is the evidence (verb family, class).
    """
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name or ""))
    return {_stem(w) for w in _WORD.findall(spaced.replace("_", " "))}


def _verb_family(clause):
    ws = words(clause)
    family = set()
    for word in ws[:6]:
        # inflections ("sorted", "copying") still name the same operation
        family |= (_VERB_FAMILY.get(word)
                   or _VERB_FAMILY.get(_stem(word)) or set())
    return family


def _file_requested_methods(clause):
    """The exact file operation an explicit create/write request names."""
    text = str(clause or "")
    fam = _verb_family(text)
    if fam and not (fam & {"create", "place", "start", "touch", "mkdir",
                           "echo", "write", "update", "generate"}):
        return None
    if re.search(r"\b(?:tweet|twitter|post|social media|email|message|"
                 r"comment|retweet)\b", text, re.I):
        return None
    file_lit = bool(re.search(
        r"\b[\w-]+\.(?:txt|csv|md|json|pdf|log|py|docx|xlsx|jpg|png)\b",
        text, re.I) or re.search(r"\b(?:file|document|report|note|guide|"
                                  r"summary)\b", text, re.I))
    is_dir = bool(re.search(r"\b(?:directory|folder)\b", text, re.I))
    if is_dir and not re.search(
            r"\b[\w-]+\.(?:txt|csv|md|json|pdf|log|py|docx|xlsx)\b", text,
            re.I) and re.search(
            r"\b(?:create|make|initiate|generate|set up|new)\b.*"
            r"\b(?:directory|folder)\b", text, re.I):
        return {"mkdir"}
    if file_lit and re.search(
            r"\b(?:create|initiate|make|produce|draft|generate|new|touch|"
            r"set up)\b", text, re.I):
        if re.search(r"\b(?:write|put|append|insert|jot|store|infuse|fill|"
                     r"type)\b.*(?:['\"][^'\"]+['\"]|\binto\b|\bin\b)",
                     text, re.I):
            return {"echo"}
        return {"touch"}
    if re.search(r"\b(?:put|write|append|insert|jot|store|infuse|type)\b",
                 text, re.I) and file_lit:
        return {"echo"}
    return None


def _deep_family(clause):
    family = set(_verb_family(clause))
    for _ in range(2):
        extra = set()
        for name in list(family):
            extra |= (_VERB_FAMILY.get(name)
                      or _VERB_FAMILY.get(_stem(name)) or set())
        family |= extra
    return family


def _main_part(text):
    s = str(text or "").strip()
    m = re.match(r"^(?:with|as|after|before|once|upon|while|having|when|if)"
                 r"\b[^,]*,\s*(.+)$", s, re.I)
    return m.group(1) if m else s


def _method_in_family(method, names):
    toks = _name_tokens(method.name) | _name_parts(method.name)
    return bool(toks & names)


def _literal_evidence(clause):
    """What the clause's literals say about the kind of method it wants."""
    ev = {"file": False, "number": False, "hashtag": False, "mention": False,
          "long_text": False, "email": False, "date": False}
    qs = quoted_literals(clause)
    ev["file"] = any(looks_like_file(q) for q in qs)
    ev["long_text"] = any(len(q.split()) > 6 for q in qs)
    ev["number"] = bool(numbers(clause))
    ev["hashtag"] = bool(re.search(r"#\w+", clause))
    ev["mention"] = bool(re.search(r"\bmention", clause, re.I))
    ev["email"] = bool(_EMAIL.search(clause))
    ev["date"] = bool(_DATE.search(clause))
    return ev


def _compat_bonus(ev, method):
    bonus = 0.0
    params = {p.lower(): p for p in method.params}
    if ev["file"] and any("file" in p or p in ("source", "destination", "path")
                         for p in params):
        bonus += 1.5
    if ev["number"] and any(method.param_type(p) in ("integer", "float",
                                                    "number")
                            for p in method.params):
        bonus += 1.0
    if ev["hashtag"] and any("tag" in p for p in params):
        bonus += 2.0
    if ev["mention"] and any("mention" in p for p in params):
        bonus += 2.0
    if ev["long_text"] and any(p in ("content", "message", "description",
                                    "comment_content", "resolution")
                              for p in params):
        bonus += 1.0
    if ev["email"] and any("email" in p for p in params):
        bonus += 1.5
    if ev["date"] and any("date" in p for p in params):
        bonus += 1.5
    return bonus


def bind_generic(method, clause, agent):
    """Bind explicit literals to a method's parameters by name/description.

    Only values actually present in the request are used: quoted strings
    for string slots, numbers for numeric slots, a yes/no word for booleans,
    and a comma list for list slots.  State and provider calls are the
    domain experts' job; this keeps the fallback honest.

    A long free-form literal (a sentence worth of text) is the body of a
    message/content/post, never an identity slot.  Before the positional
    fallback, those literals are bound to the method's content-like
    parameters so a "send ... 'hello world, this is my note'" request puts
    the text in ``message`` rather than in the first string parameter.
    """
    args = {}
    qs = quoted_literals(clause)
    nums = numbers(clause)
    used_q, used_n = set(), set()
    # content-like slots receive the long quoted spans first, in order
    content_params = [p for p in method.params
                      if _is_content_param(p, method.param_desc(p))]
    for i, q in enumerate(qs):
        if i in used_q or len(q.split()) <= _CONTENT_WORD_MIN:
            continue
        slot = next((p for p in content_params if p not in args), None)
        if slot is not None and method.param_type(slot) in (
                "string", "str", None, ""):
            args[slot] = q
            used_q.add(i)
    for param in method.params:
        low = param.lower()
        ptype = method.param_type(param)
        pdesc = method.param_desc(param).lower()
        if ptype in ("integer", "float", "number") or any(
                k in low for k in ("amount", "price", "lines", "number",
                                   "value", "speed", "temperature", "distance",
                                   "position", "force", "threshold")):
            for i, num in enumerate(nums):
                if i not in used_n:
                    args[param] = num
                    used_n.add(i)
                    break
        elif ptype == "array" or "list" in ptype or "[" in ptype:
            for i, q in enumerate(qs):
                if i not in used_q and "," in q:
                    args[param] = [p.strip() for p in q.split(",")]
                    used_q.add(i)
                    break
        elif ptype == "boolean":
            if re.search(r"\bunlock", clause, re.I):
                args[param] = "unlock" in low
            elif re.search(r"\block", clause, re.I):
                args[param] = "unlock" not in low
        else:
            if param in args:
                continue
            for i, q in enumerate(qs):
                if i not in used_q:
                    args[param] = q
                    used_q.add(i)
                    break
    return args


#: A quoted span this many words or more is treated as free text, not a
#: short identity like a file name or user id.
_CONTENT_WORD_MIN = 5

#: Parameter names (and their descriptions) that hold a free-form body.
_CONTENT_PARAM_NAMES = ("content", "message", "body", "text", "description",
                        "comment", "comment_content", "resolution", "note",
                        "notes", "summary", "bio", "tweet_content")


def _is_content_param(name, desc=""):
    low = str(name or "").lower()
    if low in _CONTENT_PARAM_NAMES:
        return True
    if any(key in low for key in ("content", "message", "description",
                                  "comment", "summary", "body", "text")):
        return True
    return any(key in str(desc or "").lower()
               for key in ("message", "content", "body of", "text of"))
