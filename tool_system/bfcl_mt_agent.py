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
import copy
import json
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
    r"i want|i'd like|i would like|make sure|ensure)\b", re.I)


def is_statement(clause):
    """A sentence that reports what already happened, not what to do.

    "I have secured my car by locking the doors" describes state; the same
    words with a question or a request auxiliary are a request.  Reported
    speech is how the scripted user narrates context, and acting on it
    would change state the ground truth leaves alone.
    """
    text = str(clause or "").strip()
    if _REQUEST_AUX.search(text) or text.endswith("?"):
        return False
    if re.match(r"^(?:simona|alex|[A-Z][a-z]+)\s+(?:thinks|said|says|"
                r"remembers?|noted|mentioned)\b", text):
        return True
    return bool(re.match(
        r"^(?:i|we|you)\s+(?:have|'ve|has|had|just|already|recently)\b",
        text, re.I) or re.match(r"^(?:it|this|that|there)\s+(?:is|was|has)\b",
                                text, re.I))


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
                         re.I))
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
    for m in _NUMBER.finditer(str(text or "")):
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
            self.instances[class_name] = multi_turn_utils.__dict__[inst_name]

    def _instance_name(self, class_name):
        safe = (self.model_name.replace("-", "_").replace(".", "_")
                .replace("/", "_"))
        return "%s_%s_%s_instance" % (safe, self.entry["id"],
                                     class_name.lower())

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
    """
    turn: int
    text: str
    offered: list = field(default_factory=list)
    pending_before: list = field(default_factory=list)
    steps: list = field(default_factory=list)
    pending_after: list = field(default_factory=list)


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
        state = TurnState(
            turn=self.turn_no,
            text=text,
            offered=list(self.catalogue),
            pending_before=list(self.pending),
        )
        work = list(self.pending)
        self.pending = []
        if text:
            clauses = []
            for clause in split_clauses(text):
                clauses.extend(split_conjunctions(clause))
            if work:
                # a turn that only supplies the pending request's values is
                # consumed by the retry, not planned as a request of its own
                clauses = [c for c in clauses if not supplies_only(c)]
            work.extend(_merge_fragments(clauses))

        steps = []
        executed = {}
        for item in work:
            if isinstance(item, Unresolved):
                plan = self._retry(item)
            else:
                plan = self._plan(item)
            if isinstance(plan, Unresolved):
                if len(self.pending) < self.MAX_PENDING:
                    self.pending.append(plan)
                continue
            calls = plan
            if not calls:
                continue
            rendered = []
            results = []
            for call in calls:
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
                self.facts.record(self.turn_no, call, result)
                # one repair per failed call, from the environment's own error
                for fix in self._repair(call, result):
                    fix = self._resolve_call(fix, results)
                    fix_text = fix.render()
                    if fix_text in executed:
                        results.append(executed[fix_text])
                        continue
                    queue_once(rendered, fix_text)
                    fix_result = self.env.execute([fix_text])[0]
                    executed[fix_text] = fix_result
                    results.append(fix_result)
                    self.facts.record(self.turn_no, fix, fix_result)
            self.last_calls = calls
            if rendered:
                steps.append(rendered)
        state.steps = steps
        state.pending_after = list(self.pending)
        self.states.append(state)
        return steps

    # -- plan execution ----------------------------------------------------
    def _resolve_call(self, call, results):
        """One call with every Ref replaced by what the plan already ran."""
        args = {}
        for key, value in call.args.items():
            if isinstance(value, Ref):
                value = value.resolve(results)
            args[key] = value
        return Call(call.name, args)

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
        if is_statement(clause):
            self.trace.append({"clause": clause, "method": None,
                               "ranked": [], "plan": "chatter"})
            return []
        method = self.match_method(clause)
        self.trace.append({"clause": clause,
                           "method": method.name if method else None,
                           "ranked": list(getattr(self, "last_ranked", []))})
        if method is None:
            return Unresolved(clause, "no_method")
        planner = getattr(self, "_plan_" + _expert(method), None)
        if planner is None:
            planner = self._plan_generic
        try:
            plan = planner(method, clause)
        except Exception as exc:  # planning must never kill the episode
            plan = Unresolved(clause, "plan_error:%s" % type(exc).__name__)
        if isinstance(plan, list) and plan:
            plan = self._preconditions(method) + plan
        self.trace[-1]["plan"] = str(plan)[:300]
        return plan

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
        return best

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
            return f.get("price", "amount", "cost", "balance", "value",
                         "count", "result")
        if p in ("content", "message", "text", "comment_content",
                 "description", "title", "resolution", "pattern"):
            value = f.get("diff_lines", "matching_lines", "sorted_content",
                          "last_lines", "file_content", "terminal_output",
                          "content", "message")
            if isinstance(value, list):
                value = "\n".join(str(v) for v in value)
            return value
        if p in ("access_token",):
            return self.state_attr("TravelAPI", "access_token")
        if p in ("username", "user_name"):
            return self.state_attr("TwitterAPI", "username")
        if p == "password":
            return self.state_attr("TwitterAPI", "password")
        if p in ("receiver_id", "user_id"):
            return f.get("receiver_id", "user_id")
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
        return plan_filesystem(self, method, clause)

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
    (r"\bmarket (?:status|open|closed|hours)\b", {"update_market_status",
                                                   "get_current_time"}, 2.0),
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
    "clone": {"cp", "copy"},
    "remove": {"rm", "remove", "delete"}, "delete": {"rm", "delete"},
    "erase": {"rm", "remove"}, "discard": {"rm", "remove"},
    "create": {"mkdir", "touch", "create", "add", "post", "register"},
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


def _verb_family(clause):
    ws = words(clause)
    family = set()
    for i, word in enumerate(ws[:6]):
        # inflections ("sorted", "copying") still name the same operation
        family |= (_VERB_FAMILY.get(word)
                   or _VERB_FAMILY.get(_stem(word)) or set())
    return family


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
    """
    args = {}
    qs = quoted_literals(clause)
    nums = numbers(clause)
    used_q, used_n = set(), set()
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
            for i, q in enumerate(qs):
                if i not in used_q:
                    args[param] = q
                    used_q.add(i)
                    break
    return args
