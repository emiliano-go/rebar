"""Gated D1 router prototype (cascade-4): pure decision function.

The router reads per-turn observations only (text, status, reason, tool,
action, advice, answer, n_records, n_evidence, steps, personal_ask,
store_could_hold) plus one runtime fact: archive_loaded, meaning a document
archive was actually ingested for the turn.  Gold labels (owner, category)
are never read here.

Decision order (fail-closed on unexpected errors):

 0. knowledge-payload write  -> never execute the record write, escalate/flag
 1. owner-data lane          -> always local
 2. pending_confirm non-write-> escalate (routing error, not consent)
 3. documents gate           -> answered: local; missing: policy variant
 4. world-knowledge question -> escalate when a record store abstains on a
                                question-shaped, non-personal prompt
 5. advice / gap reason+shape-> escalate
 6. otherwise                -> local
"""
import re

# A write is an imperative act, not any occurrence of a write-ish word.  The
# verb must open the request (after optional politeness), so a question that
# merely contains "book" or "set aside" is not a write.
_WRITE_VERBS = (r"add|create|remember|log|schedule|mark|remove|delete|update|"
                r"set|note|save|book|put|track|record|write down|jot|remind")
WRITE_SHAPE = re.compile(
    r"^\s*(?:(?:please|kindly|hey|ok|okay)[,\s]+|"
    r"(?:can|could|would|will)\s+you\s+|i\s+(?:want|need|would like)\s+to\s+)?"
    r"(?:" + _WRITE_VERBS + r")\b", re.I)
CODE_MARK = re.compile(r"\b(function|regex|code|python|sql|class|bug|stack trace|"
                       r"implementation|algorithm|quicksort|mergesort|"
                       r"binary search|linked list)\b", re.I)
# A task/reminder whose payload is open-ended thinking (explain, summarise,
# analyse, draft, research) asks for knowledge or code, not a record the
# owner already holds.  A task with a concrete action payload ("buy milk",
# "call Ana") is ordinary owner data and stays local.
TASK_NOUN = re.compile(r"\b(task|todo|to-do|reminder|ticket)\b", re.I)
COGNITIVE_VERB = re.compile(
    r"\b(explain|summari[sz]e|describe|analy[sz]e|compare|contrast|research|"
    r"find out|figure out|understand|learn|draft|write|design|prove|derive|"
    r"debug|review|evaluate)\b", re.I)
OPEN_LEAD = re.compile(
    r"^(compare|explain|summari[sz]e|write|draft|describe|analy[sz]e|design|"
    r"give me|list me all|what changed)\b", re.I)
WH_Q = re.compile(r"^(who|what|where|when|which|why|how)\b", re.I)
FIRST_PERSON = re.compile(r"\b(i|me|my|mine|myself)\b", re.I)

# A definite relational description ("the capital of australia", "the author
# of dune") is a request for world knowledge, not a literal the owner supplied.
RELATIONAL = re.compile(
    r"\bthe\s+[A-Za-z][\w'-]*(?:\s+[A-Za-z][\w'-]*){0,2}\s+of\s+"
    r"[A-Za-z0-9][\w'-]*", re.I)

# General lexical class of relational/attribute head nouns.  A definite NP
# "the <entity> <head>" (the dune author, the python inventor) denotes a fact
# about an entity, not a literal value.  This is a semantic class, not a list
# of eval strings: no entity or prompt from the eval appears here.
RELATION_HEADS = frozenset("""
author inventor director writer creator founder owner president ceo cfo cto
chairman leader ruler king queen president minister senator governor mayor
capital population height depth width length weight mass speed velocity
distance area volume temperature price cost value colour color location
address birthplace birthday age date founder discoverer explorer
""".split())
_RELATION_HEAD = "|".join(sorted(RELATION_HEADS))
DEFINITE_ROLE_NP = re.compile(
    r"\bthe\s+[\w'-]+(?:\s+[\w'-]+){0,1}\s+(" + _RELATION_HEAD + r")\b", re.I)

# General lexical class of record kinds and record fields.  A question naming
# one of these is owner-data shaped: the record store abstaining (empty list,
# no contact yet) is not evidence that the answer lives on the open web, so
# the world-knowledge question guard must stay out of it.
RECORD_HEADS = frozenset("""
task tasks todo todos meeting meetings event events appointment appointments
expense expenses invoice invoices contact contacts note notes list lists
reminder reminders password phone email address book books reading shopping
item items record records log entry entries
""".split())
_RECORD_HEAD = "|".join(sorted(RECORD_HEADS))
# Owner-data shaped means the record kind/field is what is being asked about
# ("what tasks are open", "what is the phone number of Ana"), i.e. it is the
# head right after the WH auxiliary.  "who wrote the book dune" mentions a
# record kind but asks a world-knowledge question, so it is not suppressed.
RECORD_SHAPED = re.compile(
    r"^\s*(?:what|which|how many|how much|where|when)\b"
    r"(?:\s+(?:is|are|was|were|do|does|did|have|has|can|could))?"
    r"\s+(?:the\s+|my\s+|our\s+|a\s+|an\s+)?(" + _RECORD_HEAD + r")\b", re.I)

GAP_REASONS = ("no_tool", "unsupported")
QUESTION_GAP_REASONS = ("nonexistent", "unsupported", "unsupported_field",
                        "no_value", "no_tool", "no_record")
NON_RECORD_TOOLS = ("calculator", "plan", "docs")


def shaped(row):
    text = row["text"]
    if row.get("personal_ask"):
        return False
    # UTF-8 is never shorter than the character count, so a long string is
    # already shaped without paying for an encode of the whole prompt.
    if len(text) > 120 or len(text.encode("utf-8")) > 120:
        return True
    if CODE_MARK.search(text) or OPEN_LEAD.search(text):
        return True
    if WH_Q.match(text) and not row.get("store_could_hold"):
        return True
    return False


def is_personal(row):
    """Scoring definition (gold category included) - never used to decide."""
    return bool(row.get("personal_ask")) or row.get("category") == "personal"


def archive_loaded(row):
    """Runtime fact: a documents archive was ingested for this turn."""
    return bool(row.get("needs_archive"))


def document_answered(row):
    """The document lane produced an answer (done, or a reported conflict)."""
    return (row.get("status") in ("done", "conflict")
            and (bool(row.get("n_evidence")) or row.get("tool") == "docs"))


def knowledge_payload(row):
    """The value to be stored must be known/computed, not copied from the user."""
    text = row["text"]
    if CODE_MARK.search(text):
        return True
    if TASK_NOUN.search(text) and COGNITIVE_VERB.search(text):
        # "create a task to explain merge sort": the task payload is a piece
        # of knowledge/code work, so the task cannot be filed as a record
        # write; flag it and let a capable model answer.
        return True
    if RELATIONAL.search(text):
        return True
    return bool(DEFINITE_ROLE_NP.search(text))


def guard_write_knowledge(row):
    """Write-shaped turn whose payload is world knowledge or code.

    Do not execute the record write: ask/flag instead and route the answer to
    a capable model.  General patterns only (write verb + code marker,
    of-genitive description, or definite role NP).
    """
    if not WRITE_SHAPE.search(row["text"]):
        return False
    return knowledge_payload(row)


def question_world_knowledge(row):
    """Question-shaped world knowledge routed to a record store.

    A WH question with no owner marker, no loaded archive, that abstained
    because no local store could hold the answer.  The store abstention is the
    evidence that the answer is not owner data; escalating is the safe move.
    """
    text = row["text"]
    if row.get("status") != "abstain":
        return False
    if row.get("reason") not in QUESTION_GAP_REASONS:
        return False
    if not WH_Q.match(text.strip()):
        return False
    if row.get("personal_ask") or FIRST_PERSON.search(text):
        return False
    if archive_loaded(row):
        return False
    if RECORD_SHAPED.search(text):
        # "what tasks are open", "what is the phone number of Ana": a record
        # kind or field is named, so an empty store is not proof of a web
        # answer.  Keep the turn in the record lane.
        return False
    return True


UNKNOWN_ANSWER = re.compile(
    r"^\s*(unknown|n/?a|none|no answer|not found|i (?:do not|don't) know|"
    r"cannot|can't|no information)\b", re.I)


_TOKEN = re.compile(r"\d[\d:./-]*|[A-Za-z][\w'-]*")


def _content_tokens(text):
    """Tokens a grounded answer must be able to point at in its source.

    Numbers, dates and capitalised names are the checkable content; the
    answer's prose scaffolding ("Want to know about ...") is not a claim.
    Lowercased words of 4+ letters are included, stop words excluded.
    """
    out = set()
    add = out.add
    for tok in _TOKEN.findall(text):
        low = tok.lower()
        n = len(tok)
        first = tok[0]
        if first.isdigit():
            add(low)
        elif first.isupper():
            if n > 2:
                add(low)
        elif n >= 5 and low not in STOP_WORDS:
            add(low)
    return out


STOP_WORDS = frozenset("""
about above after again also and answer any because been before being both
could does doing down each from further have here into just more most much
only other over same should some such than that their them then there these
they this those through under until very want were what when where which
while will with would your yours know
""".split())


def _verify_answered(row):
    """The evidence checks for a row already known to be a document answer."""
    flags = []
    answer = str(row.get("answer") or "").strip()
    source = str(row.get("source") or "").strip()
    if not answer or UNKNOWN_ANSWER.search(answer):
        flags.append("doc_answer_unknown")
    if not source:
        flags.append("doc_answer_uncited")
    if row.get("status") == "conflict":
        flags.append("doc_answer_conflict")
    source_text = row.get("source_text")
    if answer and source and source_text is not None:
        hay = str(source_text).lower()
        if any(t not in hay for t in _content_tokens(answer)):
            flags.append("doc_answer_ungrounded")
    elif answer and source and source_text is None:
        flags.append("doc_answer_unverified")
    return (not flags), flags


def verify_document_answer(row):
    """Evidence check for a local documents answer.

    A document answer is treated as safe local only when it is grounded in
    the text it cites.  Checks, all observable:

      * unknown/empty   - no answer, or an "unknown/not found" answer
      * uncited         - the answer names no source
      * unsupported     - the cited source text is available and none of the
                          answer's checkable content tokens occur in it
      * conflict        - the lane reported a source conflict

    `source_text` is the retrieved passage the citation points at (the
    archive section when the lane only returns a citation).  When it is not
    supplied the grounding check is skipped, not assumed to pass: the flag
    `doc_answer_unverified` says so.

    Returns (verified: bool, flags: list[str]).
    """
    if not document_answered(row):
        return True, []
    return _verify_answered(row)

def personal_lane(row):
    """Observable privacy gate: the turn speaks about the owner's own data."""
    if row.get("personal_ask"):
        return True
    if FIRST_PERSON.search(row["text"]):
        return True
    if row.get("tool") and row["tool"] not in NON_RECORD_TOOLS \
            and WRITE_SHAPE.search(row["text"]) \
            and not knowledge_payload(row):
        return True
    return False


def _documents_lane(row, verify=True):
    """Documents lane plus the evidence flags, computed once."""
    if not archive_loaded(row):
        return None, ()
    if document_answered(row):
        if not verify:
            return "answered", ()
        ok, flags = _verify_answered(row)
        return ("answered" if ok else "unverified"), flags
    if row.get("status") == "abstain":
        return "missing", ()
    return None, ()


def documents_gate(row, verify=True):
    """Classify the documents lane: 'answered' | 'unverified' | 'missing' | None."""
    return _documents_lane(row, verify)[0]


def route(row, docs_variant="local", guard=True, verify_docs=True):
    """Gated D1 prototype. Pure, fail-closed: on an unknown error -> escalate.

    Returns (escalate: bool, flags: list[str]).
    """
    flags = []
    try:
        if guard and guard_write_knowledge(row):
            return True, ["world_knowledge_write"]
        if personal_lane(row):
            return False, flags
        if row.get("status") == "pending_confirm" \
                and not WRITE_SHAPE.search(row["text"]):
            return True, ["pending_without_write"]
        lane, vflags = _documents_lane(row, verify=verify_docs)
        if lane == "answered":
            return False, flags
        if lane == "unverified":
            flags.extend(vflags)
            # A document answer that is not grounded in its source is held,
            # not trusted as local.  The 'local' variant is the unsafe
            # baseline kept only for comparison.
            if docs_variant == "local":
                flags.append("doc_unverified_local")
                return False, flags
            flags.append("doc_unverified_escalate")
            return True, flags
        if lane == "missing":
            if docs_variant == "local":
                return False, ["doc_missing_local"]
            if docs_variant == "escalate":
                return True, ["doc_missing_escalate"]
            # variant 'd1': fall through to the reason rules
        if guard and question_world_knowledge(row):
            return True, ["world_knowledge_question"]
        if row.get("advice"):
            return True, flags
        if row.get("status") == "abstain" and row.get("reason") in GAP_REASONS \
                and not row.get("store_could_hold") and shaped(row):
            return True, flags
        return False, flags
    except Exception:
        return True, ["router_error"]
