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

WRITE_SHAPE = re.compile(
    r"\b(add|create|remember|log|schedule|mark|remove|delete|update|set|note|"
    r"save|book|put|track|record)\b", re.I)
CODE_MARK = re.compile(r"\b(function|regex|code|python|sql|class|bug|stack trace|"
                       r"implementation|algorithm|quicksort)\b", re.I)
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

GAP_REASONS = ("no_tool", "unsupported")
QUESTION_GAP_REASONS = ("nonexistent", "unsupported", "unsupported_field",
                        "no_value", "no_tool", "no_record")
NON_RECORD_TOOLS = ("calculator", "plan", "docs")


def shaped(row):
    text = row["text"]
    if row.get("personal_ask"):
        return False
    if len(text.encode("utf-8")) > 120:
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
    if not WH_Q.match(text.strip()):
        return False
    if row.get("personal_ask") or FIRST_PERSON.search(text):
        return False
    if archive_loaded(row):
        return False
    if row.get("status") != "abstain":
        return False
    return row.get("reason") in QUESTION_GAP_REASONS


def personal_lane(row):
    """Observable privacy gate: the turn speaks about the owner's own data."""
    if row.get("personal_ask"):
        return True
    if FIRST_PERSON.search(row["text"]):
        return True
    if WRITE_SHAPE.search(row["text"]) and row.get("tool") \
            and row["tool"] not in NON_RECORD_TOOLS \
            and not knowledge_payload(row):
        return True
    return False


def documents_gate(row):
    """Classify the documents lane: 'answered' | 'missing' | None."""
    if not archive_loaded(row):
        return None
    if document_answered(row):
        return "answered"
    if row.get("status") == "abstain":
        return "missing"
    return None


def route(row, docs_variant="local", guard=True):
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
        lane = documents_gate(row)
        if lane == "answered":
            return False, flags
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
