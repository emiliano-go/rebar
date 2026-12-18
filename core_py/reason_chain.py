"""Bounded relation chains over the facts store.

A possessive chain ("Solar's provider's provider") is several reads, not one:
the flat query matcher only ever sees the first record, because that is the
record sharing words with the question, and returns it as if it were the end
of the chain. This module walks the chain hop by hop instead.

The walk is deliberately small and bounded:

- every hop is a record titled "<entity>'s <relation>"; its value is the next
  entity, so a hop is verified by the record itself, never inferred;
- a hop that does not resolve stops the walk and says which hop it was - an
  earlier hop is never returned as if it answered the whole chain;
- at most MAX_FACT_HOPS hops, because a taught fact graph is shallow and a
  cyclic one would otherwise never end.

The result is a plain dict so both the engine (core_py) and the tool server
(rebar-mcp, tools/routines.py) can read it without importing each other's
classes:

    {"mode": "act" | "none", "records": [...], "started": bool,
     "steps": ["Solar provider -> Solaris LTD", ...]}

``mode`` is "act" when the whole chain resolved (``records`` is the terminal
hop), "none" when it stopped (``started`` says whether any hop resolved, so a
caller can tell "this was a chain over my facts that I could not finish" from
"this was not a chain at all"). ``steps`` is the rationale: every hop read,
in order, for an answer that can show its work.
"""
import re

# Four hops: a chain the owner taught in one conversation is shallow, and the
# cap is what makes a cyclic graph terminate instead of reasoning forever.
MAX_FACT_HOPS = 4

# A token is bounded. These patterns run over whatever a person pasted, and
# an unbounded \w* before a required " of " backtracks over every split of a
# long unbroken word: a 20 KB token took over twenty seconds. A relation or
# entity name is a few words, never thousands of characters.
_TOKEN = r"[A-Za-z][\w.-]{0,63}"
_FACT_CHAIN_RE = re.compile(
    r"(%s(?:\s+%s)?)"
    r"((?:\s*['\u2019]s\s+[A-Za-z][\w-]{0,63})+)"
    % (_TOKEN, _TOKEN))
_FACT_REL_RE = re.compile(r"['\u2019]s\s+([A-Za-z][\w-]{0,63})")

# The same chain written with "of" instead of a possessive: "the provider of
# the provider of Solar" is "Solar's provider's provider" read from the
# outside in. The relations are collected left to right and walked in
# reverse, because the entity at the end is where the first hop starts.
_OF_CHAIN_RE = re.compile(
    r"((?:(?:the\s+)?[A-Za-z][\w-]{0,63}\s+of\s+)+)"
    r"(%s(?:\s+%s)*)" % (_TOKEN, _TOKEN), re.I)
_OF_REL_RE = re.compile(r"([A-Za-z][\w-]{0,63})\s+of\b", re.I)

# The words a question puts in front of the entity it asks about. They are
# trimmed from the chain's start ("who is Solar" -> "Solar") because the
# entity is what the fact titles are keyed on, not the question around it.
_CHAIN_STOP = {
    "who", "what", "where", "when", "why", "how", "is", "are", "was",
    "were", "does", "do", "did", "owns", "own", "has", "have", "the", "a",
    "an", "of", "for", "to", "from", "in", "on", "at", "my", "me", "i",
    "you", "we", "they", "tell", "show", "give", "please",
}


def _walk(records, entity, relations):
    """Follow ``relations`` from ``entity``; the shared half of both forms."""
    by_title = {str(r.get("title", "")).strip().lower(): r for r in records}
    steps, hits = [], []
    for rel in relations[:MAX_FACT_HOPS]:
        key = ("%s's %s" % (entity, rel)).lower()
        rec = by_title.get(key)
        if rec is None:
            return {"mode": "none", "records": [], "started": bool(hits),
                    "steps": steps + ["no fact for %r" % key]}
        owner = entity
        entity = str(rec.get("value", ""))
        hits.append(rec)
        steps.append("%s %s -> %s" % (owner, rel, entity))
    return {"mode": "act", "records": [hits[-1]], "started": True,
            "steps": steps}


def _entity(words):
    """The entity a chain starts from, without the question around it."""
    words = list(words)
    while words and words[0].lower() in _CHAIN_STOP:
        words.pop(0)
    return " ".join(words).strip(" .,!?;:")


def facts_chain(records, text):
    """Walk "X's r1's r2..." (or "r2 of r1 of X") over ``records``.

    Returns None when it is not a chain. Two or more relations make it a
    chain - one relation is the ordinary query and is left to the caller's
    existing path.

    The "of" form is only claimed when its first hop resolves, because
    "the average of the sum of 4 and 5" has the shape of a chain but is an
    arithmetic request, and returning a stopped chain for it would take the
    question away from the calculator. A possessive chain that starts and
    cannot finish still reports the stop: that shape names facts, and an
    earlier hop must not be returned as if it answered the whole chain.
    """
    text = text or ""
    m = _FACT_CHAIN_RE.search(text)
    if m:
        relations = [r.strip().lower() for r in _FACT_REL_RE.findall(m.group(2))]
        if len(relations) >= 2:
            entity = _entity(m.group(1).split())
            if entity:
                return _walk(records, entity, relations)
    m = _OF_CHAIN_RE.search(text)
    if m:
        relations = [r.lower() for r in _OF_REL_RE.findall(m.group(1))]
        if len(relations) >= 2:
            entity = _entity(m.group(2).split())
            if entity:
                walked = _walk(records, entity, list(reversed(relations)))
                if walked["started"]:
                    return walked
    return None
