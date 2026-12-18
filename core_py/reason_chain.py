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

_FACT_CHAIN_RE = re.compile(
    r"([A-Za-z][\w.-]*(?:\s+[A-Za-z][\w.-]*)?)"
    r"((?:\s*['\u2019]s\s+[A-Za-z][\w-]+)+)")
_FACT_REL_RE = re.compile(r"['\u2019]s\s+([A-Za-z][\w-]+)")

# The words a question puts in front of the entity it asks about. They are
# trimmed from the chain's start ("who is Solar" -> "Solar") because the
# entity is what the fact titles are keyed on, not the question around it.
_CHAIN_STOP = {
    "who", "what", "where", "when", "why", "how", "is", "are", "was",
    "were", "does", "do", "did", "owns", "own", "has", "have", "the", "a",
    "an", "of", "for", "to", "from", "in", "on", "at", "my", "me", "i",
    "you", "we", "they", "tell", "show", "give", "please",
}


def facts_chain(records, text):
    """Walk "X's r1's r2..." over ``records``; None when it is not a chain.

    Two or more relations make it a chain - one relation is the ordinary
    query and is left to the caller's existing path.
    """
    m = _FACT_CHAIN_RE.search(text or "")
    if not m:
        return None
    relations = [r.strip().lower() for r in _FACT_REL_RE.findall(m.group(2))]
    if len(relations) < 2:
        return None
    by_title = {str(r.get("title", "")).strip().lower(): r for r in records}
    words = m.group(1).split()
    while words and words[0].lower() in _CHAIN_STOP:
        words.pop(0)
    if not words:
        return None
    entity = " ".join(words)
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
