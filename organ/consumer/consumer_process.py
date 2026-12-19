"""Process explanations: how something works, as steps and a diagram.

The consumer answers "what is X" from the section that defines X. A question
that asks HOW X works wants a different shape: the ordered steps, the
messages between parts, the states a thing moves through, or the dated events
of a process. This handler reads the retrieved spans for that structure and
answers with a short prose walk-through plus a Mermaid diagram of it.

It is deliberately conservative:

- only an explanation-shaped question reaches it (``qtype`` -> ``process``),
- the topic must be attested in the spans it retrieved,
- at least three items (two dated events) must be found, or it returns None
  and the ordinary what-is path answers - a simple definition never gets a
  forced picture,
- every diagram is validated before it is shown, and a failed one is dropped
  rather than shipped broken.

The diagram source is the archive's own sentences, capped and labelled; the
handler never adds a step the spans do not state.
"""
import re

try:
    from .consumer_text import *  # noqa: F401,F403,F405
except ImportError:  # loaded flat (script/test path inserts)
    from consumer_text import *  # noqa: F401,F403,F405

try:
    from core_py import mermaid
except ImportError:  # a flat checkout that put core_py on the path
    import mermaid

# The request frame around the subject: these words name the explanation, not
# the thing being explained.
_STOP = {
    "how", "does", "do", "did", "is", "are", "was", "were", "work", "works",
    "working", "happen", "happens", "process", "steps", "step", "by", "walk",
    "me", "through", "explain", "describe", "the", "a", "an", "of", "for",
    "it", "this", "that", "in", "on", "to", "from", "with", "and", "or",
    "during", "after", "before", "when", "what", "please", "tell", "about",
    "give", "show", "detail", "details", "overview", "flow",
    "sequence", "stages", "stage", "exactly", "actually",
}


def topic_of(q):
    """The subject of an explanation question, without its request frame."""
    words = re.findall(r"[a-z][\w-]+", str(q or "").lower())
    kept = [w for w in words if w not in _STOP]
    return " ".join(kept)


def _enough(st):
    need = 2 if st.get("kind") == "timeline" else 3
    return bool(st.get("kind")) and len(st.get("items") or []) >= need


def _pick(spans, q):
    """The first span that attests a diagram shape; else the joined top spans.

    One span at a time keeps the text's own order: concatenating ranked spans
    before extracting would interleave two documents and number their steps
    as one sequence that nobody wrote.
    """
    for tx, hdr in spans[:6]:
        st = mermaid.structure(tx, q)
        if _enough(st):
            return st, [(tx, hdr)]
    joined = "\n".join(tx for tx, _h in spans[:3])
    st = mermaid.structure(joined, q)
    if _enough(st):
        return st, spans[:3]
    return None, []


def _walk(st, limit=7):
    """The prose half: the same structure as short, readable lines."""
    it = st.get("items") or []
    kind = st.get("kind")
    lines = []
    for i, item in enumerate(it[:limit]):
        if kind == "flowchart":
            lines.append("%d. %s" % (i + 1, item["text"]))
        elif kind == "sequence":
            lines.append("- **%s** -> **%s**: %s"
                         % (item["from"], item["to"], item["msg"]))
        elif kind == "state":
            edge = "**%s** -> **%s**" % (item["from"], item["to"])
            if item.get("event"):
                edge += " (%s)" % item["event"]
            lines.append("- " + edge)
        else:
            lines.append("- %s: %s" % (item["when"], item["text"]))
    if len(it) > limit:
        lines.append("- ...and %d more" % (len(it) - limit))
    return "\n".join(lines)


def process_answer(q, L, ctx, depth=False):
    """Explain how the subject works, with a diagram when structure attests.

    Returns the consumer triple (status, value, span) or None to fall through
    to the ordinary definition path.
    """
    topic = topic_of(q)
    if not topic:
        return None
    spans = ranked_spans(topic, L, ctx, k=12)
    if not spans:
        return None
    stems = {stem5(w) for w in topic.split()}
    if stems:
        spans = [(tx, hdr) for tx, hdr in spans if anchor_positions(tx, stems)]
    if not spans:
        return None
    st, used = _pick(spans, q)
    if st is None:
        return None
    source = mermaid.build(st, title=mermaid.label(topic, 60))
    check = mermaid.validate(source)
    if not check["ok"]:
        return None
    names = []
    for _tx, hdr in used:
        if hdr and hdr not in names:
            names.append(hdr)
    cite = ", ".join(names[:4]) or "the archive"
    head = {
        "flowchart": "**%s** - %d steps:",
        "sequence": "**%s** - %d messages:",
        "state": "**%s** - %d state changes:",
        "timeline": "**%s** - %d dated events:",
    }[st["kind"]] % (mermaid.label(topic, 60), len(st["items"]))
    value = ("%s\n\n%s\n\n```mermaid\n%s\n```\n\n*From %s.*"
             % (head, _walk(st, 12 if depth else 7), source, cite))
    return ("answer", value, (used[0][0], cite))
