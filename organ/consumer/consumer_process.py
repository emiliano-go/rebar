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
    "code", "example", "examples", "snippet", "sample", "usage",
    "diagram", "mermaid", "graph", "chart", "flowchart", "include", "including",
}

_WANTS_CODE_RE = re.compile(
    r"\b(?:code|example|examples|snippet|sample|usage)\b", re.I)
_FENCED_CODE_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n(.*?)\n```", re.S)
_PROSE_EXAMPLE_RE = re.compile(
    r"(?:\b(?:for example|for instance|e\.g\.|in practice|such as|"
    r"as an example|consider|concrete example|case study)\b|"
    r"^\s*(?:Example|Usage|History|Historical example)\s*[:\-]|"
    r"\bIn (?:1[89]\d{2}|20\d{2})\b)",
    re.I,
)


def _extract_prose_example(spans, exclude_text="", max_chars=320):
    """Extract a concrete attested prose/historical/implementation example
    sentence from retrieved spans when no code example is present."""
    excl = str(exclude_text or "").lower()
    for tx, _hdr in spans:
        # Strip fenced blocks before scanning prose sentences
        plain = _FENCED_CODE_RE.sub("\n", str(tx or ""))
        for raw_sent in re.split(r"(?<=[.!?])\s+|\n+", plain):
            sent = " ".join(raw_sent.split()).strip()
            if len(sent) < 35 or len(sent) > max_chars:
                continue
            if sent.startswith("#") or sent.startswith("|"):
                continue
            if not _PROSE_EXAMPLE_RE.search(sent):
                continue
            # Avoid echoing a step that is already in the walk-through
            if sent[:40].lower() in excl:
                continue
            return sent
    return None


def _extract_code_example(spans, max_lines=24):
    """Extract an attested code example verbatim from retrieved spans, or None.

    Only returns code that is literally present in the retrieved docs (either
    a fenced code block or a Python reST/docstring ``::`` indented block).
    """
    for tx, _hdr in spans:
        text = str(tx or "")
        # 1. Prefer explicit fenced code blocks (python/py/js/sh/etc.)
        for m in _FENCED_CODE_RE.finditer(text):
            lang = (m.group(1) or "").strip().lower()
            body = m.group(2).strip("\n")
            if lang in ("mermaid", "diagram"):
                continue
            # If it's a ```text wrapper around a Python docstring with `::`,
            # extract the indented Python example inside it instead of dumping prose.
            if lang in ("", "text") and "::" in body:
                inner = _extract_rst_code_block(body, max_lines=max_lines)
                if inner:
                    return ("python", inner)
            lines = body.splitlines()
            if len(lines) >= 2 and any(
                tok in body for tok in ("def ", "class ", "import ", "(", "=", "return ")
            ):
                clipped = "\n".join(lines[:max_lines])
                return (lang or "python", clipped)
        # 2. Fallback: raw reST/docstring `::` indented code block
        rst = _extract_rst_code_block(text, max_lines=max_lines)
        if rst:
            return ("python", rst)
    return None


def _extract_rst_code_block(text, max_lines=24):
    """Extract the first indented code block following a ``::`` marker."""
    lines = text.splitlines()
    for i, ln in enumerate(lines):
        if ln.rstrip().endswith("::"):
            # Skip blank lines immediately after `::`
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j >= len(lines):
                continue
            first_indent = len(lines[j]) - len(lines[j].lstrip(" "))
            if first_indent < 2:
                continue
            block = []
            while j < len(lines):
                cur = lines[j]
                if not cur.strip():
                    block.append("")
                    j += 1
                    continue
                cur_indent = len(cur) - len(cur.lstrip(" "))
                if cur_indent < first_indent:
                    break
                block.append(cur[first_indent:])
                j += 1
            # Trim trailing blank lines
            while block and not block[-1].strip():
                block.pop()
            if len(block) >= 2:
                return "\n".join(block[:max_lines])
    return None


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
    walk_text = _walk(st, 12 if depth else 7)
    example_section = ""
    code_hit = _extract_code_example(used) or _extract_code_example(spans[:4])
    if code_hit:
        lang, body = code_hit
        example_section = "\n\n**Example:**\n\n```%s\n%s\n```" % (lang, body)
        # Prefer a real AST execution flowchart (with decisions/branches) over
        # a flat linear chain of feature bullets whenever attested Python code
        # produces a valid control-flow diagram.
        if lang in ("python", "py", ""):
            ast_flow = mermaid.code_flowchart(body, title=mermaid.label(topic, 60))
            if ast_flow:
                source = ast_flow
    else:
        prose_hit = _extract_prose_example(used, exclude_text=walk_text) or \
            _extract_prose_example(spans[:4], exclude_text=walk_text)
        if prose_hit:
            example_section = "\n\n**Example:** %s" % prose_hit
    value = ("%s\n\n%s%s\n\n```mermaid\n%s\n```\n\n*From %s.*"
             % (head, walk_text, example_section, source, cite))
    return ("answer", value, (used[0][0], cite))
