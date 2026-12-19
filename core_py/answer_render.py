"""The canonical surface of an answer.

An answer is a phrase, not the page it was printed on.  The consumer's
readers return the value they found together with whatever the surrounding
text carried with it: the paragraph it sat in, a list marker, the question's
own possessive echoed back, a quotation pair, or an annotation the tool layer
appended after the fact.  Whoever consumes the answer - a person, the next
tool, a scorer - wants the value; the rest is presentation.

Every rule here is gold-blind: it says something about answer surfaces in
general ("an answer is not a paragraph", "an annotation is not the answer"),
never about a particular question, dataset, identifier or expected answer.
The functions are idempotent, so a clean answer is returned unchanged.
"""
import re

# A line that starts an annotation rather than the answer.  These are the
# tails this codebase appends AFTER answering: the tool layer's knowledge
# join ("Related from your notes: ..."), the extra citation sentences a
# document answer carries ("- From *file*: ..."), the ask-back suggestion
# ("Want to know about X?") and the explicit refusal to summarise.  They are
# line-anchored so an answer that merely talks about notes is not cut.
_ANNOTATION_LINE = re.compile(
    r"(?m)^[ \t]*(?:"
    r"(?:Related from your notes|From your notes|Your notes)[ \t]*:"
    r"|[-*][ \t]*From[ \t]+\*"
    r"|Want to know about\b"
    r"|\*\(I don['\u2019]t write summaries\b"
    r")")

# "The answer is: X" and "Answer: X" are wrappers around X, not X.
_LEAD = re.compile(
    r"^\s*(?:the answer is\s*[:\uFF1A]?|answer\s*[:\uFF1A])\s*", re.I)

# One list marker in front of the value ("- 25", "3. 25").
_BULLET = re.compile(r"^\s*(?:[-\*\u2022]|\d{1,2}[.)])\s+")

# The question's possessive echoed back into the answer: "my Spanish
# classes" answers a question about Spanish classes.
_POSSESSIVE = re.compile(r"^\s*(?:my|our)\s+", re.I)

# A paragraph that is only a markdown heading or a file label carries no
# answer: "**s000.md**" is where the text came from, not what it says.
_LABEL = re.compile(
    r"^(?:#{1,6}\s+\S.*|\**\s*[\w./-]+\.(?:md|txt|rst|pdf|json|jsonl|csv|"
    r"tsv|xml|html?|docx?)\s*\**\s*:?)$", re.I)

_QUOTE_PAIRS = {"\"": "\"", "'": "'", "\u201c": "\u201d", "\u2018": "\u2019"}

# A markdown escape is the renderer's, not the answer's: "@jessica\_poole"
# names the same account as "@jessica_poole".  Only punctuation is unescaped;
# a backslash before a letter is content (a path, a LaTeX command).
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")

# An answer phrase ends on the thing it answers with, not on the glue that
# introduced the next clause: "70-200mm lens at a" is a value with a
# fragment of a sentence stuck to it.  Function words only, and only at the
# tail, so "Kansas City Masterpiece BBQ" and "2 months" are untouched.
_DANGLING_TAIL = re.compile(
    r"(?:\s+(?:at|on|in|to|for|from|with|by|of|the|a|an|and|or|but|as|"
    r"into|over|under|after|before|when|while|that|which|who|where|"
    r"is|was|were|are|be))+$", re.I)

# A structured answer (a list, a table, an indented field block) is content:
# truncating it to its first paragraph would keep the title and drop every
# row the reader asked for.
_STRUCT_LINE = re.compile(r"^(?:[-*+\u2022]\s|\d{1,2}[.)]\s|\||#{1,6}\s|>\s)")
_INDENT_LINE = re.compile(r"^(?: {2,}|\t)\S")


def _structured(text):
    """True when the text is a multi-line structured answer, not prose."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    marked = sum(1 for ln in lines
                 if _STRUCT_LINE.match(ln) or _INDENT_LINE.match(ln))
    return marked >= 2


def split_annotation(text):
    """(answer, annotation) split at the first annotation line.

    The annotation keeps its leading marker and everything after it; the
    answer is what the reader actually answered.  When there is no
    annotation the whole text is the answer and the annotation is None.
    """
    if not isinstance(text, str):
        return text, None
    m = _ANNOTATION_LINE.search(text)
    if not m:
        return text, None
    answer = text[:m.start()].rstrip()
    annotation = text[m.start():].strip()
    return answer, (annotation or None)


def _first_paragraph(text):
    """The first paragraph that is not just a heading or a file label."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for para in paras:
        if not _LABEL.match(para):
            return para
    return paras[0] if paras else text


def _unquote(text):
    """Drop one matching pair of surrounding quotes, never an inner one."""
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    while len(s) >= 2 and _QUOTE_PAIRS.get(s[0]) == s[-1]:
        s = s[1:-1].strip()
    return s


def canonical_answer(text):
    """The answer surface: value, unit and wording kept; page furniture out.

    Applied in order: annotation tail, first answer paragraph, lead-in,
    list marker, echoed possessive, surrounding quotes.  Numbers, units,
    ranges, currency and the answer's own words are never rewritten.
    """
    if not isinstance(text, str):
        return text
    s = text.strip()
    if not s:
        return text
    s, _annotation = split_annotation(s)
    s = s.strip()
    if not s:
        return ""
    if "```" in s:
        # A fenced block is content, not page furniture: a diagram answer is
        # several lines and must reach the reader exactly as written. Taking
        # its first paragraph would keep the caption and drop the picture.
        return s
    if _structured(s):
        # same rule for a list or an indented field block: every line is
        # part of the answer (a code explanation's body, a call list)
        return s
    s = _first_paragraph(s)
    # The wrappers nest in any order ("- The answer is: my X"), so peel them
    # until the surface stops changing instead of assuming one order.
    for _ in range(4):
        before = s
        s = _unquote(s)
        s = _LEAD.sub("", s)
        s = _BULLET.sub("", s)
        s = _POSSESSIVE.sub("", s)
        if s == before:
            break
    s = " ".join(s.split())
    # The surface is a value, so the renderer's escaping and a dangling
    # fragment of the sentence that carried it are presentation too.
    s = _MD_ESCAPE.sub(r"\1", s)
    trimmed = _DANGLING_TAIL.sub("", s)
    if trimmed and re.search(r"[A-Za-z0-9]", trimmed):
        s = trimmed
    return s


def canonical_result(result):
    """Canonicalise the value of a consumer (status, value, span) result.

    Only a real answer is rendered: an abstention's reason is a sentence to
    the person explaining what is missing, and it is left exactly as the
    reader wrote it.
    """
    if not isinstance(result, tuple) or len(result) < 2:
        return result
    status, value = result[0], result[1]
    if status in ("answer", "conflict") and isinstance(value, str) and value:
        value = canonical_answer(value)
    return (status, value) + tuple(result[2:])
