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

The card layer at the end of the file turns a copy-first answer into a
scannable Markdown card (lead, details, sources, next chips) and detects the
requests a deterministic path cannot finish. Its client contract is:

* ``kind: "next"`` is a contextual follow-up; the client sends ``send`` after
  a click, like a typed message.
* ``kind: "handoff"`` is an *offer*, never an automatic call. ``send`` and
  ``prompt`` are the same bounded text - the person's question plus the
  selected evidence - and the client sends it only after the person presses
  the chip, as an ordinary visible message (not a hidden gate answer).
  ``detail`` is the copy to show beside the chip.
* Nothing in this module executes an offer: a chip is data until the person
  acts on it.
"""
import os
import re
from dataclasses import dataclass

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


# ------------------------------------------------------------------ cards
#
# A copy-first answer is evidence with a shape: a lead that states the value,
# the details that support it, the sources it was copied from, and what the
# person can do next.  The functions below build that shape and print it as
# Markdown.  They never write a fact the caller did not pass in - the lead is
# the answer's own first block, every detail is a block of the answer, and a
# source is a reference that already occurred in the result or the text.

MAX_CARD_SOURCES = 6
MAX_CARD_DETAILS = 8
MAX_CARD_NEXT = 2
MAX_HANDOFF_PROMPT = 4000
MAX_HANDOFF_EVIDENCE = 5

# The archive stores a turn with the machinery that stored it around it.  A
# markdown role header ("## 04 User (2023/04/10 ...)"), a citation tail
# ("From: s000.md > Session ..."), a session stamp and a leaked trace fence
# are all envelope, not answer.
_SESSION_HEADER = re.compile(
    r"(?m)^[ \t]*#{1,6}[ \t]*(?:\d+[ \t]*)?"
    r"(?:User|Assistant|Human|System)[ \t]*(?:\([^)\n]*\))?[ \t]*:?[ \t]*$",
    re.I)
_FROM_MARK = re.compile(r"\s+From:[ \t]*(\S+\.md)[ \t]*>[ \t]*([^\n]*)",
                        re.I)
_ANNOT_SOURCE = re.compile(r"From[ \t]+\*([^*\n]+)\*[ \t]*:?[ \t]*([^\n]*)",
                           re.I)
_SESSION_STAMP = re.compile(r"[ \t]*\[rebar-session:[^\]]*\][ \t]*", re.I)
_TRACE_FENCE = re.compile(r"\n*```rebar-trace\b.*?```[ \t]*", re.S)
_SCAFFOLD_TAIL = re.compile(r"\n*---[ \t]*trace:.*$", re.S | re.I)

_URL = re.compile(r"https?://[^\s<>)\]\"']+")
_MD_LINK = re.compile(r"\[([^\]\n]+)\]\((<?[^)\s>]+(?:[^)]*)?)\)")
_FILE_REF = re.compile(
    r"(?<![\w./-])([\w./-]+\.(?:py|md|txt|rst|json|jsonl|csv|tsv|xml|html?|"
    r"ya?ml|toml|ini|cfg|rs|go|js|jsx|ts|tsx|sh|bash|zsh|sql|pdf|docx?|"
    r"xlsx?|pptx?|c|h|cpp|hpp|java|rb|php|swift|kt|kts|patch|diff))"
    r"(?![\w])(?::L?(\d+)(?:-L?(\d+))?)?", re.I)


def _blocks(text):
    """Paragraph blocks of a Markdown answer, a fenced block kept whole."""
    out, cur, fenced = [], [], False
    for line in str(text or "").splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        if not fenced and not line.strip():
            if cur:
                out.append("\n".join(cur).strip())
                cur = []
            continue
        cur.append(line)
    if cur:
        out.append("\n".join(cur).strip())
    return [block for block in out if block]


_CARD_MARK = re.compile(r"(?m)^\*\*(?:Details|Sources)\*\*[ \t]*$|"
                        r"^\*\*Next:\*\*[ \t]")


def _already_card(text):
    """True when the text already carries a card's own section labels.

    Re-rendering a rendered card would nest the sections inside their own
    Details block; the guard keeps :func:`answer_card` idempotent.
    """
    return len(_CARD_MARK.findall(str(text or ""))) >= 2


def strip_internal_wrappers(text):
    """The answer without the archive's envelope around it.

    Removed: a markdown role header, a ``From: file > session`` citation
    tail, a trailing session stamp, a leaked trace fence and a ``--- trace:``
    scaffold tail.  The provenance a ``From:`` tail carried is not lost - a
    caller that wants it reads :func:`sources_from_text` on the original
    text, and the card builder does exactly that before stripping.
    Idempotent, and a clean answer is returned unchanged.
    """
    if not isinstance(text, str) or not text:
        return text
    s = _TRACE_FENCE.sub("\n", text)
    s = _SCAFFOLD_TAIL.sub("", s)
    s = _SESSION_STAMP.sub("", s)
    s = _FROM_MARK.sub("", s)
    s = _SESSION_HEADER.sub("", s)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s


@dataclass(frozen=True)
class Source:
    """One place an answer was copied from, with the exact location."""

    label: str
    ref: str = ""
    line: int | None = None
    end_line: int | None = None
    kind: str = "file"          # file | web | notes | record
    detail: str = ""

    def target(self):
        """The link target: the URL, or a file path with a line anchor."""
        if not self.ref:
            return ""
        if self.kind == "web":
            return self.ref
        if self.line:
            anchor = "#L%d" % self.line
            if self.end_line and self.end_line != self.line:
                anchor += "-L%d" % self.end_line
            return self.ref + anchor
        return self.ref

    def markdown(self):
        """This source as one scannable line, never inventing a location."""
        label = self.label or self.ref
        if self.line:
            # drop an existing line suffix, not the first colon: a Windows
            # path or a URL's port is part of the location
            label = re.sub(r":L?\d+(?:-L?\d+)?$", "", label)
            label = "%s:%d" % (label, self.line)
            if self.end_line and self.end_line != self.line:
                label += "-%d" % self.end_line
        target = self.target()
        detail = (" - " + self.detail) if self.detail else ""
        if not target:
            return "`%s`%s" % (label, detail)
        if " > " in target:
            # Breadcrumb target ("file.md > section"): keep the full label,
            # link to the clean file path so `>` never breaks CommonMark `<...>`.
            target = target.split(" > ", 1)[0].strip()
        if "<" in target or ">" in target:
            target = target.replace("<", "%3C").replace(">", "%3E")
        if re.search(r"[\s()]", target):
            target = "<%s>" % target
        return "[%s](%s)%s" % (label, target, detail)


@dataclass(frozen=True)
class Chip:
    """One follow-up a person can send. A chip is an offer, never a call."""

    label: str
    send: str
    kind: str = "next"          # next | handoff
    detail: str = ""


@dataclass(frozen=True)
class AnswerCard:
    """A copy-first answer, laid out for a glance rather than a read."""

    lead: str
    details: tuple = ()
    sources: tuple = ()
    next: tuple = ()
    status: str = "answer"
    reason: str = ""


def _lines_of(ref, line=None, end_line=None):
    """(path, line, end_line) from a reference that may carry its own anchor."""
    m = re.search(r"#L(\d+)(?:-L?(\d+))?$", ref or "")
    if m:
        return ref[:m.start()], int(m.group(1)), (
            int(m.group(2)) if m.group(2) else None)
    return ref, line, end_line


def _kind_of(ref):
    if re.match(r"^https?://", ref or "", re.I):
        return "web"
    if re.match(r"^(?:totem|notes?|memory):", ref or "", re.I):
        return "notes"
    if re.search(r"\.[A-Za-z0-9]{1,8}$", ref or "") or "/" in (ref or ""):
        return "file"
    return "record"


def source_from(ref, label="", line=None, end_line=None, detail=""):
    """A Source from one reference, or None when there is no reference."""
    text = str(ref or "").strip()
    if not text:
        return None
    path, line, end_line = _lines_of(text, line, end_line)
    kind = _kind_of(path)
    if kind == "web" and not label:
        label = re.sub(r"^https?://(?:www\.)?", "", path).split("/")[0]
    return Source(label=str(label or path), ref=path,
                  line=line, end_line=end_line, kind=kind,
                  detail=str(detail or ""))


def _source_from_item(item):
    if isinstance(item, Source):
        return item
    if isinstance(item, str):
        return source_from(item)
    if not isinstance(item, dict):
        return None
    ref = (item.get("path") or item.get("url") or item.get("source")
           or item.get("href") or item.get("ref") or "")
    label = (item.get("label") or item.get("title") or item.get("name")
             or "")
    line = item.get("line") or item.get("start_line")
    end_line = item.get("end_line")
    detail = item.get("detail") or item.get("tool") or ""
    return source_from(ref, label=label, line=line, end_line=end_line,
                       detail=detail)


def _dedupe(sources):
    out, seen = [], set()
    for src in sources:
        if src is None:
            continue
        key = (src.ref, src.line, src.end_line)
        if key in seen:
            continue
        seen.add(key)
        out.append(src)
    return tuple(out)


def sources_from_result(result):
    """Every source a handler result already carries, in its own order."""
    if not isinstance(result, dict):
        return ()
    items = []
    # Only fields that name a place. A computed value ("result": "4") or a
    # record's own fields are the answer's content, not its provenance; a
    # record that does carry a source already sends it through evidence.
    for key in ("evidence", "sources", "source", "files", "hits"):
        value = result.get(key)
        if isinstance(value, (list, tuple)):
            items.extend(value)
        elif value:
            items.append(value)
    single = result.get("file")
    if single:
        items.append({"path": single, "label": single,
                      "line": result.get("start_line"),
                      "end_line": result.get("end_line")})
    return _dedupe(_source_from_item(item) for item in items)[:MAX_CARD_SOURCES]


def sources_from_text(text):
    """References that occur in the answer text itself.

    The ``From: file > session`` tail is read here *before* it is stripped:
    the file is provenance and stays a source even though the envelope around
    it does not belong in the answer. Markdown links, bare URLs and
    ``file.py:12-18`` references are the other places an answer cites.
    """
    if not isinstance(text, str) or not text:
        return ()
    found = []
    for m in _FROM_MARK.finditer(text):
        found.append(source_from(m.group(1), label=m.group(1),
                                 detail=m.group(2).strip()))
    for m in _ANNOT_SOURCE.finditer(text):
        found.append(source_from(m.group(1), label=m.group(1),
                                 detail=m.group(2).strip()))
    for m in _MD_LINK.finditer(text):
        target = m.group(2).strip("<>")
        if target.startswith(("http://", "https://")):
            found.append(source_from(target, label=m.group(1)))
    url_spans = []
    for m in _URL.finditer(text):
        url = m.group(0).rstrip(".,;:")
        url_spans.append((m.start(), m.end()))
        found.append(source_from(url))
    for m in _FILE_REF.finditer(text):
        path, line, end = m.group(1), m.group(2), m.group(3)
        if any(m.start() < e and s < m.end() for s, e in url_spans):
            # a file-looking suffix inside a URL (.com read as .c) is the
            # URL's, not a citation of a local file
            continue
        # A bare file name in prose is a mention, not a citation; a path
        # with a directory or a line number is a place to open.
        if "/" not in path and line is None:
            continue
        found.append(source_from(path, line=int(line) if line else None,
                                 end_line=int(end) if end else None))
    return _dedupe(found)[:MAX_CARD_SOURCES]


def next_chips(context=(), limit=MAX_CARD_NEXT):
    """Contextual follow-up chips from ``offers.py``'s vocabulary."""
    try:
        from core_py.offers import next_offers
    except ImportError:                    # imported as a top-level module
        from offers import next_offers
    out = []
    for entry in next_offers(context, limit=limit):
        label = str(entry.get("label") or entry.get("send") or "")
        send = str(entry.get("send") or "")
        kind = str(entry.get("kind") or "next")
        if not label or (not send and kind != "handoff"):
            continue
        out.append(Chip(label=label, send=send, kind=kind,
                        detail=str(entry.get("detail") or "")))
    return tuple(out[:limit])


# A request that asks for explanation, comparison or invention is the kind a
# copy-first engine can only partly serve: it can show the evidence, but the
# connecting prose is generative.  The words are intents, never topics, so
# the rule holds for any subject.
_GENERATIVE_ASK = re.compile(
    r"\b(?:explain|why|how (?:does|do|did|would|can)|compare|contrast|"
    r"summari[sz]e|rewrite|rephrase|draft|write|compose|brainstorm|imagine|"
    r"invent|suggest|recommend|eli5|in simple terms|plain english|"
    r"help me understand|what does .{0,40} mean|tell me a (?:joke|story|"
    r"poem)|joke|story|poem)\b", re.I)

# Reasons that are a dead end for the deterministic path: there is no tool,
# no record, no value, or more than one reading.  Each is exactly the case a
# person would otherwise have to retype somewhere else.
_HANDOFF_REASONS = frozenset({
    "no_tool", "no_record", "no_value", "tool_ambiguous", "off_domain",
    "web_failed", "no_subject", "comparison", "no_field",
    "archive_unavailable",
})


def wants_generative(question):
    """Whether the request itself asks for generative prose or invention."""
    return bool(_GENERATIVE_ASK.search(str(question or "")))


def needs_handoff(result=None, text="", question=""):
    """Whether the evidence path is insufficient and a model handoff helps.

    This is a *detection*, not a call: nothing here invokes a model.  The
    caller renders the returned offer as a chip and the person decides.
    """
    r = result if isinstance(result, dict) else {}
    q = str(question or r.get("ask") or "")
    status = str(r.get("status") or "")
    reason = str(r.get("reason") or "")
    if status == "abstain":
        return reason in _HANDOFF_REASONS or wants_generative(q)
    if wants_generative(q) and not sources_from_result(r):
        return True
    # An answer with no evidence behind it, to a question that asks for an
    # explanation, is a paraphrase of the model's own words: hand off.
    if (wants_generative(q) and isinstance(text, str)
            and not sources_from_text(text)):
        return True
    return False


def _evidence_line(item, index):
    """One numbered evidence line: label, exact reference, verbatim excerpt."""
    if isinstance(item, Source):
        label, ref, excerpt, lines = item.label, item.ref, "", item.line
    elif isinstance(item, dict):
        label = str(item.get("label") or item.get("title") or "evidence")
        ref = str(item.get("path") or item.get("url") or item.get("ref")
                  or item.get("source") or "")
        excerpt = str(item.get("excerpt") or item.get("text") or "")
        lines = item.get("line")
    else:
        label, ref, excerpt, lines = "evidence", "", str(item), None
    if lines:
        ref = "%s:%s" % (ref, lines) if ref else "line %s" % lines
    head = "%d. %s" % (index, label)
    if ref and ref != label:
        head += " (%s)" % ref
    if excerpt:
        head += ': "%s"' % " ".join(excerpt.split())[:400]
    return head


def handoff_prompt(question, evidence=(), answer="", reason=""):
    """The prompt a 1-click handoff would send, with the evidence selected.

    It carries the person's own question, the evidence already retrieved
    (verbatim, with its references) and whatever the local path managed to
    answer.  It asks the model to say what is missing rather than fill it in,
    which keeps a handoff from turning an abstention into a fabrication.
    """
    q = " ".join(str(question or "").split())
    lines = []
    for item in list(evidence or ())[:MAX_HANDOFF_EVIDENCE]:
        lines.append(_evidence_line(item, len(lines) + 1))
    said = " ".join(str(answer or "").split())
    if not q and not lines and not said:
        return ""
    parts = [
        "Explain this using the evidence below. If the evidence is not "
        "enough, say what is missing instead of guessing.",
        "",
        "Question: %s" % (q or "(asked in the conversation above)"),
    ]
    if reason:
        parts += ["", "Why the local engine stopped: %s" % reason]
    if said:
        parts += ["", "What I could find locally: %s" % said[:600]]
    if lines:
        parts += ["", "Evidence:"] + lines
    prompt = "\n".join(parts).strip()
    return prompt[:MAX_HANDOFF_PROMPT]


def handoff_chip(question, evidence=(), answer="", reason="",
                 label="Explain with a model"):
    """The explicit handoff offer, or None when there is nothing to send."""
    prompt = handoff_prompt(question, evidence, answer, reason)
    if not prompt:
        return None
    return Chip(
        label=label, send=prompt, kind="handoff",
        detail="Sends your question and evidence to a model — "
               "nothing runs until you click.")


def _context(result, question, sources):
    tags = []
    r = result if isinstance(result, dict) else {}
    status = str(r.get("status") or "")
    reason = str(r.get("reason") or "")
    tool = str(r.get("tool") or "")
    if status == "abstain":
        tags.append("abstain")
    if reason:
        tags.append(reason)
    if tool:
        tags.append(tool)
    if tool in ("code", "rebar-code"):
        tags.append("code")
    if tool in ("docs", "documents"):
        tags.append("docs")
    if tool == "web":
        tags.append("web")
        if r.get("hits") or r.get("results"):
            tags.append("web_results")
    if sources:
        tags.append("has_sources")
    if wants_generative(question):
        tags.append("generative")
    return tags


def build_card(text, result=None, question="", arrange=True):
    """The card for one answer, or None when the answer is already one line.

    A card is only built when there is something to arrange: an abstention
    (which gets recovery chips), a multi-block answer, or a source.  A short
    answer with no provenance is returned as it is - wrapping it would add
    headings without adding information.
    """
    r = result if isinstance(result, dict) else {}
    raw = strip_internal_wrappers(text)
    if not isinstance(raw, str) or not raw.strip():
        return None
    if r.get("tool") == "help" and r.get("action") == "card":
        # help is a few plain paragraphs; splitting them into Details bullets
        # is the card's job for lists of facts, not for prose
        return None
    if _already_card(raw):
        return None
    status = str(r.get("status") or "answer")
    reason = str(r.get("reason") or "")
    q = str(question or r.get("ask") or "")
    sources = _dedupe(sources_from_result(r) + sources_from_text(text))
    if status == "abstain":
        # A path mentioned inside a reason is not where the answer came
        # from - only the result's own evidence is a source of a refusal.
        sources = _dedupe(sources_from_result(r))

    chips = list(next_chips(_context(r, q, sources)))
    handoff = None
    if needs_handoff(r, text=raw, question=q):
        evidence = list(sources)
        for item in (r.get("evidence") or [])[:MAX_HANDOFF_EVIDENCE]:
            if isinstance(item, dict) and item not in evidence:
                evidence.append(item)
        handoff = handoff_chip(q, evidence, answer=raw, reason=reason)
    if handoff is not None:
        # One contextual chip, then the handoff: the offer to bring in a
        # model is the point of the card, so a second follow-up never
        # crowds it out.
        chips = [c for c in chips if c.kind != "handoff"][:MAX_CARD_NEXT - 1]
        chips.append(handoff)
    else:
        chips = chips[:MAX_CARD_NEXT]

    if not arrange:
        # A composed reply already has its shape (lead, evidence, closing):
        # it stays whole, and only the sources it does not show are added.
        card = AnswerCard(lead=raw, sources=tuple(
            src for src in sources if not src.ref or src.ref not in raw),
            next=tuple(chips), status=status, reason=reason)
    elif status == "abstain":
        # The reason is written by the reader that refused: it is kept
        # verbatim, including its recovery advice, and never re-worded.
        card = AnswerCard(lead=raw, sources=sources, next=tuple(chips),
                          status="abstain", reason=reason)
    else:
        blocks = _blocks(raw)
        lead = blocks[0] if blocks else raw
        if "\n" not in lead and "```" not in lead:
            lead = canonical_answer(lead)
        # display math (the formula under a total) is the answer's own body,
        # so it stays with the lead in order rather than becoming a bullet
        # under Details, where a formula is no longer a display formula
        math = [b for b in blocks[1:] if b.lstrip().startswith("$$")]
        if math:
            lead = "\n\n".join([lead] + math)
        details = tuple(b for b in blocks[1:] if b and b != lead
                        and not b.lstrip().startswith("$$"))
        details = details[:MAX_CARD_DETAILS]
        if not details and not sources and not chips:
            return None
        card = AnswerCard(lead=lead, details=details, sources=sources,
                          next=tuple(chips), status=status, reason=reason)
    return card


def _plain_line(block):
    first = block.lstrip().splitlines()[0] if block.strip() else ""
    return ("\n" not in block.strip()
            and not re.match(r"^(?:[-*+\u2022]|\d{1,2}[.)]\s|\||#{1,6}\s|>|"
                             r"```| {2,}\S|\t)", first))


def render_card(card):
    """A card as scannable Markdown: lead, details, sources, next chips."""
    if not isinstance(card, AnswerCard):
        return card
    out = [card.lead.strip()]
    if card.details:
        out.append("**Details**")
        for block in card.details:
            text = block.strip()
            if not text:
                continue
            out.append(("- " + text) if _plain_line(text) else text)
    if card.sources:
        out.append("**Sources**")
        for src in card.sources:
            out.append("- " + src.markdown())
    if card.next and os.environ.get("REBAR_CARD_TEXT_CHIPS", "").strip().lower() in ("1", "true", "yes", "on"):
        out.append("**Next:** " + " \u00b7 ".join(
            "`%s`" % chip.label for chip in card.next))
    return "\n\n".join(out).strip()


def answer_card(text, result=None, question=""):
    """The card Markdown for an answer, or the answer unchanged."""
    card = build_card(text, result, question)
    return render_card(card) if card is not None else text


def card_affordances(card):
    """The card's chips as client affordances (the ``ui`` contract).

    ``kind`` is ``next`` for a contextual follow-up and ``handoff`` for the
    1-click generative handoff; every item carries the exact ``send`` text,
    and a handoff also carries the same text as ``prompt`` plus its
    ``detail`` so a client can preview it before sending.  Nothing here is
    executed by the engine: the client sends it only after a click.
    """
    if not isinstance(card, AnswerCard):
        return []
    out = []
    for chip in card.next:
        item = {"kind": chip.kind, "label": chip.label, "send": chip.send}
        if chip.detail:
            item["detail"] = chip.detail
        if chip.kind == "handoff":
            item["prompt"] = chip.send
        out.append(item)
    return out
