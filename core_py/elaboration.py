"""Elaboration intents: a follow-up that continues the previous answer.

Recognition is by SHAPE, not by a list of whole sentences. A turn is an
elaboration request when it is nothing but a request frame around one of
three heads:

  depth     a comparative or depth qualifier with an explanation noun
            ("more in depth explanation", "expand", "go on")
  simplify  a plainness qualifier with an explanation noun
            ("easier explanation", "in simple terms", "ELI5")
  example   an example noun asked for ("give me an example", "for example")

Everything outside the matched shape and the request frame must be empty:
"give me an example" continues the last answer, while "give me an example of
a shopping list" names a subject and stays a record query. The words that
make up the shapes live in ``core_py/offer_vocabulary.json`` under
``elaboration`` - the same tool-owned artifact the offer buttons read - so a
new synonym is a data edit and never a word list in this module.

Composition is bound to the previous turn: the last answer's cited material
(the docs source, the web hits, the record rows) is what gets expanded,
simplified or illustrated. The elaboration phrase itself is never handed to
a search.
"""
import json
import os
import re

from core_py.voice import choose as _voice_choose

_ARTIFACT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "offer_vocabulary.json")
_ENV_PATH = "REBAR_ELABORATION_VOCAB"
_CACHE = {}

KINDS = ("depth", "simplify", "example")

#: A follow-up about provenance rather than content: "where did you get
#: that", "source?", "which file". It is read by the same bareness rule as
#: the elaboration kinds, but it is answered with the citation, not with
#: more prose.
PROVENANCE = "provenance"

#: Every bank the classifier reads. A missing bank is a broken artifact, not
#: an empty one: an empty bank would silently turn every follow-up into a
#: near-miss, so the load fails loudly instead.
_BANKS = ("abbreviations", "plain_markers", "five_markers",
          "explanation_nouns", "example_nouns", "depth_qualifiers",
          "simplify_qualifiers", "depth_verbs", "simplify_verbs",
          "repeat_markers", "provenance", "filler")


def _path(path=None):
    return path or os.environ.get(_ENV_PATH) or _ARTIFACT


def load(path=None):
    """The elaboration vocabulary, read from the shared artifact."""
    p = _path(path)
    if p not in _CACHE:
        with open(p, encoding="utf-8") as fh:
            data = json.load(fh).get("elaboration") or {}
        missing = [k for k in _BANKS if not isinstance(data.get(k), list)]
        if missing:
            raise RuntimeError(
                "elaboration vocabulary %s is missing %s; add them to "
                "core_py/offer_vocabulary.json" % (p, ", ".join(missing)))
        _CACHE[p] = data
    return _CACHE[p]


def reset_cache():
    """Forget loaded artifacts (a test edits one and wants it re-read)."""
    _CACHE.clear()


# ---------- shape matching ------------------------------------------------

def _norm(text):
    low = str(text or "").lower().replace("\u2019", "'")
    low = re.sub(r"[^a-z0-9' ]+", " ", low)
    return " ".join(low.split())


def _match_all(text, phrases):
    """Every phrase present, longest first, removed from a working copy.

    Longest first is what keeps "more in depth" from being read as "more"
    plus a stray "in depth": the most specific shape wins, and each match is
    taken out before the next is looked for.
    """
    hits = []
    rest = text
    for phrase in sorted({str(p).lower() for p in phrases if str(p).strip()},
                         key=len, reverse=True):
        pat = r"(?<![a-z0-9])%s(?![a-z0-9])" % re.escape(phrase)
        if re.search(pat, rest):
            hits.append(phrase)
            rest = re.sub(pat, " ", rest)
    return hits, rest


def classify(text, vocab=None):
    """The elaboration kind a message is, or None when it is a real request.

    Shape rules (all banks from the artifact):
      - an abbreviation or "like I'm five" marker -> simplify
      - explanation noun + simplify qualifier      -> simplify
      - explanation noun + depth qualifier         -> depth
      - example noun                               -> example
      - simplify verb/qualifier                    -> simplify
      - depth verb/qualifier                       -> depth
    and then the bareness rule: after the matched shape and the request
    frame are removed, nothing may be left. A leftover word is a subject,
    and a subject makes it a new question, not a follow-up.
    """
    v = vocab if vocab is not None else load()
    s = _norm(text)
    if not s:
        return None
    heads = {}
    working = s
    for key in ("abbreviations", "plain_markers", "five_markers",
                "explanation_nouns", "example_nouns", "depth_qualifiers",
                "simplify_qualifiers", "depth_verbs", "simplify_verbs",
                "repeat_markers", "provenance"):
        heads[key], working = _match_all(working, v[key])

    if heads["provenance"]:
        kind = PROVENANCE
    elif heads["abbreviations"] or heads["plain_markers"] \
            or heads["five_markers"]:
        kind = "simplify"
    elif heads["explanation_nouns"] and heads["simplify_qualifiers"]:
        kind = "simplify"
    elif heads["explanation_nouns"] and heads["depth_qualifiers"]:
        kind = "depth"
    elif heads["example_nouns"]:
        kind = "example"
    elif heads["simplify_qualifiers"] or heads["simplify_verbs"]:
        kind = "simplify"
    elif heads["depth_qualifiers"] or heads["depth_verbs"] \
            or heads["repeat_markers"]:
        kind = "depth"
    else:
        return None
    remove = list(v["filler"])
    for hits in heads.values():
        remove.extend(hits)
    _, rest = _match_all(s, remove)
    return kind if not rest.strip() else None


# ---------- composing from the previous answer ----------------------------

_SRC_MARK = "\n\n**Sources**\n"
_EXAMPLE_RX = re.compile(
    r"\b(?:for example|for instance|e\.g\.|example:|such as)\b", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CITE_RX = re.compile(r"\[\d+\]")
_FIELD_SKIP = {"id", "source", "digest", "verified"}


def _split_sources(value):
    """Body and the unchanged **Sources** block of a web answer."""
    text = str(value or "")
    if _SRC_MARK in text:
        body, src = text.split(_SRC_MARK, 1)
        return body.strip(), src.strip()
    return text.strip(), ""


def _sources_block(sources):
    return ("%s%s" % (_SRC_MARK, sources)) if sources else ""


def _sentences(text):
    return [s.strip() for s in _SENT_SPLIT.split(str(text or "")) if s.strip()]


def _first_sentence(text):
    got = _sentences(text)
    return got[0] if got else ""


def _find_example(text):
    """A quoted example from the cited material, or None.

    Only what the material already says: the sentence that announces an
    example, or a fenced block (code is an example by construction). Nothing
    is generated, so a passage with no example honestly has none.
    """
    material = str(text or "")
    for block in re.split(r"\n\s*\n", material):
        if not _EXAMPLE_RX.search(block):
            continue
        for sent in _sentences(block):
            if _EXAMPLE_RX.search(sent):
                return sent
    m = re.search(r"```.*?```", material, re.S)
    return m.group(0) if m else None


def _plain_text(text):
    """Shorter, plainer sentences from the same sentences.

    Extractive on purpose: parentheticals, semicolon tails and discourse
    markers go; every citation marker in the original sentence is put back,
    so a shortened claim keeps the [n] that supports it. Returns the input
    unchanged when there is nothing to peel - the caller then says so
    instead of inventing a simpler version.
    """
    out = []
    for sent in _sentences(text):
        s = re.sub(r"\([^)]*\)", "", sent).strip()
        s = s.split(";")[0].strip()
        s = re.sub(r"^(?:however|moreover|furthermore|finally|then|also|"
                   r"in addition|thus|therefore|that said),?\s+", "", s,
                   flags=re.I)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            continue
        for cite in _CITE_RX.findall(sent):
            if cite not in s:
                s += " " + cite
        out.append(s)
    return " ".join(out)


def _fmt(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _row_main(rec):
    for key in ("item", "title", "name", "value"):
        if rec.get(key) not in (None, ""):
            return _fmt(rec[key])
    for key, value in rec.items():
        if key not in _FIELD_SKIP and not key.startswith("valid_"):
            return _fmt(value)
    return _fmt(rec.get("id", "?"))


def _row_fields(rec):
    bits = []
    for key, value in rec.items():
        if key in _FIELD_SKIP or key.startswith("valid_"):
            continue
        bits.append("%s: %s" % (key.replace("_", " "), _fmt(value)))
    return "; ".join(bits) or _row_main(rec)


class ElaborationMixin:
    """The follow-up intent, bound to the material the last turn cited."""

    def _elaboration_turn(self, text):
        # A plan command belongs to the plan: "continue" after a declined
        # confirm means "run the rest of it", not "expand the last answer".
        # The plan layer sits after this one, so it never saw the words.
        plan = getattr(self, "plan", None)
        if plan and any(s.get("status") in ("pending", "repair", "confirm")
                        for s in plan.get("steps") or []):
            # imported here: shared_words imports shared, which imports the
            # vocabulary back from shared_words, so a module-level import
            # from this module closes a cycle.
            from core_py.shared_words import PLAN_CMD
            nrm = " ".join(re.sub(r"[.!?,;:'\"]+", " ", text.lower()).split())
            if nrm in PLAN_CMD:
                return None
        kind = classify(text)
        if kind is None:
            return None
        if getattr(self, "pending", None):
            # a pending write owns the turn; a follow-up must never look
            # like a confirmation or drop the gate
            return None
        prev = getattr(self, "_prev_turn", None) or {}
        result = prev.get("result")
        if not isinstance(result, dict):
            if kind == PROVENANCE:
                return self._provenance_turn({})
            return self._elaboration_nothing(kind)
        if kind == PROVENANCE:
            out = self._provenance_turn(result)
            # the citation request does not replace the answer it cites:
            # the next follow-up is still about that answer
            self._prev_turn_base = prev
            return out
        if result.get("status") != "done":
            return self._elaboration_nothing(kind, result)
        out = self._elaborate_from(kind, result)
        if isinstance(out, dict) and out.get("elaboration"):
            # a second follow-up ("more detail" then "simpler") is still
            # about the answer that was first elaborated, not about the
            # first follow-up's prose: keep the base answer as the one
            # the next turn composes from
            self._prev_turn_base = prev
        return out

    def _elaborate_from(self, kind, result):
        tool = result.get("tool")
        if tool == "docs" and getattr(self, "_docs_last", None):
            return self._elaborate_docs(kind, result)
        if tool == "web":
            return self._elaborate_web(kind, result)
        if result.get("records") or result.get("record"):
            return self._elaborate_records(kind, result)
        return self._elaborate_text(kind, result)

    def _provenance_turn(self, result):
        """The citation for the answer just given, or an honest line.

        Reads only the previous turn: a stale citation from an older answer
        is never shown as this one's source. The docs/web material the turn
        stashed (file > section, url) is the fallback when the result carries
        no single source line.
        """
        if result.get("status") in ("abstain", "conflict"):
            return {"status": "smalltalk", "provenance": PROVENANCE,
                    "reply": _voice_choose(
                        "elaboration.provenance_refused",
                        ("The last answer was a refusal, so there is nothing "
                         "cited to show. Ask the question again and I will "
                         "answer it first.",
                         "There is no source to show for a refusal - ask "
                         "again and I will answer first.",
                         "A refusal cites nothing. Ask the question again "
                         "and I will answer it first."),
                        result.get("reason"), result.get("ask"))}
        if result.get("status") != "done":
            return {"status": "smalltalk", "provenance": PROVENANCE,
                    "reply": _voice_choose(
                        "elaboration.provenance_none",
                        ("No answer has been given yet, so there is no "
                         "source to show. Ask something first.",
                         "Nothing has been answered yet - ask something "
                         "first and I will cite it.",
                         "There is no last answer to cite. Ask something "
                         "first."),
                        result.get("status"))}
        base = result if isinstance(result, dict) else {}
        value = str(base.get("value") or "")
        data_line = ""
        last_data = getattr(self, "_docs_last_data", None)
        if (isinstance(last_data, dict) and last_data.get("value")
                and str(last_data["value"]) in value):
            # the answer just given is a table read from an uploaded data
            # file: it cites nothing by default, but the docs layer knows
            # which file it read, and its own citation request renders the
            # same line
            cite = getattr(self, "_last_data_citation", None)
            if callable(cite):
                data_line = cite() or ""
        src = base.get("source")
        if isinstance(src, list):
            lines = [str(s) for s in src if s]
        elif src:
            lines = [str(src)]
        else:
            body, embedded = _split_sources(base.get("value"))
            lines = embedded.splitlines() if embedded else []
        if data_line and data_line not in lines:
            lines.insert(0, data_line)
        if not lines and base.get("evidence"):
            # a record answer cites nothing by default, but the stored rows
            # name the archive they came from; that is the honest source
            for ev in base.get("evidence") or []:
                if not isinstance(ev, dict):
                    continue
                where = ": ".join(str(x) for x in (
                    ev.get("archive"), ev.get("title")) if x)
                if where:
                    lines.append(where)
        if not lines:
            try:
                import cited_material as _cited
                entry = _cited.cited_material(self.user, 1) or {}
                for p in entry.get("passages") or []:
                    if not isinstance(p, dict):
                        continue
                    if p.get("kind") == "web":
                        lines.append(p.get("url") or "")
                    else:
                        where = " > ".join(
                            x for x in (p.get("file"), p.get("section")) if x)
                        lines.append(where or p.get("file") or "")
            except Exception:
                pass
        lines = [ln for ln in lines if ln]
        tool = base.get("tool") or "answer"
        if not lines:
            return {"status": "smalltalk", "provenance": PROVENANCE,
                    "reply": ("The last answer cited no document or page, so "
                              "there is no source to show.")}
        value = "Source of the last answer (%s):\n%s" % (
            tool, "\n".join("- " + ln for ln in lines[:5]))
        return {"status": "done", "tool": tool, "action": "query",
                "provenance": PROVENANCE, "value": value,
                "source": lines[0]}

    # ----- result shapes -----

    def _elaboration_done(self, kind, value, base, source=None):
        base = base or {}
        out = {"status": "done", "tool": base.get("tool") or "elaboration",
               "action": "query", "elaboration": kind, "value": value}
        src = source if source is not None else base.get("source")
        if src:
            out["source"] = src
        if base.get("sources"):
            out["sources"] = base["sources"]
        if base.get("evidence"):
            out["evidence"] = base["evidence"]
        # the cited rows travel with the follow-up: "simpler" after "more
        # detail" is still about the same rows, and dropping them here made
        # the second follow-up read the first one's prose instead
        for key in ("records", "record", "count", "aggregate", "sum",
                    "sumField", "groups", "groupBy", "show", "compare",
                    "extreme", "past"):
            if base.get(key) is not None:
                out[key] = base[key]
        return out

    def _elaboration_cannot(self, kind, why, base=None):
        """Honest one-liner: the cited material cannot support the request."""
        base = base or {}
        body, sources = _split_sources(base.get("value"))
        value = why
        if base.get("tool") == "docs" and base.get("source"):
            # the docs renderer appends the source when the line is short
            return {"status": "done", "tool": "docs", "action": "query",
                    "elaboration": kind, "value": value,
                    "source": base.get("source")}
        if sources:
            value += _sources_block(sources)
        return self._elaboration_done(kind, value, base)

    def _elaboration_nothing(self, kind, last=None):
        if isinstance(last, dict) and last.get("status") in (
                "abstain", "conflict"):
            reply = ("The last answer was a refusal, so there is nothing "
                     "cited to elaborate on. Ask the question again and I "
                     "will answer it first.")
        else:
            reply = _voice_choose(
                "elaboration.nothing",
                ("There is nothing to elaborate on yet - ask me something "
                 "first, then say 'more detail', 'simpler' or 'an example'.",
                 "Nothing to expand yet: ask a question first, then say "
                 "'more detail', 'simpler' or 'an example'.",
                 "I have no answer to work from yet - ask me something, "
                 "then ask for more detail, a simpler version or an "
                 "example."),
                kind, last.get("tool") if isinstance(last, dict) else None)
        return {"status": "smalltalk", "reply": reply, "elaboration": kind}

    # ----- docs -----

    def _elaborate_docs(self, kind, base):
        q = self._docs_last
        if kind == "depth":
            got = self._docs_answer(q, depth=True)
            if isinstance(got, dict) and got.get("status") == "done":
                got["elaboration"] = "depth"
                return got
            return self._elaboration_cannot(
                "depth", _voice_choose(
                    "elaboration.depth_empty",
                    ("The archive has nothing further on that.",
                     "That is all the archive holds on it.",
                     "I found no more passages on that in the archive."),
                    q), base)
        if kind == "simplify":
            got = self._docs_answer(q, depth=False)
            was = str(base.get("value") or "")
            now = str((got or {}).get("value") or "") \
                if isinstance(got, dict) else ""
            if isinstance(got, dict) and got.get("status") == "done" \
                    and now and len(now) < len(was):
                got["elaboration"] = "simplify"
                return got
            return self._elaboration_cannot(
                "simplify",
                "The archive has no plainer form of that - this is "
                "already its shortest cited form.", base)
        material = str(base.get("value") or "")
        got = self._docs_answer(q, depth=True)
        if isinstance(got, dict) and got.get("status") == "done":
            material += "\n\n" + str(got.get("value") or "")
        found = _find_example(material)
        if found:
            return self._elaboration_done("example", found, base)
        return self._elaboration_cannot(
            "example", "The cited passage contains no example, so I have "
                       "none to quote.", base)

    # ----- web -----

    def _elaborate_web(self, kind, base):
        body, sources = _split_sources(base.get("value"))
        if kind == "depth":
            # the lookup is not repeated: the cited answer is all that was
            # retrieved, and pretending to have more would be a new search
            # wearing the old answer's citations
            return self._elaboration_cannot(
                "depth", "The cited web answer is all the lookup returned; "
                         "I will not search again for a follow-up.", base)
        if kind == "simplify":
            plain = _plain_text(body)
            if plain and len(plain) < len(body):
                return self._elaboration_done(
                    "simplify", plain + _sources_block(sources), base)
            return self._elaboration_cannot(
                "simplify", "The cited web answer is already as plain as it "
                            "gets.", base)
        found = _find_example(body)
        if found:
            return self._elaboration_done(
                "example", found + _sources_block(sources), base)
        return self._elaboration_cannot(
            "example", "The cited web answer contains no example.", base)

    # ----- record rows -----

    def _rows(self, base):
        rows = [r for r in (base.get("records") or []) if isinstance(r, dict)]
        if not rows and isinstance(base.get("record"), dict):
            rows = [base["record"]]
        return rows

    def _elaborate_records(self, kind, base):
        rows = self._rows(base)
        if not rows:
            return self._elaboration_cannot(
                kind, "There are no cited rows to elaborate on.", base)
        n = base.get("count") or len(rows)
        if kind == "simplify":
            lines = ["- %s" % _row_main(r) for r in rows]
            return self._elaboration_done("simplify", "\n".join(lines), base)
        if kind == "depth":
            head = "%d cited row%s, every stored field:" % (
                n, "" if n == 1 else "s")
            if base.get("aggregate") and base.get("sum") is not None:
                head += " the answer's %s is %s." % (
                    base["aggregate"], base["sum"])
            lines = ["- %s" % _row_fields(r) for r in rows]
            return self._elaboration_done(
                "depth", head + "\n" + "\n".join(lines), base)
        first = rows[0]
        return self._elaboration_done(
            "example", "One example from the %d cited row%s: %s."
            % (n, "" if n == 1 else "s", _row_fields(first)), base)

    # ----- any other cited text -----

    def _elaborate_text(self, kind, base):
        text = str(base.get("value") or base.get("reply")
                   or base.get("note") or "")
        if not text:
            return self._elaboration_cannot(
                kind, "The last answer has no cited text to elaborate on.",
                base)
        if kind == "simplify":
            plain = _plain_text(text)
            if plain and len(plain) < len(text):
                return self._elaboration_done("simplify", plain, base)
            return self._elaboration_cannot(
                "simplify", "That is already as plain as it gets.", base)
        if kind == "example":
            found = _find_example(text)
            if found:
                return self._elaboration_done("example", found, base)
            return self._elaboration_cannot(
                "example", "The cited answer contains no example.", base)
        if len(_sentences(text)) > 1:
            return self._elaboration_done("depth", text, base)
        return self._elaboration_cannot(
            "depth", "The cited answer is already a single sentence; there "
                     "is no more of it to give.", base)
