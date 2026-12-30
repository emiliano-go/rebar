"""Definition half of HandleExecMixin."""
from core_py.loud import fell_back as _fell_back
from core_py.voice_lines import say
from core_py import attest

from core_py.handle_exec_parts.common import *  # noqa: F401,F403
from core_py.handle_exec_parts.common import (_TURN_TLS, _date_words, _has_word, _noun_rx, _owned_lesson, _question_shape, _verb_hit, _verb_positions, _vocabulary, _without_date)  # noqa: F401


class DefinitionMixin:
    def _handle_final(self, text, low, tool, t, action, fields, ident_text, mode, cands, changes=None):
        rec = cands[0]
        if action == "delete":
            quoted = self._quoted_absent(text, rec)
            if quoted:
                # a sentence that describes two fields cannot be satisfied by a
                # record holding one of them: "forget that my milk is two
                # litres" describes a fact, and the list row that shares the
                # noun has nothing to do with the amount
                return {"status": "abstain", "reason": "nonexistent", "tool": tool,
                        "note": ("that record holds no %s, so it is not what "
                                 "these words describe; nothing on record has "
                                 "both parts." % quoted)}
            self.pending = {"action": "delete", "tool": tool, "record": rec}
            return {"status": "pending_confirm", "tool": tool, "action": "delete",
                    "record": rec,
                    "echo": "Delete '%s'? Say yes to go ahead, or no to cancel." % rec.get("item",
                            rec.get("title", rec["id"]))}
        if action == "edit":
            if not changes:
                # an edit that parsed no change would arm a confirm whose
                # answer is "done" while nothing was written: refuse now and
                # say so instead of asking the person to confirm a no-op
                return {"status": "abstain", "reason": "no_value", "tool": tool,
                        "action": "edit",
                        "note": say(None, "refusal.no_change_named")}
            self.pending = {"action": "edit", "tool": tool, "record": rec,
                            "changes": changes}
            return {"status": "pending_confirm", "tool": tool, "action": "edit",
                    "record": rec, "changes": changes,
                    "echo": "Edit '%s' -> %s? Say yes to go ahead, or no to cancel."
                            % (rec.get("item", rec.get("title", rec["id"])), changes)}
        return {"status": "abstain", "reason": "no_action", "tool": tool}
    def _definition_turn(self, text, web_only=False):
        """Answer a definition the archive holds, before routing or the web.

        "what is bash?" never reached the docs layer: the code-lane veto
        reads bash as a code request. It then abstained from routing and the
        web fallback answered it, even though the Bash manual was ingested.
        The heading that names the subject is the signal retrieval cannot
        use (the whole HTML manual is one Rust section, so every hit returns
        its head), so the consumer resolves the heading directly and cites
        it. Returning None keeps the ordinary pipeline - including the web
        fallback - for a subject the archive genuinely does not cover.
        """
        try:
            definition_answer = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer.consumer_answer', 'definition_answer')
            definition_subject = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer.consumer_answer', 'definition_subject')
        except Exception:
            _fell_back()
            return None
        subject = definition_subject(text)
        if subject is None:
            return None
        if getattr(self, "docs", None) is None:
            try:
                self._docs_reload()
            except Exception:
                _fell_back()
                return None
            if getattr(self, "docs", None) is None:
                # The archive was not merely empty: it failed to open. Saying
                # "the archive has no definition of X" would blame the
                # documents for a deployment failure, so the recorded reason
                # answers instead when the pipeline has already run.
                pending = getattr(self, "_docs_failure_pending", None)
                answer = getattr(self, "_docs_failure_answer", None)
                if web_only and callable(pending) and pending() \
                        and callable(answer):
                    failed = answer("query")
                    if failed is not None:
                        return failed
                # No archive at all. With web_only the ordinary pipeline has
                # already run and abstained, so the web is the only source
                # left and may be offered; otherwise routing still gets its
                # chance before a definition question leaves for the web.
                return self._web_definition(text, subject) if web_only else None
        # A structured archive answer (or an explicit out-of-archive refusal)
        # is already typed and cited; take it before the generic heading
        # definition path, which can otherwise land on a weaker passage.
        try:
            _sqa = __import__("organ_portal", fromlist=["resolve"]).resolve('organ.consumer', 'structured_qa')
            _sq = _sqa.answer(text, self.docs.get("ctx") or {})
        except Exception:
            _fell_back()
            _sq = None
        if _sq is not None:
            if _sq[0] == "abstain" and str(_sq[1]).startswith("not_answerable_from_archive"):
                _open = self._structured_open_answer(text)
                if _open is not None:
                    return _open
                self._docs_note = _sq[1]
                return {"status": "abstain", "reason": "not_answerable_from_archive",
                        "detail": say(None, "refusal.docs_say", text=attest.read("document", _sq[1]))}
            if _sq[0] == "answer":
                _span = _sq[2] if len(_sq) > 2 else None
                _src = None
                try:
                    if isinstance(_span, tuple) and len(_span) > 1:
                        _src = self._docs_source(_span[0], _span[1])
                    elif _span:
                        _src = str(_span)
                except Exception:
                    _fell_back()
                    _src = None
                self._docs_note = None
                self._docs_last = text
                return {"status": "done", "tool": "docs", "action": "query",
                        "value": _sq[1], "source": _src}
        try:
            got = definition_answer(text, self.docs.get("ctx") or {})
        except Exception:
            _fell_back()
            return None
        if not got:
            # The archive has no heading naming the subject: this turn is not
            # a definition the archive can give, so the ordinary pipeline
            # keeps it (routing, then the web fallback, whose policy is its
            # own). Only a caller that has already run that pipeline
            # (web_only) may take the web from here.
            return self._web_definition(text, subject) if web_only else None
        _status, value, span = got
        src = None
        if isinstance(span, tuple) and span:
            src = ("%s > %s" % (span[1], span[0])
                   if len(span) > 1 else str(span[0]))
        try:
            import cited_material as _cited
            _cited.note_archive(
                text,
                [(value, span[1] if len(span) > 1 else "",
                  span[0] if span else "")],
                [src] if src else [])
        except Exception:
            _fell_back()
            pass
        self._docs_note = None
        self._docs_last = text
        return {"status": "done", "tool": "docs", "action": "query",
                "value": value, "source": src}
    def _web_definition(self, text, subject):
        """A definition the archive cannot give, answered from the web.

        Returns the web lookup when it is permitted and found something, and
        a refusal that offers the lookup otherwise, so the person is never
        left without a next step. With auto-web off and no agreement yet, the
        offer is the answer.
        """
        if self._personal_ask(text):
            # the same rule the auto-web fallback keeps: a question about the
            # person's own records is never answered from the open internet.
            # "what is my average expense" reads as a definition of
            # "my average expense" to this lane, and the subject alone is not
            # a licence to search for it.
            return {"status": "abstain", "reason": "no_record",
                    "detail": say(None, "refusal.not_in_records"),
                    "note": say(None, "refusal.own_records")}
        autoweb = bool(getattr(self, "_auto_web", False))
        if self._surface("web").get("level") != "external":
            return None
        # the person's next "web" reply looks the subject up again, so it is
        # carried with the abstain rather than re-derived later
        self._last_ask = subject
        if not autoweb:
            # asking is not consent: with auto-web off the offer is the
            # answer until the person says "web" (or presses the button)
            self._web_offer = subject
            note = self._definition_note(subject)
            return {"status": "abstain", "reason": "no_tool",
                    "detail": ("documents say: the archive has no "
                               "definition of %s%s"
                               % (subject,
                                  " (%s)" % note if note else "")),
                    "advice": "I can search online for it - want me to?"}
        w = self._web_lookup("%s" % subject, resort=True)
        if isinstance(w, dict) and w.get("status") == "done":
            w["definition"] = subject
            return w
        self._web_offer = subject
        note = self._definition_note(subject)
        return {"status": "abstain", "reason": "no_tool",
                "detail": ("documents say: the archive has no definition "
                           "of %s%s and the web found none either"
                           % (subject,
                              " (%s)" % note if note else "")),
                "advice": "I can search online for it - want me to?"}
    def _definition_note(self, subject):
        """The docs note, when it is about this subject.

        A consumer abstain reason can be pipeline vocabulary ("no document
        retrieved") that says nothing about the term asked about; carrying it
        into the answer both loses the subject and shows the machinery. A note
        that names the subject - "Q9 is mentioned but never defined" - is the
        reason the definition is missing, so it stays.
        """
        note = getattr(self, "_docs_note", None)
        if not note:
            return None
        head = (subject or "").split()[0].lower() if subject else ""
        return note if head and head in note.lower() else None
    def _claimed_tool(self, text):
        """The one tool the words themselves point at, or None.

        A repair may fix a typo; it may not answer a request that named one
        tool with a different one, because that is a different request. The
        router's own weighted reading decides, so weak keywords count too -
        "the expenses log" names expenses - while still being outvoted by a
        tool's real vocabulary, because each word's evidence is scaled by how
        specific it is. An ambiguous reading claims nothing and blocks
        nothing.
        """
        try:
            got = self.route(text or "")
        except Exception:                       # pragma: no cover - defensive
            _fell_back()
            return None
        return got if isinstance(got, str) else None
