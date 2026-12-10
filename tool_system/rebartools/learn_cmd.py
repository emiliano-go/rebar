"""Learn Cmd (ToolCtl mixin)."""
import json
import os
import re
import sys
import time

from .shared import (CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                     QUANTITY_RX, QUERY_VERBS, _ABSENT, _noun_rx, _now_iso)
from . import rebar_access  # noqa: F401

from .shared import (HOSTILE_RE, LEARN_DECLINE, NO_STOCK_ADVICE, SECRET_RE, _vocabulary, aggregate_plan, names_the_store, qualifier_word, subject_word)


LEARN_TEACH_QUOTED_RE = re.compile(
    r'^"([^"]{2,60})"\s+(?:means|is)\s+(.{2,60})[.?!]*$', re.I)


LEARN_MEANS_RE = re.compile(
    r"^(.{2,60}?)\s+means\s+(?:the\s+|called\s+|aka\s+)?(.{2,60})[.?!]*$", re.I)


LEARN_QUERY_RE = re.compile(
    r"^what does (.{2,60}?) mean\b[?.!]*$", re.I)


LEARN_LIST_RE = re.compile(
    r"^(?:list|show)\s+(?:my\s+)?(?:aliases|learned|teachings)\b", re.I)


LEARN_FORGET_RE = re.compile(
    r'^forget (?:the\s+)?alias (?:for\s+)?["\']?(.{2,60}?)["\']?[?.!]*$', re.I)


PAST_RE = re.compile(
    r"\b(?:what|which)\s+(?:was|were)\b.*\bbefore\b"
    r"|\bwhat\s+did\b.*\buse[ds]?\s+to\s+be\b"
    r"|\bwhat\s+used\s+to\s+be\b"
    r"|\b(?:what|which)\s+(?:was|were)\b.*\bprevious(?:ly)?\b")


class LearnCmdMixin:
    def _stock_held(self, text):
        """What the owner told us they have, for a question about what is left.

        Only a stated amount answers an on-hand question, and only for the thing
        it names: nothing here counts a purchase as remaining, subtracts what
        they used or assumes last month's note is still true. The answer says
        which day the note is from, because a reading that hides its date is a
        reading that pretends to be current.
        """
        if "facts" not in self.tools:
            return None
        low = (text or "").lower()
        for r in self._read("facts"):
            title = str(r.get("title", "")).lower()
            if not title or not QUANTITY_RX.match(str(r.get("value", ""))):
                continue
            if not _noun_rx(title).search(low):
                continue
            told = str(r.get("valid_from") or r.get("created") or "")[:10]
            return {"status": "done", "tool": "facts", "action": "query",
                    "records": [r], "count": 1,
                    "note": "you told me %s: %s = %s (your own record, not a "
                            "measurement)"
                            % (("on " + told) if told else "earlier", title,
                               r.get("value"))}
        return None

    def _intent_correction(self, text):
        """Read a turn that corrects which tool should have answered.

        A bare tool name is not enough ("that's the milk" is a statement), so
        the sentence must name a tool this install actually has. What comes
        back is the previous question answered again by the right tool, because
        a correction the owner cannot see taking effect is indistinguishable
        from one that was ignored.
        """
        low = (text or "").lower().strip(" .!")
        m = None
        for rx in self.CORRECTION_RES:
            m = rx.match(low)
            if m:
                break
        if not m:
            return None
        named = self._tool_named(m.group(1))
        if named is None:
            return None
        ask = (getattr(self, "_last_ask", None)
               or getattr(self, "_last_question", None) or "").strip()
        if not ask:
            return {"status": "abstain", "reason": "no_tool",
                    "advice": ("a correction needs the question it corrects - "
                               "ask something first, then say which tool it "
                               "belonged to")}
        if self._asks_stock(ask):
            # a correction can change which tool answers a question; it cannot
            # give a tool a capability it does not have. Recording this one
            # would teach the system to answer what the owner spent when they
            # asked what they have, and then spread that to every rewording.
            return {"status": "abstain", "reason": "no_stock",
                    "advice": NO_STOCK_ADVICE}
        was = getattr(self, "_last_tool", None)
        # what the question was about and what shape it asked for, so the
        # lesson covers the topic and not only this sentence. The subject is
        # read against the tool the owner pointed at, because the word that
        # made the routing go wrong is usually one that tool never declared.
        spec = self.tools.get(named) or {}
        subject = (qualifier_word(ask)
                   or subject_word(ask, _vocabulary(spec)))
        if subject and names_the_store(subject, named, spec):
            # a correction is keyed on the subject the sentence names, and the
            # store's own name is not a subject: recording "shopping" as one
            # would make the lesson about a thing the question never mentioned
            subject = None
        plan = aggregate_plan(ask, spec)
        shape = plan.get("kind") if isinstance(plan, dict) else None
        if shape == "unsupported":
            shape = None
        rec = {"kind": "intent", "phrase": ask, "tool": named, "was": was,
               "subject": subject, "shape": shape,
               "created": _now_iso(), "source": "owner"}
        kept = [e for e in self._corrections_get()
                if not (e.get("kind") == "intent"
                        and self._same_ask(e.get("phrase"), ask))]
        # a second correction of the same question replaces the first: the
        # later instruction is the one that means what the owner now means
        kept.append(rec)
        self._corrections_cache = kept
        self._corrections_save()
        r = self._handle(ask)
        r = dict(r) if isinstance(r, dict) else r
        if isinstance(r, dict):
            r["correction"] = {"phrase": ask, "tool": named, "was": was}
            # the note repeats the question it changed, because a correction
            # that silently attaches to the wrong turn is worse than none: the
            # owner can see exactly which ask was rewritten
            note = ('kept: "%s" is the %s tool\'s from now on'
                    % (ask, named))
            r["note"] = note if not r.get("note") else \
                "%s; %s" % (r["note"], note)
        return r

    def _learn_path(self):
        return os.path.join(self.data, "learn.json")

    def _learn_get(self):
        if getattr(self, "_learn_cache", None) is None:
            if os.path.exists(self._learn_path()):
                try:
                    self._learn_cache = json.load(open(self._learn_path()))
                except ValueError:
                    self._learn_cache = []
            else:
                self._learn_cache = []
        return self._learn_cache

    def _learn_save(self):
        tmp = self._learn_path() + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self._learn_cache, f, indent=1)
        os.replace(tmp, self._learn_path())

    @staticmethod
    def _learn_clean(s):
        s = re.sub(r"\s+", " ", s or "").strip(" .,!?;:'\"")
        s = re.sub(r"^(?:the|a|an|its|it's|called|aka)\s+", "", s, flags=re.I)
        return s[:60].strip()

    def _learned_match(self, phrase):
        """Longest taught phrase (source or canonical) inside phrase ->
        its canonical value, else None."""
        phrase = self._learn_clean(phrase).lower()
        best, best_n = None, 0
        for e in self._learn_get():
            for form in (e["from"], e.get("to")):
                if not form:
                    continue
                fl = form.lower()
                if (fl in phrase or phrase in fl) and len(fl) > best_n:
                    best, best_n = (e.get("to") or e["from"]), len(fl)
        return best

    def _learned_in(self, text):
        """Longest taught phrase appearing word-bounded in text -> its
        canonical value, else None."""
        low = text.lower()
        best, best_n = None, 0
        for e in self._learn_get():
            for form in (e["from"], e.get("to")):
                if not form:
                    continue
                if _noun_rx(form).search(low) and len(form) > best_n:
                    best, best_n = (e.get("to") or e["from"]), len(form)
        return best

    def _learn_rewrite(self, text):
        """Apply taught substitutions before parsing. Paths are never
        rewritten; identity entries are no-ops here (the learned-phrase
        injection resolves those at the create sites)."""
        subs = []
        new = text
        for e in sorted(self._learn_get(), key=lambda x: -len(x["from"])):
            if not e.get("to") or e["to"].lower() == e["from"].lower():
                continue
            m = _noun_rx(e["from"]).search(new)
            if not m:
                continue
            around = new[max(0, m.start() - 2):m.end() + 2]
            if "/" in around:
                continue
            new = new[:m.start()] + e["to"] + new[m.end():]
            subs.append((e["from"], e["to"]))
        return new, subs

    def _learn_ask(self, tool, phrase, orig):
        """Unknown entity in a create: ask instead of refusing. Fires only
        for 2-5 word phrases - single words already have the novel-noun
        confirm path, and anything longer is not a name."""
        if HOSTILE_RE.search(orig) or SECRET_RE.search(orig):
            return None
        phrase = self._learn_clean(phrase)
        if not (2 <= len(phrase.split()) <= 5):
            return None
        if re.search(r"\b(?:my|her|his|their)\b", phrase, re.I):
            return None
        self.pending = {"action": "alias_teach", "phrase": phrase,
                        "orig": orig}
        return {"status": "ask", "tool": tool,
                "question": "Who is '%s'?" % phrase,
                "note": "I don't know that one yet - tell me what it is "
                        "(or say 'confirm' to use it as-is, 'wait' to skip)"}

    def _learn_identity(self, p):
        """A bare confirm answers the ask with 'the phrase itself is
        valid' - learned as-is, then the original request re-runs."""
        self._learn_get().append({"from": p["phrase"], "to": None,
                                  "created": _now_iso()})
        self._learn_save()
        r = self._handle(p["orig"])
        r["learned"] = {"from": p["phrase"], "to": None}
        return r

    def _learn_answer(self, p, text):
        """The ask's answer: store the mapping, re-run the original
        request through every gate. Hostile or secret-bearing answers
        are never learned."""
        self.pending = None
        ans = self._learn_clean(text)
        if ans.lower() in LEARN_DECLINE or not ans:
            return {"status": "declined",
                    "reply": "No problem - nothing learned, nothing done."}
        if HOSTILE_RE.search(ans) or SECRET_RE.search(ans):
            return {"status": "abstain", "reason": "teach_refused",
                    "note": "that answer looks unsafe to learn - the "
                            "request was not executed"}
        if len(ans.split()) > 6:
            return {"status": "abstain", "reason": "teach_refused",
                    "note": "answers are names, not sentences - teach it "
                            "as 'tech team means the development department'"}
        if ans.lower() == p["phrase"].lower():
            return self._learn_identity(p)
        self._learn_get().append({"from": p["phrase"], "to": ans,
                                  "created": _now_iso()})
        self._learn_save()
        r = self._handle(p["orig"])
        r["learned"] = {"from": p["phrase"], "to": ans}
        return r

    def _learn_command(self, text, low):
        """Direct teach, query and forget grammar. Matches run on the raw
        text (all patterns are re.I) so canonical values keep the user's
        case: 'UX guild' stays 'UX guild', never 'ux guild'."""
        m = LEARN_TEACH_QUOTED_RE.match(text)
        if not m:
            m = LEARN_MEANS_RE.match(text)
            if m and re.search(r"\b(?:my|what|how|remember)\b", m.group(1)):
                m = None
        if m:
            src, dst = self._learn_clean(m.group(1)), self._learn_clean(m.group(2))
            if not src or not dst or HOSTILE_RE.search(src) \
                    or SECRET_RE.search(src) or SECRET_RE.search(dst):
                return {"status": "abstain", "reason": "teach_refused",
                        "note": "that alias is not safe to learn"}
            if src.lower() == dst.lower():
                return {"status": "abstain", "reason": "teach_refused",
                        "note": "an alias needs two different names"}
            cur = self._learned_match(src)
            if cur and cur.lower() != dst.lower():
                self.pending = {"action": "alias_teach", "phrase": src,
                                "orig": None,
                                "re_teach": {"from": src, "to": dst}}
                return {"status": "pending_confirm", "tool": "learn",
                        "action": "edit",
                        "note": "'%s' already means '%s' - confirm to "
                                "replace it with '%s'"
                                % (src, cur, dst)}
            self._learn_get().append({"from": src, "to": dst,
                                      "created": _now_iso()})
            self._learn_save()
            return {"status": "done", "tool": "learn", "action": "create",
                    "record": {"from": src, "to": dst},
                    "reply": "learned: %s = %s" % (src, dst)}
        m = LEARN_QUERY_RE.match(text)
        if m:
            q = self._learn_clean(m.group(1))
            hit = self._learned_match(q)
            return {"status": "done", "tool": "learn", "action": "query",
                    "reply": "%s = %s" % (q, hit) if hit
                    else "I don't know '%s' yet" % q}
        if LEARN_LIST_RE.match(text):
            rows = ["%s = %s" % (e["from"], e.get("to") or "(as-is)")
                    for e in self._learn_get()]
            return {"status": "done", "tool": "learn", "action": "list",
                    "reply": "; ".join(rows) if rows else "nothing learned yet"}
        m = LEARN_FORGET_RE.match(text)
        if m:
            q = self._learn_clean(m.group(1)).lower()
            kept = [e for e in self._learn_get()
                    if q not in (e["from"].lower(),
                                 (e.get("to") or "").lower())]
            gone = len(self._learn_get()) - len(kept)
            self._learn_cache = kept
            self._learn_save()
            return {"status": "done", "tool": "learn", "action": "delete",
                    "record": {"removed": gone},
                    "reply": "forgot %d alias(es)" % gone if gone
                    else "no alias for '%s'" % q}
        return None

    def _question_shaped(self, text):
        """The same test _handle_turn uses, so the two cannot disagree."""
        tq = (text or "").strip()
        return bool(tq) and (tq.endswith("?") or re.match(
            r"^(?:who|what|when|where|which|why|how|whose)\b", tq.lower()))

    def _clause_head(self, left):
        """The part of a request that the next one may inherit.

        "schedule a meeting with isla on friday at 3pm" gives "schedule a
        meeting", so "and another with ravi on monday at 10am" becomes a request
        whose arguments belong to it rather than a fragment with no verb.
        """
        low = " %s " % (left or "").strip().lower()
        cut = len(low)
        for anchor in self._CLAUSE_HEADS:
            at = low.find(anchor)
            if at >= 0:
                cut = min(cut, at)
        return (left or "").strip()[:cut].strip() or (left or "").strip()

    def _tool_verbs(self, name):
        """The verbs a tool declares, read from its own phrasings.

        Each tool says how its actions are asked for - "schedule a meeting with
        {who}", "add {item} to my shopping list" - so the leading word of each
        template is a verb that tool answers to. Deriving the set here is the
        difference between reading the contract and hardcoding a verb list that
        drifts away from it, and a tool that declares no phrasing gets an empty
        set, which means "never split for this tool" rather than "split freely".
        """
        out = set()
        for template, _slots in (self.tools.get(name) or {}).get("phrasing") or ():
            first = (template or "").strip().split()
            if first and "{" not in first[0]:
                out.add(first[0].lower())
        return out

    def _split_commands(self, text):
        """Two requests in one sentence, as two sentences - or this one.

        This exists because the two used to become one record stitched from
        both halves: "schedule a meeting with isla on friday at 3pm and another
        with ravi on monday at 10am" stored isla on monday at 3pm, a meeting
        nobody asked for, and dropped ravi and 10am entirely. Losing half a
        request in silence is the failure this product exists not to have.

        The word "and" does not decide. The router does: both halves must reach
        the same tool before either is written, which is what keeps "add milk
        and eggs to my shopping list" one request with two items and "when is my
        meeting with Nina and Leo" one question about one joint record. A
        question is never split whatever it contains.
        """
        text = (text or "").strip()
        if not text or self._question_shaped(text):
            return [text]
        at = text.lower().find(" and ")
        if at < 0:
            return [text]
        left, right = text[:at].strip(), text[at + 5:].strip()
        if not left or not right:
            return [text]
        low_right = right.lower()
        for word in self._ELLIPSIS:
            if low_right.startswith(word):
                rest = right[len(word):].strip()
                if rest:
                    right = ("%s %s" % (self._clause_head(left), rest)).strip()
                break
        if not re.search(r"[a-z]", right.lower()):
            return [text]
        with self._lock:
            want = self.route(text)
            if want is None or self.route(right) != want:
                return [text]
            verbs = self._tool_verbs(want)
        head = (right.split() or [""])[0].lower()
        if head not in verbs:
            # "add milk and eggs to my shopping list" is one request with two
            # items: the half after the "and" carries no verb of its own, so it
            # is a list inside the first request rather than a request. Only a
            # half that starts with a verb this tool declares - or one that
            # inherited the first half's verb, above - is written separately.
            return [text]
        return [left, right]

    def _handle_parts(self, clauses, files=None, on_event=None):
        """Several requests in one turn, each answered and checked on its own.

        The halves are handled separately so each carries its own evidence and
        its own verification: one answer stitched together from two records
        could be checked against neither, which is how the chimera got written.
        The aggregate therefore claims only what happened to the turn - how many
        requests there were and how many were served - because anything stronger
        would be a claim nobody verified.
        """
        parts = []
        for index, clause in enumerate(clauses):
            # only the first request may consume the uploads: a file belongs to
            # the sentence that named it, and a second clause that never
            # mentioned one must not file it twice
            parts.append(self.handle(clause, files=files if index == 0 else None,
                                     on_event=on_event))
        served = [p for p in parts if (p or {}).get("status") == "done"]
        records = []
        for part in parts:
            records.extend((part or {}).get("records") or [])
        failed = [p for p in parts if (p or {}).get("status") != "done"]
        return {
            "status": "done" if not failed else
                      ((failed[0] or {}).get("status") or "abstain"),
            "tool": (parts[0] or {}).get("tool"),
            "tools": [(p or {}).get("tool") for p in parts],
            "records": records,
            "parts": parts,
            "note": "%d requests in one turn, %d served"
                    % (len(parts), len(served)),
        }

    def handle(self, text, files=None, on_event=None):
        """One choke point, so no answer reaches a caller bare.

        Everything a turn can answer goes through here. The answer is
        re-derived from the store first (`_verify`) and only then does it carry
        the evidence for it (`_with_evidence`). The order matters: evidence on
        an answer that failed its own check would be a citation for something
        refused.
        """
        clauses = self._split_commands(text)
        if len(clauses) > 1:
            return self._handle_parts(clauses, files=files, on_event=on_event)
        r = self._with_evidence(self._verify(
            self._handle_turn(text, files=files, on_event=on_event)))
        # a question the owner has already corrected says so, wherever it was
        # answered from. Some paths never reach the router (a possessive
        # question is answered from the facts store first), and a correction
        # that leaves no visible trace is indistinguishable from one that was
        # ignored.
        cor = self._corrected_tool(text)
        if cor is not None and isinstance(r, dict) and not r.get("correction"):
            r["corrected_tool"] = {"from": cor.get("was"),
                                   "to": cor.get("tool"),
                                   "via": cor.get("via") or "asked"}
            if cor.get("via") == "subject":
                # a different sentence than the one corrected, so the answer
                # says which lesson it is going by instead of claiming to have
                # been told this exact thing
                said = ("going by your correction about %s"
                        % cor.get("subject"))
            else:
                said = ("answering from the %s tool, as you corrected"
                        % cor.get("tool"))
            r["note"] = said if not r.get("note") else \
                "%s; %s" % (r["note"], said)
        return r

    def _project(self, tool, rec):
        """What an answer states about a record, and nothing else.

        The comparison has to be on the fields an answer actually states. A
        record also carries bookkeeping that never reaches the person (its
        derived relations, the window rows), and holding an answer to those
        would turn a harmless metadata change into a refusal.
        """
        keys = set((self.tools.get(tool) or {}).get("fields") or {})
        keys.update(("title", "item", "value"))
        out = {}
        for key in sorted(keys):
            if key in rec:
                out[key] = json.dumps(rec[key], sort_keys=True, default=str)
        return out

    def _digest(self, tool, rec):
        """A fingerprint of one answer's claim, computable outside REBAR.

        Anyone holding the answer can read the archive and recompute this,
        which is what makes the claim checkable rather than merely confident.
        `verify_answer.py` does exactly that, sharing no code with this method.
        """
        import hashlib
        body = json.dumps({"tool": tool, "id": str(rec.get("id")),
                           "fields": self._project(tool, rec)},
                          sort_keys=True, default=str)
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def _is_past(self, text):
        """Whether the question asks what a value used to be."""
        return bool(PAST_RE.search((text or "").lower()))

    def _past_rows(self, rows):
        """The earlier values in an answered query, with the window each held.

        The store keeps every replaced value with the window it was true, and
        until now a past-tense question was planned as an ordinary query: it
        answered with today's value and let the history ride along in the
        payload. That is the shape a person cannot use, because they asked what
        it was and were told what it is now.

        The rows returned here are a reading of `was`, not a rewrite of the
        record: the answer keeps the real records alongside, so its citations
        stay recomputable from the archive. An empty list means the question was
        about the past and nothing has replaced the value yet.
        """
        out = []
        for rec in rows or []:
            was = rec.get("was") or []
            if not was:
                continue
            last = was[-1] or {}
            changed = last.get("changed") or {}
            if "value" not in changed:
                continue
            out.append({"id": str(rec.get("id")),
                        "title": rec.get("title") or rec.get("item"),
                        "was": changed.get("value"),
                        "now": rec.get("value"),
                        "since": last.get("valid_from"),
                        "at": last.get("at")})
        return out

    def _refuse_unverifiable(self, result, why):
        """An answer nobody can check is not an answer."""
        return {"status": "abstain", "reason": "verify_failed",
                "tool": result.get("tool"),
                "note": ("I will not answer that: %s. Ask me again, or tell me "
                         "once more so I can store it." % why)}

    def _verify_mirror(self, result, answered):
        """Re-read a mirror answer from the mirror.

        A record that came from Totem cannot be checked against the archive,
        which never held it: the archive is the wrong witness, and using it
        refused every mirror answer, turning a remembered fact into "I won't
        answer that". The witness for a mirror claim is the mirror, so each
        memory is read back and its value compared, and a memory the mirror no
        longer holds, or now holds differently, is refused rather than repeated.
        """
        c = self._totem()
        if c is None:
            return self._refuse_unverifiable(
                result, "the mirror is not reachable now")
        for rec in answered:
            mid = str(rec.get("id", "")).split("totem:", 1)[-1]
            topic = str(rec.get("title") or "")
            try:
                hits = c.memory_search(
                    topic, tags=["rebar", "fact", "user:" + self.user],
                    limit=10, require_all_tags=True)
            except Exception:
                return self._refuse_unverifiable(
                    result, "the mirror could not be read back")
            same = [h for h in hits if str(h.get("id")) == mid]
            if not same:
                return self._refuse_unverifiable(
                    result, "the mirror no longer holds that memory")
            meta = same[0].get("metadata") or {}
            if str(meta.get("value")) != str(rec.get("value")):
                return self._refuse_unverifiable(
                    result, "the mirror holds a different value now")
        return result

    def _verify(self, result):
        """Re-derive the answer from the store before it is allowed out.

        A citation says which record answered, which only shows where the
        answer claims to come from. This reads the archive off disk again,
        after the answer was built, and compares what the person is about to be
        told with what the file holds now.

        The value is in the second pass being separate: a concurrent turn may
        have moved the record, and a read path may produce something the file
        cannot reproduce. Either way the answer is refused rather than shipped.
        A wrong answer that cites itself is worse than a refusal, because the
        citation makes it look checked.

        The refusal drops the values. Handing back the records it just declined
        to stand behind would be the same mistake in a different shape.
        """
        if not isinstance(result, dict) or result.get("status") != "done":
            return result
        if "evidence" in result:
            return result
        tool = result.get("tool")
        answered = result.get("records")
        if not isinstance(tool, str) or not isinstance(answered, list):
            return result
        if not answered or tool not in self.tools:
            return result
        if all(isinstance(r, dict) and r.get("source") == "totem"
               for r in answered):
            return self._verify_mirror(result, answered)
        try:
            fresh = {str(r.get("id")): r for r in self._read(tool)}
        except (OSError, ValueError):
            return self._refuse_unverifiable(
                result, "the archive could not be read back")
        for rec in answered:
            if not isinstance(rec, dict):
                continue
            rid = rec.get("id")
            now = fresh.get(str(rid)) if rid else None
            if now is None:
                # a row written by hand may carry no id. It can still be
                # verified on what it states, so it is not refused for missing
                # bookkeeping, and it is not accepted on a match of many.
                want = self._project(tool, rec)
                same = [r for r in fresh.values()
                        if self._project(tool, r) == want]
                if len(same) == 1:
                    now = same[0]
            if now is None:
                return self._refuse_unverifiable(
                    result, "the record behind this is no longer stored")
            before = self._project(tool, rec)
            after = self._project(tool, now)
            if before != after:
                moved = sorted(k for k in set(before) | set(after)
                               if before.get(k) != after.get(k))
                return self._refuse_unverifiable(
                    result, "the record changed while I was answering (%s)"
                    % ", ".join(moved))
        return result

    def _with_evidence(self, result):
        """Every answer about the person's records says where it came from.

        A value without provenance cannot be told apart from a guess, which is
        the one failure this product cannot afford. An answer that came from a
        store names the tool, the archive, the record, the window the value was
        true for and the fact that a store rather than a model produced it. An
        abstention carries no evidence at all: there is nothing to cite, and
        inventing a citation would be worse than the abstention it decorates.
        """
        if not isinstance(result, dict) or result.get("status") != "done":
            return result
        if "evidence" in result:
            return result
        tool = result.get("tool")
        recs = result.get("records")
        if not isinstance(tool, str) or not isinstance(recs, list) or not recs:
            return result
        spec = self.tools.get(tool) or {}
        archive = spec.get("archive")
        if not archive:
            return result
        cites = []
        for rec in recs[:6]:
            if not isinstance(rec, dict):
                continue
            if rec.get("source") == "totem":
                # a mirror record is cited by the memory it came from: the
                # archive never held it, so a digest over it would be a
                # citation nobody can reproduce from the file
                cites.append({"source": "totem",
                              "memory": str(rec.get("id", "")).split(
                                  "totem:", 1)[-1],
                              "title": rec.get("title"),
                              "value": rec.get("value")})
                continue
            cite = {"tool": tool, "archive": archive, "id": rec.get("id"),
                    "title": rec.get("title") or rec.get("item"),
                    "verified": "stored"}
            # A record written before the store kept windows has no known
            # start, and reading one off a file timestamp would be exactly the
            # fabrication this field exists to prevent, so it says unknown.
            cite["since"] = rec.get("valid_from") or "unknown"
            if rec.get("source"):
                cite["source"] = rec["source"]
            cite["digest"] = self._digest(tool, rec)
            cites.append(cite)
        if cites:
            result["evidence"] = cites
        return result

    def _handle_turn(self, text, files=None, on_event=None):
        with self._lock, self._turn_lock():
            self._on_event = on_event
            try:
                # received uploads (harness-staged read-only copies) are
                # filed into the documents inbox first, so they are
                # searchable even before the user organizes them
                self._pending_files = []
                if files:
                    kept = self._docs_receive(files)
                    self._pending_files = kept
                # a question-shaped turn is remembered so a bare pronoun
                # can bind to it later: after "who won the world cup in
                # 2022?", "search the web for it" means the question -
                # the literal word "it" is never a useful query
                tq = (text or "").strip()
                if tq and (tq.endswith("?") or re.match(
                        r"^(?:who|what|when|where|which|why|how|"
                        r"whose)\b", tq.lower())):
                    self._last_question = tq.rstrip(" ?!.")
                # the auto-web switch, from the composer chip or typed:
                # a settings write, never a request for a tool
                aw = self._autoweb_cmd(text)
                if aw is not None:
                    return aw
                win = self._window_cmd(text)
                if win is not None:
                    return win
                r = self._handle(text)
                r = self._intent_fallback(text, r)
                self._route_correction = None
                if isinstance(r, dict) and isinstance(r.get("tool"), str):
                    # which tool answered, so a correction next turn knows
                    # what it is correcting rather than guessing. A misroute
                    # that abstained still names its tool, and that is exactly
                    # the answer a correction is arguing with.
                    self._last_tool = r.get("tool")
                # what was answered this turn, whatever shape it had: a
                # correction is about the ask that was answered, and a request
                # like "bread total" is an ask
                self._last_ask = (text or "").strip() or None
                # a received file whose words matched nothing else: the
                # honest ack - it is filed to inbox and searchable, the
                # save hint rides along
                if (self._pending_files and isinstance(r, dict)
                        and r.get("status") == "abstain"
                        and r.get("reason") in ("no_tool", "no_action",
                                                "no_subject")):
                    return {"status": "done", "tool": "docs",
                            "action": "receive",
                            "files": self._pending_files,
                            "path": os.path.join(self._docs_tree(),
                                                 "inbox"),
                            "note": ("say 'save this with the reports' "
                                     "to file it where its siblings live")}
                # last resort: with REBAR_AUTO_WEB=1 a question that neither
                # routing nor the decoder could place leaves for the web
                # instead of a dead-end refusal. The lookup is read-only,
                # cited, and never fired for a one-word junk fragment.
                if (isinstance(r, dict) and r.get("status") == "abstain"
                        and r.get("reason") == "no_tool"
                        and self._personal_ask(text)
                        and self._surface("web").get(
                            "may_answer_personal") is not True):
                    # a personal question is never answered from the open
                    # internet. With nothing on record the honest reply is
                    # that nothing is on record, and the trace says so.
                    refused = {"status": "abstain", "reason": "no_record",
                               "detail": ("nothing in your records mentions "
                                          "that"),
                               "note": ("asks about your own records, so it "
                                        "is not answered from the web")}
                    if r.get("fallback_trace"):
                        # this guard answers over the top of a model call that
                        # already happened, so it carries that path across:
                        # otherwise the answer looks like one nothing spent a
                        # call on, and "why" claims to show the whole way here
                        refused["fallback_trace"] = r["fallback_trace"]
                    return refused
                if (self._auto_web and isinstance(r, dict)
                        and r.get("status") == "abstain"
                        and r.get("reason") == "no_tool"
                        and self._surface("web").get("level") == "external"):
                    tq2 = (text or "").strip()
                    shaped = (tq2.endswith("?") or len(tq2.split()) >= 3
                              or re.match(r"^(?:who|what|when|where|"
                                          r"which|why|how|whose)\b",
                                          tq2.lower()))
                    if shaped and tq2:
                        w = self._web_lookup(tq2, resort=True)
                        if isinstance(w, dict) and w.get("status") == "done":
                            return w
                return r
            except rebar_access.AccessDenied as e:
                # the one public entry converts a policy refusal into an
                # honest abstain - every internal path (dispatch, confirm
                # gate, decoder replay, plan step) funnels its writes
                # through the do_* choke points, so this catch covers
                # them all. A denial consumes any pending it interrupted:
                # fail-closed, nothing half-executed.
                return {"status": "abstain", "reason": "access_denied",
                        "tool": e.tool, "action": e.action,
                        "note": e.note}
            finally:
                self._on_event = None

    def _grammar_tokens(self):
        """Registry vocabulary: tool names, their verbs, field names and
        anchored field anchors. These are GRAMMAR, not values - a canonical
        rephrasing into a tool's own grammar ('base_currency JPY') must not
        be blocked by the copy gate; slot VALUES and numbers stay strict."""
        if self._gram_cache is None:
            toks = set()
            tools = (self.registry.get("tools")
                     if isinstance(self.registry, dict)
                     and "tools" in self.registry else self.registry)
            if isinstance(tools, dict):
                tools = tools.values()
            for t in tools:
                toks.add((t.get("name") or "").lower())
                for vv in (t.get("verbs") or {}).values():
                    toks.update(v.lower() for v in vv)
                for f, ty in (t.get("fields") or {}).items():
                    toks.add(f.lower())
                    if "@" in ty:
                        toks.add(ty.split("@")[1].lower())
            # The canonical verb vocabulary ("add", "remember", "mark",
            # ...) and the WORD tokens of every grammar phrase: a
            # canonical renders "shopping list" as two words, so each word
            # must be exempt on its own. Verbs and name words are
            # structural grammar; slot VALUES and numbers stay strict.
            for v in (CREATE_VERBS + EDIT_VERBS + DELETE_VERBS
                      + QUERY_VERBS):
                toks.update(v.lower().split())
            for s in list(toks):
                for w in re.split(r"[^a-z0-9]+", s):
                    if len(w) >= 3:
                        toks.add(w)
            self._gram_cache = toks
        return self._gram_cache

    def _copy_ok(self, orig, prop):
        from rebartools.tool_ctl import ToolCtl
        """The decoder repairs PHRASING, it never invents values. Numbers
        must recur verbatim (a digit bleed like 25 -> 225 is a fabricated
        value, never a repair). Alpha tokens must occur in the original
        within edit distance 1 - 2 for words of 6+ letters (double typos
        like remebmer -> remember are still recognisable copies, short
        slot values like a name are not). Registry grammar (tool names,
        verbs, field anchors) is exempt: canonicals are rephrasings into
        the tool's own grammar, and anchors name slots, not values."""
        otoks = set(re.findall(r"[a-z0-9:/]+", orig.lower()))
        gram = self._grammar_tokens()
        for p in re.findall(r"[a-z0-9:/]+", prop.lower()):
            if p in self._COPY_STOP or p in otoks or p in gram:
                continue
            if any(ch.isdigit() for ch in p):
                return False     # a number not in the original is invented
            reach = 2 if len(p) >= 6 else 1
            if any(self._edit_within(p, o, reach) or
                   ToolCtl._swap_within(p, o) for o in otoks):
                continue
            return False
        # The other direction: a repair may substitute a word, never drop one.
        # "add olive coil" repaired to "add oil" quietly loses "olive", and a
        # request answered with a word removed is a narrower request than the
        # one that was made. A word that survives as a near-miss is a repaired
        # typo, which is the whole point of the decoder; a word that simply
        # vanishes is the decoder editing the ask.
        ptoks = set(re.findall(r"[a-z0-9:/]+", prop.lower()))
        # a word is allowed to survive as a repair: "sped" against "spend" is
        # grammar misspelt, treated exactly like a value misspelt. The stop set
        # and the learned phrasing words are the two halves of "this word was
        # carrying the phrasing, not a value" - the seed and the feedback.
        keep = ptoks | gram | self._COPY_STOP | self._phrasing_keep()
        for o in otoks:
            if o in keep:
                continue
            if any(ch.isdigit() for ch in o):
                return False     # a dropped quantity changes the ask
            reach = 2 if len(o) >= 6 else 1
            if any(self._edit_within(o, k, reach) or
                   ToolCtl._swap_within(o, k) for k in keep):
                continue
            return False
        return True

    @staticmethod
    def _swap_within(a, b):
        """Adjacent transposition (waht -> what, sepnt -> spent): the classic
        finger slip. Counts as a copy for gate purposes."""
        if len(a) != len(b):
            return False
        return any(a[:i] + a[i + 1] + a[i] + a[i + 2:] == b
                   for i in range(len(a) - 1))

    @staticmethod
    def _edit_within(a, b, k):
        """true when a and b are within k insert/delete/substitute ops."""
        if a == b:
            return True
        if abs(len(a) - len(b)) > k:
            return False
        # dynamic programming with early exit; words here are short
        la, lb = len(a), len(b)
        prev = list(range(lb + 1))
        for i in range(1, la + 1):
            cur = [i] + [0] * lb
            for j in range(1, lb + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                             prev[j - 1] + (a[i - 1] != b[j - 1]))
            if min(cur) > k:
                return False
            prev = cur
        return prev[lb] <= k

    def _slot_fill(self, tool, text, fields):
        """Trained slot extractor: copy-only span fills for anchored
        fields the deterministic parsers missed. Fires only for
        call-style specs (the caller gates on t["verbs"]) and only when
        REBAR_SLOT=1. A span binds to the nearest missing field whose
        ANCHOR word precedes it in the text (bench questions carry
        their anchors); fields with no anchor in the text fall back to
        declaration order, the same convention extract()'s positional
        fill uses. Spans are exact substrings of the request, so the
        tagger cannot inject a value that was not typed; any failure
        degrades to the parsed fields untouched."""
        if os.environ.get("REBAR_SLOT") != "1":
            return fields
        ftypes = self.tools[tool].get("fields", {})
        miss_n = [f for f, ty in ftypes.items()
                  if ty.startswith("number@") and f not in fields]
        miss_s = [f for f, ty in ftypes.items()
                  if ty.startswith("value@") and f not in fields]
        if not miss_n and not miss_s:
            return fields
        if not fields:
            # the extractor COMPLETES a partially-parsed call, it never
            # starts one: a request where not a single declared field
            # parsed deterministically is not evidence of a call shape,
            # and filling it would turn a wrong route into a committed
            # record. (Measured against the >=2-keyword-hits variant:
            # the borderline irrelevance questions are legitimate
            # keyword matches - a global 369-tool registry cannot see
            # the benchmark's per-question candidate sets - so that
            # gate bought zero violations and cost 5 real args.)
            return fields
        try:
            try:
                import slot_extractor
            except ImportError:
                slot_extractor = _ABSENT
            if not slot_extractor.available():
                return fields
            spans = slot_extractor.decode(text)
        except Exception:
            return fields

        # Pass 1 - anchor proximity: bench questions carry their field
        # anchors ("the base is 10 and height of 5"), so a span binds to
        # the nearest missing field whose anchor word precedes it. This
        # is what keeps junk spans out on anchored benches: a generic
        # noun with no anchor ahead of it binds to nothing. Pass 2 -
        # order-based zip for fields whose anchor never appears (SNIPS
        # utterances never say "entity_name"): the original convention.
        low = text.encode("utf-8").lower()

        def _anchor_pos(a):
            best, start = -1, 0
            ab = a.encode("utf-8")
            while True:
                i = low.find(ab, start)
                if i < 0:
                    return best
                before = chr(low[i - 1]) if i else " "
                j = i + len(ab)
                after = chr(low[j]) if j < len(low) else " "
                if not (before.isalnum() or after.isalnum()):
                    best = i
                start = i + 1

        def _bind(missing, pool):
            bound, used, left_f = {}, set(), []
            for f in missing:
                ty = ftypes[f]
                a = ty.split("@", 1)[1] if "@" in ty else ""
                p = _anchor_pos(a) if a else -1
                if p < 0:
                    left_f.append(f)
                    continue
                best_i, best_d = -1, 41
                for i, sp in enumerate(pool):
                    if i in used:
                        continue
                    d = sp[0] - p
                    if 0 <= d <= 40 and d < best_d:
                        best_i, best_d = i, d
                if best_i < 0:
                    left_f.append(f)
                else:
                    used.add(best_i)
                    bound[f] = pool[best_i][3]
            left_sp = [sp for i, sp in enumerate(pool) if i not in used]
            return bound, left_f, left_sp

        pool_n = [sp for sp in spans if sp[2] == "num"]
        pool_s = [sp for sp in spans if sp[2] == "str"]
        bn, lfn, lsn = _bind(miss_n, pool_n)
        bs2, lfs, lss = _bind(miss_s, pool_s)
        for f, v in bn.items():
            fv = float(v)
            fields[f] = int(fv) if fv == int(fv) else fv
        for f, v in bs2.items():
            if re.search(r"[,;]", v):
                # comma-values mirror the extractor-data BAD_VAL rule:
                # a comma in a copied span usually means the span ran
                # past the value into the next clause
                continue
            fields[f] = v
        for f, sp in zip(lfn, lsn):
            fv = float(sp[3])
            fields[f] = int(fv) if fv == int(fv) else fv
        for f, sp in zip(lfs, lss):
            if re.search(r"[,;]", sp[3]):
                continue
            fields[f] = sp[3]
        return fields

