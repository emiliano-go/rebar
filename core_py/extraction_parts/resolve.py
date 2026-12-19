"""Resolve half of ExtractionMixin."""
from core_py.extraction_parts.common import *  # noqa: F401,F403
from core_py.extraction_parts.common import (_ALIAS_STOP, _ALNUM_RX, _AMOUNT, _FIGURE_RX, _NOT_A_PERSON, _NUMBER_RX, _UNIT_RE, _VALUE_STOP, _VALUE_STOP_START, _WORD_NUM_START, _measure_at, _noun_rx, _number_of, _one_slip, _target_unit, _title_tokens, _unit_factor)  # noqa: F401


class ResolveMixin:
    def _rank(self, tool, records, turn):
        """How well each record answers this turn, with no embedding model.

        Two arms, combined. How rare a matched word is in this store, because a
        rare word is evidence and "the" is not. Whether the match is in the
        record's own name rather than buried in its body, because a name is what
        the person used to ask. A one-slip arm keeps the typo and the plural
        that lexical identity alone would drop.

        It deliberately does not need a vector index. The review asks for hybrid
        retrieval that does not require embeddings, and the machine this runs on
        is the reason: a second model to score passages would cost more than the
        answer is worth, and it would have to be shipped, quantised and trusted.
        Lexical identity, weighted by rarity and position, is what a person's own
        records can support.
        """
        self._rank_calls = getattr(self, "_rank_calls", 0) + 1
        stop = set(("the", "and", "for", "with", "that", "this", "what",
                    "which", "who", "when", "where", "how", "was", "were",
                    "are", "is", "did", "does", "you", "your", "about",
                    "from", "into", "than", "then", "they", "them", "there",
                    "here", "have", "has", "had", "not", "but", "all", "any"))
        toks = [w for w in re.findall(r"[a-z0-9]+", (turn or "").lower())
                if len(w) >= 3 and w not in stop]
        if not toks or not records:
            return {}
        fields = list((self.tools.get(tool) or {}).get("fields") or {})
        rows = []
        for rec in records:
            head = " ".join(str(rec.get(k, "")) for k in
                            ("title", "item")).lower()
            body = " ".join(str(rec.get(f, "")) for f in fields).lower()
            rows.append((rec, head, body))
        total = float(len(rows) + 1)
        seen = dict((w, 0) for w in toks)
        for _, _, body in rows:
            for w in toks:
                if w in body:
                    seen[w] += 1
        out = {}
        for rec, head, body in rows:
            score = 0.0
            for w in toks:
                idf = 1.0 + math.log(total / (1.0 + seen[w]))
                if w in head:
                    score += 2.0 * idf
                elif w in body:
                    score += 1.0 * idf
                elif len(w) >= 5 and any(
                        _one_slip(t, w)
                        for t in re.findall(r"[a-z0-9]+", body)):
                    score += 0.5 * idf
            # Nothing here rewards being newer. Recency is not what the person
            # said, and a ranker that prefers the latest row would break a tie
            # the sentence never broke, which is the guess this arm exists to
            # avoid making.
            out[str(rec.get("id"))] = round(score, 4)
        return out
    def _named_by_title(self, records, generic=None):
        """The one record whose stored title this turn names, or None.

        A procedure called "kettle" is named by "descaling the kettle" even
        though no registered noun covers the topic. Naming one record is not
        the same as naming all of them, and asking which one makes the person
        repeat a distinction they already made.

        The generic word for a tool's rows is not a name. A row whose whole name
        is "expense" is one expense among the others, so "which expense was the
        most expensive" names the kind of row and not that row, and reading the
        generic word as a name answered with whichever row happened to be filed
        under it.
        """
        turn = set(_ALNUM_RX.findall(getattr(self, "_turn_text", "") or ""))
        if not turn:
            return None
        generic = {str(g).strip().lower() for g in (generic or [])}
        named = []
        for rec in records:
            own = _title_tokens(
                str(rec.get("title") or rec.get("item") or "").lower())
            if own and own <= turn and not own <= generic:
                named.append(rec)
        return named[0] if len(named) == 1 else None
    def _candidate_label(self, rec):
        """What a candidate is called, and how it differs from its siblings.

        A date or a clock is the usual discriminator, but a procedure has
        neither, and "kettle ()" asks the person to choose between two options
        printed identically. Fall back to the text, then to the bare name.
        """
        name = rec.get("item") or rec.get("title") or rec.get("id")
        detail = rec.get("date") or rec.get("time") or ""
        if not detail:
            body = str(rec.get("value") or "").strip()
            if len(body) > 40:
                body = body[:37] + "..."
            detail = body
        return "%s (%s)" % (name, detail) if detail else str(name)
    def resolve(self, tool, ident, query_mode=False):
        # policy filter first: records hidden from this principal never
        # resolve - not for queries, not for edits, not for deletes
        records = self._read(tool)
        t = self.tools[tool]
        # an exact stored title is an identifier, and the registry needs no
        # noun for it: "forget my test topic" names one record when a record
        # is literally called that, so it must not tie with an unrelated row
        # that merely shares a registered noun
        turn_title = (getattr(self, "_turn_titles", None) or {}).get(tool, "")
        if turn_title:
            exact = [r for r in records
                     if str(r.get("title", "")).strip().lower()
                     == turn_title.lower()]
            if len(exact) == 1:
                return ("act", exact, [])
        hard = t.get("hard_fields", [])
        nouns = ident.get("_nouns", {})
        # the subject the possessive phrase names, for the facts store (see the
        # noun matching below)
        subject = (possessive_tail(topic_text(
                       getattr(self, "_turn_text", "") or ""))
                   if t.get("unique_topic") else None)
        dp = ident.get("_day_part")
        extra_persons = ident.get("_persons") or []
        # `source` is provenance the write path fills in for every record, not
        # something the question said. Counting it as an identifier made every
        # query look identified (has_ident true, all rows matching the one
        # condition) so "do you remember my bike lock" listed the whole store
        # instead of narrowing to the bike lock. It carries no user words, so
        # it never narrows a query; the record's own fields do.
        _ident_fields = [f for f in t["fields"]
                         if f not in ("item", "title", "source")]
        has_ident = any(ident.get(f) for f in _ident_fields) \
            or nouns["specific"] or dp or extra_persons
        time_f = next((f for f, ty in t["fields"].items()
                       if ty == "time"), None)
        # The person column is a property of the tool, not of the record, and
        # it was looked up again for every row of the store on every turn.
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        person_relevant = time_f is not None or person_f is not None
        # conditions are the extracted values a query asks to AND together
        conds = [(f, str(ident[f]).lower()) for f in _ident_fields
                 if ident.get(f)]
        def _typed_eq(f, want, got):
            # money/number/date/time match by value, not substring: "5"
            # must not match 15/25/105, and a date must be that date.
            ty = t["fields"].get(f, "")
            if ty in ("money", "number"):
                try:
                    return abs(float(want) - float(
                        str(got).replace("$", "").replace(",", ""))) < 1e-9
                except (TypeError, ValueError):
                    return False
            if ty in ("date", "time"):
                return str(want).strip().lower() == str(got or "").strip().lower()
            return str(want).lower() in str(got or "").lower()

        cands = []
        near = {}   # condition key -> records matching that condition alone
        for r in records:
            ok = True
            for f in hard:
                if f in ident and ident[f] and not _typed_eq(f, ident[f], r.get(f, "")):
                    ok = False
                    break
            if not ok:
                continue
            s = 0
            all_ok = True
            for f, v in conds:
                if _typed_eq(f, v, r.get(f, "")):
                    s += 2
                    near.setdefault((f, v), []).append(r)
                elif query_mode:
                    all_ok = False
            for p in extra_persons:
                if not person_relevant:
                    continue
                if person_f and p.lower() in str(r.get(person_f, "")).lower():
                    s += 2
                    near.setdefault(("_persons", p.lower()), []).append(r)
                elif query_mode:
                    all_ok = False
            if dp:
                tt = r.get(time_f) if time_f else None
                if tt and not (DAY_PARTS[dp][0] <= tt <= DAY_PARTS[dp][1]):
                    continue
                s += 1
            nm = 0
            name_text = str(r.get("item", r.get("title", ""))).lower()
            # The facts store holds values the owner taught, and its declared
            # topic words stand in for them. The topic is what follows "my", so
            # a phrase naming another subject is about that subject: "what is my
            # office kitchen" and "when is my office lunch" are questions about a
            # kitchen and a lunch, and the office fact answered both by sharing
            # the noun. _facts_first already reads a topic this way for what-is
            # questions; the query path needs the same reading, or a declared
            # noun nominates a record the question never named.
            noun_ok = not (subject and subject not in name_text)
            for w in nouns["specific"]:
                if not noun_ok:
                    break
                if w in name_text:
                    nm += 1
                    s += 2
            # a named subject is mandatory: field matches alone cannot
            # nominate a different record for mutation ("remove the scanner
            # in the Lab" must not resolve to the monitors in the Lab)
            if nouns["specific"] and nm == 0:
                continue
            # queries are filters: every stated condition must hold
            if query_mode and not all_ok:
                continue
            if s > 0:
                cands.append((r, s))
        if not has_ident:
            one = self._named_by_title(records,
                                       (t.get("nouns") or {}).get("generic"))
            if one is not None:
                return ("act", [one], [])
            return ("all", records, [])
        if not cands:
            return ("none", [], [rs[:3] for rs in near.values()])
        rank = self._rank(tool, [r for r, _ in cands],
                          getattr(self, "_turn_text", ""))
        if query_mode:
            # A list is read top down, so the best match goes first: the
            # registry score says which records qualify, the rank says which of
            # them answers this turn.
            cands.sort(key=lambda x: (-x[1],
                                      -rank.get(str(x[0].get("id")), 0),
                                      str(x[0].get("id"))))
            return ("act", [r for r, s in cands], [])
        cands.sort(key=lambda x: (-x[1], -rank.get(str(x[0].get("id")), 0),
                                  str(x[0].get("id"))))
        top = cands[0][1]
        tied = [r for r, s in cands if s == top]
        # A tie is only real when the turn could not tell the records apart.
        # "update the procedure for descaling the kettle" names one procedure
        # even though the registry has no noun for kettle: the sentence says
        # kettle and says nothing about knives. Asking which one makes the
        # person repeat a distinction the sentence already made.
        if len(tied) > 1:
            one = self._named_by_title(tied,
                                      (t.get("nouns") or {}).get("generic"))
            if one is not None:
                tied = [one]
        if len(tied) > 1:
            # The session subject: a pronoun edit/delete ("move it to
            # Monday") was rewritten to the label of the record the last
            # turn touched, but a label is not unique - several meetings are
            # called "meeting with Nina" and several expenses "lunch". The
            # rewritten sentence is about that one record, so it wins the
            # tie its own label created; a turn that did not carry a pronoun
            # sets no subject and is never steered.
            subject = getattr(self, "_anaphor_record", None) or {}
            sid = str(subject.get("id") or "")
            if sid:
                picked = [r for r in tied if str(r.get("id")) == sid]
                if picked:
                    tied = picked
        if len(tied) > 1:
            # Two records can both be named and still not be equally good
            # answers. This is the hybrid arm and it only speaks inside a tie,
            # so a choice the registry already made is never overruled, but a
            # tie the store itself can separate stops being a question for the
            # person.
            best = max(rank.get(str(r.get("id")), 0) for r in tied)
            winners = [r for r in tied
                       if rank.get(str(r.get("id")), 0) == best]
            if best > 0 and len(winners) == 1:
                tied = winners
        if len(tied) == 1:
            return ("act", tied, [])
        if len(cands) > 1 and top - cands[1][1] >= 2:
            return ("act", [cands[0][0]], [])
        return ("ambiguous", tied, [])
