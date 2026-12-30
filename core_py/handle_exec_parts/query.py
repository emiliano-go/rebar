"""Query half of HandleExecMixin."""
from core_py.handle_exec_parts.common import *  # noqa: F401,F403
from core_py import attest
from core_py.voice_lines import say, which_question  # noqa: E402
from core_py.handle_exec_parts.common import (_TURN_TLS, _date_words, _has_word, _noun_rx, _owned_lesson, _question_shape, _verb_hit, _verb_positions, _vocabulary, _without_date)  # noqa: F401


class QueryMixin:
    def _handle_query_tail(self, text, low, tool, t, action, fields, ident_text, target_text, since):
        fields["_day_part"] = self.day_part(ident_text)
        # "list my issues" is an ownership filter, not a request for every
        # issue in the store.  Tools that declare an assignee treat first
        # person (my / assigned to me) as the current user.
        if action == "query":
            spec = self.tools.get(tool) or {}
            if "assignee" in (spec.get("fields") or {}) and re.search(
                    r"\b(?:my|assigned\s+to\s+me|assigned\s+to\s+myself|"
                    r"for\s+me)\b", text or "", re.I):
                user = str(getattr(self, "user", "") or "").strip()
                if user:
                    fields["assignee"] = user
                    fields["_owner_filter"] = True
        early, dim = None, None
        # A span ("between Monday and Wednesday") is a filter over days, not
        # a day: the single date the extractor reads from it is its first
        # endpoint, and keeping it would narrow the query to that one day and
        # silently drop the rest of the span. The span is applied to the rows
        # below, after the ordinary subject filter has run, so a record still
        # has to be about the thing asked for.
        _span = self.ex_date_range(ident_text) if action == "query" else None
        if _span:
            fields.pop("date", None)
        if action == "query":
            # a question this tool cannot answer is refused before the filter
            # runs. "how much honey by hive" names a field the tool does not
            # declare, and its words also look like a subject to match, so
            # filtering first reported "no such record", which hid the real
            # problem behind a wrong one. The plan's refusal names the fields
            # that would work, and it is the same verdict the query would have
            # reached had the filter happened to match something.
            # A comparison is different: it is two one-thing totals, and the
            # filter ORs the two nouns, so their rows are already here and
            # only the split is missing downstream.
            early = aggregate_plan(text, self.tools.get(tool) or {})
            if (early is not None and early.get("kind") == "unsupported"
                    and early.get("reason") != "comparison"):
                return {"status": "abstain", "reason": early["reason"],
                        "tool": tool, "detail": early["note"]}
            if early is not None and early.get("kind") in ("group", "min", "max"):
                # A word the plan already uses is the question's own dimension,
                # not a value to filter on. "how much honey by title" groups by
                # the title column and does not go looking for a record called
                # title; "which hive gave the most honey" names the row in the
                # column that identifies it. Read as subjects, each refused the
                # question the tool was declared to answer, which is exactly what
                # the family over an unseen tool exists to catch.
                dim = (early.get("field") if early.get("kind") == "group"
                       else row_noun(text))
                if dim:
                    fields = {k: v for k, v in fields.items()
                              if not (isinstance(v, str)
                                      and v.strip().lower() == dim)}
                    nouns = fields.get("_nouns")
                    if isinstance(nouns, dict):
                        fields["_nouns"] = {
                            kind: [n for n in (vals or [])
                                   if str(n).strip().lower() != dim]
                            for kind, vals in nouns.items()}
        mode, cands, near = self.resolve(tool, fields,
                                          query_mode=(action == "query"))
        if _span:
            lo, hi = _span

            def _row_day(row):
                raw = str(row.get("date") or row.get("valid_from") or "")
                return raw[:10]

            cands = [row for row in cands if lo <= _row_day(row) <= hi]
            mode = "act" if cands else "none"
            fields["_span"] = _span
        self._query_state = (mode, cands, near)
        if mode == "all" and action == "query":
            # A query that extracts nothing names the whole archive, and "how
            # much did i spend on a submarine" is such a query: no value, no
            # noun, no date, so the total of everything was spoken as the total
            # for submarines. Real rows and right arithmetic do not make that
            # the answer to the question asked. When the qualifier does match
            # records it becomes the filter; when it matches none there is no
            # number to give and saying so is the only answer that is not about
            # something else.
            # Past-tense framing is not the subject: "what was my wifi
            # before" is about the wifi, and reading "before" as the topic
            # refused a record the store held.
            _topic = topic_text(text)
            word = (qualifier_word(_topic)
                    or subject_word(_topic, _vocabulary(t)))
            # The possessive phrase's own subject decides what the question is
            # about when the word so far is only the store's own language. "what
            # is my office kitchen" holds a declared "office", and the checks
            # below exempt a declared word as naming the store rather than
            # narrowing it, so the turn was read as a request for the whole store
            # and answered with the office floor. The phrase names the kitchen.
            # A word the question chose for itself is kept: "on my submarine
            # list" narrows to the submarine, and the list is what it would be
            # a list of.
            tail = possessive_tail(_topic)
            if word and tail and tail != word.strip().lower() \
                    and word.strip().lower() in _vocabulary(t):
                word = tail
            elif not word:
                word = tail
            if word and dim and word.strip().lower() == dim:
                # the word is the column this question already uses, so it names
                # no subject the store is missing
                word = None
            if word and (names_the_store(word, tool, t)
                         or misspells_the_store(word, tool, t)):
                # the word names this store, so it is not a subject the store
                # cannot find: "what is on my shopping list" was answered with
                # "nothing here is about shopping". A name with a slip in it is
                # still the name, and the store refused "what is on my shoping
                # list" for a subject that never existed. Reading it here cannot
                # put a record in an answer, because naming the store is what
                # leaves every row of it in place.
                other = subject_word(_topic, _vocabulary(t) | {word})
                paired = other and re.search(r"\b%s\s+%s\b" % (re.escape(word), re.escape(other)),
                                             _topic, re.I)
                word = other if paired and not names_the_store(other, tool, t) else None
            if word and early is None and (word in _vocabulary(t)
                    or self._fuzzy_unique(word, _vocabulary(t))):
                # a listing asks this store for its own contents, and a word the
                # store itself declares ("what do i need from the shop") narrows
                # nothing, so the list is the answer. A figure keeps the
                # stricter rule below: a total spoken about a thing the store
                # holds no record of would be the total of something else.
                word = None
            if word:
                narrowed = [r for r in cands
                            if word in str(r.get("item",
                                                 r.get("title", ""))).lower()]
                near = set() if narrowed else slip_readings(word, cands)
                if not narrowed and len(near) == 1:
                    # exactly one word the records hold is within reach of the
                    # one that was typed, so this is a misspelling and the rows
                    # behind that word are the rows the question is about. The
                    # reading is said out loud in the answer, because a figure
                    # computed from rows the person did not spell is a figure
                    # they have to be able to audit.
                    read_as = next(iter(near))
                    narrowed = [r for r in cands
                                if read_as in str(r.get("item",
                                                        r.get("title",
                                                              ""))).lower()]
                    if narrowed:
                        fields["_narrowed_read"] = word
                        word = read_as
                if not narrowed:
                    # A word the store cannot place is either a subject it does
                    # not hold or a misspelling of something it does, and only
                    # the repairer can tell those apart. Refusing both as
                    # "no_record" put the misspellings where nothing would look
                    # at them, and that reason is not one the repairer is
                    # offered: "what is on my shoping list" was refused for a
                    # subject that never existed, while the store held the list
                    # under a name one slip away.
                    # When several words are within reach there is nothing to
                    # choose with, so they are named: a refusal that lists what
                    # it nearly read is a question the person can answer, and a
                    # refusal that says only "nothing here" leaves them to guess
                    # at their own typo.
                    if len(near) > 1:
                        say = ((" The records hold %s and I cannot tell which "
                                "you meant.") % " or ".join(sorted(near)[:3]))
                    else:
                        say = ""
                    reason = ("no_subject"
                              if could_be_a_slip(word, tool, t, cands)
                              else "no_record")
                    # The store holds nothing about the subject. For a
                    # personal-history question the archive may still hold
                    # it; the gate refuses writes and clear store commands
                    # on its own, and abstains when the archive is silent.
                    da = self._memory_gate(text, tool, t, action, reason)
                    if da is not None:
                        return da
                    return {"status": "abstain",
                            "reason": reason,
                            "tool": tool,
                            "advice": ("nothing here is about %s, so there is "
                                       "no such figure to give. Ask for the "
                                       "total on its own and I will give you "
                                       "the %d record(s) held.%s"
                                       % (word, len(cands), say))}
                cands = narrowed
                mode = "act"
                fields["_narrowed_to"] = word
                # tail2 re-reads _query_state, so the narrowing must land there
                # too or the figure is summed over the whole archive
                self._query_state = (mode, cands, near)
        return self._handle_query_tail2(text, low, tool, t, action, fields, ident_text, target_text, since)
    def _handle_query_tail2(self, text, low, tool, t, action, fields,
                            ident_text, target_text, since):
        mode, cands, near = self._query_state
        if mode == "none":
            if fields.get("_owner_filter"):
                return {"status": "abstain", "reason": "nonexistent",
                        "tool": tool, "filter": "assignee"}
            if fields.get("_span"):
                lo, hi = fields["_span"]
                return {"status": "abstain", "reason": "nonexistent",
                        "tool": tool,
                        "note": say(None, "refusal.no_records_between", tool=attest.read("table", tool), lo=attest.read("asked", lo), hi=attest.read("asked", hi))}
            if not t.get("unique_topic"):
                fr = self._facts_rescue(fields)
                if fr is not None:
                    return fr
            fb = self._totem_fallback(tool, ident_text)
            if fb is not None:
                return fb
            # A store that holds nothing about the subject the sentence names is
            # not the same as a question with no answer: the documents may speak
            # to it, and the facts store is where an owner's own words are kept,
            # so a subject it never taught is a question about the world. Only a
            # question that names its own subject qualifies - the same possessive
            # reading the query path uses - so "what do i have on record" still
            # refuses instead of becoming a search of the archive, and only when
            # an archive is already loaded, so a refusal never loads one.
            subject = possessive_tail(text)
            if (action == "query" and t.get("unique_topic") and subject
                    and self.docs is not None):
                da = self._docs_answer(text)
                if da is not None and da.get("status") == "done":
                    da["handoff"] = {"from": tool,
                                     "why": "%s holds no record of %s"
                                            % (tool, subject)}
                    da["note"] = ("%s holds nothing about %s, so this comes "
                                  "from the documents" % (tool, subject))
                    return da
                # the archive did not answer either: the refusal below is the
                # honest end of the turn, and the note it would have added is
                # not carried into an answer about a different question
                self._docs_note = None
            # A question about the owner's own history that the store cannot
            # place may still be in the archive; the gate keeps writes and
            # clear store commands with their store, and abstains when the
            # archive has nothing grounded.
            da = self._memory_gate(text, tool, t, action, "nonexistent")
            if da is not None:
                return da
            out = {"status": "abstain", "reason": "nonexistent", "tool": tool}
            _none_plan = aggregate_plan(text, t)
            _money_none = next((f for f, ty in (t.get("fields") or {}).items()
                                if ty == "money"), None)
            if (_none_plan and _none_plan.get("kind") == "average"
                    and _money_none):
                # an average over zero rows has no value to invent: say the
                # count is zero and leave the average absent
                return {"status": "done", "tool": tool, "action": "query",
                        "records": [], "count": 0, "aggregate": "average",
                        "sum": 0.0, "sumField": _money_none, "average": None}
            # a filtered-out query is an honest "not found", and the
            # near-misses say what WOULD match each condition alone
            if action == "query" and near:
                flat, seen = [], set()
                for rs in near:
                    for r in rs:
                        key = str(r.get("id"))
                        if key not in seen:
                            seen.add(key)
                            flat.append(self._candidate_label(r))
                if flat:
                    out["note"] = ("no %s matches every condition; "
                                   "closest: %s" % (tool, "; ".join(flat[:5])))
            return out
        if action == "query":
            if self._is_past(text):
                past = self._past_rows(cands)
                if not past:
                    return {"status": "abstain", "reason": "no_history",
                            "tool": tool,
                            "note": ("%s holds one value for that and nothing "
                                     "has replaced it, so there is no earlier "
                                     "value to tell you about." % tool)}
                out = {"status": "done", "tool": tool, "action": "query",
                       "records": cands, "past": past}
                return out
            out = {"status": "done", "tool": tool, "action": "query",
                   "records": cands, "count": len(cands)}
            # A per-row count and record id are only an answer to a question
            # that asked for every mention or source. A plain listing stays a
            # listing: folding "(x14)" into a title answered a question nobody
            # asked and hid the record's own name.
            if re.search(
                    r"\b(?:all|every|each)\s+(?:the\s+)?(?:mentions?|sources?|"
                    r"citations?|occurrences?)\b", low) \
                    or re.search(r"\b(?:mentions?|sources?|citations?)\s+"
                                 r"(?:of|for|from)\b", low) \
                    or re.search(r"\bhow many times\b", low) \
                    or low.strip() in ("sources", "citations", "mentions"):
                out["show_counts"] = True
            if fields.get("_narrowed_to"):
                # the answer says which word narrowed it, so a figure covering
                # part of the archive is never taken for the whole of it
                out["note"] = ("only records that mention %s" %
                               fields["_narrowed_to"])
                if fields.get("_narrowed_read"):
                    # a word read as another is said out loud: the person has to
                    # see that the figure came from rows they did not spell, or
                    # a typo quietly becomes a different question
                    out["note"] += (" (%s is a misspelling; read as %s)" %
                                    (fields["_narrowed_read"],
                                     fields["_narrowed_to"]))
            money_f = next((f for f, ty in t["fields"].items()
                            if ty == "money"), None)
            if money_f:
                # Six places, not cents: the rows may carry sub-cent
                # precision (a unit price, a rate), and rounding the total
                # to two made "how much did i spend" answer 13 for a stored
                # 12.999 - a number the archive does not hold. Rounding this
                # far only removes binary floating-point noise; the rendered
                # figure is still formatted to the currency's places.
                out["sum"] = round(sum(float(r.get(money_f, 0))
                                      for r in cands), 6)
                # the figure names the field it summed: a total that does not
                # say which column it came from cannot be checked by anyone
                # else, and a check is the only thing that makes it evidence
                out["sumField"] = money_f
            # count and sum both stay on the result because both are true of
            # the rows; the plan names the one the question asked for, so the
            # answer speaks that one instead of the tool's favourite.
            plan = aggregate_plan(text, t)
            if plan is None:
                return out
            if plan["kind"] == "group":
                spec_fields = t.get("fields") or {}
                observed = set()
                for row in cands:
                    observed.update(k for k in row if k in spec_fields)
                if plan["field"] not in observed:
                    can = sorted(f for f, ty in spec_fields.items()
                                 if ty != "money" and f in observed)
                    return {
                        "status": "abstain", "reason": "no_field",
                        "tool": tool, "count": len(cands),
                        "detail": say(None, "refusal.not_kept_by", field=attest.read("table", plan["field"]),
                                      fields=attest.read("table", ", ".join(can)) or "nothing"),
                    }
            if plan["kind"] == "unsupported":
                if plan["reason"] == "comparison" and money_f:
                    # Two totals and the gap between them, each over the
                    # rows that mention its own noun. A side with no rows
                    # is not a reason to withhold the other side: it is
                    # named as missing and the figure that does exist is
                    # still the answer, never one combined total.
                    nouns = fields.get("_nouns") or {}
                    keys = list(dict.fromkeys(
                        str(k).lower()
                        for k in (nouns.get("specific") or [])))
                    if len(keys) < 2:
                        # A compared word the tool never declared
                        # ("parking") is still a side of the question:
                        # read it from its own half of the sentence
                        # instead of dropping the whole comparison.
                        m = COMPARE_Q.search(text or "")
                        if m:
                            for half in (text[:m.start()],
                                         "on " + text[m.end():]):
                                w = qualifier_word(half)
                                if w and w.lower() not in keys:
                                    keys.append(w.lower())
                    sides = []
                    if len(keys) >= 2:
                        for key in keys[:2]:
                            rows = [r for r in cands
                                    if key in json.dumps(
                                        list(r.values())).lower()]
                            currencies = {str(r.get("currency") or
                                              "").strip().upper()
                                          for r in rows if r.get("currency")}
                            side = {
                                "key": key,
                                "sum": round(sum(float(r.get(money_f, 0))
                                                  for r in rows), 6),
                                "count": len(rows),
                                # one currency is stated with the figure;
                                # a mixed side stays a bare number
                                "currency": (next(iter(currencies))
                                             if len(currencies) == 1
                                             else None)}
                            if len(currencies) > 1 or (
                                    currencies and any(
                                        not str(r.get("currency") or "")
                                        .strip() for r in rows)):
                                # a side that mixes currencies - stated ones,
                                # or a stated one beside rows that never said
                                # - has no single total: adding dollars to
                                # euros produced a figure no ledger holds, and
                                # a difference against it was arithmetic on
                                # that figure. Keep the per-currency sums.
                                buckets = {}
                                for r in rows:
                                    cur = (str(r.get("currency") or "")
                                           .strip().upper() or "unstated")
                                    buckets[cur] = round(
                                        buckets.get(cur, 0.0)
                                        + float(r.get(money_f, 0)), 2)
                                side["sum"] = None
                                side["sums"] = dict(sorted(
                                    buckets.items()))
                            sides.append(side)
                    if len(sides) == 2 and any(s["count"] for s in sides):
                        out["aggregate"] = "compare"
                        asked = []
                        mq = COMPARE_Q.search(text or "")
                        if mq:
                            left = qualifier_word(text[:mq.start()])
                            right = qualifier_word("on " + text[mq.end():])
                            if left and right:
                                asked = [left.lower(), right.lower()]
                        both = [s for s in sides
                                if s.get("sum") is not None]
                        out["compare"] = {
                            "a": sides[0], "b": sides[1],
                            "asked": asked,
                            "diff": (round(abs(both[0]["sum"]
                                               - both[1]["sum"]), 6)
                                     if len(both) == 2 else None)}
                        missing = next((s["key"] for s in sides
                                        if not s["count"]), None)
                        if missing:
                            present = next(s["key"] for s in sides
                                           if s["count"])
                            out["compare"]["missing"] = missing
                            out["note"] = (
                                "no records for %s, so the difference is "
                                "%s's total alone" % (missing, present))
                        return out
                return {"status": "abstain", "reason": plan["reason"],
                        "tool": tool, "count": len(cands),
                        "detail": plan["note"]}
            out["aggregate"] = plan["kind"]
            if plan["kind"] == "group":
                out["groupBy"] = plan["field"]
                out["show"] = plan["show"]
                out["groups"] = group_rows(cands, plan["field"], money_f)
                if plan["show"] == "average":
                    for g in out["groups"]:
                        g["average"] = (round((g.get("sum") or 0)
                                              / g["count"], 6)
                                        if g.get("count") else None)
            elif plan["kind"] == "average":
                n = out.get("count") or 0
                out["average"] = (round((out.get("sum") or 0.0) / n, 6)
                                  if n else None)
            elif plan["kind"] in ("min", "max") and money_f:
                rows = [r for r in cands if r.get(money_f) is not None]
                if rows:
                    pick = (min if plan["kind"] == "min" else max)(
                        rows, key=lambda r: float(r.get(money_f) or 0))
                    out["extreme"] = {"kind": plan["kind"],
                                      "field": money_f,
                                      "value": float(pick.get(money_f) or 0),
                                      "record": pick}
            return out
        if mode in ("ambiguous", "all"):
            if not cands:
                # "cancel the meeting" with an EMPTY archive is not
                # ambiguity - there is nothing on record to be ambiguous
                # about; "several entries match" would be a lie
                return {"status": "abstain", "reason": "nonexistent", "tool": tool}
            shown = cands if mode == "ambiguous" else cands[:3]
            names = [self._candidate_label(r) for r in shown]
            if action == "delete" and len(shown) > 1:
                # A request that names several different things asks for all
                # of them, not for a choice between them: "remove milk, eggs
                # and bread" used to answer "which one?" and then delete one,
                # leaving two silently behind. Every candidate must be named
                # by its own noun for this to be a bulk request; two rows of
                # the same thing still need the pick.
                said = ((fields.get("_nouns") or {}).get("specific") or [])
                labels = [str(self._candidate_label(r)).lower() for r in shown]
                named = [n for n in said
                         if any(str(n).lower() in lab for lab in labels)]
                if len(named) >= 2 and len(named) == len(shown):
                    self.pending = {"action": "delete_many", "tool": tool,
                                    "records": shown, "names": names}
                    return {"status": "pending_confirm", "tool": tool,
                            "action": "delete", "records": shown,
                            "echo": "Delete %d records (%s)? Say yes to go ahead, or no to cancel."
                                    % (len(shown), "; ".join(names))}
                # Keep the list the person is choosing from: "the second one"
                # is the natural answer to "Which one do you mean", and with
                # nothing kept it resolved to nothing on the next turn. The
                # pick writes nothing - it only narrows the original request,
                # which still passes its own confirm gate afterwards. Edits
                # are not kept: their changes are parsed after a candidate is
                # chosen, so there would be nothing to replay.
                self.pending = {"action": "pick", "tool": tool,
                                "op": action, "candidates": shown,
                                "names": names,
                                "question": which_question(names)}
            return {"status": "abstain", "reason": "ambiguous", "tool": tool,
                    "candidates": names,
                    "question": which_question(names)}
        return None
