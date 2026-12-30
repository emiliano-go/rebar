"""Create half of HandleExecMixin."""
from core_py.shared_words import names_the_store
from core_py.handle_exec_parts.common import *  # noqa: F401,F403
from core_py.handle_exec_parts.common import (_TURN_TLS, _date_words, _has_word, _noun_rx, _owned_lesson, _question_shape, _verb_hit, _verb_positions, _vocabulary, _without_date)  # noqa: F401


def _mask_bound(text, values):
    """The sentence with already-bound values blanked.

    Re-reading the same sentence must find the NEXT argument set, not the
    first one again: the values a round bound are removed from its span.
    Numbers keep their unit ("0.01m") but a digit that is part of a longer
    number ("5" in "5.6" or "50") is not the value that was bound.
    """
    out = text or ""
    for v in values:
        if isinstance(v, (list, tuple, dict)):
            out = _mask_bound(out, (v.values() if isinstance(v, dict) else v))
            continue
        if v is None or isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            pat = r"(?<![\d.])%s(?!\d|\.\d)" % re.escape(str(v))
        else:
            s = str(v).strip()
            if len(s) < 2:
                continue
            pat = r"(?<!\w)%s(?!\w)" % re.escape(s)
        out = re.sub(pat, " ", out, flags=re.I)
    return out


def _distributable(got, first, t):
    """Whether a later argument set is another call, not a re-read artifact.

    A call repeats when a typed slot is stated again: a number ("5, 10 and
    15"), or a value the schema closes with an enum.  A changed free-text
    field is how a leftover word ("from", "liquid") becomes a phantom call,
    so it is refused; an unchanged field is shared context and is kept.
    """
    meta = t.get("field_meta") or {}
    for k, v in got.items():
        if v == first.get(k):
            continue
        ftype = str((t.get("fields") or {}).get(k) or "")
        if ftype.split("@", 1)[0] == "number":
            continue
        enum = [str(x).strip().lower()
                for x in ((meta.get(k) or {}).get("enum") or [])]
        if str(v).strip().lower() in enum:
            continue
        return False
    return True


def _stated(value, text):
    """Whether a value is written in the sentence.

    A second argument set is only real when its values are stated, not when
    re-extraction filled them from a default or an enum.  A container is
    stated when each of its leaves is.
    """
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return re.search(r"(?<![\d.])%s(?!\d|\.\d)" % re.escape(str(value)),
                         text) is not None
    if isinstance(value, str):
        s = value.strip()
        return not s or re.search(r"(?<!\w)%s(?!\w)" % re.escape(s),
                                  text, re.I) is not None
    if isinstance(value, (list, tuple)):
        return all(_stated(v, text) for v in value)
    if isinstance(value, dict):
        return all(_stated(v, text) for v in value.values())
    return False


class CreateMixin:
    #: Markers that say the words before them were replaced, and markers
    #: that say the words after them are excluded. Both sit INSIDE a
    #: sentence ("add milk no wait bread", "add milk not bread"), where the
    #: noun scan used to read every registered noun and the record was then
    #: written with both joined: "milk bread" is neither what was asked for
    #: nor an honest refusal.
    _CORRECTION_MARK = re.compile(
        r"\b(?:no,?\s+wait|wait,?\s+no|actually|correction|"
        r"sorry,?\s+(?:i\s+)?meant?|i\s+mean|rather)\b", re.I)
    _NEGATION_MARK = re.compile(r"\b(?:not|no|without|except)\b", re.I)

    def _corrected_subject(self, text, specs):
        """The one noun a correction or negation leaves, or None.

        None means the sentence states no such marker (so the ordinary
        multi-noun handling applies) or the marker is not about these
        nouns. A replacement marker keeps what follows it; a negation
        marker drops the noun it governs. Only consulted when several
        specific nouns matched, because one noun needs no disambiguation.
        """
        low = (text or "").lower()
        spans = []
        for n in specs:
            m = _noun_rx(n).search(low)
            if m:
                spans.append((m.start(), n))
        if len(spans) < 2:
            return None
        spans.sort()
        marks = [m for m in self._CORRECTION_MARK.finditer(low)
                 if m.start() > spans[0][0]]
        if marks:
            cut = marks[-1].start()
            after = [s for s in spans if s[0] > cut]
            if after:
                return after[0][1]
        dropped = set()
        for m in self._NEGATION_MARK.finditer(low):
            after = [s for s in spans if s[0] >= m.end()]
            if after and after[0][0] - m.end() <= 24:
                dropped.add(after[0][1])
        kept = [s for s in spans if s[1] not in dropped]
        if dropped and kept:
            return kept[0][1]
        return None

    def _create_names(self, text, tool, t, fields, ident_text):
        name_f = "item" if "item" in t["fields"] else \
            ("title" if "title" in t["fields"] else None)
        nouns = fields.get("_nouns") or {}
        # a label after a colon is the name the sentence states, before any
        # noun scan: the declared phrasing of the tool says so
        if name_f and not fields.get(name_f) and not t.get("unique_topic"):
            label = self._colon_label(text, t, name_f)
            if label:
                fields[name_f] = label
        # what can name this record besides the novel gate: a
        # meaningful generic ("schedule a meeting"), or a who
        # ("meeting with Nina"). The novel scan runs only when
        # neither exists - it is the last resort, never a competitor.
        gen_ok = [g for g in (nouns.get("generic") or [])
                  if g not in NONAME_GEN]
        who_ok = fields.get("who")
        # a taught fact's topic comes from the teach grammar itself -
        # the phrase between the possessive and 'is' - so a brand-new
        # topic ("my favorite pizza is pepperoni") teaches as cleanly
        # as a registered noun, and a politeness prefix cannot bend
        # the topic into a value word. The noun scan below still
        # governs when a registered noun is present.
        if t.get("unique_topic") and name_f is not None \
                and not fields.get(name_f) and fields.get("value"):
            gm = re.search(r"\b(?:my|our|the)\s+"
                           r"([^\W\d_][^\W_]*(?:\s+[^\W_]+){0,3})"
                           r"\s+is\b", text.lower())
            if gm:
                cand = self._learn_clean(gm.group(1))
                if cand and not (set(cand.split()) & LEARN_STOP):
                    fields[name_f] = cand
        if name_f and not fields.get(name_f) \
                and (len(nouns.get("specific") or []) == 1
                     or t.get("surname_after_noun")):
            # The noun the sentence actually used, not the first one the
            # registry happens to list: with several people's names declared,
            # "Ana Silva" must read "ana", never "pablo".
            low_text = (text or "").lower()
            matched_noun = next(
                (n for n in nouns["specific"] if _noun_rx(n).search(low_text)),
                None)
            if matched_noun is None and len(nouns["specific"]) == 1:
                matched_noun = nouns["specific"][0]
            surname = (self._person_surname(tool, text, matched_noun, fields)
                       if matched_noun else "")
            if surname:
                fields[name_f] = "%s %s" % (matched_noun, surname)
        if name_f and not fields.get(name_f) and nouns.get("specific"):
            picked = self._corrected_subject(text, nouns["specific"])
            if picked:
                fields[name_f] = picked
        if name_f and not fields.get(name_f) and nouns.get("specific"):
            # A label confirmed in an earlier turn names this record even
            # when a wider noun also matched ("olive oil" is the thing,
            # "oil" its tail).
            known = self._learned_in(text)
            if known:
                fields[name_f] = known
            elif len(nouns["specific"]) == 1:
                # A matched noun with a modifier in front is a LABEL, not
                # the noun: writing "oil" for "olive oil" loses what was
                # asked for. It is written as asked - a modifier is never
                # by itself a reason to interrupt - and the one question
                # worth asking is a real ambiguity: the bare noun is
                # already on the list, so this could be it under a longer
                # name, or a second thing.
                label = self._label_phrase(text, nouns["specific"][0])
                if len(label.split()) > 1 \
                        and not HOSTILE_RE.search(text):
                    fields[name_f] = label
                    bare = nouns["specific"][0]
                    mods = label.split()[:-1]
                    # A modifier that only says how much or what state is
                    # describing the product already on the list, not
                    # naming a new one: "large eggs" is eggs, "whole milk"
                    # is milk. Written, never asked about.
                    seen_mods = self._label_seen_modifiers(tool)
                    kinds = [self._modifier_kind(tool, w) for w in mods]
                    describes = bool(mods) and all(
                        k == "describing" for k in kinds)
                    # a material the list ALREADY uses names a kind that
                    # gets its own line, so that is a question worth
                    # asking. Evidence from the data only: the shipped
                    # CONSTITUENTS set must not make an empty list ask
                    # about a material nobody has yet.
                    # ... and once the person has answered what that kind
                    # means here, the question is settled for every label
                    # built on it, so the material stops asking (see
                    # _label_settle)
                    material = next(
                        (w for w in mods
                         if w in seen_mods and not self._kind_verdict(w)),
                        None)
                    near = self._near_label(tool, name_f, label)
                    verdict = self._label_verdict(label)
                    # ask only while the answer is unknown: your own
                    # earlier answer settles this label for good, and a
                    # qualifier never asked in the first place. A material
                    # asks on its own only for a label the list does not
                    # already hold - repeating an entry is not a question.
                    if near or (verdict is None and not describes and (
                            self._on_list(tool, name_f, bare)
                            or (material and not self._on_list(
                                tool, name_f, label)))):
                        if near:
                            note = ("you already have '%s' - is '%s' that "
                                    "same thing, or a second one? say "
                                    "confirm to add it as its own entry"
                                    % (near, label))
                        elif material:
                            note = ("'%s' already names a kind on your "
                                    "list - is '%s' its own line? say "
                                    "confirm to add it as its own entry"
                                    % (material, label))
                        else:
                            note = ("you already have '%s' - is '%s' the "
                                    "same thing, or a second one? say "
                                    "confirm to add it as its own entry"
                                    % (bare, label))
                        self.pending = {"action": "create", "tool": tool,
                                        "changes": dict(fields),
                                        "novel": label,
                                        "label_ask": label}
                        return {"status": "pending_confirm", "tool": tool,
                                "action": "create", "changes": dict(fields),
                                "note": note}
                    if verdict == "same":
                        # settled as the thing already on the list, so a
                        # repeat of the longer words folds into it instead
                        # of becoming a second line
                        fields[name_f] = bare
                elif label and not fields.get(name_f):
                    # A plain single-word label is still the name: "2 kg of
                    # rice" names rice, and leaving it unset let the
                    # complement reader take the measure word "kg" as the
                    # item. do_create's noun fallback wrote the same word
                    # before, so this only stops a worse label from winning.
                    fields[name_f] = label
            elif len(nouns["specific"]) == 2:
                # Two registered specific nouns appearing consecutively in
                # text form a single compound label (e.g. "bus ride").
                low_text = text.lower()
                specs = nouns["specific"]
                for i, w1 in enumerate(specs):
                    for j, w2 in enumerate(specs):
                        if i != j and _noun_rx("%s %s" % (w1, w2)).search(low_text):
                            fields[name_f] = "%s %s" % (w1, w2)
                            break
                    if fields.get(name_f):
                        break
        if name_f and not fields.get(name_f) and not nouns.get("specific"):
            # "add an invoice for Beta 300": the customer after "for" names
            # the record even when it is not one of the registry's known
            # nouns. Falling through to the generic noun wrote "invoice" as
            # the title, and no later query could name the row by the name
            # the sentence gave it.
            m = re.search(
                r"\bfor\s+([A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*)?)"
                r"(?=\s+\d|\s+\$|\s+(?:due|by|amount)\b|,|\.|$)",
                text)
            _cur = {"usd", "eur", "gbp", "ars", "uyu", "brl", "jpy",
                    "cad", "aud", "chf", "mxn", "inr"}
            if m and m.group(1).lower() not in DATE_WORDS \
                    and m.group(1).lower() not in _cur \
                    and m.group(1).lower() not in LEARN_STOP:
                fields[name_f] = m.group(1).strip()
        if name_f and not fields.get(name_f) \
                and not nouns.get("specific") \
                and not gen_ok and not who_ok:
            # learn model: a taught phrase fills the name directly
            known = self._learned_in(text)
            if known:
                fields[name_f] = known
            else:
                novel = None
                if not t.get("unique_topic") or fields.get("value"):
                    if not HOSTILE_RE.search(text) \
                            and not self._named_subject(text, t):
                        novel = self._novel_noun(text, tool, t)
                        if not novel and not t.get("unique_topic"):
                            # multi-word items ("olive oil") are
                            # labels, not relationships - no question,
                            # the same novel confirm a single word gets
                            cm = LEARN_CREATE_RE.match(text.lower())
                            if cm:
                                cand = self._learn_clean(cm.group(1))
                                words = set(cand.split()) if cand else set()
                                kw = set()
                                for k in t.get("keywords", []):
                                    kw.update(k.replace("_", " ").split())
                                kw.update(t.get("nouns", {})
                                          .get("generic", []))
                                if cand and 2 <= len(cand.split()) <= 5 \
                                        and not (words & LEARN_STOP) \
                                        and not (words & kw):
                                    novel = cand
                if novel:
                    # a genuinely new noun: propose the create behind the
                    # confirm gate (novel-title check). Near-misses (edit
                    # distance <= 2 to a registry noun) stay refusals -
                    # they are typos, and the intent decoder gets to
                    # repair them instead of writing a misspelled record.
                    fields[name_f] = novel
                    self.pending = {"action": "create", "tool": tool,
                                    "changes": dict(fields),
                                    "novel": novel}
                    return {"status": "pending_confirm", "tool": tool,
                            "action": "create", "changes": dict(fields),
                            "note": "'%s' is not on your list yet - "
                                    "confirm to add it" % novel}
                if getattr(self, "_novel_snap", None):
                    # the novel scan found a slip of exactly one known
                    # noun: fill the canonical name directly (the guess
                    # gate in the fallback only ever asks about this same
                    # name, so asking adds a turn and no information)
                    fields[name_f] = self._novel_snap
                else:
                    named = self._named_subject(text, t)
                    person_named = bool(named)
                    if not named:
                        # a subject the sentence names after "for"/"on" is
                        # still a subject even when another tool owns the
                        # word: the route was decided by this sentence, not
                        # by the noun alone.
                        named = self._complement_label(text, tool, t, fields)
                        if named:
                            fields[name_f] = named
                    if named and not fields.get(name_f):
                        fields[name_f] = named
                    if not fields.get(name_f) and t.get("verbs"):
                        # A call that names any of its arguments is still
                        # addressable: "add this album to my Flow playlist"
                        # names the list even though the album is deictic.
                        # The longest named argument becomes the handle.
                        named_args = [
                            str(v).strip() for k, v in fields.items()
                            if not k.startswith("_") and isinstance(v, str)
                            and str(v).strip()
                            and str(v).strip().lower()
                            not in self.DETERMINERS]
                        if named_args:
                            fields[name_f] = max(named_args, key=len)
                    if not fields.get(name_f):
                        # nothing can name this record - refuse rather than
                        # write one no query could ever address. A near-miss
                        # name is normally the decoder's to repair; when it has
                        # nothing to offer, _intent_fallback asks instead (one
                        # question, never a guess written as a record)
                        return {"status": "abstain",
                                "reason": "no_subject",
                                "tool": tool,
                                "note": "create would produce an unnamed "
                                        "record"}
                    if person_named and not _owned_lesson(text):
                        # carried to the result, not stored: the record is
                        # about that person, so an answer must not call them
                        # the owner's "your ana". Only the sentence just
                        # taught is affected, so the flag does not belong in
                        # the record's fields.
                        fields["_named_subject"] = named
        if name_f and not fields.get(name_f):
            # a generic noun ("invoice", "meeting") named the kind but not
            # the record: the sentence's own "for X" / "on X" is the subject
            # when it has one, so two invoices do not both become "invoice".
            label = self._complement_label(text, tool, t, fields)
            if label:
                fields[name_f] = label
        self._create_name_state = (name_f, nouns)
        return None
    def _create_values(self, text, tool, t, fields, since):
        name_f, nouns = self._create_name_state
        if "source" in t["fields"]:
            # multi-user provenance: who taught this record
            fields["source"] = "user:" + self.user
        if since:
            # the date is the window and not the value, and the record must
            # carry it before the confirm gate answers: a confirmation is a
            # second turn, and the words that said 2019 are gone by then
            fields["_stated_since"] = since
            if isinstance(fields.get("value"), str):
                fields["value"] = _without_date(fields["value"])
        if t.get("unique_topic") and not fields.get("value"):
            return {"status": "abstain", "reason": "no_value", "tool": tool,
                    "note": "a fact needs a value - state it as "
                            "'remember <topic> is <value>'"}
        if t.get("unique_topic") and nouns.get("specific"):
            # the topic is the first specific noun mentioned in the
            # text - deterministic across teach and re-teach phrasings.
            # Two CONSECUTIVE specific nouns form a compound topic
            # ("my office wifi is net5" -> "office wifi"), so a bare
            # noun fact ("my office is on floor 3" -> "office") can
            # never collide with, or supersede, a compound one.
            low = text.lower()
            pos = []
            for w in nouns["specific"]:
                m = _noun_rx(w).search(low)
                if m:
                    pos.append((m.start(), w))
            pos.sort()
            topic = None
            for _p, w1 in pos:
                for _q, w2 in pos:
                    if w1 != w2 and _noun_rx("%s %s" % (w1, w2)).search(low):
                        topic = "%s %s" % (w1, w2)
                        break
                if topic:
                    break
            if topic is None and pos:
                topic = pos[0][1]
            if topic is None:
                # the sentence may name its topic in ordinary words the
                # noun list does not hold ("rate the book"): the same
                # complement reading a create uses names it, so a
                # well-formed turn is not refused as unnamed.
                topic = self._complement_label(text, tool, t, fields) or None
            if topic is None:
                # a create that cannot name its record is usually a name
                # that IS there, mistyped - "olive coil" is not a product,
                # it is "olive oil" one letter out. A word-level guess that
                # is the only one beats a dead end, and a guess never
                # teaches anything: it is a question, not a lesson.
                return {"status": "abstain", "reason": "no_subject",
                        "tool": tool,
                        "note": "create would produce an unnamed record"}
            fields["title"] = topic
            # re-teaching a topic is a supervised update, not a second
            # record: the confirm gate doubles as the lesson review
            # (policy filter: a hidden record never supersedes)
            recs = self._read(tool)
            old = next((r for r in recs
                        if r.get("title") == topic), None)
            if old is not None:
                changes = {"value": fields["value"]}
                if since:
                    # the correcting sentence dated the new value, so the
                    # replacement carries its own edge and the value it
                    # replaces stops where the new one starts instead of
                    # running on to this turn
                    changes["_stated_since"] = since
                self.pending = {"action": "edit", "tool": tool,
                                "record": old, "changes": changes}
                return {"status": "pending_confirm", "tool": tool,
                        "action": "edit",
                        "note": "%s is already %s. Say yes to change it to %s%s, or no to keep it."
                                % (topic, old.get("value", ""), fields["value"],
                                   (" since " + _date_words(since))
                                   if since else "")}
        return None
    def _handle_create(self, text, low, tool, t, fields, ident_text, since):
        r = self._create_multi(text, tool, t, fields, since)
        if r is not None:
            return r
        r = self._create_repeated_call(text, tool, t, fields, since)
        if r is not None:
            return r
        self._join_persons(t, fields)
        r = self._create_precheck(text, tool, t, fields)
        if r is not None:
            return r
        r = self._create_names(text, tool, t, fields, ident_text)
        if r is not None:
            return r
        r = self._create_values(text, tool, t, fields, since)
        if r is not None:
            return r
        r = self._unclaimed_payload(text, tool, t, fields)
        if r is not None:
            return r
        main = next((f for f in ("item", "title") if f in t["fields"]), "")
        if names_the_store(str(fields.get(main) or ""), tool, t):    # "add a contact" names no contact
            return {"status": "abstain", "reason": "no_value", "tool": tool}
        cur_f = next((f for f, ft in t["fields"].items()
                      if ft.split("@", 1)[0] == "value"
                      and ft.split("@", 1)[-1] == "currency"), None)
        if cur_f and not fields.get(cur_f):
            # "15 USD", "10 EUR", "$15": the sentence said the currency, so
            # the record carries it. Spoken "dollars" is left to the amount
            # grammar (see _explicit_currency).
            code = self._explicit_currency(text)
            if code:
                fields[cur_f] = code
        # One request can name several things: "add oats and tea to my
        # shopping list" is two items, not one item called "tea oats". The
        # noun list is in registry order, so the spoken order is recovered
        # from the text and each item is written on its own. A phrase with
        # no list separator ("peanut butter") stays one name.
        name_f, nouns = self._create_name_state
        specific = (nouns or {}).get("specific") or []
        if name_f and not t.get("verbs") and not fields.get(name_f) \
                and len(specific) >= 2:
            low = text.lower()
            spans = []
            for noun in specific:
                m = _noun_rx(noun).search(low)
                if m:
                    spans.append((m.start(), m.end(), noun))
            spans.sort()
            ordered = [noun for _s, _e, noun in spans]
            separated = len(ordered) >= 2 and all(
                re.fullmatch(r"[\s,]*(?:and|&|plus|,)?[\s,]*",
                             low[spans[i][1]:spans[i + 1][0]])
                for i in range(len(spans) - 1))
            if separated:
                made, repeats = [], []
                for noun in ordered:
                    one = dict(fields)
                    one["_nouns"] = {"specific": [noun], "generic": []}
                    rec = self.do_create(tool, one)
                    if getattr(self, "_last_create_duplicate", None) is not None:
                        repeats.append(rec)
                    else:
                        made.append(rec)
                if not made:
                    return {"status": "done", "tool": tool,
                            "action": "create", "record": repeats[0],
                            "duplicate": True,
                            "note": "already saved, so nothing was added "
                                    "twice"}
                out = {"status": "done", "tool": tool, "action": "create",
                       "records": made, "record": made[0]}
                if repeats:
                    out["duplicates"] = repeats
                    out["note"] = ("%s was already there, so it was not "
                                   "added twice" % ", ".join(
                                       str(x.get("item") or x.get("title")
                                           or "it") for x in repeats))
                return out
        if t.get("confirm_create"):
            # a confirmation must never ask about an unnamed record: an
            # empty keyword field here is a missing subject, not a pending
            # write (the decoder fallback owns that repair)
            _kw = [f for f, ft in t["fields"].items() if ft == "keyword"]
            if _kw and not fields.get(_kw[0]):
                return {"status": "abstain", "reason": "no_subject",
                        "tool": tool,
                        "note": "create would produce an unnamed record"}
            self.pending = {"action": "create", "tool": tool, "changes": fields}
            return {"status": "pending_confirm", "tool": tool,
                    "action": "create", "changes": dict(fields)}
        r = self._distribute_create(text, tool, t, fields, since)
        if r is not None:
            return r
        rec = self.do_create(tool, dict(fields))
        if getattr(self, "_last_create_duplicate", None) is not None:
            # The store already holds this exact record: say so instead of
            # pretending a second one was written.
            return {"status": "done", "tool": tool, "action": "create",
                    "record": rec, "duplicate": True,
                    "note": "already saved, so nothing was added twice"}
        out = {"status": "done", "tool": tool, "action": "create",
               "record": rec}
        if fields.get("_named_subject"):
            # the sentence named its subject in front of the verb, so this
            # record is about that person and not about its owner: an
            # answer must not call them the owner's "your ana"
            out["named_subject"] = fields["_named_subject"]
        return out
    def _unclaimed_payload(self, text, tool, t, fields):
        """Refuse a colon payload the routed tool has no field for.

        "add these notes to Pablo: called about the invoice" routes on Pablo,
        but contacts declares no field that can hold the notes. Writing a
        contact and dropping them is a silent half-answer, and the old
        behaviour was worse: the payload's own word chose another tool and
        wrote an unrelated invoice. When none of the payload's content words
        reach any extracted value, say what the tool does hold instead.
        """
        if t.get("call_only"):
            # a schema-defined function holds its call arguments, not a
            # free-text record: the colon payload is data for those fields,
            # even when an argument could not be bound yet
            return None
        m = re.match(r"^\s*[^:]+:\s*(.+)$", text or "", re.S)
        if not m:
            return None
        payload = m.group(1)
        words = {w for w in re.findall(r"[a-z]{3,}", payload.lower())
                 if w not in LEARN_STOP}
        if not words:
            return None
        name_f = ("item" if "item" in t["fields"]
                  else ("title" if "title" in t["fields"] else None))
        held = " ".join(str(v) for k, v in fields.items()
                        if k != name_f and not k.startswith("_")
                        and isinstance(v, str))
        if words & set(re.findall(r"[a-z]{3,}", held.lower())):
            return None
        # a clock time is not list punctuation: "coffee at 15:00" is one
        # name and one time, while "a: b: c" is a list of entries. Only a
        # colon that is not between digits counts as a separator.
        punctuation = re.search(r"[,;\n]|\s-\s|--|\u2022", payload) \
            or re.search(r"(?<!\d):|:(?!\d)", payload)
        if not punctuation and name_f and fields.get(name_f):
            # A short, unpunctuated payload can honestly be the record's own
            # name ("an issue: printer jam"), which is the name field's job.
            # List punctuation means a body of entries instead, and a title
            # that swallowed it is not a field that holds it.
            return None
        declared = ", ".join(f for f in t["fields"])
        return {"status": "abstain", "reason": "unsupported_field",
                "tool": tool,
                "note": ("%s has no field for that - it holds: %s"
                         % (tool, declared))}
    def _piece_fields(self, piece, tool, t, whole, text):
        """One list piece's fields, with the turn's context inherited.

        A piece is written on its own ("3 bottles of milk") but still
        shares the turn's context ("with Ana", "tomorrow"). A field is
        inherited only when the whole sentence stated exactly one value for
        it, so a second quantity or a second date never leaks into the
        wrong record.
        """
        got = self.extract(piece, tool)
        ctx = {}
        dates = self.ex_dates_all(text)
        times = self.ex_times_all(text)
        persons = self.ex_person_all(text)
        if len(dates) == 1:
            ctx["date"] = dates[0]
        if len(times) == 1:
            ctx["time"] = times[0]
        if len(persons) == 1:
            ctx["who"] = persons[0]
        for f in ("location", "city", "contact", "assignee", "owner"):
            v = whole.get(f)
            if v and str(v).lower() in (text or "").lower():
                ctx.setdefault(f, v)
        for f in t["fields"]:
            if got.get(f) is None and f in ctx:
                got[f] = ctx[f]
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        if person_f and not got.get(person_f):
            # A piece that is only "Pablo Wednesday 3pm" has no "with" anchor
            # of its own, but the name is the turn's: the person is shared
            # context like the date. Only a name the sentence really stated
            # is copied, and only into a piece that repeats it.
            for name in persons:
                if re.search(r"\b%s\b" % re.escape(name), piece, re.I):
                    got[person_f] = name
                    break
        nouns = got.get("_nouns") or {}
        whole_nouns = whole.get("_nouns") or {}
        if not nouns.get("specific") and not nouns.get("generic") \
                and whole_nouns.get("generic"):
            # A piece that names no kind ("Wednesday at 3pm") is still a
            # meeting when the sentence said so once: the kind is context,
            # like the person, not a second entry.
            got["_nouns"] = {"specific": [],
                             "generic": list(whole_nouns["generic"])}
        return got
    def _piece_is_entry(self, tool, t, f):
        """Whether a piece says something a record could hold on its own.

        A piece that names no noun and fills no field ("jelly" beside
        "peanut butter") is the tail of the previous entry, not a second one.
        """
        nouns = f.get("_nouns") or {}
        if nouns.get("specific") or nouns.get("generic"):
            return True
        # A name field or a person makes a piece its own record. A bare
        # number, place or date argument does not: "base of 10 and height of
        # 5" and "40 and 50" are one call's argument list, and splitting them
        # wrote several records where the caller asked for one.
        typed = {k for k, ty in t["fields"].items() if ty == "person"}
        typed |= {"title", "item"}
        return any(f.get(k) not in (None, "", [], {}) for k in typed)
    def _pieces_differ(self, reads, t):
        """Whether the pieces are more than one thing said in one breath.

        Two people for one meeting ("with Nina and Leo") differ only in the
        person field, and that is one joint record. Two contacts, two items or
        two dated meetings differ in the field that identifies them, and those
        are separate records.
        """
        person = {f for f, ty in t["fields"].items() if ty == "person"}
        for f in t["fields"]:
            if f in person:
                continue
            seen = []
            for r in reads:
                v = r.get(f)
                if v in (None, "", [], {}):
                    continue
                key = json.dumps(v, sort_keys=True, default=str)
                if key not in seen:
                    seen.append(key)
            if len(seen) > 1:
                return True
        specs = {tuple(sorted((r.get("_nouns") or {}).get("specific") or []))
                 for r in reads}
        return len(specs) > 1
    def _pieces_repeat(self, reads, pieces, t):
        """Whether one field is stated twice, by its own anchor, with
        different values.

        For a call-shaped tool that is the only evidence of more than one
        call: "convert 5 and 10 dollars" repeats the amount, while
        "a=1, b=2, c=3" fills three different fields and is one call. A
        value only counts when the piece carries that field's anchor word
        (or the tool's noun): the positional fill hands every bare number to
        the first missing field, so "of 12 and 18" would otherwise look like
        two different values of num1 instead of 12 and 18.
        """
        for f in t["fields"]:
            seen = []
            for r, piece in zip(reads, pieces):
                v = r.get(f)
                if v in (None, "", [], {}):
                    continue
                ty = t["fields"].get(f) or ""
                anchor = ty.split("@", 1)[1].replace("_", " ") if "@" in ty \
                    else ""
                if anchor and not re.search(r"\b%s\b" % re.escape(anchor),
                                            piece or "", re.I):
                    continue
                key = json.dumps(v, sort_keys=True, default=str)
                if key not in seen:
                    seen.append(key)
            if len(seen) > 1:
                return True
        return False
    def _range_shaped(self, text, t):
        dates = [f for f, ty in t["fields"].items() if ty == "date"]
        return len(dates) > 1 and bool(
            re.search(r"\b(?:from|between)\b", text, re.I))
    def _run_many(self, pieces, reads, tool, t, since):
        parts, made, dups = [], [], []
        seen = set()
        self._multi_depth = getattr(self, "_multi_depth", 0) + 1
        try:
            for piece, f in zip(pieces, reads):
                part = self._handle_create(piece, piece.lower(), tool, t,
                                           dict(f), piece, since) or {}
                parts.append(part)
                dups.extend(part.get("duplicates") or
                            ([part["record"]] if part.get("duplicate") else []))
                for rec in (part.get("records")
                            or ([part["record"]] if part.get("record") else [])):
                    # A set-like tool folds a repeated entry instead of
                    # writing it, and the fold is a duplicate however it was
                    # reached: counting it as added made the turn claim one
                    # more write than the archive holds.
                    if rec.get("id") in seen:
                        dups.append(rec)
                        continue
                    seen.add(rec.get("id"))
                    made.append(rec)
        finally:
            self._multi_depth -= 1
        return self._aggregate_many(tool, parts, made, dups)
    def _aggregate_many(self, tool, parts, made, dups):
        """One answer for several writes, honest about what did not land.

        Repeating the failed clause's status while listing the records that
        did land invites a retry that writes them twice, so a mixed outcome
        is "partial" and every clause keeps its own result in `parts`.
        """
        failed = [p for p in parts if (p or {}).get("status") != "done"]
        out = {"tool": tool, "action": "create"}
        if made:
            out["records"] = made
            out["record"] = made[0]
        if dups:
            out["duplicates"] = dups
        notes = []
        if made:
            notes.append("%d added" % len(made))
        if dups:
            notes.append("%d already there" % len(dups))
        if failed:
            notes.append("%d failed" % len(failed))
        out["note"] = ", ".join(notes) if notes else "nothing to add"
        if not failed:
            out["status"] = "done"
            return out
        out["parts"] = parts
        pend = [p for p in failed
                if (p or {}).get("status") == "pending_confirm"]
        if pend:
            out["status"] = "pending_confirm"
            out["note"] = pend[0].get("note") or out["note"]
        elif made:
            out["status"] = "partial"
        else:
            out["status"] = failed[0].get("status") or "abstain"
            for k in ("reason", "note"):
                if failed[0].get(k):
                    out[k] = failed[0][k]
        return out
    def _repeated_slots(self, text, tool, t, fields, since):
        """One create that repeats a date or a time is one per repetition.

        "a meeting Monday and Wednesday at 10" is two meetings; "with Ana on
        Monday at 10 and with Pablo on Wednesday at 3" is two, each pairing
        its own person, date and time. Values are zipped in the order stated
        and the shorter side is broadcast, so one shared time still lands on
        every date. A tool with two date fields is a range, not a list.
        """
        date_f = next((f for f, ty in t["fields"].items() if ty == "date"),
                      None)
        time_f = next((f for f, ty in t["fields"].items() if ty == "time"),
                      None)
        if not date_f and not time_f:
            return None
        if len([1 for ty in t["fields"].values() if ty == "date"]) > 1:
            return None
        if re.search(r"\b(?:from|between|until)\b", text, re.I):
            return None
        dates = self.ex_dates_all(text) if date_f else []
        times = self.ex_times_all(text) if time_f else []
        n = max(len(dates), len(times))
        if not 2 <= n <= self._MULTI_CREATE_CAP:
            return None
        persons = self.ex_person_all(text)
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        rows = []
        for i in range(n):
            f = dict(fields)
            if date_f and dates:
                f[date_f] = dates[min(i, len(dates) - 1)]
            if time_f and times:
                f[time_f] = times[min(i, len(times) - 1)]
            if person_f and len(persons) == n:
                f[person_f] = persons[i]
                f.pop("_persons", None)
            if any(not f.get(k) for k in REQ_FIELDS.get(tool, ())):
                return None
            rows.append(f)
        if len({json.dumps(r, sort_keys=True, default=str)
                for r in rows}) < 2:
            return None
        return self._run_many([text] * n, rows, tool, t, since)
    def _join_persons(self, t, fields):
        """Every person a record names is part of it, not just the first.

        "a meeting with Nina and Leo" is one meeting with both; keeping only
        the first silently dropped Leo from the record and from every later
        answer about it.
        """
        extra = fields.get("_persons") or []
        if not extra:
            return
        person_f = next((f for f, ty in t["fields"].items()
                         if ty == "person"), None)
        if not person_f:
            return
        first = fields.get(person_f)
        names = ([str(first)] if first else []) + [str(p) for p in extra]
        fields[person_f] = " and ".join(names)
        fields.pop("_persons", None)
    def _respectively_rows(self, text, tool, t, fields, since):
        """Paired lists under "respectively" are one call per pair.

        "Taylor Swift and Maroon 5, with 20 and 15 minutes respectively"
        states two argument sets whose items correspond by position.  Each
        field's stated values are collected by re-extracting with only that
        field masked, so a list is never consumed by another field's mask.
        A string the extractor kept whole is split at its source span, which
        keeps a trailing token ("Maroon 5") the stored value dropped.  Lists
        of different lengths are zipped with the shorter side broadcast.
        """
        low = text.lower()
        if "respectively" not in low:
            return None
        from core_py.call_plan import pair_lists, source_atoms
        head = text[:low.rindex("respectively")]
        lists = {}
        for field in t["fields"]:
            if str(field).startswith("_"):
                continue
            vals, rest = [], head
            for _ in range(self._MULTI_CREATE_CAP):
                got = self.extract(rest, tool).get(field)
                if got in (None, "", [], {}) or any(got == v for v in vals):
                    break
                vals.append(got)
                rest = _mask_bound(rest, [got])
            if len(vals) > 1:
                lists[field] = vals
        if not lists or max(len(v) for v in lists.values()) < 2:
            return None
        n = max(len(v) for v in lists.values())
        for field, vals in list(lists.items()):
            if len(vals) == 1 and isinstance(vals[0], str) and n > 1:
                atoms = source_atoms(head, vals[0])
                if len(atoms) == n:
                    lists[field] = atoms
        rows = pair_lists(lists)
        if len(rows) < 2:
            return None
        calls = []
        for row in rows:
            one = dict(fields)
            one.update(row)
            if any(not one.get(k) for k in REQ_FIELDS.get(tool, ())):
                return None
            calls.append(one)
        if len({json.dumps(c, sort_keys=True, default=str)
                for c in calls}) < 2:
            return None
        return self._run_many([text] * len(calls), calls, tool, t, since)
    def _distribute_create(self, text, tool, t, fields, since):
        """One request stating several argument sets for one call is
        several calls.

        "Find the factorial of 5, 10 and 15" and "6 ft/80 kg, also 5.6
        ft/60 kg" are one function invoked N times, not one merged call:
        the scalar pass binds the first set and the rest are read by
        extracting again from the sentence with the values already used
        masked out.  A field a later set omits is inherited from the first
        (a shared unit, city or flag).  Only specs that opt
        in with ``multi_call`` take this path: a record store's "and" is a
        list of records, and its own multi path already handles that.
        """
        if not t.get("multi_call") or getattr(self, "_multi_depth", 0):
            return None
        paired = (self._respectively_rows(text, tool, t, fields, since)
                  if hasattr(self, "_respectively_rows") else None)
        if paired is not None:
            return paired
        from core_py.call_plan import argument_lists, pair_lists
        base = {k: v for k, v in fields.items()
                if not str(k).startswith("_")}
        lists = argument_lists(self.extract, text, tool, base, t["fields"],
                               t.get("field_meta"),
                               cap=self._MULTI_CREATE_CAP)
        rows = pair_lists(lists)
        if len(rows) < 2:
            return None
        calls = []
        for row in rows:
            one = dict(fields)
            for k in t["fields"]:
                if row.get(k) is not None:
                    one[k] = row[k]
                elif base.get(k) is not None:
                    one[k] = base[k]
            calls.append(one)
        if len({json.dumps(c, sort_keys=True, default=str)
                for c in calls}) < 2:
            return None
        return self._run_many([text] * len(calls), calls, tool, t, since)
    def _create_multi(self, text, tool, t, fields, since):
        """Handle a create that names a list, or return None for the old path."""
        if t.get("verbs"):
            # a call-shaped tool is one function invocation: its commas
            # separate ARGUMENTS of that call ("a=1, b=2, c=3"), not
            # entries of a store. Splitting wrote one partial record per
            # argument and the call's own record lost all but the first.
            return None
        if getattr(self, "_multi_depth", 0) or t.get("confirm_create") \
                or t.get("unique_topic"):
            # A topic store holds one value per topic: its "and" is prose in
            # the value ("my motto is live and let live"), not a second entry.
            return None
        # A colon introduces the list itself ("add to my shopping list: milk,
        # eggs"): the head is the request and the tail is its entries, so the
        # head is not required to be an entry of its own.
        body = text
        m = re.match(r"^\s*[^:]+:\s*(.+)$", text, re.S)
        if m and len(list_chunks(m.group(1))) >= 2:
            body = m.group(1)
        pieces = list_chunks(body)
        if 2 <= len(pieces) <= self._MULTI_CAP \
                and not self._range_shaped(text, t):
            reads = [self._piece_fields(p, tool, t, fields, text)
                     for p in pieces]
            if all(self._piece_is_entry(tool, t, f) for f in reads):
                if t.get("verbs") and not self._pieces_repeat(reads, pieces, t):
                    # A call is one argument set, not one record per comma:
                    # "a=1, b=2, c=3" states three arguments of one call, and
                    # splitting it wrote three half-calls. Pieces that fill
                    # different fields are merged by falling through to the
                    # single-record path; only a field stated twice with
                    # different values ("convert 5 and 10 dollars") is more
                    # than one call.
                    return None
                if self._pieces_differ(reads, t):
                    return self._run_many(pieces, reads, tool, t, since)
        return self._repeated_slots(text, tool, t, fields, since)
    _MULTI_CAP = 32
    _MULTI_CREATE_CAP = 8
    _REPEATED_CALL_CAP = 4

    def _create_repeated_call(self, text, tool, t, fields, since):
        """One request that states the same call several times -> calls.

        "factorial of 5, 10 and 15", "BMI for 6 ft / 80 kg, also for 5.6
        ft / 60 kg" are one function invoked N times.  The splitter finds
        the partition where every span is a complete argument set; the
        largest such partition wins because a coarser one drops a value.
        """
        if getattr(self, "_multi_depth", 0) or t.get("confirm_create") \
                or not t.get("verbs"):
            return None
        req = [f for f in ((t.get("parameters") or {}).get("required") or [])
               if f in t["fields"]]
        if not req:
            return None
        # A repeated call repeats scalar arguments; a list/object argument
        # holds several values in one call, so the container binder owns it.
        props = (t.get("parameters") or {}).get("properties") or {}
        if any(str((props.get(f) or {}).get("type") or "").lower()
               not in ("integer", "number", "float", "boolean", "bool",
                       "string", "int") for f in req):
            return None
        if len(req) == 1 and not t["fields"][req[0]].startswith("number"):
            return None
        num_req = [f for f in req if t["fields"][f].startswith("number")]
        # One call may state several numeric arguments (atmospheric and gauge
        # pressure, net income/equity/dividends).  Repeated invocations only
        # start when the sentence carries more numeric values than the schema
        # has numeric properties, or enough explicit quoted values to fill
        # every string slot of at least two calls.
        num_props = sum(
            1 for meta in props.values()
            if str((meta or {}).get("type") or "").lower() in (
                "integer", "number", "float", "double", "int"))
        num_vals = len(re.findall(r"\d[\d,]*(?:\.\d+)?", text))
        str_req = [f for f in req
                   if not t["fields"][f].startswith(("number", "boolean"))
                   and not str((props.get(f) or {}).get("type") or ""
                               ).lower().startswith(("array", "list"))]
        quoted_n = len(re.findall(r"['\"][^'\"]+['\"]", text))
        if num_vals <= num_props and quoted_n < 2 * max(1, len(str_req)):
            return None
        bounds = sorted({m.end() for m in re.finditer(
            r"(?<!\d),(?!\d)|;|\band\b|\bthen\b|\balso\b|\brespectively\b",
            text, re.I)})
        bounds = [b for b in bounds if 0 < b < len(text)]
        if len(bounds) < 1:
            return None
        best = None
        from itertools import combinations
        k_max = min(self._REPEATED_CALL_CAP, len(bounds) + 1)
        for k in range(k_max, 1, -1):
            for cuts in combinations(bounds, k - 1):
                spans, start = [], 0
                for cut in cuts:
                    spans.append(text[start:cut].strip(" ,;."))
                    start = cut
                spans.append(text[start:].strip(" ,;."))
                if any(not s for s in spans):
                    continue
                if any(len(re.findall(r"\d+(?:\.\d+)?", s)) < len(num_req)
                       for s in spans):
                    continue
                reads = [self.extract(s, tool) for s in spans]
                if any(any(r.get(f) in (None, "", [], {}) for f in req)
                       for r in reads):
                    continue
                bad = False
                for span, read in zip(spans, reads):
                    for f in req:
                        v = read.get(f)
                        if not isinstance(v, str):
                            continue
                        s_low = span.lower()
                        low = v.lower()
                        if low not in s_low:
                            bad = True
                            break
                        if '"%s"' % low not in s_low \
                                and "'%s'" % low not in s_low \
                                and re.search(r"\b(?:a|an|the|me|my|with|"
                                              r"for|of|to|and|is|in|on|at)\b",
                                              v, re.I):
                            bad = True
                            break
                        p0 = s_low.find(low)
                        for f2 in req:
                            if f2 == f or not isinstance(read.get(f2), str):
                                continue
                            low2 = read[f2].lower()
                            p1 = s_low.find(low2)
                            if p0 < p1 + len(low2) and p1 < p0 + len(low):
                                bad = True
                                break
                        if bad:
                            break
                    if bad:
                        break
                if bad:
                    continue
                keys = {json.dumps({f: r.get(f) for f in t["fields"]},
                                   sort_keys=True, default=str)
                        for r in reads}
                if len(keys) < 2:
                    continue
                best = (spans, reads)
                break
            if best is not None:
                break
        if best is None:
            return None
        spans, reads = best
        return self._run_many(spans, reads, tool, t, since)
