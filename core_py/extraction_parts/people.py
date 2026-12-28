"""People half of ExtractionMixin."""
from core_py.loud import fell_back as _fell_back
from core_py.extraction_parts.common import *  # noqa: F401,F403
from core_py.extraction_parts.common import (_ALIAS_STOP, _ALNUM_RX, _AMOUNT, _FIGURE_RX, _NOT_A_PERSON, _NUMBER_RX, _UNIT_RE, _VALUE_STOP, _VALUE_STOP_START, _WORD_NUM_START, _measure_at, _noun_rx, _number_of, _one_slip, _target_unit, _title_tokens, _unit_factor)  # noqa: F401


class PeopleMixin:
    def _known_persons(self):
        known = []
        # Which fields hold a person is the tool's own declaration
        # (`person_fields` in its registry entry), never this engine's guess:
        # a new tool that records people joins the snap set by adding one
        # key to its spec, not by editing this loop.
        for tool, spec in (getattr(self, "tools", None) or {}).items():
            person_fields = (spec or {}).get("person_fields") or ()
            if not person_fields:
                continue
            try:
                recs = self._load(tool) or []
            except Exception:
                _fell_back()
                continue
            for rec in recs:
                for k in person_fields:
                    v = rec.get(k)
                    if isinstance(v, str) and v.strip() and v not in known:
                        known.append(v.strip())
        return known
    def _snap_person(self, name):
        # ALL-CAPS typing is shouting, not a new casing of the name.
        if name.isupper() and len(name) > 1:
            name = re.sub(r"[A-Z]+(?:-[A-Z]+)*",
                          lambda m: "-".join(p.capitalize()
                                             for p in m.group(0).split("-")),
                          name)
        # "assign it to me" means the present user, not a person literally
        # named "me"; every person field gets the same alias.
        if str(name).strip().lower() in ("me", "myself", "my self"):
            user = str(getattr(self, "user", "") or "").strip()
            return user or name
        known = self._known_persons()
        for k in known:
            if k.lower() == name.lower():
                return k
        snapped = self._fuzzy_unique(name, known) if known else None
        return snapped or name
    def _person_clean(self, name):
        """Drop grammar and dates that a capitalised multi-word match picked up.

        "with Ana Monday" names Ana, not a person called "Ana Monday"; the
        anchor regex keeps capitalized words together, and this is where a
        word that is a date or a stop word ends the name.
        """
        out = []
        for word in str(name).split():
            low = word.lower()
            if low in DATE_WORDS or low in WEEK or low in _NOT_A_PERSON:
                break
            out.append(word)
        return " ".join(out)
    def ex_person(self, text):
        names = self._person_names(text)
        return self._snap_person(names[0]) if names else None
    def ex_person_all(self, text):
        """Every person named in the request: the 'with X' anchor plus any
        'and Y' / ', Y' continuations. Multi-person questions are conditions
        that must ALL hold ('with Nina and Leo' is a joint meeting)."""
        return self._person_names(text)
    def _person_names(self, text):
        """People named after the 'with' anchor, in the case they were typed.

        A capital is tried first, because it is the product's oldest signal that
        a token is a name. It is not the only signal, and treating it as the
        only one cost the person their own words: `schedule a meeting with isla`
        matched nothing, so `who` stayed empty and the meeting was written for
        nobody - a record that answers a narrower request than the one made, in
        silence. The anchor is what says the next token is who the meeting is
        with, so a lower-case token counts unless it is one of the words that
        never names a person.
        """
        names = []
        m = RE_PERSON.search(text)
        if m:
            names.append(self._person_clean(m.group(1)))
            rest = text[m.end():]
        else:
            # a slipped anchor ("withh Leo", "wih Marco") still names the
            # person after it: one edit from "with" before a capitalised
            # name that is not an ordinary word.
            fm = None
            for cand in re.finditer(r"\b([A-Za-z]{2,6})\s+"
                                    r"([A-ZÀ-ÖØ-Þ][^\W\d_]+)", text):
                if cand.group(1).lower() != "with" \
                        and self._edit_le(cand.group(1).lower(), "with", 1) \
                        and cand.group(2).lower() not in _NOT_A_PERSON:
                    fm = cand
                    break
            if fm:
                names.append(fm.group(2))
                rest = text[fm.end():]
                m = fm
            else:
                m = RE_PERSON_ANY.search(text)
                if not m or m.group(1).lower() in _NOT_A_PERSON:
                    return names
                names.append(m.group(1))
                rest = text[m.end():]
        # Continuations are scanned through the rest of the sentence, not
        # only at its start: "with Ana on Monday and Pablo on Wednesday"
        # names Pablo after a date, and stopping at the first non-name token
        # dropped him from the record and from every later answer about it.
        # A word that reads as a date is never a person here, however it is
        # capitalised ("and Wednesday").
        while rest:
            m2 = re.search(r"(?:\s*,\s*(?:and\s+)?|\s+and\s+)"
                           r"([^\W\d_]{2,})", rest)
            if not m2:
                break
            word = m2.group(1)
            rest = rest[m2.end():]
            if word.lower() in DATE_WORDS or word.lower() in WEEK \
                    or word.lower() in _NOT_A_PERSON:
                continue
            # A continuation is a name when it is capitalised or already known;
            # a lower-case word after "and" is far more often a second item
            # ("with Ana and milk") than a person.
            known = {k.lower() for k in self._known_persons()}
            if word[:1].isupper() or word.lower() in known:
                names.append(word)
        return [self._snap_person(n) for n in names]
    def ex_place(self, text):
        m = RE_PLACE.search(text)
        if not m:
            return None
        p = (m.group(1) or m.group(2)).strip()
        for stop in (" on ", " at ", " with ", " to ", " for ", " from "):
            p = p.split(stop)[0].strip()
        rm = re.match(r"room\s+([a-z])$", p.lower())
        if rm:
            p = "Room %s" % rm.group(1).upper()
        return p
