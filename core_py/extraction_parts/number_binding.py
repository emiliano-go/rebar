"""Number, unit, alias and positional binding for the extraction engine.

Split out of ``engine.py`` so each binding pass is a cohesive, testable
helper instead of one 455-line method. ``EngineMixin._extract_number_binding``
keeps its public signature and delegates here; the ordering of the passes is
part of the contract and is documented in :meth:`NumberBinding.run`.
"""
from __future__ import annotations

import math
import re

from core_py.extraction_parts.common import (
    RE_FIGURE_SCI,
    RE_ISO,
    RE_MONEY,
    RE_TIME,
    _ALIAS_STOP,
    _NUMBER_RX,
    _WORD_NUM_START,
    _number_of,
    _target_unit,
    _unit_factor,
    named_fill,
    number_value,
    percent_adjust,
    word_number,
)
from core_py.extraction_values import _DIM_WORDS, in_brackets

# Calendar lengths a relative period maps to, and the factor that turns
# days into the seconds most duration fields declare.
_SECONDS_PER_DAY = 86400.0
_RELATIVE_PERIOD_DAYS = {"week": 7, "month": 30, "year": 365}

_ORDER_FIRST = frozenset("""
start begin min minimum lower low from source initial first oldest earliest
""".split())
_ORDER_SECOND = frozenset("""
end stop max maximum upper high to target final last newest latest
""".split())


def _slot_order_rank(name):
    """0 for a leading slot, 1 for a trailing one, 2 otherwise.

    A sentence states an ordered pair in order ("from 1871 to 1945"), so
    the start slot must take the first number even when the registry
    stores fields alphabetically.
    """
    toks = set(re.split(r"[_ ]+", name.lower()))
    first = bool(toks & _ORDER_FIRST)
    second = bool(toks & _ORDER_SECOND)
    if first and not second:
        return 0
    if second and not first:
        return 1
    return 2


class NumberBinding:
    """One run of the number-binding passes over a single tool call.

    The instance owns the mutable ``out`` mapping and the progressively
    stripped text, so every pass reads and writes the same state the old
    monolithic method did.
    """

    def __init__(self, ctl, t, text, out, stripped):
        self.ctl = ctl
        self.t = t
        self.text = text
        self.out = out
        self.stripped = stripped
        self.lenient_meta = t.get("field_meta") or {}
        self.missing_num = [
            f for f, fty in t["fields"].items()
            if "@" in fty and fty.split("@", 1)[0] == "number" and f not in out
        ]

    # -- orchestration -------------------------------------------------
    def run(self):
        """Run every pass in the original order and return the stripped text."""
        named_fill(self.t, self.out, self.stripped, _ALIAS_STOP)
        desc_sets, meta = self._collect_missing_numeric()
        meta = self._bind_unique_unit_dimensions(meta)
        # ``meta`` is the metadata of the last field visited by the pass
        # above. The alias pass historically read that leaked variable, so
        # it is threaded through explicitly to keep the same percent
        # adjustment for a figure that follows an alias.
        self._bind_description_aliases(desc_sets, meta)
        self._bind_unit_aware()
        self._bind_relative_period()
        # positional fill (call tools only): the declaration order is the
        # position, so model CRUD tools stay strictly named-field
        if self.t.get("verbs"):
            self._fill_positional()
        self._normalize_clock_hours()
        self._normalize_percent_rates()
        self._extract_typed_fields()
        return self.stripped

    # -- helpers -------------------------------------------------------
    def _meta(self, field):
        return (self.lenient_meta.get(field)
                if isinstance(self.lenient_meta, dict) else None)

    def _description(self, field):
        return str((self._meta(field) or {}).get("description") or "").lower()

    def _collect_missing_numeric(self):
        """Descriptive words each missing numeric field may be bound by.

        Returns the per-field word sets and the last field metadata the
        loop assigned (the alias pass consumes it for percent handling).
        """
        desc_sets = {}
        meta = None
        for f in self.missing_num:
            meta = self._meta(f)
            desc = str((meta or {}).get("description") or "").lower()
            desc_sets[f] = {
                w for w in re.findall(r"[a-z]+", desc)
                if len(w) >= 4 and w not in _ALIAS_STOP}
        return desc_sets, meta

    def _other_field_follows(self, field, pos):
        """True when the number at pos is directly followed by another
        missing argument's name ("10 years" is years, not the field
        whose description merely mentions a year)."""
        wm = re.match(r"\s*([A-Za-z][\w-]*)", self.stripped[pos:])
        if not wm:
            return False
        w = wm.group(1).lower()
        for g in self.missing_num:
            if g == field or g in self.out:
                continue
            for gt in re.split(r"[_ ]+", g.lower()):
                if len(gt) >= 3 and (w.startswith(gt[:5])
                                     or gt.startswith(w[:5])):
                    return True
        return False

    def _bind_unique_unit_dimensions(self, meta):
        """Bind a figure whose unit dimension has exactly one missing owner.

        A number carrying a unit the description names is that field's:
        "for 5 seconds" is the duration, "2 m/s^2" the acceleration. Only
        when one missing field owns the dimension, so two time fields are
        never guessed between.
        """
        unit_owner = {}
        for f in self.missing_num:
            meta = self._meta(f)
            tgt = _target_unit(meta)
            if tgt:
                unit_owner.setdefault(tgt[0], []).append((f, tgt))
        for _dim, owners in unit_owner.items():
            if len(owners) != 1:
                continue
            f, tgt = owners[0]
            if f in self.out:
                continue
            for m in re.finditer(
                    r"(%s)\s*([A-Za-z\u00b5\u03bc]{1,5})\b"
                    % RE_FIGURE_SCI, self.stripped, re.I):
                uf = _unit_factor(m.group(2))
                if not uf or uf[0] != tgt[0]:
                    continue
                v = number_value(m.group(1))
                if v is None:
                    continue
                conv = v * uf[1] / tgt[1]
                self.out[f] = (int(round(conv))
                               if abs(conv - round(conv)) < 1e-9
                               else round(conv, 12))
                self.stripped = (self.stripped[:m.start()] + " "
                                 + self.stripped[m.end():])
                break
        return meta

    def _bind_description_aliases(self, desc_sets, meta):
        """Bind a figure next to a descriptive word owned by one field."""
        for field in list(self.missing_num):
            if field in self.out:
                continue
            aliases = []
            for w in desc_sets.get(field, set()):
                stem = w[:5] if len(w) >= 5 else w
                owners = [g for g in self.missing_num
                          if g not in self.out and any(
                              x.startswith(stem)
                              for x in desc_sets.get(g, set()))]
                if owners == [field]:
                    aliases.append(w)
            # the field's own name outranks a word it merely shares with
            # its description: "10 years" is years, not the compounding
            # frequency whose description mentions a year
            own = {w for w in re.findall(r"[a-z]+", field.replace("_", " "))
                   if len(w) >= 3}
            aliases.sort(key=lambda w: (0 if w in own else 1, -len(w)))
            for alias in aliases:
                stem = alias[:5] if len(alias) >= 5 else alias
                rx = re.escape(stem) + r"\w*"
                num_end = None
                m = re.search(
                    r"(?<![A-Za-z0-9^/])(%s)\s+%s\b"
                    % (RE_FIGURE_SCI, rx), self.stripped, re.I)
                num = m.group(1) if m else None
                if m is not None:
                    num_end = m.end(1)
                if m is None:
                    m = re.search(
                        r"\b%s\s+((?:of|is|to|at|from|in|for|equals?|=|:)\s*)?"
                        r"(%s)" % (rx, RE_FIGURE_SCI), self.stripped, re.I)
                    if m is not None:
                        num = m.group(2)
                        num_end = m.end(2)
                        conn = (m.group(1) or "").strip().lower()
                        # A measure word ("temperature at 30", "5 seconds")
                        # may attach through any connector. An ordinary
                        # noun only names the argument through a strong
                        # one: "water at 30" is a substance and a
                        # temperature, not the specific heat capacity.
                        if not (_unit_factor(alias)
                                or alias in _DIM_WORDS) \
                                and conn not in ("of", "is", "to", "equals",
                                                 "equal", "=", ":"):
                            m = None
                if m is None:
                    continue
                v = number_value(num)
                if v is None:
                    continue
                if num_end is not None and alias not in own \
                        and self._other_field_follows(field, num_end):
                    continue
                # the percent sign is part of the value: a rate field
                # takes 7% as 0.07, a percentage field keeps 7
                v, _pct = percent_adjust(v, self.stripped[m.end():], meta)
                self.out[field] = int(v) if v == int(v) else v
                self.stripped = (self.stripped[:m.start()] + " "
                                 + self.stripped[m.end():])
                break

    def _bind_unit_aware(self):
        """Bind figures by the unit dimension a description names.

        A description that names its unit ("in seconds", "meters/second")
        is the contract for what a number carrying that unit means. These
        run before positional order, which otherwise hands "5 seconds" and
        "10 meters/second" to whichever field is declared first (a
        measured swap: initial_velocity=5, time=10).
        """
        for field in list(self.missing_num):
            if field in self.out:
                continue
            meta = self._meta(field)
            desc = self._description(field)
            # A figure carrying any unit of the field's own dimension is
            # that field's: "3 minutes" for a length in seconds is 180.
            tgt = _target_unit(meta)
            if tgt:
                owners = [g for g in self.missing_num
                          if g != field and g not in self.out
                          and _target_unit(self._meta(g))
                          and _target_unit(self._meta(g))[0] == tgt[0]]
                if not owners:
                    for m in re.finditer(
                            r"(%s)\s*([A-Za-z\u00b5\u03bc]{1,5})\b"
                            % RE_FIGURE_SCI, self.stripped, re.I):
                        uf = _unit_factor(m.group(2))
                        if not uf or uf[0] != tgt[0]:
                            continue
                        v = number_value(m.group(1))
                        if v is None:
                            continue
                        conv = v * uf[1] / tgt[1]
                        self.out[field] = (int(round(conv))
                                           if abs(conv - round(conv)) < 1e-9
                                           else round(conv, 12))
                        self.stripped = (self.stripped[:m.start()] + " "
                                         + self.stripped[m.end():])
                        break
            if field in self.out:
                continue
            # a unit word inside a compound ("m/s^2") is not this field's
            # single unit: the gravity constant must not read "100 m" as
            # its value just because its description spells metres
            words = sorted({w for w in re.findall(
                r"(?<![\w/^])([a-z\u00b5\u03bc]+)(?![\w/^])", desc)
                if _unit_factor(w)}, key=len, reverse=True)
            for w in words:
                m = re.search(r"(%s)\s*%s\b" % (RE_FIGURE_SCI, re.escape(w)),
                              self.stripped, re.I)
                if m is None:
                    continue
                v = number_value(m.group(1))
                if v is None:
                    continue
                self.out[field] = int(v) if v == int(v) else v
                self.stripped = (self.stripped[:m.start()] + " "
                                 + self.stripped[m.end():])
                break

    def _bind_relative_period(self):
        """A relative period is a duration: "the next week" is seven days."""
        rel = re.search(r"\bnext\s+(week|month|year)\b", self.text, re.I)
        if not rel:
            return
        days = _RELATIVE_PERIOD_DAYS[rel.group(1).lower()]
        for field in self.missing_num:
            if field in self.out:
                continue
            tgt = _target_unit(self._meta(field))
            if not tgt or tgt[0] != "time":
                continue
            owners = [g for g in self.missing_num if g not in self.out
                      and _target_unit(self._meta(g))
                      and _target_unit(self._meta(g))[0] == "time"]
            if len(owners) != 1:
                continue
            self.out[field] = round(days * _SECONDS_PER_DAY / tgt[1], 12)

    def _declared_default(self, field, ftype):
        """True when the API already declares a default of this field's type.

        A parameter with a declared default already has the value the API
        uses when the sentence omits it: an unclaimed number in the prose
        must not overwrite it ("two charged bodies" is a count, not the
        Coulomb constant).
        """
        fmeta = self._meta(field)
        if not isinstance(fmeta, dict):
            return False
        raw = fmeta.get("default")
        if raw in (None, ""):
            dm = re.search(
                r"\bdefaults?\s+(?:is|to|of)?\s*['\"]?"
                r"([A-Za-z0-9_.\-/\u00b3\u00b2]+)",
                str(fmeta.get("description") or ""), re.I)
            raw = dm.group(1).rstrip(".") if dm else None
        if raw in (None, ""):
            return False
        # only a default of this field's own type is a value the API
        # already has; "default to today" for a day count is prose, and
        # the sentence's "three days" is the argument
        if ftype.startswith("number@"):
            return number_value(str(raw)) is not None
        return True

    def _fill_positional(self):
        """Give unclaimed numbers to unfilled numeric fields in order.

        The declaration order is the position ("gcd of 12 and 18" ->
        num1=12, num2=18).
        """
        todo = [
            f for f, fty in self.t["fields"].items()
            if "@" in fty and fty.split("@", 1)[0] == "number"
            and f not in self.out and not self._declared_default(f, fty)
        ]
        # Ordered slots take the numbers in the order the sentence states
        # them: "from 1871 to 1945" is start=1871, end=1945, not whichever
        # field the schema declares first.
        todo.sort(key=_slot_order_rank)
        # a figure already stored in another field is spoken for
        used_vals = {str(v).strip().lower() for v in self.out.values()
                     if not isinstance(v, (dict, list, int, float))}
        while todo:
            dm = _NUMBER_RX.search(self.stripped)
            if dm is None:
                break
            # a figure in a bracketed list belongs to an array argument,
            # not to the next scalar: "[10, 15] ... alpha 0.05" keeps 0.05
            # for alpha
            if in_brackets(self.stripped, dm.span()):
                _open = self.stripped.rfind("[", 0, dm.start())
                _close = self.stripped.find("]", dm.end())
                if _open >= 0 and _close > _open and len(
                        _NUMBER_RX.findall(self.stripped[_open:_close])) >= 2:
                    self.stripped = (self.stripped[:dm.start()] + " "
                                     + self.stripped[dm.end():])
                    continue
            v = _number_of(dm)
            if v is None or str(v).strip().lower() in used_vals:
                self.stripped = (self.stripped[:dm.start()] + " "
                                 + self.stripped[dm.end():])
                continue
            f = todo.pop(0)
            meta = self._meta(f)
            desc = self._description(f)
            tail = self.stripped[dm.end():]
            # the percent sign and the hour suffix are part of the value
            v, extra = percent_adjust(v, tail, meta)
            # "2 pi" is two times pi, not the integer two
            pim = re.match(r"\s*(?:\u03c0|\bpi\b)", tail[extra:], re.I)
            if pim and isinstance(v, (int, float)):
                v = v * math.pi
                extra += pim.end()
                dpm = re.search(
                    r"(\d+|one|two|three|four|five|six|seven|eight)"
                    r"\s*decimal places?", desc)
                if dpm:
                    wn = word_number(dpm.group(1))
                    n = int(dpm.group(1)) if dpm.group(1).isdigit() \
                        else (wn[0] if wn else None)
                    if n is not None:
                        v = round(v, int(n))
            hm = re.match(r"\s*(am|pm)\b", tail[extra:], re.I)
            hint = f + " " + desc
            if hm and re.search(r"\b(?:hour|time|clock|open|closing"
                                r"|close)\b", hint):
                h = int(v) % 12
                if hm.group(1).lower() == "pm":
                    h += 12
                v = h
                extra += hm.end()
            self.out[f] = v
            used_vals.add(str(v).strip().lower())
            self.stripped = (self.stripped[:dm.start()] + " "
                             + self.stripped[dm.end() + extra:])
        # A written-out number is weaker evidence than a figure, but a
        # nearby noun naming exactly one field is strong: "two nights",
        # "three days", "ten events". It runs over every missing numeric
        # field, including one with a declared default: an explicit
        # count in the sentence outranks the API default.
        wtodo = [f for f in self.missing_num if f not in self.out]
        while wtodo:
            wm = _WORD_NUM_START.search(self.stripped)
            if wm is None:
                break
            wn = word_number(self.stripped[wm.start():])
            if wn is None:
                self.stripped = (self.stripped[:wm.start()] + " "
                                 + self.stripped[wm.end():])
                continue
            v, used = wn
            tail = self.stripped[wm.start() + used:]
            picked = None
            # a unit right after the number decides first
            um = re.match(r"\s*([A-Za-z\u00b5\u03bc]{1,12})\b", tail)
            noun = um.group(1).lower() if um else ""
            if noun:
                uf = _unit_factor(noun)
                if uf:
                    owners = []
                    for f in wtodo:
                        tgt = _target_unit(self._meta(f))
                        if tgt and tgt[0] == uf[0]:
                            owners.append((f, tgt))
                    if len(owners) == 1:
                        f, tgt = owners[0]
                        picked = (f, v * uf[1] / tgt[1])
            if picked is None and re.search(
                    r"\btop\s*$", self.stripped[:wm.start()], re.I):
                # "top three plants" states how many results to keep
                owners = []
                for f in wtodo:
                    hint = (f.replace("_", " ") + " "
                            + str((self._meta(f) or {}).get("description")
                                  or "")).lower()
                    if re.search(r"\b(?:top|count|number|results?"
                                 r"|limit)\b", hint):
                        owners.append(f)
                if len(owners) == 1:
                    picked = (owners[0], v)
            if picked is None:
                window = []
                for wm2 in re.finditer(r"[A-Za-z][A-Za-z_-]*", tail):
                    window.append(wm2.group(0).lower())
                    if len(window) >= 4:
                        break
                for cand_noun in window:
                    if cand_noun in _ALIAS_STOP:
                        continue
                    matches = []
                    for f in wtodo:
                        words = set(re.findall(
                            r"[a-z]+", f.replace("_", " ") + " "
                            + str((self._meta(f) or {}).get("description")
                                  or "").lower()))
                        if any(w.startswith(cand_noun[:4])
                               or cand_noun.startswith(w[:4])
                               for w in words if len(w) >= 3):
                            matches.append(f)
                    if len(matches) == 1:
                        picked = (matches[0], v)
                        break
            if picked is None:
                self.stripped = (self.stripped[:wm.start()] + " "
                                 + self.stripped[wm.end():])
                continue
            f, val = picked
            self.out[f] = int(val) if float(val).is_integer() else val
            wtodo.remove(f)
            self.stripped = (self.stripped[:wm.start()] + " "
                             + self.stripped[wm.start() + used:])

    def _normalize_clock_hours(self):
        """A clock hour written in prose is 12-hour: 11 PM is 23."""
        for field, v in list(self.out.items()):
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not 1 <= v <= 12:
                continue
            hint = (field + " "
                    + str((self._meta(field) or {}).get("description") or ""))
            if not re.search(r"\b(?:hour|time|clock|open|closing|close)\b",
                             hint, re.I):
                continue
            hm = re.search(r"\b%d\s*(am|pm)\b" % int(v), self.text, re.I)
            if hm:
                h = int(v) % 12
                if hm.group(1).lower() == "pm":
                    h += 12
                self.out[field] = h

    def _normalize_percent_rates(self):
        """A rate stated in percent is a fraction of one: 7% is 0.07."""
        for field, v in list(self.out.items()):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            desc = self._description(field)
            if not re.search(r"\b(?:rate|ratio|yield|growth|interest"
                             r"|discount|probability|odds)\b", desc) \
                    or re.search(r"\bpercent", desc):
                continue
            num = str(int(v)) if float(v).is_integer() else str(v)
            if re.search(r"(?<![\d.])%s\s*%%" % re.escape(num), self.text):
                self.out[field] = round(float(v) / 100.0, 12)

    def _extract_typed_fields(self):
        """Run the remaining non-numeric typed extractors over the text."""
        for field, ftype in self.t["fields"].items():
            if "@" in ftype or field in ("item", "title"):
                continue  # keyword fields resolved separately
            fn = getattr(self.ctl, "ex_" + ftype, None)
            if not fn:
                continue
            if ftype == "person":
                # "assign to me" is a first-person person value, not a
                # missing field because "me" is lowercase or a stop word.
                if re.search(r"\b(?:assign(?:ed)?\s+to|for)\s+"
                             r"(?:me|myself)\b", self.stripped, re.I):
                    user = str(getattr(self.ctl, "user", "") or "").strip()
                    if user:
                        self.out[field] = user
                        continue
                names = self.ctl.ex_person_all(self.stripped)
                if names:
                    self.out[field] = names[0]
                    if len(names) > 1:
                        self.out["_persons"] = names[1:]
                continue
            val = (fn(self.stripped, self.t) if ftype == "boolean"
                   else fn(self.stripped)) if ftype != "keyword" else None
            if val is not None:
                self.out[field] = val
                if ftype == "date":
                    self.stripped = RE_ISO.sub("", self.stripped)
                    # year first: "20/12/20" of "20/12/2026" left "26"
                    # only a year written as part of a date goes: every bare
                    # four-digit number used to, so "Acme 1200 due <date>" lost
                    # its amount
                    self.stripped = re.sub(
                        r"\b\d{1,2}/\d{1,2}/\d{4}\b"
                        r"|\b\d{1,2}/\d{1,2}/\d{2}\b"
                        r"|(?i:\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
                        r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?,?\s+(?:19|20)\d{2}\b)"
                        r"|(?i:\b(?:in|since|year|of)\s+(?:19|20)\d{2}(?![\d.,])\b)",
                        "", self.stripped)
                elif ftype == "time":
                    self.stripped = RE_TIME.sub("", self.stripped)
                elif ftype == "money":
                    self.stripped = RE_MONEY.sub("", self.stripped)
