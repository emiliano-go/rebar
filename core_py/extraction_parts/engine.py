"""Engine half of ExtractionMixin."""
from core_py.extraction_parts.common import *  # noqa: F401,F403
from core_py.extraction_parts.common import (_ALIAS_STOP, _ALNUM_RX, _AMOUNT, _FIGURE_RX, _NOT_A_PERSON, _NUMBER_RX, _UNIT_RE, _VALUE_STOP, _VALUE_STOP_START, _WORD_NUM_START, _measure_at, _noun_rx, _number_of, _one_slip, _target_unit, _title_tokens, _unit_factor)  # noqa: F401
from core_py.extraction_values import in_brackets, _DIM_WORDS
from core_py.extraction_roles import currency_roles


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


class EngineMixin:
    def extract(self, text, tool):
        """Extract every declared field of the tool from the text."""
        out = {}
        t = self.tools[tool]
        stripped = text
        stripped = self._extract_anchored(t, text, out, stripped)
        stripped = self._extract_structural(t, out, stripped)
        stripped = self._extract_number_binding(t, text, out, stripped)
        self._extract_finalize(t, text, tool, out, stripped)
        # Additive identifier pass: a value written beside the entity rather
        # than beside the parameter ("order #W2378156") is still that
        # argument. It only fills fields left empty, and only for fields that
        # hold text, so it can never rewrite an extracted value or put a
        # string into a number.
        import os as _os
        from core_py.argument_binding import bind_identifiers
        if _os.environ.get("REBAR_IDENT_BIND", "1") == "0":
            return out
        text_fields = {f: ft for f, ft in (t.get("fields") or {}).items()
                       if str(ft).split("@")[0] in ("value", "keyword")}
        if text_fields:
            names = set()
            for tool_name in self.tools:
                names.update(tool_name.split("_"))
            bind_identifiers(text_fields, out, text, exclude=names)
        return out
    def _extract_anchored(self, t, text, out, stripped):
        """Anchored/meta/date/year/unit readers; returns the stripped text."""
        # Quoted spans are explicit arguments by convention: an id, a path, a
        # code expression or a name is quoted precisely so the reader can tell
        # it apart from the prose around it ("company 'ABC Ltd.'"). They are
        # assigned FIRST, before any heuristic reader can consume the span or
        # take the slot: a guess must never outrank an explicit quote.
        self._quoted_fill(t, out, stripped)
        # a category slot reads its head noun's modifier before a generic
        # name copy can take the wrong phrase ("Thai food", "theft crimes")
        from core_py.extraction_bind import type_value as _type_value
        for _f in t["fields"]:
            if _f in out:
                continue
            _tv = _type_value(_f, stripped)
            if _tv:
                out[_f] = _tv
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            base, anchor = ftype.split("@", 1)
            if base != "value" or not (set(re.split(r"[_ ]+", anchor.lower()))
                                       & {"function", "expression", "formula",
                                          "equation", "polynomial"}):
                continue
            m = re.search(
                r"\b(?:function|polynomial|expression)\s+(?:is\s+)?"
                r"([A-Za-z0-9(][^,;]*?)"
                r"(?=\s+(?:from|between|using|at|for|with|where|over|on)\b"
                r"|[,;]|$)", text, re.I)
            if m is None:
                m = re.search(
                    r"\b(?:y|f\s*\(\s*x\s*\))\s*=\s*"
                    r"([A-Za-z0-9(][^,;]*?)"
                    r"(?=\s+(?:from|between|using|at|for|with|where|over|on)\b"
                    r"|[,;]|$)", text, re.I)
            if m is None:
                continue
            v = m.group(1).strip().rstrip(".")
            v = re.sub(r"\s+", " ", v).replace("^", "**")
            # the expression is the right-hand side: "function y = x^3"
            # declares x**3, not the assignment text
            v = re.sub(r"^[A-Za-z]\w*\s*(?:\([^)]*\))?\s*=\s*", "", v)
            if v:
                out[field] = v
        for field, ftype in t["fields"].items():
            if "@" not in ftype or field in out:
                continue
            base, anchor = ftype.split("@", 1)
            m = self._anchored(
                base, anchor, stripped,
                meta=((t.get("field_meta") or {}).get(field)
                      if isinstance(t.get("field_meta"), dict) else None))
            if m is None:
                continue
            if base == "value" and anchor.split("_")[-1] in (
                    "function", "expression", "formula", "equation") \
                    and isinstance(m[0], str):
                m = (m[0].replace("^", "**"), m[1], m[2])
            out[field] = m[0]
            stripped = stripped[:m[1]] + " " + stripped[m[2]:]
        # a date-valued slot reads the sentence's date in the format the
        # schema declares
        stripped = date_value_fill(self, t, out, stripped)
        # a clock time states its parts: the minutes slot of "6:30 PM" is
        # 30, not whatever other figure the sentence contains.
        clock = re.search(r"\b\d{1,2}:(\d{2})\b", stripped) \
            or re.search(r"\bhalf\s+past\b", stripped, re.I)
        if clock:
            minute = int(clock.group(1)) if clock.lastindex else 30
            for field in t["fields"]:
                if field in out:
                    continue
                toks = set(re.split(r"[_ ]+", field.lower()))
                if toks & {"minute", "minutes"}:
                    out[field] = minute
        # A year/date/season slot takes the four-digit year the sentence
        # states before any positional fill could hand it to an unrelated
        # number argument ("in 2022" is the year, not the land area).
        year_fields = []
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype \
                    or ftype.split("@", 1)[0] != "number":
                continue
            desc = str(((t.get("field_meta") or {}).get(field) or {})
                       .get("description") or "")
            if re.search(r"\b(?:year|date|season|month|day)s?\b",
                         field.replace("_", " ") + " " + desc, re.I):
                year_fields.append(field)
        # a period's start slot takes the first stated year, its end slot
        # the second, whatever order the registry lists the fields in
        year_fields.sort(key=_slot_order_rank)
        for field in year_fields:
            ym = re.search(r"\b(?:1[6-9]|20)\d{2}\b", stripped)
            if not ym:
                break
            out[field] = int(ym.group(0))
            stripped = stripped[:ym.start()] + " " + stripped[ym.end():]
        # schema-declared string candidates: enum values or quoted values
        # from a parameter description ("real"/"all", "list"/"dictionary")
        lenient_meta = t.get("field_meta") or {}
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            if ftype.split("@", 1)[0] != "value":
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            for cand in self._meta_candidates(meta):
                # one-letter declared values are symbols ("C" for C major),
                # not articles; everything else needs at least a word
                if len(cand) < 2 and not (len(cand) == 1 and cand.isupper()):
                    continue
                # the same stem match as a schema enum: "detail" finds
                # "detailed", "opening hours" finds "opening_hours"
                if self._enum_in_text(stripped, [cand]) is not None:
                    out[field] = cand
                    break
        # a field named *unit gets the measurement unit word from the
        # query ("radius 4 inches" -> unit inches; "10 units" -> units)
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            base, anchor = ftype.split("@", 1)
            if base == "value" and "currency" in anchor.lower():
                # the currency a money field is in ("20 euros", "$20"): the
                # field was declared but nothing filled it, so euros were
                # stored as a bare number. A pair of fields is a conversion:
                # the base is what the caller holds, the target what they
                # want, and both come from the one sentence's roles.
                cur_fields = [g for g, gt in t["fields"].items()
                              if "@" in gt
                              and gt.split("@", 1)[0] == "value"
                              and "currency" in gt.split("@", 1)[1].lower()]
                roles = currency_roles(stripped)
                for g in cur_fields:
                    if g in out:
                        continue
                    hint = g.lower()
                    if re.search(r"base|from|source|input", hint):
                        code = roles.get("base")
                    elif re.search(r"target|to|output|result", hint):
                        code = roles.get("target")
                    else:
                        # a single currency slot takes the first code
                        code = roles.get("base")
                    if code:
                        out[g] = code
                cv = currency_value(stripped)
                if cv:
                    rest = stripped[:cv[1]] + " " + stripped[cv[2]:]
                    # A word amount ("twenty five dollars") is only a money
                    # reading while the currency word is still attached to
                    # it; stripping first left "twenty five" and the amount
                    # field parsed nothing. Keep the text when removing the
                    # currency would destroy the only figure it has.
                    if self.ex_money(rest) is not None \
                            or RE_MONEY_BARE.search(rest):
                        stripped = rest
                continue
            if base != "value" or "unit" not in anchor.lower():
                continue
            fmeta = (lenient_meta.get(field)
                     if isinstance(lenient_meta, dict) else None)
            desc = str((fmeta or {}).get("description") or "")
            dm = re.search(
                r"\bdefaults?\s+(?:is|to|of)?\s*"
                r"(?:['\"]([^'\"]+)['\"]"
                r"|([A-Za-z0-9_.\-/\u00b3\u00b2]+"
                r"(?:\s+[A-Za-z0-9_.\-/\u00b3\u00b2]+){0,2}))",
                desc, re.I)
            default = ((dm.group(1) or dm.group(2)).rstrip(".") if dm
                       else (fmeta or {}).get("default"))
            if default is not None:
                default = re.split(r"\s+(?:if|for|when)\b", str(default),
                                   maxsplit=1)[0].rstrip(".")
            # An explicit compound unit ("km/h", "kg per m3") is the
            # answer's own unit and beats any single word.
            cm = re.search(r"\b([A-Za-z\u00b5\u03bc]{1,6})\s*(?:/|per\b)\s*"
                           r"([A-Za-z0-9\u00b3\u00b2\u00b5\u03bc]{1,6})\b",
                           stripped)
            if cm:
                out[field] = "%s/%s" % (cm.group(1).lower(),
                                       cm.group(2).lower())
                continue
            # one stated unit, attached to a quantity the sentence gives,
            # is the unit of the answer ("radius of 4 inches")
            stated = {m.group(1).lower() for m in _UNIT_RE.finditer(text)}
            if len(stated) == 1 and not (
                    default and "/" in str(default)):
                out[field] = stated.pop()
                continue
            # "in miles" states the unit the answer wants.
            im = re.search(r"\bin\s+([A-Za-z\u00b5\u03bc/\u00b3\u00b2]{1,10})\b",
                           text)
            if im and (_unit_factor(im.group(1).split("/")[0]) or "/" in
                       im.group(1)):
                out[field] = im.group(1).lower()
                continue
            if default not in (None, "") or re.search(
                    r"\bdefaults?\s+(?:is|to|of)\b", desc, re.I):
                # the declared default is the unit the API uses; a stray
                # measurement word in the sentence is a different slot's
                continue
            if "rating" in anchor.lower():
                um = re.search(r"\b(stars?|points?)\b", stripped, re.I) \
                    or _UNIT_RE.search(stripped)
            else:
                um = _UNIT_RE.search(stripped)
            if um:
                out[field] = um.group(1).lower()
        return stripped
    @staticmethod
    def _quoted_fill(t, out, text):
        """Quoted spans are explicit arguments, matched to their own label.

        A quote is written for one slot: "title 'David'" is the title even
        when another string field is declared first. The nearest field name
        before the quote claims it; leftovers go to remaining value fields
        in declaration order.
        """
        quoted = []
        for m in re.finditer(
                r"`([^`]+)`|\"([^\"]+)\"|(?<![A-Za-z])'(.{2,60}?)'"
                r"(?=\s|$|[.,;:!?])",
                text):
            v = (m.group(1) or m.group(2) or m.group(3) or "").strip()
            if not v:
                continue
            # a quote followed by a colon is a key, not a value
            if re.match(r"\s*:", text[m.end():m.end() + 3]):
                continue
            # a quote around the sentence itself is a repr of the request,
            # not an argument
            if m.start() <= 2 and len(v) >= 0.7 * len(text.strip()):
                continue
            quoted.append((v, m.start()))
        if not quoted:
            return
        taken = {str(x).strip().lower() for x in out.values()
                 if isinstance(x, str)}
        explicit = {v.lower() for v, _ in quoted}
        for v, pos in quoted:
            if v.lower() in taken:
                continue
            before = text[max(0, pos - 48):pos]
            best = None
            for f in t["fields"]:
                for tok in re.split(r"[_ ]+", f.lower()):
                    if len(tok) < 3:
                        continue
                    mm = list(re.finditer(r"\b%s\w*\b" % re.escape(tok),
                                          before, re.I))
                    if mm:
                        dist = len(before) - mm[-1].start()
                        if best is None or dist < best[0]:
                            best = (dist, f)
            if best is not None:
                # A quote is explicit: it wins over a heuristic span that
                # already took the slot, unless that span was itself quoted.
                old = out.get(best[1])
                if old is None or str(old).strip().lower() not in explicit:
                    out[best[1]] = v
                    taken.add(v.lower())
        rest_fields = [f for f, fty in t["fields"].items()
                       if f not in out and "@" in fty
                       and fty.split("@", 1)[0] == "value"]
        rest_quotes = [v for v, _ in quoted if v.lower() not in taken]
        for f, v in zip(rest_fields, rest_quotes):
            out[f] = v
            taken.add(v.lower())
    def _extract_structural(self, t, out, stripped):
        """Booleans, role values, shape readers and frequency; returns text."""
        for field, ftype in t["fields"].items():
            if field in out or not ftype.startswith("boolean@"):
                continue
            if self._bool_presence(ftype.split("@", 1)[1], stripped):
                out[field] = True
        # "started from rest" states a zero initial speed; leave the
        # phrase out of positional number filling.
        if re.search(r"\b(?:started\s+)?from\s+rest\b|\bat\s+rest\b",
                     stripped, re.I):
            for field, ftype in t["fields"].items():
                if field in out or "@" not in ftype:
                    continue
                base, anchor = ftype.split("@", 1)
                toks = set(re.split(r"[_ ]+", anchor.lower()))
                if base == "number" and "initial" in toks \
                        and toks & {"velocity", "speed"}:
                    out[field] = 0
            stripped = re.sub(
                r"\b(?:started\s+)?from\s+rest\b|\bat\s+rest\b",
                " ", stripped, flags=re.I)
        # "dropped from 100 m" states a zero initial speed: the object is
        # released, not thrown.
        if re.search(r"\b(?:dropped|falls?|fell|released)\b", stripped,
                     re.I):
            for field, ftype in t["fields"].items():
                if field in out or "@" not in ftype:
                    continue
                base, anchor = ftype.split("@", 1)
                toks = set(re.split(r"[_ ]+", anchor.lower()))
                if base == "number" and "initial" in toks \
                        and toks & {"velocity", "speed"}:
                    out[field] = 0
        # role-named string fields take their value from the matching
        # preposition ("from Sydney to Melbourne", "in Boston, MA")
        role_assign = []
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            base, anchor = ftype.split("@", 1)
            if base != "value":
                continue
            rv = self._role_value(anchor, stripped)
            if rv is not None:
                role_assign.append((field, rv))
        for field, rv in sorted(role_assign, key=lambda x: -x[1][1]):
            out[field] = rv[0]
            stripped = stripped[:rv[1]] + " " + stripped[rv[2]:]
        # A value whose shape names its own slot: a path is a path, a
        # chemical formula is a formula, a *DB name is a database.
        for field, ftype in t["fields"].items():
            if "@" not in ftype:
                continue
            base, _anchor = ftype.split("@", 1)
            if base != "value":
                continue
            cur = out.get(field)
            fmeta = ((t.get("field_meta") or {}).get(field) or {})
            key = (field + " " + str(fmeta.get("description") or "")).lower()
            _fname = set(re.split(r"[_ ]+", field.lower()))
            if (_fname & {"email", "mail", "to", "cc", "bcc", "recipient",
                          "sender", "from"}
                    or re.search(r"e-?mail\s+address|mailbox", key)):
                # an address argument is an address, not the person before
                # the @: "to John Doe at john.doe@example.com" binds the
                # mailbox.
                m = re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", stripped)
                if m and (cur is None or "@" not in str(cur)):
                    out[field] = m.group(0).rstrip(".")
                    stripped = (stripped[:m.start()] + " "
                                + stripped[m.end():])
                    continue
            if re.search(r"\b(?:path|file|filename|directory|url|uri)\b", key):
                m = re.search(
                    r"(?:[A-Za-z]:[\\/][^\s,;'\"]+"
                    r"|(?:~|\.{0,2})?/(?:[\w.-]+/)+[\w.-]+"
                    r"|[\w.-]+\.(?:csv|json|txt|tsv|xlsx?|xml|pdf))",
                    stripped)
                # a shape reader outranks a generic role guess: a value that
                # is not path-shaped is replaced by one that is
                if m and (cur is None
                          or not re.search(r"[/\\]|\.\w+$", str(cur))):
                    out[field] = m.group(0).strip(".,;?")
                    continue
            if re.search(r"\b(?:formula|compound|chemical|molecule)\b", key):
                m = re.search(r"\b(?:[A-Z][a-z]?\d*){2,}\b", stripped)
                if m and re.search(r"\d", m.group(0)) \
                        and (cur is None or not re.search(r"\d", str(cur))):
                    out[field] = m.group(0)
                    continue
            if re.search(r"\b(?:season|year_range|period|term)\b", key):
                # a season is a two-year span: "2019-2020 season" is the
                # range, not its first year.
                m = re.search(
                    r"\b((?:19|20)\d{2})\s*[-\u2013/]\s*((?:19|20)?\d{2})\b",
                    stripped)
                if m and (cur is None or "-" not in str(cur)):
                    out[field] = m.group(1) + "-" + m.group(2)
                    continue
            if re.search(r"\b(?:database|db)\b", key):
                m = re.search(r"\b([A-Za-z_][\w-]*DB)\b", stripped)
                if m and (cur is None
                          or not str(cur).strip().endswith("DB")):
                    out[field] = m.group(0)
        # Compounding frequency is a period name: "compounded quarterly"
        # is four times a year, "monthly" twelve.
        _freq = (("semi-annually", 2), ("quarterly", 4), ("monthly", 12),
                 ("weekly", 52), ("daily", 365), ("annually", 1),
                 ("yearly", 1))
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype \
                    or ftype.split("@", 1)[0] != "number":
                continue
            hint = (field + " " + str(
                ((t.get("field_meta") or {}).get(field) or {})
                .get("description") or "")).lower()
            if not re.search(r"compound|periods?\s+per", hint):
                continue
            for w, n in _freq:
                if re.search(r"\b%s\b" % w.replace("-", r"[- ]?"),
                             stripped, re.I):
                    out[field] = n
                    break
        return stripped
    def _extract_number_binding(self, t, text, out, stripped):
        """Alias/number/unit-aware/positional binding; returns text."""
        lenient_meta = t.get("field_meta") or {}
        named_fill(t, out, stripped, _ALIAS_STOP)
        # numeric fields the name anchor missed can be bound by a unique
        # descriptive word from their schema: "5 seconds" -> time,
        # "dropped from 100" -> height, "for 6 hours" -> duration.
        missing_num = [f for f, fty in t["fields"].items()
                       if "@" in fty and fty.split("@", 1)[0] == "number"
                       and f not in out]
        desc_sets = {}
        for f in missing_num:
            meta = (lenient_meta.get(f)
                    if isinstance(lenient_meta, dict) else None)
            desc = str((meta or {}).get("description") or "").lower()
            desc_sets[f] = {
                w for w in re.findall(r"[a-z]+", desc)
                if len(w) >= 4 and w not in _ALIAS_STOP}

        def _other_field_follows(field, pos):
            """True when the number at pos is directly followed by another
            missing argument's name ("10 years" is years, not the field
            whose description merely mentions a year)."""
            wm = re.match(r"\s*([A-Za-z][\w-]*)", stripped[pos:])
            if not wm:
                return False
            w = wm.group(1).lower()
            for g in missing_num:
                if g == field or g in out:
                    continue
                for gt in re.split(r"[_ ]+", g.lower()):
                    if len(gt) >= 3 and (w.startswith(gt[:5])
                                         or gt.startswith(w[:5])):
                        return True
            return False
        # A number carrying a unit the description names is that field's:
        # "for 5 seconds" is the duration, "2 m/s^2" the acceleration. Only
        # when one missing field owns the dimension, so two time fields are
        # never guessed between.
        _unit_owner = {}
        for f in missing_num:
            meta = (lenient_meta.get(f)
                    if isinstance(lenient_meta, dict) else None)
            tgt = _target_unit(meta)
            if tgt:
                _unit_owner.setdefault(tgt[0], []).append((f, tgt))
        for _dim, _owners in _unit_owner.items():
            if len(_owners) != 1:
                continue
            _f, _tgt = _owners[0]
            if _f in out:
                continue
            for _m in re.finditer(
                    r"(%s)\s*([A-Za-z\u00b5\u03bc]{1,5})\b"
                    % RE_FIGURE_SCI, stripped, re.I):
                _uf = _unit_factor(_m.group(2))
                if not _uf or _uf[0] != _tgt[0]:
                    continue
                _v = number_value(_m.group(1))
                if _v is None:
                    continue
                _conv = _v * _uf[1] / _tgt[1]
                out[_f] = (int(round(_conv))
                           if abs(_conv - round(_conv)) < 1e-9
                           else round(_conv, 12))
                stripped = stripped[:_m.start()] + " " + stripped[_m.end():]
                break
        for field in list(missing_num):
            if field in out:
                continue
            aliases = []
            for w in desc_sets.get(field, set()):
                stem = w[:5] if len(w) >= 5 else w
                owners = [g for g in missing_num
                          if g not in out and any(
                              x.startswith(stem)
                              for x in desc_sets.get(g, set()))]
                if owners == [field]:
                    aliases.append(w)
            # the field's own name outranks a word it merely shares with
            # its description: "10 years" is years, not the compounding
            # frequency whose description mentions a year
            _own = {w for w in re.findall(r"[a-z]+", field.replace("_", " "))
                    if len(w) >= 3}
            aliases.sort(key=lambda w: (0 if w in _own else 1, -len(w)))
            for alias in aliases:
                stem = alias[:5] if len(alias) >= 5 else alias
                rx = re.escape(stem) + r"\w*"
                num_end = None
                m = re.search(
                    r"(?<![A-Za-z0-9^/])(%s)\s+%s\b"
                    % (RE_FIGURE_SCI, rx), stripped, re.I)
                num = m.group(1) if m else None
                if m is not None:
                    num_end = m.end(1)
                if m is None:
                    m = re.search(
                        r"\b%s\s+((?:of|is|to|at|from|in|for|equals?|=|:)\s*)?"
                        r"(%s)" % (rx, RE_FIGURE_SCI), stripped, re.I)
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
                if num_end is not None and alias not in _own \
                        and _other_field_follows(field, num_end):
                    continue
                # the percent sign is part of the value: a rate field
                # takes 7% as 0.07, a percentage field keeps 7
                v, _pct = percent_adjust(v, stripped[m.end():], meta)
                out[field] = int(v) if v == int(v) else v
                stripped = stripped[:m.start()] + " " + stripped[m.end():]
                break
        # unit-aware bind: a description that names its unit ("in seconds",
        # "meters/second") is the contract for what a number carrying that
        # unit means. Read those before positional order, which otherwise
        # hands "5 seconds" and "10 meters/second" to whichever field is
        # declared first (a measured swap: initial_velocity=5, time=10).
        for field in list(missing_num):
            if field in out:
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            desc = str((meta or {}).get("description") or "").lower()
            # A figure carrying any unit of the field's own dimension is
            # that field's: "3 minutes" for a length in seconds is 180.
            tgt = _target_unit(meta)
            if tgt:
                owners = [g for g in missing_num
                          if g != field and g not in out
                          and _target_unit(
                              lenient_meta.get(g)
                              if isinstance(lenient_meta, dict) else None)
                          and _target_unit(
                              lenient_meta.get(g)
                              if isinstance(lenient_meta, dict) else None)[0]
                          == tgt[0]]
                if not owners:
                    for m in re.finditer(
                            r"(%s)\s*([A-Za-z\u00b5\u03bc]{1,5})\b"
                            % RE_FIGURE_SCI, stripped, re.I):
                        uf = _unit_factor(m.group(2))
                        if not uf or uf[0] != tgt[0]:
                            continue
                        v = number_value(m.group(1))
                        if v is None:
                            continue
                        conv = v * uf[1] / tgt[1]
                        out[field] = (int(round(conv))
                                      if abs(conv - round(conv)) < 1e-9
                                      else round(conv, 12))
                        stripped = (stripped[:m.start()] + " "
                                    + stripped[m.end():])
                        break
            if field in out:
                continue
            # a unit word inside a compound ("m/s^2") is not this field's
            # single unit: the gravity constant must not read "100 m" as
            # its value just because its description spells metres
            words = sorted({w for w in re.findall(
                r"(?<![\w/^])([a-z\u00b5\u03bc]+)(?![\w/^])", desc)
                if _unit_factor(w)}, key=len, reverse=True)
            for w in words:
                m = re.search(r"(%s)\s*%s\b" % (RE_FIGURE_SCI, re.escape(w)),
                              stripped, re.I)
                if m is None:
                    continue
                v = number_value(m.group(1))
                if v is None:
                    continue
                out[field] = int(v) if v == int(v) else v
                stripped = stripped[:m.start()] + " " + stripped[m.end():]
                break
        # a relative period is a duration: "the next week" is seven days
        rel = re.search(r"\bnext\s+(week|month|year)\b", text, re.I)
        if rel:
            days = {"week": 7, "month": 30, "year": 365}[
                rel.group(1).lower()]
            for field in missing_num:
                if field in out:
                    continue
                tgt = _target_unit(
                    lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
                if not tgt or tgt[0] != "time":
                    continue
                owners = [g for g in missing_num if g not in out
                          and _target_unit(
                              lenient_meta.get(g)
                              if isinstance(lenient_meta, dict) else None)
                          and _target_unit(
                              lenient_meta.get(g)
                              if isinstance(lenient_meta, dict) else None)[0]
                          == "time"]
                if len(owners) != 1:
                    continue
                out[field] = round(days * 86400.0 / tgt[1], 12)
        # positional fill (call tools only): unfilled anchored NUMBER
        # fields take the unclaimed numbers in appearance order ("gcd of
        # 12 and 18" -> num1=12, num2=18) - the declaration order is the
        # position. Model CRUD tools never declare verbs, so they stay
        # strictly named-field
        if t.get("verbs"):
            def _declared_default(f_, fty):
                # a parameter with a declared default already has the value
                # the API uses when the sentence omits it: an unclaimed
                # number in the prose must not overwrite it ("two charged
                # bodies" is a count, not the Coulomb constant).
                fmeta = (lenient_meta.get(f_)
                         if isinstance(lenient_meta, dict) else None)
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
                # only a default of this field's own type is a value the
                # API already has; "default to today" for a day count is
                # prose, and the sentence's "three days" is the argument
                if fty.startswith("number@"):
                    return number_value(str(raw)) is not None
                return True

            todo = [f_ for f_, fty in t["fields"].items()
                    if "@" in fty and fty.split("@", 1)[0] == "number"
                    and f_ not in out and not _declared_default(f_, fty)]
            # Ordered slots take the numbers in the order the sentence
            # states them: "from 1871 to 1945" is start=1871, end=1945,
            # not whichever field the schema declares first.
            todo.sort(key=_slot_order_rank)
            # a figure already stored in another field is spoken for
            used_vals = {str(v).strip().lower() for v in out.values()
                         if not isinstance(v, (dict, list, int, float))}
            while todo:
                dm = _NUMBER_RX.search(stripped)
                if dm is None:
                    break
                # a figure in a bracketed list belongs to an array argument,
                # not to the next scalar: "[10, 15] ... alpha 0.05" keeps 0.05
                # for alpha
                if in_brackets(stripped, dm.span()):
                    _open = stripped.rfind("[", 0, dm.start())
                    _close = stripped.find("]", dm.end())
                    if _open >= 0 and _close > _open and len(
                            _NUMBER_RX.findall(stripped[_open:_close])) >= 2:
                        stripped = (stripped[:dm.start()] + " "
                                    + stripped[dm.end():])
                        continue
                v = _number_of(dm)
                if v is None or str(v).strip().lower() in used_vals:
                    stripped = stripped[:dm.start()] + " " + stripped[dm.end():]
                    continue
                f_ = todo.pop(0)
                meta = (lenient_meta.get(f_)
                        if isinstance(lenient_meta, dict) else None)
                desc = str((meta or {}).get("description") or "").lower()
                tail = stripped[dm.end():]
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
                hint = f_ + " " + desc
                if hm and re.search(r"\b(?:hour|time|clock|open|closing"
                                    r"|close)\b", hint):
                    h = int(v) % 12
                    if hm.group(1).lower() == "pm":
                        h += 12
                    v = h
                    extra += hm.end()
                out[f_] = v
                used_vals.add(str(v).strip().lower())
                stripped = (stripped[:dm.start()] + " "
                            + stripped[dm.end() + extra:])
            # A written-out number is weaker evidence than a figure, but a
            # nearby noun naming exactly one field is strong: "two nights",
            # "three days", "ten events". It runs over every missing numeric
            # field, including one with a declared default: an explicit
            # count in the sentence outranks the API default.
            wtodo = [f_ for f_ in missing_num if f_ not in out]
            while wtodo:
                wm = _WORD_NUM_START.search(stripped)
                if wm is None:
                    break
                wn = word_number(stripped[wm.start():])
                if wn is None:
                    stripped = stripped[:wm.start()] + " " + stripped[wm.end():]
                    continue
                v, used = wn
                tail = stripped[wm.start() + used:]
                picked = None
                # a unit right after the number decides first
                um = re.match(r"\s*([A-Za-z\u00b5\u03bc]{1,12})\b", tail)
                noun = um.group(1).lower() if um else ""
                if noun:
                    uf = _unit_factor(noun)
                    if uf:
                        owners = []
                        for f_ in wtodo:
                            meta = (lenient_meta.get(f_)
                                    if isinstance(lenient_meta, dict)
                                    else None)
                            tgt = _target_unit(meta)
                            if tgt and tgt[0] == uf[0]:
                                owners.append((f_, tgt))
                        if len(owners) == 1:
                            f_, tgt = owners[0]
                            picked = (f_, v * uf[1] / tgt[1])
                if picked is None and re.search(
                        r"\btop\s*$", stripped[:wm.start()], re.I):
                    # "top three plants" states how many results to keep
                    owners = []
                    for f_ in wtodo:
                        meta = (lenient_meta.get(f_)
                                if isinstance(lenient_meta, dict) else None)
                        hint = (f_.replace("_", " ") + " "
                                + str((meta or {}).get("description")
                                      or "")).lower()
                        if re.search(r"\b(?:top|count|number|results?"
                                     r"|limit)\b", hint):
                            owners.append(f_)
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
                        for f_ in wtodo:
                            meta = (lenient_meta.get(f_)
                                    if isinstance(lenient_meta, dict)
                                    else None)
                            words = set(re.findall(
                                r"[a-z]+", f_.replace("_", " ") + " "
                                + str((meta or {}).get("description")
                                      or "").lower()))
                            if any(w.startswith(cand_noun[:4])
                                   or cand_noun.startswith(w[:4])
                                   for w in words if len(w) >= 3):
                                matches.append(f_)
                        if len(matches) == 1:
                            picked = (matches[0], v)
                            break
                if picked is None:
                    stripped = stripped[:wm.start()] + " " + stripped[wm.end():]
                    continue
                f_, val = picked
                out[f_] = int(val) if float(val).is_integer() else val
                wtodo.remove(f_)
                stripped = (stripped[:wm.start()] + " "
                            + stripped[wm.start() + used:])
        # A clock hour written in prose is 12-hour: 11 PM is 23.
        for field, v in list(out.items()):
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not 1 <= v <= 12:
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            hint = field + " " + str((meta or {}).get("description") or "")
            if not re.search(r"\b(?:hour|time|clock|open|closing|close)\b",
                             hint, re.I):
                continue
            hm = re.search(r"\b%d\s*(am|pm)\b" % int(v), text, re.I)
            if hm:
                h = int(v) % 12
                if hm.group(1).lower() == "pm":
                    h += 12
                out[field] = h
        # A rate stated in percent is a fraction of one: 7% is 0.07.
        for field, v in list(out.items()):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            desc = str((meta or {}).get("description") or "").lower()
            if not re.search(r"\b(?:rate|ratio|yield|growth|interest"
                             r"|discount|probability|odds)\b", desc) \
                    or re.search(r"\bpercent", desc):
                continue
            num = str(int(v)) if float(v).is_integer() else str(v)
            if re.search(r"(?<![\d.])%s\s*%%" % re.escape(num), text):
                out[field] = round(float(v) / 100.0, 12)
        for field, ftype in t["fields"].items():
            if "@" in ftype or field in ("item", "title"):
                continue  # keyword fields resolved separately
            fn = getattr(self, "ex_" + ftype, None)
            if not fn:
                continue
            if ftype == "person":
                # "assign to me" is a first-person person value, not a
                # missing field because "me" is lowercase or a stop word.
                if re.search(r"\b(?:assign(?:ed)?\s+to|for)\s+"
                             r"(?:me|myself)\b", stripped, re.I):
                    user = str(getattr(self, "user", "") or "").strip()
                    if user:
                        out[field] = user
                        continue
                names = self.ex_person_all(stripped)
                if names:
                    out[field] = names[0]
                    if len(names) > 1:
                        out["_persons"] = names[1:]
                continue
            val = (fn(stripped, t) if ftype == "boolean"
                   else fn(stripped)) if ftype != "keyword" else None
            if val is not None:
                out[field] = val
                if ftype == "date":
                    stripped = RE_ISO.sub("", stripped)
                    # year first: "20/12/20" of "20/12/2026" left "26"
                    stripped = re.sub(
                        r"\b\d{1,2}/\d{1,2}/\d{4}\b"
                        r"|\b\d{1,2}/\d{1,2}/\d{2}\b|\b\d{4}\b",
                        "", stripped)
                elif ftype == "time":
                    stripped = RE_TIME.sub("", stripped)
                elif ftype == "money":
                    stripped = RE_MONEY.sub("", stripped)
        return stripped
    @staticmethod
    def _enum_in_text(text, choices):
        """The declared value the sentence mentions, longest match first.

        A token matches on a shared prefix of at least four characters, so
        "detail" finds "detailed" and "hours" finds "opening_hours"; every
        token of a multiword value must match.
        """
        words = re.findall(r"[a-z0-9]+", text.lower())
        best = None
        for ch in choices:
            toks = [x for x in re.split(r"[_ \-/]+", str(ch).lower()) if x]
            if not toks:
                continue
            pos, hit = None, True
            for tok in toks:
                stem = tok[:5] if len(tok) >= 5 else tok
                found = None
                for w in words:
                    if len(stem) >= 4 and len(w) >= 4 and (
                            w.startswith(stem) or stem.startswith(w[:4])):
                        found = w
                        break
                    if w == tok:
                        found = w
                        break
                if found is None:
                    hit = False
                    break
                if pos is None:
                    pos = text.lower().find(found)
            if hit:
                key = (len(toks), sum(len(x) for x in toks))
                if best is None or key > best[0]:
                    best = (key, pos if pos is not None else 0, ch)
        return best[2] if best else None
    def _extract_finalize(self, t, text, tool, out, stripped):
        """Scalar fill, defaults, typed binding, containers, learned nouns."""
        lenient_meta = t.get("field_meta") or {}
        # category slots ("food_type", "room_type", "crime_type") take the
        # modifier phrase before their head noun when nothing anchored them
        from core_py.extraction_bind import type_value as _type_value
        for field in t["fields"]:
            if field in out:
                continue
            v = _type_value(field, text)
            if v:
                out[field] = v
        for field, ftype in t["fields"].items():
            if ftype != "money" or out.get(field):
                continue
            # amounts trail the thing they price ("invoice Acme 400"), and
            # by now every date and time has already been claimed above.
            # _FIGURE_RX keeps a decimal together: a bare \b(\d+)\b read
            # "amount 2.5" as two hits and the last one won - an invoice for
            # 2.5 was stored as 5 (and 12.75 as 75).
            m = RE_MONEY_BARE.search(stripped)
            if m is None:
                figs = list(_FIGURE_RX.finditer(stripped))
                m = figs[-1] if figs else None
            if m is not None:
                v = figure_value(m.group(1) if m.lastindex else m.group(0))
                out[field] = int(v) if v.is_integer() else v
                stripped = stripped[:m.start()] + " " + stripped[m.end():]
        # A closed-set field holds one of its declared values. An earlier
        # pass can miss the value's morphology ("in detail" is the enum
        # "detailed") or a multiword underscore spelling ("opening hours"
        # is "opening_hours"), and a guess outside the set is a type error
        # by definition. Match the set against the sentence first; only a
        # field with no hit falls through to its declared default.
        for field, ftype in t["fields"].items():
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            choices = [v for v in ((meta or {}).get("enum") or [])
                       if isinstance(v, (str, int, float, bool))]
            if not choices:
                continue
            cur = out.get(field)
            if isinstance(cur, (list, dict)):
                continue
            canon = {str(v).strip().lower(): v for v in choices}
            if cur is not None and str(cur).strip().lower() in canon:
                out[field] = canon[str(cur).strip().lower()]
                continue
            hit = self._enum_in_text(text, choices)
            if hit is not None:
                out[field] = hit
            elif cur is not None:
                out.pop(field, None)
        # A parameter's declared default is what the API uses when the
        # sentence omits it, so a call that leaves it out is still the call
        # the author specified. Read from the schema first, then from the
        # description's own "default is X" (the BFCL-style spec carries
        # defaults only in prose). Never overrides an extracted value.
        for field, ftype in t["fields"].items():
            if field in out or "@" not in ftype:
                continue
            meta = (lenient_meta.get(field)
                    if isinstance(lenient_meta, dict) else None)
            if not isinstance(meta, dict):
                continue
            # The prose description is what the caller reads, so a default
            # it states outranks the schema's machine field when the two
            # disagree (the BFCL-style spec often carries only the prose).
            dtext = str(meta.get("description") or "")
            dm = re.search(r"\bdefaults?\s+(?:is|to|of)?\s*['\"]([^'\"]+)['\"]",
                           dtext, re.I) or re.search(
                r"\bdefaults?\s+(?:is|to|of)?\s*"
                r"([A-Za-z0-9_.\-/\u00b3\u00b2]+"
                r"(?:\s+[A-Za-z0-9_.\-/\u00b3\u00b2]+){0,2})", dtext, re.I)
            raw = dm.group(1).rstrip(".") if dm else meta.get("default")
            if raw is not None:
                # "empty if not specified" states an absence; only the
                # value before the condition is a default
                raw = re.split(r"\s+(?:if|for|when)\b", str(raw),
                               maxsplit=1)[0].rstrip(".")
            if raw is None or raw == "":
                continue
            if str(raw).strip().lower() in (
                    "empty", "none", "null", "n/a", "na", "not specified") \
                    or str(raw).strip().lower().startswith(
                        ("not ", "no ", "none ")):
                # "Default is empty if not specified" states an absence,
                # not a value to store.
                continue
            base = ftype.split("@", 1)[0]
            if base == "number":
                v = number_value(str(raw))
            elif base == "boolean":
                v = str(raw).strip().lower() in ("true", "yes", "on", "1")
            else:
                v = str(raw).strip()
            if v is None:
                continue
            out[field] = int(v) if isinstance(v, float) and v.is_integer() else v
        # A value that repeats the field's own head noun is the sentence's
        # label, not part of the name: hotel_name of "The Plaza hotel" is
        # The Plaza. Only a trailing whole word, never the whole value.
        for k, v in list(out.items()):
            if k.startswith("_") or not isinstance(v, str):
                continue
            toks = [w for w in re.split(r"[_ ]+", k.lower()) if len(w) >= 3]
            words = v.split()
            if len(toks) > 1 and len(words) > 1 \
                    and words[-1].lower().rstrip("s") in {
                    w.rstrip("s") for w in toks}:
                out[k] = " ".join(words[:-1]).strip(" ,")
        # typed span binding: a field the anchor/role grammar left empty takes
        # the sentence span that matches what its own name asks for (party
        # size, rating, place, title, service, ...). Runs before the broad
        # named-entity copy so a typed reader owns its field first.
        out["_nouns"] = self.ex_keyword(text, tool)
        # the full binding pass: title spans fill what the named-entity copy
        # left empty.
        from core_py.extraction_bind import typed_binder_on
        if not typed_binder_on():
            bind_missing(self, t, out, text)
        # schema-guided containers: a tool that carries its original JSON
        # Schema can declare arrays, objects, tuples and nested combinations
        # the scalar field grammar cannot hold. The shared Rust binder fills
        # exactly those properties. Its typed value wins over a scalar guess
        # for the same property: the schema says the argument is a container,
        # so a string bound there is a type error, not a better answer.
        params = t.get("parameters")
        if isinstance(params, dict) and params:
            from core_py import schema_bind as _sb
            want = set(_sb.container_props({"parameters": params}))
            if want:
                ir = _sb.bind_ir({"name": t.get("name") or tool,
                                  "parameters": params}, text)
                if ir:
                    invalid = set(ir.get("invalid") or [])
                    for key in want:
                        meta = (ir.get("arguments") or {}).get(key)
                        if meta is not None and key not in invalid \
                                and isinstance(meta, dict) \
                                and "value" in meta:
                            out[key] = meta["value"]
                        else:
                            # A container argument is never a scalar: a
                            # string guess in its slot is a type error, so
                            # an unbound container stays omitted.
                            out.pop(key, None)
        # learned nouns: an item this user CONFIRMED into an archive is a
        # nameable record of that tool from then on ("add bananas" ->
        # confirm -> "mark bananas as bought" resolves; the next add is
        # immediate). Toolless entries are the legacy multi-word labels.
        if isinstance(out["_nouns"], dict) and out["_nouns"].get("specific") \
                is not None:
            for e in self._learn_get():
                if e.get("to") or not e.get("created"):
                    continue
                if e.get("tool") not in (None, tool):
                    continue
                w = (e.get("from") or "").lower().strip()
                if not w or w in out["_nouns"]["specific"]:
                    continue
                if re.search(r"\b%s\b" % re.escape(w), text.lower()):
                    out["_nouns"]["specific"].append(w)
        self._multi_slot_fill(t, text, out)
        self._clean_string_values(text, out)
        # world knowledge the sentence implies: a bare city's region, a
        # currency's ISO code, the name of a described phase change.
        self._world_derive(t, text, out)
        if typed_binder_on():
            # The typed binder is the last reader: it fills only what every
            # broad heuristic left empty, so an abstention is a decision the
            # turn can ask about instead of an argument invented later.
            bind_missing(self, t, out, text)
            self._clean_string_values(text, out)
        self._canonicalize_fields(tool, t, out)

    @staticmethod
    def _clean_string_values(text, out):
        """One surface for a named value: no possessive, no trailing clause.

        "Germany's" is Germany, "Beyonce performing" is Beyonce, and a
        sentence period after an ordinary word is not part of the name
        while an abbreviation keeps its own ("Apple Inc.").
        """
        from core_py.extraction_parts.anchor import _ABBREV_TAILS
        tail_words = {"performing", "featuring", "starring", "directed",
                      "written", "produced", "located", "based", "released",
                      "published", "offering", "serving", "including",
                      "available"}
        for k, v in list(out.items()):
            if k.startswith("_") or not isinstance(v, str):
                continue
            v = v.strip()
            v = re.sub(r"['\u2019]s?$", "", v) if re.search(
                r"[A-Za-z]['\u2019]s?$", v) and len(v) > 2 else v
            words = v.split()
            # an explicitly quoted argument is whole: its inner prepositions
            # are content, not the start of a trailing clause
            quoted = bool(re.search(
                r"['\"`]%s['\"`]" % re.escape(v), text))
            for i, w in enumerate(words[1:], 1) if not quoted else ():
                lw = w.lower().strip(".,;:")
                if lw in tail_words or (lw in ("in", "at", "from")
                                        and i >= 1 and len(words) > i + 1):
                    v = " ".join(words[:i]).strip(" ,;")
                    break
            last = re.split(r"[^A-Za-z.]+", v)[-1].strip(".")
            abbrev = last.lower() in _ABBREV_TAILS or bool(
                re.search(r"(?:[A-Z]\.)+[A-Z]$", v))
            if v.endswith(".") and not abbrev:
                v = v[:-1]
            elif not v.endswith(".") and abbrev \
                    and re.search(r"\b%s\." % re.escape(v), text):
                v += "."
            out[k] = v

    def _multi_slot_fill(self, t, text, out):
        """Collect every value a multi-valued field can hold.

        A call may name the same slot twice ("from Boston to New York",
        "rated 4 and 5 stars").  The record keeps all of them in one
        field, joined in the order stated, because dropping one silently
        loses an argument the caller supplied.  Only specs that declare
        ``multi_fields`` participate, and each extra value is read with the
        same typed reader as the first (anchor, unit, date/time, person) -
        never "every number in the sentence".
        """
        multi = t.get("multi_fields") or ()
        if not multi:
            return
        for field in multi:
            ftype = (t.get("fields") or {}).get(field)
            if not ftype:
                continue
            base = ftype.split("@", 1)[0]
            anchor = ftype.split("@", 1)[1] if "@" in ftype else field
            vals = []
            if out.get(field) not in (None, ""):
                vals.append(out[field])
            if base in ("date", "time"):
                fn = getattr(self, "ex_dates_all" if base == "date"
                             else "ex_times_all", None)
                if fn:
                    vals.extend(fn(text))
            elif base == "person":
                vals.extend(self.ex_person_all(text))
            else:
                rest = text
                meta = ((t.get("field_meta") or {}).get(field)
                        if isinstance(t.get("field_meta"), dict) else None)
                for _ in range(4):
                    got = self._anchored(base, anchor, rest, meta=meta)
                    if got is None:
                        break
                    vals.append(got[0])
                    rest = rest[:got[1]] + " " + rest[got[2]:]
            seen, keep = set(), []
            for v in vals:
                if v in (None, ""):
                    continue
                k = str(v).strip().lower()
                if k in seen:
                    continue
                seen.add(k)
                keep.append(v)
            # A numeric slot stays a number: callers compare numbers
            # numerically, and a joined "4, 5" is no longer one. Identity
            # slots are the ones that benefit from keeping every value.
            if len(keep) > 1 and base != "number":
                out[field] = ", ".join(str(v) for v in keep[:6])
    def _canonicalize_fields(self, tool, t, out):
        """One canonical surface per extracted value.

        Two values that differ only in case, spacing, quotes or a trailing
        article are the same entity; the first spelling this tool's archive
        already knows wins, so a record added later says "New York" the way
        the first one did.  Purely lexical - no gazetteer, no dataset list.
        """
        from core_py.relevance import canonical_key, canonical_value
        alias = {}
        try:
            for rec in self._load(tool):
                for k, v in (rec or {}).items():
                    if k.startswith("_") or not isinstance(v, str) or not v:
                        continue
                    alias.setdefault(canonical_key(v), v)
        except Exception:
            alias = {}
        for k, v in list(out.items()):
            if k.startswith("_") or not isinstance(v, str):
                continue
            # The archive spelling is the only rewrite: an extracted value
            # is never edited beyond what the speaker said, because
            # "the united states" and "united states" are different strings
            # to a caller even when they name the same place.
            known = alias.get(canonical_key(canonical_value(
                v, (t.get("fields") or {}).get(k))))
            if known:
                out[k] = known
