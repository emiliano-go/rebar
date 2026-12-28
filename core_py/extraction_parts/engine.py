"""Engine half of ExtractionMixin."""
from core_py.loud import fell_back as _fell_back
from core_py.extraction_parts.common import *  # noqa: F401,F403
from core_py.extraction_parts.number_binding import NumberBinding, _slot_order_rank  # noqa: F401
from core_py.extraction_parts.common import (_ALIAS_STOP, _ALNUM_RX, _AMOUNT, _FIGURE_RX, _NOT_A_PERSON, _NUMBER_RX, _UNIT_RE, _VALUE_STOP, _VALUE_STOP_START, _WORD_NUM_START, _measure_at, _noun_rx, _number_of, _one_slip, _target_unit, _title_tokens, _unit_factor)  # noqa: F401
from core_py.extraction_roles import currency_roles
from core_py.extraction_values import NON_VALUE_WORDS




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
        return NumberBinding(self, t, text, out, stripped).run()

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
                # A property declared "any" accepts a scalar: the binder's
                # span is not more typed than what the grammar already read,
                # and it used to replace a good scalar with a prose tail.
                props = params.get("properties") or {}
                loose = {k for k in want
                         if str((props.get(k) or {}).get("type")) == "any"}
                ir = _sb.bind_ir({"name": t.get("name") or tool,
                                  "parameters": params}, text)
                if ir:
                    invalid = set(ir.get("invalid") or [])
                    for key in want:
                        meta = (ir.get("arguments") or {}).get(key)
                        if meta is not None and key not in invalid \
                                and isinstance(meta, dict) \
                                and "value" in meta:
                            if key in loose and not isinstance(
                                    meta["value"], (list, dict)):
                                continue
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
        self._explicit_token_fill(t, text, out)
        self._canonicalize_fields(tool, t, out)
        self._tidy_values(t, out)

    def _tidy_values(self, t, out):
        """One clean value per field: no wrapping quotes, declared type kept."""
        for field, ftype in t["fields"].items():
            v = out.get(field)
            if not isinstance(v, str):
                continue
            s = v.strip()
            if len(s) >= 2 and s[0] == s[-1] and s[0] in "'\"":
                s = s[1:-1].strip()
            base = ftype.split("@", 1)[0]
            declared = (((t.get("parameters") or {}).get("properties")
                         or {}).get(field) or {})
            dtype = str(declared.get("type") or "").lower()
            if base == "number" and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
                num = float(s)
                out[field] = int(num) if num.is_integer() else num
                continue
            if base == "boolean" and s.lower() in (
                    "true", "false", "yes", "no", "on", "off"):
                out[field] = s.lower() in ("true", "yes", "on")
                continue
            if dtype in ("integer", "number", "float") \
                    and re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
                num = float(s)
                out[field] = int(num) if num.is_integer() else num
                continue
            if dtype in ("boolean", "bool") and s.lower() in (
                    "true", "false", "yes", "no", "on", "off"):
                out[field] = s.lower() in ("true", "yes", "on")
                continue
            out[field] = s

    #: A span the sentence marks as a value rather than describing it: quoted,
    #: dotted, camelCase, or an ALL-CAPS identifier.
    _EXPLICIT_RX = None

    def _explicit_token_fill(self, t, text, out):
        """Bind exact-looking spans left over after the anchor grammar."""
        if not t.get("verbs"):
            return
        if self._EXPLICIT_RX is None:
            type(self)._EXPLICIT_RX = re.compile(
                r"`([^`]+)`|'([^']+)'|\"([^\"]+)\""
                r"|\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b"
                r"|\b[a-z][a-z0-9]*(?:[A-Z][a-z0-9]*)+\b"
                r"|\b(?:[A-Z][a-z0-9]+){2,}[A-Za-z0-9]*\b"
                r"|\b[A-Z][A-Z0-9_]{2,}\b")
        vocab = set(re.findall(
            r"[a-z0-9]+",
            " ".join([str(t.get("name") or ""),
                      str(t.get("description") or "")]
                     + list(t.get("fields") or {})
                     + [str(v) for v in
                        (t.get("field_meta") or {}).values()]).lower()))
        bound = [str(v).lower() for k, v in out.items()
                 if not k.startswith("_") and v not in (None, "", [], {})]
        cands = []
        for m in self._EXPLICIT_RX.finditer(text):
            v = next((g for g in m.groups() if g is not None),
                     m.group(0)).strip()
            if len(v) < 2:
                continue
            low = v.lower()
            if low in vocab:
                continue
            if any(low in b for b in bound) or low in cands:
                continue
            cands.append(v)
        for field, ftype in t["fields"].items():
            if not cands:
                break
            base = ftype.split("@", 1)[0]
            if base not in ("value", "person", "keyword"):
                continue
            cur = out.get(field)
            junk = isinstance(cur, str) and (
                cur.strip().lower() in _VALUE_STOP_START
                or cur.strip().lower() in NON_VALUE_WORDS)
            if cur not in (None, "", [], {}) and not junk:
                continue
            anchor = ftype.split("@", 1)[1] if "@" in ftype else field
            key = anchor.replace("_", "").lower()
            pick = next((c for c in cands
                         if key and key in c.replace("_", "").lower()), None)
            if pick is None:
                pick = cands[0]
            cands.remove(pick)
            out[field] = pick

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
            _fell_back()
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
