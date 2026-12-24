"""Anchor half of ExtractionMixin."""
from core_py.extraction_parts.common import *  # noqa: F401,F403
from core_py.extraction_parts.common import (_ALIAS_STOP, _ALNUM_RX, _AMOUNT, _FIGURE_RX, _NOT_A_PERSON, _NUMBER_RX, _UNIT_RE, _VALUE_STOP, _VALUE_STOP_START, _WORD_NUM_START, _measure_at, _noun_rx, _number_of, _one_slip, _target_unit, _title_tokens, _unit_factor)  # noqa: F401
from core_py.extraction_values import NAME_CONNECTORS, NON_VALUE_WORDS


# Anchors whose value is a place name: a place may nest prepositions
# ("Museum of Art in New York"), so its tail is not cut. Every other value is
# one name or one figure, and a trailing prepositional phrase after it is the
# rest of the sentence ("Bitcoin in US", "CA123456 in San Diego County").
_PLACE_ANCHOR_WORDS = frozenset({
    "location", "city", "state", "country", "address", "origin",
    "destination", "place", "poi", "venue", "region", "county", "street",
    "geographic", "current_location",
})

# Ordinary abbreviations whose period belongs to the word. A sentence
# period after an ordinary noun ("New York.") is still punctuation.
_ABBREV_TAILS = frozenset("""
inc ltd co corp llc plc st ave blvd rd dr mr mrs ms jr sr vs etc no fig
dept univ assn bros mt ft
""".split())


def _place_anchor(anchor):
    return bool(set(re.split(r"[_ ]+", anchor.lower())) & _PLACE_ANCHOR_WORDS)


_NAME_TAIL_VERBS = frozenset("""
performing featuring starring directed written produced located based
released published born founded owned operating serving offering available
including appearing playing held scheduled
""".split())


def _trim_name_tail(value):
    """Cut a capitalized run at the first non-connector preposition/participle."""
    words = value.split()
    for i, w in enumerate(words[1:], 1):
        bare = w.strip(".,;:!?()").lower()
        if (bare in _VALUE_STOP_START or bare in _NAME_TAIL_VERBS) \
                and bare not in NAME_CONNECTORS:
            return " ".join(words[:i]).strip()
    return value


def _keep_final_period(value, text, end):
    """(value, end) with an abbreviation's last period kept.

    "Washington D.C." is a name whose period belongs to it; the value regex
    stops before a sentence-final period, so an initialism would lose its
    last dot ("D.C"). Only a single capital letter preceded by a dot counts.
    """
    if text[end:end + 1] == "." and len(value) >= 2:
        last = re.split(r"[^A-Za-z.]+", value)[-1].strip(".").lower()
        if (value[-1].isupper() and value[-2] == ".") \
                or last in _ABBREV_TAILS:
            return value + ".", end + 1
    return value, end


class AnchorMixin:
    def _anchor_matches(self, anchor, text):
        """Spans of an anchor, with plural/morphological variants and a
        one-slip match for long single words (acceleeration -> acceleration)."""
        if not anchor:
            return []
        low = anchor.lower()
        spans = set()
        arx = re.escape(anchor).replace("_", "[_ ]+")
        for m in re.finditer(r"\b%s(?:s)?\b" % arx, text, re.I):
            spans.add((m.start(), m.end()))
        if " " not in anchor and "_" not in anchor:
            if len(low) >= 5:
                stem = low[:max(5, int(len(low) * 0.75))]
                for m in re.finditer(r"[A-Za-z0-9]+", text):
                    w = m.group(0).lower()
                    if w == low:
                        continue
                    if len(w) >= len(stem) and w.startswith(stem):
                        spans.add((m.start(), m.end()))
                    elif len(low) >= 8 and abs(len(w) - len(low)) <= 1 \
                            and self._edit_le(w, low, 1):
                        spans.add((m.start(), m.end()))
        elif "_" in anchor or " " in anchor:
            parts = [p for p in re.split(r"[_ ]+", low) if p]
            if len(parts) > 1 and all(len(p) >= 4 for p in parts):
                pat = r"\b" + r"[_ ]+".join(
                    re.escape(p) + r"\w*" for p in parts) + r"\b"
                for m in re.finditer(pat, text, re.I):
                    spans.add((m.start(), m.end()))
        return sorted(spans)

    def _anchor_evidence(self, anchor, text, start, end, window=48):
        """How strongly a field's own anchor word supports a candidate span.

        A typed span is compatible with many fields ("4" is a party size, a
        rating or a year).  The anchor is the sentence's own statement about
        which one it is, so proximity to the span is the evidence that lets an
        optional field be bound at the lower confidence bar.  The value is a
        weight in [0, 1], not a yes/no: two spans both near the anchor are not
        a tie, the closer one wins.  An anchor word that is part of the
        candidate's own name ("controller" in ``mapController``) is the
        strongest evidence there is.
        """
        if not anchor or not text:
            return 0.0
        value = text[int(start):int(end)]
        words = set(re.findall(r"[a-z]+", str(anchor).lower()))
        vtok = set(re.findall(r"[a-z]+", re.sub(
            r"([a-z0-9])([A-Z])", r"\1 \2", value).lower()))
        if words and words <= vtok:
            return 1.0
        best = 0.0
        for a0, a1 in self._anchor_matches(anchor, text):
            dist = 0 if (a1 >= start and a0 <= end) else min(
                abs(int(start) - a1), abs(a0 - int(end)))
            if dist <= window:
                best = max(best, 1.0 - dist / float(window + 1))
        return best

    @staticmethod
    def _meta_candidates(meta):
        """Quoted/declared string values for a missing field: schema enums
        plus values quoted in the parameter description."""
        out = []
        if not isinstance(meta, dict):
            return out
        for v in meta.get("enum") or []:
            s = str(v).strip().lower()
            if s and s not in out:
                out.append(s)
        desc = str(meta.get("description") or "").lower()
        for s in re.findall(r"['\"]([a-z0-9 _-]+)['\"]", desc):
            s = s.strip()
            if s and s not in out:
                out.append(s)
        # an unquoted example is still a declared value: "e.g. PC, Xbox",
        # "like Sushi", "such as sculpture"
        for m in re.finditer(
                r"(?:e\.g\.,?|such as|for example|like)\s+"
                r"([a-z][a-z0-9 /_+-]{1,30})", desc):
            s = re.split(r"[,.;)]|\bor\b", m.group(1))[0].strip()
            if s and s not in out:
                out.append(s)
        return out
    @staticmethod
    def _bool_presence(base, text):
        """True when a positive mention of a boolean field's concept occurs.

        Unanchored booleans are often adjectives/nouns ("detailed",
        "avoid tolls", "including human impact"), not "name true" pairs.
        A negated mention ("without detailed") is left alone."""
        low = text.lower().replace("-", " ")
        tokens = [t for t in re.split(r"[_ ]+", base.lower()) if len(t) >= 4]
        if not tokens:
            return False
        hit = False
        for token in tokens:
            stem = token[:5] if len(token) >= 5 else token
            for m in re.finditer(r"\b%s\w*" % re.escape(stem), low):
                before = low[max(0, m.start() - 28):m.start()]
                if re.search(
                        r"\b(?:without|excluding|exclude|no|not|never)\b"
                        r"|\b\w+n't\b", before):
                    continue
                hit = True
                break
            if hit:
                break
        return hit
    @staticmethod
    def _role_value(anchor, text):
        """Role fallback for string fields: origin/destination, locations,
        named agents and venues, substances, and explicit date/time words."""
        return role_value(anchor, text)
    def _anchored(self, base, anchor, text, meta=None):
        """(value, start, end) of an anchored field extraction: the value
        named by the anchor word ('base 10', 'a=2', 'location Paris').
        The span covers anchor+value so extract() can strip it."""
        # try every anchor occurrence: single-letter anchors ('a=2')
        # collide with the article 'a' and must fall through to the
        # occurrence that actually names a value. One separator word
        # ('base of 10', 'a=2', 'location: Paris') is allowed, and an
        # underscored arg name matches its spaced spelling
        # ('initial_velocity' <-> 'initial velocity')
        for a0, a1 in self._anchor_matches(anchor, text):
            if base == "value" and text[a0:a1][:1].isupper():
                # "Tahquamenon Falls State Park": a capitalized anchor
                # followed by another capitalized word is part of a name,
                # not a field label ("state: Park" read Park as the state).
                nxt = re.match(r"\s+([A-Za-z])", text[a1:])
                if nxt and nxt.group(1).isupper():
                    continue
            rest = text[a1:]
            sep = (r"\s*(?:(?:(?:(?:of|is|are|to|at|equals?|equal|by|with|for)\s+){1,2}"
                   r"|(?:=|:)\s*)"
                   r"(?:(?:a|an|the)\s+)?"
                   r"(?:(?:rate|value|speed|distance|duration|height|mass|"
                   r"force|temperature|time|amount|factor|number|level|"
                   r"pressure|volume)\s+)?(?:of\s+)?)?"
                    if base == "number"
                    else r"\s*(?:(?:(?:of|is|to|equals?)\s+)|(?:=|:)\s*)?")
            msep = re.match(sep, rest, re.I)
            off = a1 + (msep.end() if msep else 0)
            while off < len(text) and text[off].isspace():
                off += 1
            lstripped = text[off:]
            if not lstripped:
                continue
            if base == "number":
                _cur = re.match(r"[$€£¥]\s*", lstripped)
                if _cur:
                    off += _cur.end()
                    lstripped = text[off:]
                # a sign attached to the figure is part of the value:
                # "b=-3" is negative three, not three. A spaced minus is
                # arithmetic, so only a tight sign counts.
                sg = re.match(r"([-+])(?=\s*\d)", lstripped)
                body = lstripped[sg.end():] if sg else lstripped
                vm = _NUMBER_RX.match(body)
                if vm:
                    v = _number_of(vm)
                    if v is None:
                        continue
                    if sg and sg.group(1) == "-":
                        v = -v
                    end = off + (sg.end() if sg else 0) + len(vm.group(0))
                    # a percent sign is part of the value, and the schema
                    # decides whether it is stored as 25 or 0.25
                    v, pct = percent_adjust(v, text[end:], meta)
                    end += pct
                    # "2 pi" is two times pi, not the integer two
                    _pim = re.match(r"\s*\u03c0|\s*\bpi\b", text[end:])
                    if _pim and isinstance(v, (int, float)):
                        v = v * math.pi
                        end += _pim.end()
                    # a unit suffix is part of the value: "100µF" is a
                    # capacitance in farads, "5ft 10in" is a height. Only
                    # when the field's description names the unit, so a
                    # sentence's own unit is never silently rescaled.
                    tgt = _target_unit(meta)
                    um = re.match(r"\s*([A-Za-z\u00b5\u03bc]{1,5})\b",
                                  text[end:])
                    uf = _unit_factor(um.group(1)) if (um and tgt) else None
                    if uf and uf[0] == tgt[0]:
                        canon = float(v) * uf[1]
                        used = end + um.end()
                        while True:
                            mm = _measure_at(text[used:])
                            if not mm or mm[1] != uf[0]:
                                break
                            canon += mm[0] * mm[2]
                            used += mm[3]
                        conv = canon / tgt[1]
                        if abs(conv - round(conv)) < 1e-9:
                            conv = int(round(conv))
                        else:
                            conv = round(conv, 12)
                        return (conv, a0, used)
                    return (v, a0, end)
                wn = word_number(lstripped)
                if wn is not None:
                    v, used = wn
                    v, pct = percent_adjust(v, lstripped[used:], meta)
                    return (v, a0, off + used + pct)
                continue
            if base == "boolean":
                vm = re.match(r"(true|false|yes|no|on|off)\b",
                              lstripped, re.I)
                if not vm:
                    continue
                v = vm.group(0).lower() in ("true", "yes", "on")
                return (v, a0, off + len(vm.group(0)))
            first = re.match(r"[A-Za-z]+", lstripped)
            if first and first.group(0).lower() in _VALUE_STOP_START:
                continue
            # A naming lead is not the value: "reference named 'USERSPACE1'"
            # states the argument's value after the word that introduces it.
            lead = re.match(r"(?:named|called|titled|labelled|labeled|"
                            r"known as|as)\s+", lstripped, re.I)
            if lead:
                off += lead.end()
                lstripped = text[off:]
                if not lstripped:
                    continue
            if lstripped[0] in "'\"`":
                q = lstripped[0]
                end = lstripped.find(q, 1)
                # an apostrophe inside a word is not the closing quote:
                # 'Let's meet' is one quoted argument, not 'Let'.
                while q == "'" and end > 0 and end + 1 < len(lstripped) \
                        and lstripped[end + 1] not in " \t\n.,;:!?":
                    end = lstripped.find(q, end + 1)
                if end > 1:
                    v = lstripped[1:end].strip()
                    if v:
                        return (v, a0, off + end + 1)
                continue
            if not re.match(r"[A-Za-z0-9]", lstripped):
                continue
            vm = re.match(
                r"[^\n,;!?]+?(?=\s+(?:%s)\b|[,;!?]|\.(?:\s|$)|$)"
                % _VALUE_STOP, lstripped, re.I)
            if not vm:
                continue
            v = vm.group(0).strip()
            if not v or not re.search(r"[A-Za-z0-9]", v):
                continue
            if v.lower() in NON_VALUE_WORDS:
                # "my location, Manhattan": a determiner is not a value
                continue
            # the field's own label is not its value: "genotype frequency"
            # names the argument, and the value follows ("of AA")
            labels = set(re.findall(r"[a-z]+", anchor.replace("_", " ")))
            if isinstance(meta, dict):
                labels |= set(re.findall(
                    r"[a-z]+", str(meta.get("description") or "").lower()))
            if v.lower() in labels and re.match(
                    r"\s+(?:of|in|at|for|to|is|are|by|with)\b",
                    lstripped[len(vm.group(0)):]):
                continue
            if v[:1].isupper():
                # a capitalized name keeps its connectors: "A Twist in the
                # Tale" is one value, not "A Twist"
                run = cap_run(lstripped).rstrip(".,;:!?")
                if run and not _place_anchor(anchor):
                    run = _trim_name_tail(run)
                if len(run) > len(v):
                    run = run.rstrip("'\u2019\u2018\"")
                    run, end = _keep_final_period(run, text, off + len(run))
                    return (run, a0, end)
            v = v.rstrip("'\u2019\u2018\"")
            v, end = _keep_final_period(v, text, off + len(vm.group(0)))
            return (v, a0, end)
        if base == "value":
            # suffix-style noun fields ("Santa Clara County", "Louvre
            # Museum"): the value precedes the anchor. Take the short
            # phrase before it, stopping at a preposition/stop word.
            for a0, a1 in self._anchor_matches(anchor, text):
                prefix = text[:a0].rstrip()
                # Unicode word tokens: "Español" is one word, and an
                # ASCII-only class split it into "Espa"+"ol" so the value
                # was mangled and its start index missed.
                words = [(m.group(0), m.start()) for m in re.finditer(
                    r"[^\W_][\w.'&/-]*", prefix)]
                picked = []
                for w, wpos in reversed(words[-4:]):
                    if w.lower() in _VALUE_STOP_START \
                            or w.lower() in ("a", "an", "the", "my", "your",
                                             "our", "their", "its", "this",
                                             "that", "these", "those"):
                        break
                    # a name before a suffix head is capitalized ("Santa
                    # Clara County"); lowercase prose there is the request,
                    # not the value ("restaurants nearby my location")
                    if not w[:1].isupper():
                        break
                    picked.insert(0, (w, wpos))
                    if len(picked) >= 3:
                        break
                # a leading possessive/determiner modifies the name, it is
                # not part of it: "my Flow Español playlist" is a playlist
                # called Flow Español, owned by my.
                while picked and picked[0][0].lower() in (
                        "my", "our", "your", "his", "her", "their", "its",
                        "this", "that", "these", "those", "some", "any",
                        "the", "a", "an"):
                    picked.pop(0)
                if picked:
                    v = " ".join(w for w, _p in picked)
                    # The head noun the anchor matched belongs to the
                    # name when it is capitalized in the sentence:
                    # "Premier League" is the league, not "Premier", and
                    # "Metropolitan Museum of Art" keeps its whole run.
                    # A lowercase head is the common noun of the request
                    # ("Santa Clara county"), not part of the name.
                    head = cap_run(text[a0:].lstrip())
                    last = head.split()[-1] if head.split() else ""
                    if head.endswith(".") and not (
                            len(last.rstrip(".")) <= 4 or "." in head[:-1]):
                        # a sentence period is not part of the name; an
                        # abbreviation's is ("Apple Inc.", "D.C.")
                        head = head[:-1]
                    if head[:1].isupper():
                        v = (v + " " + head).strip()
                    if re.search(r"[A-Za-z]", v) and not re.fullmatch(
                            r"[\d.,-]+", v):
                        return (v, picked[0][1], a1)
        return None
