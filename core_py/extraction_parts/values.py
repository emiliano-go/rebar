"""Values half of ExtractionMixin."""
from core_py.extraction_parts.common import *  # noqa: F401,F403
from core_py.extraction_parts.common import (_ALIAS_STOP, _ALNUM_RX, _AMOUNT, _FIGURE_RX, _NOT_A_PERSON, _NUMBER_RX, _UNIT_RE, _VALUE_STOP, _VALUE_STOP_START, _WORD_NUM_START, _measure_at, _noun_rx, _number_of, _one_slip, _target_unit, _title_tokens, _unit_factor)  # noqa: F401


class ValuesMixin:
    def ex_money(self, text):
        m = RE_MONEY.search(text.lower())
        if m:
            return figure_value(m.group(1) or m.group(2))
        # word amounts ("twenty five dollars", "twelve euros"): a number word
        # followed by a currency word. The currency vocabulary decides what
        # counts, not a list of one or two names, and a word that is also a
        # unit of mass stays a measurement ("five pounds of apples").
        from core_py.currency_words import currency_code
        low = text.lower()
        mass = {"pound", "pounds", "real", "reals"}
        tens = ("twenty thirty forty fifty sixty seventy eighty ninety"
                .split())
        units = "one two three four five six seven eight nine".split()
        small = ("one two three four five six seven eight nine ten eleven "
                 "twelve thirteen fourteen fifteen sixteen seventeen "
                 "eighteen nineteen").split()
        forms = (
            (r"\b(%s)(?:[-\s]+(%s))?\s+([a-z]+)\b" % (
                "|".join(tens), "|".join(units)),
             lambda mm: NUM_WORDS[mm.group(1)]
             + NUM_WORDS.get(mm.group(2) or "", 0)),
            (r"\b(%s)\s+([a-z]+)\b" % "|".join(small),
             lambda mm: NUM_WORDS[mm.group(1)]),
        )
        for rx, amount in forms:
            for mm in re.finditer(rx, low):
                word = mm.group(mm.lastindex)
                if word in mass or not currency_code(word):
                    continue
                return float(amount(mm))
        return None
    def ex_number(self, text):
        # the figure, not its first integer: "2.5" is two and a half
        m = _NUMBER_RX.search(text) or _FIGURE_RX.search(text)
        if m:
            v = _number_of(m)
            if v is None:
                v = figure_value(m.group(0))
                v = int(v) if v.is_integer() else v
            return v
        return None
    def ex_boolean(self, text, spec=None):
        low = text.lower()
        # a slipped state word ("bouhgt", "biught") is still the state:
        # one edit counts, negated or not, unless the registry knows the
        # word ("Dune" is a book, not "done"); see state_word_index
        toks = re.findall(r"[a-z']+", low)
        hits = state_word_index(toks, registry_vocabulary(self.tools),
                                self._edit_le)
        if not hits:
            return None
        for i in hits:
            window = toks[max(0, i - 4):i]
            if any(n in window for n in ("not", "never", "no", "n't")) \
                    or "no longer" in low:
                return False
        return True
    def ex_value(self, text):
        # the fact's content: the text after the copula. The pattern runs on
        # the original casing so values keep names capitalized.
        # questions are not teachings: "what is my sister" must not extract
        # "my sister" as a value (it would AND-filter the answer out)
        if re.match(r"\s*(what|who|when|where|why|how|which)\b",
                    text, re.IGNORECASE):
            return None
        m = re.search(r"\b(?:is|are|was|were)\s+(.+)$", text, re.IGNORECASE)
        if not m:
            return None
        v = m.group(1).strip().strip(".,;:!?")
        # trailing politeness is not part of the taught value
        v = re.sub(r"[,\s]*(?:please|thanks|thank you|for me"
                   r"|when you get a chance|when you can|when possible"
                   r"|if you don't mind|if you dont mind)\s*$", "", v,
                   flags=re.IGNORECASE).strip()
        # A tail that asks for the remembering is an instruction, not the
        # thing remembered: "my sister is Maria, remember that" taught the
        # value "Maria, remember that", and a later lookup of Maria missed.
        v = re.sub(r"[,\s]+(?:remember (?:that|it)|note that"
                   r"|keep (?:that|it) in mind|save (?:that|it))\s*$", "",
                   v, flags=re.IGNORECASE).strip()
        return v or None
    def ex_source(self, text):
        # provenance for user-taught facts: this path only ever records
        # what the user personally stated
        return "user"
    def ex_keyword(self, text, tool):
        t = self.tools[tool]
        nouns = t.get("nouns", {})
        low = text.lower()
        spec = [w for w in nouns.get("specific", []) if _noun_rx(w).search(low)]
        gen = [w for w in nouns.get("generic", []) if _noun_rx(w).search(low)]
        return {"specific": spec, "generic": gen}
    def _fuzzy_unique(self, word, vocab):
        """The one vocab entry within edit 1 (else edit 2) of word, or None
        when zero or several qualify - a slip snaps only when it names
        exactly one known thing."""
        w = word.lower()
        near = [v for v in vocab
                if v.lower() != w and self._edit_le(w, v.lower(), 1)]
        # Edit-2 on a short word names half the dictionary ("sam" is two
        # from "team", "kale" two from "salt"): a keyboard slip is one
        # Damerau edit, so tier 2 only speaks for longer words.
        if not near and len(w) >= 6:
            near = [v for v in vocab
                    if v.lower() != w and self._edit_le(w, v.lower(), 2)]
        return near[0] if len(near) == 1 else None
