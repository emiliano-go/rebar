"""Routing (ToolCtl mixin)."""
import json
import os
import re
import sys
import time


from .shared import (CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                     QUERY_VERBS, WEEK)
from .shared import _noun_rx


class RoutingMixin:
    def _distinctive_kws(self):
        """Keywords owned by exactly one tool registry-wide - a hit on one
        is stronger evidence than a hit on a shared token. Cached until the
        registry changes."""
        if self._dkw is None:
            seen = {}
            for t in self.tools.values():
                for k in t.get("keywords", []) + t.get("strong_keywords", []):
                    seen[k] = seen.get(k, 0) + 1
            self._dkw = {k for k, n in seen.items() if n == 1}
        return self._dkw

    def _novel_noun(self, text, tool, t):
        """A create whose subject matched no registry noun: return the
        novel noun word if it is genuinely new, else None.

        Rules: the candidate must sit in noun position (immediately
        before a preposition/copula/end - 'add avocado to...', 'my qqz
        is...'), must not be owned by ANY other tool (a known noun routed
        wrong is a refusal, not a novel create), and must be edit
        distance > 2 from this tool's nouns (near-misses are typos - the
        refusal stands so the intent decoder can repair them)."""
        skip = self.NOVEL_FILLER | set(WEEK) | set(t["keywords"]) \
            | set(t.get("strong_keywords", [])) \
            | set(CREATE_VERBS) | set(EDIT_VERBS) \
            | set(DELETE_VERBS) | set(QUERY_VERBS)
        nouns_all = []
        for ns in ((t.get("nouns") or {}).get("specific", []),
                   (t.get("nouns") or {}).get("generic", [])):
            skip |= set(ns)
            nouns_all.extend(ns)
        other = set()
        for tn, tt in self.tools.items():
            if tn == tool:
                continue
            other |= set(tt["keywords"]) | set(tt.get("strong_keywords", []))
            for ns in ((tt.get("nouns") or {}).get("specific", []),
                       (tt.get("nouns") or {}).get("generic", [])):
                other |= set(ns)
        low = text.lower()
        # unicode letters count: a novel item may be accented (cafe' with
        # an e-acute is still a noun candidate)
        for m in re.finditer(r"[^\W\d_]{3,}", low):
            w = m.group(0)
            if w in skip or w in other:
                continue
            rest = low[m.end():].lstrip()
            if rest and rest[0] not in ",.!?" \
                    and rest.split()[0] not in self.NOVEL_ANCHORS:
                continue
            if all(not self._edit_le(w, n, 2) for n in nouns_all):
                return w
            return None
        return None

    def _label_phrase(self, text, noun):
        """The label a create names: a matched noun plus the words directly
        in front of it, when those words modify it rather than form grammar.

        "olive oil" is not "oil" and "peanut butter" is not "butter" - the
        modifier is part of what was asked for. Grammar, verbs, numbers and
        quantities in front of the noun ("add 3 apples", "a dozen eggs") are
        not, and neither is a measure word: a word a number or a determiner
        introduces is counting the noun, not describing it, so "two cloves
        garlic" and "a punnet of berries" name garlic and berries. There is no
        cap on the modifiers - "organic free range eggs" keeps all three.
        """
        low = text.lower()
        m = _noun_rx(noun).search(low)
        if not m:
            return noun
        words = [w.strip(",.!?;:'\"()") for w in low[:m.start()].split()]
        mods = []
        for i in range(len(words) - 1, -1, -1):
            w = words[i]
            if not w or w.isdigit() or w in self.NUMBER_WORDS \
                    or w in self.LABEL_STOP or w in self.QUANT_WORDS \
                    or w in CREATE_VERBS or w in EDIT_VERBS \
                    or w in DELETE_VERBS or w in QUERY_VERBS or w in WEEK:
                break
            prev = words[i - 1] if i else ""
            if prev.isdigit() or prev in self.NUMBER_WORDS \
                    or prev in self.DETERMINERS:
                # "two cloves", "a punnet": the word counts the noun
                break
            mods.append(w)
        return " ".join(list(reversed(mods)) + [m.group(0)])

    def _on_list(self, tool, name_f, word):
        """True when a record of this tool already carries exactly that name.

        The only reason a label earns a question: the bare noun is already
        there, so the longer name could be that same thing or a second one,
        and only the person knows which.
        """
        try:
            recs = self._load(tool)
        except Exception:
            return False
        want = (word or "").strip().lower()
        if not want:
            return False
        return any((str(r.get(name_f) or "").strip().lower() == want)
                   for r in recs)

    def _near_label(self, tool, name_f, label):
        """The record this label is one slip away from, or None.

        A modifier can be wrong rather than new: "olive oill" is not a second
        product, it is "olive oil" mistyped. Two comparisons, because string
        distance alone misses half of it: the whole label one or two edits
        away, and any single word one slip from a word already in use
        ("olive soil" is far from "olive oil" as a string and one letter from
        it as a word). Asking costs a line; a duplicate costs a list that
        quietly disagrees with itself.
        """
        want = (label or "").strip().lower()
        if not want:
            return None
        wwords = [w for w in re.split(r"[^a-z0-9']+", want) if len(w) > 3]
        try:
            recs = self._load(tool)
        except Exception:
            return None
        for r in recs:
            got = str(r.get(name_f) or "").strip().lower()
            if not got or got == want:
                continue
            if self._edit_le(want, got, 2 if len(got) > 6 else 1):
                return got
            for g in [w for w in re.split(r"[^a-z0-9']+", got) if len(w) > 3]:
                for w in wwords:
                    if w != g and self._edit_le(w, g, 2 if len(g) > 6 else 1):
                        return got
        return None

