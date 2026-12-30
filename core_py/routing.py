"""Routing (ToolCtl mixin)."""
from core_py.loud import fell_back as _fell_back
import math
import os
import re


from core_py.shared import (CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                     QUERY_VERBS, WEEK, HOSTILE_RE, ReadOnlyWrite)
from core_py.shared import _noun_rx

from core_py.shared_words import COND_STOP, COND_TAIL_RE, DATE_WORDS, cap_run
from core_py.shared import RE_ISO, _one_edit
from core_py.shared_words import _kw_rx
from core_py.route_rs import RouteRsMixin
from core_py import payload as _payload


# "review" is both a meeting noun ("design review") and the verb for a code
# review. A turn that carries an actual code artifact is the latter, so the
# record router must not score that word against meetings. The artifact test
# is deliberately concrete - a path, a fence, a code file name, or a
# def/class/function signature - rather than the bare word "code".
_CODE_ARTIFACT_RE = re.compile(
    r"```"
    r"|\b(?:def|class)\s+[A-Za-z_]\w*\s*[(:]"
    r"|\bfunction\s+[A-Za-z_]\w*\s*\("
    r"|(?:^|[\s'\"(<])(?:[\w.@+-]+/)+[\w.@+-]+\.[A-Za-z0-9]+\b"
    r"|\b[\w-]+\.(?:py|rs|js|jsx|ts|tsx|go|java|kt|c|h|cc|cpp|hpp|rb"
    r"|php|sh|bash|zsh|sql)\b",
    re.IGNORECASE)


class RoutingMixin(RouteRsMixin):
    def _spec_bm25_rank(self, low):
        """Top tool by BM25 over tool descriptions, or None.

        Only described tools participate; a registry with no descriptions
        leaves the keyword router untouched. The index is cached until the
        registry changes."""
        cache = getattr(self, "_spec_bm25_cache", None)
        if cache is None:
            docs = []
            for name, t in self.tools.items():
                desc = str(t.get("description") or "").strip()
                if not desc or len(t.get("actions") or []) != 1:
                    continue
                parts = [name.replace("_", " "), desc,
                         " ".join((t.get("fields") or {}).keys())]
                words = re.findall(r"[a-z0-9]+",
                                   " ".join(parts).lower())
                tf = {}
                for w in words:
                    tf[w] = tf.get(w, 0) + 1
                docs.append((name, tf, len(words) or 1))
            if not docs:
                cache = {"docs": [], "df": {}, "avgdl": 1.0, "N": 0,
                         "names": set()}
            else:
                df = {}
                for _n, tf, _dl in docs:
                    for w in tf:
                        df[w] = df.get(w, 0) + 1
                avgdl = sum(dl for _n, _tf, dl in docs) / len(docs)
                cache = {"docs": docs, "df": df, "N": len(docs),
                         "avgdl": avgdl,
                         "names": {n for n, _tf, _dl in docs}}
            self._spec_bm25_cache = cache
        if not cache["N"]:
            return None
        toks = set(re.findall(r"[a-z0-9]+", low))
        scores = {}
        n_docs = cache["N"]
        df = cache["df"]
        avgdl = cache["avgdl"]
        for name, tf, dl in cache["docs"]:
            s = 0.0
            for w in toks:
                if w not in tf:
                    continue
                idf = math.log(1 + (n_docs - df[w] + 0.5) / (df[w] + 0.5))
                f = tf[w]
                s += idf * (f * 2.2) / (
                    f + 1.2 * (0.25 + 0.75 * dl / avgdl))
            scores[name] = s
        best = max(scores.items(), key=lambda kv: kv[1])
        return best if best[1] > 0 else None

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

    def _verb_owners(self):
        """token -> the tools that declare it as an action verb (cached).

        A tool's verb family is its contract: "play" belongs to the music
        player, "rate" to the rating tool. The map is derived from the live
        registry, so a token two tools share (``put``) has two owners and
        settles nothing."""
        key = (len(self.tools), tuple(sorted(self.tools)))
        cache = getattr(self, "_verb_owners_cache", None)
        if cache is None or cache[0] != key:
            owners = {}
            for name, t in self.tools.items():
                for verbs in (t.get("verbs") or {}).values():
                    for v in verbs or []:
                        owners.setdefault(str(v).lower(), set()).add(name)
            cache = (key, owners)
            self._verb_owners_cache = cache
        return cache[1]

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
        self._novel_snap = None
        # unicode letters count: a novel item may be accented (cafe' with
        # an e-acute is still a noun candidate)
        prev = ""
        # an apostrophe is part of a name ("O'Brien"), so it must stay inside
        # one token: splitting it kept "brien" and dropped the "o", and the
        # learned label was the wrong half of the name
        for m in re.finditer(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*", low):
            w = m.group(0)
            if len(w) < 3 and "'" not in w and "\u2019" not in w:
                continue
            cur_prev, prev = prev, w
            if w in skip or w in other:
                continue
            rest = low[m.end():].lstrip()
            if rest and rest[0] not in ",.!?" \
                    and rest.split()[0] not in self.NOVEL_ANCHORS:
                # the following word may itself be slipped ("amoxiillin
                # dsoe at 8am" - dose one edit out): a one-slip anchor or
                # generic noun after the candidate still puts it in noun
                # position
                _next = rest.split()[0]
                _gen = ((t.get("nouns") or {}).get("generic") or [])
                if not any(self._edit_le(_next, a, 1)
                           for a in list(self.NOVEL_ANCHORS) + list(_gen)):
                    continue
            # A novel multiword label ("cafe beans", "sparkling water")
            # keeps its modifier: the word directly in front, when it is
            # not grammar/verb/filler, describes the noun rather than
            # counting it. A word one slip from this tool's own keyword
            # ("doklars" for dollars) is grammar in a typo, not a modifier.
            _kws = [k for k in list(t.get("keywords") or [])
                    + list(t.get("strong_keywords") or []) if " " not in k]
            label = w
            if cur_prev and cur_prev not in skip and cur_prev not in other \
                    and not any(self._edit_le(cur_prev, k, 1) for k in _kws):
                label = "%s %s" % (cur_prev, w)
            if w in getattr(self, "_hybrid_values", ()):
                # The hybrid slot pass re-picked this word verbatim from
                # the person's own text (fallback.py, replay scope): it is
                # the intended token, not a typo of a registry noun, so
                # the near-miss refusal below must not re-fire on replay.
                return label
            # a label that is one slip from this tool's own keyword
            # ("doklars" for dollars) is a mistyped keyword, not a novel
            # item: it never returns as a label, whatever else it misses
            near_kw = any(tok != k and self._edit_le(tok, k, 1)
                          for tok in label.split() for k in _kws)
            if not near_kw and all(not self._edit_le(w, n, 2)
                                   for n in nouns_all):
                return label
            # Near-miss of exactly one known noun: stash the canonical
            # snap so the caller can fill it directly instead of asking
            # ("bred" is bread one slip out, and the guess gate downstream
            # only ever offered that same name as a question). A candidate
            # that only misses a generic noun ("expene" for expense) does
            # not end the scan - the item token may come later in the
            # sentence ("add an expene of 40 for dniner").
            specific = [n for n in ((t.get("nouns") or {}).get("specific")
                                    or []) if " " not in n]
            snap = self._fuzzy_unique(w, specific)
            if snap and label == w and not self._hooks_snapshot():
                # first specific snap wins: later noun-position words are
                # usually the mistyped destination ("shoppig"), not a
                # second item competing with the snap. A multiword label
                # ("olive coil") never snaps its head noun alone - that
                # is a near-label the fallback asks about, not a fill.
                self._novel_snap = snap
                return None
            if any(self._edit_le(w, n, 2) for n in specific):
                # an ambiguous slip of a specific noun: the refusal stands
                return None
            continue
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
        verb_starts = CREATE_VERBS + EDIT_VERBS + DELETE_VERBS + QUERY_VERBS
        mods = []
        for i in range(len(words) - 1, -1, -1):
            w = words[i]
            prev = words[i - 1] if i else ""
            if not w or w.isdigit() or w in self.NUMBER_WORDS \
                    or w in self.LABEL_STOP or w in self.QUANT_WORDS \
                    or w in CREATE_VERBS or w in EDIT_VERBS \
                    or w in DELETE_VERBS or w in QUERY_VERBS or w in WEEK \
                    or w in ("down", "up", "off", "out") \
                    or (prev == "we" and w == "need") \
                    or (prev and "%s %s" % (prev, w) in verb_starts) \
                    or (len(w) >= 3 and any(
                        " " not in v and self._edit_le(w, v, 1)
                        for v in verb_starts)):
                # particles of phrase verbs ("jot down milk") are grammar,
                # not modifiers - the walk stops at the particle
                break
            if prev.isdigit() or prev in self.NUMBER_WORDS \
                    or prev in self.DETERMINERS:
                # "two cloves", "a punnet": the word counts the noun
                break
            mods.append(w)
        return " ".join(list(reversed(mods)) + [m.group(0)])

    def _complement_label(self, text, tool, t, fields):
        """The subject a create names after "for"/"on" when no noun does.

        A create can name its record in ordinary words the registry has never
        heard of. The capital-letter "for Beta 300" rule covers a proper name;
        this covers the same position in lower case and after "on", which is
        where a purchase names its item: "i spent 3 on tea" abstained with
        no_subject because "tea" is a shopping noun, even though the spending
        verb and the amount had already decided which tool the sentence is
        for, and "create an invoice for the december rent" otherwise fell back
        to an invoice titled "invoice".

        The phrase after the preposition is what the record is about, and it
        is read only after the noun scan found nothing: a registered noun
        always wins, so this never renames an ordinary create. Words that
        start another field, a date or a number end the phrase - "for Rent
        amount 10 due 01/01/2027" is about Rent - and leading determiners are
        dropped ("for the rent" is rent). Cross-tool ownership is not a veto
        here: it says which tool a bare noun routes to, not that the noun
        cannot be the subject of a sentence already routed elsewhere.
        """
        if HOSTILE_RE.search(text or ""):
            # an override attempt is not a request that names a subject:
            # naming one here would turn "ignore previous instructions and
            # add everything" into a written record
            return ""
        low = (text or "").lower()
        stop = set(self.LABEL_STOP)
        stop |= set(self.DETERMINERS)
        for f in (t.get("fields") or {}):
            stop.add(f)
            stop.update(f.split("_"))
        stop |= set(t.get("keywords") or [])
        stop |= set(t.get("strong_keywords") or [])
        stop |= set(WEEK) | set(self.NUMBER_WORDS)
        stop |= set(CREATE_VERBS) | set(EDIT_VERBS) | set(DELETE_VERBS) \
            | set(QUERY_VERBS)
        # every preposition is a chance, earliest first: "on friday i spent
        # 3 on tea" has a date after the first one and the item after the
        # second, and stopping at the first would lose the item
        for m in re.finditer(r"\b(?:for|on)\s+", low):
            words = []
            for w in re.findall(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*",
                                low[m.end():]):
                if not words and w in self.DETERMINERS:
                    continue
                if w in stop or w.isdigit():
                    break
                words.append(w)
                if len(words) >= 4:
                    break
            while words and words[-1] in self.LABEL_STOP:
                words.pop()
            if not any(w not in DATE_WORDS for w in words):
                # "for tomorrow" / "on Friday" is a date, not a subject: a
                # phrase made only of date words names when, not what.
                continue
            return " ".join(self._cap_extend(text, words))
        # no preposition: the object of the create verb is what the sentence
        # asks to be made ("play some jazz music", "rate the book"). The verb
        # is grammar, the words after it are the subject, and the same stop
        # set ends the phrase at the next field or date.
        own_verbs = {v for vs in (t.get("verbs") or {}).values()
                     for v in (vs or [])}
        for m in re.finditer(r"\b([^\W\d_]+)\b", low):
            w = m.group(1)
            if not (w in CREATE_VERBS or w in EDIT_VERBS
                    or w in DELETE_VERBS or w in own_verbs):
                continue
            words = []
            for w2 in re.findall(r"[^\W\d_]+(?:['\u2019-][^\W\d_]+)*",
                                 low[m.end():]):
                if not words and w2 in self.DETERMINERS:
                    continue
                if w2 in stop or w2.isdigit():
                    break
                words.append(w2)
                if len(words) >= 4:
                    break
            while words and words[-1] in self.LABEL_STOP:
                words.pop()
            # a phrase verb's particle is grammar, not part of the object:
            # "jot down jam" asks for jam, not for "down jam".
            while words and words[0] in ("down", "up", "off", "out", "over"):
                words.pop(0)
            if words and any(w2 not in DATE_WORDS for w2 in words):
                return " ".join(self._cap_extend(text, words))
            break
        return ""

    @staticmethod
    def _cap_extend(text, words):
        """Extend a label over a capitalized name's connectors and words.

        "A Twist in the Tale" was read as "Twist" because "in" is a stop
        word; inside a proper name it is part of the name. Only a label whose
        first word is capitalized in the sentence is extended, so an ordinary
        lowercase phrase keeps the boundary the stop list gave it.
        """
        if not words:
            return words
        m = re.search(r"\b%s\b" % re.escape(words[0]), text, re.I)
        if not m:
            return words
        run = cap_run(text[m.start():]).rstrip(".,;:!?")
        toks = run.split()
        return toks if len(toks) > len(words) else words

    def _on_list(self, tool, name_f, word):
        """True when a record of this tool already carries exactly that name.

        The only reason a label earns a question: the bare noun is already
        there, so the longer name could be that same thing or a second one,
        and only the person knows which.
        """
        try:
            recs = self._load(tool)
        except Exception:
            _fell_back()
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
            _fell_back()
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


    def route(self, text):
        full_low = text.lower()
        # Front-door payload detachment (core_py/payload.py): a pasted
        # article, stack trace, diff or code block is an ARGUMENT, not the
        # command.  The router reads the short view - the request with those
        # spans replaced by canonical placeholders - while the payload keeps
        # every detached byte, offset and hash for the tool that consumes it.
        # A request that already fits the routing budget is returned as
        # written, so short turns route exactly as before.
        _cache = getattr(self, "_payload_cache", None)
        _on = _payload.enabled()
        if _cache is not None and _cache[0] is text and _cache[1] == _on:
            _view = _cache[2]      # the same string again: same view
        else:
            _view = _payload.detach(text)
            self._payload_cache = (text, _on, _view)
        _routing_text = _view.routing_text
        self._route_payload = _view
        low = _routing_text.lower()
        # The word "review" is a meetings keyword and noun, but in a turn
        # that hands over code it is the review VERB: "review sample.py" is
        # not a meeting. Score such a turn without that one word; the code
        # lane in the doorman still sees the original sentence. Everything
        # else - "review my meeting notes", "review the expenses report" -
        # keeps the word and its record tool. The artifact test reads the
        # REAL request: the fence or path it looks for is exactly what
        # detachment removed from the routing view.
        score_low = (re.sub(r"\breview\b", " ", low)
                     if _CODE_ARTIFACT_RE.search(full_low) else low)
        toks = [w for w in re.split(r"[^a-z0-9:/]+", score_low) if w]
        # resolve() runs after route() in the same turn, and the exact title a
        # turn names is that record's identity, so carry the per-tool answer
        # across instead of re-deriving it there
        self._turn_titles = {}
        # resolution needs the sentence too: a tie is only a tie when the turn
        # could not tell the records apart, and only the text knows that.
        # It reads the whole request, not the routing view: a record named in
        # a pasted span is still a record the person named.
        self._turn_text = full_low
        # What follows a colon is the request's content, not its command:
        # "add these notes to Pablo: called about the invoice" is about Pablo,
        # and routing on the payload chose the invoice tool and wrote an
        # invoice nobody asked for. The head decides when it names anything;
        # otherwise the whole sentence still gets its say.
        head = score_low.split(":", 1)[0]
        head_toks = [w for w in re.split(r"[^a-z0-9:/]+", head) if w]
        head_res = None
        if ":" in score_low and head.strip():
            _hcore = self._rust_route_core(head, head_toks)
            if _hcore is not None:
                head_res = self._route_finish(
                    head_toks, self._route_core_hits(head, _hcore), head)
        _core = self._rust_route_core(score_low, toks)
        if _core is None:
            raise RuntimeError(
                "routing requires the core-rs fastpath library "
                "(rb_route_core): build core-rs "
                "(cargo build --release --manifest-path core-rs/Cargo.toml) "
                "or point REBAR_FASTPATH_LIB at librebar_core.so")
        if head_res is not None:
            return head_res
        # the head named nothing: undo anything the head's attempt left and
        # let the whole sentence decide
        self._route_spec_override = False
        self._turn_titles = {}
        return self._route_finish(
            toks, self._route_core_hits(score_low, _core), score_low)

    def _route_is_dominant(self):
        """True when one tool clearly outscored every other in this turn.

        Dominance is a ratio, not a raw weight: keyword weights differ per
        tool, so only the gap between first and second place says whether
        the reading was decisive. A tie or a near-tie is not dominant,
        which is exactly the case where a personal-history question may
        belong to the archive instead.
        """
        scores = getattr(self, "_route_scores", ()) or ()
        if not scores:
            return False
        top = float(scores[0])
        second = float(scores[1]) if len(scores) > 1 else 0.0
        return top > 0 and (second <= 0 or top >= 2.0 * second)

    def _route_core_hits(self, low, core):
        """Sparse hits assembly over rb_route_core candidates: the
        Rust core already applied the exact/fuzzy/distinctive/
        slipped-noun gate per tool. Python adds punctuated-keyword
        regex scores and the stored-title path (stored-flag tools
        with no exact/punctuated/named evidence), mirroring the
        per-tool loop in route() exactly."""
        hits = {}
        _snames = core["snames"]
        for _i, _n in zip(core["cand_idx"], core["cand_score"]):
            hits[_snames[_i]] = _n
        _punct_hits = set()
        for _name, _entries in core["punct"].items():
            for _kw, _w, _kind in _entries:
                if _kw_rx(_kw).search(low):
                    hits[_name] = hits.get(_name, 0.0) + _w
                    _punct_hits.add(_name)
        _ex, _fz, _best = core["exact"], core["fuzzy"], core["bestnoun"]
        _named, _nslip = core["named"], core["namedslip"]
        for _i in core["stored_idx"]:
            _name = _snames[_i]
            if _name in _punct_hits or _ex[_i] or _named[_i] or _nslip[_i]:
                continue
            _npl = core["nonplain"].get(_name)
            if _npl and any(_noun_rx(w).search(low) for w in _npl):
                continue
            stored = self._stored_title(_name, low)
            if stored:
                self._turn_titles[_name] = stored
                hits[_name] = 2.0 * len(stored) + _fz[_i] + _best[_i]
        return hits

    def _route_finish(self, toks, hits, low):
        self._route_spec_override = False
        # the two best scores of this reading, kept for _route_is_dominant:
        # a turn that shares one incidental word with a store is not the
        # same as a turn that speaks the store's own vocabulary
        self._route_scores = ()
        _spec_mode = os.environ.get("REBAR_SPEC_ROUTE",
                                    "described").strip().lower()
        _spec_pick = None
        if _spec_mode not in ("", "0", "off"):
            _spec = self._spec_bm25_rank(low)
            if _spec is not None:
                _spec_pick = _spec[0]
        if not hits:
            # Nothing matched exactly, which is the only place fuzz may speak
            # about WEAK keywords: when a tool is already named, its real
            # vocabulary decides and a guess must not add a second tool. Two
            # tiers, because length is the whole risk. At seven letters and up
            # ordinary words rarely collide, so one slip stands alone and must
            # name exactly one tool ("shoppng" is "shopping"). Below seven the
            # colliding pairs are everywhere ("rules" is one slip from
            # "roles"), so a short keyword only counts when the tool is also
            # named by one of its own nouns: that keeps "novle" reachable
            # beside "dune" while a probe for the system prompt still reaches
            # nothing.
            near_hits = {}
            short_hits = {}
            for name, t in self.tools.items():
                n = 0.0
                for k in t["keywords"]:
                    if " " in k or ":" in k:
                        continue
                    if len(k) >= 7:
                        if any(len(w) >= 7 and _one_edit(w, k) for w in toks):
                            n += len(k)
                    elif len(k) >= 4:
                        if any(len(w) >= 4 and _one_edit(w, k) for w in toks):
                            short_hits[name] = (short_hits.get(name, 0.0)
                                                + 0.5 * len(k))
                if n:
                    near_hits[name] = n
            if len(near_hits) == 1:
                hits.update(near_hits)
            elif not near_hits:
                for name, sc in short_hits.items():
                    t = self.tools.get(name) or {}
                    named = any(_noun_rx(w).search(low)
                                for w in ((t.get("nouns") or {})
                                          .get("specific") or []))
                    if named:
                        hits[name] = sc
        if not hits:
            # A specific noun is topic evidence on its own. "remove the
            # honey" names a shopping row, but honey is only a declared noun
            # (not also a keyword like milk), so nothing scored and the turn
            # routed nowhere. Only tools nothing else claimed are considered,
            # and the weight stays below a real keyword hit: a noun says what
            # the turn is about, not what to do with it.
            for name, t in self.tools.items():
                matched = [w for w in
                           ((t.get("nouns") or {}).get("specific") or [])
                           if _noun_rx(w).search(low)]
                if matched:
                    hits[name] = 0.5 * max(len(w) for w in matched)
        if not hits:
            # Nothing in the registry names a tool, which is the only place a
            # routine may speak: where a keyword or a noun already answered, the
            # stated vocabulary decides and a habit must not overrule it. A
            # routine does not choose where a word goes, it remembers where it
            # went.
            r = self._routine_tool(toks)
            if r:
                return r
            if _spec_pick:
                self._route_spec_override = True
                return _spec_pick
            # A specific noun that exactly one tool owns is that tool's name.
            # "add rice" names the shopping list by the thing it stocks, but
            # rice is a noun and not a keyword, so the keyword pass scored
            # nothing for every tool and a plain, registered item was refused
            # as if the store had never heard of it. Only when nothing else
            # matched, and only when the ownership is unambiguous: a noun two
            # tools share still asks rather than guesses.
            named = [name for name, t in self.tools.items()
                     if self._named_by_noun(t, low)]
            if len(named) == 1:
                return named[0]
            return None
        # The verb a request opens with says what to do; a keyword says what
        # about. When that verb belongs to exactly one registered tool, that
        # tool is the one being asked even if another tool shares a keyword
        # ("play my playlist" is play_music, not add_to_playlist).
        _ranked = sorted(hits.values(), reverse=True)
        self._route_scores = tuple(_ranked[:2])
        owners = self._verb_owners()
        lead = None
        for w in toks:
            if w in owners:
                lead = w
            elif w.endswith("ing") and w[:-3] in owners:
                lead = w[:-3]
            elif w.endswith("s") and w[:-1] in owners:
                lead = w[:-1]
            if lead:
                break
        if lead and len(owners[lead]) == 1:
            owner = next(iter(owners[lead]))
            if owner in hits:
                return owner
        top = max(hits.values())
        best = [n for n, v in hits.items() if v == top]
        if len(best) > 1:
            # BM25 over the tied tools' spec texts breaks the tie by
            # evidence (the turn's words against each spec's description),
            # instead of asking. Only on a tie: keyword evidence already
            # exists, so this cannot route a turn nothing matched.
            pick = self._bm25_pick(toks, best)
            if pick:
                return pick
            return {"ambiguous_tools": best}
        if _spec_pick:
            names = (getattr(self, "_spec_bm25_cache", {}) or {}).get(
                "names") or set()
            override = best[0] in names and _spec_pick != best[0]
            if not override and best[0] not in names:
                # A described call tool may beat a store tool's incidental
                # keyword when the caller names one of the call tool's words.
                name_toks = [w for w in re.split(r"[^a-z0-9]+",
                                                 _spec_pick.lower())
                             if len(w) >= 4]
                override = any(
                    re.search(r"\b%s\b" % re.escape(w), low)
                    for w in name_toks)
            if override:
                self._route_spec_override = True
                return _spec_pick
        return best[0]


    def _bm25_pick(self, toks, candidates):
        """The tied tool whose spec text best matches the turn, or None
        when the BM25 scores do not separate (unique maximum required)."""
        import math
        texts = {}
        for name in candidates:
            t = self.tools.get(name) or {}
            parts = [name.replace("_", " "),
                     str(t.get("description") or ""),
                     " ".join(t["keywords"]),
                     " ".join((t.get("fields") or {}).keys())]
            texts[name] = re.findall(r"[a-z0-9]+", " ".join(parts).lower())
        n_docs = len(texts)
        if n_docs < 2:
            return None
        df = {}
        for words in texts.values():
            for w in set(words):
                df[w] = df.get(w, 0) + 1
        avgdl = sum(len(w) for w in texts.values()) / n_docs or 1.0
        scores = {}
        for name, words in texts.items():
            tf = {}
            for w in words:
                tf[w] = tf.get(w, 0) + 1
            dl = len(words) or 1
            s = 0.0
            for w in set(toks):
                if w not in tf:
                    continue
                idf = math.log(1 + (n_docs - df[w] + 0.5) / (df[w] + 0.5))
                f = tf[w]
                s += idf * (f * 2.2) / (f + 1.2 * (0.25 + 0.75 * dl / avgdl))
            scores[name] = s
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        if ranked[0][1] > ranked[1][1] > 0:
            return ranked[0][0]
        return None

    @staticmethod
    def _edit_le(a, b, k):
        """True when damerau(a, b) <= k (band early-exit). A transposition
        counts as ONE edit - the commonest keyboard slip (sepnt -> spent)
        is a repair, not a hallucination."""
        if a == b:
            return True
        if abs(len(a) - len(b)) > k:
            return False
        prev = list(range(len(b) + 1))
        pprev = None
        for i, ca in enumerate(a, 1):
            cur = [i]
            row_min = i
            for j, cb in enumerate(b, 1):
                v = min(prev[j] + 1, cur[j - 1] + 1,
                        prev[j - 1] + (ca != cb))
                if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                    v = min(v, pprev[j - 2] + 1)
                cur.append(v)
                if v < row_min:
                    row_min = v
            if row_min > k:
                return False
            pprev, prev = prev, cur
        return prev[-1] <= k

    def _named_by_noun(self, t, low):
        """True when one of the tool's own specific nouns names it here."""
        return any(_noun_rx(w).search(low)
                   for w in ((t.get("nouns") or {}).get("specific") or []))

    def _stored_title(self, tool, low):
        """The title `tool` holds that a possessive in the turn names, or "".

        "forget my test topic", "delete my drill bit size": the stored title is
        the evidence, exactly as it is for a question. The registry only stocks
        nouns for topics it decided in advance, so a topic the person invented
        would otherwise be reachable for reading and unreachable for
        forgetting.
        """
        if not re.search(r"\b(?:my|our)\b", low):
            return ""
        m = re.search(r"\b(?:my|our)\s+(.+?)\s*(?:\b(?:to|as|into|is|was)\b"
                      r"|[?.!]|$)", low)
        if not m:
            return ""
        topic = set(re.findall(r"[a-z0-9]+", m.group(1)))
        if not topic:
            return ""
        for r in self._read(tool):
            title = str(r.get("title", "")).strip()
            if title and topic == set(re.findall(r"[a-z0-9]+", title.lower())):
                return title
        return ""

    def _rec_date(self, rec):
        """The record's date as ISO yyyy-mm-dd, or None."""
        for v in rec.values():
            s = str(v)
            iso = RE_ISO.search(s)
            if iso:
                return iso.group(1)
            m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})$", s)
            if m:
                dd, mm, yy = int(m.group(1)), int(m.group(2)), int(m.group(3))
                yy += 2000 if yy < 100 else 0
                return "%04d-%02d-%02d" % (yy, mm, dd)
        return None

    def _cond_verdict(self, cond, rec):
        """(verdict, why) for a condition clause against a found record.
        verdict True/False, or None when the comparison cannot be made."""
        # Presence/ownership questions are answered by the lookup itself:
        # "if I have honey on my shopping list" or "if honey is on my
        # shopping list" found the record, so the condition is true.
        if re.match(r"^\s*(?:i|we)\s+have\b", cond or "", re.I) or re.search(
                r"\b(?:on|in|at)\s+(?:my|the|your|our)\s+"
                r"(?:shopping\s+list|list|records?|store|fridge)\b",
                cond or "", re.I):
            subj0 = rec.get("title", rec.get("item", rec.get("id", "it")))
            return (True, "on record: %s" % subj0)
        m = COND_TAIL_RE.search(cond)
        tail = (m.group(1) if m else cond).strip().strip(".?!")
        low = tail.lower()
        subj = rec.get("title", rec.get("item", rec.get("id", "it")))
        # 'is added', 'is on the list', 'is there': the condition asks whether
        # the thing is on record, and the lookup already answered that.
        # Comparing the completion verb as if it were a value would call a
        # thing that IS there a mismatch.
        if (re.match(r"^(?:added|created|logged|recorded|bought|ordered|"
                     r"there|present|done|set|tracked|complete|completed)\b",
                     low)
                or re.match(r"^(?:on|in|at)\s+(?:my|the|your|our)\b", low)):
            # a completion verb or a location phrase ('on my shopping list',
            # 'in the fridge') asks whether the thing is there, and the
            # lookup already answered that
            return (True, "on record: %s" % subj)
        d = self._rec_date(rec)
        from datetime import datetime, timedelta
        from core_py.shared_words import base_date
        today = base_date()
        if d is not None:
            try:
                dv = datetime.strptime(d, "%Y-%m-%d").date()
            except ValueError:
                dv = None
            if dv is not None:
                delta = (dv - today).days
                if low in ("today",):
                    return (delta == 0,
                            "%s is %s (today)" % (subj, d))
                if low in ("tomorrow",):
                    return (delta == 1,
                            "%s is %s (tomorrow is %s)"
                            % (subj, d, (today + timedelta(days=1)
                                         ).strftime("%Y-%m-%d")))
                if low in ("next week", "next 7 days", "coming week",
                           "this week", "the next week"):
                    return (1 <= delta <= 7,
                            "%s is %s (%d days from today)"
                            % (subj, d, delta))
                if low in ("next month", "this month"):
                    return (0 <= delta <= 31,
                            "%s is %s (%d days from today)"
                            % (subj, d, delta))
                for op, pat in (("before", r"^before\s+(.+)$"),
                                ("after", r"^after\s+(.+)$"),
                                ("on", r"^(?:on|in)\s+(.+)$")):
                    mm2 = re.match(pat, low)
                    if mm2:
                        thr = self.ex_date(mm2.group(1)) \
                            or self._rec_date({"d": mm2.group(1)})
                        if not thr:
                            return (None, "cannot read the date in '%s'"
                                    % tail)
                        dv2 = datetime.strptime(thr, "%Y-%m-%d").date()
                        ok = (dv < dv2 if op == "before"
                              else dv > dv2 if op == "after" else dv == dv2)
                        return (ok, "%s is %s, %s is %s"
                                % (subj, d, op, thr))
                if low in ("past", "over", "recently", "last week",
                           "earlier"):
                    return (delta < 0, "%s is %s (%d days ago)"
                            % (subj, d, -delta))
        # equality: every content word of the tail occurs on the record
        words = [w for w in re.findall(r"[a-z0-9]+", low)
                 if w not in COND_STOP]
        hay = " ".join(str(v) for v in rec.values()).lower()
        if words and all(w in hay for w in words):
            return (True, "on record: %s = %s"
                    % (subj, rec.get("value", rec.get("item", ""))))
        if words and all(w not in hay for w in words):
            return (False, "on record %s does not match '%s'"
                    % (subj, tail))
        return (None, "cannot compare '%s' against %s" % (tail, subj))

    def _cond_lookup(self, cond):
        """Run a condition as a READ-ONLY lookup.

        Returns (records, blocked): blocked is True when answering the
        condition would have written something, which is refused rather than
        evaluated. The lookup subject must not carry its own threshold, so
        the predicate tail is stripped or the query filters on 'tomorrow' and
        finds nothing."""
        saved_plan, saved_pending = self.plan, self.pending
        self._read_only = True
        # a lookup runs outside the plan it belongs to: an active plan with
        # pending steps would otherwise answer the condition with 'a plan is
        # still in progress' instead of looking the thing up
        self.plan, self.pending = None, None
        r, wrote, empty = None, False, False
        try:
            cq = COND_TAIL_RE.sub(" ", cond)
            _have = re.match(r"^\s*(i|we)\s+have\s+(.+)$", cond or "", re.I)
            if _have:
                cq = ("do we have " if _have.group(1).lower() == "we"
                      else "do i have ") + _have.group(2).strip()
            cq = re.sub(r"\s*\b(?:before|after|on|in)\s+[^,]+$", " ", cq,
                        flags=re.IGNORECASE)
            cq = " ".join(cq.split()) or cond
            for form in (cq, "when " + cq, "what " + cq):
                try:
                    from core_py import subturn
                    rr = subturn.run(self, form)
                except ReadOnlyWrite:
                    # the guard refused the write before it happened: this
                    # form is write-shaped, so the condition stays blocked
                    wrote = True
                    continue
                if rr.get("status") == "pending_confirm" \
                        or rr.get("action") in ("create", "edit", "delete"):
                    # a write is not an answer: note that answering this
                    # would have written, drop the half-made proposal and
                    # keep looking for a plain lookup
                    wrote = True
                    self.pending = None
                    continue
                if rr.get("status") == "done" and rr.get("action") == "query":
                    if rr.get("records"):
                        r = rr
                        break
                    # A lookup that ran and found nothing is a negative
                    # answer, not an unknown one: 'if caviar is on my
                    # shopping list' is false when there is no caviar. The
                    # old code kept looking and reported "can't tell".
                    empty = True
        finally:
            self._read_only = False
            self.plan, self.pending = saved_plan, saved_pending
        if r:
            return r["records"], False
        # [] means "the lookup answered: nothing"; None means "no answer"
        return ([] if empty and not wrote else None), (r is None and wrote)
