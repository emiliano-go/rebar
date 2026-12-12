"""Routing (ToolCtl mixin)."""
import json
import os
import re
import sys
import time


from system.shared import (CREATE_VERBS, DELETE_VERBS, EDIT_VERBS,
                     QUERY_VERBS, WEEK, ReadOnlyWrite)
from system.shared import _noun_rx

from system.shared_words import COND_STOP, COND_TAIL_RE
from system.shared import RE_ISO, _one_edit, _one_slip
from system.shared_words import _kw_rx, _name_forms

_NAME_FORMS_CACHE = {}


def _name_forms_cached(name):
    hit = _NAME_FORMS_CACHE.get(name)
    if hit is None:
        hit = _NAME_FORMS_CACHE[name] = _name_forms(name)
    return hit

_PLAIN_KW = re.compile(r"[a-z0-9 ]+\Z")

_ROUTE_LIB = None
_ROUTE_LIB_TRIED = False


def _route_lib():
    """The fastpath Rust library (rb_route_match), or None. Same loading
    contract as organ.spanselect: built libfastpath.so, REBAR_FASTPATH=0
    disables, any failure falls back to the Python regex loops."""
    global _ROUTE_LIB, _ROUTE_LIB_TRIED
    if _ROUTE_LIB_TRIED:
        return _ROUTE_LIB
    _ROUTE_LIB_TRIED = True
    if os.environ.get("REBAR_FASTPATH", "1") == "0":
        return None
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(os.path.dirname(here), "fastpath-rs", "target",
                          "release", "libfastpath.so"),
             os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            lib.rb_route_match.restype = ctypes.c_int
            lib.rb_route_match.argtypes = [
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_free_u8.restype = None
            lib.rb_free_u8.argtypes = [ctypes.POINTER(ctypes.c_uint8),
                                       ctypes.c_size_t]
            try:
                lib.rb_slip_batch.restype = ctypes.c_int
                lib.rb_slip_batch.argtypes = [
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.POINTER(ctypes.c_size_t)]
            except Exception:
                pass
            try:
                lib.rb_route_score.restype = ctypes.c_int
                lib.rb_route_score.argtypes = [
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                    ctypes.POINTER(ctypes.c_size_t)]
                lib.rb_free_f32.restype = None
                lib.rb_free_f32.argtypes = [ctypes.POINTER(ctypes.c_float),
                                            ctypes.c_size_t]
            except Exception:
                lib.rb_route_score = None
            _ROUTE_LIB = lib
            return lib
        except Exception:
            continue
    return None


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
        self._novel_snap = None
        # unicode letters count: a novel item may be accented (cafe' with
        # an e-acute is still a noun candidate)
        prev = ""
        for m in re.finditer(r"[^\W\d_]{3,}", low):
            w = m.group(0)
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
        mods = []
        for i in range(len(words) - 1, -1, -1):
            w = words[i]
            if not w or w.isdigit() or w in self.NUMBER_WORDS \
                    or w in self.LABEL_STOP or w in self.QUANT_WORDS \
                    or w in CREATE_VERBS or w in EDIT_VERBS \
                    or w in DELETE_VERBS or w in QUERY_VERBS or w in WEEK \
                    or w in ("down", "up", "off", "out"):
                # particles of phrase verbs ("jot down milk") are grammar,
                # not modifiers - the walk stops at the particle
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


    def _rust_kw_matches(self, low):
        """Plain keywords ([a-z0-9 ]+) present in `low`, via the Rust
        token n-gram matcher (rb_route_match), or None when unavailable.
        The returned set is exactly the keywords whose _kw_rx regex
        would match for plain keywords; punctuated keywords stay on the
        Python regex path in route(). Accumulation logic is unchanged."""
        lib = _route_lib()
        if lib is None:
            return None
        try:
            import ctypes
            def _gram_h(ids):
                _M = (1 << 64) - 1
                _n = len(ids)
                _h = 0
                for _j, _i in enumerate(ids):
                    _x = ((_i + 1) * 0x9E3779B97F4A7C15) & _M
                    _s = ((_n - 1 - _j) * 8) % 64
                    if _s:
                        _x = ((_x << _s) | (_x >> (64 - _s))) & _M
                    _h = (_h + _x) & _M
                return _h
            # Cheap fingerprint: hashing every keyword list per turn
            # cost more than the Rust match saved (bench: 1.04x). Names
            # join is ~4KB of str - microseconds.
            key = (len(self.tools),
                   hash("\x00".join(self.tools.keys())),
                   sum(len(t.get("keywords") or [])
                       + len(t.get("strong_keywords") or [])
                       for t in self.tools.values()))
            cache = getattr(self, "_route_kw_cache", None)
            if cache is None or cache[0] != key:
                vocab, kw_strs, kw_data, kw_lens = {}, [], [], []
                kw_hashes = []
                seen = set()
                for name, t in self.tools.items():
                    pool = (list(t.get("keywords") or [])
                            + list(t.get("strong_keywords") or [])
                            + list(_name_forms_cached(name))
                            + [wn.lower() for wn in
                               ((t.get("nouns") or {}).get("specific") or [])])
                    for kw in pool:
                        if kw in seen or not _PLAIN_KW.match(kw):
                            continue
                        seen.add(kw)
                        toks = re.findall(r"[a-z0-9]+", kw)
                        if not toks:
                            continue
                        ids = []
                        for w in toks:
                            wid = vocab.setdefault(w, len(vocab) + 1)
                            ids.append(wid)
                        kw_strs.append(kw)
                        kw_data.extend(ids)
                        kw_lens.append(len(ids))
                        kw_hashes.append(_gram_h(ids))
                _ent = sorted(zip(kw_hashes, range(len(kw_strs))))
                kh_arr = (ctypes.c_uint64 * len(_ent))(*[h_ for h_, _i in _ent])
                ki_arr = (ctypes.c_uint32 * len(_ent))(*[_i for _h, _i in _ent])
                _snames = list(self.tools.keys())
                _tidx = {n: i for i, n in enumerate(_snames)}
                _uniq = self._distinctive_kws()
                _sd, _sl, _sw, _st, _punct = [], [], [], [], {}
                for _name in _snames:
                    _t = self.tools[_name]
                    _occ = [(k, (1.5 if k in _uniq else 1.0) * len(k), "b")
                            for k in (_t.get("keywords") or [])]
                    _occ += [(k, 2.0 * len(k), "s")
                             for k in (_t.get("strong_keywords") or [])]
                    _occ += [(f, 2.5 * len(f), "f")
                             for f in _name_forms_cached(_name)]
                    for _kw, _w, _kind in _occ:
                        if _PLAIN_KW.match(_kw):
                            _ids = [vocab.get(w_, 0) for w_ in
                                    re.findall(r"[a-z0-9]+", _kw)]
                            _sd.extend(_ids)
                            _sl.append(len(_ids))
                            _sw.append(_w)
                            _st.append(_tidx[_name])
                        else:
                            _punct.setdefault(_name, []).append((_kw, _w, _kind))
                cache = (key, vocab, kw_strs,
                         (ctypes.c_uint32 * len(kw_data))(*kw_data),
                         (ctypes.c_uint32 * len(kw_lens))(*kw_lens),
                         (ctypes.c_uint32 * len(_sd))(*_sd),
                         (ctypes.c_uint32 * len(_sl))(*_sl),
                         (ctypes.c_float * len(_sw))(*_sw),
                         (ctypes.c_uint32 * len(_st))(*_st),
                         _snames, _punct, kh_arr, ki_arr)
                self._route_kw_cache = cache
                self._route_plain_set = set(kw_strs)
            _key, vocab, kw_strs, kw_data_arr, kw_lens_arr = cache[:5]
            _kh = cache[11] if len(cache) > 11 else None
            _ki = cache[12] if len(cache) > 12 else None
            text_ids = [vocab.get(w, 0)
                        for w in re.findall(r"[a-z0-9]+", low)]
            text_arr = (ctypes.c_uint32 * len(text_ids))(*text_ids)
            ptr = ctypes.POINTER(ctypes.c_uint8)()
            out_len = ctypes.c_size_t(0)
            if _kh is not None and getattr(lib, "rb_route_match_idx", None) is not None:
                # argtypes are load-bearing: without them ctypes passes
                # Python ints as c_int and stack-passed size_t params
                # (n_kw here) arrive with garbage upper bits.
                lib.rb_route_match_idx.argtypes = [
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint64),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint32)),
                    ctypes.POINTER(ctypes.c_size_t)]
                lib.rb_route_match_idx.restype = ctypes.c_int
                _p32 = ctypes.POINTER(ctypes.c_uint32)()
                _olen = ctypes.c_size_t(0)
                rc = lib.rb_route_match_idx(
                    text_arr, len(text_ids), _kh, _ki, len(_kh),
                    kw_data_arr, kw_lens_arr,
                    len(kw_strs), ctypes.byref(_p32), ctypes.byref(_olen))
                if rc != 0:
                    return None
                try:
                    _buf = ctypes.cast(
                        _p32, ctypes.POINTER(ctypes.c_uint32 * _olen.value))
                    return {kw_strs[i] for i in _buf.contents}
                finally:
                    lib.rb_free_u32(_p32, _olen.value)
            rc = lib.rb_route_match(
                text_arr, len(text_ids), kw_data_arr, len(kw_data_arr),
                kw_lens_arr, len(kw_strs),
                ctypes.byref(ptr), ctypes.byref(out_len))
            if rc != 0:
                return None
            try:
                buf = ctypes.cast(
                    ptr, ctypes.POINTER(ctypes.c_uint8 * out_len.value))
                hits = [buf.contents[i] for i in range(out_len.value)]
            finally:
                lib.rb_free_u8(ptr, out_len.value)
            return {kw_strs[i] for i, h in enumerate(hits) if h}
        except Exception:
            return None

    def _rust_slip(self, toks):
        """Query strings within one Damerau slip of any text token, via
        rb_slip_batch, or None when unavailable. Covers both slip scans
        in route(): the _named specific-noun scan and the strong-keyword
        fuzzy scan (73% of route time at 396 tools, profiled 11/12/26 -
        356k _one_slip calls per 171 routes)."""
        lib = _route_lib()
        if lib is None or not toks:
            return None
        try:
            import ctypes
            from array import array
            key = (len(self.tools),
                   hash("\x00".join(self.tools.keys())),
                   sum(len(t.get("keywords") or [])
                       + len(t.get("strong_keywords") or [])
                       for t in self.tools.values()))
            cache = getattr(self, "_slip_kw_cache", None)
            if cache is None or cache[0] != key:
                qs, seen = [], set()
                noun_sets = {}
                for _nm, t in self.tools.items():
                    pool = [wn.lower()
                            for wn in ((t.get("nouns") or {}).get("specific") or [])
                            if " " not in wn and len(wn) >= 4]
                    noun_sets[_nm] = frozenset(pool)
                    pool += [k for k in (t.get("strong_keywords") or [])
                             if len(k) >= 4 and " " not in k]
                    for q in pool:
                        if q not in seen:
                            seen.add(q)
                            qs.append(q)
                q_data, q_lens = array("I"), []
                for q in qs:
                    a = array("I")
                    a.frombytes(q.encode("utf-32-le"))
                    q_data.extend(a)
                    q_lens.append(len(a))
                cache = (key, qs,
                         (ctypes.c_uint32 * len(q_data))(*q_data),
                         (ctypes.c_uint32 * len(q_lens))(*q_lens))
                self._slip_kw_cache = cache
                self._slip_noun_sets = noun_sets
            _key, qs, q_data_arr, q_lens_arr = cache
            t_data, t_lens = array("I"), []
            for w in toks:
                a = array("I")
                a.frombytes(w.encode("utf-32-le"))
                t_data.extend(a)
                t_lens.append(len(a))
            t_arr = (ctypes.c_uint32 * len(t_data))(*t_data)
            tl_arr = (ctypes.c_uint32 * len(t_lens))(*t_lens)
            ptr = ctypes.POINTER(ctypes.c_uint8)()
            out_len = ctypes.c_size_t(0)
            if getattr(lib, "rb_slip_strings", None) is not None:
                rc = lib.rb_slip_strings(
                    t_arr, tl_arr, len(t_lens), q_data_arr, q_lens_arr,
                    len(qs), ctypes.byref(ptr), ctypes.byref(out_len))
                if rc != 0:
                    return None
                try:
                    raw = ctypes.string_at(ptr, out_len.value) \
                        if out_len.value else b""
                finally:
                    lib.rb_free_u8(ptr, out_len.value)
                return {p.decode("utf-8") for p in raw.split(b"\x00") if p}
            rc = lib.rb_slip_batch(
                t_arr, tl_arr, len(t_lens), q_data_arr, q_lens_arr, len(qs),
                ctypes.byref(ptr), ctypes.byref(out_len))
            if rc != 0:
                return None
            try:
                buf = ctypes.cast(
                    ptr, ctypes.POINTER(ctypes.c_uint8 * out_len.value))
                hits = [buf.contents[i] for i in range(out_len.value)]
            finally:
                lib.rb_free_u8(ptr, out_len.value)
            return {qs[i] for i, h in enumerate(hits) if h}
        except Exception:
            return None

    def _rust_route_scores(self, low):
        """Per-tool exact-stage scores from Rust (rb_route_score), as
        (scores_by_name, punctuated_entries) or None. Punctuated
        keywords are not in the Rust arrays; the caller adds those by
        regex (few per tool)."""
        lib = _route_lib()
        if lib is None or getattr(lib, "rb_route_score", None) is None:
            return None
        try:
            import ctypes
            if getattr(self, "_route_kw_cache", None) is None:
                self._rust_kw_matches(low)  # populates _route_kw_cache
            cache = getattr(self, "_route_kw_cache", None)
            if cache is None or len(cache) < 10:
                return None
            (_key, vocab, _ks, _kd, _kl, sd, sl, sw, st, snames, punct) = cache[:11]
            text_ids = [vocab.get(w, 0)
                        for w in re.findall(r"[a-z0-9]+", low)]
            t_arr = (ctypes.c_uint32 * len(text_ids))(*text_ids)
            ptr = ctypes.POINTER(ctypes.c_float)()
            out_len = ctypes.c_size_t(0)
            lib.rb_route_score.argtypes = [
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                ctypes.POINTER(ctypes.c_size_t)]
            lib.rb_route_score.restype = ctypes.c_int
            rc = lib.rb_route_score(
                t_arr, len(text_ids), sd, len(sd), sl, len(sl), sw, st,
                len(snames), ctypes.byref(ptr), ctypes.byref(out_len))
            if rc != 0:
                return None
            try:
                buf = ctypes.cast(
                    ptr, ctypes.POINTER(ctypes.c_float * out_len.value))
                scores = [buf.contents[i] for i in range(out_len.value)]
            finally:
                lib.rb_free_f32(ptr, out_len.value)
            return ({snames[i]: scores[i] for i in range(len(snames))
                     if scores[i] > 0}, punct)
        except Exception:
            return None

    def route(self, text):
        low = text.lower()
        toks = [w for w in re.split(r"[^a-z0-9:/]+", low) if w]
        uniq = self._distinctive_kws()
        # resolve() runs after route() in the same turn, and the exact title a
        # turn names is that record's identity, so carry the per-tool answer
        # across instead of re-deriving it there
        self._turn_titles = {}
        # resolution needs the sentence too: a tie is only a tie when the turn
        # could not tell the records apart, and only the text knows that
        self._turn_text = low
        hits = {}
        _matched = self._rust_kw_matches(low)
        _slip = self._rust_slip(toks)
        _rs = self._rust_route_scores(low)
        _score_map, _punct = _rs if _rs else (None, {})
        _plain = getattr(self, "_route_plain_set", ()) \
            if _matched is not None else ()

        def _hit(k):
            if _matched is not None and k in _plain:
                return k in _matched
            return bool(_kw_rx(k).search(low))

        for name, t in self.tools.items():
            # weighted v3: length-weighted - a keyword's evidence scales
            # with its length (a 27-char full-name handle is far more
            # specific than a 4-char token like 'unit'). Strong (name)
            # hits still weigh 2x base, distinctive-token 1.5x, shared 1x
            n = 0.0
            strong = t.get("strong_keywords", [])
            if _score_map is not None:
                n = _score_map.get(name, 0.0)
                exact = ({k for k in strong if k in _matched}
                         if _matched is not None else set())
                for _kw, _w, _kind in _punct.get(name, ()):
                    if _kw_rx(_kw).search(low):
                        n += _w
                        if _kind == "s":
                            exact.add(_kw)
            else:
                for k in t["keywords"]:
                    if _hit(k):
                        n += (1.5 if k in uniq else 1.0) * len(k)
                exact = set()
                for k in strong:
                    if _hit(k):
                        n += 2.0 * len(k)
                        exact.add(k)
                # A tool's own name outranks a strong keyword, because a name is as
                # close as a sentence gets to an instruction about where to look.
                # "how much did i spend in my ledger" names the ledger and only
                # implies spending, and the topic word used to win; a tool that
                # cannot answer the shape then says what it can do instead of
                # letting a different tool guess at what was meant.
                for form in _name_forms_cached(name):
                    if _hit(form):
                        n += 2.5 * len(form)
            # A slip only counts where the tool is otherwise named, by an
            # exact keyword or by one of its own nouns: "does" is one slip
            # from "dose", and a question about giraffes must not reach the
            # medicine cabinet on that alone. So ask that FIRST and skip the
            # slip scan for the tools the answer cannot be about: the scan
            # walks an edit matrix per token per keyword, and it was 38% of
            # the whole turn for evidence that was then thrown away.
            # a slipped specific noun ("dniner", "amoxiillin") also opens
            # the gate: with every content word mistyped, no exact hit
            # survives to let the fuzzy scan run at all
            _spec_nouns = ((t.get("nouns") or {}).get("specific") or [])
            if _matched is not None:
                _named = any(wn.lower() in _matched for wn in _spec_nouns
                             if _PLAIN_KW.match(wn.lower()))
                if not _named:
                    _named = any(_noun_rx(wn).search(low)
                                 for wn in _spec_nouns
                                 if not _PLAIN_KW.match(wn.lower()))
            else:
                _named = self._named_by_noun(t, low)
            _named_exact = _named
            if _slip is not None:
                _nsets = getattr(self, "_slip_noun_sets", None)
                _nset = _nsets.get(name) if _nsets else None
                _named = _named or (
                    bool(_nset & _slip) if _nset is not None else
                    any(wn.lower() in _slip for wn in _spec_nouns
                        if " " not in wn and len(wn) >= 4))
            else:
                _named = _named or any(
                    len(w) >= 3 and _one_slip(w, wn.lower())
                    for wn in _spec_nouns
                    if " " not in wn and len(wn) >= 4
                    for w in toks)
            if not n and not _named:
                # A tool whose contract says its topics come from the store is
                # named by the titles it actually holds. This was spelled
                # "name == facts", which turned the one true statement about
                # invented topics into a special case for one tool. The
                # declaration is the contract, so every store tool answers to
                # it, including the ones added after this line was written.
                if (t.get("capability") or {}).get("topics_from") != "stored":
                    continue
                stored = self._stored_title(name, low)
                if not stored:
                    continue
                self._turn_titles[name] = stored
                # a stored title is this tool's own evidence. Weight it like a
                # strong keyword of its own length, so a topic the person
                # invented reaches the store instead of the web.
                n += 2.0 * len(stored)
            fuzzy = 0.0
            for k in strong:
                if k in exact:
                    continue
                # One slip of the keyboard is still this keyword's evidence,
                # at half weight: "sped"/"speend"/"spned" are "spend", and
                # without this a misspelt query verb lost the tool entirely
                # and the decoder then answered a TRUNCATED version of the
                # question. Exactly one edit, never two - two slips reach
                # ordinary words ("eating" is two from "meeting") - and weak
                # keywords get no tolerance at all.
                if len(k) >= 4 and " " not in k and (
                        (k in _slip) if _slip is not None
                        else any(_one_slip(w, k) for w in toks)):
                    # a slipped VERB is the action signal itself, so it
                    # weighs what its exact form weighs; a slipped noun
                    # stays at half, where topic words shared across
                    # tools ("lunch" the meeting and the expense) would
                    # otherwise outvote the verb that says which tool
                    # the turn is about ("spned on lunch" is expenses)
                    if k in CREATE_VERBS or k in EDIT_VERBS \
                            or k in DELETE_VERBS:
                        fuzzy += 2.0 * len(k)
                    else:
                        fuzzy += 1.0 * len(k)
            if fuzzy:
                n += fuzzy
            if not n:
                # No exact evidence at all for this tool: a slipped
                # DISTINCTIVE keyword ("resding" for reading - seven
                # letters, owned by no sibling) still names it. One slip
                # only, and only where the exact vocabulary said nothing,
                # so a tool already named exact is never outvoted by fuzz.
                for k in t["keywords"]:
                    if k in uniq and len(k) >= 7 and " " not in k \
                            and ":" not in k and any(
                                len(w) >= 5 and _one_slip(w, k) for w in toks):
                        n += 1.0 * len(k)
                        break
            # A slipped specific noun ("amoxiillin", "txi") is evidence
            # like a slipped strong keyword: one slip, the longest such
            # noun only, and never for a noun that already matched
            # exactly. On its own it speaks only when the noun is long
            # (>=7, where one slip rarely collides: "tax"~"taxi" must
            # not name expenses for an unheld "tax return" title) or
            # the tool already has exact evidence (_named_exact/n).
            best_noun = 0
            for wn in _spec_nouns:
                if " " in wn or len(wn) < 4 or _noun_rx(wn).search(low):
                    continue
                if _slip is not None:
                    if wn.lower() in _slip:
                        best_noun = max(best_noun, len(wn))
                elif any(len(w) >= 3 and _one_slip(w, wn.lower())
                         for w in toks):
                    best_noun = max(best_noun, len(wn))
            if n or _named_exact or best_noun >= 7:
                n += 1.0 * best_noun
            if n:
                hits[name] = n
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
            # Nothing in the registry names a tool, which is the only place a
            # routine may speak: where a keyword or a noun already answered, the
            # stated vocabulary decides and a habit must not overrule it. A
            # routine does not choose where a word goes, it remembers where it
            # went.
            r = self._routine_tool(toks)
            if r:
                return r
            return None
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
        from system.shared_words import base_date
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
        r, wrote = None, False
        try:
            cq = COND_TAIL_RE.sub(" ", cond)
            cq = re.sub(r"\s*\b(?:before|after|on|in)\s+[^,]+$", " ", cq,
                        flags=re.IGNORECASE)
            cq = " ".join(cq.split()) or cond
            for form in (cq, "when " + cq, "what " + cq):
                try:
                    rr = self._handle(form)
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
                if rr.get("status") == "done" and rr.get("action") == "query" \
                        and rr.get("records"):
                    r = rr
                    break
        finally:
            self._read_only = False
            self.plan, self.pending = saved_plan, saved_pending
        return (r["records"] if r else None), (r is None and wrote)

