"""Fastpath bridges for routing (ToolCtl mixin): Rust keyword match,
slip scan and route scoring behind REBAR_FASTPATH, with pure-Python
fallbacks in system/routing.py when the library is unavailable."""
import os
import re


from core_py.shared_words import _name_forms
from core_py.shared import CREATE_VERBS, DELETE_VERBS, EDIT_VERBS


_NAME_FORMS_CACHE = {}


def _name_forms_cached(name):
    hit = _NAME_FORMS_CACHE.get(name)
    if hit is None:
        hit = _NAME_FORMS_CACHE[name] = _name_forms(name)
    return hit


def _name_form_owners(tools):
    """Which tools answer to each name form or vocabulary word.

    A multiword tool name collapses to its last word as a spoken form
    ("rate_book" -> "book"), and that word is often another tool's own
    keyword ("book_restaurant" hears "book" too). The form is then not
    evidence for either of them, so the owner map lets the scorer weigh a
    shared form below an unshared one instead of letting the shortest
    name win by accident.
    """
    owners = {}
    for name, t in (tools or {}).items():
        words = set(t.get("keywords") or [])
        words |= set(t.get("strong_keywords") or [])
        for ns in (t.get("nouns") or {}).values():
            words |= {str(x).lower() for x in (ns or [])}
        for vs in (t.get("verbs") or {}).values():
            words |= {str(x).lower() for x in (vs or [])}
        for form in _name_forms_cached(name):
            owners.setdefault(form, set()).add(name)
        for w in words:
            owners.setdefault(w, set()).add(name)
    return owners


_PLAIN_KW = re.compile(r"[a-z0-9 ]+\Z")


_ROUTE_LIB = None
_ROUTE_LIB_TRIED = False


def _route_lib():
    """The fastpath Rust library (rb_route_match), or None. Same loading
    contract as organ.spanselect: built librebar_core.so, REBAR_FASTPATH=0
    disables, any failure falls back to the Python regex loops."""
    global _ROUTE_LIB, _ROUTE_LIB_TRIED
    if _ROUTE_LIB_TRIED:
        return _ROUTE_LIB
    _ROUTE_LIB_TRIED = True
    if os.environ.get("REBAR_FASTPATH", "1") == "0":
        return None
    import ctypes
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.join(os.path.dirname(here), "core-rs", "target",
                          "release", "librebar_core.so"),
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
            _U32 = ctypes.POINTER(ctypes.c_uint32)
            _F32 = ctypes.POINTER(ctypes.c_float)
            _U8P = ctypes.POINTER(ctypes.c_uint8)
            _SZ = ctypes.c_size_t
            try:
                lib.rb_route_match_idx.restype = ctypes.c_int
                lib.rb_route_match_idx.argtypes = [
                    _U32, _SZ,
                    ctypes.POINTER(ctypes.c_uint64),
                    _U32, _SZ,
                    _U32,
                    _U32, _SZ,
                    ctypes.POINTER(_U32),
                    ctypes.POINTER(_SZ)]
            except Exception:
                lib.rb_route_match_idx = None
            try:
                lib.rb_slip_strings.restype = ctypes.c_int
                lib.rb_slip_strings.argtypes = [
                    _U32, _U32, _SZ, _U32, _U32, _SZ,
                    ctypes.POINTER(_U8P), ctypes.POINTER(_SZ)]
            except Exception:
                lib.rb_slip_strings = None
            try:
                lib.rb_route_core.restype = ctypes.c_int
                lib.rb_route_core.argtypes = (
                    [_U32, _SZ] * 3
                    + [_U32, _SZ, _U32, _F32, _U32, _SZ]
                    + [_U32, _SZ, _U32, _U32, _U32, _U32, _U32, _U8P, _SZ]
                    + [_U32, _SZ, _U32, _U32, _SZ, _U32, _U32, _U8P, _SZ]
                    + [_U32, _SZ, _U32, _U32, _U32, _SZ]
                    + [_SZ,
                       ctypes.POINTER(_F32), ctypes.POINTER(_F32),
                       ctypes.POINTER(_U8P), ctypes.POINTER(_U8P),
                       ctypes.POINTER(_U32), ctypes.POINTER(_U32),
                       ctypes.POINTER(_SZ),
                       ctypes.POINTER(_U32), ctypes.POINTER(_F32),
                       ctypes.POINTER(_SZ),
                       ctypes.POINTER(ctypes.c_uint64), _U32, _SZ])
            except Exception:
                lib.rb_route_core = None
            try:
                lib.rb_free_u32.restype = None
                lib.rb_free_u32.argtypes = [_U32, _SZ]
            except Exception:
                pass
            _ROUTE_LIB = lib
            return lib
        except Exception:
            continue
    return None



class RouteRsMixin:
    def _name_form_weight(self, name, form):
        """2.5 for a form only this tool answers to, 1.0 when it is shared."""
        cache = getattr(self, "_nf_weight_cache", None)
        key = tuple(sorted(self.tools))
        if cache is None or cache[0] != key:
            cache = (key, _name_form_owners(self.tools))
            self._nf_weight_cache = cache
        return 2.5 if cache[1].get(form, set()) <= {name} else 1.0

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
            from array import array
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
                    _occ += [(f, self._name_form_weight(_name, f) * len(f), "f")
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
                def _cp(s):
                    _a = array("I")
                    _a.frombytes(s.encode("utf-32-le"))
                    return _a
                _scpd, _scpl, _stokd, _stokl = [], [], [], []
                _stool, _swlen, _sverb = [], [], []
                _ntokd, _ntokl, _ncpd = [], [], []
                _ntool, _nwlen, _nslip = [], [], []
                _dcpd, _dcpl, _dtool, _dwlen = [], [], [], []
                _stored, _nonplain = [], {}
                for _name in _snames:
                    _t = self.tools[_name]
                    _ti = _tidx[_name]
                    _stored.append((_t.get("capability") or {})
                                   .get("topics_from") == "stored")
                    _np = tuple(wn for wn in
                                ((_t.get("nouns") or {}).get("specific") or [])
                                if not _PLAIN_KW.match(wn.lower()))
                    if _np:
                        _nonplain[_name] = _np
                    for _k in (_t.get("strong_keywords") or []):
                        if len(_k) >= 4 and " " not in _k:
                            _a = _cp(_k)
                            _scpd.extend(_a)
                            _scpl.append(len(_a))
                            _tok = [vocab.get(w_, 0) for w_ in
                                    re.findall(r"[a-z0-9]+", _k)]
                            _stokd.extend(_tok)
                            _stokl.append(len(_tok))
                            _stool.append(_ti)
                            _swlen.append(len(_k))
                            _sverb.append(1 if _k in CREATE_VERBS
                                          or _k in EDIT_VERBS
                                          or _k in DELETE_VERBS else 0)
                    for _wn in ((_t.get("nouns") or {}).get("specific") or []):
                        _lw = _wn.lower()
                        if not _PLAIN_KW.match(_lw):
                            continue
                        _a = _cp(_lw)
                        _ncpd.extend(_a)
                        _tok = [vocab.get(w_, 0) for w_ in
                                re.findall(r"[a-z0-9]+", _lw)]
                        _ntokd.extend(_tok)
                        _ntokl.append(len(_tok))
                        _ntool.append(_ti)
                        _nwlen.append(len(_a))
                        _nslip.append(1 if " " not in _wn
                                      and len(_wn) >= 4 else 0)
                    for _k in (_t.get("keywords") or []):
                        if _k in _uniq and len(_k) >= 7 and " " not in _k \
                                and ":" not in _k:
                            _a = _cp(_k)
                            _dcpd.extend(_a)
                            _dcpl.append(len(_a))
                            _dtool.append(_ti)
                            _dwlen.append(len(_k))
                def _arr(_vals, _ty):
                    return (_ty * len(_vals))(*_vals) if _vals else (_ty * 0)()
                _core = (_arr(_scpd, ctypes.c_uint32), _arr(_scpl, ctypes.c_uint32),
                         _arr(_stokd, ctypes.c_uint32), _arr(_stokl, ctypes.c_uint32),
                         _arr(_stool, ctypes.c_uint32), _arr(_swlen, ctypes.c_uint32),
                         (ctypes.c_uint8 * len(_sverb))(*_sverb),
                         _arr(_ntokd, ctypes.c_uint32), _arr(_ntokl, ctypes.c_uint32),
                         _arr(_ncpd, ctypes.c_uint32),
                         _arr(_ntool, ctypes.c_uint32), _arr(_nwlen, ctypes.c_uint32),
                         (ctypes.c_uint8 * len(_nslip))(*_nslip),
                         _arr(_dcpd, ctypes.c_uint32), _arr(_dcpl, ctypes.c_uint32),
                         _arr(_dtool, ctypes.c_uint32), _arr(_dwlen, ctypes.c_uint32),
                         _stored, _nonplain,
                         [i for i, f in enumerate(_stored) if f])
                _ehash = []
                _eoff = 0
                for _l in _sl:
                    _ehash.append(_gram_h(_sd[_eoff:_eoff + _l]))
                    _eoff += _l
                _ent2 = sorted(zip(_ehash, range(len(_sl))))
                eh_arr = (ctypes.c_uint64 * len(_ent2))(*[h_ for h_, _i in _ent2])
                ei_arr = (ctypes.c_uint32 * len(_ent2))(*[_i for _h, _i in _ent2])
                cache = (key, vocab, kw_strs,
                         (ctypes.c_uint32 * len(kw_data))(*kw_data),
                         (ctypes.c_uint32 * len(kw_lens))(*kw_lens),
                         (ctypes.c_uint32 * len(_sd))(*_sd),
                         (ctypes.c_uint32 * len(_sl))(*_sl),
                         (ctypes.c_float * len(_sw))(*_sw),
                         (ctypes.c_uint32 * len(_st))(*_st),
                         _snames, _punct, kh_arr, ki_arr, _core,
                         eh_arr, ei_arr)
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

    def _rust_route_core(self, low, toks):
        """Per-tool route evidence from rb_route_core, or None when
        unavailable (caller falls back to the _matched/_slip loop).
        Arrays are aligned to the cached tool order."""
        lib = _route_lib()
        if lib is None or getattr(lib, "rb_route_core", None) is None:
            return None
        try:
            import ctypes
            from array import array
            # Always revalidate through _rust_kw_matches: it rebuilds
            # the cache when the registry changed (register/unregister),
            # which a bare length check here missed - a removed tool
            # stayed routable from stale core arrays and then crashed
            # downstream on the missing spec.
            self._rust_kw_matches(low)
            cache = getattr(self, "_route_kw_cache", None)
            if cache is None or len(cache) < 16:
                return None
            _eh, _ei = cache[14], cache[15]
            (_key, vocab, _ks, _kd, _kl, sd, sl, sw, st, snames,
             punct) = cache[:11]
            (_scpd, _scpl, _stokd, _stokl, _stool, _swlen, _sverb,
             _ntokd, _ntokl, _ncpd, _ntool, _nwlen, _nslip,
             _dcpd, _dcpl, _dtool, _dwlen, _stored, _nonplain,
             _stored_idx) = cache[13]
            text_ids = [vocab.get(w, 0)
                        for w in re.findall(r"[a-z0-9]+", low)]
            text_arr = (ctypes.c_uint32 * len(text_ids))(*text_ids)
            t_data, t_lens = array("I"), []
            for w in toks:
                a = array("I")
                a.frombytes(w.encode("utf-32-le"))
                t_data.extend(a)
                t_lens.append(len(a))
            t_arr = (ctypes.c_uint32 * len(t_data))(*t_data)
            tl_arr = (ctypes.c_uint32 * len(t_lens))(*t_lens)
            _fn = lib.rb_route_core
            _pe = ctypes.POINTER(ctypes.c_float)()
            _pf = ctypes.POINTER(ctypes.c_float)()
            _pn = ctypes.POINTER(ctypes.c_uint8)()
            _pns = ctypes.POINTER(ctypes.c_uint8)()
            _pb = ctypes.POINTER(ctypes.c_uint32)()
            _pd = ctypes.POINTER(ctypes.c_uint32)()
            _pci = ctypes.POINTER(ctypes.c_uint32)()
            _pcf = ctypes.POINTER(ctypes.c_float)()
            _clen = ctypes.c_size_t(0)
            _olen = ctypes.c_size_t(0)
            rc = _fn(
                text_arr, len(text_ids), t_arr, len(t_data), tl_arr, len(t_lens),
                sd, len(sd), sl, sw, st, len(sl),
                _scpd, len(_scpd), _scpl, _stokd, _stokl, _stool, _swlen,
                _sverb, len(_scpl),
                _ntokd, len(_ntokd), _ntokl, _ncpd, len(_ncpd), _ntool,
                _nwlen, _nslip, len(_ntokl),
                _dcpd, len(_dcpd), _dcpl, _dtool, _dwlen, len(_dcpl),
                len(snames),
                ctypes.byref(_pe), ctypes.byref(_pf), ctypes.byref(_pn),
                ctypes.byref(_pns), ctypes.byref(_pb), ctypes.byref(_pd),
                ctypes.byref(_olen),
                ctypes.byref(_pci), ctypes.byref(_pcf), ctypes.byref(_clen),
                _eh, _ei, len(_eh))
            if rc != 0:
                return None
            _n = _olen.value
            def _take(_p, _ty, _free):
                try:
                    return ctypes.string_at(_p, _n * ctypes.sizeof(_ty)) \
                        if _n else b""
                finally:
                    _free(_p, _n)
            _ex = array("f")
            _ex.frombytes(_take(_pe, ctypes.c_float, lib.rb_free_f32))
            _fz = array("f")
            _fz.frombytes(_take(_pf, ctypes.c_float, lib.rb_free_f32))
            _best = array("I")
            _best.frombytes(_take(_pb, ctypes.c_uint32, lib.rb_free_u32))
            _dist = array("I")
            _dist.frombytes(_take(_pd, ctypes.c_uint32, lib.rb_free_u32))
            _ci = array("I")
            _cs = array("f")
            try:
                if _clen.value:
                    _ci.frombytes(ctypes.string_at(_pci, _clen.value * 4))
                    _cs.frombytes(ctypes.string_at(_pcf, _clen.value * 4))
            finally:
                lib.rb_free_u32(_pci, _clen.value)
                lib.rb_free_f32(_pcf, _clen.value)
            return {"exact": _ex, "fuzzy": _fz, "cand_idx": _ci,
                    "cand_score": _cs, "stored_idx": _stored_idx,
                    "named": _take(_pn, ctypes.c_uint8, lib.rb_free_u8),
                    "namedslip": _take(_pns, ctypes.c_uint8, lib.rb_free_u8),
                    "bestnoun": _best, "distinct": _dist,
                    "snames": snames, "punct": punct, "stored": _stored,
                    "nonplain": _nonplain}
        except Exception:
            if os.environ.get("REBAR_ROUTE_DEBUG"):
                raise
            return None
