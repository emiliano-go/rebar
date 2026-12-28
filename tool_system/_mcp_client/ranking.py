"""Catalogue loading, lexical/semantic scoring and reranking."""
from core_py.loud import fell_back as _fell_back
import hashlib

import json

import math

import os

import re

import threading
from .primitives import EMAIL, GLOB, GLOB_HINT, NUM_HINT, PATHISH, RE_NUM, STOP, URL, _fn, _hit, _split_words, _stem, _stem_tokens, _tokens

def _shortlist_legacy(text, tools, k=5):
    """Pre-catalogue lexical shortlist, kept behind REBAR_MCP_CATALOGUE=0
    so ablations can price the catalogue against it. Deliberately
    conservative: no shared word, no candidate."""
    want = _tokens(text)
    if not want:
        return []
    scored = []
    for t in tools or []:
        f = _fn(t)
        if f is None:
            continue
        have = _tokens(f.get("name")) | _tokens(f.get("description"))
        overlap = want & have
        if not overlap:
            continue
        scored.append((sum(len(w) for w in overlap), f["name"], f))
    scored.sort(key=lambda r: (-r[0], r[1]))
    return [f for _, _, f in scored[:k]]

def _name_hits(f, low):
    """How many of the function's own name words the user actually said."""
    n = 0
    for w in re.findall(r"[a-z0-9]+", f["name"].lower()):
        if len(w) < 3 or w in STOP:
            continue
        if _hit(w, low):
            n += 1
    return n

def _score(f, text, low):
    """Keyword evidence for one function, mirroring tool_ctl.route's weights.

    Same formula the record tools are ranked with - length-weighted, name hits
    doubled - so a harness function competes on the model's own terms.
    """
    n = 0.0
    for w in re.findall(r"[a-z0-9]+", f["name"].lower()):
        if len(w) < 3 or w in STOP:
            continue
        if re.search(r"\b%s\b" % re.escape(w), low):
            n += 2.0 * len(w)
        elif _hit(_stem(w), low):
            # the function says "event", the person said "meeting"
            n += 1.4 * len(w)
    for w in _tokens(f.get("description")):
        if re.search(r"\b%s\b" % re.escape(w), low):
            n += 1.0 * len(w)
    return n

_FUZZY_DICE_MIN = 0.4

_SEMANTIC_ALPHA = 0.25

def _trigrams(w):
    return {w[i:i + 3] for i in range(len(w) - 2)} if len(w) >= 3 else {w}

def _dice(a, b):
    if a == b:
        return 1.0
    ta, tb = _trigrams(a), _trigrams(b)
    if not ta or not tb:
        return 0.0
    return 2.0 * len(ta & tb) / (len(ta) + len(tb))

def _catalogue_on():
    return os.environ.get("REBAR_MCP_CATALOGUE", "").strip() != "0"

def _fingerprint(f):
    blob = json.dumps(f, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

def _field_tokens(s):
    # JSON Schema allows a field to be more than a string: `"type"` is often
    # ["string", "null"] and `examples`/`enum` entries can be numbers or
    # objects.  The index only needs searchable words, so anything else is
    # rendered as JSON text instead of reaching the regex splitter as a list.
    if not isinstance(s, str):
        s = "" if s is None else json.dumps(s, default=str)
    return _stem_tokens(s)

def _prepare_entry(f):
    """Tokenise one function spec into searchable fields (cached)."""
    params = f.get("parameters")
    if not isinstance(params, dict):
        params = {}
    props = params.get("properties")
    if not isinstance(props, dict):
        props = {}
    param_tokens = set()
    examples = set()
    for pname, ps in props.items():
        param_tokens |= _field_tokens(pname)
        if isinstance(ps, dict):
            param_tokens |= _field_tokens(ps.get("description"))
            param_tokens |= _field_tokens(ps.get("type"))
            for e in ps.get("enum") or []:
                param_tokens |= _field_tokens(str(e))
            for ex in (ps.get("examples") or []):
                examples |= _field_tokens(str(ex))
    for ex in (f.get("examples") or []):
        examples |= _field_tokens(str(ex))
    for ex in (params.get("examples") or []):
        examples |= _field_tokens(str(ex))
    name = _field_tokens(f.get("name"))
    # Tool-specific aliases: synonyms a spec declares about itself
    # (title/aliases/annotations) index at name weight. Derived from
    # the spec, never from a hand-written word list.
    alias_src = [f.get("title")]
    for _k in ("aliases", "x-aliases", "x_aliases"):
        _v = f.get(_k)
        if isinstance(_v, (list, tuple)):
            alias_src += list(_v)
        elif _v:
            alias_src.append(_v)
    _ann = f.get("annotations")
    if isinstance(_ann, dict):
        alias_src += [str(_x) for _x in _ann.values() if isinstance(_x, str)]
    for _s in alias_src:
        if _s:
            name |= _field_tokens(str(_s))
    desc = _field_tokens(f.get("description"))
    entry = {
        "fn": f,
        "name": name,
        "desc": desc,
        "params": param_tokens,
        "examples": examples,
    }
    entry["all"] = (entry["name"] | entry["desc"] | entry["params"]
                    | entry["examples"])
    entry["phrase"] = " ".join(_split_words(f.get("name")))
    return entry

_CAT_LIB = None

_CAT_LIB_TRIED = False

def _core_lib():
    """librebar_core loaded directly (this module stays import-light by
    design), or None when unavailable/disabled. Argtypes for every
    entry point used here are declared at load, before any call."""
    global _CAT_LIB, _CAT_LIB_TRIED
    if _CAT_LIB_TRIED:
        return _CAT_LIB
    _CAT_LIB_TRIED = True
    import ctypes
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cands = [os.path.join(root, "core-rs", "target", "release",
                          "librebar_core.so"),
             os.environ.get("REBAR_FASTPATH_LIB", "").strip()]
    for cand in cands:
        if not cand or not os.path.exists(cand):
            continue
        try:
            lib = ctypes.CDLL(cand)
            fn = lib.rb_catalogue_score
            fn.restype = ctypes.c_int
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint8)]
            try:
                bfn = lib.rb_bind_arguments
                bfn.restype = ctypes.c_int
                bfn.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_size_t,
                    ctypes.c_uint8,
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.POINTER(ctypes.c_size_t)]
                lib.rb_free_u8.restype = None
                lib.rb_free_u8.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t]
            except Exception:
                _fell_back()
                lib.rb_bind_arguments = None
            _CAT_LIB = lib
            return lib
        except Exception:
            _fell_back()
            continue
    return None

def _catalogue_lib():
    return _core_lib()

_EXPANSIONS = None

_EXP_TRIED = False

def _load_expansions():
    """Supervised query expansions (tool_system/expansions.json),
    trained by train_retrieval.py from gold trajectories. Opt-out
    with REBAR_MCP_EXPANSIONS=0; absent/rejected files are inert."""
    global _EXPANSIONS, _EXP_TRIED
    if _EXP_TRIED:
        return _EXPANSIONS
    _EXP_TRIED = True
    if os.environ.get("REBAR_MCP_EXPANSIONS", "1").strip() == "0":
        return None
    path = os.environ.get("REBAR_EXPANSIONS_FILE", "").strip() or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "expansions.json")
    try:
        with open(path) as fh:
            data = json.load(fh)
        if data.get("enabled"):
            _EXPANSIONS = {k: list(v) for k, v in
                           (data.get("expansions") or {}).items()}
    except Exception:
        _fell_back()
        _EXPANSIONS = None
    return _EXPANSIONS

def _name_coverage(fn, text):
    """How much of the tool's own name the turn actually says.

    A catalogue can contain a dozen `search_*` tools whose descriptions are
    equally plausible. The distinguishing noun is in the name, so a name token
    the person said is stronger context than a shared verb. Length-weighted,
    because `repositories` is more specific than `code`.
    """
    words = [w for w in _split_words(fn.get("name") or "")
             if len(w) >= 3 and w not in STOP and w != "mcp"]
    if not words:
        return 0.0
    said = _stem_tokens(text)
    hit = sum(1 for w in words if _stem(w) in said)
    return 0.22 * hit

def _name_coverage_ratio(fn, text):
    """Fraction of the tool's own name weight the turn actually says."""
    words = [w for w in _split_words(fn.get("name") or "")
             if len(w) >= 3 and w not in STOP and w != "mcp"]
    if not words:
        return 0.0
    said = _stem_tokens(text)
    hit = sum(1 for w in words if _stem(w) in said)
    ratio = hit / len(words)
    return ratio

_PATH_ARG_HINT = re.compile(r"path|file|dir|folder|filename", re.I)

_URL_ARG_HINT = re.compile(r"url|link|href|endpoint", re.I)

def _shape_evidence(f, text):
    """(matched, required) for required arguments the turn's values fit.

    Cheap evidence only - the same shapes the binder recognises. It lets a
    tool whose name shares nothing with the sentence ("show the contents of
    /etc/hostname" vs read_text_file) stay a ranked candidate instead of
    being dropped before binding ever sees it.
    """
    params = f.get("parameters")
    if not isinstance(params, dict):
        return 0, 0
    props = params.get("properties")
    props = props if isinstance(props, dict) else {}
    required = params.get("required")
    required = [str(r) for r in required] if isinstance(required, list) else []
    if not required:
        return 0, 0
    text = text or ""
    hit = 0
    for name in required:
        ps = props.get(name)
        ps = ps if isinstance(ps, dict) else {}
        hint = "%s %s" % (name, ps.get("description") or "")
        typ = ps.get("type")
        if isinstance(typ, list):
            typ = " ".join(str(x) for x in typ)
        typ = str(typ or "")
        if "array" in typ:
            continue
        if URL.search(text) and name.lower() not in _NEVER_URL_ARGS \
                and _URL_ARG_HINT.search(hint):
            hit += 1
        elif GLOB.search(text) and GLOB_HINT.search(hint):
            hit += 1
        elif PATHISH.search(text) and _PATH_ARG_HINT.search(hint):
            hit += 1
        elif EMAIL.search(text) and re.search(r"mail|address", hint, re.I):
            hit += 1
        elif SQL_SHAPE.search(text) and _is_sql_arg(name, hint):
            hit += 1
        elif RE_NUM.search(text) and (typ in ("number", "integer")
                                     or NUM_HINT.search(hint)):
            hit += 1
    return hit, len(required)

def _finish_ranked(scored, text, max_k, weights, semantic=None):
    """Phrase bonus, semantic bonus, name evidence, evidence floor,
    adaptive depth.

    Shared by the Rust and Python scoring paths so ranking policy
    lives in exactly one place. ``semantic`` is an optional
    (query_unit_vector, {tool_name: doc_unit_vector}) pair from the
    catalogue's LSI index; its bonus scales with the winner's
    lexical score, so it can only reorder plausible candidates.
    """
    low = (text or "").lower()
    ranked = []
    # A shape-only catalogue (no shared word at all) still has to rank: with
    # every lexical score zero there would be no scale for the bonus.
    base_top = max((s[0] for s in scored), default=0.0) or 1.0
    for score, fuzzy_name, entry, hits in scored:
        if entry["phrase"] and entry["phrase"] in low:
            score += len(entry["name"]) * weights.get("name", 1.0)
        shape, need = _shape_evidence(entry["fn"], text)
        if shape:
            # Scale-relative: a complete shape match weighs as much as the
            # lexical winner's own score, so it survives the adaptive depth
            # cut and the binder can consider it.
            score += base_top * (shape / need)
            hits += shape
        if score > 0:
            f = entry["fn"]
            # Context carried by the tool's own name: the noun that separates
            # `search_repositories` from `search_issues` is usually in the
            # sentence, even when all those tools share the same verb.
            score += _name_coverage(f, text)
            name_hits = (_name_hits(f, low) + (1 if fuzzy_name else 0)
                         + shape)
            ranked.append([score, name_hits, f["name"], f, hits])
    if URL.search(text or ""):
        # A URL in the turn is argument-shape evidence: it can only be the
        # value of a tool that *requires* a url. Without this, "open <url> in
        # the browser" ranked browser_tabs (its name shares "browser") over
        # browser_navigate, and the URL was then bound to a snapshot target.
        for r in ranked:
            params = r[3].get("parameters") or {}
            required = {str(x).lower() for x in params.get("required") or []}
            if "url" in required:
                r[0] += 0.8
    sig = {}
    if semantic is not None:
        qunit, docs = semantic
        for r in ranked:
            doc = docs.get(r[2])
            if doc is not None:
                sig[r[2]] = float(qunit @ doc)
    if sig and ranked:
        top_score = max(r[0] for r in ranked)
        # Within an exact lexical tie, semantics may break the tie
        # only on a clear signal margin; a noise-level spread keeps
        # the tie (and the abstention it triggers) intact.
        groups = {}
        for r in ranked:
            groups.setdefault(r[0], []).append(r[2])
        for r in ranked:
            names = groups[r[0]]
            if len(names) > 1:
                cs = sorted((sig.get(n, 0.0) for n in names), reverse=True)
                cos = (sig.get(r[2], 0.0) if cs[0] - cs[1] >= 0.1
                       else cs[0])
            else:
                cos = sig.get(r[2], 0.0)
            if cos > 0:
                r[0] += _SEMANTIC_ALPHA * cos * top_score
    ranked.sort(key=lambda r: (-r[0], -r[1], r[2]))
    # Evidence floor: a candidate needs name evidence (including a
    # fuzzy name match) or at least two matched query tokens. One
    # generic token matching a description is not evidence - filtering
    # here (not in turn()) keeps real ties abstaining and
    # no-evidence turns falling through to the record tools.
    ranked = [r for r in ranked if r[1] >= 1 or r[4] >= 2]
    if not ranked:
        return []
    top = ranked[0][0]
    # Adaptive depth: every candidate within 60% of the winner is
    # plausible; a clear winner needs no audience. Capped at max_k.
    return [tuple(r) for r in ranked if r[0] >= 0.6 * top][:max_k]

class _Catalogue:
    """Searchable tool index with schema caching and change deltas.

    ``update`` diffs the offered functions against the cached ones by
    content fingerprint: added/removed/changed names are reported (the
    tool-list change notification), and only changed specs are
    re-tokenised. ``search`` ranks by field-weighted BM25-style overlap
    and adapts its depth to score closeness instead of a fixed k.
    """

    def __init__(self):
        self.entries = {}   # name -> (fingerprint, prepared entry)
        self.idf = {}
        self.weights = {}
        self._flat = None
        self._lsi = None
        self.lock = threading.Lock()

    def update(self, fns):
        with self.lock:
            seen = {}
            for f in fns:
                seen[f["name"]] = f
            added, removed, changed = [], [], []
            for name, f in seen.items():
                fp = _fingerprint(f)
                cur = self.entries.get(name)
                if cur is None:
                    self.entries[name] = (fp, _prepare_entry(f))
                    added.append(name)
                elif cur[0] != fp:
                    self.entries[name] = (fp, _prepare_entry(f))
                    changed.append(name)
            for name in list(self.entries):
                if name not in seen:
                    del self.entries[name]
                    removed.append(name)
            if added or removed or changed:
                self._flat = None
                self._rebuild_idf()
            return {"added": sorted(added), "removed": sorted(removed),
                    "changed": sorted(changed)}

    def _rebuild_idf(self):
        n = max(len(self.entries), 1)
        df = {}
        for _, entry in self.entries.values():
            for tok in entry["all"]:
                df[tok] = df.get(tok, 0) + 1
        self.idf = {tok: math.log(1.0 + (n - c + 0.5) / (c + 0.5))
                    for tok, c in df.items()}
        # Field weights derived from the catalogue itself: a field
        # whose average entry carries fewer tokens is more specific
        # per match, so it weighs more (name tokens are the scarcest
        # field in practice and anchor the scale at 1.0).
        avg = {fld: sum(len(e[fld]) for _, e in self.entries.values()) / n
               for fld in ("name", "desc", "params", "examples")}
        base = avg["name"] or 1.0
        self.weights = {fld: (math.sqrt(base / avg[fld])
                              if avg[fld] > 0 else 0.0)
                        for fld in avg}
        self._rebuild_lsi()

    def _rebuild_lsi(self):
        """Corpus-derived semantics: truncated SVD over the catalogue's
        own term-document matrix. Built from the offered tools alone -
        no external embeddings, no word lists - and rebuilt only when
        the catalogue changes. Tokens absent from the catalogue
        contribute nothing; this captures within-corpus relatedness
        (terms sharing tools' contexts), not world knowledge.
        """
        self._lsi = None
        if os.environ.get("REBAR_MCP_SEMANTIC", "1").strip() == "0":
            return
        entries = [e for _, e in self.entries.values()]
        if len(entries) < 8:
            return
        try:
            import numpy as np
            vocab = {}
            rows = []
            for e in entries:
                toks = sorted(e["all"])
                rows.append(toks)
                for t in toks:
                    if t not in vocab:
                        vocab[t] = len(vocab)
            if len(vocab) < 16:
                return
            m = np.zeros((len(entries), len(vocab)), dtype=np.float32)
            for i, toks in enumerate(rows):
                for t in toks:
                    m[i, vocab[t]] = 1.0
            u, s, vt = np.linalg.svd(m, full_matrices=False)
            k = int(min(32, min(m.shape) - 1))
            if k < 2:
                return
            docs = u[:, :k] * s[:k]
            norms = np.linalg.norm(docs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            docs = (docs / norms).astype(np.float32)
            self._lsi = {
                "vocab": vocab,
                "vt": vt[:k].astype(np.float32),
                "docs": {entries[i]["fn"]["name"]: docs[i]
                         for i in range(len(entries))},
            }
        except Exception:
            _fell_back()
            self._lsi = None

    def _semantic_query(self, want):
        """Project the stemmed query into the catalogue's latent space."""
        lsi = self._lsi
        if not lsi:
            return None
        vocab = lsi["vocab"]
        idx = [vocab[t] for t in want if t in vocab]
        if not idx:
            return None
        import numpy as np
        q = np.zeros(len(vocab), dtype=np.float32)
        q[idx] = 1.0
        lat = lsi["vt"] @ q
        nrm = float(np.linalg.norm(lat))
        if nrm == 0:
            return None
        return (lat / nrm, lsi["docs"])

    def _flatten_locked(self):
        """Flatten prepared entries into the Rust kernel's layout.

        Cached until the catalogue changes; token ids follow
        first-seen order, field lists are sorted for determinism.
        Field order per entry: name, desc, params, examples.
        """
        if self._flat is not None:
            return self._flat
        import ctypes
        vocab = {}
        blob = bytearray()
        off = [0]
        toks = []
        field_off = [0]
        entries = []
        for _fp, entry in self.entries.values():
            entries.append(entry)
            for field in ("name", "desc", "params", "examples"):
                for tok in sorted(entry[field]):
                    tid = vocab.get(tok)
                    if tid is None:
                        tid = len(vocab)
                        vocab[tok] = tid
                        blob += tok.encode("utf-8")
                        off.append(len(blob))
                    toks.append(tid)
                field_off.append(len(toks))

        def arr(t, vals):
            a = (t * max(1, len(vals)))()
            for i, v in enumerate(vals):
                a[i] = v
            return a

        self._flat = {
            "entries": entries,
            "vocab": vocab,
            "blob": arr(ctypes.c_uint8, list(blob)),
            "blob_len": len(blob),
            "off": arr(ctypes.c_uint32, off),
            "off_len": len(off) - 1,
            "fields": arr(ctypes.c_uint32, toks),
            "fields_len": len(toks),
            "field_off": arr(ctypes.c_uint32, field_off),
        }
        return self._flat

    def _score_rust(self, want, flat):
        """Rust kernel scores, or None to fall back to Python."""
        lib = _catalogue_lib()
        if lib is None or not flat["entries"]:
            return None
        import ctypes
        vocab = flat["vocab"]
        qtoks = sorted(want)
        qblob = bytearray()
        qoff = [0]
        qids = []
        for t in qtoks:
            qids.append(vocab.get(t, -1))
            qblob += t.encode("utf-8")
            qoff.append(len(qblob))

        def arr(t, vals):
            a = (t * max(1, len(vals)))()
            for i, v in enumerate(vals):
                a[i] = v
            return a

        n = len(flat["entries"])
        scores = (ctypes.c_float * n)()
        hits = (ctypes.c_uint32 * n)()
        fuzzy = (ctypes.c_uint8 * n)()
        try:
            rc = lib.rb_catalogue_score(
                flat["blob"], flat["blob_len"], flat["off"],
                flat["off_len"], flat["fields"], flat["fields_len"],
                flat["field_off"], n,
                arr(ctypes.c_int32, qids),
                arr(ctypes.c_uint8, list(qblob)), len(qblob),
                arr(ctypes.c_uint32, qoff), len(qtoks),
                scores, hits, fuzzy)
        except Exception:
            _fell_back()
            return None
        if rc != 0:
            return None
        return [(scores[i], bool(fuzzy[i]), flat["entries"][i],
                 int(hits[i]))
                for i in range(n) if scores[i] > 0]

    def search(self, text, max_k=10, only_names=None):
        """Adaptive-depth ranked candidates: [(score, name_hits, name, f, hits)]."""
        want = _stem_tokens(text)
        if not want:
            return []
        with self.lock:
            entries = [e for _, e in self.entries.values()]
            weights = dict(self.weights)
            flat = self._flatten_locked()
            _exp = _load_expansions()
            if _exp:
                _extra = set()
                for _t in list(want):
                    for _s in _exp.get(_t, ())[:3]:
                        if _s in flat["vocab"] and _s != _t:
                            _extra.add(_s)
                want = want | _extra
            semantic = self._semantic_query(want)
        if only_names is not None:
            entries = [e for e in entries
                       if e["fn"]["name"] in only_names]
        scored = self._score_rust(want, flat) if flat["entries"] else []
        if scored is None:
            raise RuntimeError(
                "catalogue scoring requires the core-rs library "
                "(rb_catalogue_score): build core-rs "
                "(cargo build --release --manifest-path core-rs/Cargo.toml) "
                "or point REBAR_FASTPATH_LIB at librebar_core.so")
        if only_names is not None:
            scored = [s for s in scored
                      if s[2]["fn"]["name"] in only_names]
            entries = [e for e in entries if e["fn"]["name"] in only_names]
        # A tool whose name shares no token with the sentence can still be
        # exactly what its argument shapes fit; give it a zero-score entry so
        # _finish_ranked can weigh that evidence instead of dropping it.
        seen = {s[2]["fn"]["name"] for s in scored}
        for entry in entries:
            if entry["fn"]["name"] in seen:
                continue
            if _shape_evidence(entry["fn"], text)[0]:
                scored.append((0.0, False, entry, 0))
        return _finish_ranked(scored, text, max_k, weights,
                              semantic=semantic,
                              )

_CATALOGUE = _Catalogue()

def _rerank_features(r, entry, top_score):
    """Fixed feature vector for one ranked candidate.

    Shared verbatim by train_reranker.py (training) and
    _apply_reranker (serving) so the two can never drift. Deliberately
    excludes rank position: tied candidates must keep identical
    features so exact ties stay ties.
    """
    score, name_hits, _name, f, hits = r

    def elen(field):
        return len(entry[field]) if entry else 0

    params = f.get("parameters")
    if not isinstance(params, dict):
        params = {}
    required = params.get("required") or []
    # Relevance features only: read/write policy class is deliberately
    # excluded - it made constructed exact ties separable by class
    # prior instead of evidence, breaking tie abstention.
    return [
        (score / top_score) if top_score else 0.0,
        math.log1p(max(score, 0.0)),
        min(name_hits, 5) / 5.0,
        min(hits, 10) / 10.0,
        min(elen("name"), 10) / 10.0,
        min(elen("desc"), 50) / 50.0,
        min(elen("params"), 50) / 50.0,
        min(len(required), 10) / 10.0,
    ]

_RERANKER = None

_RERANKER_TRIED = False

def _load_reranker():
    """Learned reranker weights, or None (missing/disabled/rejected)."""
    global _RERANKER, _RERANKER_TRIED
    if _RERANKER_TRIED:
        return _RERANKER
    _RERANKER_TRIED = True
    if os.environ.get("REBAR_RERANKER", "1").strip() == "0":
        return None
    path = os.environ.get("REBAR_RERANKER_WEIGHTS", "").strip() or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reranker_weights.json")
    try:
        with open(path) as fh:
            w = json.load(fh)
        if w.get("enabled", True) and len(w.get("coef") or []) == 8:
            _RERANKER = w
    except Exception:
        _fell_back()
        _RERANKER = None
    return _RERANKER

def _apply_reranker(ranked):
    """Rescore discover() candidates with the learned model.

    The logistic probability replaces the lexical score (so turn()'s
    tie logic sees calibrated equality: identical features keep
    identical probabilities and stay tied). Absent a shipped model
    this is a no-op and ranking stays purely lexical.
    """
    w = _load_reranker()
    if not w or len(ranked) < 2:
        return ranked
    top = max(r[0] for r in ranked) or 1.0
    coef, mean, std = w["coef"], w["mean"], w["std"]
    out = []
    for idx, r in enumerate(ranked):
        ent = _CATALOGUE.entries.get(r[2], (None, None))[1]
        x = _rerank_features(r, ent, top)
        z = w["intercept"] + sum(
            c * ((xi - m) / s if s else 0.0)
            for c, xi, m, s in zip(coef, x, mean, std))
        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        out.append((p, r[1], r[2], r[3], r[4], idx))
    out.sort(key=lambda t: (-t[0], t[5]))
    return [(p, nh, n, f, h) for p, nh, n, f, h, _i in out]

SQL_START = re.compile(r"\b(?:select|pragma|explain|insert|update|delete)\b",
                       re.I)

# A SQL statement has structure, not just a leading verb: "delete the record
# 4417" starts with the English word "delete" and is not SQL. Only these
# shapes count as a SQL argument's value or as evidence for one.
SQL_SHAPE = re.compile(
    r"\b(?:select\s+[\w*,.\s()]+?\s+from\s+\w+"
    r"|insert\s+into\s+\w+"
    r"|update\s+\w+\s+set\s+\w+"
    r"|delete\s+from\s+\w+"
    r"|pragma\s+\w+"
    r"|explain\s+(?:query\s+plan\s+)?select\s)",
    re.I)

def _is_sql_arg(name, hint):
    """True when an argument carries a SQL statement rather than a search."""
    if str(name or "").lower() in ("query", "sql", "statement", "sql_query"):
        return True
    return bool(re.search(r"\bsql\b|\bstatement\b", hint or "", re.I))

_NEVER_URL_ARGS = {"target", "ref", "element", "selector", "index", "depth",
                   "filename", "tab"}
