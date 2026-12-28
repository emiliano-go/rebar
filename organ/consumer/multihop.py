"""Conservative multi-hop repair for the document retrieval path.

The production path asks the archive one question and packs what comes back.
When the question needs evidence from several sessions, the first package can
spend the whole byte budget on the neighbours of one winning session before
the second evidence session is ever seen.

This module adds one bounded, non-destructive step around that call:

``question_aspects``
    Reads the question's grammar into independent retrieval aspects: the full
    query, named entities, the asked attribute, temporal phrases, comparison
    operands and a keyphrase fallback.  A rule set, not a model: no dataset,
    question id or gold answer is known here.
``coverage``
    Per-aspect stem coverage of an evidence text and one weighted mean.  It
    decides which aspects the production package did not reach.
``repair_package``
    Keeps the production package byte for byte, then appends evidence from
    queries for the uncovered aspects.  The append is capped (6 KiB by
    default, never more), never evicts what the production call returned, and
    only spends budget the package left unused.

``retrieve_multihop`` is the driver the consumer calls.  It is off unless
``REBAR_MULTIHOP`` is set; on, the mode defaults to ``repair`` and any failure
falls back to the exact production call.  Every query carries the caller's
document scope, which is the workspace's isolation boundary.
"""
from core_py.loud import fell_back as _fell_back
import json
import os
import re
import time

try:
    from .consumer_text import content_words, retrieval_query, token_stem
except ImportError:  # loaded flat (script/test path inserts the package dir)
    from consumer_text import content_words, retrieval_query, token_stem

# The append is a bounded supplement, not a second package.  The cap is a
# module constant as well as an env knob so no configuration can grow it.
MAX_EXTRA_BYTES = 6144

DEFAULTS = {
    "mode": "repair",        # repair | baseline
    "decompose": False,      # extra aspect queries only when budget is left
    "extra_budget": MAX_EXTRA_BYTES,
    "per_aspect": 2,         # sections taken from one aspect query
    "max_aspects": 3,        # aspect queries in the repair phase
    "min_headroom": 8192,    # unused budget before a decompose query
    "coverage_floor": 0.55,  # package coverage below which decompose may run
}


# --------------------------------------------------------------- config

def _env_flag(env, name, default=False):
    raw = env.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() not in ("", "0", "false", "no", "off")


def enabled(env=None):
    """True when REBAR_MULTIHOP is on. "0", "false", "no", "off" and "" are off."""
    return _env_flag(os.environ if env is None else env, "REBAR_MULTIHOP", False)


def _env_int(env, name, default, low, high):
    raw = env.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def multihop_config(env=None):
    """The conservative repair settings, from the environment with clamps.

    An unknown mode is ``repair``, never an error: retrieval must not fail
    because a deployment typo'd a knob.  ``extra_budget`` can only shrink the
    module cap, never grow it.
    """
    env = os.environ if env is None else env
    cfg = dict(DEFAULTS)
    mode = str(env.get("REBAR_MULTIHOP_MODE") or "repair").strip().lower()
    if mode in ("auto", "repair_decompose", "decompose"):
        cfg["mode"] = "repair"
        cfg["decompose"] = True
    elif mode in ("baseline", "off", "none", "single"):
        cfg["mode"] = "baseline"
    else:
        cfg["mode"] = "repair"
    cfg["extra_budget"] = _env_int(env, "REBAR_MULTIHOP_EXTRA_BUDGET",
                                  cfg["extra_budget"], 0, MAX_EXTRA_BYTES)
    cfg["per_aspect"] = _env_int(env, "REBAR_MULTIHOP_PER_ASPECT",
                                cfg["per_aspect"], 1, 4)
    cfg["max_aspects"] = _env_int(env, "REBAR_MULTIHOP_MAX_ASPECTS",
                                 cfg["max_aspects"], 1, 6)
    cfg["min_headroom"] = _env_int(env, "REBAR_MULTIHOP_MIN_HEADROOM",
                                  cfg["min_headroom"], 0, 1 << 20)
    raw_floor = env.get("REBAR_MULTIHOP_COVERAGE_FLOOR")
    if raw_floor not in (None, ""):
        try:
            cfg["coverage_floor"] = max(0.0, min(1.0, float(raw_floor)))
        except (TypeError, ValueError):
            pass
    return cfg


def multihop_enabled(env=None):
    return _env_flag(os.environ if env is None else env, "REBAR_MULTIHOP")


# -------------------------------------------------------------- aspects

_MONTHS = (r"january|february|march|april|may|june|july|august|september|"
           r"october|november|december")
_TEMP_REL = re.compile(
    r"\b(?:(?:last|next|this|past|previous)\s+(?:week|month|year|monday|"
    r"tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|yesterday|today|tomorrow|recently"
    r"|(?:\d+|a few|how many)\s+(?:days?|weeks?|months?|years?|hours?|minutes?)\s+ago"
    r"|(?:in|during|since|until|by|before|after)\s+\d{4}"
    r"|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})\b", re.I)
_TEMP_MONTH = re.compile(r"\b(%s)\b(\s+\d{1,2}(?!\d))?(,?\s+\d{4})?" % _MONTHS,
                         re.I)
_MONTH_BEFORE = re.compile(r"(?:\b(?:in|on|during|since|until|by|before|after|"
                           r"of|last|next|this)\s+|\b\d{1,2}\s+)$", re.I)


def temporal_phrases(question):
    """Date and duration phrases, without the month-word trap.

    "may" is a month and a modal: a bare lowercase month counts only after a
    date preposition or a day number, or when it carries a year.  Everything
    else ("last week", "three days ago", ISO dates) counts as written.
    """
    q = str(question or "")
    out = [m.group(0) for m in _TEMP_REL.finditer(q)]
    for m in _TEMP_MONTH.finditer(q):
        before = q[max(0, m.start() - 12):m.start()]
        month = m.group(1)
        dated = bool(m.group(2) or m.group(3))
        if (_MONTH_BEFORE.search(before) or dated or month[0].isupper()):
            out.append(m.group(0).strip())
    seen, uniq = set(), []
    for t in out:
        if t.lower() not in seen:
            seen.add(t.lower())
            uniq.append(t)
    return uniq


def _temporal_match(word):
    return bool(_TEMP_REL.fullmatch(word) or _TEMP_MONTH.fullmatch(word))


_OPERAND_SPLIT = re.compile(
    r"\s+(?:or|vs\.?|versus|and)\s+|\s*,\s*|\s+compared\s+(?:to|with)\s+", re.I)
_BETWEEN = re.compile(r"\bbetween\s+(.+?)\s+and\s+(.+?)(?:[?.!,]|$)", re.I)
_COMPARE = re.compile(r"\bcompare\s+(.+?)\s+(?:and|to|with)\s+(.+?)(?:[?.!,]|$)",
                      re.I)
_POSSESSIVE = re.compile(r"\b([A-Za-z][\w'-]{1,30})'s\b")
_QUOTED = re.compile(r"[\"`]([^\"`]{2,60})[\"`]")
_CAP_SPAN = re.compile(r"\b([A-Z][A-Za-z0-9_-]+(?:\s+[A-Z][A-Za-z0-9_-]+){0,3})\b")
_ATTR = re.compile(r"\b(?:my|the|a|an)\s+([a-z][a-z0-9' -]{2,40})", re.I)

_STOP_ASPECT = {
    "what", "when", "where", "who", "which", "how", "why", "did", "do", "does",
    "was", "were", "is", "are", "have", "has", "had", "the", "a", "an", "of",
    "in", "on", "at", "for", "to", "me", "my", "i", "you", "your", "it", "that",
    "this", "and", "or", "but", "with", "from", "by", "as", "so", "if", "then",
    "there", "here", "not", "also", "into", "about", "many", "much", "time",
    "times", "first", "last", "new", "old", "one", "two",
}


def _clean(text):
    return " ".join(str(text or "").split())


def _add(out, kind, text, weight):
    text = _clean(text)
    if not text:
        return
    low = text.lower()
    if low in _STOP_ASPECT or len(low) < 2:
        return
    for a in out:
        if a["text"].lower() == low:
            a["weight"] = max(a["weight"], weight)
            return
    out.append({"kind": kind, "text": text, "weight": float(weight)})


def _entities(question):
    """Named spans a question carries: capitalized runs, quoted terms,
    possessives.  Sentence-initial words are kept only when they are not
    ordinary question words (a leading "What" is grammar, "Zephyr" is a name)."""
    found = []
    for m in _QUOTED.finditer(question):
        found.append(m.group(1))
    for m in _CAP_SPAN.finditer(question):
        span = m.group(1)
        words = span.split()
        while words and (words[0].lower() in _STOP_ASPECT
                         or _temporal_match(words[0])):
            words = words[1:]
        if words and not all(w.lower() in _STOP_ASPECT or _temporal_match(w)
                             for w in words):
            found.append(" ".join(words))
    for m in _POSSESSIVE.finditer(question):
        w = m.group(1)
        if w.lower() not in _STOP_ASPECT:
            found.append(w)
    out, seen = [], set()
    for f in found:
        key = f.lower()
        if key not in seen:
            seen.add(key)
            out.append(f)
    return out


def _attribute_phrase(question):
    """The thing being asked about, from "my/the X" wording, without its
    trailing prepositional clause ("my new car after its service" -> "new car")."""
    best = ""
    for m in _ATTR.finditer(question):
        phrase = m.group(1).strip()
        phrase = re.split(r"\b(?:after|before|during|when|while|because|that|"
                          r"which|who|in|on|at|for|from|with|about|to)\b",
                          phrase, maxsplit=1)[0].strip()
        if len(phrase) > len(best):
            best = phrase
    return best


def _operands(question):
    m = _BETWEEN.search(question) or _COMPARE.search(question)
    if m:
        return [m.group(1).strip(), m.group(2).strip()]
    head = re.split(r"\b(?:did|do|does|was|were|is|are|have|has|had)\b",
                    question, maxsplit=1)[0]
    parts = [p.strip(" ,?.") for p in _OPERAND_SPLIT.split(head) if p.strip(" ,?.")]
    if len(parts) >= 2 and all(len(p.split()) <= 6 for p in parts):
        return parts[:3]
    return []


def question_aspects(question, max_aspects=8):
    """Independent retrieval aspects of one question, full query first.

    Every aspect is a search string the archive can answer on its own.  The
    weights are ordering hints for coverage, not calibrated probabilities.
    """
    out = []
    q = _clean(question)
    _add(out, "full", retrieval_query(q), 1.0)
    words = content_words(q)
    keyphrase = " ".join(dict.fromkeys(words))
    temporal = temporal_phrases(q)
    ents = _entities(q)
    attr = _attribute_phrase(q)
    for e in ents[:3]:
        _add(out, "entity", e, 1.2)
        if temporal and temporal[0].lower() not in e.lower():
            _add(out, "entity_temporal", "%s %s" % (e, temporal[0]), 1.0)
    if attr:
        _add(out, "attribute", attr, 0.9)
        for t in temporal[:1]:
            _add(out, "attribute_temporal", "%s %s" % (attr, t), 0.9)
    for t in temporal[:2]:
        _add(out, "temporal", t, 0.7)
    for op in _operands(q)[:3]:
        _add(out, "operand", ("%s %s" % (op, attr)).strip(), 0.9)
    if keyphrase and len(words) >= 3:
        _add(out, "keyphrase", keyphrase, 0.6)
    return out[:max_aspects]


# ------------------------------------------------------------- coverage

def _stems(text):
    return {token_stem(w) for w in content_words(str(text or ""))}


def coverage(aspects, text):
    """Per-aspect stem coverage of ``text`` plus one weighted mean.

    Returns ``{"total": float, "per": {kind: float}, "uncovered": [kind]}``.
    An aspect with no content stems after stopword removal is skipped, not
    counted as covered.
    """
    ev = _stems(text)
    per, weights, uncovered = {}, [], []
    for a in aspects:
        st = _stems(a["text"])
        if not st:
            continue
        key = a["kind"]
        frac = len(st & ev) / float(len(st))
        per[key] = max(per.get(key, 0.0), frac)
        weights.append(a["weight"])
        if frac < 0.5 and key not in uncovered:
            uncovered.append(key)
    total = 0.0
    if per:
        wsum = sum(weights) or 1.0
        total = sum(per[k] * w for k, w in zip(per, weights)) / wsum
    return {"total": total, "per": per, "uncovered": uncovered}


# --------------------------------------------------------------- driver

def _excerpt(item):
    return item.get("excerpt") or ""


def _ident(item):
    return (item.get("doc_id"), int(item.get("version", 1)),
            int(item.get("start", 0)), int(item.get("end", 0)))


def _norm_text(text):
    return " ".join(str(text or "").lower().split())[:300]


def _in_scope(item, doc_ids):
    """The caller's document scope is the access boundary of this workspace."""
    if doc_ids is None:
        return True
    return item.get("doc_id") in doc_ids


def _evidence_bytes(evidence):
    return sum(len(_excerpt(e)) for e in evidence)


def _query(organ, text, k, doc_ids, budget):
    return organ.context_package(text, k=k, doc_ids=doc_ids, budget=budget,
                                 intent="ranked_spans")


def _result(pkg, trace, stats, cov, mode):
    return {"mode": mode, "package": pkg, "trace": trace, "stats": stats,
            "coverage": cov}


def _trace_line(stats, before, after, mode, trace=()):
    """Append one text-free diagnostic line when REBAR_MULTIHOP_TRACE is set.

    Only numbers and aspect kinds are written: never the question, a query or
    a document excerpt.  A trace failure is never a retrieval failure.
    """
    path = os.environ.get("REBAR_MULTIHOP_TRACE")
    if not path:
        return
    try:
        line = {
            "mode": mode,
            "coverage_before": round(float((before or {}).get("total") or 0.0), 4),
            "coverage_after": round(float((after or {}).get("total") or 0.0), 4),
            "uncovered_before": list((before or {}).get("uncovered") or []),
            "uncovered_after": list((after or {}).get("uncovered") or []),
            "appended": stats.get("appended", 0),
            "appended_bytes": stats.get("appended_bytes", 0),
            "extra_budget": stats.get("extra_budget", 0),
            "headroom": stats.get("headroom", 0),
            "queries": stats.get("queries", 0),
            "decompose_queries": sum(1 for t in trace
                                     if str(t.get("kind", "")).startswith(
                                         "decompose:")),
            "fallback": bool(stats.get("fallback")),
            "ms": round(float(stats.get("_ms", 0.0)), 3),
        }
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, sort_keys=True) + "\n")
    except Exception:
        _fell_back()
        pass


def repair_package(organ, question, doc_ids=None, budget=32768, k=20,
                   base_pkg=None, config=None):
    """Keep the production package and append bounded multi-hop evidence.

    The production call is the first query.  Uncovered question aspects are
    then asked at the same k and under the same document scope; their new
    sections are appended in package order while the append budget lasts.
    Nothing from the production package is removed or reordered.
    """
    cfg = dict(DEFAULTS)
    cfg.update(config or {})
    started = time.perf_counter()
    budget = int(budget or 32768)
    stats = {"queries": 0, "appended": 0, "appended_bytes": 0,
             "extra_budget": 0, "headroom": 0, "dropped_out_of_scope": 0,
             "fallback": False}
    trace = []
    query = retrieval_query(question)
    if base_pkg is None:
        base_pkg = _query(organ, query, k, doc_ids, budget)
        stats["queries"] = 1
    if base_pkg is None:
        stats["_ms"] = (time.perf_counter() - started) * 1000.0
        _trace_line(stats, None, None, cfg["mode"], trace)
        return _result(None, trace, stats, None, cfg["mode"])
    raw_base = base_pkg.get("evidence") or []
    base_ev = [e for e in raw_base if _in_scope(e, doc_ids)]
    stats["dropped_out_of_scope"] = len(raw_base) - len(base_ev)
    used = _evidence_bytes(base_ev)
    headroom = max(0, budget - used)
    limit = min(int(cfg["extra_budget"]), MAX_EXTRA_BYTES, headroom)
    stats["headroom"] = headroom
    stats["extra_budget"] = limit
    aspects = question_aspects(question)
    cov = coverage(aspects, " ".join(_excerpt(e) for e in base_ev))
    trace.append({"round": 0, "query": query, "kind": "full",
                  "hits": len(base_ev)})

    # An empty scope means "no documents": asking without it would search the
    # whole archive, so the repair phase does not run at all.
    if doc_ids is not None and not doc_ids:
        stats["_ms"] = (time.perf_counter() - started) * 1000.0
        _trace_line(stats, cov, cov, cfg["mode"], trace)
        return _result(dict(base_pkg), trace, stats, cov, cfg["mode"])

    try:
        seen = {_ident(e) for e in base_ev}
        seen_text = {_norm_text(_excerpt(e)) for e in base_ev} - {""}
        extras = []
        asked = {query.lower()}

        def append_aspect(asp, kind):
            nonlocal extras
            if stats["appended_bytes"] >= limit:
                return 0
            text = asp["text"].strip()
            if not text or text.lower() in asked:
                return 0
            asked.add(text.lower())
            pkg = _query(organ, text, k, doc_ids, budget)
            stats["queries"] += 1
            took = 0
            for e in (pkg or {}).get("evidence") or []:
                if not _in_scope(e, doc_ids):
                    stats["dropped_out_of_scope"] += 1
                    continue
                key = _ident(e)
                norm = _norm_text(_excerpt(e))
                if key in seen or (norm and norm in seen_text):
                    continue
                cost = len(_excerpt(e))
                if stats["appended_bytes"] + cost > limit:
                    continue
                seen.add(key)
                if norm:
                    seen_text.add(norm)
                extras.append(e)
                stats["appended_bytes"] += cost
                took += 1
                if took >= int(cfg["per_aspect"]):
                    break
            stats["appended"] = len(extras)
            trace.append({"round": 1, "query": text, "kind": kind,
                          "hits": took})
            return took

        pending = [a for a in aspects
                   if a["kind"] != "full" and a["kind"] in cov["uncovered"]]
        for asp in pending[:int(cfg["max_aspects"])]:
            append_aspect(asp, "repair:" + asp["kind"])

        # Decomposition is only affordable when the production package left
        # the budget mostly unused: under a full budget extra queries cannot
        # add anything without evicting, and eviction is never allowed here.
        cov_now = coverage(aspects, " ".join(
            _excerpt(e) for e in base_ev + extras))
        if (cfg.get("decompose") and stats["appended_bytes"] < limit
                and headroom - stats["appended_bytes"] >= int(cfg["min_headroom"])
                and cov_now["total"] < float(cfg["coverage_floor"])):
            asked_kinds = {t["kind"].split(":", 1)[-1] for t in trace[1:]}
            for asp in aspects:
                if stats["appended_bytes"] >= limit:
                    break
                if asp["kind"] == "full" or asp["kind"] in asked_kinds:
                    continue
                append_aspect(asp, "decompose:" + asp["kind"])
    except Exception:  # deterministic fallback: the production package
        stats["fallback"] = True
        stats["_ms"] = (time.perf_counter() - started) * 1000.0
        _trace_line(stats, cov, cov, cfg["mode"], trace)
        return _result(dict(base_pkg), trace, stats, cov, cfg["mode"])

    evidence = base_ev + extras
    pkg = dict(base_pkg)
    pkg["evidence"] = evidence
    stats["appended"] = len(extras)
    cov_after = coverage(aspects, " ".join(_excerpt(e) for e in evidence))
    stats["_ms"] = (time.perf_counter() - started) * 1000.0
    _trace_line(stats, cov, cov_after, cfg["mode"], trace)
    return _result(pkg, trace, stats, cov_after, cfg["mode"])


def retrieve_multihop(organ, question, doc_ids=None, mode=None, budget=32768,
                      k=20, base_pkg=None, config=None):
    """The consumer entry point: production call, or conservative repair.

    ``mode`` overrides the configured mode.  Any failure inside the repair
    phase returns the production package unchanged; a failure of the
    production call itself returns ``package: None``, which the caller already
    treats as abstention.  The function never raises for organ trouble.
    """
    cfg = dict(DEFAULTS)
    cfg.update(config or {})
    if mode:
        m = str(mode).strip().lower()
        cfg["mode"] = "baseline" if m in ("baseline", "off", "none",
                                         "single") else "repair"
        if m in ("auto", "decompose", "repair_decompose"):
            cfg["decompose"] = True
    if cfg["mode"] == "baseline":
        pkg = _query(organ, retrieval_query(question), k, doc_ids, budget)
        return _result(pkg, [], {"queries": 1}, None, "baseline")
    try:
        return repair_package(organ, question, doc_ids=doc_ids, budget=budget,
                              k=k, base_pkg=base_pkg, config=cfg)
    except Exception:
        _fell_back()
        pkg = base_pkg
        if pkg is None:
            try:
                pkg = _query(organ, retrieval_query(question), k, doc_ids,
                             budget)
            except Exception:
                _fell_back()
                pkg = None
        return _result(pkg, [], {"queries": 0, "fallback": True}, None,
                       "fallback")
