"""research_plan: diversified research lanes and one aggregated evidence pack.

Why this exists
---------------
A single subagent turn answers one question from one angle.  Deep research is
the opposite shape: several independent searches over different facets, each
with its own evidence, and one pack that merges them without counting the
same finding twice.  ``subagent_plan`` already knows how to keep task leases
disjoint; this organ adds the research vocabulary on top of it:

* :func:`research_lanes` - one question becomes a small set of distinct
  lanes.  Lanes are explicit when the caller supplies them, otherwise they
  are a deterministic split of the question's own clauses or a fixed facet
  vocabulary applied to it.  No model is called: the same question always
  produces the same lanes.
* :func:`validate_evidence` / :func:`normalize_evidence` - the evidence a
  lane returns is a bounded object of claims, each with citations, plus a
  source list.  Malformed evidence is refused, not partially believed.
* :func:`merge_evidence` / :func:`aggregate` - duplicate claims are merged
  (their citations accumulate, their lanes are recorded), sources are
  deduped, uncited claims are dropped, and the result is ranked and capped.
  The pack keeps a digest so a reader can tell whether two packs are the
  same evidence.

The organ is pure: no model, no filesystem, no network.  The tool layer
(``tool_system/rebar_subagents.py``) runs the lanes as crates and feeds the
evidence files here; the worker (``rebar_subagent_worker.py``) uses the same
validators before it writes anything.
"""
from __future__ import annotations

import re

from .subagent_plan import digest, path_errors, slug

EVIDENCE_SCHEMA = 1

#: A lane is one bounded search.  The cap matches the crate fan-out cap, and
#: a plan above it is refused rather than silently shortened.
MAX_LANES = 8
DEFAULT_LANES = 4

MAX_QUERY = 1000
MAX_CLAIMS = 40
MAX_SOURCES = 40
MAX_CITATIONS = 8
MAX_TEXT = 2000
MAX_QUOTE = 1000
MAX_SOURCE = 500
MAX_NOTE = 500

#: Facets for the heuristic split of a single question.  They are search
#: angles, not answers: a lane that finds nothing says so with a note.
FACETS = ("overview", "primary evidence", "counterexamples", "recent work",
          "implementation", "critique", "data", "background")

_WORD = re.compile(r"\w+", re.UNICODE)
_SEMI = re.compile(r";\s*")
_AND = re.compile(r"\s+and\s+", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")


class LaneError(ValueError):
    """The question cannot become a bounded set of research lanes."""


# --------------------------------------------------------------------------
# lanes
# --------------------------------------------------------------------------
def _clean_query(text, label):
    if not isinstance(text, str) or not text.strip():
        raise LaneError("%s must be a non-empty string" % label)
    text = " ".join(text.split())
    if len(text) > MAX_QUERY:
        raise LaneError("%s is %d chars, max %d"
                        % (label, len(text), MAX_QUERY))
    return text


def _question_parts(question):
    """The question's own clauses, when it has more than one."""
    lines = [line for line in question.splitlines() if line.strip()]
    if len(lines) > 1:
        parts = [_BULLET.sub("", line).strip() for line in lines]
        parts = [part for part in parts if part]
        if len(parts) > 1:
            return parts
    parts = [part.strip(" .") for part in _SEMI.split(question)
             if part.strip(" .")]
    if len(parts) > 1:
        return parts
    parts = [part.strip(" .") for part in _AND.split(question)
             if part.strip(" .")]
    if len(parts) > 1 and all(len(part.split()) >= 3 for part in parts):
        return parts
    return [question.strip()]


def research_lanes(question, lanes=None, max_lanes=None):
    """Split one question into distinct, bounded research lanes.

    Explicit ``lanes`` (strings or ``{query, label, facet, sources}``) win.
    Otherwise the question's own clauses are used, and a question with one
    clause gets the facet vocabulary: ``overview`` keeps the question as
    written, the others append the facet so the searches differ.
    """
    question = _clean_query(question, "question")
    cap = DEFAULT_LANES if max_lanes is None else max_lanes
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise LaneError("max_lanes must be a positive integer")
    if cap > MAX_LANES:
        raise LaneError("max_lanes %d exceeds the hard cap %d"
                        % (cap, MAX_LANES))

    if lanes is not None:
        if not isinstance(lanes, list) or not lanes:
            raise LaneError("lanes must be a non-empty list")
        if len(lanes) > cap:
            raise LaneError("lanes has %d entries, max_lanes is %d"
                            % (len(lanes), cap))
        raw_rows = []
        for index, raw in enumerate(lanes):
            if isinstance(raw, str):
                raw = {"query": raw}
            if not isinstance(raw, dict):
                raise LaneError("lanes[%d] must be a string or an object"
                                % index)
            query = _clean_query(
                raw.get("query") or raw.get("request") or raw.get("goal"),
                "lanes[%d].query" % index)
            sources = raw.get("sources") or []
            if not isinstance(sources, list) or not all(
                    isinstance(item, str) and item.strip()
                    for item in sources):
                raise LaneError("lanes[%d].sources must be a list of strings"
                                % index)
            raw_rows.append({
                "query": query,
                "label": str(raw.get("label") or raw.get("id") or query),
                "facet": (str(raw["facet"])[:60] if raw.get("facet") else None),
                "sources": [item.strip()[:MAX_SOURCE] for item in sources[:8]],
            })
        mode = "explicit"
    else:
        parts = _question_parts(question)
        if len(parts) > 1:
            raw_rows = [{"query": part, "label": part, "facet": "subquestion",
                         "sources": []} for part in parts[:cap]]
        else:
            raw_rows = []
            for facet in FACETS[:cap]:
                query = question if facet == "overview" else (
                    "%s (%s)" % (question, facet))
                raw_rows.append({"query": query, "label": facet,
                                 "facet": facet, "sources": []})
        mode = "derived"

    seen = set()
    rows = []
    for raw in raw_rows:
        key = raw["query"].lower()
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "id": "lane-%02d-%s" % (len(rows) + 1, slug(raw["label"])),
            "query": raw["query"],
            "facet": raw["facet"],
            "sources": raw["sources"],
        })
    return {"schema": EVIDENCE_SCHEMA, "mode": mode, "question": question,
            "lanes": rows}


def lane_lease(output_dir, lane_id):
    """The relative output directory one lane may write."""
    errors = path_errors(output_dir, "output_dir")
    if errors:
        raise LaneError("; ".join(errors))
    if not isinstance(lane_id, str) or not lane_id.strip():
        raise LaneError("lane_id must be a non-empty string")
    return "%s/%s" % (str(output_dir).strip().strip("/"), lane_id.strip("/"))


# --------------------------------------------------------------------------
# evidence objects
# --------------------------------------------------------------------------
def _bounded_text(value, limit, label, errors):
    if not isinstance(value, str) or not value.strip():
        errors.append("%s must be a non-empty string" % label)
        return ""
    if len(value) > limit:
        errors.append("%s is %d chars, max %d" % (label, len(value), limit))
        return value[:limit]
    return value


def validate_evidence(raw):
    """Every reason one lane's evidence is not a bounded evidence object."""
    if not isinstance(raw, dict):
        return ["evidence must be an object"]
    errors = []
    claims = raw.get("claims", [])
    if not isinstance(claims, list):
        errors.append("claims must be a list")
    elif len(claims) > MAX_CLAIMS:
        errors.append("claims has %d entries, max %d"
                      % (len(claims), MAX_CLAIMS))
    else:
        for i, claim in enumerate(claims):
            if not isinstance(claim, dict):
                errors.append("claims[%d] must be an object" % i)
                continue
            _bounded_text(claim.get("text"), MAX_TEXT, "claims[%d].text" % i,
                          errors)
            citations = claim.get("citations", [])
            if not isinstance(citations, list):
                errors.append("claims[%d].citations must be a list" % i)
            elif len(citations) > MAX_CITATIONS:
                errors.append("claims[%d].citations has %d entries, max %d"
                              % (i, len(citations), MAX_CITATIONS))
            else:
                for j, citation in enumerate(citations):
                    if not isinstance(citation, dict):
                        errors.append("claims[%d].citations[%d] must be an "
                                      "object" % (i, j))
                        continue
                    _bounded_text(citation.get("source"), MAX_SOURCE,
                                  "claims[%d].citations[%d].source" % (i, j),
                                  errors)
                    quote = citation.get("quote")
                    if quote is not None and (not isinstance(quote, str)
                                              or len(quote) > MAX_QUOTE):
                        errors.append("claims[%d].citations[%d].quote must be "
                                      "a string of at most %d chars"
                                      % (i, j, MAX_QUOTE))
    sources = raw.get("sources", [])
    if not isinstance(sources, list):
        errors.append("sources must be a list")
    elif len(sources) > MAX_SOURCES:
        errors.append("sources has %d entries, max %d"
                      % (len(sources), MAX_SOURCES))
    else:
        for i, source in enumerate(sources):
            if not isinstance(source, dict):
                errors.append("sources[%d] must be an object" % i)
                continue
            _bounded_text(source.get("url") or source.get("source"),
                          MAX_SOURCE, "sources[%d].url" % i, errors)
    notes = raw.get("notes", {})
    if notes is not None and not isinstance(notes, dict):
        errors.append("notes must be an object")
    return errors


def normalize_evidence(raw, lane=None, query=None):
    """The bounded form of evidence that passed validation (or raises)."""
    errors = validate_evidence(raw)
    if errors:
        raise LaneError("; ".join(errors))
    claims = []
    for claim in raw.get("claims") or []:
        citations = []
        for citation in claim.get("citations") or []:
            citations.append({
                "source": citation["source"].strip()[:MAX_SOURCE],
                "quote": (citation.get("quote") or "").strip()[:MAX_QUOTE],
            })
        claims.append({"text": claim["text"].strip()[:MAX_TEXT],
                       "citations": citations})
    sources = []
    for source in raw.get("sources") or []:
        sources.append({
            "source": (source.get("url") or source.get("source")).strip()[
                :MAX_SOURCE],
            "title": str(source.get("title") or "").strip()[:MAX_SOURCE],
        })
    notes = {}
    for key, value in list((raw.get("notes") or {}).items())[:20]:
        notes[str(key)[:60]] = str(value)[:MAX_NOTE]
    return {"schema": EVIDENCE_SCHEMA, "lane": lane, "query": query,
            "claims": claims, "sources": sources, "notes": notes}


# --------------------------------------------------------------------------
# merging and aggregation
# --------------------------------------------------------------------------
def claim_key(text):
    """Order-insensitive identity of one claim's words."""
    return " ".join(_WORD.findall(str(text or "").lower()))[:300]


def source_key(source):
    return re.sub(r"\s+", " ", str(source or "").strip()).rstrip("/")


def citation_key(citation):
    quote = re.sub(r"\s+", " ", str(citation.get("quote") or "")).strip()
    return source_key(citation.get("source")) + "\0" + quote


def merge_evidence(documents):
    """Union of evidence objects: claims and sources deduped by identity."""
    claims = {}
    sources = {}
    for document in documents:
        if not isinstance(document, dict):
            continue
        for source in document.get("sources") or []:
            key = source_key(source.get("source"))
            row = sources.setdefault(key, {"source": source.get("source"),
                                           "title": ""})
            row["title"] = row["title"] or source.get("title") or ""
        for claim in document.get("claims") or []:
            key = claim_key(claim.get("text"))
            if not key:
                continue
            row = claims.setdefault(key, {"text": claim.get("text"),
                                          "citations": {}})
            for citation in claim.get("citations") or []:
                row["citations"].setdefault(citation_key(citation), {
                    "source": citation.get("source"),
                    "quote": citation.get("quote") or ""})
            for citation in claim.get("citations") or []:
                key2 = source_key(citation.get("source"))
                sources.setdefault(key2, {"source": citation.get("source"),
                                          "title": ""})
    return {
        "claims": [{"text": row["text"],
                    "citations": list(row["citations"].values())}
                   for row in claims.values()],
        "sources": list(sources.values()),
    }


def aggregate(question, lanes, documents, max_claims=MAX_CLAIMS):
    """One evidence pack from per-lane evidence, deduped and ranked.

    ``documents`` maps lane id to normalized evidence (or None for a lane
    that produced none).  A claim seen in two lanes is one claim carrying
    both lanes and the union of its citations; a claim with no citation is
    dropped and counted; sources are one row per distinct source.
    """
    if isinstance(max_claims, bool) or not isinstance(max_claims, int) \
            or max_claims < 1 or max_claims > MAX_CLAIMS:
        raise LaneError("max_claims must be 1..%d" % MAX_CLAIMS)
    lanes = list(lanes)
    documents = documents or {}
    claims = {}
    sources = {}
    gaps = []
    dropped_uncited = 0
    order = 0
    for lane in lanes:
        lane_id = lane["id"]
        document = documents.get(lane_id)
        if document is None:
            gaps.append({"lane": lane_id, "reason": "no evidence"})
            continue
        for source in document.get("sources") or []:
            key = source_key(source.get("source"))
            row = sources.setdefault(key, {"source": source.get("source"),
                                           "title": "", "lanes": []})
            row["title"] = row["title"] or source.get("title") or ""
            if lane_id not in row["lanes"]:
                row["lanes"].append(lane_id)
        for claim in document.get("claims") or []:
            citations = [c for c in claim.get("citations") or []
                         if source_key(c.get("source"))]
            key = claim_key(claim.get("text"))
            if not key or not citations:
                dropped_uncited += 1
                continue
            row = claims.get(key)
            if row is None:
                row = {"text": claim["text"], "citations": {},
                       "lanes": [], "first": order}
                claims[key] = row
                order += 1
            if lane_id not in row["lanes"]:
                row["lanes"].append(lane_id)
            for citation in citations:
                row["citations"].setdefault(citation_key(citation), {
                    "source": citation["source"],
                    "quote": citation.get("quote") or ""})
                source_row = sources.setdefault(
                    source_key(citation["source"]),
                    {"source": citation["source"], "title": "", "lanes": []})
                if lane_id not in source_row["lanes"]:
                    source_row["lanes"].append(lane_id)

    def rank(row):
        distinct = len({source_key(c["source"])
                        for c in row["citations"].values()})
        return (-distinct, -len(row["citations"]), row["first"])

    ranked = sorted(claims.values(), key=rank)
    kept = ranked[:max_claims]
    dropped_over_limit = len(ranked) - len(kept)

    source_ids = {}
    pack_sources = []
    for claim in kept:
        for citation in claim["citations"].values():
            key = source_key(citation["source"])
            if key in source_ids or len(pack_sources) >= MAX_SOURCES:
                continue
            source_ids[key] = "s%02d" % (len(pack_sources) + 1)
            row = sources.get(key) or {"source": citation["source"],
                                       "title": "", "lanes": []}
            pack_sources.append({"id": source_ids[key],
                                 "source": row["source"],
                                 "title": row["title"],
                                 "lanes": row["lanes"]})

    pack_claims = []
    for index, row in enumerate(kept, 1):
        citations = []
        for citation in row["citations"].values():
            key = source_key(citation["source"])
            citations.append({"source": citation["source"],
                              "quote": citation["quote"],
                              "source_id": source_ids.get(key)})
        pack_claims.append({"id": "c%02d" % index, "text": row["text"],
                            "lanes": row["lanes"], "citations": citations})

    lane_rows = []
    for lane in lanes:
        document = documents.get(lane["id"])
        lane_rows.append({
            "id": lane["id"],
            "query": lane.get("query"),
            "facet": lane.get("facet"),
            "state": "evidence" if document is not None else "missing",
            "claims": len(document.get("claims") or []) if document else 0,
            "sources": len(document.get("sources") or []) if document else 0,
        })
    pack = {
        "schema": EVIDENCE_SCHEMA,
        "question": question,
        "lanes": lane_rows,
        "claims": pack_claims,
        "sources": pack_sources,
        "gaps": gaps,
        "counts": {
            "lanes": len(lanes),
            "claims": len(pack_claims),
            "sources": len(pack_sources),
            "dropped_uncited": dropped_uncited,
            "dropped_over_limit": dropped_over_limit,
            "dropped_sources": max(0, len(sources) - len(pack_sources)),
        },
    }
    pack["digest"] = digest(pack)
    return pack
